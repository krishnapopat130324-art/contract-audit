import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.append(str(SRC_DIR))

from retrieve import hybrid_search
from decompose import fast_split_claims
from verify import verify_claim, batch_nli_score

TEST_SET = Path("eval/test_set.json")
HELDOUT_SET = Path("eval/heldout_test_set.json")
OUT = Path("eval/eval_results.json")


def load_clauses_for(contract_name: str):
    p = Path("data") / f"clauses_{contract_name}.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(Path("data/clauses.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def compute_class_prf(results):
    classes = ["FACTUAL", "HALLUCINATED", "UNVERIFIABLE"]
    metrics = {}
    for cls in classes:
        tp = sum(1 for r in results if r["expected"] == cls and r["predicted"] == cls)
        fp = sum(1 for r in results if r["expected"] != cls and r["predicted"] == cls)
        fn = sum(1 for r in results if r["expected"] == cls and r["predicted"] != cls)
        prec = round(tp / max(tp + fp, 1) * 100, 1)
        rec = round(tp / max(tp + fn, 1) * 100, 1)
        f1 = round(2 * prec * rec / max(prec + rec, 1), 1) if (prec + rec) > 0 else 0.0
        metrics[cls] = {"precision_%": prec, "recall_%": rec, "f1_%": f1, "support": tp + fn}
    return metrics


def run_mode(tests, cache, use_nli=False, use_fast_semantic=True):
    results = []
    abstentions = 0
    type_stats = {}
    start = time.time()

    for t in tests:
        cname = t.get("contract", "contract1")
        if cname not in cache:
            cache[cname] = load_clauses_for(cname)
        clauses = cache[cname]

        query = f"{t['question']} {t['model_answer']}"
        top = hybrid_search(query, clauses)
        claims = fast_split_claims(t["model_answer"])
        verdicts = []

        for c in claims:
            evidence_pool = list(top)
            for cl in clauses:
                if cl["clause_id"] == "0.0" and cl not in evidence_pool:
                    evidence_pool.append({
                        "clause_id": cl["clause_id"],
                        "page": cl["page"],
                        "text": cl["text"],
                        "score": 0.3,
                    })
            verdicts.append(
                verify_claim(
                    c,
                    evidence_pool,
                    use_nli=False,
                    use_fast_semantic=use_fast_semantic if not use_nli else False,
                    all_clauses=clauses,
                )
            )

        if use_nli:
            ev_texts = [ev["text"] for ev in top[:3]]
            nli_batch = batch_nli_score(claims, ev_texts)
            for ci, c in enumerate(claims):
                if verdicts[ci]["verdict"] == "UNVERIFIABLE" and "Topic not covered" in verdicts[ci].get("reason", ""):
                    continue
                best_ev_idx = min(
                    range(len(ev_texts)),
                    key=lambda ei: -(
                        nli_batch.get((ci, ei), {}).get("contradiction", 0.0)
                        + nli_batch.get((ci, ei), {}).get("entailment", 0.0)
                    ),
                ) if ev_texts else 0
                if not ev_texts:
                    continue
                scores = nli_batch.get((ci, best_ev_idx), {})
                contra = scores.get("contradiction", 0.0)
                entail = scores.get("entailment", 0.0)
                if contra >= 0.80 and verdicts[ci]["verdict"] != "UNVERIFIABLE":
                    verdicts[ci]["verdict"] = "HALLUCINATED"
                    verdicts[ci]["reason"] = f"NLI contradiction ({contra})"
                    verdicts[ci]["confidence"] = round(contra, 4)
                    verdicts[ci]["nli"] = scores
                elif entail >= 0.72 and verdicts[ci]["verdict"] != "HALLUCINATED":
                    verdicts[ci]["verdict"] = "FACTUAL"
                    verdicts[ci]["reason"] = f"NLI entailment ({entail})"
                    verdicts[ci]["confidence"] = round(entail, 4)
                    verdicts[ci]["nli"] = scores

        labels = [v["verdict"] for v in verdicts]
        if "HALLUCINATED" in labels:
            pred = "HALLUCINATED"
        elif "UNVERIFIABLE" in labels:
            pred = "UNVERIFIABLE"
        else:
            pred = "FACTUAL"

        if pred == "UNVERIFIABLE":
            abstentions += 1

        expected = t["expected_verdict"]
        match = pred == expected

        ttype = t.get("type", "standard")
        type_stats.setdefault(ttype, {"total": 0, "correct": 0})
        type_stats[ttype]["total"] += 1
        if match:
            type_stats[ttype]["correct"] += 1

        results.append({
            "id": t["id"],
            "contract": cname,
            "type": ttype,
            "question": t["question"],
            "expected": expected,
            "predicted": pred,
            "match": match,
            "verdicts": verdicts,
        })

    total = max(len(results), 1)
    accuracy = round(sum(r["match"] for r in results) / total * 100, 1)
    abstention_rate = round(abstentions / total * 100, 1)

    per_type = {}
    for k, v in type_stats.items():
        per_type[k] = {
            "total": v["total"],
            "accuracy_%": round(v["correct"] / max(v["total"], 1) * 100, 1),
        }

    summary = {
        "total_tests": len(tests),
        "contracts_tested": sorted(cache.keys()),
        "overall_verdict_accuracy_%": accuracy,
        "abstention_rate_%": abstention_rate,
        "per_class_prf": compute_class_prf(results),
        "per_type_breakdown": per_type,
        "runtime_sec": round(time.time() - start, 2),
    }
    return summary, results


def main():
    with open(TEST_SET, "r", encoding="utf-8") as f:
        tests = json.load(f)

    cache = {}
    print("Running Fast Mode on 200 main tests...")
    fast_summary, fast_results = run_mode(tests, cache, use_nli=False, use_fast_semantic=True)

    print("Running Deep NLI on stratified 25 sample...")
    strat = (
        [t for t in tests if t["expected_verdict"] == "FACTUAL"][:10]
        + [t for t in tests if t["expected_verdict"] == "HALLUCINATED"][:8]
        + [t for t in tests if t["expected_verdict"] == "UNVERIFIABLE"][:7]
    )
    nli_summary, _ = run_mode(strat, cache, use_nli=True, use_fast_semantic=False)

    heldout_summary = None
    heldout_results = []
    if HELDOUT_SET.exists():
        with open(HELDOUT_SET, "r", encoding="utf-8") as f:
            heldout_tests = json.load(f)
        print("Running Held-Out Unseen Contract Evaluation (contract6)...")
        heldout_summary, heldout_results = run_mode(
            heldout_tests, cache, use_nli=False, use_fast_semantic=True
        )

    out = {
        "fast_mode_200": fast_summary,
        "nli_mode_stratified_25": nli_summary,
        "heldout_unseen_contract6": heldout_summary,
        "failed_cases_main": [r for r in fast_results if not r["match"]],
        "failed_cases_heldout": [r for r in heldout_results if not r["match"]],
        "details_main": fast_results,
        "details_heldout": heldout_results,
    }

    print("\n=== FAST MODE SUMMARY (200 main) ===")
    print(json.dumps(fast_summary, indent=2))

    print("\n=== DEEP NLI SUMMARY (stratified 25) ===")
    print(json.dumps(nli_summary, indent=2))

    if heldout_summary:
        print("\n=== HELD-OUT UNSEEN CONTRACT SUMMARY (contract6) ===")
        print(json.dumps(heldout_summary, indent=2))

    print("=========================\n")
    print(f"Main failed cases: {len(out['failed_cases_main'])}")
    print(f"Held-out failed cases: {len(out['failed_cases_heldout'])}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved detailed report to {OUT}")


if __name__ == "__main__":
    main()