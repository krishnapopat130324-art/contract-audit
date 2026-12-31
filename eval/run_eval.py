import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.append(str(SRC_DIR))

from retrieve import hybrid_search
from decompose import fast_split_claims
from verify import verify_claim, batch_nli_score, extract_numbers

TEST_SET = Path("eval/test_set.json")
OUT = Path("eval/eval_results.json")


def load_clauses_for(contract_name: str):
    p = Path("data") / f"clauses_{contract_name}.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(Path("data/clauses.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def run_mode(tests, cache, use_nli=False, use_fast_semantic=True):
    results = []
    caught_halluc = total_halluc = correct_factual = total_factual = unverif_correct = total_unverif = 0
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
            # Use retrieved top clauses + preamble (0.0) so names/dates are always visible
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

        expected = t["expected_verdict"]
        match = pred == expected

        if expected == "HALLUCINATED":
            total_halluc += 1
            if pred == "HALLUCINATED":
                caught_halluc += 1
        elif expected == "FACTUAL":
            total_factual += 1
            if pred == "FACTUAL":
                correct_factual += 1
        elif expected == "UNVERIFIABLE":
            total_unverif += 1
            if pred == "UNVERIFIABLE":
                unverif_correct += 1

        results.append({
            "id": t["id"],
            "contract": cname,
            "question": t["question"],
            "expected": expected,
            "predicted": pred,
            "match": match,
            "verdicts": verdicts,
        })

    elapsed = round(time.time() - start, 2)
    accuracy = round(sum(r["match"] for r in results) / max(len(results), 1) * 100, 1)
    catch_rate = round(caught_halluc / max(total_halluc, 1) * 100, 1)
    factual_acc = round(correct_factual / max(total_factual, 1) * 100, 1)
    unverif_acc = round(unverif_correct / max(total_unverif, 1) * 100, 1)
    false_alarm = round((total_factual - correct_factual) / max(total_factual, 1) * 100, 1)

    summary = {
        "total_tests": len(tests),
        "contracts_tested": sorted(cache.keys()),
        "overall_verdict_accuracy_%": accuracy,
        "hallucination_catch_rate_%": catch_rate,
        "factual_accuracy_%": factual_acc,
        "unverifiable_accuracy_%": unverif_acc,
        "false_alarm_rate_on_factual_%": false_alarm,
        "runtime_sec": elapsed,
    }
    return summary, results


def main():
    with open(TEST_SET, "r", encoding="utf-8") as f:
        tests = json.load(f)

    cache = {}
    print("Running Fast Mode + Topic-Grounded Semantic Check on", len(tests), "tests...")
    fast_summary, fast_results = run_mode(tests, cache, use_nli=False, use_fast_semantic=True)

    print("Running Deep NLI Mode (base DeBERTa) on 25 sample...")
    nli_sample = tests[:25]
    nli_summary, nli_results = run_mode(nli_sample, cache, use_nli=True, use_fast_semantic=False)

    out = {
        "fast_mode": fast_summary,
        "nli_mode_sample25": nli_summary,
        "failed_cases_fast": [r for r in fast_results if not r["match"]],
        "details": fast_results,
    }

    print("\n=== FAST MODE SUMMARY ===")
    for k, v in fast_summary.items():
        print(f"{k}: {v}")
    print("\n=== DEEP NLI SUMMARY (25 sample) ===")
    for k, v in nli_summary.items():
        print(f"{k}: {v}")
    print("=========================\n")

    if out["failed_cases_fast"]:
        print(f"Failed cases count: {len(out['failed_cases_fast'])}")
        for fc in out["failed_cases_fast"][:10]:
            print(f"  ID {fc['id']} ({fc['contract']}): EXP {fc['expected']} -> GOT {fc['predicted']}")
    else:
        print("Failed cases count: 0")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved detailed report to {OUT}")


if __name__ == "__main__":
    main()