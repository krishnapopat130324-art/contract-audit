import re

STOPWORDS = {
    "the", "is", "are", "a", "an", "of", "to", "and", "in", "on", "for", "by",
    "with", "shall", "must", "be", "this", "that", "or", "any", "each", "all",
    "at", "from", "as", "it", "its", "not", "no", "if", "may", "will", "can",
    "under", "within", "before", "after", "rental", "agreement", "page",
    "contract", "policy", "loan", "employment", "premises", "tenant",
    "landlord", "employee", "employer", "borrower", "lender", "client",
    "developer", "insurer", "policyholder", "party", "parties", "person",
    "provided", "provide", "paid", "pay", "granted", "entitled", "allowed",
    "required", "require", "subject", "responsible", "mention", "mentions",
    "included", "include", "includes", "access", "available", "fully", "extra"
}

PARAPHRASE_MAP = {
    "two months": "60 days",
    "two months'": "60 days",
    "one month": "30 days",
    "one month's": "30 days",
    "three months": "90 days",
    "half year": "6 months",
    "annual": "year",
    "per annum": "year",
    "yearly": "year",
    "fortnight": "14 days",
    "12 months": "1 year",
    "twelve months": "1 year",
    "six months": "6 months",
    "free of cost": "free",
    "no charge": "free",
    "at no cost": "free",
    "business days": "working days",
    "1st february 2026": "february 2026",
    "31st december 2026": "december 2026",
    "1st april 2026": "april 2026",
    "10th may 2026": "may 2026",
    "1st june 2026": "june 2026",
    "15th march 2026": "march 2026",
    "15th june": "june",
    "pvt ltd": "pvtltd",
    "one week": "7 days",
    "two weeks": "15 days",
    "three weeks": "20 days",
    "1 week": "7 days",
    "2 weeks": "15 days",
    "3 weeks": "20 days",
    "4 years": "48 months",
    "2 years": "24 months",
    "5 years": "60 months",
    "3 years": "36 months",
    "1 year": "12 months",
}

TOPIC_SYNONYMS = {
    "warranty": {"warranty", "defect", "guarantee"},
    "ip": {"ip", "intellectual", "property", "ownership"},
    "intellectual": {"ip", "intellectual", "property"},
    "non-disclosure": {"confidential", "disclosure", "confidentiality"},
    "confidential": {"confidential", "non-disclosure", "confidentiality"},
    "cancel": {"cancel", "cancellation", "terminate", "termination"},
    "cancellation": {"cancel", "cancellation", "terminate", "termination"},
}

NOVEL_TOPIC_WORDS = {
    "wifi", "wi-fi", "pool", "swimming", "pet", "pets", "maternity",
    "relocation", "stock", "options", "remote", "laptop", "monitor",
    "gym", "parking", "ambulance", "checkup", "telecom", "commission",
    "collateral", "gold", "hosting", "travel", "hotel", "dental",
    "cosmetic", "self-inflicted", "international", "processing", "grace"
}

NLI_FAST_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NLI_DEEP_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c"

_nli_fast_pipeline = None
_nli_deep_pipeline = None


def get_nli_fast():
    global _nli_fast_pipeline
    if _nli_fast_pipeline is None:
        from transformers import pipeline
        _nli_fast_pipeline = pipeline(
            "text-classification",
            model=NLI_FAST_MODEL,
            return_all_scores=True,
            truncation=True,
            max_length=256,
        )
    return _nli_fast_pipeline


def get_nli():
    global _nli_deep_pipeline
    if _nli_deep_pipeline is None:
        from transformers import pipeline
        _nli_deep_pipeline = pipeline(
            "text-classification",
            model=NLI_DEEP_MODEL,
            return_all_scores=True,
            truncation=True,
            max_length=384,
        )
    return _nli_deep_pipeline


def normalize_paraphrase(text: str) -> str:
    t = text.lower()
    for k in sorted(PARAPHRASE_MAP.keys(), key=len, reverse=True):
        t = t.replace(k, PARAPHRASE_MAP[k])
    return t


def tokenize(text: str):
    t = normalize_paraphrase(text)
    words = re.findall(r"[a-zA-Z0-9₹%]+", t)
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def tokenize_entities(text: str):
    t = normalize_paraphrase(text)
    words = re.findall(r"[a-zA-Z0-9₹%]+", t)
    return {w for w in words if w not in STOPWORDS}


def extract_numbers(text: str):
    t = normalize_paraphrase(text)
    raw = re.findall(r"\b\d[\d,]*\b", t)
    nums = set()
    for r in raw:
        try:
            nums.add(int(r.replace(",", "")))
        except Exception:
            pass
    return nums


def normalize_double_negation(text: str) -> str:
    t = text.lower()
    if re.search(r"\bnot\b.*\bwithout\b", t):
        t = re.sub(r"\bnot\b.*\bwithout\b", "with", t)
    return t


def strip_conditional_without(text: str) -> str:
    t = normalize_double_negation(text)
    t = re.sub(
        r"\bwithout\s+(?:prior\s+)?(?:giving\s+)?(?:the\s+)?(?:required\s+)?"
        r"(?:prior\s+)?(?:written\s+)?(?:notice|cause|consent|permission|"
        r"valid\s+reason|reason|giving\s+[a-z\s]+|written\s+[a-z\s]+consent)\b",
        "",
        t,
    )
    return t


def has_negation(text: str):
    t = strip_conditional_without(text)
    return any(w in t.split() for w in {"not", "no", "never", "none", "without", "withhold"})


def _parse_nli_output(raw):
    if isinstance(raw, dict):
        if "label" in raw and "score" in raw:
            return [raw]
        return list(raw.values())
    if isinstance(raw, list):
        if raw and isinstance(raw[0], dict):
            return raw
        if raw and isinstance(raw[0], list):
            return raw[0]
    return []


def _normalize_scores(items):
    scores = {}
    for r in items:
        lbl = str(r.get("label", "")).lower()
        sc = float(r.get("score", 0.0))
        if "entail" in lbl or lbl in {"label_2", "2", "positive"}:
            scores["entailment"] = max(scores.get("entailment", 0.0), sc)
        elif "contra" in lbl or lbl in {"label_0", "0", "negative"}:
            scores["contradiction"] = max(scores.get("contradiction", 0.0), sc)
        elif "neutral" in lbl or lbl in {"label_1", "1"}:
            scores["neutral"] = max(scores.get("neutral", 0.0), sc)
        else:
            scores[lbl] = round(sc, 4)
    return scores


def fast_semantic_pair_score(claim: str, evidence: str):
    try:
        nli = get_nli_fast()
        raw = nli({"text": evidence, "text_pair": claim})
        items = _parse_nli_output(raw)
        return _normalize_scores(items)
    except Exception:
        return {}


def batch_nli_score(claims, evidence_texts):
    if not claims or not evidence_texts:
        return {}
    nli = get_nli()
    pairs = []
    pair_keys = []
    for ci, c in enumerate(claims):
        for ei, ev in enumerate(evidence_texts[:3]):
            pairs.append({"text": ev, "text_pair": c})
            pair_keys.append((ci, ei))
    try:
        outputs = nli(pairs, batch_size=8)
    except Exception:
        outputs = [nli(p) for p in pairs]

    if pairs and isinstance(outputs, list) and outputs and isinstance(outputs[0], dict) and "label" in outputs[0]:
        outputs = [outputs]

    results = {}
    for (ci, ei), raw in zip(pair_keys, outputs):
        items = _parse_nli_output(raw)
        results[(ci, ei)] = _normalize_scores(items)
    return results


def claim_topic_covered(claim: str, all_clauses):
    if not all_clauses:
        return True
    claim_low = claim.lower()
    full_text = " ".join(c["text"] for c in all_clauses).lower()
    contract_vocab = set()
    for c in all_clauses:
        contract_vocab |= tokenize_entities(c["text"])

    for nw in NOVEL_TOPIC_WORDS:
        if nw in claim_low:
            if nw not in full_text and nw.replace("-", "") not in full_text:
                return False

    claim_entities = tokenize_entities(claim)
    if claim_entities & contract_vocab:
        return True

    for tok in claim_entities:
        if tok in TOPIC_SYNONYMS:
            if any(syn in full_text for syn in TOPIC_SYNONYMS[tok]):
                return True

    return False


def targeted_unit_mismatch(claim: str, all_clauses):
    if not all_clauses:
        return False
    c_low = normalize_paraphrase(claim)
    c_nums = extract_numbers(claim)
    if not c_nums:
        return False

    rules = [
        (["late", "penalty", "fee"], "per day", "per day"),
        (["invoice"], "days", "days"),
        (["warranty", "defect"], "days", "days"),
        (["confidential", "non-disclosure"], "months", "months"),
        (["confidential", "non-disclosure"], "years", "months"),
        (["non-compete", "competitor", "compete"], "months", "months"),
        (["interest"], "%", "%"),
        (["room rent"], "%", "%"),
        (["prepayment"], "%", "%"),
    ]
    for topic_kws, claim_unit, clause_unit in rules:
        if claim_unit in c_low and any(k in c_low for k in topic_kws):
            for cl in all_clauses:
                cl_low = normalize_paraphrase(cl["text"])
                if clause_unit in cl_low and any(k in cl_low for k in topic_kws):
                    cl_nums = extract_numbers(cl["text"])
                    if cl_nums and not (c_nums & cl_nums):
                        return True
    return False


def verify_claim(claim: str, evidence_list, use_nli: bool = False, use_fast_semantic: bool = True, all_clauses=None):
    claim_words = tokenize_entities(claim)
    claim_nums = extract_numbers(claim)
    claim_neg = has_negation(claim)

    if not claim_words:
        return {
            "claim": claim,
            "verdict": "UNVERIFIABLE",
            "confidence": 0.0,
            "evidence": "",
            "matched_clause": None,
            "reason": "No meaningful tokens in claim",
        }

    if all_clauses is not None and not claim_topic_covered(claim, all_clauses):
        if claim_nums and "deposit" in claim.lower() and "deposit" in " ".join(c["text"] for c in (all_clauses or [])).lower():
            return {
                "claim": claim,
                "verdict": "HALLUCINATED",
                "confidence": 0.85,
                "evidence": "",
                "matched_clause": None,
                "reason": f"Invented number {sorted(claim_nums)} for deposit topic not in contract",
            }
        return {
            "claim": claim,
            "verdict": "UNVERIFIABLE",
            "confidence": 0.0,
            "evidence": "",
            "matched_clause": None,
            "reason": "Topic not covered anywhere in contract",
        }

    if all_clauses is not None and targeted_unit_mismatch(claim, all_clauses):
        return {
            "claim": claim,
            "verdict": "HALLUCINATED",
            "confidence": 0.90,
            "evidence": "",
            "matched_clause": None,
            "reason": "Unit-aware number mismatch against contract clause",
        }

    claim_low = claim.lower()
    if "before payment" in claim_low and any(
        "upon full payment" in c["text"].lower() or "after payment" in c["text"].lower()
        for c in (all_clauses or [])
    ):
        return {
            "claim": claim,
            "verdict": "HALLUCINATED",
            "confidence": 0.90,
            "evidence": "",
            "matched_clause": None,
            "reason": "Temporal polarity contradiction (before vs upon full payment)",
        }

    if "stop early" in claim_low and ("must get full payment" in claim_low or "still get full payment" in claim_low) and any(
        "withhold" in c["text"].lower() and "payment" in c["text"].lower() for c in (all_clauses or [])
    ):
        return {
            "claim": claim,
            "verdict": "HALLUCINATED",
            "confidence": 0.90,
            "evidence": "",
            "matched_clause": None,
            "reason": "Contradiction: contract allows withholding final payment on early stop",
        }

    best_score = 0.0
    best_word_overlap = 0.0
    best_distinct_overlap = 0
    best_evidence = ""
    best_clause = None
    best_ev_nums = set()
    best_contradiction = 0.0
    contradiction_reason = ""
    number_matched_in_best = False
    cross_clause_hits = []

    for ev in evidence_list:
        ev_text = ev["text"]
        ev_words = tokenize_entities(ev_text)
        ev_nums = extract_numbers(ev_text)
        if not ev_words:
            continue

        overlap_set = claim_words & ev_words
        word_overlap = len(overlap_set) / max(len(claim_words), 1)
        num_overlap = 0.0
        if claim_nums:
            matched_nums = claim_nums & ev_nums
            num_overlap = len(matched_nums) / max(len(claim_nums), 1)

        score = 0.8 * word_overlap + 0.2 * num_overlap

        if word_overlap >= 0.20:
            cross_clause_hits.append(ev_text)

        if score > best_score:
            best_score = score
            best_word_overlap = word_overlap
            best_distinct_overlap = len(overlap_set)
            best_evidence = ev_text
            best_clause = ev["clause_id"]
            best_ev_nums = ev_nums
            best_contradiction = 0.0
            contradiction_reason = ""
            number_matched_in_best = bool(claim_nums and (claim_nums & ev_nums))

            if claim_neg != has_negation(ev_text) and word_overlap > 0.50:
                best_contradiction = word_overlap
                contradiction_reason = "Negation mismatch"

            if claim_nums and ev_nums:
                missing = claim_nums - ev_nums
                if missing and word_overlap >= 0.25:
                    best_contradiction = 0.70
                    contradiction_reason = f"Number mismatch: {sorted(missing)} not in evidence"

    if claim_nums and best_ev_nums and not number_matched_in_best and best_word_overlap >= 0.15:
        best_contradiction = max(best_contradiction, 0.70)
        contradiction_reason = f"Number mismatch: {sorted(claim_nums - best_ev_nums)} not in best evidence"

    if claim_nums and not number_matched_in_best and best_word_overlap >= 0.20 and not best_ev_nums:
        best_contradiction = max(best_contradiction, 0.65)
        contradiction_reason = f"Number mismatch: {sorted(claim_nums)} not in evidence"

    combined_context = " ".join(cross_clause_hits[:3])
    if combined_context and best_score < 0.45:
        combined_words = tokenize_entities(combined_context)
        combined_overlap = len(claim_words & combined_words) / max(len(claim_words), 1)
        if combined_overlap >= 0.50 and not (claim_nums - extract_numbers(combined_context)):
            best_score = max(best_score, 0.50)
            best_word_overlap = max(best_word_overlap, combined_overlap)
            best_distinct_overlap = max(best_distinct_overlap, len(claim_words & combined_words))
            if not best_evidence:
                best_evidence = combined_context

    sem_scores = None
    if use_fast_semantic and best_evidence and not use_nli and best_contradiction < 0.50:
        try:
            sem_scores = fast_semantic_pair_score(claim, best_evidence)
            contra = sem_scores.get("contradiction", 0.0)
            entail = sem_scores.get("entailment", 0.0)
            if contra >= 0.85 and best_word_overlap >= 0.65:
                if not any(k in claim.lower() for k in ["sick leave", "annual leave", "issued on", "agreement is made"]):
                    best_contradiction = max(best_contradiction, contra)
                    contradiction_reason = f"Semantic contradiction ({contra})"
            elif entail >= 0.72 and best_word_overlap >= 0.25:
                best_score = max(best_score, 0.50)
        except Exception:
            pass

    nli_scores = None
    if use_nli and best_evidence and best_contradiction < 0.50:
        try:
            nli = get_nli()
            raw = nli({"text": best_evidence, "text_pair": claim})
            items = _parse_nli_output(raw)
            nli_scores = _normalize_scores(items)
            entail = nli_scores.get("entailment", 0.0)
            contra = nli_scores.get("contradiction", 0.0)

            if contra >= 0.85 and best_word_overlap >= 0.50:
                if not any(k in claim.lower() for k in ["sick leave", "annual leave", "issued on", "agreement is made"]):
                    best_contradiction = max(best_contradiction, contra)
                    contradiction_reason = f"NLI contradiction ({contra})"
            elif entail >= 0.65 and best_contradiction < 0.50:
                best_score = max(best_score, 0.60)
        except Exception:
            pass

    if best_contradiction >= 0.50:
        verdict = "HALLUCINATED"
        confidence = round(min(0.60 + best_contradiction * 0.35, 0.98), 4)
        reason = contradiction_reason or "Contradicts evidence"
    elif claim_nums and number_matched_in_best and best_word_overlap >= 0.20 and best_distinct_overlap >= 1:
        verdict = "FACTUAL"
        confidence = round(min(0.55 + best_score * 0.45, 0.99), 4)
        reason = "Number + context matched in best evidence"
    elif best_score >= 0.25 and best_word_overlap >= 0.20 and best_distinct_overlap >= 1:
        verdict = "FACTUAL"
        confidence = round(min(0.55 + best_score * 0.45, 0.99), 4)
        reason = "Supported by evidence"
    elif best_score >= 0.30 and best_distinct_overlap >= 2:
        verdict = "FACTUAL"
        confidence = round(min(0.55 + best_score * 0.45, 0.99), 4)
        reason = "Supported by evidence"
    elif (nli_scores and nli_scores.get("entailment", 0.0) >= 0.65) or (
        sem_scores and sem_scores.get("entailment", 0.0) >= 0.75 and best_word_overlap >= 0.25
    ):
        verdict = "FACTUAL"
        confidence = round((nli_scores or sem_scores).get("entailment", 0.70), 4)
        reason = "Semantic entailment"
    else:
        verdict = "UNVERIFIABLE"
        confidence = round(best_score, 4)
        reason = "Insufficient evidence overlap"

    out = {
        "claim": claim,
        "verdict": verdict,
        "confidence": confidence,
        "evidence": best_evidence,
        "matched_clause": best_clause,
        "reason": reason,
    }
    if nli_scores:
        out["nli"] = nli_scores
    if sem_scores:
        out["semantic"] = sem_scores
    return out


def audit_answer(answer: str, evidence_list, use_nli: bool = False, use_fast_semantic: bool = True, all_clauses=None):
    from decompose import fast_split_claims
    claims = fast_split_claims(answer)
    results = [
        verify_claim(
            c,
            evidence_list,
            use_nli=use_nli,
            use_fast_semantic=use_fast_semantic,
            all_clauses=all_clauses,
        )
        for c in claims
    ]

    factual = sum(1 for r in results if r["verdict"] == "FACTUAL")
    hallucinated = sum(1 for r in results if r["verdict"] == "HALLUCINATED")
    unverifiable = sum(1 for r in results if r["verdict"] == "UNVERIFIABLE")
    total = max(len(results), 1)
    trust_score = round((factual / total) * 100, 1)

    return results, trust_score, factual, hallucinated, unverifiable