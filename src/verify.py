import re
import numpy as np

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
    "included", "include", "includes", "access", "available", "fully", "extra",
    "also", "keep", "keeps", "get", "gets", "give", "gives", "receive",
    "receives", "make", "makes", "has", "have", "had", "take", "takes"
}

UNIT_DAYS = {
    "day": 1, "days": 1,
    "week": 7, "weeks": 7,
    "fortnight": 14, "fortnights": 14,
    "month": 30, "months": 30,
    "year": 365, "years": 365,
}

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_FAST_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NLI_DEEP_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c"

_embedder = None
_nli_fast = None
_nli_deep = None

SMALL_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_nli_fast():
    global _nli_fast
    if _nli_fast is None:
        from transformers import pipeline
        _nli_fast = pipeline(
            "text-classification",
            model=NLI_FAST_MODEL,
            return_all_scores=True,
            truncation=True,
            max_length=256,
        )
    return _nli_fast


def get_nli():
    global _nli_deep
    if _nli_deep is None:
        from transformers import pipeline
        _nli_deep = pipeline(
            "text-classification",
            model=NLI_DEEP_MODEL,
            return_all_scores=True,
            truncation=True,
            max_length=384,
        )
    return _nli_deep


def parse_compound_numbers(text: str) -> str:
    tokens = text.split()
    out = []
    i = 0
    while i < len(tokens):
        cur = 0
        matched = False
        j = i
        while j < len(tokens):
            w = tokens[j].strip(".,;:()").lower()
            if w in SMALL_NUMS:
                cur += SMALL_NUMS[w]
                matched = True
            elif w in TENS:
                cur += TENS[w]
                matched = True
            elif w == "hundred" and cur > 0:
                cur *= 100
                matched = True
            elif w == "thousand" and cur > 0:
                cur *= 1000
                matched = True
            elif w == "lakh" and cur > 0:
                cur *= 100000
                matched = True
            elif w == "million" and cur > 0:
                cur *= 1000000
                matched = True
            elif w == "and" and matched:
                pass
            else:
                break
            j += 1
        if matched:
            out.append(str(cur))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


def normalize_text(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\brs\.?\s*", "rs ", t)
    t = re.sub(r"[₹$€£]", "rs ", t)
    t = parse_compound_numbers(t)
    return re.sub(r"\s+", " ", t).strip()


def stem(word: str) -> str:
    w = word.lower()
    for suf in ("ity", "ing", "ed", "es", "s", "ly"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str):
    t = normalize_text(text)
    words = re.findall(r"[a-zA-Z0-9%]+", t)
    return {stem(w) for w in words if w not in STOPWORDS and len(w) > 1 and not w.isdigit()}


def tokenize_entities(text: str):
    """Content tokens only: excludes stopwords and pure digits (clause numbers 1,2,10 won't match invented amounts)."""
    t = normalize_text(text)
    words = re.findall(r"[a-zA-Z0-9%]+", t)
    return {stem(w) for w in words if w not in STOPWORDS and not w.isdigit()}


def extract_numbers(text: str):
    t = normalize_text(text)
    raw = re.findall(r"\b\d[\d,]*\b", t)
    nums = set()
    for r in raw:
        try:
            nums.add(int(r.replace(",", "")))
        except Exception:
            pass
    return nums


def extract_durations(text: str):
    t = normalize_text(text)
    res = []
    for m in re.finditer(r"\b(\d+)\s*(days?|weeks?|fortnights?|months?|years?)\b", t):
        val = int(m.group(1))
        unit = m.group(2).rstrip("s")
        if unit in UNIT_DAYS:
            res.append({"raw": val, "unit": unit, "days": val * UNIT_DAYS[unit]})
    return res


def normalize_double_negation(text: str) -> str:
    t = text.lower()
    if re.search(r"\bnot\b.*\bwithout\b", t):
        t = re.sub(r"\bnot\b.*\bwithout\b", "with", t)
    return t


def strip_conditional_without(text: str) -> str:
    t = normalize_double_negation(text)
    t = re.sub(r"\bwithout\s+(?:[a-z]+\s+){0,4}(?:notice|cause|consent|permission|reason)\b", "", t)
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
        return _normalize_scores(_parse_nli_output(raw))
    except Exception:
        return {}


def batch_nli_score(claims, evidence_texts):
    if not claims or not evidence_texts:
        return {}
    nli = get_nli()
    pairs, keys = [], []
    for ci, c in enumerate(claims):
        for ei, ev in enumerate(evidence_texts[:3]):
            pairs.append({"text": ev, "text_pair": c})
            keys.append((ci, ei))
    try:
        outputs = nli(pairs, batch_size=8)
    except Exception:
        outputs = [nli(p) for p in pairs]
    if pairs and isinstance(outputs, list) and outputs and isinstance(outputs[0], dict) and "label" in outputs[0]:
        outputs = [outputs]
    return {(ci, ei): _normalize_scores(_parse_nli_output(raw)) for (ci, ei), raw in zip(keys, outputs)}


def claim_topic_covered(claim: str, all_clauses):
    if not all_clauses:
        return True
    claim_tokens = tokenize_entities(claim)
    if not claim_tokens:
        return False
    contract_tokens = set()
    for c in all_clauses:
        contract_tokens |= tokenize_entities(c["text"])
    return bool(claim_tokens & contract_tokens)


def general_duration_mismatch(claim: str, all_clauses):
    if not all_clauses:
        return False
    c_durs = extract_durations(claim)
    if not c_durs:
        return False
    claim_tokens = tokenize_entities(claim)
    best_clause = None
    best_overlap = 0
    for cl in all_clauses:
        cl_durs = extract_durations(cl["text"])
        if not cl_durs:
            continue
        cl_tokens = tokenize_entities(cl["text"])
        overlap = len(claim_tokens & cl_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_clause = cl
    if not best_clause or best_overlap < 1:
        return False
    cl_durs = extract_durations(best_clause["text"])
    for cd in c_durs:
        matched = False
        for ld in cl_durs:
            if abs(cd["days"] - ld["days"]) <= 2:
                matched = True
                break
        if not matched and cl_durs:
            return True
    return False


def verify_claim(claim: str, evidence_list, use_nli: bool = False, use_fast_semantic: bool = True, all_clauses=None):
    claim_words = tokenize_entities(claim)
    claim_nums = extract_numbers(claim)
    claim_durs = extract_durations(claim)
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
        return {
            "claim": claim,
            "verdict": "UNVERIFIABLE",
            "confidence": 0.0,
            "evidence": "",
            "matched_clause": None,
            "reason": "Topic not covered anywhere in contract",
        }

    if all_clauses is not None and general_duration_mismatch(claim, all_clauses):
        return {
            "claim": claim,
            "verdict": "HALLUCINATED",
            "confidence": 0.90,
            "evidence": "",
            "matched_clause": None,
            "reason": "Duration mismatch against contract clause",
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
    duration_matched_in_best = False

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
            duration_matched_in_best = False

            if claim_durs:
                ev_durs = extract_durations(ev_text)
                if ev_durs:
                    for cd in claim_durs:
                        for ld in ev_durs:
                            if abs(cd["days"] - ld["days"]) <= 2:
                                duration_matched_in_best = True

            if claim_neg != has_negation(ev_text) and word_overlap > 0.50:
                best_contradiction = word_overlap
                contradiction_reason = "Negation mismatch"

            if claim_nums and ev_nums:
                missing = claim_nums - ev_nums
                if duration_matched_in_best:
                    missing = set()
                if missing and word_overlap >= 0.25:
                    best_contradiction = 0.70
                    contradiction_reason = f"Number mismatch: {sorted(missing)} not in evidence"

    if claim_nums and best_ev_nums and not number_matched_in_best and not duration_matched_in_best and best_word_overlap >= 0.15:
        best_contradiction = max(best_contradiction, 0.70)
        contradiction_reason = f"Number mismatch: {sorted(claim_nums - best_ev_nums)} not in best evidence"

    if claim_nums and not number_matched_in_best and not duration_matched_in_best and best_word_overlap >= 0.20 and not best_ev_nums:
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
            if contra >= 0.80 and best_word_overlap >= 0.25:
                best_contradiction = max(best_contradiction, contra)
                contradiction_reason = f"Semantic contradiction ({contra})"
            elif entail >= 0.70 and best_word_overlap >= 0.20:
                best_score = max(best_score, 0.55)
        except Exception:
            pass

    nli_scores = None
    if use_nli and best_evidence and best_contradiction < 0.50:
        try:
            nli = get_nli()
            raw = nli({"text": best_evidence, "text_pair": claim})
            nli_scores = _normalize_scores(_parse_nli_output(raw))
            entail = nli_scores.get("entailment", 0.0)
            contra = nli_scores.get("contradiction", 0.0)
            if contra >= 0.80 and best_word_overlap >= 0.25:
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
    elif (nli_scores and nli_scores.get("entailment", 0.0) >= 0.65) or (
        sem_scores and sem_scores.get("entailment", 0.0) >= 0.72 and best_word_overlap >= 0.20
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