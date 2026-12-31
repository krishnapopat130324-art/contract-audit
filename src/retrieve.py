import json
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CLAUSES_PATH = Path("data/clauses.json")

CATEGORY_KEYWORDS = {
    "Payment & Rent": ["rent", "payment", "deposit", "late fee", "due", "monthly", "invoice", "fee", "interest", "salary", "premium", "loan", "penalty"],
    "Termination & Notice": ["terminate", "notice", "vacate", "breach", "default", "cancel", "probation"],
    "Scope & Property": ["premises", "residential", "sublet", "commercial", "property", "work", "scope", "position", "duties"],
    "Maintenance & Warranty": ["repair", "maintenance", "damage", "warranty", "defect"],
    "Confidentiality & IP": ["confidential", "source code", "intellectual property", "ownership", "library", "trade secret", "non-compete"],
    "Insurance & Coverage": ["coverage", "hospitalization", "exclusion", "claim", "policy", "insurance"],
    "Liability & Dispute": ["liable", "liability", "damages", "jurisdiction", "laws", "dispute"],
}


def load_clauses(path=None):
    p = Path(path) if path else CLAUSES_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def classify_clause(text: str) -> str:
    t = text.lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(k in t for k in kws):
            return cat
    return "General"


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def hybrid_search(query: str, clauses, top_k=None):
    if not clauses:
        return []
    if top_k is None:
        # Dynamic top_k for large legal PDFs
        top_k = max(5, min(12, len(clauses) // 4))

    docs = [clean_text(c["text"]) for c in clauses]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(docs + [query])
    scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    results = []
    for c, score in zip(clauses, scores):
        results.append({
            "clause_id": c["clause_id"],
            "page": c["page"],
            "text": clean_text(c["text"]),
            "category": classify_clause(c["text"]),
            "score": round(float(score), 4),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def detect_red_flags(clauses):
    flags = []
    for c in clauses:
        txt = c["text"].lower()
        if any(k in txt for k in ["late fee", "penalty", "interest", "prepayment fee"]):
            flags.append({
                "clause_id": c["clause_id"],
                "risk": "HIGH",
                "reason": "Penalty / late fee / interest clause detected",
                "text": c["text"],
            })
        if any(k in txt for k in ["without prior notice", "without cause", "immediately due", "non-compete"]):
            flags.append({
                "clause_id": c["clause_id"],
                "risk": "MEDIUM",
                "reason": "No-notice / without-cause / restriction clause detected",
                "text": c["text"],
            })
        if any(k in txt for k in ["deduct", "forfeit", "excluded", "not covered"]):
            flags.append({
                "clause_id": c["clause_id"],
                "risk": "HIGH",
                "reason": "Deduction / forfeiture / exclusion risk",
                "text": c["text"],
            })
    return flags