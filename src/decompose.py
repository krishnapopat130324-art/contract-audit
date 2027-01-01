import re
import requests

OLLAMA_GEN_URL = "http://localhost:11434/api/generate"
GEN_MODEL = "llama3.2:3b"

ABBREV = {"rs", "mr", "mrs", "ms", "dr", "no", "vs", "etc", "i.e", "e.g"}


def fast_split_claims(answer: str):
    protected = answer
    for abbr in ABBREV:
        protected = re.sub(
            rf"\b{re.escape(abbr)}\.",
            f"{abbr}<DOT>",
            protected,
            flags=re.IGNORECASE,
        )

    # Split on sentence punctuation, newlines, semicolons, and compound "and also" / ", and "
    protected = re.sub(r",\s+and\s+also\s+", ". ", protected, flags=re.IGNORECASE)
    protected = re.sub(r",\s+and\s+", ". ", protected, flags=re.IGNORECASE)
    protected = re.sub(r"\band\s+also\s+", ". ", protected, flags=re.IGNORECASE)

    parts = re.split(r"(?<=[.!?])\s+|\n+|;\s*", protected.strip())
    claims = []
    for p in parts:
        p = p.replace("<DOT>", ".")
        p = re.sub(r"^\s*[-*\d.)]+\s*", "", p).strip()
        if len(p) > 8:
            claims.append(p)
    return claims


def call_llm(prompt: str, temperature: float = 0.0, timeout: int = 45):
    try:
        resp = requests.post(
            OLLAMA_GEN_URL,
            json={
                "model": GEN_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 120},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()
    except Exception:
        return ""


def decompose_answer(answer: str, use_llm: bool = False):
    if not use_llm:
        return fast_split_claims(answer)
    prompt = f"""Split into atomic claims, one per line, no bullets, nothing else:
{answer}
"""
    raw = call_llm(prompt)
    lines = [
        re.sub(r"^\s*[-*\d.)]+\s*", "", ln).strip()
        for ln in raw.splitlines()
        if ln.strip()
    ]
    return lines if lines else fast_split_claims(answer)