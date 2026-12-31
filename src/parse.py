import json
import re
import sys
from pathlib import Path
import pdfplumber

DATA_DIR = Path("data/contracts")
OUT_PATH = Path("data/clauses.json")
MAX_CHUNK_CHARS = 900


def clean_text(text: str):
    text = re.sub(r"\bn(\d[\d,]*)\b", r"Rs. \1", text)
    text = re.sub(r"\s+\d+\.\s+[A-Z][A-Za-z\s&]+$", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS):
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, buf = [], []
    for s in sentences:
        buf.append(s)
        if len(" ".join(buf)) >= max_chars:
            chunks.append(" ".join(buf).strip())
            buf = []
    if buf:
        chunks.append(" ".join(buf).strip())
    return chunks


def ocr_page(pdf_path: str, page_num: int):
    try:
        import pypdfium2 as pdfium
        import pytesseract

        pdf = pdfium.PdfDocument(pdf_path)
        pdf_page = pdf[page_num - 1]
        bitmap = pdf_page.render(scale=2)
        pil_image = bitmap.to_pil()
        return pytesseract.image_to_string(pil_image)
    except Exception:
        return ""


def extract_pages(pdf_path: Path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < 20:
                ocr_text = ocr_page(str(pdf_path), i)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
            pages.append((i, text))
    return pages


def split_numbered_clauses(pages):
    clause_pattern = re.compile(r"^\s*(\d+\.\d+)\s+(.*)$")
    section_heading = re.compile(r"^\s*\d+\.\s+[A-Z][A-Za-z\s&]+$")
    clauses = []
    preamble_lines = []
    current_id = None
    current_page = None
    current_lines = []
    seen_clause = False

    def flush():
        nonlocal current_id, current_page, current_lines
        if current_id is not None:
            full_text = clean_text(" ".join(current_lines))
            parts = split_long_text(full_text)
            for idx, part in enumerate(parts, start=1):
                cid = current_id if len(parts) == 1 else f"{current_id}.{idx}"
                clauses.append({
                    "clause_id": cid,
                    "page": current_page,
                    "text": part,
                })

    for page_num, text in pages:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or section_heading.match(line):
                continue
            match = clause_pattern.match(line)
            if match:
                if not seen_clause:
                    preamble_text = clean_text(" ".join(preamble_lines))
                    if preamble_text:
                        clauses.append({
                            "clause_id": "0.0",
                            "page": 1,
                            "text": preamble_text,
                        })
                    seen_clause = True
                flush()
                current_id = match.group(1)
                current_page = page_num
                current_lines = [match.group(2).strip()]
            else:
                if not seen_clause:
                    preamble_lines.append(line)
                elif current_id is not None:
                    cleaned = clean_text(line)
                    if cleaned and "AGREEMENT" not in cleaned.upper():
                        current_lines.append(cleaned)

    flush()

    # If no numbered clauses at all, keep preamble as P1
    if not clauses and preamble_lines:
        clauses.append({
            "clause_id": "0.0",
            "page": 1,
            "text": clean_text(" ".join(preamble_lines)),
        })
    return clauses


def split_unnumbered_clauses(pages):
    clauses = []
    idx = 1
    for page_num, text in pages:
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
        for p in paras:
            if len(p) < 25 or "AGREEMENT" in p.upper():
                continue
            sentences = re.split(r"(?<=[.!?])\s+", clean_text(p))
            buf = []
            for s in sentences:
                buf.append(s)
                if len(" ".join(buf)) > 120:
                    for part in split_long_text(" ".join(buf)):
                        clauses.append({
                            "clause_id": f"P{idx}",
                            "page": page_num,
                            "text": clean_text(part),
                        })
                        idx += 1
                    buf = []
            if buf:
                for part in split_long_text(" ".join(buf)):
                    clauses.append({
                        "clause_id": f"P{idx}",
                        "page": page_num,
                        "text": clean_text(part),
                    })
                    idx += 1
    return clauses


def parse_pdf(pdf_path: Path):
    pages = extract_pages(pdf_path)
    clauses = split_numbered_clauses(pages)
    if len(clauses) < 3:
        clauses = split_unnumbered_clauses(pages)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    per_file = Path("data") / f"clauses_{pdf_path.stem}.json"
    with open(per_file, "w", encoding="utf-8") as f:
        json.dump(clauses, f, ensure_ascii=False, indent=2)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(clauses, f, ensure_ascii=False, indent=2)
    return len(pages), len(clauses)


def main():
    if len(sys.argv) > 1:
        pdf_path = Path(sys.argv[1])
    else:
        pdfs = sorted(DATA_DIR.glob("*.pdf"))
        if not pdfs:
            print("No PDF found in data/contracts/")
            return
        pdf_path = pdfs[0]
    pages, clauses = parse_pdf(pdf_path)
    print(f"Parsed {pdf_path} -> {pages} pages, {clauses} clauses -> {OUT_PATH}")


if __name__ == "__main__":
    main()