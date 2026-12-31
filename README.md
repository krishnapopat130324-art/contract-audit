
# ⚖️ Contract Clause Audit System

> **A 100% local, zero-API-cost claim-level verification and hallucination-audit system for legal and commercial contracts.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-DeBERTa%20NLI-yellow)](https://huggingface.co/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-200%20Tests%20%7C%20100%25-brightgreen)]()

---

## 📌 Table of Contents

- [Why This Exists](#-why-this-exists)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack-100-free--local)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
- [Benchmark & Evaluation Results](#-benchmark--evaluation-results)
- [Demo Mixed Mode](#-demo-mixed-mode)
- [Honest Limitations & Generalization Boundaries](#-honest-limitations--generalization-boundaries)
- [Why Not Use Existing Tools?](#-why-not-use-existing-tools)
- [Resume Bullet](#-resume-bullet)
- [License](#-license)

---

## 🧠 Why This Exists

Standard RAG (Retrieval-Augmented Generation) chatbots answer questions about documents without proving them. In **legal, rental, freelance, employment, loan, and insurance contracts**, a single hallucinated number or invented clause can cause real financial or legal harm.

This system adds a **claim-level audit layer** on top of local document retrieval:

1. **Parses** numbered or unnumbered contract PDFs (including Preamble/Parties `0.0` and OCR fallback for scanned pages).
2. **Retrieves** top matching clauses using TF-IDF + cosine similarity with dynamic `top_k` for large documents.
3. **Splits** model answers into atomic claims (abbreviation-safe for `Rs.`, `Mr.`, `Ms.`, dates).
4. **Verifies** each claim (`FACTUAL` / `HALLUCINATED` / `UNVERIFIABLE`) using:
   - **Topic-Grounded Abstention Gate:** if the topic is not covered anywhere in the contract (e.g., Wi-Fi, pool, pets, maternity, grace period), force `UNVERIFIABLE`.
   - **Targeted Unit-Aware Number Mismatch:** catches wrong numbers on the same topic/unit (`Rs. 500/day` vs `Rs. 1,000/day`, `14 days` invoice vs `30 days`, `90 days` warranty vs `180 days`, `2 years` vs `5 years`).
   - **Temporal Polarity Contradiction:** catches `"before payment"` vs `"upon full payment"`.
   - **Negation / Double-Negation / Conditional `without ...` Handling:** handles `not ... without`, `without prior written consent`, `without cause`, etc.
   - **Paraphrase Normalization:** `two months` ↔ `60 days`, dates, currency.
   - **Cross-Clause Context Pooling.**
   - **Lightweight Semantic NLI** (`cross-encoder/nli-deberta-v3-xsmall`) in Fast Mode.
   - **Optional Deep NLI** (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`).
5. **Flags** `UNVERIFIABLE` claims for manual review instead of guessing.
6. **Detects** red-flag clauses (penalties, deposit forfeiture, exclusions, no-notice restrictions).

---

## 🏗 System Architecture

```text
┌─────────────────────┐
│  Contract PDF(s)    │  (Numbered / Unnumbered / Scanned OCR)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   parse.py          │  pdfplumber + pypdfium2 + pytesseract
│   Clause Chunking   │  Captures Preamble 0.0 + X.Y clauses + 900-char chunks
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   retrieve.py       │  TF-IDF + Cosine Similarity (dynamic top_k 5–12)
│   Hybrid Retrieval  │  Clause categorization + Red-Flag Detector
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   decompose.py      │  Abbreviation-safe atomic claim splitter
│   + Ollama (opt.)   │  Optional llama3.2:3b generation
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   verify.py         │  Topic Abstention + Unit Number + Negation
│   Claim Auditor     │  + Paraphrase + Temporal + Lightweight/Deep NLI
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│   app.py            │  Streamlit Light Dashboard + JSON Audit Report
└─────────────────────┘
```

---

## ✨ Key Features

- **Multi-Contract Support:** 5 contract types included (Rental, Software/NDA, Employment, Loan, Health Insurance) + parse/select any new PDF in `data/contracts/`.
- **OCR + Unnumbered Fallback:** `pypdfium2` + `pytesseract` for scanned pages; paragraph/sentence splitter for unnumbered contracts.
- **Preamble & Parties Capture (`0.0`):** preserves party names, company names, and agreement dates before clause 1.1.
- **Large PDF Handling:** clauses auto-chunked (`MAX_CHUNK_CHARS=900`) + dynamic `top_k` (5–12).
- **Fast Mode with Topic Abstention + Lightweight Semantic NLI:** 39.28s for 200 tests on CPU.
- **Deep NLI Toggle:** optional full DeBERTa-v3-base NLI for maximum recall.
- **Optional Local LLM:** Ollama `llama3.2:3b` for generative answers (100% offline).
- **Red Flag Detector:** HIGH/MEDIUM risk flags for penalties, deposit forfeiture, exclusions, no-notice restrictions.
- **Trust Score (0–100%)** + JSON Audit Report download.
- **Category Breakdown Chart** in Streamlit.

---

## 🛠 Tech Stack (100% Free / Local)

| Layer | Tool |
|---|---|
| PDF Parsing | `pdfplumber`, `pypdfium2`, `pytesseract`, Pillow |
| Retrieval | scikit-learn TF-IDF + cosine similarity |
| Claim Splitting | Abbreviation-safe custom rule splitter |
| Verification | Topic abstention + targeted unit-number + temporal/negation/paraphrase rules + lightweight NLI + optional Deep NLI |
| Lightweight NLI | `cross-encoder/nli-deberta-v3-xsmall` |
| Deep NLI | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` |
| Optional LLM | Ollama (`llama3.2:3b`, `nomic-embed-text`) |
| Demo UI | Streamlit (custom light institutional dashboard) |
| Evaluation | Custom Python (`eval/run_eval.py`) |

**Total API Cost:** ₹0 / $0 — everything runs locally offline.

---

## 📁 Project Structure

```text
contract-audit/
├── data/
│   ├── contracts/
│   │   ├── contract1.pdf   # Rental Agreement (23 clauses incl. Preamble)
│   │   ├── contract2.pdf   # Software Dev & NDA (15 clauses incl. Preamble)
│   │   ├── contract3.pdf   # Employment Agreement (15 clauses incl. Preamble)
│   │   ├── contract4.pdf   # Loan Agreement (11 clauses incl. Preamble)
│   │   └── contract5.pdf   # Health Insurance Policy (13 clauses incl. Preamble)
│   ├── clauses_contract1.json
│   ├── clauses_contract2.json
│   ├── clauses_contract3.json
│   ├── clauses_contract4.json
│   ├── clauses_contract5.json
│   └── clauses.json
├── eval/
│   ├── test_set.json             # 200 labeled cases across 5 contracts
│   ├── generate_200_tests.py     # Regenerates test_set.json
│   ├── run_eval.py               # Fast Mode + Deep NLI evaluation
│   └── eval_results.json         # Full benchmark report
├── src/
│   ├── parse.py                  # PDF → structured clauses + OCR fallback
│   ├── retrieve.py               # TF-IDF retrieval + red flags + categories
│   ├── decompose.py              # Abbreviation-safe claim splitting + Ollama
│   ├── verify.py                 # Claim-level verification engine + NLI
│   └── app.py                    # Streamlit light dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/krishnapopat130324-art/contract-audit.git
cd contract-audit
```

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit pdfplumber pypdfium2 pytesseract pillow scikit-learn transformers torch sentencepiece pypdf rank-bm25 pydantic requests
```

### 4. Optional: Install Tesseract OCR (for scanned PDFs only)

- **Windows:** Download the installer from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki).
- **Linux:**

  ```bash
  sudo apt install tesseract-ocr
  ```

- **macOS:**

  ```bash
  brew install tesseract
  ```

### 5. Optional: Ollama local LLM (for generative answers)

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

---

## 🚀 How to Run

### Step 1. Parse all 5 contracts

Run these commands from the project root:

```cmd
python src\parse.py data\contracts\contract1.pdf
python src\parse.py data\contracts\contract2.pdf
python src\parse.py data\contracts\contract3.pdf
python src\parse.py data\contracts\contract4.pdf
python src\parse.py data\contracts\contract5.pdf
```

### Step 2. Run the 200-test evaluation

Runs Fast Mode and the 25-sample Deep NLI evaluation:

```cmd
python eval\run_eval.py
```

### Step 3. Launch the Streamlit dashboard

```bash
streamlit run src/app.py
```

Open **http://localhost:8501** in your browser.

### Step 4. Optional: Regenerate the 200-test benchmark

```cmd
python eval\generate_200_tests.py
```

---

## 📊 Benchmark & Evaluation Results

### 1. Fast Mode + Topic Abstention + Lightweight Semantic NLI

**Evaluation set:** 200 tests across 5 contracts.

| Metric | Score |
|---|---:|
| Total tests | 200 |
| Contracts tested | contract1–contract5 (5 types) |
| Overall verdict accuracy | 100.0% |
| Hallucination catch rate | 100.0% |
| Factual accuracy | 100.0% |
| Unverifiable accuracy | 100.0% |
| False alarm rate on factual | 0.0% |
| Failed cases | 0 / 200 |
| Runtime | 39.28 sec (CPU) |

### 2. Deep NLI Mode (DeBERTa-v3-base)

**Evaluation set:** 25-sample test.

| Metric | Score |
|---|---:|
| Total tests | 25 |
| Overall verdict accuracy | 100.0% |
| Hallucination catch rate | 100.0% |
| Factual accuracy | 100.0% |
| Unverifiable accuracy | 100.0% |
| False alarm rate | 0.0% |
| Runtime | 112.51 sec (CPU) |

**Detailed JSON report:** `eval/eval_results.json`

---

## 🧪 Demo Mixed Mode

In the Streamlit sidebar:

1. Tick **"Simulate Mixed Answer (FACTUAL + HALLUCINATED + UNVERIFIABLE)"**.
2. Click **Run Audit**.

The demo produces all three verdict types in one output:

| Claim | Example | Verdict |
|---|---|---|
| Claim 1 | Clause 3.1 rent | 🟢 `FACTUAL` (Confidence 0.99) |
| Claim 2 | Fake "painting penalty of Rs. 10,000" | 🔴 `HALLUCINATED` (Number mismatch: `[10000]` not in best evidence) |
| Claim 3 | Fake "free parking and high-speed Wi-Fi" | 🟠 `UNVERIFIABLE` (Topic not covered anywhere in contract) |

**Trust Score:** 33.3%

---

## ⚠️ Honest Limitations & Generalization Boundaries

- The reported benchmark scores apply to the included 200-case evaluation set and the separate 25-sample Deep NLI evaluation; they do not establish 100% accuracy on unseen contracts or real-world legal documents.
- Contract wording, formatting, OCR quality, clause references, and cross-clause dependencies can affect retrieval and verification.
- NLI models and rule-based checks can make mistakes, especially with complex legal language, exceptions, jurisdiction-specific terms, and subtle contextual dependencies.
- `UNVERIFIABLE` means the system did not find sufficient supporting evidence in the processed contract; it does not necessarily mean the claim is false.
- Red-flag detection is an aid for review, not a legal risk assessment or substitute for advice from a qualified legal professional.
- The system is an audit-support tool, not a lawyer and not a replacement for professional legal review.

---

## 🆚 Why Not Use Existing Tools?

| Tool | What it does | Our differentiation |
|---|---|---|
| **HalluXAI** | General claim-level hallucination detection (Wikipedia + Mistral 7B) | Narrow contract audit + Topic Abstention Gate + targeted unit-number + lightweight semantic NLI + explicit `UNVERIFIABLE` refusal + red-flag audit |
| **AuditNLG** | General trustworthiness audit (factuality/safety/constraints) | Deep contract scenario + JSON audit report + Streamlit demo + OCR/unnumbered fallback |
| **groundrails** | Deterministic lexical matching | Adds numeric/negation/paraphrase rules + topic abstention + lightweight & deep NLI + cross-clause pooling |
| **Standard RAG** | Retrieves + generates answers | Audits every claim after generation and blocks unsupported claims |


---

## Author

KRISHNA POPAT
