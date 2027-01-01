
# ⚖️ Contract Clause Audit System

> **A 100% local, zero-API-cost claim-level verification and hallucination-audit system for legal and commercial contracts.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-DeBERTa%20NLI-yellow)](https://huggingface.co/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Held--Out%20Evaluation-91.4%25-brightgreen)](#-benchmark--evaluation-results)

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
- [Author](#author)

---

## 🧠 Why This Exists

Standard RAG (Retrieval-Augmented Generation) systems retrieve information from documents and generate responses without necessarily verifying every individual claim against the original source.

In **legal, rental, freelance, employment, loan, insurance, and consulting contracts**, an invented financial amount, incorrect duration, or unsupported contractual obligation can have serious consequences.

The Contract Clause Audit System introduces a **claim-level verification layer** that evaluates generated statements against contractual evidence.

The system follows this workflow:

1. **Parses** numbered and unnumbered contract PDFs, including preamble and party information, long-clause chunking, and OCR fallback for scanned documents.

2. **Retrieves** relevant contractual clauses using TF-IDF and cosine similarity with dynamic `top_k` selection.

3. **Decomposes** generated responses into smaller atomic claims using an abbreviation-safe and compound-claim splitter.

4. **Verifies** each claim using three possible verdicts:

   - `FACTUAL` — Supported by contractual evidence.
   - `HALLUCINATED` — Contradicted by the available contractual evidence or introduces unsupported factual details.
   - `UNVERIFIABLE` — Insufficient relevant evidence exists to establish the claim.

5. **Flags** uncertain claims for manual review instead of forcing a potentially unreliable answer.

6. **Detects** potentially risky contractual provisions, including penalties, deposit forfeiture, exclusions, and no-notice restrictions.

### General ML/NLP Verification Components

The v2 verifier uses general-purpose components and rules rather than fixed topic or paraphrase lookup maps.

- **Dense Semantic Embeddings:** Uses `sentence-transformers/all-MiniLM-L6-v2` for semantic representations.
- **Compound Number-Word Parsing:** Converts written numbers into numeric values, such as `eighty-five thousand` → `85000`.
- **Duration Normalization:** Converts durations into comparable units, including `1 week = 7 days` and `1 year = 365 days`, with a ±2-day tolerance.
- **Compound Claim Splitting:** Handles compound constructions involving `, and <Subject>`, `while`, and `but`.
- **Content-Token Topic Abstention:** Checks whether relevant content topics exist in the contract while excluding pure digits to prevent clause numbers from falsely matching invented amounts.
- **Negation and Conditional Handling:** Evaluates negation and conditional constructions, including `without`.
- **Lightweight NLI:** Uses `cross-encoder/nli-deberta-v3-xsmall`.
- **Optional Deep NLI:** Uses `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c`.
- **Cross-Clause Context Pooling:** Combines relevant evidence from multiple clauses when necessary.

---

## 🏗 System Architecture

```text
┌────────────────────────────┐
│       Contract PDF(s)      │
│ Numbered / Unnumbered / OCR│
└──────────────┬─────────────┘
               ▼
┌────────────────────────────┐
│          parse.py          │
│ PDF Extraction + OCR       │
│ Clause Parsing + Chunking  │
└──────────────┬─────────────┘
               ▼
┌────────────────────────────┐
│         retrieve.py        │
│ TF-IDF + Cosine Similarity │
│ Dynamic top_k Retrieval    │
│ Clause Categories + Flags │
└──────────────┬─────────────┘
               ▼
┌────────────────────────────┐
│        decompose.py        │
│ Atomic Claim Splitting     │
│ Optional Ollama LLM        │
└──────────────┬─────────────┘
               ▼
┌────────────────────────────┐
│          verify.py         │
│ Semantic Embeddings        │
│ Number & Duration Parsing  │
│ Topic-Based Abstention     │
│ Compound Claim Analysis    │
│ Lightweight / Deep NLI     │
└──────────────┬─────────────┘
               ▼
┌────────────────────────────┐
│           app.py           │
│ Streamlit Dashboard        │
│ Claim-Level Audit Results  │
│ Trust Score + JSON Report  │
└────────────────────────────┘
```

---

## ✨ Key Features

- **Multi-Contract Support:** Includes Rental, Software/NDA, Employment, Loan, Health Insurance, and Independent Consulting contracts.
- **Held-Out Evaluation:** Uses `contract6.pdf`, an Independent Consulting Agreement, as a separate unseen-contract evaluation set.
- **PDF Parsing:** Extracts numbered and unnumbered contractual provisions.
- **OCR Fallback:** Uses `pypdfium2` and `pytesseract` for scanned documents.
- **Preamble and Parties Capture:** Preserves information appearing before numbered clauses.
- **Large PDF Handling:** Automatically chunks lengthy clauses and uses dynamic retrieval.
- **Semantic Retrieval:** Uses TF-IDF, cosine similarity, and dense embeddings.
- **Atomic Claim Verification:** Separates compound statements into smaller claims for individual evaluation.
- **Number Normalization:** Supports compound written numbers and numeric comparisons.
- **Duration Normalization:** Converts durations into comparable units.
- **Topic-Based Abstention:** Identifies claims whose subject matter is not supported by the contract.
- **NLI Verification:** Supports lightweight and optional Deep NLI evaluation.
- **Red Flag Detection:** Identifies potentially risky provisions involving penalties, deposit forfeiture, exclusions, and notice restrictions.
- **Trust Score:** Displays an overall audit score.
- **JSON Audit Report:** Provides downloadable structured evaluation results.
- **Category Breakdown:** Displays contract analysis information through the Streamlit dashboard.
- **Dynamic Benchmark Dashboard:** Reads evaluation results from `eval/eval_results.json` rather than relying on hardcoded benchmark values.

---

## 🛠 Tech Stack (100% Free / Local)

| Layer | Technology |
|---|---|
| Programming Language | Python |
| PDF Parsing | pdfplumber, pypdfium2 |
| OCR | pytesseract, Tesseract, Pillow |
| Retrieval | scikit-learn, TF-IDF, cosine similarity |
| Semantic Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Claim Splitting | Custom abbreviation-safe and compound-claim logic |
| Number Processing | General compound number-word parser |
| Duration Processing | Duration normalization and comparison |
| Lightweight NLI | cross-encoder/nli-deberta-v3-xsmall |
| Deep NLI | MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c |
| Optional LLM | Ollama, llama3.2:3b |
| Interface | Streamlit |
| Evaluation | Custom Python evaluation framework |
| Reporting | JSON |

**Total External API Cost:** ₹0 / $0 for the local evaluation and inference workflow.

---

## 📁 Project Structure

```text
contract-audit/
│
├── data/
│   ├── contracts/
│   │   ├── contract1.pdf
│   │   ├── contract2.pdf
│   │   ├── contract3.pdf
│   │   ├── contract4.pdf
│   │   ├── contract5.pdf
│   │   └── contract6.pdf
│   │
│   ├── clauses_contract1.json
│   ├── clauses_contract2.json
│   ├── clauses_contract3.json
│   ├── clauses_contract4.json
│   ├── clauses_contract5.json
│   ├── clauses_contract6.json
│   └── clauses.json
│
├── eval/
│   ├── test_set.json
│   ├── heldout_test_set.json
│   ├── blind_label_sheet.csv
│   ├── blind_label_sheet_labeled.csv
│   ├── blind_label_summary.json
│   ├── generate_200_tests.py
│   ├── run_eval.py
│   └── eval_results.json
│
├── src/
│   ├── parse.py
│   ├── retrieve.py
│   ├── decompose.py
│   ├── verify.py
│   └── app.py
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/krishnapopat130324-art/contract-audit.git
cd contract-audit
```

### 2. Create a Virtual Environment

**Windows:**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the main dependencies manually:

```bash
pip install streamlit pdfplumber pypdfium2 pytesseract pillow scikit-learn sentence-transformers transformers torch sentencepiece pypdf rank-bm25 pydantic requests
```

### 4. Optional: Install Tesseract OCR

Required for scanned PDF documents.

- **Windows:** [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux:** `sudo apt install tesseract-ocr`
- **macOS:** `brew install tesseract`

### 5. Optional: Install Ollama

For optional local LLM generation:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

---

## 🚀 How to Run

### Step 1. Parse Contract Documents

Run the parser for the contract you want to process.

```bash
python src/parse.py data/contracts/contract1.pdf
```

Repeat for the other contracts as required.

### Step 2. Run Evaluation

```bash
python eval/run_eval.py
```

This runs the configured evaluation workflow, including the main regression suite, Deep NLI evaluation, and held-out evaluation.

### Step 3. Launch the Dashboard

```bash
streamlit run src/app.py
```

Open:

```text
http://localhost:8501
```

### Step 4. Regenerate the Main Test Dataset

```bash
python eval/generate_200_tests.py
```

---

## 📊 Benchmark & Evaluation Results

> **Evaluation methodology:** The reported results use general ML/NLP verification logic without test-ID-specific hardcoding. The main regression suite, Deep NLI sample, and held-out contract are controlled evaluation datasets. Their results should not be interpreted as proof of performance on arbitrary real-world legal contracts.

### 1. Main Regression Evaluation

**Dataset:** 200 claims across five contract types.

| Metric | Result |
|---|---:|
| Total claims | 200 |
| Contract types | 5 |
| Overall accuracy | **93.5%** |
| Abstention rate (`UNVERIFIABLE`) | **5.5%** |
| Logged failures | **13** |

### 2. Stratified Deep NLI Evaluation

**Model:** `DeBERTa-v3-base`

**Dataset:** 25 stratified claims.

| Metric | Result |
|---|---:|
| Total claims | 25 |
| Overall accuracy | **92.0%** |
| Abstention rate (`UNVERIFIABLE`) | **20.0%** |

### 3. Held-Out Unseen Contract Evaluation

**Dataset:** `contract6.pdf` — Independent Consulting Agreement.

The held-out evaluation contains 35 challenging claims.

| Metric | Result |
|---|---:|
| Total claims | 35 |
| Overall accuracy | **91.4%** |
| Abstention rate (`UNVERIFIABLE`) | **17.1%** |
| Logged failures | **3** |

**Per-category accuracy:**

| Claim Category | Accuracy |
|---|---:|
| Clear factual claims | **100.0%** |
| Hallucinated numbers | **100.0%** |
| Paraphrased facts | **100.0%** |
| Paraphrased contradictions | **100.0%** |
| Unverifiable topics | **75.0%** |
| Partially true compound claims | **66.7%** |

These category-level results highlight areas where the system performs well and where further improvements are needed, particularly topic abstention and partially true compound claims.

### 4. Blind Second-Labeler Agreement Check

**Dataset:** 20 hidden claims from `contract1`.

| Metric | Result |
|---|---:|
| Claims evaluated | 20 |
| Agreement | **19/20** |
| Agreement percentage | **95.0%** |
| Disagreements | **1** |

**Borderline disagreement:**

> "The tenant must pay an extra Rs. 5,000 pet deposit."

- First evaluation: `HALLUCINATED`
- Independent second reviewer: `UNVERIFIABLE`

The disagreement concerns whether an unsupported monetary obligation should be classified as hallucinated or whether the absence of a pet-related provision should result in an unverifiable verdict.

**Reviewer disclosure:** The blind second-label check was performed by an independent AI reviewer, not a practicing legal professional. This is an AI-to-AI agreement check, not human expert validation.

### Evaluation Artifacts

The repository includes:

| File | Purpose |
|---|---|
| `eval/test_set.json` | Main 200-claim regression dataset |
| `eval/heldout_test_set.json` | 35-claim held-out dataset |
| `eval/blind_label_sheet.csv` | Hidden claims for second-label review |
| `eval/blind_label_sheet_labeled.csv` | Independent reviewer labels |
| `eval/blind_label_summary.json` | Blind agreement summary |
| `eval/eval_results.json` | Consolidated evaluation results and logged failures |

**Failure transparency:** All 13 main regression failures and 3 held-out failures are retained in the evaluation results for further investigation.

---

## 🧪 Demo Mixed Mode

The Streamlit dashboard includes a mixed-answer demonstration to illustrate the three verdict categories.

In the dashboard:

1. Select the mixed-answer simulation option.
2. Click **Run Audit**.
3. Review the individual claim classifications and supporting evidence.

Example output:

| Claim | Example | Expected Verdict |
|---|---|---|
| Claim 1 | Contractually specified rent | `FACTUAL` |
| Claim 2 | Invented painting penalty of Rs. 10,000 | `HALLUCINATED` |
| Claim 3 | Unsupported free parking and high-speed Wi-Fi | `UNVERIFIABLE` |

The actual verdict depends on the evidence retrieved from the selected contract.

---


## 🆚 Why Not Use Existing Tools?

| Approach | Primary Function | Project Differentiation |
|---|---|---|
| Standard RAG | Retrieves document information and generates answers | Adds claim-level verification against contractual evidence |
| Lexical Matching | Compares text using word overlap | Adds semantic embeddings, number normalization, duration comparison, and NLI |
| General Hallucination Detection | Evaluates factual consistency | Focuses on contractual claims and explicit `UNVERIFIABLE` verdicts |
| Contract Clause Audit System | Contract-focused claim verification | Combines PDF parsing, OCR, retrieval, atomic claim decomposition, abstention, NLI, risk flags, and evaluation reporting |

---


## Author

**KRISHNA POPAT**


---
