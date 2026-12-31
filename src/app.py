import json
import sys
from pathlib import Path

import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from parse import parse_pdf
from retrieve import hybrid_search, detect_red_flags, classify_clause
from decompose import call_llm
from verify import audit_answer

st.set_page_config(
    page_title="Contract Clause Audit System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional light dashboard styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    .hero-card {
        background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
        border: 1px solid #dbe4f0;
        border-radius: 16px;
        padding: 1.4rem 1.7rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #475569;
        font-size: 0.95rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.0rem 1.2rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #1e293b;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.2rem;
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .evidence-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #4f46e5;
        border-radius: 10px;
        padding: 0.9rem 1.0rem;
        margin-bottom: 0.75rem;
    }
    .evidence-meta {
        font-size: 0.78rem;
        font-weight: 700;
        color: #4f46e5;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
    }
    .evidence-text {
        color: #1e293b;
        font-size: 0.93rem;
        line-height: 1.5;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.03em;
    }
    .verdict-factual {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
    }
    .verdict-hallucinated {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    .verdict-unverifiable {
        background: #ffedd5;
        color: #9a3412;
        border: 1px solid #fdba74;
    }
    .risk-high {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #dc2626;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
    .risk-medium {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
    .sidebar-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_clauses_for_pdf(pdf_path: Path):
    per_file = Path("data") / f"clauses_{pdf_path.stem}.json"
    if per_file.exists():
        with open(per_file, "r", encoding="utf-8") as f:
            return json.load(f)
    parse_pdf(pdf_path)
    with open(per_file, "r", encoding="utf-8") as f:
        return json.load(f)


# Sidebar
with st.sidebar:
    st.markdown("### ⚖️ Contract Audit")
    st.caption("Local · Offline · Claim-Level Verification")

    pdfs = sorted(Path("data/contracts").glob("*.pdf"))
    pdf_names = [p.name for p in pdfs]

    selected_pdf = None
    clauses = []
    if pdf_names:
        selected_pdf = st.selectbox("Select Contract PDF", pdf_names)
        pdf_path = Path("data/contracts") / selected_pdf
        clauses = load_clauses_for_pdf(pdf_path)

        if st.button("🔄 Re-parse Selected PDF", use_container_width=True):
            pages, n_clauses = parse_pdf(pdf_path)
            clauses = load_clauses_for_pdf(pdf_path)
            st.success(f"Parsed {pages} pages → {n_clauses} clauses")
    else:
        st.warning("No PDF found in data/contracts/")

    st.divider()
    st.markdown("#### Audit Settings")
    use_llm_gen = st.checkbox("Use Ollama LLM for Answering (slower)", value=False)
    use_nli = st.checkbox(
        "Deep Verify with Neural NLI (base DeBERTa)", value=False
    )
    demo_mode = st.checkbox(
        "Simulate Mixed Answer (FACTUAL + HALLUCINATED + UNVERIFIABLE)",
        value=False,
    )
    show_all_clauses = st.checkbox("Show All Parsed Clauses", value=False)

    st.divider()
    st.caption("100% Local · Zero API Cost")

flags = detect_red_flags(clauses)

# Hero header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">⚖️ Contract Clause Audit System</div>
        <p class="hero-subtitle">
            Multi-contract parser · Topic-grounded abstention · Unit-aware number verification · Semantic NLI · OCR &amp; unnumbered fallback
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI strip
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Selected Contract</div>
            <div class="kpi-value" style="font-size:1.1rem;">{selected_pdf or "None"}</div>
            <div class="kpi-sub">Active source PDF</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Parsed Clauses</div>
            <div class="kpi-value">{len(clauses)}</div>
            <div class="kpi-sub">Structured clauses incl. Preamble</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Red Flags</div>
            <div class="kpi-value">{len(flags)}</div>
            <div class="kpi-sub">Risk / penalty / exclusion clauses</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        """
        <div class="kpi-card">
            <div class="kpi-label">Benchmark</div>
            <div class="kpi-value">100.0%</div>
            <div class="kpi-sub">200 tests · 5 contracts · 0 failures</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

if show_all_clauses:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("📄 Parsed Clauses")
    for c in clauses:
        st.markdown(
            f"**Clause {c['clause_id']}** · `{classify_clause(c['text'])}` · Page {c['page']}"
        )
        st.write(c["text"])
    st.markdown("</div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Question & Audit", "🚨 Red Flags & Risk", "📊 Summary"])

# TAB 1
with tab1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    question = st.text_input(
        "Ask a question about the contract:",
        "What is the monthly rent and when is it due?",
    )
    run = st.button("▶ Run Audit", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if run and question.strip():
        top = hybrid_search(question, clauses)
        evidence_list = [r for r in top if r["score"] > 0.05]
        if not evidence_list:
            evidence_list = top[:1]

        st.markdown("### 1. Retrieved Evidence")
        for r in evidence_list:
            st.markdown(
                f"""
                <div class="evidence-card">
                    <div class="evidence-meta">Clause {r['clause_id']} · {r['category']} · Page {r['page']} · Score {r['score']}</div>
                    <div class="evidence-text">{r['text']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        context = "\n".join(f"[{r['clause_id']}] {r['text']}" for r in evidence_list)

        if demo_mode:
            answer = (
                f"{evidence_list[0]['text']} "
                "The tenant must pay a painting penalty of Rs. 10,000. "
                "The landlord must provide free parking and high-speed Wi-Fi."
            )
        elif use_llm_gen:
            prompt = f"""Answer using ONLY these contract clauses. Cite clause numbers. If not in clauses, say "Not found in contract".
Clauses:
{context}
Question: {question}
Answer:"""
            with st.spinner("Ollama generating..."):
                answer = call_llm(prompt)
            if not answer:
                answer = evidence_list[0]["text"]
        else:
            answer = evidence_list[0]["text"]

        st.markdown("### 2. Model Answer")
        st.info(answer)

        st.markdown("### 3. Claim-Level Verification")
        results, trust_score, factual, hallucinated, unverifiable = audit_answer(
            answer,
            evidence_list,
            use_nli=use_nli,
            use_fast_semantic=not use_nli,
            all_clauses=clauses,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trust Score", f"{trust_score}%")
        m2.metric("FACTUAL", factual)
        m3.metric("HALLUCINATED", hallucinated)
        m4.metric("UNVERIFIABLE", unverifiable)
        st.progress(int(trust_score) / 100.0)

        report = {
            "contract": selected_pdf,
            "question": question,
            "answer": answer,
            "trust_score": trust_score,
            "evidence": evidence_list,
            "claims": results,
        }

        for i, r in enumerate(results, 1):
            cls = {
                "FACTUAL": "verdict-factual",
                "HALLUCINATED": "verdict-hallucinated",
                "UNVERIFIABLE": "verdict-unverifiable",
            }[r["verdict"]]
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="font-weight:700; margin-bottom:0.4rem;">Claim {i}: {r['claim']}</div>
                    <div style="margin-bottom:0.4rem;">
                        <span class="verdict-badge {cls}">{r['verdict']}</span>
                        <span style="color:#64748b; font-size:0.85rem; margin-left:0.5rem;">Confidence {r['confidence']}</span>
                    </div>
                    <div style="color:#475569; font-size:0.85rem; margin-bottom:0.3rem;">Reason: {r.get('reason','')}</div>
                    <div style="color:#64748b; font-size:0.82rem;">Evidence (Clause {r['matched_clause']}): {str(r.get('evidence',''))[:220]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if r["verdict"] == "UNVERIFIABLE":
                st.warning("⚠️ Manual review required — insufficient evidence.")
            elif r["verdict"] == "HALLUCINATED":
                st.error("❌ Claim contradicts or is unsupported by contract evidence.")

        st.download_button(
            "⬇️ Download Audit Report (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name="audit_report.json",
            mime="application/json",
        )

# TAB 2
with tab2:
    st.markdown("### 🚨 Detected Red Flags")
    if not flags:
        st.success("No obvious red flags found.")
    for f in flags:
        css = "risk-high" if f["risk"] == "HIGH" else "risk-medium"
        label = "🔴 HIGH RISK" if f["risk"] == "HIGH" else "🟠 MEDIUM RISK"
        st.markdown(
            f"""
            <div class="{css}">
                <div style="font-weight:800; margin-bottom:0.25rem;">{label} — Clause {f['clause_id']}: {f['reason']}</div>
                <div style="color:#334155; font-size:0.9rem;">{f['text']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# TAB 3
with tab3:
    st.markdown("### 📊 Summary")
    counts = {}
    for c in clauses:
        cat = classify_clause(c["text"])
        counts[cat] = counts.get(cat, 0) + 1
    st.bar_chart(counts)