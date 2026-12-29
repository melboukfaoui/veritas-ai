"""Streamlit demo:  make demo  (or  streamlit run demo/app.py)."""

from __future__ import annotations

import os

import streamlit as st

from veritas.pipeline import Veritas

st.set_page_config(page_title="Veritas", layout="wide")

EXAMPLE_CLAIM = "The company increased its revenue by 25% in 2025."
EXAMPLE_DOCS = "2024 revenue was $100 million.\n---\n2025 revenue was $110 million."
COLORS = {"SUPPORTED": "green", "CONTRADICTED": "red", "NOT_ENOUGH_INFO": "gray"}


@st.cache_resource
def engine(with_corpus: bool) -> Veritas:
    return Veritas.load(os.environ.get("VERITAS_MODEL_DIR", "models"), with_corpus=with_corpus)


st.title("Veritas")
st.caption("Evidence-grounded claim verification: retrieve, read, compute, decide, or abstain.")

source = st.radio("Evidence", ["My documents", "SciFact corpus (5,183 abstracts)"], horizontal=True)
claim = st.text_input("Claim", EXAMPLE_CLAIM)
docs_text = ""
if source == "My documents":
    docs_text = st.text_area(
        "Documents (separate with a line containing ---)", EXAMPLE_DOCS, height=150
    )

if st.button("Verify", type="primary") and claim.strip():
    with st.spinner("Verifying..."):
        if source == "My documents":
            parts = [p.strip() for p in docs_text.split("\n---\n") if p.strip()]
            docs = {f"doc{i + 1}": p for i, p in enumerate(parts)}
            v = engine(False).verify_against(claim, docs)
        else:
            v = engine(True).verify(claim)

    label = v.label.replace("_", " ")
    st.markdown(f"## :{COLORS[v.label]}[{label}]")
    cols = st.columns(3)
    cols[0].metric("Confidence", f"{v.confidence:.0%}")
    cols[1].metric("Decided by", v.decided_by)
    cols[2].metric("Searches", sum(s.action == "search+read" for s in v.trace))
    if v.abstained:
        st.info("The model was not confident enough, so it abstained instead of guessing.")
    if v.calculation:
        st.code(v.calculation)

    st.subheader("Evidence")
    if not v.evidence:
        st.write("No sentence strongly supports or contradicts the claim.")
    for e in v.evidence:
        st.markdown(f"**{e.doc_id}** · {e.relation} ({e.score:.2f})  \n> {e.text}")

    st.subheader("Agent trace")
    for i, s in enumerate(v.trace, 1):
        conf = f" → confidence {s.confidence:.2f}" if s.confidence is not None else ""
        docs = f" · read {', '.join(s.new_docs)}" if s.new_docs else ""
        st.markdown(f"{i}. `{s.action}` {s.detail}{docs}{conf}")

    with st.expander("Class probabilities"):
        st.json(v.probabilities)
