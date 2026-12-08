"""Cited answers: ask a question, get an answer with checkable citations.

The interface keeps the promise of the project visible: every claim links to the
document and page it came from, and "not in the documents" is a first class
answer rather than a failure state.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import cited

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Cited answers", page_icon="📎", layout="wide")


@st.cache_resource(show_spinner="Loading index and embeddings")
def load_engine():
    chunks = cited.load_chunks()
    by_id = {c.chunk_id: c for c in chunks}
    return chunks, by_id, cited.HybridRetriever(chunks)


def load_metrics():
    path = ROOT / "results" / "eval_results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


chunks, by_id, engine = load_engine()
metrics = load_metrics()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Cited answers")
st.caption(
    f"{len(chunks):,} chunks from {len({c.doc_id for c in chunks})} documents. "
    "Every answer must cite a passage, and the system says so when the documents do not contain the answer."
)

with st.sidebar:
    st.subheader("Measured quality")
    if metrics:
        r = metrics["retrieval"]
        st.metric("Hybrid recall at 5", f"{r['hybrid']['recall@5']:.2f}")
        st.metric("Hybrid MRR", f"{r['hybrid']['mrr']:.3f}")
        st.metric("Answer accuracy", f"{metrics['answers']['accuracy']:.0%}")
        st.metric("Refuses out of domain", f"{metrics['ood']['refusal_rate']:.0%}")
        st.caption("Numbers come from the benchmark of verified questions, not from spot checks.")
    else:
        st.info("Run scripts/run_eval.py to populate measured quality.")

    st.divider()
    st.subheader("Settings")
    k = st.slider("Passages given to the model", 2, 8, 4)
    show_chunks = st.toggle("Show retrieved passages", value=True)

examples = [
    "How does the position of relevant information in the context affect model performance?",
    "What is the difference between retrieval augmented generation and a closed book model?",
    "Why do dense retrievers struggle on out of domain benchmarks?",
    "What does AfriSpeech show about accents in speech recognition?",
]
cols = st.columns(4)
for col, ex in zip(cols, examples):
    if col.button(ex[:38] + "…", use_container_width=True):
        st.session_state.pending = ex

question = st.text_input("Question", value=st.session_state.pop("pending", ""),
                         placeholder="Ask something the documents should answer")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving and answering"):
        out = cited.answer_question(question.strip(), engine, k=k)
    st.session_state.history.insert(0, out)

for out in st.session_state.history[:5]:
    st.divider()
    st.markdown(f"**Q:** {out['question']}")
    if out["refused"]:
        st.warning(
            f"Not in the documents. Gate: {out['gate']}, best similarity {out['confidence']}. "
            "The system refuses rather than guessing."
        )
    else:
        st.markdown(out["answer"])
        if out["citations"]:
            st.caption("Sources: " + " · ".join(out["citations"]))
        else:
            st.warning("Answer returned without a citation, which should not happen.")
    if show_chunks and out["chunks"]:
        with st.expander(f"Retrieved passages ({len(out['chunks'])})"):
            for cid in out["chunks"]:
                c = by_id[cid]
                st.markdown(f"**{c.doc_id} p.{c.page}** · `{cid}` · {c.n_chars} chars")
                st.code(c.text[:900], language=None)
