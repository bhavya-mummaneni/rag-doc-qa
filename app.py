"""Streamlit UI for the RAG document Q&A app.

Run:
    streamlit run app.py

Calls the retrieval and generation modules directly (no HTTP layer needed
for the local demo). Run `python -m src.ingest` first to build the index.
"""
import streamlit as st

from src import config
from src.generate import generate_answer
from src.retrieve import retrieve

# On a fresh deploy (Streamlit Community Cloud, Hugging Face Spaces, ...)
# there is no persisted index yet — build it once on first start.
if not (config.INDEX_DIR / "index.faiss").exists():
    from src import ingest

    with st.spinner("Building the document index (first run only)..."):
        ingest.main()

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄")
st.title("📄 RAG Document Q&A")
st.caption(
    "Ask questions about the sample policy documents. Answers are composed "
    "from retrieved passages and cite their source document."
)

question = st.text_input(
    "Your question",
    placeholder="e.g. How many days of annual leave do full-time employees get?",
)

if st.button("Ask") and question.strip():
    with st.spinner("Searching the documents..."):
        chunks = retrieve(question)
        result = generate_answer(question, chunks)

    st.subheader("Answer")
    st.write(result["answer"])
    if result["sources"]:
        st.write("**Sources:** " + ", ".join(result["sources"]))

    with st.expander("Retrieved passages"):
        for chunk in chunks:
            st.markdown(f"**{chunk.source}** (distance {chunk.score:.3f})")
            st.write(chunk.text)
            st.divider()
