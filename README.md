# RAG Document Q&A

A retrieval-augmented generation (RAG) application that answers questions
about a small set of sample policy documents. It mirrors the core pattern of
enterprise document-Q&A systems: documents are chunked and embedded into a
vector index, a user question retrieves the most relevant passages, and the
answer is composed from those passages **with source citations**.

> Sample data only: every document in `data/sample_docs/` is fictional,
> written for this demo (HR leave policy, consumer loan policy, IT security
> policy, returns policy, travel & expense policy). No real company data.

## Architecture

```
data/sample_docs/*.txt
        │
        ▼
src/ingest.py     load → chunk (RecursiveCharacterTextSplitter)
                  → embed (all-MiniLM-L6-v2 via sentence-transformers,
                    with a FastEmbed/ONNX fallback if torch is unavailable)
                  → FAISS index persisted to index/
        │
        ▼
src/retrieve.py   similarity search → top-k chunks + source file + score
        │
        ▼
src/generate.py   generate_answer(query, contexts)
                  extractive answer composer (see note below)
        │
        ├── src/api.py   FastAPI: POST /ask → {answer, sources}
        └── app.py       Streamlit UI
```

**Note on generation:** this project runs without any LLM API key, so the
generation stage is an *extractive* composer — it selects the sentences from
the retrieved chunks that best match the question and returns them with
citations. The function signature `generate_answer(query, contexts)` is the
same shape an LLM-backed implementation would use, so an LLM can be swapped
in later without touching the API or UI.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run each stage

```bash
# 1. Build the index (downloads the embedding model on first run)
python -m src.ingest

# 2a. Ask via the API
uvicorn src.api:app --port 8000
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum credit score for a personal loan?"}'

# 2b. Or use the Streamlit UI
streamlit run app.py
```

## Evaluation

`eval/eval_questions.json` holds 15 questions with known answers grounded in
the sample documents. The eval script reports the retrieval hit rate (does a
chunk from the expected source document appear in the top-k results?) and how
often the composed answer contains the expected key phrase.

```bash
python -m eval.run_eval
```

Latest results are recorded in [PROGRESS.md](PROGRESS.md).

## Project layout

```
app.py                  Streamlit UI
src/config.py           shared paths / chunking / model settings
src/ingest.py           stage 1: load, chunk, embed, build FAISS index
src/retrieve.py         stage 2: similarity search with citations
src/generate.py         stage 3: extractive answer composition
src/api.py              FastAPI backend (POST /ask)
data/sample_docs/       fictional sample policy documents
eval/                   eval questions + eval runner
index/                  generated FAISS index (gitignored)
```
