"""Stage 2 — Retrieval.

Loads the persisted FAISS index and returns the most relevant chunks for a
query, each with its source document so answers can cite where they came from.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS

from src import config
from src.ingest import get_embeddings


@dataclass
class RetrievedChunk:
    """One retrieved passage plus the document it came from."""

    text: str
    source: str  # file name only, e.g. "hr_leave_policy.txt"
    score: float  # FAISS distance: lower means more similar


@lru_cache(maxsize=1)
def load_index():
    """Load the FAISS index from disk once per process."""
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(config.INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,  # index was built by src.ingest
    )


def retrieve(query: str, top_k: int = config.TOP_K) -> list[RetrievedChunk]:
    """Return the top_k chunks most similar to the query, with citations."""
    vectorstore = load_index()
    results = vectorstore.similarity_search_with_score(query, k=top_k)
    return [
        RetrievedChunk(
            text=doc.page_content,
            source=Path(doc.metadata.get("source", "")).name,
            score=float(score),
        )
        for doc, score in results
    ]
