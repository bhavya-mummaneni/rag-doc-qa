"""Pytest configuration for the RAG document Q&A test suite.

Two jobs:
1. Put the project root on sys.path so `import src...` works from anywhere.
2. Provide a session-scoped fixture that builds a real FAISS index over the
   real sample documents, but with deterministic fake embeddings — so the
   retrieval tests exercise the genuine ingest/retrieve code paths without
   downloading an embedding model (fast, offline, reproducible in CI).
"""
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config  # noqa: E402
from src import ingest, retrieve  # noqa: E402


from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings.

    Texts that share words get similar vectors, which is all the retrieval
    tests need to verify the pipeline end to end.
    """

    DIM = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for token in text.lower().split():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self.DIM
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


@pytest.fixture(scope="session")
def built_index(tmp_path_factory):
    """Build the FAISS index once per test session, in a temp directory."""
    index_dir = tmp_path_factory.mktemp("index")
    fake = FakeEmbeddings()

    original_index_dir = config.INDEX_DIR
    config.INDEX_DIR = index_dir
    ingest_get = ingest.get_embeddings
    retrieve_get = retrieve.get_embeddings
    ingest.get_embeddings = lambda: fake
    retrieve.get_embeddings = lambda: fake
    retrieve.load_index.cache_clear()
    try:
        documents = ingest.load_documents()
        chunks = ingest.split_documents(documents)
        vectorstore = ingest.build_index(chunks, fake)
        vectorstore.save_local(str(index_dir))
        yield {"documents": documents, "chunks": chunks, "index_dir": index_dir}
    finally:
        config.INDEX_DIR = original_index_dir
        ingest.get_embeddings = ingest_get
        retrieve.get_embeddings = retrieve_get
        retrieve.load_index.cache_clear()
