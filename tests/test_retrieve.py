"""Tests for stage 2 (retrieval) against a real FAISS index built from the
sample documents with deterministic fake embeddings (see conftest.py)."""
from src import config
from src.retrieve import retrieve


def test_retrieve_returns_chunks_with_source_and_score(built_index):
    chunks = retrieve("How many days of paid annual leave do employees get?")
    assert 1 <= len(chunks) <= config.TOP_K
    for chunk in chunks:
        assert chunk.source.endswith(".txt")
        assert chunk.text.strip()
        assert isinstance(chunk.score, float)


def test_retrieve_finds_expected_document(built_index):
    chunks = retrieve("How many days of paid annual leave do employees get?")
    assert "hr_leave_policy.txt" in [c.source for c in chunks]


def test_retrieve_respects_top_k(built_index):
    chunks = retrieve("What is the refund policy?", top_k=2)
    assert len(chunks) == 2
