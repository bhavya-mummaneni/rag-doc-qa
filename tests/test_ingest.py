"""Tests for stage 1 (ingestion): loading, chunking, index building."""
from pathlib import Path

from src import config
from src.ingest import load_documents, split_documents


def test_load_documents_loads_all_sample_docs():
    documents = load_documents()
    assert len(documents) == 5
    sources = {Path(d.metadata["source"]).name for d in documents}
    assert sources == {
        "hr_leave_policy.txt",
        "it_security_policy.txt",
        "loan_policy.txt",
        "refund_policy.txt",
        "travel_expense_policy.txt",
    }
    assert all(d.page_content.strip() for d in documents)


def test_split_documents_chunks_within_configured_size():
    documents = load_documents()
    chunks = split_documents(documents)
    assert len(chunks) > len(documents)
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)
    assert all(c.metadata.get("source") for c in chunks)


def test_built_index_is_searchable(built_index):
    chunks = built_index["chunks"]
    assert len(chunks) > 0
    assert (built_index["index_dir"] / "index.faiss").exists()
