"""Shared configuration: paths, chunking, and embedding settings.

Kept in one place so every stage (ingest, retrieve, generate, API, UI)
agrees on where the index lives and which embedding model produced it.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"
INDEX_DIR = PROJECT_ROOT / "index"

# Embedding model: small, fast, runs fully locally (no API key needed).
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Chunking: policy documents are short, well-structured paragraphs, so a
# moderate chunk size with a small overlap keeps each fact in one chunk
# while preserving a little surrounding context.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

# Retrieval depth used by default across the app.
TOP_K = 4
