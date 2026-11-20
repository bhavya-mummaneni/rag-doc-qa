"""Stage 1 — Ingestion.

Loads the sample documents, splits them into chunks, embeds the chunks,
builds a FAISS index, and persists it (plus the chunk metadata) to disk.

Run directly:
    python -m src.ingest
"""
import json

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def load_documents():
    """Load every .txt sample document, tagged with its source file name."""
    loader = DirectoryLoader(
        str(config.DOCS_DIR),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


def split_documents(documents):
    """Split documents into overlapping chunks suitable for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def build_index(chunks, embeddings):
    """Embed chunks and build a FAISS vector index in memory."""
    return FAISS.from_documents(chunks, embeddings)


def get_embeddings():
    """Create the embedding model used by all stages.

    Preferred: sentence-transformers (all-MiniLM-L6-v2) running locally.
    Fallback: if sentence-transformers / torch is unavailable, use FastEmbed
    (ONNX runtime) with the same underlying model, so the rest of the
    pipeline is unchanged. See PROGRESS.md for which path was used.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    except ImportError:
        from langchain_community.embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(
            model_name=f"sentence-transformers/{config.EMBEDDING_MODEL_NAME}"
        )


def main():
    documents = load_documents()
    chunks = split_documents(documents)
    embeddings = get_embeddings()
    vectorstore = build_index(chunks, embeddings)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(config.INDEX_DIR))

    # Persist chunk metadata alongside the index so the build is inspectable
    # without loading FAISS (and so eval/debugging can see chunk boundaries).
    metadata = [
        {"source": chunk.metadata.get("source", ""), "text": chunk.page_content}
        for chunk in chunks
    ]
    with open(config.INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Loaded {len(documents)} documents")
    print(f"Split into {len(chunks)} chunks")
    print(f"Index saved to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
