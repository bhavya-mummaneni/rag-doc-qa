# RAG Document Q&A — API image.
# Builds the FAISS index at container start (the embedding model is
# downloaded on first run), then serves the FastAPI backend.
FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch first so sentence-transformers does not pull the
# much larger CUDA build of torch.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY eval/ ./eval/
COPY app.py .

EXPOSE 8000

CMD ["sh", "-c", "python -m src.ingest && uvicorn src.api:app --host 0.0.0.0 --port 8000"]
