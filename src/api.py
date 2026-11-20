"""FastAPI backend for the RAG document Q&A app.

Run:
    uvicorn src.api:app --reload --port 8000

Endpoints:
    GET  /health  — liveness check
    POST /ask     — {"question": "..."} -> {"answer": ..., "sources": [...]}
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.generate import generate_answer
from src.retrieve import retrieve

app = FastAPI(title="RAG Document Q&A", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)


class SourceOut(BaseModel):
    source: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    chunks = retrieve(request.question, top_k=request.top_k)
    result = generate_answer(request.question, chunks)
    return AskResponse(
        question=request.question,
        answer=result["answer"],
        sources=[
            SourceOut(source=chunk.source, score=chunk.score) for chunk in chunks
        ],
    )
