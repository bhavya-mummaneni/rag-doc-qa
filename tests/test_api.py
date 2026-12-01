"""Tests for the FastAPI backend. Retrieval/generation are stubbed at the
API module boundary so these tests check the HTTP contract only."""
import pytest
from fastapi.testclient import TestClient

from src import api
from src.retrieve import RetrievedChunk


@pytest.fixture()
def client(monkeypatch):
    def fake_retrieve(question, top_k=4):
        return [
            RetrievedChunk(
                text="Full-time employees receive 20 days of paid annual leave.",
                source="hr_leave_policy.txt",
                score=0.42,
            )
        ][:top_k]

    def fake_generate(question, chunks):
        return {
            "answer": "Full-time employees receive 20 days of paid annual leave.",
            "sources": ["hr_leave_policy.txt"],
        }

    monkeypatch.setattr(api, "retrieve", fake_retrieve)
    monkeypatch.setattr(api, "generate_answer", fake_generate)
    return TestClient(api.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(client):
    response = client.post(
        "/ask", json={"question": "How many days of annual leave?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How many days of annual leave?"
    assert "20 days" in body["answer"]
    assert body["sources"] == [{"source": "hr_leave_policy.txt", "score": 0.42}]


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_rejects_out_of_range_top_k(client):
    response = client.post("/ask", json={"question": "leave?", "top_k": 99})
    assert response.status_code == 422
