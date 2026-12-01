"""Tests for stage 3 (extractive answer composition). Pure unit tests —
no index or embeddings involved; contexts are built by hand."""
from src.generate import generate_answer
from src.retrieve import RetrievedChunk


def _chunk(text, source, score=0.1):
    return RetrievedChunk(text=text, source=source, score=score)


def test_empty_contexts_returns_fallback_message():
    result = generate_answer("What is the leave policy?", [])
    assert result["sources"] == []
    assert "could not find anything" in result["answer"]


def test_answer_uses_best_matching_sentence_and_cites_source():
    contexts = [
        _chunk(
            "Full-time employees receive 20 days of paid annual leave each year. "
            "Leave must be approved by a manager in advance.",
            "hr_leave_policy.txt",
        )
    ]
    result = generate_answer(
        "How many days of paid annual leave do full-time employees receive?",
        contexts,
    )
    assert "20 days" in result["answer"]
    assert result["sources"] == ["hr_leave_policy.txt"]


def test_header_boilerplate_is_never_the_answer():
    contexts = [
        _chunk(
            "This document is a sample written for demonstration purposes only. "
            "Passwords must be at least 14 characters long.",
            "it_security_policy.txt",
        )
    ]
    result = generate_answer("How long must a password be?", contexts)
    assert "14 characters" in result["answer"]
    assert "demonstration purposes" not in result["answer"]


def test_plural_query_terms_match_singular_document_terms():
    contexts = [
        _chunk(
            "A password must contain at least one uppercase letter.",
            "it_security_policy.txt",
        )
    ]
    result = generate_answer("What must passwords contain?", contexts)
    assert "uppercase" in result["answer"]
