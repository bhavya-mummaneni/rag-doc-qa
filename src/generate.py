"""Stage 3 — Generation.

There is no LLM API key in this environment, so generation is implemented as
an *extractive* answer composer: it selects the sentences from the retrieved
chunks that best match the query and returns them with source citations.

The public interface is deliberately LLM-shaped:

    generate_answer(query, contexts) -> {"answer": str, "sources": [...]}

so a real LLM call (OpenAI, a local model, etc.) can replace the body of
`generate_answer` later without changing the API or UI layers.
"""
import re

from src.retrieve import RetrievedChunk

# Words that carry no topical signal when matching query terms to sentences.
_STOPWORDS = {
    "what", "is", "the", "a", "an", "how", "many", "much", "do", "does",
    "are", "can", "i", "for", "of", "to", "in", "on", "must", "should",
    "when", "if", "an", "be", "is", "it",
}


def _tokens(text: str) -> set[str]:
    """Lowercased word tokens with crude stemming (trailing 's' stripped),
    so 'passwords' in a document matches 'password' in a question."""
    tokens = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        tokens.add(word)
    return tokens


def _query_terms(query: str) -> set[str]:
    return {w for w in _tokens(query) if w not in _STOPWORDS}


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    # Skip document-header boilerplate ("...for demonstration purposes only")
    # so title lines never win over real content sentences.
    return [
        p.strip()
        for p in parts
        if len(p.strip()) > 15 and "demonstration purposes" not in p
    ]


def _sentence_score(sentence: str, terms: set[str]) -> int:
    return len(terms & _tokens(sentence))


def generate_answer(query: str, contexts: list[RetrievedChunk]) -> dict:
    """Compose an extractive answer from retrieved chunks, with citations.

    Picks the best-matching sentence from the top chunk, plus a supporting
    sentence from a second chunk when it adds a distinct fact. Returns the
    answer text and the de-duplicated list of sources used.
    """
    if not contexts:
        return {
            "answer": "I could not find anything relevant in the documents.",
            "sources": [],
        }

    terms = _query_terms(query)
    scored: list[tuple[int, int, str, str]] = []  # (score, chunk_rank, sentence, source)
    for rank, chunk in enumerate(contexts):
        for sentence in _sentences(chunk.text):
            score = _sentence_score(sentence, terms)
            if score > 0:
                scored.append((score, rank, sentence, chunk.source))

    if not scored:
        # Fall back to the opening sentence of the best chunk.
        best = contexts[0]
        first = _sentences(best.text)
        answer = first[0] if first else best.text.strip()
        return {"answer": answer, "sources": [best.source]}

    scored.sort(key=lambda item: (-item[0], item[1]))
    answer_sentences = [scored[0][2]]
    sources = [scored[0][3]]

    # Add one supporting sentence from a different chunk if it scores well.
    for score, _rank, sentence, source in scored[1:]:
        if source not in sources and score >= max(2, scored[0][0] - 1):
            answer_sentences.append(sentence)
            sources.append(source)
            break

    return {"answer": " ".join(answer_sentences), "sources": sources}
