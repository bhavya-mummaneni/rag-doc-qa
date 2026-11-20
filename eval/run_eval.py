"""Retrieval evaluation.

For each question in eval_questions.json, checks whether a chunk from the
expected source document appears in the top-k retrieved chunks, and whether
the composed answer contains the expected key phrase.

Metrics reported:
  - Retrieval hit rate @k: fraction of questions whose expected source
    appears in the top-k chunks.
  - Answer phrase rate: fraction of composed answers containing the
    expected key phrase (a rough proxy for answer quality).

Run:
    python -m eval.run_eval            (uses the default TOP_K)
    python -m eval.run_eval --top-k 3
"""
import argparse
import json
from pathlib import Path

from src import config
from src.generate import generate_answer
from src.retrieve import retrieve

EVAL_FILE = Path(__file__).parent / "eval_questions.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    questions = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    hits = 0
    phrase_hits = 0

    for item in questions:
        chunks = retrieve(item["question"], top_k=args.top_k)
        sources = [chunk.source for chunk in chunks]
        hit = item["expected_source"] in sources
        hits += hit

        result = generate_answer(item["question"], chunks)
        phrase_ok = item["expected_answer_contains"].lower() in result["answer"].lower()
        phrase_hits += phrase_ok

        status = "HIT " if hit else "MISS"
        print(f"[{status}] {item['question']}")
        print(f"       expected source: {item['expected_source']} | retrieved: {sources}")
        print(f"       answer phrase found: {phrase_ok}")

    n = len(questions)
    print()
    print(f"Questions: {n}")
    print(f"Retrieval hit rate @{args.top_k}: {hits}/{n} = {hits / n:.1%}")
    print(f"Answer phrase rate:       {phrase_hits}/{n} = {phrase_hits / n:.1%}")


if __name__ == "__main__":
    main()
