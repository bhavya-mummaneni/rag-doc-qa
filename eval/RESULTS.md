# Evaluation results

Evaluation set: `eval_questions.json` — 15 questions with known answers
grounded in the fictional sample documents in `data/sample_docs/`.

Metrics:
- **Retrieval hit rate @k** — fraction of questions whose expected source
  document appears in the top-k retrieved chunks.
- **Answer phrase rate** — fraction of composed answers containing the
  expected key phrase (a rough proxy for answer quality).

## Latest run — 2026-12-01

```
Questions: 15
Retrieval hit rate @4: 15/15 = 100.0%
Answer phrase rate:       15/15 = 100.0%
```

All 15 questions retrieved a chunk from the expected source document, and
all 15 composed answers contained the expected key phrase.

Environment note: this run used the FastEmbed (ONNX) fallback with the same
all-MiniLM-L6-v2 model, because sentence-transformers/torch could not be
installed in the sandbox where the run was recorded. The code prefers
sentence-transformers and falls back automatically; the metrics above are
from the fallback path.

## Reproduce

```bash
python -m src.ingest     # build the index first
python -m eval.run_eval  # add --top-k N to change retrieval depth
```
