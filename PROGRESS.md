# Progress Log — RAG Document Q&A (Project 1, Days 4–12)

## 2026-11-17 — Initial build (all stages run locally)

Built the complete pipeline and ran every stage end to end. Nothing has been
pushed to GitHub — local build only, awaiting Bhavya's review per the plan's
checkpoint rule.

### What was built
- **Sample data** (`data/sample_docs/`): 5 fictional policy documents written
  for this project — HR leave policy, consumer loan policy, IT security
  policy, refund/returns policy, travel & expense policy. No real data.
- **Stage 1 — Ingestion** (`src/ingest.py`): DirectoryLoader → 
  RecursiveCharacterTextSplitter (500 chars, 80 overlap) → embeddings →
  FAISS index persisted to `index/` (+ `chunks.json` metadata).
- **Stage 2 — Retrieval** (`src/retrieve.py`): loads the persisted index,
  returns top-k chunks with source file name and FAISS distance score.
- **Stage 3 — Generation** (`src/generate.py`): extractive answer composer
  behind `generate_answer(query, contexts)`. No LLM API key exists in this
  environment, so answers are composed from the best-matching sentences of
  the retrieved chunks, with citations. An LLM can replace the internals
  later without changing callers.
- **API** (`src/api.py`): FastAPI `GET /health`, `POST /ask`.
- **UI** (`app.py`): Streamlit page calling retrieval/generation directly,
  with an expandable view of the retrieved passages.
- **Eval** (`eval/`): 15 questions with known answers + `run_eval.py`
  reporting retrieval hit rate @k and answer-phrase rate.

### Real run results (2026-11-17)
- Ingestion: **5 documents → 15 chunks**, index saved (`index.faiss`, ~23 KB).
- Evaluation (`python -m eval.run_eval`, top_k=4):
  - **Retrieval hit rate @4: 15/15 = 100.0%**
  - **Answer phrase rate: 15/15 = 100.0%** (after the fix below; the first
    run scored 13/15 = 86.7%)
- FastAPI smoke test (uvicorn + curl): `/health` returned `{"status":"ok"}`;
  two `/ask` calls returned correct answers with cited sources, e.g.
  credit-score question → "…minimum credit score of 640…" (loan_policy.txt).
- Streamlit: served HTTP 200 headless, no errors in the log.

### Issue found and fixed during the build
First eval run: retrieval was perfect (15/15) but the composed answer missed
the key phrase on 2 questions. Causes: (1) no stemming — "passwords" in a
document didn't match "password" in a question; (2) a document title line
("Sample IT Security Policy … for demonstration purposes only") outscored
real content on keyword overlap. Fixes in `generate.py`: crude stemming
(trailing-"s" strip) applied to both query and sentences, and
header-boilerplate sentences are excluded from answer candidates. Re-run:
15/15 on both metrics.

### Environment notes / fallback decisions
- **sentence-transformers could not be installed in this sandbox**: the
  torch wheel (~539 MB) download failed partway twice (connection reset at
  ~154 MB and ~237 MB). Per the plan's fallback rule, embeddings run through
  **FastEmbed (ONNX)** using the *same* all-MiniLM-L6-v2 model. The code
  tries sentence-transformers first and falls back automatically, so on a
  normal machine the preferred path is used unchanged.
- Sandbox quirk: the machine's `no_proxy` env var contains unbracketed IPv6
  entries that crash httpx (used for the model download). All runs here used
  `no_proxy="localhost,127.0.0.1"`. Not an issue on a normal machine.
- Model download (FastEmbed ONNX, ~90 MB) took ~4.5 minutes on this network;
  subsequent runs load from cache in seconds.

### What remains (per the 30-day plan)
- Bhavya's review of this stage before anything is committed/published.
- Optional: swap the extractive composer for a real LLM once an API key or
  local model is available (interface already supports it).
- Days 13–21: Project 2 — LangGraph AI agent.
- Days 22–26: Docker, pytest suites, CI, live demo deployment.
- Days 27–30: README polish with screenshots, demo links, add GitHub to
  resume/LinkedIn (LinkedIn edit needs Bhavya's approval).

## 2026-11-20 — Published to GitHub
Published at Bhavya's approval: https://github.com/bhavya-mummaneni/rag-doc-qa
(public; description and topics set; pinned on her profile as the 4th pin,
alongside the three case-study repos). GitHub CLI authorized via the device
flow the same day, so future pushes (Project 2) can go straight from here.
Full-profile audit done before publishing: profile, README, all three
case-study repos, and the portfolio site checked line by line against the
corrected master — no discrepancies found.

## 2026-12-01 — Hardening (Days 22–26 of the portfolio plan)
- **Tests:** pytest suite added (`tests/`, 14 tests) — ingestion/chunking,
  the extractive answer composer, retrieval against a real FAISS index
  built with deterministic fake embeddings (offline, no model download),
  and the FastAPI contract. All 14 pass locally and in CI.
- **Evaluation:** re-run recorded in `eval/RESULTS.md` — retrieval hit
  rate @4: 15/15 (100%), answer phrase rate: 15/15 (100%). Run used the
  FastEmbed (ONNX) fallback path (same all-MiniLM-L6-v2 model), as noted
  in the results file.
- **Docker:** `Dockerfile` (CPU-only PyTorch; index built on container
  start) + `docker-compose.yml` (api on 8000, Streamlit UI on 8501) +
  `.dockerignore`. No Docker daemon was available in the build sandbox,
  so the image build is verified by CI's docker job instead.
- **CI:** GitHub Actions workflow — pytest + Docker build on every push.
- **Demo prep:** `app.py` now builds the index automatically on first
  start when none exists, so a fresh hosted deploy just works.
  `deploy/README.md` documents Streamlit Community Cloud and Hugging
  Face Spaces; the only remaining step is the owner's account sign-in.
