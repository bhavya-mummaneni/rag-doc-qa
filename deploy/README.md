# Live demo deployment

The Streamlit UI (`app.py` at the repo root) is deploy-ready: on first start
it builds the FAISS index automatically if none exists, so a fresh clone is
all either platform needs. No API keys or secrets are required.

## Option A — Streamlit Community Cloud (free)

1. Sign in at https://share.streamlit.io with the GitHub account that owns
   this repo.
2. "Create app" → pick this repository, branch `main`, main file `app.py`.
3. Deploy. First boot takes a few minutes (dependencies + embedding model
   download + index build); later boots reuse the cache.

## Option B — Hugging Face Spaces (free, Streamlit SDK)

1. Sign in at https://huggingface.co, then "New Space".
2. Name it e.g. `rag-doc-qa`, SDK = **Streamlit**, hardware = CPU basic.
3. In the new Space repo, add this front matter to the top of `README.md`:

   ```markdown
   ---
   title: RAG Document Q&A
   emoji: 📄
   colorFrom: blue
   colorTo: indigo
   sdk: streamlit
   sdk_version: "1.38.0"
   app_file: app.py
   pinned: false
   ---
   ```

4. Push this repo's contents (code, `requirements.txt`, `data/`) into the
   Space repo, or use the Space's "Files" UI to upload them. The app builds
   its index on first start.

## What remains

Both options need one interactive sign-in with the project owner's account —
that is the only step not automated here. Once a demo URL exists, add it to
the repo README and the profile README (Days 27–30 of the portfolio plan).
