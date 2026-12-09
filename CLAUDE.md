# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- Install: `pip install -r requirements.txt`
- Run: `PORT=8010 ./run.sh` (uvicorn, binds 0.0.0.0, default port 8010). Port 8000 was occupied by an unrelated process on the dev machine, so don't assume it is free.
- Config: `OPENROUTER_API_KEY` (env var or git-ignored `.env`, see `.env.example`); optional `OPENROUTER_MODEL` (default `anthropic/claude-sonnet-5.5`).
- No tests or linter are set up. To check changes, run the server and hit the API, e.g. `curl -F files=@samples/solar_system.pdf localhost:8010/api/upload`, then `POST /api/query` with `{"question": "..."}`.
- `samples/solar_system.pdf` is the test document; `samples/test_queries.json` holds queries that score well against it.

## Architecture

FastAPI backend (`app/`) plus a single static page (`static/index.html`, vanilla JS, no build step). State lives in one in-memory `Store` singleton in `app/store.py`, so uploads are lost on restart and the app assumes a single user and a single worker.

HyDE flow, spread across `main.py`, `hyde.py` (pipeline), `store.py` (store/retrieval), and `llm.py`:
1. `POST /api/upload` -> `Store.add` extracts text (pypdf for PDF), chunks it (800 chars, 150 overlap) and **refits the whole TF-IDF index** on every upload.
2. `POST /api/query` -> `hyde.run` asks the LLM for 5 hypothetical answer passages as JSON (`hypothesis`, `confidence`), parsed with `llm.extract_json`.
3. Each hypothesis is vectorised with the same TF-IDF vectorizer and matched to chunks by cosine similarity (top 3 chunks each).
4. Final confidence = 0.5 × retrieval support (mean top-k similarity, divided by the max similarity across all hypotheses) + 0.5 × the LLM's self-reported confidence. Top 3 are returned, plus a second LLM call that writes a grounded answer from the best hypothesis's evidence.

Notes:
- Retrieval is lexical TF-IDF, not neural embeddings, so "HyDE" here works by word overlap. Swapping in embeddings means changing `Store._reindex`, `Store.similarities` and the scoring in `hyde.run`.
- `llm.py` calls OpenRouter's OpenAI-style `/chat/completions` over raw `httpx` (deliberate: the project uses OpenRouter, not the Anthropic SDK). The `.env` file is loaded at import time.
- The frontend reads the API response shape directly (`hypotheses[].rank/confidence/retrieval_support/llm_confidence/evidence`, plus `answer`); change both sides together.
