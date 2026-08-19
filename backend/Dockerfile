FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Build context is the repo ROOT (docker-compose.yml: context: ., dockerfile:
# backend/Dockerfile) -- not ./backend. This is deliberate and load-bearing:
# every module in this codebase imports as `from backend.chunking import ...`,
# `from backend.retrieval import ...`, etc. (verified across all of Phases
# 1-10 -- every test file does `sys.path.insert(0, REPO_ROOT)` then
# `from backend.x import y`). That convention requires the repo ROOT to be
# on sys.path with `backend/` as a real subdirectory under it, not backend/'s
# own contents flattened to the top level. An earlier version of this
# Dockerfile used `context: ./backend` with a flat `COPY . .`, which would
# have put `api/`, `chunking/`, `retrieval/` etc. directly under /app with
# no `backend` package at all -- every `from backend.x import y` in the
# entire codebase would have failed at container startup. Caught and fixed
# during Phase 11 (backend API) before ever actually building the image.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/

# Phase 14: chunks + BM25 indexes baked in directly (see .gitignore/
# .dockerignore for why only these two subdirs are tracked/copied, not
# embeddings/ or qdrant_local/ -- those are Qdrant Cloud's job now).
# Copied as two explicit COPYs, not `COPY data/ data/`, so a future
# accidental un-ignore of data/raw or data/processed/embeddings doesn't
# silently balloon the image without a corresponding Dockerfile change
# making that copy deliberate.
COPY data/processed/chunks/ data/processed/chunks/
COPY data/processed/bm25/ data/processed/bm25/

# /app/data is also the docker-compose volume mount target
# (./data:/app/data) for local dev -- a sibling of /app/backend, matching
# how every script (scripts/build_*.py) and backend/api/dependencies.py
# resolve REPO_ROOT-relative data paths. In that local case the bind
# mount simply overlays whatever this COPY put here, so both paths keep
# working without divergent logic.
EXPOSE 8000

# Shell form (no brackets) deliberately, NOT exec-form JSON array: Railway
# (and Render/Heroku-style PaaS hosts generally) inject a dynamic $PORT env
# var at runtime and require the container to bind to it, not to a
# hardcoded port -- exec-form CMD does not go through a shell, so it never
# expands $PORT and the server silently starts on the wrong port, which
# Railway's health check then can't reach. ${PORT:-8000} keeps `docker
# compose up` (no PORT set) working unchanged, defaulting to 8000 exactly
# as before.
CMD uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}
