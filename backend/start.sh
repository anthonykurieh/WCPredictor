#!/usr/bin/env bash
# Backend entrypoint: build the model cache on first boot if it's missing
# (the cache is git-ignored), then launch the API.
set -e
cd "$(dirname "$0")/.."

if [ ! -f "cache/models/dixon_coles.pkl" ]; then
  echo "No model cache found — building (downloads data + fits models, ~30s)..."
  python -m wcpredictor.pipeline build || echo "WARNING: build failed; some endpoints will 503."
fi

exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-8000}"
