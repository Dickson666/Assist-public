#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKEND_PID=""
FRONTEND_PID=""
BACKEND_PORT="${GUI_BACKEND_PORT:-8877}"
FRONTEND_PORT="${GUI_FRONTEND_PORT:-5173}"

cleanup() {
  if [[ -n "$BACKEND_PID" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$FRONTEND_PID" ]]; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
}

trap cleanup INT TERM EXIT

echo "启动后端：http://127.0.0.1:${BACKEND_PORT}"
PYTHONPATH="$ROOT_DIR" .venv/bin/python -m uvicorn \
  webapp.backend.app.main:app \
  --host 127.0.0.1 \
  --port "$BACKEND_PORT" &
BACKEND_PID=$!

echo "启动前端：http://127.0.0.1:${FRONTEND_PORT}"
cd webapp/frontend
export VITE_API_URL="http://127.0.0.1:${BACKEND_PORT}"
export VITE_WS_URL="ws://127.0.0.1:${BACKEND_PORT}/ws/chat"
npm run dev -- --host 127.0.0.1 --port "$FRONTEND_PORT" --strictPort &
FRONTEND_PID=$!

wait
