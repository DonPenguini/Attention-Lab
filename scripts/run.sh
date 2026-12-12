#!/usr/bin/env bash
# AttentionLab: start backend (venv Python) + frontend together.
#
# Usage:
#   ./scripts/run.sh              # dev mode (next dev + uvicorn --reload off)
#   MODE=prod ./scripts/run.sh    # production frontend (next build/start)
#   BACKEND_PORT=8001 FRONTEND_PORT=3001 ./scripts/run.sh
#   ATTENTIONLAB_AUTOLOAD=true ./scripts/run.sh   # load model at backend startup
#
# Ctrl+C stops both processes. Run ./scripts/setup.sh first if needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

if [ ! -x backend/.venv/bin/python ]; then
  echo "backend/.venv not found — running ./scripts/setup.sh first..."
  "$ROOT/scripts/setup.sh"
fi
if [ ! -d frontend/node_modules ]; then
  echo "frontend/node_modules not found — running ./scripts/setup.sh first..."
  "$ROOT/scripts/setup.sh"
fi
if [ ! -f frontend/.env.local ]; then
  cp frontend/.env.local.example frontend/.env.local
fi

# Keep the frontend pointing at the backend we are about to start.
export NEXT_PUBLIC_API_URL="http://localhost:${BACKEND_PORT}"

PIDS=()
kill_tree() {
  # Recursively kill children first (npm -> sh -> next-server grandchild),
  # otherwise Ctrl+C leaves an orphaned Next server holding the port.
  local pid="$1" child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    kill_tree "$child"
  done
  kill "$pid" 2>/dev/null || true
}
cleanup() {
  echo ""
  echo "Stopping AttentionLab..."
  for pid in "${PIDS[@]}"; do
    kill_tree "$pid"
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "==> Backend (venv): uvicorn on http://localhost:${BACKEND_PORT} (docs: /docs)"
(cd backend && .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port "$BACKEND_PORT") &
PIDS+=($!)

if [ "${MODE:-dev}" = "prod" ]; then
  echo "==> Frontend (prod): http://localhost:${FRONTEND_PORT}"
  (cd frontend && npm run build && npm run start -- --port "$FRONTEND_PORT") &
else
  echo "==> Frontend (dev):  http://localhost:${FRONTEND_PORT}"
  (cd frontend && npm run dev -- --port "$FRONTEND_PORT") &
fi
PIDS+=($!)

echo ""
echo "AttentionLab is starting. Open http://localhost:${FRONTEND_PORT}"
echo "First generation loads Pythia-160M (~320 MB download, then cached)."
echo "Press Ctrl+C to stop both servers."
wait -n "${PIDS[@]}" 2>/dev/null || true
