#!/usr/bin/env bash
# AttentionLab one-time (idempotent) setup.
#
# - Backend Python deps go into backend/.venv (a virtual environment) —
#   nothing is installed into the system Python.
# - Frontend deps go into frontend/node_modules (Node's equivalent isolation).
#
# Usage:
#   ./scripts/setup.sh              # CPU torch + app deps only
#   ./scripts/setup.sh --dev        # also install backend test deps + frontend test deps
#   ATTENTIONLAB_TORCH=cuda ./scripts/setup.sh      # CUDA torch (cu121) for a GPU host
#   ATTENTIONLAB_TORCH=skip ./scripts/setup.sh      # skip torch (already installed)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WITH_DEV=0
for arg in "$@"; do
  case "$arg" in
    --dev) WITH_DEV=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

echo "==> Backend: creating virtual environment at backend/.venv"
if [ ! -x backend/.venv/bin/python ]; then
  python3 -m venv backend/.venv
fi
# shellcheck disable=SC1091
source backend/.venv/bin/activate
python -m pip install --upgrade pip

TORCH_INDEX="${ATTENTIONLAB_TORCH:-cpu}"
case "$TORCH_INDEX" in
  cpu)  echo "==> Backend: installing CPU PyTorch";  python -m pip install torch --index-url https://download.pytorch.org/whl/cpu ;;
  cuda) echo "==> Backend: installing CUDA PyTorch (cu121)"; python -m pip install torch --index-url https://download.pytorch.org/whl/cu121 ;;
  skip) echo "==> Backend: skipping torch install" ;;
  *) echo "ATTENTIONLAB_TORCH must be cpu, cuda or skip (got: $TORCH_INDEX)" >&2; exit 2 ;;
esac

echo "==> Backend: installing requirements"
python -m pip install -r backend/requirements.txt
if [ "$WITH_DEV" -eq 1 ]; then
  python -m pip install -r backend/requirements-dev.txt
fi

echo "==> Frontend: installing Node dependencies (frontend/node_modules)"
if ! command -v npm >/dev/null 2>&1; then
  echo "npm not found — install Node 20+ and re-run this script." >&2
  exit 1
fi
if [ ! -f frontend/.env.local ]; then
  cp frontend/.env.local.example frontend/.env.local
  echo "    created frontend/.env.local from .env.local.example"
fi
npm --prefix frontend install

echo ""
echo "Setup complete. Start everything with:"
echo "  ./scripts/run.sh"
echo "then open http://localhost:3000"
