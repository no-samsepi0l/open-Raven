#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"

if [ -x "$ROOT_DIR/backend/.venv/bin/uvicorn" ]; then
  UVICORN_BIN="$ROOT_DIR/backend/.venv/bin/uvicorn"
else
  UVICORN_BIN="uvicorn"
fi

cleanup() {
  echo ""
  echo "[open-Raven] Arrêt des services..."
  if [ -n "${BACKEND_PID:-}" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  if [ -n "${FRONTEND_PID:-}" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[open-Raven] Démarrage du backend FastAPI sur http://${BACKEND_HOST}:${BACKEND_PORT}..."
"$UVICORN_BIN" backend.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" --reload &
BACKEND_PID=$!

if [ -f "$ROOT_DIR/frontend/package.json" ]; then
  echo "[open-Raven] Démarrage du frontend Vite..."
  (cd "$ROOT_DIR/frontend" && npm run dev) &
  FRONTEND_PID=$!
else
  echo "[open-Raven] Frontend non encore initialisé (Phase 3). Backend actif uniquement."
fi

wait
