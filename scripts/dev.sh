#!/usr/bin/env bash
# Boot RE:HEAR locally: checks, sync deps, start uvicorn.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
SKIP_SYNC="${SKIP_SYNC:-0}"

red() { printf '\033[31m%s\033[0m\n' "$*"; }
yel() { printf '\033[33m%s\033[0m\n' "$*"; }
ok() { printf '\033[32m%s\033[0m\n' "$*"; }

fail=0

if ! command -v uv >/dev/null 2>&1; then
  red "Brak uv."
  red "  macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh"
  red "  Windows (PowerShell): irm https://astral.sh/uv/install.ps1 | iex"
  red "  Albo użyj: .\\scripts\\dev.ps1"
  fail=1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  red "Brak ffmpeg w PATH."
  red "  macOS:  brew install ffmpeg"
  red "  Linux:  sudo apt install ffmpeg   # Debian/Ubuntu"
  red "  Windows: winget install ffmpeg   # albo choco install ffmpeg"
  fail=1
fi

if [[ ! -f .env ]]; then
  if [[ -f .env.example ]]; then
    cp .env.example .env
    yel "Utworzono .env z .env.example — wstaw swój HF_TOKEN=hf_..."
  else
    red "Brak .env i .env.example"
    fail=1
  fi
fi

if [[ -f .env ]] && ! grep -qE '^HF_TOKEN=hf_' .env 2>/dev/null; then
  yel "Uwaga: w .env nie wygląda na ustawiony HF_TOKEN (hf_...). Diarizacja padnie bez niego."
fi

if [[ "$fail" -ne 0 ]]; then
  red "Popraw powyższe i odpal ponownie: ./scripts/dev.sh"
  exit 1
fi

if [[ "$SKIP_SYNC" != "1" ]]; then
  ok "uv sync (pierwszy raz: torch ~0.5–1 GB, cierpliwości)…"
  uv sync --python 3.10
else
  yel "SKIP_SYNC=1 — pomijam uv sync"
fi

ok "UI: http://${HOST}:${PORT}/"
ok "Health: curl http://${HOST}:${PORT}/health"
exec uv run uvicorn app.main:app --host "$HOST" --port "$PORT" --reload
