# RE:HEAR — macOS

Instrukcja odpalenia na Macu.

Inne systemy: [Windows](README-Windows.md) · [Linux](README-Linux.md) · [ogólne](README.md)

## 1. Wymagania

- macOS (Intel albo Apple Silicon)
- **Python 3.10** (projekt pinuje w `.python-version`; OK też 3.11 / 3.12)
- Terminal (zsh / bash)
- konto [Hugging Face](https://huggingface.co/) + token z uprawnieniem **read**
- zaakceptowane warunki modelu  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)

## 2. Instalacja narzędzi

### Homebrew (jeśli nie masz)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

### uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# potem otwórz nowy terminal albo: source ~/.zshrc
```

### ffmpeg

```bash
brew install ffmpeg
ffmpeg -version   # powinno wypisać wersję
```

## 3. Odpalenie

```bash
cd ReEngineer-2026
git pull

chmod +x scripts/dev.sh   # raz
./scripts/dev.sh
```

Skrypt sprawdzi `uv` / `ffmpeg` / `.env`, zrobi `uv sync` i odpali serwer.

UI: **http://127.0.0.1:8001/**  
Health: `curl http://127.0.0.1:8001/health` → `"hf_token_set": true`

### Token HF

Przy pierwszym odpaleniu skrypt skopiuje `.env.example` → `.env`, jeśli go nie ma.  
Edytuj `.env`:

```bash
open -e .env
# HF_TOKEN=hf_...........
```

Na Apple Silicon diarizacja domyślnie używa **MPS**. Na słabszym Macu / problemach z pamięcią:

```bash
# w .env
DIARIZATION_DEVICE=cpu
```

### Przydatne

```bash
PORT=8002 ./scripts/dev.sh      # inny port
SKIP_SYNC=1 ./scripts/dev.sh    # bez ponownego uv sync
```

### Ręcznie (bez skryptu)

```bash
cp .env.example .env            # wstaw HF_TOKEN
uv sync --python 3.10
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

## 4. Pierwsze uruchomienie

- `uv sync` ściąga m.in. **torch (~0.5–1 GB)** — najwolniejszy krok, normalne.
- Pierwszy `/analyze` pobiera wagi pyannote do `~/.cache/huggingface`.
- Pierwszy RAG pobiera MiniLM (sentence-transformers).

## 5. Typowe problemy (macOS)

| Objaw | Co zrobić |
|-------|-----------|
| `command not found: uv` | doinstaluj uv, potem `source ~/.zshrc` / nowy terminal |
| `command not found: ffmpeg` | `brew install ffmpeg` |
| `uv sync` wisi / pada | Python 3.10, dobry net; spróbuj `uv sync --python 3.10` |
| `HF_TOKEN is not set` | `.env` w rootcie repo z `HF_TOKEN=hf_...` |
| błąd pyannote / 401 | zaakceptuj warunki modelu na HF, token z read |
| OOM / crash diarizacji (MPS) | `DIARIZATION_DEVICE=cpu` w `.env` |
| ASR 502 / timeout | sprawdź `ASR_URL` w `/health` — tunnel organizatorów mógł paść |
| port zajęty | `PORT=8002 ./scripts/dev.sh` |

## 6. API (skrót)

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR |
| `POST /meetings/{id}/ask` | pytanie RAG |
| `GET /health` | status / token / ASR URL |
