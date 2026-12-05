# RE:HEAR — Linux

Instrukcja odpalenia na Linuxie.

Inne systemy: [macOS](README-macOS.md) · [Windows](README-Windows.md) · [ogólne](README.md)

## 1. Wymagania

- Linux (Debian/Ubuntu, Fedora, Arch, …) albo WSL2
- **Python 3.10** (projekt pinuje w `.python-version`; OK też 3.11 / 3.12)
- bash / zsh
- konto [Hugging Face](https://huggingface.co/) + token z uprawnieniem **read**
- zaakceptowane warunki modelu  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)

Bez CUDA / GPU ustaw w `.env`: `DIARIZATION_DEVICE=cpu` (domyślnie i tak będzie CPU, jeśli nie ma MPS).

## 2. Instalacja narzędzi

### uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# potem: source ~/.bashrc   # albo ~/.zshrc
uv --version
```

### ffmpeg

**Debian / Ubuntu:**

```bash
sudo apt update
sudo apt install -y ffmpeg
ffmpeg -version
```

**Fedora:**

```bash
sudo dnf install -y ffmpeg
```

**Arch:**

```bash
sudo pacman -S ffmpeg
```

### Git (jeśli nie masz)

```bash
# Debian/Ubuntu
sudo apt install -y git
# Fedora
sudo dnf install -y git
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
nano .env
# HF_TOKEN=hf_...........
# DIARIZATION_DEVICE=cpu   # zalecane bez GPU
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

## 5. Typowe problemy (Linux)

| Objaw | Co zrobić |
|-------|-----------|
| `command not found: uv` | doinstaluj uv, `source ~/.bashrc` / nowy terminal |
| `command not found: ffmpeg` | `sudo apt install ffmpeg` (lub dnf/pacman) |
| `uv sync` / brak wheel `onnxruntime` | trzymaj się Pythona **3.10**: `uv sync --python 3.10` |
| `HF_TOKEN is not set` | `.env` w rootcie repo z `HF_TOKEN=hf_...` |
| błąd pyannote / 401 | zaakceptuj warunki modelu na HF, token z read |
| diarizacja bardzo wolna | normalne na CPU; GPU/CUDA to osobna konfiguracja torch |
| ASR 502 / timeout | sprawdź `ASR_URL` w `/health` — tunnel organizatorów mógł paść |
| port zajęty | `PORT=8002 ./scripts/dev.sh` |
| WSL: wolny disk / sync | trzymaj repo na dysku Linuxa (`~/…`), nie na `/mnt/c/...` |

## 6. API (skrót)

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR |
| `POST /meetings/{id}/ask` | pytanie RAG |
| `GET /health` | status / token / ASR URL |
