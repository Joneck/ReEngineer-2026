# RE:HEAR — Windows

Instrukcja odpalenia na Windowsie (PowerShell).

Inne systemy: [macOS](README-macOS.md) · [Linux](README-Linux.md) · [ogólne](README.md)

## 1. Wymagania

- Windows 10 / 11
- **PowerShell** (zalecane) — albo Git Bash / WSL (wtedy patrz [Linux](README-Linux.md) / `scripts/dev.sh`)
- **Python 3.10** (projekt pinuje w `.python-version`; OK też 3.11 / 3.12)
- konto [Hugging Face](https://huggingface.co/) + token z uprawnieniem **read**
- zaakceptowane warunki modelu  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)

Na Windowsie diarizacja powinna iść na **CPU** (`DIARIZATION_DEVICE=cpu`) — nie ma MPS jak na Macu.

## 2. Instalacja narzędzi

Otwórz **PowerShell**.

### uv

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# zamknij i otwórz nowe okno PowerShell, potem:
uv --version
```

### ffmpeg

```powershell
winget install ffmpeg
# albo: choco install ffmpeg
ffmpeg -version
```

Jeśli `ffmpeg` nie jest widoczny — zamknij/otwórz terminal albo dodaj go do PATH.

### Git (jeśli nie masz)

```powershell
winget install Git.Git
```

## 3. Odpalenie

```powershell
cd ReEngineer-2026
git pull
.\scripts\dev.ps1
```

Skrypt sprawdzi `uv` / `ffmpeg` / `.env`, zrobi `uv sync` i odpali serwer.

UI: **http://127.0.0.1:8001/**  
Health: w przeglądarce albo `curl http://127.0.0.1:8001/health` → `"hf_token_set": true`

### Token HF

Przy pierwszym odpaleniu skrypt skopiuje `.env.example` → `.env`, jeśli go nie ma.  
Edytuj `.env` w Notatniku:

```powershell
notepad .env
```

Ustaw minimum:

```env
HF_TOKEN=hf_...........
DIARIZATION_DEVICE=cpu
```

### Przydatne

```powershell
$env:PORT=8002; .\scripts\dev.ps1        # inny port
$env:SKIP_SYNC=1; .\scripts\dev.ps1      # bez ponownego uv sync
```

### Ręcznie (bez skryptu)

```powershell
Copy-Item .env.example .env
# edytuj .env → HF_TOKEN + DIARIZATION_DEVICE=cpu
uv sync --python 3.10
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

### Alternatywa: WSL / Git Bash

Jeśli wolisz bash:

```bash
chmod +x scripts/dev.sh
./scripts/dev.sh
```

(WSL: instaluj `ffmpeg` i `uv` już wewnątrz WSL — patrz [README-Linux](README-Linux.md).)

## 4. Pierwsze uruchomienie

- `uv sync` ściąga m.in. **torch (~0.5–1 GB)** — najwolniejszy krok, normalne.
- Pierwszy `/analyze` pobiera wagi pyannote (cache HF, zwykle w profilu użytkownika).
- Pierwszy RAG pobiera MiniLM (sentence-transformers).

## 5. Typowe problemy (Windows)

| Objaw | Co zrobić |
|-------|-----------|
| `uv` nie jest rozpoznawane | doinstaluj uv, **nowe** okno PowerShell |
| `ffmpeg` nie jest rozpoznawane | `winget install ffmpeg`, nowy terminal / PATH |
| `scripts/dev.sh` nie działa | użyj `.\scripts\dev.ps1` (nie bash) |
| ExecutionPolicy blokuje `.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `uv sync` / brak wheel | Python **3.10**: `uv sync --python 3.10` |
| `HF_TOKEN is not set` | `.env` w rootcie repo z `HF_TOKEN=hf_...` |
| błąd pyannote / 401 | zaakceptuj warunki modelu na HF, token z read |
| diarizacja pada / wolno | upewnij się: `DIARIZATION_DEVICE=cpu` |
| ASR 502 / timeout | sprawdź `ASR_URL` w `/health` — tunnel organizatorów mógł paść |
| port zajęty | `$env:PORT=8002; .\scripts\dev.ps1` |
| antywirus / Defender | czasem spowalnia `uv sync` / cache HF — wyjątek na folder projektu |

## 6. API (skrót)

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR |
| `POST /meetings/{id}/ask` | pytanie RAG |
| `GET /health` | status / token / ASR URL |
