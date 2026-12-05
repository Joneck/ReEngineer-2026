# RE:HEAR

Analiza audio (ASR + diarizacja) + RAG po transkrypcji.

## Instrukcje wg systemu

| System | Plik |
|--------|------|
| **macOS** | [README-macOS.md](README-macOS.md) |
| **Windows** | [README-Windows.md](README-Windows.md) |
| **Linux** | [README-Linux.md](README-Linux.md) |
| **Docker** | poniżej |

W skrócie: zainstaluj **uv** + **ffmpeg**, ustaw `HF_TOKEN` w `.env`, odpal skrypt `dev`.

- macOS / Linux → `./scripts/dev.sh`
- Windows (PowerShell) → `.\scripts\dev.ps1`

UI po starcie: **http://127.0.0.1:8001/**

### Docker (wszędzie z Dockerem)

Wymaga pliku `.env` z `HF_TOKEN=hf_...` (skopiuj z `.env.example`). Obraz jest CPU-only.

```bash
cp .env.example .env   # wstaw prawdziwy HF_TOKEN
docker compose up --build
```

UI: **http://127.0.0.1:8001/** · Health: `curl http://127.0.0.1:8001/health`

Cache modeli HF i indeks RAG są w named volumes (`rehear-hf-cache`, `rehear-rag`) — przetrwają restart. Pierwszy build ściąga torch (~1 GB); pierwszy `/analyze` pobiera wagi pyannote.

## Wspólne wymagania

- Python **3.10** (pin w `.python-version`; OK 3.11 / 3.12)
- Hugging Face: token + akceptacja  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
- Pierwszy `uv sync` ściąga torch (~0.5–1 GB) — to normalne

## API

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR; zwraca m.in. `meeting_id` |
| `POST /meetings/{meeting_id}/ask` | pytanie RAG (`{"question":"..."}`) |
| `GET /health` | status / ASR URL / czy jest `HF_TOKEN` |

## Dev notes

- `.env` jest w `.gitignore` — każdy zakłada lokalnie (`cp` / `Copy-Item` z `.env.example`).
- Opcjonalne zmienne: `ASR_URL`, `RAG_API_BASE_URL`, `RAG_API_KEY`, `RAG_CHAT_MODEL`, `DIARIZATION_DEVICE` (`mps` / `cpu`).
- Eval / metryki: katalog `evaluate/` (osobny README).
