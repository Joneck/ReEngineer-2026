# RE:HEAR

Analiza audio (ASR + diarizacja) + RAG po transkrypcji.

## Wymagania

- **Python 3.10–3.12** (zalecane **3.10** albo **3.11**)
- [`uv`](https://docs.astral.sh/uv/) — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **ffmpeg** w PATH (`brew install ffmpeg` na macOS)
- konto Hugging Face + token + zaakceptowane warunki modelu  
  [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)

## Po `git pull` — odpalenie

```bash
cd ReEngineer-2026
git checkout rag_module   # albo main, jeśli RAG jest już zmergowany
git pull

# środowisko + zależności
uv sync

# token HF (nie commituj .env)
cp .env.example .env
# edytuj .env → wstaw swój HF_TOKEN=hf_...

# serwer
uv run uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

UI: **http://127.0.0.1:8001/**

Healthcheck: `curl http://127.0.0.1:8001/health`  
W odpowiedzi `"hf_token_set": true` = token jest widoczny.

Jeśli port `8000`/`8001` jest zajęty — zmień `--port`.

## Pierwsze uruchomienie

Przy pierwszym `analyze` / RAG pobiorą się modele (sentence-transformers, wagi pyannote). To normalne i może chwilę potrwać.

## Co robi API

| Endpoint | Opis |
|----------|------|
| `POST /analyze` | diarizacja + ASR; zwraca m.in. `meeting_id` |
| `POST /meetings/{meeting_id}/ask` | pytanie RAG o ten meeting (`{"question":"..."}`) |
| `GET /health` | status / ASR URL / czy jest `HF_TOKEN` |

## Typowe problemy

| Objaw | Co zrobić |
|-------|-----------|
| `uv sync` wisi / pada (torch ~0.5–1 GB) | Python **3.10/3.11**, dobry net; na słabym Macu ustaw `DIARIZATION_DEVICE=cpu` w `.env` |
| `No module named 'chromadb'` (albo inne braki) | `uv sync` w katalogu projektu |
| `onnxruntime` / brak wheel | stary lock albo zły Python — użyj 3.10/3.11 i `uv sync` (w `pyproject.toml` jest override) |
| `HF_TOKEN is not set` | `.env` w rootcie repo (`cp .env.example .env`) + token; bez tego diarizacja nie wstanie |
| błąd ładowania pyannote | zaakceptuj warunki modelu na HF, token z read; pierwsze pobranie wag jest duże |
| ASR 502 / timeout | sprawdź `ASR_URL` w `/health` — tunnel organizatorów mógł paść |
| port zajęty | inna apka na tym porcie → `--port 8002` |
| opcjonalny `noisereduce` | nie jest w core deps; UI denoise = spectral_gate. `uv sync --extra denoise` tylko gdy `DENOISE_BACKEND=noisereduce` |

## Dev notes

- `.env` jest w `.gitignore` — każdy zakłada lokalnie.
- Opcjonalne zmienne: `ASR_URL`, `RAG_API_BASE_URL`, `RAG_API_KEY`, `RAG_CHAT_MODEL`, `DIARIZATION_DEVICE` (`mps` / `cpu`).
- Eval / metryki: katalog `evaluate/` (osobny README).
