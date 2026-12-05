# RE:HEAR — portable CPU image (FastAPI + pyannote + RAG)
FROM python:3.10-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    # CPU wheels only — smaller / runs without NVIDIA
    UV_TORCH_BACKEND=cpu \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    RAG_PERSIST_DIR=/data/rag_hf_db \
    DIARIZATION_DEVICE=cpu \
    PORT=8001

# Install deps first for better layer caching
COPY pyproject.toml uv.lock ./
# Bez --frozen: lock z macOS może nie pokrywać linux+cpu torch wheels
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --python 3.10

COPY app ./app
COPY rag.py denoise.py ./

RUN mkdir -p /cache/huggingface /data/rag_hf_db /app/temp

EXPOSE 8001

# .venv from uv sync is on PATH via `uv run`
CMD ["sh", "-c", "uv run uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
