from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app import asr

MAX_UPLOAD_BYTES = 50 * 1024 * 1024

app = FastAPI(title="RE:HEAR")


@app.get("/health")
def health():
    return {"status": "ok", "asr_url": asr.ASR_URL, "model": asr.MODEL_NAME}


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    language: Literal["en", "pl", "auto"] = Form("en"),
    audio_mode: Literal["raw", "enhanced"] = Form("raw"),
):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    try:
        result = asr.transcribe(data, language=language, audio_mode=audio_mode)
    except ValueError as e:
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    except asr.ASRError as e:
        raise HTTPException(502, str(e)) from e
    return {"filename": file.filename, **result}
