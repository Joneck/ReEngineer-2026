import os
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from fastapi.responses import FileResponse

from app import asr, diarization, export_eval, pipeline
from rag import MeetingRag

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", Path.home() / "Downloads" / "REHEAR" / "audio"))
EVAL_OUT_DIR = Path(os.getenv("EVAL_OUT_DIR", Path(__file__).resolve().parent.parent / "evaluate" / "results"))

app = FastAPI(title="RE:HEAR")
meeting_rags: dict[str, MeetingRag] = {}


class AskRequest(BaseModel):
    question: str


def _create_meeting_rag() -> tuple[str, MeetingRag]:
    meeting_id = uuid.uuid4().hex
    try:
        rag = MeetingRag(persist_dir=os.getenv("RAG_PERSIST_DIR", "rag_hf_db"))
    except Exception as e:
        raise HTTPException(503, f"RAG initialization failed: {e}") from e
    meeting_rags[meeting_id] = rag
    return meeting_id, rag


def _read_upload(file: UploadFile) -> bytes:
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large")
    return data


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "asr_url": asr.ASR_URL,
        "asr_model": asr.MODEL_NAME,
        "diarization_model": diarization.DIARIZATION_MODEL,
        "diarization_device": diarization.DEVICE,
        "hf_token_set": bool(os.getenv("HF_TOKEN")),
        "pipeline": "whisper_first",
        "eval_out_dir": str(EVAL_OUT_DIR),
    }


@app.get("/samples")
def list_samples():
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(p.name for p in SAMPLES_DIR.glob("*.wav"))


@app.get("/samples/{name}")
def get_sample(name: str):
    path = (SAMPLES_DIR / name).resolve()
    if path.parent != SAMPLES_DIR.resolve() or not path.is_file():
        raise HTTPException(404, "Sample not found")
    return FileResponse(path, media_type="audio/wav")


@app.post("/transcribe")
def transcribe(
    file: UploadFile = File(...),
    language: Literal["en", "pl", "auto"] = Form("en"),
    audio_mode: Literal["raw", "enhanced"] = Form("raw"),
):
    data = _read_upload(file)
    meeting_id, meeting_rag = _create_meeting_rag()
    try:
        result = asr.transcribe(data, language=language, audio_mode=audio_mode)
    except ValueError as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    except asr.ASRError as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(502, str(e)) from e
    try:
        meeting_rag.addTranscription(meeting_id, result.get("segments", []))
    except Exception as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(503, f"Could not index transcript: {e}") from e
    return {"filename": file.filename, "meeting_id": meeting_id, **result}


@app.post("/analyze")
def analyze(
    file: UploadFile = File(...),
    language: Literal["en", "pl", "auto"] = Form("en"),
    audio_mode: Literal["raw", "enhanced"] = Form("raw"),
    min_speakers: int = Form(1),
    max_speakers: int = Form(4),
):
    data = _read_upload(file)
    clip_id = Path(file.filename or "clip").stem
    meeting_id, meeting_rag = _create_meeting_rag()
    try:
        result = pipeline.analyze(data, language, audio_mode, min_speakers, max_speakers)
    except ValueError as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    except diarization.DiarizationError as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(503, str(e)) from e
    except asr.ASRError as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(502, str(e)) from e

    try:
        meeting_rag.addTranscription(meeting_id, result.get("utterances", []))
    except Exception as e:
        meeting_rags.pop(meeting_id, None)
        raise HTTPException(503, f"Could not index transcript: {e}") from e

    pcm = result.pop("pcm", None)
    eval_doc = export_eval.to_eval_result(result, clip_id, pcm=pcm)
    saved = export_eval.save_eval_result(eval_doc, EVAL_OUT_DIR)

    return {
        "filename": file.filename,
        "meeting_id": meeting_id,
        "saved_path": str(saved),
        "eval_result": eval_doc,
        **result,
    }


@app.post("/meetings/{meeting_id}/ask")
def ask_meeting(meeting_id: str, request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be empty")
    meeting_rag = meeting_rags.get(meeting_id)
    if meeting_rag is None:
        raise HTTPException(404, "Meeting not found; upload and analyze the audio again")
    try:
        answer, docs, metas = meeting_rag.ask(question, meeting_id=meeting_id)
    except Exception as e:
        raise HTTPException(502, f"RAG answer generation failed: {e}") from e

    evidence = [
        {
            "segment_id": str(meta.get("segment_id", "")),
            "start": float(meta.get("start", 0)),
            "end": float(meta.get("end", 0)),
            "speaker": meta.get("speaker", "UNKNOWN"),
            "text": doc,
        }
        for doc, meta in zip(docs, metas)
    ]
    return {"meeting_id": meeting_id, "answer": answer, "evidence": evidence}
