import os
import threading
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from fastapi.responses import FileResponse, Response

from app import asr, diarization, export_eval, pipeline
from app.audio import decode_to_pcm16, pcm16_to_wav

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", Path.home() / "Downloads" / "REHEAR" / "audio"))
EVAL_OUT_DIR = Path(os.getenv("EVAL_OUT_DIR", Path(__file__).resolve().parent.parent / "evaluate" / "results"))

app = FastAPI(title="RE:HEAR")
# meeting_id -> shared MeetingRag (one encoder + Chroma client for the process)
meeting_rags: dict[str, object] = {}
# Display-only labels. Never rewrite utterances / diarization / eval / Chroma speaker IDs.
meeting_aliases: dict[str, dict[str, str]] = {}
# meeting_id -> {"original_wav": bytes, "denoised_wav": bytes|None}
# Analysis always uses original; denoised is playback-only (lazy).
meeting_audio: dict[str, dict] = {}
# meeting_id -> utterances (+ filename) for full-context LLM reports
meeting_transcripts: dict[str, dict] = {}

_rag_lock = threading.Lock()
_shared_rag = None


class AskRequest(BaseModel):
    question: str


class ReportRequest(BaseModel):
    instruction: str
    format: Literal["txt", "md"] = "md"


class SpeakerAliasesRequest(BaseModel):
    aliases: dict[str, str]


def _get_shared_rag():
    """One MeetingRag per process — avoids reloading MiniLM / reopening Chroma."""
    global _shared_rag
    if _shared_rag is not None:
        return _shared_rag
    with _rag_lock:
        if _shared_rag is None:
            from rag import MeetingRag

            try:
                _shared_rag = MeetingRag(persist_dir=os.getenv("RAG_PERSIST_DIR", "rag_hf_db"))
            except Exception as e:
                raise HTTPException(503, f"RAG initialization failed: {e}") from e
        return _shared_rag


def _register_meeting() -> tuple[str, object]:
    meeting_id = uuid.uuid4().hex
    rag = _get_shared_rag()
    meeting_rags[meeting_id] = rag
    meeting_aliases[meeting_id] = {}
    return meeting_id, rag


def _normalize_aliases(raw: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for sid, name in raw.items():
        key = str(sid).strip()
        if not key:
            continue
        val = str(name).strip()
        out[key] = val or key
    return out


def _display_speaker(speaker_id: str, aliases: dict[str, str]) -> str:
    alias = aliases.get(speaker_id, "").strip()
    return alias if alias else speaker_id


def _drop_meeting(meeting_id: str) -> None:
    meeting_rags.pop(meeting_id, None)
    meeting_aliases.pop(meeting_id, None)
    meeting_audio.pop(meeting_id, None)
    meeting_transcripts.pop(meeting_id, None)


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
        # Don't import torch just for health — real device resolves on first diarize.
        "diarization_device": os.getenv("DIARIZATION_DEVICE") or "auto",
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
    try:
        result = asr.transcribe(data, language=language, audio_mode=audio_mode)
    except ValueError as e:
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    except asr.ASRError as e:
        raise HTTPException(502, str(e)) from e
    meeting_id, meeting_rag = _register_meeting()
    try:
        meeting_rag.addTranscription(meeting_id, result.get("segments", []))
    except Exception as e:
        _drop_meeting(meeting_id)
        raise HTTPException(503, f"Could not index transcript: {e}") from e
    meeting_transcripts[meeting_id] = {
        "filename": file.filename,
        "utterances": list(result.get("segments") or []),
    }
    return {
        "filename": file.filename,
        "meeting_id": meeting_id,
        "speaker_aliases": meeting_aliases[meeting_id],
        **result,
    }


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
    try:
        pcm = decode_to_pcm16(data)
        original_wav = pcm16_to_wav(pcm)
    except ValueError as e:
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    try:
        # Single decode shared with ASR + diarization.
        result = pipeline.analyze(
            language=language,
            audio_mode=audio_mode,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            pcm=pcm,
        )
    except ValueError as e:
        raise HTTPException(422, f"Could not decode audio: {e}") from e
    except diarization.DiarizationError as e:
        raise HTTPException(503, str(e)) from e
    except asr.ASRError as e:
        raise HTTPException(502, str(e)) from e

    meeting_id, meeting_rag = _register_meeting()
    try:
        meeting_rag.addTranscription(meeting_id, result.get("utterances", []))
    except Exception as e:
        _drop_meeting(meeting_id)
        raise HTTPException(503, f"Could not index transcript: {e}") from e

    pcm = result.pop("pcm", None)
    # Eval uses stable diarization IDs — aliases must not touch this.
    eval_doc = export_eval.to_eval_result(result, clip_id, pcm=pcm)
    saved = export_eval.save_eval_result(eval_doc, EVAL_OUT_DIR)

    for sid in result.get("speakers") or []:
        meeting_aliases[meeting_id].setdefault(str(sid), str(sid))

    meeting_audio[meeting_id] = {
        "original_wav": original_wav,
        "denoised_wav": None,
    }
    meeting_transcripts[meeting_id] = {
        "filename": file.filename,
        "utterances": list(result.get("utterances") or []),
    }

    return {
        "filename": file.filename,
        "meeting_id": meeting_id,
        "saved_path": str(saved),
        "eval_result": eval_doc,
        "speaker_aliases": dict(meeting_aliases[meeting_id]),
        "audio_url": f"/meetings/{meeting_id}/audio",
        "audio_original_url": f"/meetings/{meeting_id}/audio/original",
        "audio_denoised_url": f"/meetings/{meeting_id}/audio/denoised",
        **result,
    }


@app.get("/meetings/{meeting_id}/audio")
@app.get("/meetings/{meeting_id}/audio/original")
def get_meeting_audio_original(meeting_id: str):
    """Original upload audio — this is what the pipeline analyzed."""
    stored = meeting_audio.get(meeting_id)
    if not stored or not stored.get("original_wav"):
        raise HTTPException(404, "Meeting audio not found; analyze again")
    return Response(
        content=stored["original_wav"],
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/meetings/{meeting_id}/audio/denoised")
def get_meeting_audio_denoised(meeting_id: str):
    """Playback-only denoise preview — never used by ASR/diarization."""
    stored = meeting_audio.get(meeting_id)
    if not stored or not stored.get("original_wav"):
        raise HTTPException(404, "Meeting audio not found; analyze again")
    if not stored.get("denoised_wav"):
        try:
            from denoise import denoise_pcm16

            pcm = decode_to_pcm16(stored["original_wav"])
            out_pcm, backend = denoise_pcm16(pcm)
            stored["denoised_wav"] = pcm16_to_wav(out_pcm)
            stored["denoise_backend"] = backend
        except Exception as e:
            raise HTTPException(503, f"Denoise preview failed: {e}") from e
    return Response(
        content=stored["denoised_wav"],
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-Denoise-Backend": str(stored.get("denoise_backend") or ""),
        },
    )


@app.put("/meetings/{meeting_id}/speakers")
def set_speaker_aliases(meeting_id: str, request: SpeakerAliasesRequest):
    """Rename speakers for display / RAG prompts only. Does not re-analyze audio."""
    if meeting_id not in meeting_rags:
        raise HTTPException(404, "Meeting not found; upload and analyze the audio again")
    meeting_aliases[meeting_id] = _normalize_aliases(request.aliases)
    return {"meeting_id": meeting_id, "speaker_aliases": meeting_aliases[meeting_id]}


@app.get("/meetings/{meeting_id}/speakers")
def get_speaker_aliases(meeting_id: str):
    if meeting_id not in meeting_rags:
        raise HTTPException(404, "Meeting not found; upload and analyze the audio again")
    return {"meeting_id": meeting_id, "speaker_aliases": meeting_aliases.get(meeting_id, {})}


@app.post("/meetings/{meeting_id}/ask")
def ask_meeting(meeting_id: str, request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be empty")
    meeting_rag = meeting_rags.get(meeting_id)
    if meeting_rag is None:
        raise HTTPException(404, "Meeting not found; upload and analyze the audio again")
    aliases = meeting_aliases.get(meeting_id, {})
    try:
        answer, docs, metas = meeting_rag.ask(
            question,
            meeting_id=meeting_id,
            speaker_aliases=aliases,
        )
    except Exception as e:
        raise HTTPException(502, f"RAG answer generation failed: {e}") from e

    evidence = [
        {
            "segment_id": str(meta.get("segment_id", "")),
            "start": float(meta.get("start", 0)),
            "end": float(meta.get("end", 0)),
            # Stable analysis ID (unchanged) + optional display label
            "speaker": meta.get("speaker", "UNKNOWN"),
            "speaker_display": _display_speaker(str(meta.get("speaker", "UNKNOWN")), aliases),
            "text": doc,
        }
        for doc, meta in zip(docs, metas)
    ]
    return {
        "meeting_id": meeting_id,
        "answer": answer,
        "evidence": evidence,
        "speaker_aliases": aliases,
    }


@app.post("/meetings/{meeting_id}/report")
def report_meeting(meeting_id: str, request: ReportRequest):
    """Generate a custom LLM report from the full meeting transcript and return file content."""
    instruction = request.instruction.strip()
    if not instruction:
        raise HTTPException(422, "Report instruction cannot be empty")
    meeting_rag = meeting_rags.get(meeting_id)
    stored = meeting_transcripts.get(meeting_id)
    if meeting_rag is None or stored is None:
        raise HTTPException(404, "Meeting not found; upload and analyze the audio again")
    aliases = meeting_aliases.get(meeting_id, {})
    try:
        content = meeting_rag.generate_report(
            instruction,
            stored.get("utterances") or [],
            fmt=request.format,
            speaker_aliases=aliases,
            filename=stored.get("filename"),
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        err = str(e)
        if "530" in err or "502" in err or "503" in err:
            raise HTTPException(
                502,
                "Organizer LLM tunnel is down or overloaded (Cloudflare "
                f"{err}). Report uses the same LLM as chat — retry in a moment "
                "or update RAG_API_BASE_URL if the tunnel URL changed.",
            ) from e
        raise HTTPException(502, f"Report generation failed: {e}") from e

    ext = "md" if request.format == "md" else "txt"
    stem = Path(str(stored.get("filename") or meeting_id)).stem or meeting_id
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem) or "rehear"
    return {
        "meeting_id": meeting_id,
        "format": ext,
        "filename": f"{safe}_report.{ext}",
        "content": content,
        "instruction": instruction,
    }
