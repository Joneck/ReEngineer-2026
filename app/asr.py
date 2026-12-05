import os
import random
import time

import requests

from app.audio import BYTES_PER_SAMPLE, SAMPLE_RATE, decode_to_pcm16, duration_sec, pcm16_to_wav

ASR_URL = os.getenv("ASR_URL", "https://para-manga-tapes-graphical.trycloudflare.com/asr/transcribe")
MODEL_NAME = "faster-whisper-large-v3-turbo (organizer API)"
# API rejects audio longer than 120 s; keep a margin.
MAX_CHUNK_SEC = 110
TIMEOUT_SEC = 120
MAX_ATTEMPTS = 3
RETRY_STATUSES = {429, 503}


class ASRError(RuntimeError):
    pass


def _call_api(wav: bytes, language: str, audio_mode: str) -> dict:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(
                ASR_URL,
                files={"file": ("audio.wav", wav, "audio/wav")},
                data={"audio_mode": audio_mode, "language": language},
                timeout=TIMEOUT_SEC,
            )
        except requests.RequestException as e:
            if attempt == MAX_ATTEMPTS:
                raise ASRError(f"ASR API unreachable: {e}") from e
        else:
            if resp.ok:
                return resp.json()
            if resp.status_code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                raise ASRError(f"ASR API error {resp.status_code}: {resp.text[:300]}")
        time.sleep(2 + random.random() * 3)
    raise AssertionError("unreachable")


def transcribe_chunk(pcm: bytes, offset: float = 0.0, language: str = "en", audio_mode: str = "raw") -> dict:
    """Transcribe one PCM16 chunk (<= MAX_CHUNK_SEC); segment times are shifted by `offset`."""
    chunk_end = offset + duration_sec(pcm)
    result = _call_api(pcm16_to_wav(pcm), language, audio_mode)
    segments = []
    for seg in result.get("segments") or []:
        text = seg.get("text", "").strip()
        if text:
            segments.append({
                "start": round(min(offset + seg["start"], chunk_end), 3),
                "end": round(min(offset + seg["end"], chunk_end), 3),
                "text": text,
            })
    return {
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "language": result.get("language"),
        "language_probability": result.get("language_probability"),
        "reason": result.get("reason"),
    }


def transcribe(
    data: bytes | None = None,
    language: str = "en",
    audio_mode: str = "raw",
    *,
    pcm: bytes | None = None,
) -> dict:
    """Transcribe audio. Pass `pcm` to skip a redundant ffmpeg decode."""
    if pcm is None:
        if data is None:
            raise ValueError("transcribe requires data or pcm")
        pcm = decode_to_pcm16(data)
    duration = duration_sec(pcm)
    chunk_bytes = MAX_CHUNK_SEC * SAMPLE_RATE * BYTES_PER_SAMPLE

    t0 = time.perf_counter()
    segments, detected_language, language_probability, reasons = [], None, None, []
    for offset_bytes in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset_bytes:offset_bytes + chunk_bytes]
        result = transcribe_chunk(chunk, offset_bytes / BYTES_PER_SAMPLE / SAMPLE_RATE, language, audio_mode)
        detected_language = detected_language or result["language"]
        language_probability = language_probability or result["language_probability"]
        if result["reason"]:
            reasons.append(result["reason"])
        segments.extend(result["segments"])
    elapsed = time.perf_counter() - t0

    for i, seg in enumerate(segments):
        seg["id"] = i
    return {
        "model": MODEL_NAME,
        "audio_mode": audio_mode,
        "language": detected_language,
        "language_probability": language_probability,
        "duration_sec": round(duration, 3),
        "processing_sec": round(elapsed, 2),
        "real_time_factor": round(elapsed / duration, 3) if duration else None,
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "reasons": reasons,
    }
