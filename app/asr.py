import io
import os
import random
import subprocess
import time
import wave

import requests

ASR_URL = os.getenv("ASR_URL", "https://para-manga-tapes-graphical.trycloudflare.com/asr/transcribe")
MODEL_NAME = "faster-whisper-large-v3-turbo (organizer API)"
SAMPLE_RATE = 16000
# API rejects audio longer than 120 s; keep a margin.
MAX_CHUNK_SEC = 110
TIMEOUT_SEC = 120
MAX_ATTEMPTS = 3
RETRY_STATUSES = {429, 503}


class ASRError(RuntimeError):
    pass


def decode_to_pcm16(data: bytes) -> bytes:
    """Decode any audio format to raw mono 16 kHz PCM16 using ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"],
        input=data,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError(proc.stderr.decode(errors="replace").strip() or "ffmpeg could not decode audio")
    return proc.stdout


def pcm16_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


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


def transcribe(data: bytes, language: str = "en", audio_mode: str = "raw") -> dict:
    pcm = decode_to_pcm16(data)
    duration = len(pcm) / 2 / SAMPLE_RATE
    chunk_bytes = MAX_CHUNK_SEC * SAMPLE_RATE * 2

    t0 = time.perf_counter()
    segments, detected_language, language_probability, reasons = [], None, None, []
    for offset_bytes in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset_bytes:offset_bytes + chunk_bytes]
        offset = offset_bytes / 2 / SAMPLE_RATE
        chunk_end = offset + len(chunk) / 2 / SAMPLE_RATE
        result = _call_api(pcm16_to_wav(chunk), language, audio_mode)

        detected_language = detected_language or result.get("language")
        language_probability = language_probability or result.get("language_probability")
        if result.get("reason"):
            reasons.append(result["reason"])
        for seg in result.get("segments") or []:
            text = seg.get("text", "").strip()
            if not text:
                continue
            start = min(offset + seg["start"], chunk_end)
            end = min(offset + seg["end"], chunk_end)
            segments.append({"id": len(segments), "start": round(start, 3), "end": round(end, 3), "text": text})
    elapsed = time.perf_counter() - t0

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
