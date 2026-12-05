import io
import subprocess
import wave

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2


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
        w.setsampwidth(BYTES_PER_SAMPLE)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def float_to_pcm16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def duration_sec(pcm: bytes) -> float:
    return len(pcm) / BYTES_PER_SAMPLE / SAMPLE_RATE


def rms_db(pcm: bytes) -> float:
    samples = pcm16_to_float(pcm)
    if samples.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(samples ** 2)) + 1e-6))


def slice_pcm(pcm: bytes, start: float, end: float) -> bytes:
    a = max(0, int(start * SAMPLE_RATE)) * BYTES_PER_SAMPLE
    b = min(len(pcm), int(end * SAMPLE_RATE) * BYTES_PER_SAMPLE)
    return pcm[a:b]
