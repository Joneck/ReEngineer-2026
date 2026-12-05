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


def estimate_snr_db(pcm: bytes, frame_ms: float = 20.0) -> float:
    """Blind single-channel SNR estimate from frame energies (no clean reference).

    Noise ≈ mean power of the quietest 10% frames; signal ≈ mean of the loudest 30%.
    Returns SNR in dB; low/empty audio → 0.
    """
    samples = pcm16_to_float(pcm)
    if samples.size < SAMPLE_RATE // 10:
        return 0.0
    frame = max(1, int(SAMPLE_RATE * frame_ms / 1000.0))
    n = (samples.size // frame) * frame
    if n < frame * 4:
        return 0.0
    powers = np.mean(samples[:n].reshape(-1, frame) ** 2, axis=1) + 1e-12
    n_noise = max(1, int(0.10 * powers.size))
    n_sig = max(1, int(0.30 * powers.size))
    noise = float(np.mean(np.partition(powers, n_noise - 1)[:n_noise]))
    signal = float(np.mean(np.partition(powers, powers.size - n_sig)[-n_sig:]))
    if signal <= noise:
        return 0.0
    return float(10.0 * np.log10((signal - noise) / noise))


def slice_pcm(pcm: bytes, start: float, end: float) -> bytes:
    a = max(0, int(start * SAMPLE_RATE)) * BYTES_PER_SAMPLE
    b = min(len(pcm), int(end * SAMPLE_RATE) * BYTES_PER_SAMPLE)
    return pcm[a:b]
