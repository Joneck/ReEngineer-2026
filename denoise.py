"""Playback-only mild denoise (UI preview). Pipeline always uses the original.

Default backend: soft spectral gate (subtle). Optional noisereduce / DeepFilterNet
via DENOISE_BACKEND=noisereduce|deepfilternet|spectral_gate.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from app.audio import (
    SAMPLE_RATE,
    decode_to_pcm16,
    estimate_snr_db,
    float_to_pcm16,
    pcm16_to_float,
    pcm16_to_wav,
)

DEFAULT_ATTEN_LIM_DB = float(os.getenv("DENOISE_ATTEN_LIM_DB", "9"))
SNR_DENOISE_THRESHOLD_DB = float(os.getenv("SNR_DENOISE_THRESHOLD_DB", "20"))
NOISE_FLOOR_THRESHOLD_DB = float(os.getenv("NOISE_FLOOR_THRESHOLD_DB", "-50"))
# Mild defaults — keep most of the original signal.
SPECTRAL_STRENGTH = float(os.getenv("DENOISE_SPECTRAL_STRENGTH", "0.55"))
SPECTRAL_FLOOR = float(os.getenv("DENOISE_SPECTRAL_FLOOR", "0.15"))
NOISEREDUCE_PROP = float(os.getenv("DENOISE_PROP_DECREASE", "0.35"))
DENOISE_BACKEND = os.getenv("DENOISE_BACKEND", "spectral_gate").strip().lower()


class DenoiseError(RuntimeError):
    pass


def estimate_noise_floor_db(pcm: bytes, frame_ms: float = 20.0) -> float:
    samples = pcm16_to_float(pcm)
    if samples.size < SAMPLE_RATE // 10:
        return -120.0
    frame = max(1, int(SAMPLE_RATE * frame_ms / 1000.0))
    n = (samples.size // frame) * frame
    powers = np.mean(samples[:n].reshape(-1, frame) ** 2, axis=1) + 1e-12
    k = max(1, int(0.10 * powers.size))
    quiet = float(np.mean(np.partition(powers, k - 1)[:k]))
    return float(10.0 * np.log10(quiet))


def should_denoise(pcm: bytes) -> tuple[bool, dict]:
    snr_db = round(estimate_snr_db(pcm), 2)
    floor_db = round(estimate_noise_floor_db(pcm), 2)
    by_snr = snr_db < SNR_DENOISE_THRESHOLD_DB
    by_floor = floor_db > NOISE_FLOOR_THRESHOLD_DB
    return by_snr or by_floor, {
        "snr_db": snr_db,
        "noise_floor_db": floor_db,
        "by_snr": by_snr,
        "by_floor": by_floor,
        "snr_threshold_db": SNR_DENOISE_THRESHOLD_DB,
        "floor_threshold_db": NOISE_FLOOR_THRESHOLD_DB,
    }


@lru_cache(maxsize=1)
def _df_backend():
    try:
        from df.enhance import enhance, init_df, load_audio, save_audio
    except Exception:
        return None
    model, df_state, _ = init_df()
    return model, df_state, enhance, load_audio, save_audio


def _noisereduce_pcm(pcm: bytes) -> bytes:
    import noisereduce as nr

    x = pcm16_to_float(pcm)
    y = nr.reduce_noise(
        y=x,
        sr=SAMPLE_RATE,
        stationary=True,
        prop_decrease=NOISEREDUCE_PROP,
    )
    y = np.asarray(y, dtype=np.float32)
    if y.size != x.size:
        y = y[: x.size] if y.size > x.size else np.pad(y, (0, x.size - y.size))
    return float_to_pcm16(y)


def _spectral_gate_pcm(
    pcm: bytes,
    strength: float | None = None,
    floor: float | None = None,
) -> bytes:
    """Mild STFT noise gate — default playback denoise."""
    strength = SPECTRAL_STRENGTH if strength is None else float(strength)
    floor = SPECTRAL_FLOOR if floor is None else float(floor)
    x = pcm16_to_float(pcm)
    if x.size < SAMPLE_RATE // 5:
        return pcm
    n_fft, hop = 512, 128
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    xp = np.pad(x, (pad, pad))
    # Same STFT framing as before, without a Python list of frames.
    n_frames = (xp.size - n_fft) // hop + 1
    if n_frames < 1:
        return pcm
    shape = (n_frames, n_fft)
    strides = (xp.strides[0] * hop, xp.strides[0])
    framed = np.lib.stride_tricks.as_strided(xp, shape=shape, strides=strides)
    framed = np.array(framed, dtype=np.float32, copy=True) * window
    spec = np.fft.rfft(framed, axis=1)
    mag = np.abs(spec)
    frame_e = np.sum(mag ** 2, axis=1)
    k = max(1, int(0.15 * frame_e.size))
    quiet_idx = np.argpartition(frame_e, k - 1)[:k]
    noise = np.mean(mag[quiet_idx], axis=0) + 1e-8
    snr_like = mag / noise
    mask = (snr_like / (snr_like + 1.0)) ** strength
    mask = np.clip(mask, floor, 1.0)
    cleaned = np.fft.irfft(spec * mask, n=n_fft, axis=1) * window
    out = np.zeros(xp.size, dtype=np.float32)
    wsum = np.zeros(xp.size, dtype=np.float32)
    win_sq = window ** 2
    for i, start in enumerate(range(0, n_frames * hop, hop)):
        out[start:start + n_fft] += cleaned[i]
        wsum[start:start + n_fft] += win_sq
    y = (out / np.maximum(wsum, 1e-8))[pad:pad + x.size]
    # Match original loudness so preview stays comparable
    rms_in = float(np.sqrt(np.mean(x ** 2)) + 1e-8)
    rms_out = float(np.sqrt(np.mean(y ** 2)) + 1e-8)
    y *= rms_in / rms_out
    return float_to_pcm16(y)


def _deepfilter_pcm(pcm: bytes, atten_lim_db: float) -> bytes:
    backend = _df_backend()
    if backend is None:
        raise DenoiseError("DeepFilterNet not installed")
    model, df_state, enhance, load_audio, save_audio = backend
    temp_dir = Path(os.getenv("DENOISE_TEMP_DIR", "temp"))
    temp_dir.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=temp_dir, suffix=".wav", delete=False) as fin:
        in_path = Path(fin.name)
        fin.write(pcm16_to_wav(pcm))
    with NamedTemporaryFile(dir=temp_dir, suffix=".wav", delete=False) as fout:
        out_path = Path(fout.name)

    try:
        lim = atten_lim_db if atten_lim_db > 0 else 0.01
        noisy_audio, _ = load_audio(str(in_path), sr=df_state.sr())
        enhanced = enhance(model, df_state, noisy_audio, atten_lim_db=lim)
        save_audio(str(out_path), enhanced, df_state.sr())
        return decode_to_pcm16(out_path.read_bytes())
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


def denoise_pcm16(pcm: bytes, atten_lim_db: float | None = None) -> tuple[bytes, str]:
    """Return (denoised_pcm16_16khz, backend_name). Default = mild spectral_gate."""
    lim = DEFAULT_ATTEN_LIM_DB if atten_lim_db is None else float(atten_lim_db)
    backend = DENOISE_BACKEND

    if backend == "noisereduce":
        try:
            return _noisereduce_pcm(pcm), "noisereduce"
        except Exception as e:
            print(f"[denoise] noisereduce failed: {e}", flush=True)
    elif backend == "deepfilternet":
        if _df_backend() is not None:
            try:
                return _deepfilter_pcm(pcm, lim), "deepfilternet"
            except Exception as e:
                print(f"[denoise] deepfilternet failed: {e}", flush=True)

    return _spectral_gate_pcm(pcm), "spectral_gate"


class Denoise:
    """Backward-compatible path-based wrapper."""

    def __init__(self, temp_dir: str = "temp", atten_lim_db: float | None = None):
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.atten_lim_db = DEFAULT_ATTEN_LIM_DB if atten_lim_db is None else float(atten_lim_db)

    def deepFilterDenoise(self, audio_path, atten_lim_db: float | None = None) -> Path:
        input_path = Path(audio_path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku wejściowego: {input_path}")
        pcm = decode_to_pcm16(input_path.read_bytes())
        out_pcm, _ = denoise_pcm16(
            pcm,
            atten_lim_db=atten_lim_db if atten_lim_db is not None else self.atten_lim_db,
        )
        with NamedTemporaryFile(dir=self.temp_dir, suffix=".wav", delete=False) as tmp:
            out_path = Path(tmp.name)
            tmp.write(pcm16_to_wav(out_pcm))
        return out_path
