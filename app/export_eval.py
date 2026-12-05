"""Export pipeline results to the evaluate.py JSON schema."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from app.audio import SAMPLE_RATE, estimate_snr_db, pcm16_to_float

DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "evaluate" / "results"
SILENCE_DB = -40.0
CLIP_ABS = 0.99


def _spk_label(raw: str, rename: dict[str, str]) -> str:
    if raw in rename:
        return rename[raw]
    # Fallback for unexpected labels (e.g. UNKNOWN).
    safe = re.sub(r"[^0-9A-Za-z]+", "_", raw).strip("_") or "UNK"
    return f"SPK_{safe}"


def _speaker_rename(speakers: list[str]) -> dict[str, str]:
    ordered = sorted(speakers)
    return {name: f"SPK_{i}" for i, name in enumerate(ordered)}


def _eval_flags(u: dict) -> list[str]:
    flags: list[str] = []
    if not (u.get("text") or "").strip():
        flags.append("empty_text")
    if u.get("overlap_ratio", 0) > 0 or "overlap" in (u.get("flags") or []):
        flags.append("overlap")
    # Stable unique order
    return list(dict.fromkeys(flags))


def audio_quality(pcm: bytes | None, snr_db: float | None = None) -> dict:
    if not pcm:
        return {"snr_db": snr_db, "clipping": False, "silence_pct": 0.0}
    samples = pcm16_to_float(pcm)
    if samples.size == 0:
        return {"snr_db": snr_db, "clipping": False, "silence_pct": 0.0}
    clipping = bool(np.any(np.abs(samples) >= CLIP_ABS))
    # Frame-level silence (~20 ms)
    frame = max(1, SAMPLE_RATE // 50)
    n = (samples.size // frame) * frame
    if n == 0:
        silence_pct = 0.0
    else:
        frames = samples[:n].reshape(-1, frame)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        db = 20.0 * np.log10(rms)
        silence_pct = float(100.0 * np.mean(db <= SILENCE_DB))
    if snr_db is None:
        snr_db = round(estimate_snr_db(pcm), 2)
    return {
        "snr_db": snr_db,
        "clipping": clipping,
        "silence_pct": round(silence_pct, 1),
    }


def to_eval_result(pipeline_out: dict, clip_id: str, pcm: bytes | None = None) -> dict:
    """Map internal analyze() output to evaluate result.json schema."""
    speakers = list(pipeline_out.get("speakers") or [])
    utt_speakers = {u["speaker"] for u in pipeline_out.get("utterances") or []}
    rename = _speaker_rename(sorted(set(speakers) | utt_speakers))

    segments = []
    for u in pipeline_out.get("utterances") or []:
        segments.append({
            "speaker": _spk_label(u["speaker"], rename),
            "start": round(float(u["start"]), 3),
            "end": round(float(u["end"]), 3),
            "text": (u.get("text") or "").strip(),
            "flags": _eval_flags(u),
        })

    proc = pipeline_out.get("processing") or {}
    pcm_bytes = pcm if pcm is not None else pipeline_out.get("pcm")
    snr = pipeline_out.get("snr_db")
    return {
        "id": clip_id,
        "mock": False,
        "quality": audio_quality(pcm_bytes, snr_db=snr if isinstance(snr, (int, float)) else None),
        "timings_ms": {
            "normalize": 0,
            "denoise": int(round(float(proc.get("denoise_sec") or 0) * 1000)),
            "diarization": int(round(float(proc.get("diarization_sec") or 0) * 1000)),
            "asr": int(round(float(proc.get("asr_sec") or 0) * 1000)),
        },
        "segments": segments,
    }


def save_eval_result(result: dict, out_dir: Path | str | None = None) -> Path:
    out = Path(out_dir) if out_dir else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['id']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
