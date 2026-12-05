import os
import threading
import warnings
from functools import lru_cache
from pathlib import Path

from app.audio import SAMPLE_RATE, pcm16_to_float

warnings.filterwarnings("ignore", module="pyannote")
warnings.filterwarnings("ignore", module="torchaudio")

DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")

_lock = threading.Lock()
_device_resolved: str | None = None


class DiarizationError(RuntimeError):
    pass


# Backwards-compatible alias used by /health and the UI.
MODEL_NAME = DIARIZATION_MODEL


def get_device() -> str:
    """Resolve device lazily so importing this module does not pull torch."""
    global _device_resolved
    if _device_resolved is not None:
        return _device_resolved
    env = os.getenv("DIARIZATION_DEVICE")
    if env:
        _device_resolved = env
        return _device_resolved
    import torch

    _device_resolved = "mps" if torch.backends.mps.is_available() else "cpu"
    return _device_resolved


class _DeviceProxy:
    """Stringifies to the resolved device; avoids importing torch at module load."""

    def __str__(self) -> str:
        return get_device()

    def __repr__(self) -> str:
        return get_device()


# /health and callers may use str(DEVICE) or f"{DEVICE}".
DEVICE = _DeviceProxy()


def _token() -> str:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise DiarizationError("HF_TOKEN is not set (add it to .env)")
    return token


@lru_cache(maxsize=1)
def get_pipeline():
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=_token())
    if pipeline is None:
        raise DiarizationError(
            f"Could not load {DIARIZATION_MODEL}. Accept its terms on huggingface.co."
        )
    pipeline.to(torch.device(get_device()))
    return pipeline


def _waveform(pcm: bytes) -> dict:
    import torch

    return {"waveform": torch.from_numpy(pcm16_to_float(pcm)).unsqueeze(0), "sample_rate": SAMPLE_RATE}


def _summarize(annotation) -> dict:
    turns = [
        {"speaker": speaker, "start": round(seg.start, 3), "end": round(seg.end, 3)}
        for seg, _, speaker in annotation.itertracks(yield_label=True)
    ]
    overlaps = [
        {"start": round(seg.start, 3), "end": round(seg.end, 3), "speakers": sorted(annotation.crop(seg).labels())}
        for seg in annotation.get_overlap()
    ]
    return {"speakers": sorted(annotation.labels()), "turns": turns, "overlaps": overlaps}


def diarize(pcm: bytes, min_speakers: int | None = None, max_speakers: int | None = None) -> dict:
    """
    Speaker turns for ASR cuts.

    Prefer exclusive diarization (one speaker per moment) so Whisper gets cleaner
    chunks and speaker assignment stays stable. Overlaps from the full annotation
    are kept only as metadata for the UI.
    """
    with _lock:
        output = get_pipeline()(_waveform(pcm), min_speakers=min_speakers, max_speakers=max_speakers)

    # community-1 / pyannote 4.x: exclusive = no simultaneous labels.
    exclusive = getattr(output, "exclusive_speaker_diarization", None)
    full = getattr(output, "speaker_diarization", output)

    if exclusive is not None:
        result = _summarize(exclusive)
        full_summary = _summarize(full)
        # Keep overlap bands from the overlap-aware annotation for display only.
        result["overlaps"] = full_summary["overlaps"]
        result["speakers"] = sorted(set(result["speakers"]) | set(full_summary["speakers"]))
        return result
    return _summarize(full)



def from_rttm(path: Path) -> dict:
    """Reference diarization from an RTTM file (for evaluation and UI testing)."""
    from pyannote.core import Annotation, Segment

    annotation = Annotation()
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start, dur = float(fields[3]), float(fields[4])
            annotation[Segment(start, start + dur), len(annotation)] = fields[7]
    return _summarize(annotation)
