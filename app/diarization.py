import os
import threading
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from app.audio import SAMPLE_RATE, float_to_pcm16, pcm16_to_float

warnings.filterwarnings("ignore", module="pyannote")
warnings.filterwarnings("ignore", module="torchaudio")

DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")
SEPARATION_MODEL = os.getenv("SEPARATION_MODEL", "pyannote/speech-separation-ami-1.0")
DEVICE = os.getenv("DIARIZATION_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")

_lock = threading.Lock()


class DiarizationError(RuntimeError):
    pass


# Backwards-compatible alias used by /health and the UI.
MODEL_NAME = DIARIZATION_MODEL


def _token() -> str:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise DiarizationError("HF_TOKEN is not set (add it to .env)")
    return token


def _load(name: str):
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(name, token=_token())
    if pipeline is None:
        raise DiarizationError(
            f"Could not load {name}. Accept its terms on huggingface.co "
            f"(and for separation also pyannote/separation-ami-1.0)."
        )
    pipeline.to(torch.device(DEVICE))
    return pipeline


@lru_cache(maxsize=1)
def get_pipeline():
    return _load(DIARIZATION_MODEL)


@lru_cache(maxsize=1)
def get_separation_pipeline():
    return _load(SEPARATION_MODEL)


def _waveform(pcm: bytes) -> dict:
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
    """Overlap-aware speaker turns only (no separated audio)."""
    with _lock:
        output = get_pipeline()(_waveform(pcm), min_speakers=min_speakers, max_speakers=max_speakers)
    return _summarize(output.speaker_diarization)


def separate(pcm: bytes, min_speakers: int | None = None, max_speakers: int | None = None) -> dict:
    """Diarization + one mono PCM16 track per speaker (other voices suppressed)."""
    with _lock:
        annotation, sources = get_separation_pipeline()(
            _waveform(pcm),
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
    result = _summarize(annotation)
    result["model"] = SEPARATION_MODEL
    if sources is None:
        result["tracks"] = {}
        return result

    # sources.data: (num_samples, num_speakers), aligned with annotation.labels()
    labels = list(annotation.labels())
    n_samples = int(round(len(pcm) / 2))
    tracks: dict[str, bytes] = {}
    for i, speaker in enumerate(labels):
        if i >= sources.data.shape[1]:
            break
        wave = np.asarray(sources.data[:, i], dtype=np.float32)
        if len(wave) < n_samples:
            wave = np.pad(wave, (0, n_samples - len(wave)))
        elif len(wave) > n_samples:
            wave = wave[:n_samples]
        tracks[speaker] = float_to_pcm16(wave)
    result["tracks"] = tracks
    return result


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
