"""Send REHEAR clips to the local /transcribe server and compare with ground truth.

Usage:
    uv run python scripts/test_clips.py                 # all clips
    uv run python scripts/test_clips.py hear_p_004      # one clip
"""
import argparse
import json
import re
from pathlib import Path

import requests

DATA_DIR = Path.home() / "Downloads" / "REHEAR"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def normalize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("_", "")).split()


def wer(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(len(ref), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="*")
    parser.add_argument("--server", default="http://localhost:8010")
    parser.add_argument("--audio-mode", default="raw", choices=["raw", "enhanced"])
    args = parser.parse_args()

    gt = {c["id"]: c for c in json.loads((DATA_DIR / "ground_truth.json").read_text())}
    clips = args.clips or sorted(gt)
    OUT_DIR.mkdir(exist_ok=True)

    for clip_id in clips:
        ref = gt[clip_id]
        with open(DATA_DIR / ref["audio"], "rb") as f:
            resp = requests.post(
                f"{args.server}/transcribe",
                files={"file": (f"{clip_id}.wav", f, "audio/wav")},
                data={"language": "en", "audio_mode": args.audio_mode},
                timeout=300,
            )
        resp.raise_for_status()
        result = resp.json()
        (OUT_DIR / f"{clip_id}_{args.audio_mode}.json").write_text(json.dumps(result, indent=1))

        ref_segments = sorted(ref["segments"], key=lambda s: s["start_sec"])
        ref_text = " ".join(s["text"] for s in ref_segments)
        score = wer(normalize(ref_text), normalize(result["text"]))
        noise = ref.get("artificial_noise_global_snr_db")

        print("=" * 100)
        print(f"{clip_id} | noise SNR: {noise if noise is not None else 'none'} dB | "
              f"processing: {result['processing_sec']} s | WER ~ {score:.0%}")
        print("-" * 100)
        print("WHISPER (organizer API):")
        for s in result["segments"]:
            print(f"  [{s['start']:6.2f}-{s['end']:6.2f}] {s['text']}")
        print("GROUND TRUTH:")
        for s in ref_segments:
            print(f"  [{s['start_sec']:6.2f}-{s['end_sec']:6.2f}] {s['speaker']}: {s['text']}")
    print("=" * 100)
    print(f"JSON saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
