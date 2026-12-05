#!/usr/bin/env python3
"""
Run Whisper→pyannote on REHEAR clips, save evaluate-format JSON, then score with evaluate.py.

Usage (from repo root, with .env / HF_TOKEN loaded):
    uv run python scripts/run_eval.py
    uv run python scripts/run_eval.py --clips hear_p_001 hear_p_004
    uv run python scripts/run_eval.py --skip-pipeline   # only re-run evaluate.py on existing results/
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load .env if present (HF_TOKEN, ASR_URL, …)
env_path = ROOT / ".env"
if env_path.is_file():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

from app import export_eval, pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch analyze + evaluate.py")
    ap.add_argument(
        "--audio-dir",
        type=Path,
        default=Path(os.getenv("SAMPLES_DIR", Path.home() / "Downloads" / "REHEAR" / "audio")),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "evaluate" / "results",
    )
    ap.add_argument("--ground-truth", type=Path, default=ROOT / "evaluate" / "ground_truth.json")
    ap.add_argument("--label", default="whisper_first")
    ap.add_argument("--language", default="en")
    ap.add_argument("--audio-mode", default="raw", choices=["raw", "enhanced"])
    ap.add_argument("--max-speakers", type=int, default=4)
    ap.add_argument("--clips", nargs="*", help="optional clip ids without .wav, e.g. hear_p_001")
    ap.add_argument("--skip-pipeline", action="store_true", help="only run evaluate.py")
    ap.add_argument("--no-eval", action="store_true", help="only write results, skip evaluate.py")
    a = ap.parse_args()

    if not a.skip_pipeline:
        if not a.audio_dir.is_dir():
            print(f"Brak katalogu audio: {a.audio_dir}", file=sys.stderr)
            return 1
        waves = sorted(a.audio_dir.glob("hear_p_*.wav"))
        if a.clips:
            wanted = {c if c.endswith(".wav") else f"{c}.wav" for c in a.clips}
            waves = [p for p in waves if p.name in wanted]
        if not waves:
            print("Brak klipów do analizy.", file=sys.stderr)
            return 1

        a.out.mkdir(parents=True, exist_ok=True)
        print(f"Analiza {len(waves)} klipów → {a.out}")
        for i, path in enumerate(waves, 1):
            clip_id = path.stem
            print(f"\n=== [{i}/{len(waves)}] {clip_id} ===", flush=True)
            t0 = time.perf_counter()
            data = path.read_bytes()
            result = pipeline.analyze(
                data,
                language=a.language,
                audio_mode=a.audio_mode,
                min_speakers=1,
                max_speakers=a.max_speakers,
            )
            pcm = result.pop("pcm", None)
            doc = export_eval.to_eval_result(result, clip_id, pcm=pcm)
            saved = export_eval.save_eval_result(doc, a.out)
            print(
                f"OK {clip_id}: {len(doc['segments'])} segments, "
                f"{result['processing']['total_sec']} s → {saved}",
                flush=True,
            )
            print(f"elapsed wall {time.perf_counter() - t0:.1f}s", flush=True)

    if a.no_eval:
        return 0

    eval_py = ROOT / "evaluate" / "evaluate.py"
    cmd = [
        sys.executable,
        str(eval_py),
        str(a.out),
        str(a.ground_truth),
        "--label",
        a.label,
        "--history",
        str(ROOT / "evaluate" / "eval_history.jsonl"),
    ]
    print("\n=== evaluate.py ===", flush=True)
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT / "evaluate"))


if __name__ == "__main__":
    raise SystemExit(main())
