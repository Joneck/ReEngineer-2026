#!/usr/bin/env python3
"""
Generator mockowych wyników (result.json) do testowania evaluate.py PRZED gotowym rozwiązaniem.

Bierze ground_truth.json i psuje go w kontrolowany, powtarzalny sposób:
  - zmienia nazwy mówców (A -> SPK_2 itd.), bo nazwy w prawdziwym systemie będą inne,
  - gubi, podmienia i dodaje słowa (błędy ASR), częściej na klipach z szumem,
  - krótkie wtrącenia ("Right", "Mm-hmm") często znikają (pusty tekst, flaga empty_text),
  - część segmentów dostaje złego mówcę (błędy diarizacji), a przy poziomie bad
    dwóch mówców bywa sklejonych w jednego,
  - czasy są lekko przesunięte, tekst ma wielkie litery i interpunkcję jak z Whispera.

Użycie:
    python make_mock_results.py ground_truth.json --level medium --out results
    python make_mock_results.py ground_truth.json --level good   --out results_good
    python make_mock_results.py ground_truth.json --level bad    --out results_bad

Poziomy: good < medium < bad (jakość maleje), więc do testu historii w evaluate.py
uruchom kolejno np. bad, medium, good i obserwuj werdykty LEPIEJ.
Ten sam --seed daje zawsze te same pliki.
"""

import argparse
import json
import random
from pathlib import Path

LEVELS = {
    #         usunięte  podmienione  dodane   zły mówca  zgubione krótkie  sklejeni mówcy
    "good":   dict(dele=0.03, sub=0.03, ins=0.01, spk=0.02, short=0.15, merge=0.0),
    "medium": dict(dele=0.08, sub=0.08, ins=0.02, spk=0.10, short=0.40, merge=0.0),
    "bad":    dict(dele=0.18, sub=0.15, ins=0.04, spk=0.30, short=0.70, merge=0.5),
}
NOISE_FACTOR = 1.5  # klipy z szumem są trudniejsze


def corrupt_text(text, p, rng, vocab):
    out = []
    for w in text.split():
        r = rng.random()
        if r < p["dele"]:
            continue
        if r < p["dele"] + p["sub"]:
            out.append(rng.choice(vocab))
        else:
            out.append(w)
        if rng.random() < p["ins"]:
            out.append(rng.choice(vocab))
    return " ".join(out)


def punctuate(text):
    """Imitacja wyniku Whispera: wielka litera na początku i kropka na końcu."""
    if not text:
        return text
    return text[0].upper() + text[1:] + "."


def overlaps(seg, others):
    return any(o is not seg and min(o["end_sec"], seg["end_sec"]) - max(o["start_sec"], seg["start_sec"]) > 0
               for o in others)


def make_clip(clip, level, rng):
    p = dict(LEVELS[level])
    noisy = clip.get("artificial_noise_global_snr_db") is not None
    if noisy:
        for k in ("dele", "sub", "ins", "spk"):
            p[k] = min(0.9, p[k] * NOISE_FACTOR)

    speakers = sorted({s["speaker"] for s in clip["segments"]})
    names = [f"SPK_{i}" for i in range(len(speakers))]
    rng.shuffle(names)
    rename = dict(zip(speakers, names))
    if p["merge"] and len(speakers) > 2 and rng.random() < p["merge"]:
        a, b = rng.sample(speakers, 2)           # diarizacja skleja dwóch mówców
        rename[b] = rename[a]
    all_names = sorted(set(rename.values()))

    vocab = sorted({w for s in clip["segments"] for w in s["text"].split()}) or ["the"]
    segs = []
    for s in clip["segments"]:
        text = s["text"]
        short = len(text.split()) <= 2
        if short and rng.random() < p["short"]:
            text = ""                             # ASR nic nie zwraca dla krótkiego wtrącenia
        else:
            text = corrupt_text(text, p, rng, vocab)
        speaker = rename[s["speaker"]]
        if rng.random() < p["spk"] and len(all_names) > 1:
            speaker = rng.choice([n for n in all_names if n != speaker])
        flags = []
        if not text:
            flags.append("empty_text")
        if overlaps(s, clip["segments"]):
            flags.append("overlap")
        if noisy:
            flags.append("low_snr")
        start = max(0.0, s["start_sec"] + rng.uniform(-0.3, 0.3))
        end = min(clip["duration_sec"], max(start + 0.1, s["end_sec"] + rng.uniform(-0.3, 0.3)))
        segs.append({
            "speaker": speaker,
            "start": round(start, 3),
            "end": round(end, 3),
            "text": punctuate(text),
            "flags": flags,
        })

    return {
        "id": clip["id"],
        "mock": True,
        "quality": {
            "snr_db": 12.0 if noisy else round(rng.uniform(20, 30), 1),
            "clipping": False,
            "silence_pct": round(rng.uniform(2, 15), 1),
        },
        "timings_ms": {
            "normalize": rng.randint(80, 200),
            "denoise": rng.randint(500, 1500) if noisy else 0,
            "diarization": rng.randint(2000, 5000),
            "asr": rng.randint(4000, 12000),
        },
        "segments": segs,
    }


def main():
    ap = argparse.ArgumentParser(description="Generator mockowych wyników do testów evaluate.py")
    ap.add_argument("ground_truth", nargs="?", default="ground_truth.json")
    ap.add_argument("--level", choices=list(LEVELS), default="medium")
    ap.add_argument("--out", default="results", help="katalog wyjściowy (domyślnie results)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    gt = json.loads(Path(a.ground_truth).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, clip in enumerate(gt):
        rng = random.Random(a.seed * 1000 + i)
        res = make_clip(clip, a.level, rng)
        (out / f"{clip['id']}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"zapisano {len(gt)} plików ({a.level}) do {out}/")


if __name__ == "__main__":
    main()
