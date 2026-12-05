#!/usr/bin/env python3
"""
Porównanie wyników systemu z ground_truth.json (tekst + mówcy) i śledzenie postępów.

Uruchomienie:
    python evaluate.py results/ ground_truth.json --label "baseline"
    python evaluate.py results/ ground_truth.json --label "po odszumianiu"

  results/  = katalog z plikami <id>.json (np. hear_p_001.json) albo jeden plik z listą wyników.
  Format wyniku (zgodny z result.json z naszego pipeline'u):
      {"id": "hear_p_001",
       "segments": [{"speaker": "SPK_0", "start": 0.0, "end": 6.9, "text": "..."}]}
  Akceptowane są też nazwy pól start_sec / end_sec (jak w ground_truth).

GŁÓWNA METRYKA (jedna liczba do porównywania przebiegów): cpWER  (niżej = lepiej)
  cpWER = WER liczony osobno dla każdego mówcy, po optymalnym dopasowaniu nazw
  mówców z wyniku do nazw z ground_truth (SPK_0 -> A itd.). Łapie jednocześnie
  błędy tekstu ORAZ błędy przypisania do mówcy, a nazwy mówców nie mają znaczenia,
  liczy się tylko spójność (ta sama osoba = ten sam identyfikator).

Metryki pomocnicze (do diagnozy, co się zmieniło):
  WER      - błędy samego tekstu, bez mówców (niżej = lepiej)
  SpkAcc   - jaka część czasu mówienia jest przypisana do właściwego mówcy
             po optymalnym dopasowaniu nazw (wyżej = lepiej)

Każdy przebieg jest dopisywany do eval_history.jsonl, a wynik porównywany z poprzednim.
Zależności: tylko biblioteka standardowa (scipy opcjonalnie, przyspiesza dopasowanie).
"""

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

FILLERS = {"um", "uh", "uhm", "mm", "hmm", "mhm", "erm", "er"}


# ----------------------------------------------------------------- tekst

def normalize(text, drop_fillers=False):
    """Małe litery, bez interpunkcji; myślnik i podkreślenie traktowane jak spacja."""
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"[_\-]", " ", t)
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    words = [w.strip("'") for w in t.split()]
    words = [w for w in words if w]
    if drop_fillers:
        words = [w for w in words if w not in FILLERS]
    return words


def edit_distance(a, b):
    """Odległość Levenshteina na listach słów (podstawienie, wstawienie, usunięcie = 1)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1]


# ------------------------------------------------------------- dopasowanie

def assign(cost):
    """Optymalne przypisanie dla kwadratowej macierzy kosztów (minimalizacja).
    Zwraca listę par (wiersz, kolumna)."""
    n = len(cost)
    if n == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:
        pass
    if n <= 8:
        best, best_perm = None, None
        for perm in itertools.permutations(range(n)):
            c = sum(cost[i][perm[i]] for i in range(n))
            if best is None or c < best:
                best, best_perm = c, perm
        return list(enumerate(best_perm))
    print("UWAGA: więcej niż 8 mówców bez scipy - dopasowanie zachłanne (zainstaluj scipy).",
          file=sys.stderr)
    pairs, used = [], set()
    for i in range(n):
        j = min((j for j in range(n) if j not in used), key=lambda j: cost[i][j])
        used.add(j)
        pairs.append((i, j))
    return pairs


def square(matrix, n, fill=0):
    out = [[fill] * n for _ in range(n)]
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            out[i][j] = v
    return out


# ----------------------------------------------------------------- metryki

def speaker_texts(segments, drop_fillers):
    """Tekst każdego mówcy = jego segmenty posklejane w kolejności czasu."""
    by = {}
    for s in sorted(segments, key=lambda s: s["start"]):
        by.setdefault(str(s["speaker"]), []).extend(normalize(s["text"], drop_fillers))
    return by


def cpwer(ref_segs, hyp_segs, drop_fillers):
    ref = speaker_texts(ref_segs, drop_fillers)
    hyp = speaker_texts(hyp_segs, drop_fillers)
    rn, hn = sorted(ref), sorted(hyp)
    n = max(len(rn), len(hn))
    cost = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            r = ref[rn[i]] if i < len(rn) else []
            h = hyp[hn[j]] if j < len(hn) else []
            cost[i][j] = edit_distance(r, h)
    pairs = assign(cost)
    errors = sum(cost[i][j] for i, j in pairs)
    mapping = {hn[j]: rn[i] for i, j in pairs if i < len(rn) and j < len(hn)}
    ref_words = sum(len(v) for v in ref.values())
    return errors, ref_words, mapping


def plain_wer(ref_segs, hyp_segs, drop_fillers):
    def flat(segs):
        out = []
        for s in sorted(segs, key=lambda s: s["start"]):
            out.extend(normalize(s["text"], drop_fillers))
        return out
    r, h = flat(ref_segs), flat(hyp_segs)
    return edit_distance(r, h), len(r)


def speaker_time_accuracy(ref_segs, hyp_segs):
    """Czas, w którym mówca z wyniku (po dopasowaniu nazw) pokrywa się z właściwym mówcą,
    podzielony przez łączny czas mówienia w ground_truth."""
    rn = sorted({str(s["speaker"]) for s in ref_segs})
    hn = sorted({str(s["speaker"]) for s in hyp_segs})
    total = sum(max(0.0, s["end"] - s["start"]) for s in ref_segs)
    if total <= 0 or not hn:
        return 0.0, total
    ov = [[0.0] * len(hn) for _ in rn]
    for r in ref_segs:
        for h in hyp_segs:
            o = min(r["end"], h["end"]) - max(r["start"], h["start"])
            if o > 0:
                ov[rn.index(str(r["speaker"]))][hn.index(str(h["speaker"]))] += o
    n = max(len(rn), len(hn))
    big = square(ov, n)
    pairs = assign([[-v for v in row] for row in big])
    matched = sum(big[i][j] for i, j in pairs)
    return min(matched, total), total


# ------------------------------------------------------------------ wczyt

def load_segments(raw):
    segs = []
    for s in raw:
        segs.append({
            "speaker": s.get("speaker", "?"),
            "start": float(s.get("start", s.get("start_sec", 0.0))),
            "end": float(s.get("end", s.get("end_sec", 0.0))),
            "text": s.get("text", "") or "",
        })
    return segs


def load_results(path):
    p = Path(path)
    items = []
    if p.is_dir():
        for f in sorted(p.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            d.setdefault("id", f.stem)
            items.append(d)
    else:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and "results" in d:
            d = d["results"]
        items = d if isinstance(d, list) else [d]
    return {str(d["id"]): load_segments(d.get("segments", [])) for d in items if "id" in d}


# --------------------------------------------------------------- ewaluacja

def evaluate(gt, hyps, drop_fillers):
    clips = {}
    for clip in gt:
        cid = clip["id"]
        ref = load_segments(clip["segments"])
        missing = cid not in hyps
        hyp = hyps.get(cid, [])
        w_err, w_ref = plain_wer(ref, hyp, drop_fillers)
        c_err, c_ref, mapping = cpwer(ref, hyp, drop_fillers)
        matched, total = speaker_time_accuracy(ref, hyp)
        clips[cid] = {
            "noisy": clip.get("artificial_noise_global_snr_db") is not None,
            "missing": missing,
            "ref_words": w_ref, "wer_err": w_err, "cp_err": c_err,
            "matched_sec": matched, "ref_sec": total,
            "ref_spk": len({s["speaker"] for s in ref}),
            "hyp_spk": len({s["speaker"] for s in hyp}),
            "mapping": mapping,
        }
    return clips


def rates(c):
    return {
        "wer": c["wer_err"] / c["ref_words"] if c["ref_words"] else 0.0,
        "cpwer": c["cp_err"] / c["ref_words"] if c["ref_words"] else 0.0,
        "spk_acc": c["matched_sec"] / c["ref_sec"] if c["ref_sec"] else 0.0,
    }


def aggregate(clips):
    """Średnie ważone (suma błędów / suma słów), więc dłuższe klipy liczą się bardziej."""
    ids = list(clips.values())
    if not ids:
        return {"wer": 0.0, "cpwer": 0.0, "spk_acc": 0.0}
    words = sum(c["ref_words"] for c in ids)
    secs = sum(c["ref_sec"] for c in ids)
    return {
        "wer": sum(c["wer_err"] for c in ids) / words if words else 0.0,
        "cpwer": sum(c["cp_err"] for c in ids) / words if words else 0.0,
        "spk_acc": sum(c["matched_sec"] for c in ids) / secs if secs else 0.0,
    }


# ----------------------------------------------------------------- historia

def load_history(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def verdict(delta, eps):
    if delta < -eps:
        return "LEPIEJ"
    if delta > eps:
        return "GORZEJ"
    return "BEZ ZMIAN"


def pct(x):
    return f"{100 * x:5.1f}%"


def signed(d):
    return f"{100 * d:+.1f} pp"


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Ewaluacja wyników vs ground_truth (tekst + mówcy).")
    ap.add_argument("results", help="katalog z <id>.json albo plik z listą wyników")
    ap.add_argument("ground_truth", nargs="?", default="ground_truth.json")
    ap.add_argument("--label", default="", help="opis przebiegu, np. 'po odszumianiu'")
    ap.add_argument("--history", default="eval_history.jsonl", help="plik historii przebiegów")
    ap.add_argument("--no-save", action="store_true", help="nie dopisuj przebiegu do historii")
    ap.add_argument("--drop-fillers", action="store_true",
                    help="ignoruj wtrącenia (um, uh, mm-hmm) w obu tekstach")
    ap.add_argument("--eps", type=float, default=0.005,
                    help="próg zmiany cpWER uznawanej za różnicę (domyślnie 0.005 = 0.5 pp)")
    ap.add_argument("-v", "--verbose", action="store_true", help="pokaż mapowanie mówców")
    a = ap.parse_args()

    gt = json.loads(Path(a.ground_truth).read_text(encoding="utf-8"))
    hyps = load_results(a.results)
    gt_ids = {c["id"] for c in gt}
    for cid in sorted(gt_ids - set(hyps)):
        print(f"UWAGA: brak wyniku dla {cid} - liczony jako pusty (wszystkie słowa pominięte)")
    for cid in sorted(set(hyps) - gt_ids):
        print(f"UWAGA: wynik {cid} nie ma odpowiednika w ground_truth - pominięty")

    clips = evaluate(gt, hyps, a.drop_fillers)
    total = aggregate(clips)
    clean = aggregate({k: v for k, v in clips.items() if not v["noisy"]})
    noisy = aggregate({k: v for k, v in clips.items() if v["noisy"]})

    history = load_history(a.history)
    prev = history[-1] if history else None
    if prev and set(prev.get("clips", {})) != set(clips):
        print("UWAGA: poprzedni przebieg dotyczył innego zestawu klipów - porównanie przybliżone")

    # ---- tabela per klip
    print()
    head = f"{'klip':<12}{'szum':<6}{'WER':>8}{'cpWER':>8}{'SpkAcc':>8}{'mówcy':>8}"
    if prev:
        head += f"{'Δ cpWER':>11}"
    print(head)
    print("-" * len(head))
    for cid, c in clips.items():
        r = rates(c)
        row = (f"{cid:<12}{'12dB' if c['noisy'] else '-':<6}{pct(r['wer']):>8}{pct(r['cpwer']):>8}"
               f"{pct(r['spk_acc']):>8}{str(c['hyp_spk']) + '/' + str(c['ref_spk']):>8}")
        if prev and cid in prev.get("clips", {}):
            row += f"{signed(r['cpwer'] - prev['clips'][cid]['cpwer']):>11}"
        elif prev:
            row += f"{'-':>11}"
        if c["missing"]:
            row += "  (brak wyniku)"
        print(row)
        if a.verbose:
            mp = ", ".join(f"{h}->{r_}" for h, r_ in sorted(c["mapping"].items())) or "brak"
            print(f"{'':<12}mapowanie mówców (wynik->gt): {mp}")
    print("-" * len(head))
    for name, agg in (("RAZEM", total), ("czyste", clean), ("szum 12dB", noisy)):
        print(f"{name:<18}{pct(agg['wer']):>8}{pct(agg['cpwer']):>8}{pct(agg['spk_acc']):>8}")
    print("(mówcy = liczba w wyniku / liczba w ground_truth)")

    # ---- werdykt
    print()
    print(f"GŁÓWNA METRYKA  cpWER = {pct(total['cpwer']).strip()}   (niżej = lepiej)")
    if prev:
        p = prev["summary"]
        d = total["cpwer"] - p["cpwer"]
        name = prev.get("label") or prev.get("ts", "poprzedni")
        print(f"vs poprzedni ({name}): {verdict(d, a.eps)}  {signed(d)}")
        print(f"   WER    {signed(total['wer'] - p['wer'])}   SpkAcc {signed(total['spk_acc'] - p['spk_acc'])}")
        if abs(d) > a.eps:
            dw, ds = total["wer"] - p["wer"], total["spk_acc"] - p["spk_acc"]
            if abs(ds) > abs(dw) and abs(ds) > a.eps:
                print("   zmiana wynika głównie z przypisania do mówców (diarizacja)")
            elif abs(dw) > a.eps:
                print("   zmiana wynika głównie z tekstu (ASR)")
        worse = [cid for cid, c in clips.items()
                 if cid in prev.get("clips", {})
                 and rates(c)["cpwer"] - prev["clips"][cid]["cpwer"] > a.eps]
        if worse:
            print(f"   klipy, które się pogorszyły: {', '.join(worse)}")
    else:
        print("pierwszy przebieg - zapisany jako punkt odniesienia")
    if history:
        best = min(history, key=lambda h: h["summary"]["cpwer"])
        if total["cpwer"] <= best["summary"]["cpwer"]:
            print("najlepszy wynik w historii")
        else:
            print(f"najlepszy w historii: {pct(best['summary']['cpwer']).strip()} "
                  f"({best.get('label') or best.get('ts')})")

    # ---- zapis
    if not a.no_save:
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "label": a.label,
            "drop_fillers": a.drop_fillers,
            "summary": total,
            "clips": {cid: rates(c) for cid, c in clips.items()},
        }
        with open(a.history, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"\nzapisano przebieg do {a.history}")


if __name__ == "__main__":
    main()
