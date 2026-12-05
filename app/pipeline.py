import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from app import asr, diarization
from app.audio import decode_to_pcm16, duration_sec, rms_db, slice_pcm

MERGE_GAP_SEC = 0.5
MAX_UTTERANCE_SEC = 30.0
OVERLAP_FLAG_RATIO = 0.3
MIN_GROUP_OVERLAP_SEC = 0.2
HALLUCINATION_PHRASES = {
    "thank you", "thanks for watching", "thank you for watching",
    "you", "bye", "thank you very much",
}
HALLUCINATION_MAX_SEC = 2.5
QUIET_REL_DB = -12.0
VERY_QUIET_REL_DB = -20.0
NOISE_MAX_SEC = 2.0
# Show amber timeline bands / dim transcript when uncertainty >= this.
UNCERTAINTY_SHOW_THRESHOLD = 0.35
WEAK_ASSIGN_RATIO = 0.3


def _intersection(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _annotate_overlap(utterances: list[dict], overlaps: list[dict]) -> None:
    for u in utterances:
        overlap_sec, others = 0.0, set()
        for o in overlaps:
            if u["speaker"] not in o["speakers"]:
                continue
            inter = _intersection(u["start"], u["end"], o["start"], o["end"])
            if inter > 0:
                overlap_sec += inter
                others.update(s for s in o["speakers"] if s != u["speaker"])
        length = u["end"] - u["start"]
        u["overlap_sec"] = round(overlap_sec, 3)
        u["overlap_ratio"] = round(overlap_sec / length, 3) if length > 0 else 0.0
        u["overlap_with"] = sorted(others)


def _annotate_loudness(pcm: bytes, utterances: list[dict]) -> None:
    for u in utterances:
        u["rms_db"] = round(rms_db(slice_pcm(pcm, u["start"], u["end"])), 1)
    refs = [u["rms_db"] for u in utterances if u["end"] - u["start"] >= 1.0]
    baseline = statistics.median(refs) if refs else (max((u["rms_db"] for u in utterances), default=-60.0))
    for u in utterances:
        u["rms_rel_db"] = round(u["rms_db"] - baseline, 1)
        length = u["end"] - u["start"]
        u["likely_noise"] = length <= NOISE_MAX_SEC and u["rms_rel_db"] <= QUIET_REL_DB


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _assign_groups(utterances: list[dict]) -> list[dict]:
    parent = list(range(len(utterances)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, u in enumerate(utterances):
        for j in range(i + 1, len(utterances)):
            v = utterances[j]
            if v["start"] >= u["end"]:
                break
            if u["speaker"] != v["speaker"] and _intersection(u["start"], u["end"], v["start"], v["end"]) >= MIN_GROUP_OVERLAP_SEC:
                parent[find(j)] = find(i)

    members: dict[int, list[dict]] = {}
    for i, u in enumerate(utterances):
        members.setdefault(find(i), []).append(u)

    groups = []
    for gid, items in enumerate(sorted(members.values(), key=lambda us: min(u["start"] for u in us))):
        for u in items:
            u["group"] = gid
        groups.append({
            "id": gid,
            "start": min(u["start"] for u in items),
            "end": max(u["end"] for u in items),
            "speakers": sorted({u["speaker"] for u in items}),
            "utterance_ids": [u["id"] for u in items],
            "simultaneous": len({u["speaker"] for u in items}) > 1,
        })
    return groups


def _flags(u: dict) -> list[str]:
    flags = []
    if u["overlap_ratio"] >= OVERLAP_FLAG_RATIO:
        flags.append("overlap")
    if u.get("likely_noise"):
        flags.append("likely_noise")
    if u["asr_skipped"] and not u.get("likely_noise"):
        flags.append("too_short_for_asr")
    elif not u["text"] and not u["asr_skipped"]:
        flags.append("no_speech_recognized")
    elif (u["text"] and u["end"] - u["start"] <= HALLUCINATION_MAX_SEC
          and " ".join(_words(u["text"])) in HALLUCINATION_PHRASES):
        flags.append("possible_hallucination")
    if u.get("rms_rel_db", 0) <= VERY_QUIET_REL_DB:
        flags.append("very_quiet")
    if u.get("unassigned"):
        flags.append("no_diarization_match")
    return flags


def _annotate_uncertainty(utterances: list[dict]) -> None:
    """Heuristic trust score from existing flags / loudness / diar↔ASR fit.

    Not a model confidence — aggregates known failure modes for UI warnings.
    """
    for u in utterances:
        score = 0.0
        reasons: list[str] = []
        flags = set(u.get("flags") or [])
        length = max(0.0, float(u["end"]) - float(u["start"]))

        if "possible_hallucination" in flags:
            score += 0.45
            reasons.append("possible_hallucination")
        if "no_speech_recognized" in flags:
            score += 0.40
            reasons.append("no_speech_recognized")
        if "no_diarization_match" in flags or u.get("unassigned"):
            score += 0.35
            reasons.append("no_diarization_match")
        if "likely_noise" in flags:
            score += 0.30
            reasons.append("likely_noise")
        if "very_quiet" in flags:
            score += 0.25
            reasons.append("very_quiet")
        if "too_short_for_asr" in flags:
            score += 0.15
            reasons.append("too_short_for_asr")

        ov_ratio = float(u.get("overlap_ratio") or 0.0)
        if ov_ratio > 0:
            score += min(0.35, ov_ratio * 0.5)
            reasons.append("overlap")

        assign = float(u.get("assign_overlap_sec") or 0.0)
        if length >= 0.4 and assign / length < WEAK_ASSIGN_RATIO and not u.get("unassigned"):
            score += 0.20
            reasons.append("weak_diar_asr_fit")

        score = round(min(1.0, score), 3)
        # unique reasons, stable order
        seen = set()
        uniq = []
        for r in reasons:
            if r not in seen:
                seen.add(r)
                uniq.append(r)
        u["uncertainty"] = score
        u["uncertainty_reasons"] = uniq
        u["low_trust"] = score >= UNCERTAINTY_SHOW_THRESHOLD


def _uncertain_regions(utterances: list[dict]) -> list[dict]:
    """Merge overlapping low-trust utterances into timeline bands."""
    items = sorted(
        (u for u in utterances if u.get("low_trust")),
        key=lambda u: (u["start"], u["end"]),
    )
    if not items:
        return []

    regions: list[dict] = []
    cur_start = items[0]["start"]
    cur_end = items[0]["end"]
    cur_ids = [items[0]["id"]]
    cur_score = float(items[0].get("uncertainty") or 0)
    cur_reasons = list(items[0].get("uncertainty_reasons") or [])

    for u in items[1:]:
        if u["start"] <= cur_end + 0.15:
            cur_end = max(cur_end, u["end"])
            cur_ids.append(u["id"])
            cur_score = max(cur_score, float(u.get("uncertainty") or 0))
            for r in u.get("uncertainty_reasons") or []:
                if r not in cur_reasons:
                    cur_reasons.append(r)
        else:
            regions.append({
                "start": round(cur_start, 3),
                "end": round(cur_end, 3),
                "uncertainty": round(cur_score, 3),
                "utterance_ids": cur_ids,
                "reasons": cur_reasons,
            })
            cur_start, cur_end = u["start"], u["end"]
            cur_ids = [u["id"]]
            cur_score = float(u.get("uncertainty") or 0)
            cur_reasons = list(u.get("uncertainty_reasons") or [])

    regions.append({
        "start": round(cur_start, 3),
        "end": round(cur_end, 3),
        "uncertainty": round(cur_score, 3),
        "utterance_ids": cur_ids,
        "reasons": cur_reasons,
    })
    return regions


def _speaker_for_segment(seg: dict, turns: list[dict]) -> tuple[str | None, float]:
    best_speaker, best_ov = None, 0.0
    for t in turns:
        ov = _intersection(seg["start"], seg["end"], t["start"], t["end"])
        if ov > best_ov:
            best_ov = ov
            best_speaker = t["speaker"]
    if best_speaker is not None:
        return best_speaker, best_ov

    mid = (seg["start"] + seg["end"]) / 2
    nearest, nearest_dist = None, float("inf")
    for t in turns:
        if t["start"] <= mid <= t["end"]:
            return t["speaker"], 0.0
        dist = t["start"] - mid if mid < t["start"] else mid - t["end"]
        if dist < nearest_dist:
            nearest_dist = dist
            nearest = t["speaker"]
    return nearest, 0.0


def _utterances_from_full_asr(segments: list[dict], turns: list[dict]) -> list[dict]:
    if not segments:
        return []

    labeled = []
    for seg in segments:
        speaker, ov = _speaker_for_segment(seg, turns)
        labeled.append({
            "speaker": speaker or "UNKNOWN",
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"],
            "asr_segments": [seg],
            "unassigned": speaker is None,
            "assign_overlap_sec": round(ov, 3),
        })

    merged: list[dict] = []
    for item in labeled:
        prev = merged[-1] if merged else None
        if (prev and prev["speaker"] == item["speaker"]
                and item["start"] - prev["end"] <= MERGE_GAP_SEC
                and item["end"] - prev["start"] <= MAX_UTTERANCE_SEC):
            prev["end"] = item["end"]
            prev["text"] = f"{prev['text']} {item['text']}".strip()
            prev["asr_segments"].extend(item["asr_segments"])
            prev["unassigned"] = prev["unassigned"] or item["unassigned"]
            prev["assign_overlap_sec"] = round(prev["assign_overlap_sec"] + item["assign_overlap_sec"], 3)
        else:
            merged.append({**item, "asr_segments": list(item["asr_segments"])})

    for i, u in enumerate(merged):
        u["id"] = i
        u["asr_skipped"] = False
        u["audio_source"] = "full_mix"
        u["start"] = round(u["start"], 3)
        u["end"] = round(u["end"], 3)
    return merged


def _whisper_log(segments: list[dict], text: str) -> dict:
    lines = [
        f"[{seg.get('start', 0):.2f}–{seg.get('end', 0):.2f}] {seg.get('text', '')}"
        for seg in segments
    ]
    return {
        "source": "full_mix",
        "text": text,
        "segments": segments,
        "segment_count": len(segments),
        "lines": lines,
    }


def analyze(
    data: bytes | None = None,
    language: str = "en",
    audio_mode: str = "raw",
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    *,
    pcm: bytes | None = None,
) -> dict:
    """Whisper on full mix → assign ASR segments to pyannote speakers by time overlap.

    Always uses the original upload — denoise is playback-only in the UI.
    Pass `pcm` (16 kHz mono PCM16) to avoid decoding the upload more than once.
    """
    t_start = time.perf_counter()
    if pcm is None:
        if data is None:
            raise ValueError("analyze requires data or pcm")
        pcm = decode_to_pcm16(data)
    total = duration_sec(pcm)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        # Reuse decoded PCM — no second/third ffmpeg pass.
        fut_asr = pool.submit(asr.transcribe, None, language, audio_mode, pcm=pcm)
        fut_diar = pool.submit(diarization.diarize, pcm, min_speakers, max_speakers)
        transcript = fut_asr.result()
        diar = fut_diar.result()
    wall = time.perf_counter() - t0
    asr_sec = float(transcript.get("processing_sec") or wall)
    # Wall clock of the parallel stage (diarization often finishes first).
    diarization_sec = max(0.0, wall)

    utterances = _utterances_from_full_asr(transcript["segments"], diar["turns"])
    wlog = _whisper_log(transcript["segments"], transcript["text"])
    print(f"[whisper_log] segments={wlog['segment_count']}", flush=True)
    print("[whisper_log] full text:", transcript["text"], flush=True)
    for line in wlog["lines"]:
        print("[whisper_log]", line, flush=True)

    _annotate_overlap(utterances, diar["overlaps"])
    _annotate_loudness(pcm, utterances)
    groups = _assign_groups(utterances)
    for u in utterances:
        u["flags"] = _flags(u)
    _annotate_uncertainty(utterances)
    uncertain = _uncertain_regions(utterances)

    overlap_total = sum(o["end"] - o["start"] for o in diar["overlaps"])
    low_trust_n = sum(1 for u in utterances if u.get("low_trust"))
    return {
        "duration_sec": round(total, 3),
        "language": language,
        "mode": "whisper_first",
        "asr_model": asr.MODEL_NAME,
        "diarization_model": diarization.DIARIZATION_MODEL,
        "speakers": diar["speakers"] if diar["speakers"] else sorted({u["speaker"] for u in utterances}),
        "overlaps": diar["overlaps"],
        "overlap_total_sec": round(overlap_total, 3),
        "utterances": utterances,
        "groups": groups,
        "diarization_turns": diar["turns"],
        "pcm": pcm,  # for export quality metrics; stripped before HTTP response
        "whisper_log": wlog,
        "full_transcript": transcript["text"] or "",
        "uncertain_regions": uncertain,
        "uncertainty": {
            "threshold": UNCERTAINTY_SHOW_THRESHOLD,
            "low_trust_utterances": low_trust_n,
            "region_count": len(uncertain),
            "note": "Heuristic warnings from loudness / overlap / ASR-diar fit — not model confidence",
        },
        "processing": {
            "diarization_sec": round(diarization_sec, 2),
            "asr_sec": round(asr_sec, 2),
            "asr_requests": max(1, int((total + asr.MAX_CHUNK_SEC - 1) // asr.MAX_CHUNK_SEC)),
            "total_sec": round(time.perf_counter() - t_start, 2),
        },
    }
