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


def analyze(data: bytes, language: str = "en", audio_mode: str = "raw",
            min_speakers: int | None = 1, max_speakers: int | None = 4) -> dict:
    """Whisper on full mix → assign ASR segments to pyannote speakers by time overlap.

    Always uses the original upload — denoise is playback-only in the UI.
    """
    t_start = time.perf_counter()
    pcm = decode_to_pcm16(data)
    total = duration_sec(pcm)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_asr = pool.submit(asr.transcribe, data, language, audio_mode)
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

    overlap_total = sum(o["end"] - o["start"] for o in diar["overlaps"])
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
        "processing": {
            "diarization_sec": round(diarization_sec, 2),
            "asr_sec": round(asr_sec, 2),
            "asr_requests": max(1, int((total + asr.MAX_CHUNK_SEC - 1) // asr.MAX_CHUNK_SEC)),
            "total_sec": round(time.perf_counter() - t_start, 2),
        },
    }
