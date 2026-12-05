import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from app import asr, diarization
from app.audio import decode_to_pcm16, duration_sec, rms_db, slice_pcm

MERGE_GAP_SEC = 0.5
MAX_UTTERANCE_SEC = 30.0
PAD_SEC = 0.2
# Whisper hallucinates on very short chunks.
MIN_ASR_SEC = 0.6
# Organizer asks for few concurrent requests per team.
ASR_WORKERS = 2
OVERLAP_FLAG_RATIO = 0.3
MIN_GROUP_OVERLAP_SEC = 0.2
# Phrases Whisper is known to invent on short or near-silent chunks.
HALLUCINATION_PHRASES = {
    "thank you", "thanks for watching", "thank you for watching",
    "you", "bye", "thank you very much",
}
HALLUCINATION_MAX_SEC = 2.5
# Loudness relative to the clip's typical speech (median of utterances >= 1 s).
QUIET_REL_DB = -12.0
VERY_QUIET_REL_DB = -20.0
NOISE_MAX_SEC = 2.0


def _intersection(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _build_utterances(turns: list[dict]) -> list[dict]:
    """Merge close turns of the same speaker, then split anything longer than MAX_UTTERANCE_SEC."""
    merged: dict[str, list[dict]] = {}
    for t in sorted(turns, key=lambda t: t["start"]):
        group = merged.setdefault(t["speaker"], [])
        if group and t["start"] - group[-1]["end"] <= MERGE_GAP_SEC and t["end"] - group[-1]["start"] <= MAX_UTTERANCE_SEC:
            group[-1]["end"] = max(group[-1]["end"], t["end"])
        else:
            group.append({"speaker": t["speaker"], "start": t["start"], "end": t["end"]})

    utterances = []
    for group in merged.values():
        for u in group:
            start = u["start"]
            while start < u["end"]:
                end = min(start + MAX_UTTERANCE_SEC, u["end"])
                utterances.append({"speaker": u["speaker"], "start": round(start, 3), "end": round(end, 3)})
                start = end
    utterances.sort(key=lambda u: (u["start"], u["end"]))
    for i, u in enumerate(utterances):
        u["id"] = i
    return utterances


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


def _transcribe_utterance(pcm: bytes, total: float, u: dict, language: str, audio_mode: str) -> dict:
    if u["end"] - u["start"] < MIN_ASR_SEC or u.get("likely_noise"):
        return {"text": "", "segments": [], "skipped": True}
    start = max(0.0, u["start"] - PAD_SEC)
    end = min(total, u["end"] + PAD_SEC)
    result = asr.transcribe_chunk(slice_pcm(pcm, start, end), offset=start, language=language, audio_mode=audio_mode)
    for seg in result["segments"]:
        seg["start"] = round(min(max(seg["start"], u["start"]), u["end"]), 3)
        seg["end"] = round(min(max(seg["end"], u["start"]), u["end"]), 3)
    return {"text": result["text"], "segments": result["segments"], "skipped": False}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _assign_groups(utterances: list[dict]) -> list[dict]:
    """Group nearby utterances; simultaneous groups are rare with exclusive diarization."""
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
    """Pick the diarization turn with the largest time overlap; fall back to midpoint."""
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
    """Assign each Whisper segment to a pyannote speaker, then merge consecutive same-speaker runs."""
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


def _whisper_log(segments: list[dict], text: str, *, source: str) -> dict:
    """Raw Whisper payload for UI / debug (before speaker assignment)."""
    lines = [
        f"[{seg.get('start', 0):.2f}–{seg.get('end', 0):.2f}] {seg.get('text', '')}"
        for seg in segments
    ]
    return {
        "source": source,
        "text": text,
        "segments": segments,
        "segment_count": len(segments),
        "lines": lines,
    }


def _finalize(pcm: bytes, diar: dict, utterances: list[dict], *, language: str, mode_used: str,
              model_name: str, diarization_sec: float, asr_sec: float, asr_requests: int,
              t_start: float, whisper_log: dict | None = None) -> dict:
    _annotate_overlap(utterances, diar["overlaps"])
    _annotate_loudness(pcm, utterances)
    groups = _assign_groups(utterances)
    for u in utterances:
        u["flags"] = _flags(u)

    overlap_total = sum(o["end"] - o["start"] for o in diar["overlaps"])
    result = {
        "duration_sec": round(duration_sec(pcm), 3),
        "language": language,
        "mode": mode_used,
        "asr_model": asr.MODEL_NAME,
        "diarization_model": model_name,
        "speakers": diar["speakers"] if diar["speakers"] else sorted({u["speaker"] for u in utterances}),
        "overlaps": diar["overlaps"],
        "overlap_total_sec": round(overlap_total, 3),
        "utterances": utterances,
        "groups": groups,
        "diarization_turns": diar["turns"],
        "processing": {
            "diarization_sec": round(diarization_sec, 2),
            "asr_sec": round(asr_sec, 2),
            "asr_requests": asr_requests,
            "total_sec": round(time.perf_counter() - t_start, 2),
        },
    }
    if whisper_log is not None:
        result["whisper_log"] = whisper_log
        result["full_transcript"] = whisper_log.get("text") or ""
    return result


def _analyze_cut(pcm: bytes, total: float, diar: dict, language: str, audio_mode: str,
                 mode_used: str, model_name: str, diarization_sec: float, t_start: float) -> dict:
    utterances = _build_utterances(diar["turns"])
    _annotate_loudness(pcm, utterances)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=ASR_WORKERS) as pool:
        results = list(pool.map(
            lambda u: _transcribe_utterance(pcm, total, u, language, audio_mode),
            utterances,
        ))
    asr_sec = time.perf_counter() - t0

    raw_segments = []
    for u, r in zip(utterances, results):
        u["text"] = r["text"]
        u["asr_segments"] = r["segments"]
        u["asr_skipped"] = r["skipped"]
        u["audio_source"] = "mixed"
        for seg in r["segments"]:
            raw_segments.append({
                **seg,
                "utterance_id": u["id"],
                "speaker_hint": u["speaker"],
                "skipped": False,
            })
        if r["skipped"]:
            raw_segments.append({
                "start": u["start"],
                "end": u["end"],
                "text": "",
                "utterance_id": u["id"],
                "speaker_hint": u["speaker"],
                "skipped": True,
                "skip_reason": "likely_noise" if u.get("likely_noise") else "too_short",
            })

    raw_segments.sort(key=lambda s: (s["start"], s["end"]))
    full_text = " ".join(s["text"] for s in raw_segments if s.get("text")).strip()
    wlog = _whisper_log(raw_segments, full_text, source="per_utterance_cuts")
    print(f"[whisper_log] mode={mode_used} segments={wlog['segment_count']}", flush=True)
    print("[whisper_log] full text:", full_text, flush=True)
    for line in wlog["lines"]:
        print("[whisper_log]", line, flush=True)
    return _finalize(
        pcm, diar, utterances,
        language=language, mode_used=mode_used, model_name=model_name,
        diarization_sec=diarization_sec, asr_sec=asr_sec,
        asr_requests=sum(not r["skipped"] for r in results), t_start=t_start,
        whisper_log=wlog,
    )


def analyze(data: bytes, language: str = "en", audio_mode: str = "raw",
            min_speakers: int | None = 1, max_speakers: int | None = 4,
            reference_diarization: dict | None = None,
            mode: str = "cut") -> dict:
    """
    mode:
      - "cut": pyannote diarization → cut mixed audio → Whisper
      - "whisper_first": Whisper on full mix → assign segments to pyannote speakers
      - "reference": RTTM turns → cut mixed audio → Whisper
    """
    t_start = time.perf_counter()
    pcm = decode_to_pcm16(data)
    total = duration_sec(pcm)

    if reference_diarization is not None or mode == "reference":
        t0 = time.perf_counter()
        diar = reference_diarization
        diarization_sec = time.perf_counter() - t0
        return _analyze_cut(
            pcm, total, diar, language, audio_mode,
            "reference", "reference RTTM", diarization_sec, t_start,
        )

    if mode == "whisper_first":
        # ASR and diarization are independent — run together.
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_asr = pool.submit(asr.transcribe, data, language, audio_mode)
            fut_diar = pool.submit(diarization.diarize, pcm, min_speakers, max_speakers)
            transcript = fut_asr.result()
            diar = fut_diar.result()
        wall = time.perf_counter() - t0
        asr_sec = float(transcript.get("processing_sec") or wall)
        diarization_sec = max(0.0, wall)  # wall-clock of the parallel stage

        utterances = _utterances_from_full_asr(transcript["segments"], diar["turns"])
        print("[whisper_log] full transcript:", transcript["text"], flush=True)
        for line in _whisper_log(transcript["segments"], transcript["text"], source="full_mix")["lines"]:
            print("[whisper_log]", line, flush=True)
        return _finalize(
            pcm, diar, utterances,
            language=language, mode_used="whisper_first", model_name=diarization.DIARIZATION_MODEL,
            diarization_sec=diarization_sec, asr_sec=asr_sec,
            asr_requests=max(1, int((total + asr.MAX_CHUNK_SEC - 1) // asr.MAX_CHUNK_SEC)),
            t_start=t_start,
            whisper_log=_whisper_log(transcript["segments"], transcript["text"], source="full_mix"),
        )

    t0 = time.perf_counter()
    diar = diarization.diarize(pcm, min_speakers=min_speakers, max_speakers=max_speakers)
    diarization_sec = time.perf_counter() - t0
    return _analyze_cut(
        pcm, total, diar, language, audio_mode,
        "cut", diarization.DIARIZATION_MODEL, diarization_sec, t_start,
    )
