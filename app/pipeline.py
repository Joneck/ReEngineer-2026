import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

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
DUPLICATE_CONTAINMENT = 0.7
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


def _transcribe_utterance(pcm: bytes, total: float, u: dict, language: str, audio_mode: str,
                          tracks: dict[str, bytes] | None) -> dict:
    if u["end"] - u["start"] < MIN_ASR_SEC or u.get("likely_noise"):
        return {"text": "", "segments": [], "skipped": True}
    source = (tracks or {}).get(u["speaker"], pcm)
    start = max(0.0, u["start"] - PAD_SEC)
    end = min(total, u["end"] + PAD_SEC)
    result = asr.transcribe_chunk(slice_pcm(source, start, end), offset=start, language=language, audio_mode=audio_mode)
    for seg in result["segments"]:
        seg["start"] = round(min(max(seg["start"], u["start"]), u["end"]), 3)
        seg["end"] = round(min(max(seg["end"], u["start"]), u["end"]), 3)
    return {"text": result["text"], "segments": result["segments"], "skipped": False}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _containment(a: list[str], b: list[str]) -> float:
    """Fraction of words of `a` found, in order, inside `b`."""
    if not a:
        return 0.0
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(a)


def _suppress_duplicates(utterances: list[dict]) -> None:
    """When mixed audio leaks into both speakers, keep the text only once."""
    for i, u in enumerate(utterances):
        for v in utterances[i + 1:]:
            if v["start"] >= u["end"]:
                break
            if u["speaker"] == v["speaker"]:
                continue
            if _intersection(u["start"], u["end"], v["start"], v["end"]) < MIN_GROUP_OVERLAP_SEC:
                continue
            for a, b in ((u, v), (v, u)):
                if not a["text"] or not b["text"] or a.get("duplicate_of") is not None:
                    continue
                if (_containment(_words(a["text"]), _words(b["text"])) >= DUPLICATE_CONTAINMENT
                        and a["overlap_ratio"] >= b["overlap_ratio"]):
                    a["suppressed_text"] = a["text"]
                    a["text"] = ""
                    a["duplicate_of"] = b["id"]


def _assign_groups(utterances: list[dict]) -> list[dict]:
    """Group utterances of different speakers that run at the same time."""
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
    elif u.get("duplicate_of") is not None:
        flags.append("duplicate_of_overlapping_speaker")
    elif not u["text"] and not u["asr_skipped"]:
        flags.append("no_speech_recognized")
    elif (u["text"] and u["end"] - u["start"] <= HALLUCINATION_MAX_SEC
          and " ".join(_words(u["text"])) in HALLUCINATION_PHRASES):
        flags.append("possible_hallucination")
    if u.get("rms_rel_db", 0) <= VERY_QUIET_REL_DB:
        flags.append("very_quiet")
    return flags


def analyze(data: bytes, language: str = "en", audio_mode: str = "raw",
            min_speakers: int | None = 1, max_speakers: int | None = 4,
            reference_diarization: dict | None = None,
            mode: str = "separate") -> dict:
    """
    mode:
      - "separate": pyannote speech-separation → per-speaker tracks → Whisper
      - "cut": diarization only → cut mixed audio → Whisper
      - "reference": RTTM turns → cut mixed audio → Whisper
    """
    t_start = time.perf_counter()
    pcm = decode_to_pcm16(data)
    total = duration_sec(pcm)

    tracks: dict[str, bytes] | None = None
    t0 = time.perf_counter()
    if reference_diarization is not None or mode == "reference":
        diar = reference_diarization
        model_name = "reference RTTM"
        mode_used = "reference"
    elif mode == "cut":
        diar = diarization.diarize(pcm, min_speakers=min_speakers, max_speakers=max_speakers)
        model_name = diarization.DIARIZATION_MODEL
        mode_used = "cut"
    else:
        try:
            diar = diarization.separate(pcm, min_speakers=min_speakers, max_speakers=max_speakers)
            tracks = diar.get("tracks") or {}
            model_name = diar.get("model", diarization.SEPARATION_MODEL)
            mode_used = "separate"
        except Exception as e:
            # Separation is gated / heavier; fall back so the UI still works.
            print(f"[pipeline] separation failed ({e}); falling back to cut mode", flush=True)
            diar = diarization.diarize(pcm, min_speakers=min_speakers, max_speakers=max_speakers)
            model_name = diarization.DIARIZATION_MODEL
            mode_used = "cut_fallback"
    diarization_sec = time.perf_counter() - t0

    utterances = _build_utterances(diar["turns"])
    _annotate_overlap(utterances, diar["overlaps"])
    # Loudness is measured on the mixed recording (or separated track if available).
    for u in utterances:
        src = (tracks or {}).get(u["speaker"], pcm)
        u["rms_db"] = round(rms_db(slice_pcm(src, u["start"], u["end"])), 1)
    refs = [u["rms_db"] for u in utterances if u["end"] - u["start"] >= 1.0 and not u.get("overlap_ratio", 0) > 0.8]
    if not refs:
        refs = [u["rms_db"] for u in utterances if u["end"] - u["start"] >= 1.0]
    baseline = statistics.median(refs) if refs else max((u["rms_db"] for u in utterances), default=-60.0)
    for u in utterances:
        u["rms_rel_db"] = round(u["rms_db"] - baseline, 1)
        u["likely_noise"] = (u["end"] - u["start"]) <= NOISE_MAX_SEC and u["rms_rel_db"] <= QUIET_REL_DB

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=ASR_WORKERS) as pool:
        results = list(pool.map(
            lambda u: _transcribe_utterance(pcm, total, u, language, audio_mode, tracks),
            utterances,
        ))
    asr_sec = time.perf_counter() - t0

    for u, r in zip(utterances, results):
        u["text"] = r["text"]
        u["asr_segments"] = r["segments"]
        u["asr_skipped"] = r["skipped"]
        u["audio_source"] = "separated" if tracks and u["speaker"] in tracks else "mixed"

    _suppress_duplicates(utterances)
    groups = _assign_groups(utterances)
    for u in utterances:
        u["flags"] = _flags(u)

    overlap_total = sum(o["end"] - o["start"] for o in diar["overlaps"])
    return {
        "duration_sec": round(total, 3),
        "language": language,
        "mode": mode_used,
        "asr_model": asr.MODEL_NAME,
        "diarization_model": model_name,
        "speakers": diar["speakers"],
        "separated_speakers": sorted((tracks or {}).keys()),
        "overlaps": diar["overlaps"],
        "overlap_total_sec": round(overlap_total, 3),
        "utterances": utterances,
        "groups": groups,
        "diarization_turns": diar["turns"],
        "processing": {
            "diarization_sec": round(diarization_sec, 2),
            "asr_sec": round(asr_sec, 2),
            "asr_requests": sum(not r["skipped"] for r in results),
            "total_sec": round(time.perf_counter() - t_start, 2),
        },
    }
