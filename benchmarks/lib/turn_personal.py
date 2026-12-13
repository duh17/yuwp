"""`turn sources personal`: your own saved Yuwp dictation recordings as an eval-only source.

PRIVACY: the owner approved these recordings for local evaluation only ("nothing
leaves this Mac"). Transcripts are read in memory to label pauses and are never
printed, logged, or written: outputs are audio-derived trials, numeric labels,
ids (file basenames), and aggregate counts. Everything lives under
<eval>/personal/ (local-only). Never use this source for training.

Selection: recordings with a .json + .wav pair, 3-60 s long, a nonempty
transcript, and a transcript that does not repeat 3+ times across the folder
(replayed fixtures). Stratified by month x language (zh = transcript contains a
CJK character), split tune/test by a hash of the id, and a fixed real-time
subset (<= 20 s, test split) for the headline set.

Labels (programmatic):
  * speech regions: Silero v6 frames (576 samples @16 kHz) with hysteresis
    (start >= 0.5, stay >= 0.35); regions closer than 300 ms are merged; region
    edges refined to the last/first 10 ms window above max(peak - 35 dB,
    floor + 12 dB) within -150/+100 ms.
  * internal pauses: gaps >= 300 ms between regions (speech continues).
  * the recording's end (last voiced sample) is the complete turn end.
  * pause kind: the transcript is force-aligned (Qwen3 ForcedAligner,
    `align-test`); the last aligned token starting before the pause is mapped
    back to its transcript offset; sentence-final punctuation (. ? ! 。 ？ ！)
    between it and the next token -> between_thought, else midthought. Pauses
    with no aligned token before them are `unknown` and unscored.
  * alignment sanity (aggregate): share of pauses whose position matches an
    aligned inter-token gap >= 80 ms.

`--check-asr URL` adds the second rule for an aggregate precision check: the
audio prefix up to each pause is transcribed by a scratch yuwp-asr server and
labeled between when that prefix transcript ends with sentence-final
punctuation. Only the confusion counts are written.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .turn_common import (
    SILERO_FRAME,
    VAD_RATE,
    WIRE_RATE,
    SileroFrames,
    frame_rms_db,
    is_loopback,
    pink_noise,
    read_wav,
    resample,
    silero_model_path,
    write_json,
    write_wav,
)
from .turn_set import TAIL_S

RECORDINGS = Path.home() / "Library/Application Support/Yuwp/recordings"
MIN_S, MAX_S = 3.0, 60.0
SAMPLE_N = 400
ZH_PER_MONTH = 14
HEADLINE_N = 80
HEADLINE_MAX_S = 20.0
MIN_PAUSE_S = 0.3
SENTENCE_END = re.compile(r"[.?!。？！]")
CJK = re.compile(r"[\u4e00-\u9fff]")


def personal_root(root: Path) -> Path:
    return root / "personal"


def scan() -> list[dict]:
    """Candidate recordings. Transcripts are reduced to a hash and a language flag here."""
    rows = []
    repeats: Counter = Counter()
    for meta_path in sorted(RECORDINGS.glob("*.json")):
        wav = meta_path.with_suffix(".wav")
        if not wav.exists():
            continue
        meta = json.loads(meta_path.read_text())
        text = (meta.get("transcript") or "").strip()
        digest = hashlib.sha256(text.lower().encode()).hexdigest()
        repeats[digest] += 1
        rows.append({
            "id": meta_path.stem,
            "month": (meta.get("createdAt") or "")[:7],
            "kind": "server" if meta_path.stem.startswith("yuwp-asr-") else "app",
            "language": "zh" if CJK.search(text) else "en",
            "duration": float(meta.get("durationSeconds") or 0),
            "empty": len(text) < 4,
            "digest": digest,
        })
    return [r for r in rows if MIN_S <= r["duration"] <= MAX_S and not r["empty"] and repeats[r["digest"]] < 3]


def stratified(rows: list[dict], seed: int, sample_n: int = SAMPLE_N, zh_per_month: int = ZH_PER_MONTH) -> list[dict]:
    """Up to `zh_per_month` zh takes per month, then the rest of `sample_n` as en, month-proportional."""
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        strata[(row["month"], row["language"])].append(row)
    for pool in strata.values():
        rng.shuffle(pool)
    picked = []
    for (month, language), pool in strata.items():
        if language == "zh":
            picked += pool[:zh_per_month]
    remaining = sample_n - len(picked)
    en_total = sum(len(p) for (m, l), p in strata.items() if l == "en")
    for (month, language), pool in sorted(strata.items()):
        if language == "en":
            picked += pool[: max(1, round(remaining * len(pool) / en_total))]
    return picked


def split_of(rec_id: str) -> str:
    return "tune" if int(hashlib.sha256(rec_id.encode()).hexdigest(), 16) % 2 == 0 else "test"


def speech_regions(probs: np.ndarray) -> list[tuple[int, int]]:
    """[start_frame, end_frame) regions with Silero hysteresis, merging gaps < MIN_PAUSE_S."""
    regions = []
    active = False
    start = 0
    last = 0
    for index, p in enumerate(probs):
        if not active and p >= 0.5:
            active, start, last = True, index, index
        elif active and p >= 0.35:
            last = index
        elif active and (index - last) * SILERO_FRAME / VAD_RATE >= MIN_PAUSE_S:
            regions.append((start, last + 1))
            active = False
    if active:
        regions.append((start, last + 1))
    return regions


def refine(levels: np.ndarray, threshold: float, sample: int, after: bool) -> int:
    """Voiced edge near `sample` (16 kHz): last voiced 10 ms window (end) or first (start)."""
    win = VAD_RATE // 100
    lo = max(0, (sample - int(0.15 * VAD_RATE)) // win)
    hi = min(len(levels), (sample + int(0.10 * VAD_RATE)) // win + 1)
    idx = np.flatnonzero(levels[lo:hi] > threshold) + lo
    if len(idx) == 0:
        return sample
    return int(idx[0] * win) if after else int((idx[-1] + 1) * win - 1)


def voiced_regions(audio16: np.ndarray, probs: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """Refined [start, end] voiced regions in 16 kHz samples and the take's noise floor (dBFS).

    Silero regions (`speech_regions`) with each edge moved to the nearest voiced 10 ms
    window (`refine`); regions whose refined gap falls under MIN_PAUSE_S merge. The
    floor is the 10th percentile of the 10 ms frame levels.
    """
    levels = frame_rms_db(audio16, VAD_RATE, 10.0)
    floor = float(np.percentile(levels, 10))
    threshold = max(float(np.percentile(levels, 99)) - 35.0, floor + 12.0)
    refined: list[tuple[int, int]] = []
    for s, e in speech_regions(probs):
        edge = (refine(levels, threshold, s * SILERO_FRAME, True), refine(levels, threshold, e * SILERO_FRAME, False))
        # Refined edges can shrink a gap below MIN_PAUSE_S: merge those regions.
        if refined and edge[0] - refined[-1][1] < MIN_PAUSE_S * VAD_RATE:
            refined[-1] = (refined[-1][0], edge[1])
        else:
            refined.append(edge)
    return refined, floor


def align(align_bin: Path, aligner: Path, audio16: np.ndarray, text: str) -> list[tuple[float, float, str]]:
    # align-test only takes the transcript on argv; the process is local, short-lived,
    # and visible only on this single-user Mac. Its stdout is parsed here, never logged.
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "rec.wav"
        write_wav(wav, audio16, VAD_RATE)
        out = subprocess.run([str(align_bin), str(aligner), str(wav), text], capture_output=True, text=True)
    tokens = []
    for line in out.stdout.splitlines():
        match = re.match(r"^\s*([0-9.]+)\s*→\s*([0-9.]+)\s+(.*)$", line)
        if match:
            tokens.append((float(match[1]), float(match[2]), match[3].strip()))
    return tokens


def map_offsets(text: str, tokens: list[tuple[float, float, str]]) -> list[tuple[float, float, int, int]]:
    """(start_s, end_s, char_start, char_end) for tokens found in order in the transcript."""
    lowered = text.lower()
    cursor = 0
    mapped = []
    for start, end, token in tokens:
        core = re.sub(r"^[^\w\u4e00-\u9fff]+|[^\w\u4e00-\u9fff]+$", "", token.lower())
        if not core:
            continue
        found = lowered.find(core, cursor)
        if found < 0 or found - cursor > 40:
            continue
        mapped.append((start, end, found, found + len(core)))
        cursor = found + len(core)
    return mapped


def label_pauses(text: str, mapped: list, pauses: list[tuple[int, int]]) -> tuple[list[str], int]:
    kinds = []
    gap_matches = 0
    for end16, start16 in pauses:
        pause_start = end16 / VAD_RATE
        pause_end = start16 / VAD_RATE
        before = [i for i, m in enumerate(mapped) if m[0] < pause_start]
        if not before:
            kinds.append("unknown")
            continue
        i = before[-1]
        following = mapped[i + 1][2] if i + 1 < len(mapped) else len(text)
        between = bool(SENTENCE_END.search(text[mapped[i][3] : following]))
        kinds.append("between_thought" if between else "midthought")
        if any(m[1] <= pause_end and n[0] >= pause_start and n[0] - m[1] >= 0.08
               for m, n in zip(mapped, mapped[1:]) if abs((m[1] + n[0]) / 2 - (pause_start + pause_end) / 2) < 0.4):
            gap_matches += 1
    return kinds, gap_matches


def build_trial(rec: dict, audio16: np.ndarray, regions16: list[tuple[int, int]], kinds: list[str],
                floor_db: float, out_dir: Path) -> dict:
    scale = WIRE_RATE / VAD_RATE
    audio24 = resample(audio16, VAD_RATE, WIRE_RATE)
    segments = [{"start": int(s * scale), "end": int((e + 1) * scale), "speech_start": int(s * scale),
                 "speech_end": int((e + 1) * scale) - 1} for s, e in regions16]
    final_end = segments[-1]["speech_end"]
    total = final_end + 1 + int(TAIL_S * WIRE_RATE)
    trial_id = f"personal-{rec['id']}"
    tail_db = float(min(-45.0, max(-75.0, floor_db)))
    audio = pink_noise(total, tail_db, int(hashlib.sha256(trial_id.encode()).hexdigest()[:8], 16))
    keep = min(len(audio24), total)
    audio[:keep] = audio24[:keep]
    pauses = [(segments[i + 1]["speech_start"] - segments[i]["speech_end"] - 1) / WIRE_RATE
              for i in range(len(segments) - 1)]
    label = {
        "trial_id": trial_id,
        "type": "personal_dictation",
        "source": "personal",
        "condition": "clean",
        "language": rec["language"],
        "month": rec["month"],
        "recording_kind": rec["kind"],
        "split": rec["split"],
        "pause_s": None,
        "pause_kinds": kinds,
        "pause_durations": [round(p, 3) for p in pauses],
        "rate": WIRE_RATE,
        "samples": total,
        "lead_in": segments[0]["speech_start"],
        "floor_db": round(floor_db, 1),
        "tail_db": round(tail_db, 1),
        "segments": segments,
        "final_speech_end": final_end,
        "cap_end": total,
    }
    write_wav(out_dir / f"{trial_id}.wav", audio, WIRE_RATE)
    write_json(out_dir / f"{trial_id}.json", label)
    return label


def build(root: Path, args: argparse.Namespace) -> None:
    base = personal_root(root)
    trials_dir = base / "trials"
    rows = scan()
    picked = stratified(rows, args.seed)
    if args.limit:
        picked = picked[: args.limit]
    for rec in picked:
        rec["split"] = split_of(rec["id"])
    silero = SileroFrames(silero_model_path(root))
    stats: Counter = Counter()
    index = []
    for n, rec in enumerate(picked):
        label_path = trials_dir / f"personal-{rec['id']}.json"
        if label_path.exists():
            index.append(json.loads(label_path.read_text()))
            continue
        meta = json.loads((RECORDINGS / f"{rec['id']}.json").read_text())
        text = (meta.get("transcript") or "").strip()
        audio, rate = read_wav(RECORDINGS / f"{rec['id']}.wav")
        audio16 = resample(audio, rate, VAD_RATE)
        refined, floor = voiced_regions(audio16, silero.probabilities(audio16))
        if not refined:
            stats["no_speech"] += 1
            continue
        pauses16 = [(refined[i][1], refined[i + 1][0]) for i in range(len(refined) - 1)]
        mapped = map_offsets(text, align(args.align_bin, args.aligner_model, audio16, text))
        kinds, gap_matches = label_pauses(text, mapped, pauses16)
        stats["recordings"] += 1
        stats["pauses"] += len(pauses16)
        stats["pauses_gap_matched"] += gap_matches
        for kind in kinds:
            stats[f"pause_{kind}"] += 1
        stats["tokens_mapped"] += len(mapped)
        index.append(build_trial(rec, audio16, refined, kinds, floor, trials_dir))
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(picked)} recordings", flush=True)

    by_split = defaultdict(list)
    for label in index:
        by_split[label["split"]].append(label["trial_id"])
    headline = [l for l in index if l["split"] == "test" and l["final_speech_end"] / WIRE_RATE <= HEADLINE_MAX_S]
    rng = random.Random(args.seed + 1)
    rng.shuffle(headline)
    strata = defaultdict(list)
    for label in headline:
        strata[(label["month"], label["language"])].append(label["trial_id"])
    chosen: list[str] = []
    while len(chosen) < HEADLINE_N and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(chosen) < HEADLINE_N:
                chosen.append(strata[key].pop())
    sets = base / "sets"
    write_json(sets / "personal_tune.json", {"set": "personal_tune", "trials": sorted(by_split["tune"])})
    write_json(sets / "personal_test.json", {"set": "personal_test", "trials": sorted(by_split["test"])})
    write_json(sets / "personal_headline.json", {"set": "personal_headline", "trials": sorted(chosen)})
    summary = summarize(index)
    summary["labeling"] = dict(stats)
    summary["candidates"] = len(rows)
    write_json(base / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "pause_quantiles"}, indent=1))


def summarize(index: list[dict]) -> dict:
    composition = Counter((l["month"], l["language"], l["split"]) for l in index)
    durations = defaultdict(list)
    for label in index:
        for kind, duration in zip(label["pause_kinds"], label["pause_durations"]):
            durations[kind].append(duration)

    def quantiles(values):
        data = sorted(values)
        if not data:
            return {}
        return {f"p{q}": round(data[int(q / 100 * (len(data) - 1))], 3) for q in (10, 25, 50, 75, 90, 95, 99)} | {"n": len(data)}

    bins = [(0.3, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, math.inf)]
    histogram = {kind: {f"{lo}-{hi}": sum(lo <= d < hi for d in values) for lo, hi in bins}
                 for kind, values in durations.items()}
    return {
        "recordings": len(index),
        "composition": {f"{m}/{l}/{s}": n for (m, l, s), n in sorted(composition.items())},
        "speech_seconds": round(sum(l["final_speech_end"] - l["segments"][0]["speech_start"] for l in index) / WIRE_RATE, 1),
        "pause_quantiles": {kind: quantiles(values) for kind, values in durations.items()},
        "pause_histogram": histogram,
    }


def check_asr(root: Path, url: str, limit: int, seed: int) -> None:
    """Second labeling rule on a sample of pauses; writes confusion counts only."""
    import requests
    import soundfile as sf

    if not is_loopback(url):
        raise SystemExit("Personal recordings stay on this Mac: --check-asr must be a loopback URL")
    if ":7936" in url:
        raise SystemExit("refusing to load the live Yuwp ASR server on :7936; use a scratch port")

    base = personal_root(root)
    labels = [json.loads(p.read_text()) for p in sorted((base / "trials").glob("personal-*.json"))]
    pauses = [(l, i) for l in labels for i, k in enumerate(l["pause_kinds"]) if k != "unknown"]
    random.Random(seed).shuffle(pauses)
    confusion: Counter = Counter()
    for label, index in pauses[:limit]:
        audio, _ = read_wav(base / "trials" / f"{label['trial_id']}.wav")
        end = label["segments"][index]["speech_end"] + int(0.1 * WIRE_RATE)
        buffer = io.BytesIO()
        sf.write(buffer, audio[:end], WIRE_RATE, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        response = requests.post(f"{url.rstrip('/')}/v1/audio/transcriptions",
                                 files={"file": ("p.wav", buffer, "audio/wav")}, data={"response_format": "json"},
                                 timeout=120).json()
        prefix = (response.get("text") or "").strip()
        rule2 = "between_thought" if prefix and SENTENCE_END.search(prefix[-1]) else "midthought"
        confusion[f"{label['pause_kinds'][index]}|{rule2}"] += 1
    total = sum(confusion.values())
    agree = sum(v for k, v in confusion.items() if k.split("|")[0] == k.split("|")[1])
    result = {"pauses": total, "agreement": agree / total if total else None, "confusion": dict(confusion)}
    write_json(base / "label-check-asr.json", result)
    print(json.dumps(result, indent=1))


def main(args: argparse.Namespace, root: Path) -> None:
    if args.check_asr:
        check_asr(root, args.check_asr, args.check_limit, args.seed)
    else:
        build(root, args)
