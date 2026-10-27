"""`turn build-set`: compose 24 kHz PCM16 trials and per-trial JSON labels.

Trial types
  complete_single  one complete utterance, then noise-floor tail
  midthought       incomplete seg1 + pause P + seg2 that finishes the thought
  between_thought  complete seg1 + pause P + complete seg2 (a new sentence)

Every trial: 0.6 s noise-floor lead-in before the first voiced sample, segments
cropped to their voiced span +/- 30 ms (10 ms fades inside the margin) and
level-normalized to -24 dBFS voiced RMS, pauses measured voiced end -> voiced
start, and a tail running TAIL_S past the last voiced sample (the replay cap).
A continuous pink noise floor (-62 dBFS clean, -42 dBFS noisy) runs under the
whole trial, so pauses and tails are never digital zeros.

Writes <eval>/sets/trials/<trial_id>.{wav,json} once and set indexes
<eval>/sets/<set>.json (headline is a fixed subset of full).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .turn_common import (
    VAD_RATE,
    WIRE_RATE,
    eval_root,
    pink_noise,
    read_jsonl,
    read_wav,
    resample,
    write_json,
    write_wav,
)

PAUSES = (0.5, 1.0, 1.5, 2.5)
LEAD_S = 0.6
TAIL_S = 10.5  # >= 10 s past the final voiced sample so an 8 s max timeout is observable
MARGIN_S = 0.03
FADE_S = 0.01
SPEECH_RMS_DB = -24.0
FLOOR_DB = {"clean": -62.0, "noisy": -42.0}

# Full-set counts: complete_single per source; midthought / between_thought per pause bucket.
FULL = {
    "complete_single": {"en_human": 160, "zho": 100, "synth": 256, "synth_noisy": 64},
    "midthought": {"en_human": 80, "zho": 40, "synth": 128, "synth_noisy": 32},
    "between_thought": {"en_human": 30, "zho": 15, "synth": 30},
}
# Real-time headline subset: 152 trials, ~30 min of real-time replay per config.
HEADLINE = {
    "complete_single": {"en_human": 16, "zho": 8, "synth": 12, "synth_noisy": 4},
    "midthought": {"en_human": 8, "zho": 4, "synth": 8, "synth_noisy": 2},
    "between_thought": {"en_human": 2, "zho": 2, "synth": 2},
}


def seed_of(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


class Unit:
    """A cropped speech unit at 24 kHz with its voiced span (relative to `audio`)."""

    def __init__(self, audio: np.ndarray, voiced_start: int, voiced_end: int, meta: dict):
        self.audio = audio
        self.voiced_start = voiced_start
        self.voiced_end = voiced_end
        self.meta = meta


def crop(audio: np.ndarray, start: int, end: int, voiced_start: int, voiced_end: int, gain: float) -> Unit:
    """Crop [start, end) with fades, keeping voiced samples untouched."""
    margin = int(MARGIN_S * WIRE_RATE)
    lo = max(start, voiced_start - margin)
    hi = min(end, voiced_end + 1 + margin)
    piece = audio[lo:hi].astype(np.float32) * gain
    fade = min(int(FADE_S * WIRE_RATE), len(piece) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if voiced_start - lo >= fade:
            piece[:fade] *= ramp
        if hi - 1 - voiced_end >= fade:
            piece[-fade:] *= ramp[::-1]
    return Unit(piece, voiced_start - lo, voiced_end - lo, {})


def gain_for(audio: np.ndarray, voiced_start: int, voiced_end: int) -> float:
    voiced = audio[voiced_start : voiced_end + 1].astype(np.float64)
    rms = np.sqrt(np.mean(voiced**2)) + 1e-9
    peak = np.max(np.abs(voiced)) + 1e-9
    gain = 10 ** (SPEECH_RMS_DB / 20) / rms
    return float(min(gain, 10 ** (-1 / 20) / peak))


class Sources:
    def __init__(self, root: Path):
        self.root = root
        self.human = read_jsonl(root / "sources" / "human" / "index.jsonl")
        # The synth index is append-only (regenerated takes); the last record per take wins.
        self.synth = list({r["take_id"]: r for r in read_jsonl(root / "sources" / "synth" / "index.jsonl")}.values())
        if not self.human or not self.synth:
            raise SystemExit("Run `turn sources human` and `turn sources synth` first.")
        self._cache: dict[str, np.ndarray] = {}

    def _audio(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._cache:
            audio, rate = read_wav(path)
            self._cache[key] = resample(audio, rate, WIRE_RATE)
        return self._cache[key]

    def human_unit(self, clip: dict) -> Unit:
        audio = self._audio(self.root / "sources" / "human" / f"{clip['clip_id']}.wav")
        scale = WIRE_RATE / VAD_RATE
        vs = int(clip["voiced_start"] * scale)
        ve = min(len(audio) - 1, int((clip["voiced_end"] + 1) * scale) - 1)
        unit = crop(audio, 0, len(audio), vs, ve, gain_for(audio, vs, ve))
        unit.meta = {"source_clip": clip["clip_id"], "dataset": clip["dataset"], "complete": clip["complete"]}
        return unit

    def synth_whole(self, take: dict) -> Unit:
        audio = self._audio(self.root / "sources" / "synth" / f"{take['take_id']}.wav")
        vs, ve = take["voiced_start"], take["voiced_end"]
        unit = crop(audio, 0, len(audio), vs, ve, gain_for(audio, vs, ve))
        unit.meta = {"source_clip": take["take_id"], "dataset": f"synth-{take['voice']}", "complete": True,
                     "text": take["text"]}
        return unit

    def synth_split(self, take: dict) -> tuple[Unit, Unit]:
        audio = self._audio(self.root / "sources" / "synth" / f"{take['take_id']}.wav")
        vs, ve = take["voiced_start"], take["voiced_end"]
        gain = gain_for(audio, vs, ve)
        cut = take["cut"]
        first = crop(audio, 0, cut, vs, take["seg1_voiced_end"], gain)
        second = crop(audio, cut, len(audio), take["seg2_voiced_start"], ve, gain)
        dataset = f"synth-{take['voice']}"
        first.meta = {"source_clip": take["take_id"], "dataset": dataset, "complete": False, "text": take["seg1_text"],
                      "filler_spoken": take.get("filler_spoken", True)}
        second.meta = {"source_clip": take["take_id"], "dataset": dataset, "complete": True, "text": take["seg2_text"]}
        return first, second


def compose(trial_id: str, trial_type: str, source: str, condition: str, units: list[Unit],
            pause_s: float | None, language: str) -> tuple[np.ndarray, dict]:
    lead = int(LEAD_S * WIRE_RATE)
    pause = int(round((pause_s or 0) * WIRE_RATE))
    # Voiced positions in the trial timeline.
    segments = []
    cursor_voiced = lead
    placements = []
    for index, unit in enumerate(units):
        if index > 0:
            cursor_voiced = segments[-1]["speech_end"] + 1 + pause
        start = cursor_voiced - unit.voiced_start
        placements.append(start)
        segments.append({
            "start": start,
            "end": start + len(unit.audio),
            "speech_start": cursor_voiced,
            "speech_end": cursor_voiced + (unit.voiced_end - unit.voiced_start),
            **unit.meta,
        })
    final_end = segments[-1]["speech_end"]
    total = final_end + 1 + int(TAIL_S * WIRE_RATE)
    seed = seed_of(trial_id)
    audio = pink_noise(total, FLOOR_DB[condition], seed)
    for start, unit in zip(placements, units):
        audio[start : start + len(unit.audio)] += unit.audio
    label = {
        "trial_id": trial_id,
        "type": trial_type,
        "source": source,
        "condition": condition,
        "language": language,
        "pause_s": pause_s,
        "rate": WIRE_RATE,
        "samples": total,
        "lead_in": lead,
        "floor_db": FLOOR_DB[condition],
        "noise_seed": seed,
        "segments": segments,
        "final_speech_end": final_end,
        "cap_end": total,
    }
    return audio, label


def plan(sources: Sources, seed: int) -> tuple[list[dict], dict[str, list[str]]]:
    rng = random.Random(seed)
    human_pools: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for clip in sources.human:
        key = "zho" if clip["language"] == "zho" else "en_human"
        human_pools[(key, clip["complete"])].append(clip)
    for pool in human_pools.values():
        rng.shuffle(pool)
    takes = list(sources.synth)
    rng.shuffle(takes)
    by_voice: dict[str, list[dict]] = defaultdict(list)
    for take in takes:
        by_voice[take["voice"]].append(take)

    def cycle(pool: list[dict]):
        index = 0
        while True:
            yield pool[index % len(pool)]
            index += 1

    def balanced_en(pool: list[dict]):
        """Round-robin across datasets so small human sets are represented."""
        groups: dict[str, list[dict]] = defaultdict(list)
        for clip in pool:
            groups[clip["dataset"]].append(clip)
        order = sorted(groups)
        iters = {name: cycle(groups[name]) for name in order}
        while True:
            for name in order:
                yield next(iters[name])

    def human_iter(source: str, complete: bool):
        pool = human_pools[(source, complete)]
        return balanced_en(pool) if source == "en_human" else cycle(pool)

    def take_iter():
        voices = sorted(by_voice)
        iters = {voice: cycle(by_voice[voice]) for voice in voices}
        while True:
            for voice in voices:
                yield next(iters[voice])

    trials: list[dict] = []
    headline: list[str] = []

    def add(trial: dict, rank: int, headline_quota: int) -> None:
        trials.append(trial)
        if rank < headline_quota:
            headline.append(trial["trial_id"])

    for trial_type, quotas in FULL.items():
        for source_key, count in quotas.items():
            source = "synth" if source_key.startswith("synth") else source_key
            condition = "noisy" if source_key.endswith("noisy") else "clean"
            buckets = [None] if trial_type == "complete_single" else list(PAUSES)
            head_quota = HEADLINE[trial_type].get(source_key, 0)
            for pause in buckets:
                complete_it = human_iter(source, True) if source != "synth" else None
                incomplete_it = human_iter(source, False) if source != "synth" else None
                takes_it = take_iter()
                for n in range(count):
                    pause_tag = "" if pause is None else f"-p{int(pause * 1000):04d}"
                    trial_id = f"{trial_type}-{source_key}{pause_tag}-{n:03d}"
                    if source == "synth":
                        first = next(takes_it)
                        if trial_type == "complete_single":
                            parts = [("whole", first)]
                        elif trial_type == "midthought":
                            parts = [("split", first)]
                        else:
                            # Deterministic, varied partner: another instruction by the same voice.
                            pool = [t for t in by_voice[first["voice"]] if t["instruction_id"] != first["instruction_id"]]
                            second = pool[(n * 7) % len(pool)]
                            parts = [("whole", first), ("whole", second)]
                        language = "mixed" if first["lang"] == "Chinese" else "en"
                        trial = {"trial_id": trial_id, "type": trial_type, "source": source, "condition": condition,
                                 "pause_s": pause, "language": language, "parts": parts}
                    else:
                        if trial_type == "complete_single":
                            parts = [("human", next(complete_it))]
                        elif trial_type == "midthought":
                            first = next(incomplete_it)
                            second = next(complete_it)
                            while second["dataset"] != first["dataset"]:
                                second = next(complete_it)
                            parts = [("human", first), ("human", second)]
                        else:
                            first = next(complete_it)
                            second = next(complete_it)
                            while second["dataset"] != first["dataset"] or second["clip_id"] == first["clip_id"]:
                                second = next(complete_it)
                            parts = [("human", first), ("human", second)]
                        trial = {"trial_id": trial_id, "type": trial_type, "source": source, "condition": condition,
                                 "pause_s": pause, "language": "zh" if source == "zho" else "en", "parts": parts}
                    add(trial, n, head_quota)
    return trials, {"full": [t["trial_id"] for t in trials], "headline": headline}


def materialize(sources: Sources, trial: dict) -> tuple[np.ndarray, dict]:
    units: list[Unit] = []
    for kind, ref in trial["parts"]:
        if kind == "human":
            units.append(sources.human_unit(ref))
        elif kind == "whole":
            units.append(sources.synth_whole(ref))
        else:
            units.extend(sources.synth_split(ref))
    return compose(trial["trial_id"], trial["type"], trial["source"], trial["condition"], units,
                   trial["pause_s"], trial["language"])


def main() -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py turn build-set", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-root")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force", action="store_true", help="rewrite existing trial files")
    args = parser.parse_args()
    root = eval_root(args.eval_root)
    sources = Sources(root)
    trials, sets = plan(sources, args.seed)
    trial_dir = root / "sets" / "trials"
    composition: Counter = Counter()
    for index, trial in enumerate(trials):
        wav = trial_dir / f"{trial['trial_id']}.wav"
        label_path = wav.with_suffix(".json")
        composition[(trial["type"], trial["source"], trial["condition"], trial["pause_s"])] += 1
        if label_path.exists() and wav.exists() and not args.force:
            continue
        audio, label = materialize(sources, trial)
        write_wav(wav, audio, WIRE_RATE)
        write_json(label_path, label)
        if index % 200 == 0:
            print(f"  {index}/{len(trials)}", flush=True)
    for name, ids in sets.items():
        write_json(root / "sets" / f"{name}.json", {"set": name, "seed": args.seed, "trials": ids})
    print(f"trials: {len(trials)}; headline: {len(sets['headline'])}")
    for key, count in sorted(composition.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        print(f"  {key}: {count}")
    return 0
