"""Metrics for the dictation replay harness (`benchmarks/cli.py dictation`).

Every engine writes one JSONL **step timeline** per clip in one shared schema:

    {"clip": str, "step": int, "audio_end_sample": int, "audio_end_s": float,
     "committed_text": str, "active_text": str, "decoded": bool,
     "at_cap": bool | null, "forced": bool | null, "step_ms": float}

An engine may add **per-step evidence** fields beyond the shared schema (e.g.
`mean_logprob`, `slice_rms`); they are carried in `Step.extra` and written back
to the timeline unchanged, so `dictation evidence` can analyse them without the
metrics knowing them.

`audio_end_sample` is the audio position at the end of the chunk that produced
the step, so every latency below is expressed in **audio time** and does not
depend on GPU speed. `step_ms` is recorded but used only as a side metric.

Clip metadata (one line per clip, `<run>/engines/<engine>/clips.jsonl`):
`{clip, set, engine, language, audio, audio_samples, live_text, final_text,
stop_ms, ...}`. `live_text` is the text at stop before the final pass
(CohereBench `live_text`, the Yuwp server's last feed `committed_text +
active_text`); `final_text` is the stop-pass / final-pass text.

Reference units and times come from the clip plan (LibriSpeech word-timing
consensus references, a forced alignment of the clean source, or the podcast
subtitle track). All reference times are seconds on the clip's own timeline.

Unit definition (`normalize_units`): Yuwp's normalizer first
(`transcript_metrics.normalize_for_wer`), then each whitespace token becomes one
unit unless it contains CJK characters, in which case each character is a unit.
That is the previous harness's "normalized words for Latin, characters for CJK"
convention and stays well defined for mixed en/zh and en/ja takes.

Metric definitions (per clip, then micro/percentile per set):

- **live WER/CER**: error rate of `live_text` against the reference; **final
  WER/CER**: the same for `final_text`. WER and CER both use
  `transcript_metrics`; a set's headline `error_rate` uses WER for spaced
  scripts and CER for zh/ja (the set record names its metric).
- **time to first word (TTFW)**: audio time from the reference speech onset to
  the first step that displays any text (`committed_text` or `active_text`), i.e.
  `audio_end_s(first display) - onset_s`. Negative values mean text was shown
  before the reference onset (a phantom), and are kept signed.
- **commit latency**: for every reference unit with a reference end time, the
  audio time of the first step whose committed text carries that unit in
  reference order (bounded lookahead, so a dropped and restored prefix keeps its
  first commit), minus the unit's reference end. A unit never matches before its
  reference end minus 0.3 s (aligner tolerance), so a repeated-character
  rewrite cannot report a word as committed before it was spoken. p50/p90.
- **flicker / revision rate**: displayed units that were later changed or
  removed, per reference unit. *Tentative* flicker counts units that appeared in
  `active_text`, disappeared from the displayed tentative text at a later step,
  and were never committed. *Committed* flicker counts units that appeared in
  `committed_text` and are absent from the at-stop committed text. Moving from
  tentative to committed is progress, not flicker.
- **burst rate**: share of newly committed units that arrive in a burst step,
  i.e. a step committing >= 3 units or one an engine flags as window-cap /
  forced commit (`at_cap` / `forced`, null when the engine cannot know it).
- **phantom words on noise-only clips**: no reference, so every displayed unit
  counts: `phantom_displayed` (multiset maximum over steps of committed+active),
  `phantom_committed`, `survive_to_stop`, `survive_to_final`.
- **pause takes** reuse the pause-phantom definitions: units newly displayed
  inside the pause window `(pause_start + 0.3 s, pause_end]`, beyond speech A's
  reference and beyond what was already shown at `pause_start + 0.3 s`, counted
  separately for tentative and committed text, plus `survive_to_stop` /
  `survive_to_final`, `missing_before_pause` (speech A units absent from the
  displayed text at the last step at or before `pause_end`), `vanished_in_pause`
  (shown at `pause_start + 0.3 s`, gone by `pause_end`) and `decodes_in_pause`.
- **script drift**: hypothesis units whose script (Han, kana, Hangul, Latin,
  Cyrillic, Greek, Arabic, Hebrew, Thai, Devanagari, other letters) is absent
  from the reference's scripts, counted separately for the live text at stop and
  the final text. Digits are not a script and are ignored.
- **live lag at stop**: reference units *after* the last one displayed (neither
  committed nor active) at the stop step, and the audio behind = clip length
  minus the reference end time of that last displayed unit. `live_missing_units`
  also counts reference units missing inside the displayed span (recognition
  errors, not lag).
- **final-pass regressions / fixes**: reference units the live text at stop got
  right and the final pass got wrong (regressions, e.g. 身体→尸体), and units the
  final pass fixed (live wrong, final right), under an in-order alignment.
- **runaway**: `max(units(live_text), units(final_text)) > 3 * reference units`
  (clips with a reference only; a decoder loop trips this by orders of
  magnitude). Noise-only clips are covered by the phantom metric instead.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from .transcript_metrics import ErrorRateAccumulator, normalize_for_wer

SAMPLE_RATE = 16_000
# Languages whose writing system is scorable per character rather than per word.
CJK_LANGUAGES = {"zh", "cmn", "yue", "ja"}
BURST_UNITS = 3
PAUSE_SKIP_SEC = 0.3
# Reference word times carry alignment error; a commit this much before a word's
# reference end still counts as a legitimate (early) commit.
REFERENCE_TOLERANCE_S = 0.3


# MARK: - units


def _is_cjk(character: str) -> bool:
    code = ord(character)
    return (
        0x3040 <= code <= 0x30FF  # kana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility
        or 0xFF66 <= code <= 0xFF9D  # halfwidth kana
    )


@lru_cache(maxsize=8192)
def _normalize_units(text: str) -> tuple[str, ...]:
    units: list[str] = []
    for token in normalize_for_wer(text).split():
        if any(_is_cjk(character) for character in token):
            units.extend(character for character in token if _is_cjk(character))
        else:
            units.append(token)
    return tuple(units)


def normalize_units(text: str) -> list[str]:
    """Normalized words for spaced scripts, characters inside CJK tokens.

    Memoized: scoring reads the same step text several times and a runaway clip
    would otherwise re-normalize tens of kilobytes per metric.
    """
    return list(_normalize_units(text))
    return list(_normalize_units(text))


def error_metric(language: str | None) -> str:
    """`cer` for zh/ja clips, `wer` otherwise."""
    code = (language or "en").split("-")[0].split("_")[0].lower()
    return "cer" if code in CJK_LANGUAGES else "wer"


# MARK: - timeline schema

# The shared step schema; every other timeline key is per-step engine evidence.
STEP_ROW_FIELDS = frozenset(
    {
        "clip",
        "type",
        "step",
        "audio_end_sample",
        "audio_end_s",
        "committed_text",
        "active_text",
        "decoded",
        "at_cap",
        "forced",
        "step_ms",
    }
)


@dataclass(frozen=True)
class Step:
    step: int
    audio_end_sample: int
    audio_end_s: float
    committed_text: str
    active_text: str
    decoded: bool = False
    at_cap: bool | None = None
    forced: bool | None = None
    step_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def committed_units(self) -> list[str]:
        return normalize_units(self.committed_text)

    @property
    def active_units(self) -> list[str]:
        return normalize_units(self.active_text)

    @property
    def displayed_units(self) -> list[str]:
        return self.committed_units + self.active_units

    @property
    def burst_flag(self) -> bool:
        return bool(self.at_cap or self.forced)


@dataclass(frozen=True)
class RefUnit:
    text: str
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class PauseSpan:
    """Sample span of a pause take, mirroring the pause-phantom harness."""

    a_start_sample: int
    a_end_sample: int
    pause_end_sample: int
    b_end_sample: int
    a_reference: str
    b_reference: str

    @property
    def pause_start_s(self) -> float:
        return self.a_end_sample / SAMPLE_RATE

    @property
    def pause_end_s(self) -> float:
        return self.pause_end_sample / SAMPLE_RATE


@dataclass(frozen=True)
class ClipResult:
    clip: str
    set_name: str
    engine: str
    language: str | None
    steps: tuple[Step, ...]
    live_text: str
    final_text: str
    reference: str = ""
    ref_units: tuple[RefUnit, ...] = ()
    onset_s: float | None = None
    pause: PauseSpan | None = None
    audio_samples: int = 0
    stop_ms: float = 0.0

    @property
    def final_committed_units(self) -> list[str]:
        return normalize_units(self.live_text)

    @property
    def reference_units(self) -> list[str]:
        return [unit.text for unit in self.ref_units] if self.ref_units else normalize_units(self.reference)


def read_steps(path: Path) -> list[Step]:
    steps: list[Step] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") not in (None, "step"):
            continue
        steps.append(
            Step(
                step=int(row["step"]),
                audio_end_sample=int(row["audio_end_sample"]),
                audio_end_s=float(row.get("audio_end_s", row["audio_end_sample"] / SAMPLE_RATE)),
                committed_text=row.get("committed_text") or "",
                active_text=row.get("active_text") or "",
                decoded=bool(row.get("decoded", False)),
                at_cap=row.get("at_cap"),
                forced=row.get("forced"),
                step_ms=float(row.get("step_ms") or 0.0),
                extra={key: value for key, value in row.items() if key not in STEP_ROW_FIELDS},
            )
        )
    steps.sort(key=lambda step: step.step)
    return steps


# MARK: - matching


def matched_indices(reference: Sequence[str], hypothesis: Sequence[str], cursor: int = 0,
                   lookahead: int = 8, ends: Sequence[float | None] | None = None,
                   max_end: float | None = None) -> dict[int, int]:
    """In-order matches of `hypothesis` units to reference indices from `cursor`.

    Live committed text is mostly the reference in order with occasional
    rewrites, so a bounded lookahead is enough and stays linear; a unit that is
    not found nearby is treated as an insertion and skipped. When `ends` and
    `max_end` are given, a reference unit that ends after `max_end` cannot be
    matched yet: repeated characters in Chinese would otherwise race the
    frontier past the audio and report words as committed before they were said.
    """
    matched: dict[int, int] = {}
    index = cursor
    for position, unit in enumerate(hypothesis):
        limit = min(index + lookahead, len(reference))
        for candidate in range(index, limit):
            end = ends[candidate] if ends is not None else None
            if max_end is not None and end is not None and end > max_end:
                break
            if reference[candidate] == unit:
                matched[candidate] = position
                index = candidate + 1
                break
    return matched


def _first_commit_times(result: ClipResult) -> dict[int, float]:
    """Reference index -> audio time of the first step whose committed text matched it.

    A unit cannot be committed before it was spoken: the match is bounded by the
    unit's reference end plus `REFERENCE_TOLERANCE_S` (aligner timing error).
    """
    reference = result.reference_units
    ends = [unit.end for unit in result.ref_units] if result.ref_units else [None] * len(reference)
    first: dict[int, float] = {}
    cursor = 0
    for step in result.steps:
        units = step.committed_units
        if not units:
            continue
        matched = matched_indices(
            reference, units, cursor=cursor, ends=ends,
            max_end=step.audio_end_s + REFERENCE_TOLERANCE_S,
        )
        for index in matched:
            first.setdefault(index, step.audio_end_s)
            cursor = max(cursor, index + 1)
    return first


# MARK: - per-clip metrics


def first_display_step(steps: Sequence[Step]) -> Step | None:
    for step in steps:
        if step.displayed_units:
            return step
    return None


def time_to_first_word(result: ClipResult) -> float | None:
    if result.onset_s is None:
        return None
    first = first_display_step(result.steps)
    if first is None:
        return None
    return round(first.audio_end_s - result.onset_s, 3)


def commit_latencies(result: ClipResult) -> list[float]:
    """Per reference unit: commit audio time minus reference end, in seconds.

    A unit's commit time is the first step whose committed text carries that unit
    in reference order (bounded lookahead, see `matched_indices`). R2T2 can drop
    and restore a prefix, so a word keeps the first time it was shown committed.
    """
    reference = result.reference_units
    committed = result.final_committed_units
    if not reference or not committed:
        return []
    if len(committed) > 4 * len(reference) + 50:
        # A runaway decode (a loop) has no meaningful in-order match.
        return []
    first = _first_commit_times(result)
    latencies: list[float] = []
    for index, unit in enumerate(result.ref_units):
        audio = first.get(index)
        if audio is None or unit.end is None:
            continue
        latencies.append(round(audio - unit.end, 3))
    return latencies


def flicker(result: ClipResult) -> dict[str, int]:
    """Tentative and committed units displayed and later changed or removed."""
    committed_seen_ever: set[str] = set()
    tentative_seen_ever: set[str] = set()
    tentative_revised: set[str] = set()
    for step in result.steps:
        current_active = set(step.active_units)
        current_committed = set(step.committed_units)
        committed_seen_ever |= current_committed
        # Tentative units that vanished from the tentative tail without ever committing.
        tentative_revised |= {
            unit
            for unit in tentative_seen_ever
            if unit not in current_active and unit not in committed_seen_ever
        }
        tentative_seen_ever |= current_active - current_committed
    tentative_revised -= committed_seen_ever

    final_committed = set(result.final_committed_units)
    committed_revised = committed_seen_ever - final_committed
    return {
        "tentative_units": len(tentative_revised),
        "committed_units": len(committed_revised),
    }


def bursts(result: ClipResult) -> dict[str, int]:
    """Units committed in a burst step (>= 3 units, or an engine cap/forced flag)."""
    burst_units = 0
    committed_units = 0
    burst_steps = 0
    previous = 0
    for step in result.steps:
        count = len(step.committed_units)
        new = max(0, count - previous)
        previous = count
        if new == 0:
            continue
        committed_units += new
        if new >= BURST_UNITS or step.burst_flag:
            burst_steps += 1
            burst_units += new
    return {
        "committed_units": committed_units,
        "burst_units": burst_units,
        "burst_steps": burst_steps,
    }


def _multiset_max(steps: Iterable[Sequence[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for units in steps:
        current: dict[str, int] = {}
        for unit in units:
            current[unit] = current.get(unit, 0) + 1
        for unit, count in current.items():
            counts[unit] = max(counts.get(unit, 0), count)
    return counts


def phantom_noise_only(result: ClipResult) -> dict[str, int]:
    """Every displayed unit counts on a clip with no speech reference."""
    displayed = _multiset_max(step.displayed_units for step in result.steps)
    committed = _multiset_max(step.committed_units for step in result.steps)
    live = _multiset_max([normalize_units(result.live_text)])
    final = _multiset_max([normalize_units(result.final_text)])
    return {
        "phantom_displayed": sum(displayed.values()),
        "phantom_committed": sum(committed.values()),
        "survive_to_stop": sum(live.values()),
        "survive_to_final": sum(final.values()),
    }


def _excess(candidate: Sequence[str], *, known: Iterable[str] | None = None,
            already_shown: dict[str, int] | None = None) -> list[str]:
    """Units of `candidate` beyond `known` and beyond `already_shown` (multiset excess)."""
    excess: list[str] = []
    known_counts: dict[str, int] = {}
    for unit in known or ():
        known_counts[unit] = known_counts.get(unit, 0) + 1
    shown_counts = dict(already_shown or {})
    for unit in candidate:
        if known_counts.get(unit, 0) > 0:
            known_counts[unit] -= 1
            continue
        if shown_counts.get(unit, 0) > 0:
            shown_counts[unit] -= 1
            continue
        excess.append(unit)
    return excess


def _phantom_counter(units: Sequence[str], reference: Sequence[str]) -> dict[str, int]:
    """Multiset of `units` beyond one occurrence each of `reference`."""
    remaining: dict[str, int] = {}
    for unit in reference:
        remaining[unit] = remaining.get(unit, 0) + 1
    phantom: dict[str, int] = {}
    for unit in units:
        if remaining.get(unit, 0) > 0:
            remaining[unit] -= 1
            continue
        phantom[unit] = phantom.get(unit, 0) + 1
    return phantom


def _counter_max(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    merged = dict(left)
    for unit, count in right.items():
        merged[unit] = max(merged.get(unit, 0), count)
    return merged


def _counter_increase(previous: dict[str, int], current: dict[str, int]) -> dict[str, int]:
    return {
        unit: count - previous.get(unit, 0)
        for unit, count in current.items()
        if count > previous.get(unit, 0)
    }


def pause_phantom(result: ClipResult) -> dict[str, int]:
    """Pause-phantom metrics, as defined in the Cohere pause-phantom harness.

    A phantom is a unit displayed inside `(pause_start + 0.3 s, pause_end]`
    beyond speech A's reference and beyond what was already shown at
    `pause_start + 0.3 s`, counted once per unit occurrence: a unit shown on
    consecutive steps is not counted again.
    """
    if result.pause is None:
        return {}
    pause = result.pause
    window_start = pause.pause_start_s + PAUSE_SKIP_SEC
    window_end = pause.pause_end_s
    reference_a = normalize_units(pause.a_reference)
    reference_all = reference_a + normalize_units(pause.b_reference)

    shown_at_window_start: list[str] = []
    for step in result.steps:
        if step.audio_end_s <= window_start:
            shown_at_window_start = step.displayed_units
    baseline = _phantom_counter(shown_at_window_start, reference_a)

    tentative_seen = dict(baseline)
    committed_seen = dict(baseline)
    tentative_phantoms: dict[str, int] = {}
    committed_phantoms: dict[str, int] = {}
    decodes = 0
    for step in result.steps:
        if step.audio_end_s <= window_start or step.audio_end_s > window_end:
            continue
        if step.decoded:
            decodes += 1
        tentative = _phantom_counter(step.active_units, reference_a)
        committed = _phantom_counter(step.committed_units, reference_a)
        for unit, count in _counter_increase(tentative_seen, tentative).items():
            tentative_phantoms[unit] = tentative_phantoms.get(unit, 0) + count
        for unit, count in _counter_increase(committed_seen, committed).items():
            committed_phantoms[unit] = committed_phantoms.get(unit, 0) + count
        tentative_seen = _counter_max(tentative_seen, tentative)
        committed_seen = _counter_max(committed_seen, committed)

    phantoms = _counter_max(tentative_phantoms, committed_phantoms)
    live = _phantom_counter(normalize_units(result.live_text), reference_all)
    final = _phantom_counter(normalize_units(result.final_text), reference_all)
    survive_stop = sum(min(count, live.get(unit, 0)) for unit, count in phantoms.items())
    survive_final = sum(min(count, final.get(unit, 0)) for unit, count in phantoms.items())

    last_in_pause = None
    for step in result.steps:
        if step.audio_end_s <= window_end:
            last_in_pause = step
    shown_at_pause_end = last_in_pause.displayed_units if last_in_pause else []
    missing_before_pause = len(_excess(reference_a, known=shown_at_pause_end))
    shown_at_window_start_set = set(shown_at_window_start)
    vanished = len(_excess([unit for unit in reference_a if unit in shown_at_window_start_set],
                           known=shown_at_pause_end))
    return {
        "pause_phantom_tentative": sum(tentative_phantoms.values()),
        "pause_phantom_committed": sum(committed_phantoms.values()),
        "pause_phantom_tentative_types": len(tentative_phantoms),
        "pause_phantom_committed_types": len(committed_phantoms),
        "survive_to_stop": survive_stop,
        "survive_to_final": survive_final,
        "missing_before_pause": missing_before_pause,
        "vanished_in_pause": vanished,
        "decodes_in_pause": decodes,
    }


SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("han", 0x3400, 0x4DBF),
    ("han", 0x4E00, 0x9FFF),
    ("han", 0xF900, 0xFAFF),
    ("kana", 0x3040, 0x30FF),
    ("kana", 0xFF66, 0xFF9D),
    ("hangul", 0x1100, 0x11FF),
    ("hangul", 0x3130, 0x318F),
    ("hangul", 0xAC00, 0xD7AF),
    ("latin", 0x0041, 0x005A),
    ("latin", 0x0061, 0x007A),
    ("latin", 0x00C0, 0x024F),
    ("cyrillic", 0x0400, 0x04FF),
    ("greek", 0x0370, 0x03FF),
    ("arabic", 0x0600, 0x06FF),
    ("hebrew", 0x0590, 0x05FF),
    ("thai", 0x0E00, 0x0E7F),
    ("devanagari", 0x0900, 0x097F),
)


def script_of(unit: str) -> str | None:
    """Script class of one normalized unit, or None for digits and symbols."""
    for character in unit:
        if character.isdigit():
            continue
        code = ord(character)
        for name, low, high in SCRIPT_RANGES:
            if low <= code <= high:
                return name
        if character.isalpha():
            return "other"
    return None


def reference_scripts(units: Sequence[str]) -> set[str]:
    return {script for unit in units if (script := script_of(unit)) is not None}


def script_drift(result: ClipResult) -> dict[str, int]:
    """Hypothesis units in a script the reference never uses (live and final)."""
    allowed = reference_scripts(result.reference_units)
    if not allowed:
        return {"script_drift_live": 0, "script_drift_final": 0}
    drifted = lambda text: sum(
        1 for unit in normalize_units(text) if (script := script_of(unit)) is not None and script not in allowed
    )
    return {
        "script_drift_live": drifted(result.live_text),
        "script_drift_final": drifted(result.final_text),
    }


def live_lag_at_stop(result: ClipResult) -> dict[str, float | int | None]:
    """Reference units after the last displayed one, and the audio the live text is behind."""
    reference = result.reference_units
    if not reference:
        return {"live_lag_units": 0, "live_missing_units": 0, "live_lag_s": None}
    displayed = normalize_units(result.live_text)
    matched = matched_indices(reference, displayed)
    frontier = (max(matched) + 1) if matched else 0
    return {
        "live_lag_units": len(reference) - frontier,
        "live_missing_units": len(reference) - len(matched),
        "live_lag_s": _live_lag_seconds(result, matched),
    }


def _live_lag_seconds(result: ClipResult, matched: dict[int, int]) -> float | None:
    lag_s = None
    if matched:
        last = max(matched)
        end = result.ref_units[last].end if last < len(result.ref_units) else None
        if end is not None:
            lag_s = round(max(0.0, result.audio_samples / SAMPLE_RATE - end), 3)
    return lag_s


def final_pass_changes(result: ClipResult) -> dict[str, int]:
    """Units live had right and final got wrong, and units final fixed."""
    reference = result.reference_units
    if not reference or not result.final_text.strip():
        return {"final_regressions": 0, "final_fixes": 0}
    live_matched = matched_indices(reference, normalize_units(result.live_text))
    final_matched = matched_indices(reference, normalize_units(result.final_text))
    regressions = 0
    fixes = 0
    for index in range(len(reference)):
        live_ok = index in live_matched
        final_ok = index in final_matched
        if live_ok and not final_ok:
            regressions += 1
        elif final_ok and not live_ok:
            fixes += 1
    return {"final_regressions": regressions, "final_fixes": fixes}


def is_runaway(result: ClipResult) -> bool:
    reference_units = len(result.reference_units)
    if reference_units == 0:
        return False
    produced = max(len(normalize_units(result.live_text)), len(normalize_units(result.final_text)))
    return produced > 3 * reference_units


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def score_clip(result: ClipResult) -> dict[str, Any]:
    """All per-clip metrics in one dict, ready for the run summary."""
    live_units = normalize_units(result.live_text)
    final_units = normalize_units(result.final_text)
    reference_units = result.reference_units
    metric = error_metric(result.language)
    accumulator = ErrorRateAccumulator(metric)
    accumulator.add(" ".join(reference_units), " ".join(live_units))
    live_summary = accumulator.summary()
    live_errors = accumulator.errors
    live_rate = float(live_summary["error_rate"])
    final = ErrorRateAccumulator(metric)
    final.add(" ".join(reference_units), " ".join(final_units))
    latencies = commit_latencies(result)
    flick = flicker(result)
    burst = bursts(result)
    record: dict[str, Any] = {
        "clip": result.clip,
        "set": result.set_name,
        "engine": result.engine,
        "language": result.language,
        "metric": metric,
        "reference_units": len(reference_units),
        "audio_s": round(result.audio_samples / SAMPLE_RATE, 3),
        "steps": len(result.steps),
        "live_units": len(live_units),
        "final_units": len(final_units),
        "live_errors": live_errors,
        "live_error_rate": round(live_rate, 5),
        "final_errors": final.errors,
        "final_error_rate": round(float(final.summary()["error_rate"]), 5),
        "ttfw_s": time_to_first_word(result),
        "commit_latency_s": latencies,
        "flicker_tentative": flick["tentative_units"],
        "flicker_committed": flick["committed_units"],
        "burst_units": burst["burst_units"],
        "committed_units": burst["committed_units"],
        "runaway": is_runaway(result),
    }
    phantom = phantom_noise_only(result) if not reference_units else {}
    record.update(phantom)
    record.update(pause_phantom(result))
    record.update(script_drift(result))
    record.update(live_lag_at_stop(result))
    record.update(final_pass_changes(result))
    record["decodes"] = sum(1 for step in result.steps if step.decoded)
    record["step_ms_p50"] = _percentile([step.step_ms for step in result.steps if step.step_ms > 0], 0.5)
    record["stop_ms"] = result.stop_ms
    return record


# MARK: - per-set summaries


def _micro_rates(records: Sequence[dict[str, Any]]) -> tuple[float, float]:
    live_errors = sum(record["live_errors"] for record in records)
    final_errors = sum(record["final_errors"] for record in records)
    units = sum(record["reference_units"] for record in records)
    if units == 0:
        return 0.0, 0.0
    return live_errors / units, final_errors / units


def summarize_set(records: Sequence[dict[str, Any]], *, set_name: str, metric: str) -> dict[str, Any]:
    """Micro error rates plus percentiles over the clips of one set."""
    scorable = [record for record in records if record["reference_units"] > 0]
    live, final = _micro_rates(scorable)
    commit_latencies = sorted(
        latency for record in scorable for latency in record.get("commit_latency_s", [])
    )
    ttff = [record["ttfw_s"] for record in scorable if record.get("ttfw_s") is not None]
    step_ms = sorted(
        value for record in records if (value := record.get("step_ms_p50")) is not None
    )
    flicker_tentative = sum(record["flicker_tentative"] for record in scorable)
    flicker_committed = sum(record["flicker_committed"] for record in scorable)
    burst_units = sum(record["burst_units"] for record in records)
    committed_units = sum(record["committed_units"] for record in records)
    reference_units = sum(record["reference_units"] for record in scorable)
    return {
        "set": set_name,
        "metric": metric,
        "clips": len(records),
        "scorable_clips": len(scorable),
        "reference_units": reference_units,
        "live_error_rate": round(live, 5),
        "final_error_rate": round(final, 5),
        "live_wer_exact": sum(record["live_errors"] for record in scorable),
        "final_wer_exact": sum(record["final_errors"] for record in scorable),
        "ttfw_s_p50": _percentile(ttff, 0.5),
        "ttfw_s_p90": _percentile(ttff, 0.9),
        "commit_latency_s_p50": _percentile(commit_latencies, 0.5),
        "commit_latency_s_p90": _percentile(commit_latencies, 0.9),
        "flicker_tentative": flicker_tentative,
        "flicker_committed": flicker_committed,
        "flicker_tentative_per_ref_unit": round(flicker_tentative / reference_units, 5) if reference_units else None,
        "flicker_committed_per_ref_unit": round(flicker_committed / reference_units, 5) if reference_units else None,
        "burst_units": burst_units,
        "committed_units": committed_units,
        "burst_rate": round(burst_units / committed_units, 5) if committed_units else None,
        "runaway_clips": [record["clip"] for record in records if record.get("runaway")],
        "phantom_displayed": sum(record.get("phantom_displayed", 0) for record in records),
        "phantom_committed": sum(record.get("phantom_committed", 0) for record in records),
        "survive_to_stop": sum(record.get("survive_to_stop", 0) for record in records),
        "survive_to_final": sum(record.get("survive_to_final", 0) for record in records),
        "pause_phantom_tentative": sum(record.get("pause_phantom_tentative", 0) for record in records),
        "pause_phantom_committed": sum(record.get("pause_phantom_committed", 0) for record in records),
        "missing_before_pause": sum(record.get("missing_before_pause", 0) for record in records),
        "vanished_in_pause": sum(record.get("vanished_in_pause", 0) for record in records),
        "decodes_in_pause": sum(record.get("decodes_in_pause", 0) for record in records),
        "decodes": sum(record.get("decodes", 0) for record in records),
        "script_drift_live": sum(record.get("script_drift_live", 0) for record in records),
        "script_drift_final": sum(record.get("script_drift_final", 0) for record in records),
        "live_lag_units": sum(record.get("live_lag_units", 0) for record in records),
        "live_missing_units": sum(record.get("live_missing_units", 0) for record in records),
        "live_lag_s_p50": _percentile(
            [record["live_lag_s"] for record in scorable if record.get("live_lag_s") is not None], 0.5
        ),
        "live_lag_s_p90": _percentile(
            [record["live_lag_s"] for record in scorable if record.get("live_lag_s") is not None], 0.9
        ),
        "final_regressions": sum(record.get("final_regressions", 0) for record in records),
        "final_fixes": sum(record.get("final_fixes", 0) for record in records),
        "step_ms_p50_median": statistics.median(step_ms) if step_ms else None,
        "stop_ms_p50": _percentile(
            [record["stop_ms"] for record in records if record.get("stop_ms")], 0.5
        ),
        "stop_ms_p90": _percentile(
            [record["stop_ms"] for record in records if record.get("stop_ms")], 0.9
        ),
    }


SET_METRICS = {
    "librispeech-50": "wer",
    "librispeech-50-hfp": "wer",
    "fleurs-28": "mixed",
    "fleurs-28-hfp": "mixed",
    "noise-under-20db": "wer",
    "noise-under-10db": "wer",
    "noise-under-5db": "wer",
    "noise-lead-in": "wer",
    "noise-only": "none",
    "pause-36": "mixed",
    "zh-conversation": "cer",
    "ja-pekopeko-podcast": "cer",
}


def summarize_engine(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_set: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_set.setdefault(record["set"], []).append(record)
    summaries: dict[str, dict[str, Any]] = {}
    for set_name, set_records in sorted(by_set.items()):
        metric = SET_METRICS.get(set_name, "wer")
        summaries[set_name] = summarize_set(set_records, set_name=set_name, metric=metric)
        summaries[set_name]["clips_detail"] = sorted(set_records, key=lambda record: record["clip"])
    return summaries


# MARK: - determinism


def timelines_equal(left: Sequence[Step], right: Sequence[Step]) -> tuple[bool, str | None]:
    """True when two step timelines match exactly (audio position, text, flags).

    Per-step evidence (`Step.extra`) and `step_ms` are not compared: they are
    engine-side measurements, not replay results.
    """
    if len(left) != len(right):
        return False, f"step count {len(left)} != {len(right)}"
    for first, second in zip(left, right):
        if (
            first.audio_end_sample != second.audio_end_sample
            or first.committed_text != second.committed_text
            or first.active_text != second.active_text
            or bool(first.decoded) != bool(second.decoded)
            or bool(first.at_cap) != bool(second.at_cap)
            or bool(first.forced) != bool(second.forced)
        ):
            return False, (
                f"step {first.step}: audio {first.audio_end_sample}/{second.audio_end_sample} "
                f"committed {first.committed_text!r}/{second.committed_text!r} "
                f"active {first.active_text!r}/{second.active_text!r}"
            )
    return True, None
