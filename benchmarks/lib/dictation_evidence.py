"""`dictation evidence`: per-step field distributions and one veto threshold.

The engine slices after this one add per-step evidence to the step timeline
(`mean_logprob`, `blank_fraction`, `slice_rms`, `noise_floor_rms`, ...). This
command reads the timelines of one run and asks, per field, what the values look
like on noise-only clips versus the speech sets, and how well one single
threshold on that field separates them.

The veto rule is one threshold on one field per step: `value <= threshold` for a
"below" field or `value >= threshold` for an "above" field. For each field the
reported direction is the one that vetoes every noise-only decode step while
vetoing the fewest speech decode steps. Two thresholds are then reported:

- **all noise vetoed**: the extreme noise-only value (`max` below, `min` above),
  with the share of speech-set decode steps it also vetoes;
- **speech budget**: the most aggressive threshold that still vetoes at most
  `SPEECH_BUDGET` (1%) of the speech-set decode steps, and how many noise-only
  decode steps survive it.

Only decode steps (`decoded: true`) are counted. Steps that lack a field are
skipped and counted in the report; so are clips outside the compared sets.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .dictation_metrics import read_steps
from .dictation_paths import REPO_ROOT, resolve_root

CLIPS_PATH = REPO_ROOT / "benchmarks" / "fixtures" / "dictation-replay" / "clips.jsonl"

NOISE_SET = "noise-only"
SPEECH_SETS = (
    "librispeech-50",
    "librispeech-50-hfp",
    "fleurs-28",
    "fleurs-28-hfp",
    "zh-conversation",
)
SPEECH_BUDGET = 0.01
DIRECTIONS = ("below", "above")


# MARK: - threshold search


@dataclass(frozen=True)
class Threshold:
    """One veto threshold and what it does to both groups."""

    direction: str
    value: float
    speech_vetoed: int
    speech_steps: int
    noise_vetoed: int
    noise_steps: int

    @property
    def speech_veto_share(self) -> float:
        return self.speech_vetoed / self.speech_steps if self.speech_steps else 0.0

    @property
    def noise_surviving(self) -> int:
        return self.noise_steps - self.noise_vetoed


def vetoes(value: float, direction: str, threshold: float) -> bool:
    """True when `value` is vetoed by `threshold` in `direction`."""
    return value <= threshold if direction == "below" else value >= threshold


def _vetoed(values: Iterable[float], direction: str, threshold: float) -> int:
    return sum(1 for value in values if vetoes(value, direction, threshold))


def _threshold(direction: str, value: float, noise: Sequence[float], speech: Sequence[float]) -> Threshold:
    return Threshold(
        direction=direction,
        value=value,
        speech_vetoed=_vetoed(speech, direction, value),
        speech_steps=len(speech),
        noise_vetoed=_vetoed(noise, direction, value),
        noise_steps=len(noise),
    )


def full_noise_threshold(noise: Sequence[float], speech: Sequence[float], direction: str) -> Threshold:
    """The threshold at the extreme noise-only value: it vetoes every noise-only step."""
    extreme = max(noise) if direction == "below" else min(noise)
    return _threshold(direction, extreme, noise, speech)


def budget_threshold(
    noise: Sequence[float], speech: Sequence[float], direction: str, budget: float = SPEECH_BUDGET
) -> Threshold | None:
    """The most aggressive threshold that vetoes at most `budget` of the speech steps.

    Candidates are the observed values of both groups, so the reported threshold
    is a number that actually occurred. Vetoing is monotone in the threshold, so
    `below` walks the candidates up to the last one inside the budget and `above`
    takes the first one (the smallest, most aggressive).
    """
    allowed = math.floor(budget * len(speech))
    candidates = sorted(set(noise) | set(speech))
    if direction == "below":
        chosen: float | None = None
        for candidate in candidates:
            if _vetoed(speech, direction, candidate) > allowed:
                break
            chosen = candidate
    else:
        chosen = next(
            (candidate for candidate in candidates if _vetoed(speech, direction, candidate) <= allowed),
            None,
        )
    return None if chosen is None else _threshold(direction, chosen, noise, speech)


def percentile(ordered: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence."""
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def distribution(values: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "steps": len(ordered),
        "min": ordered[0],
        "p10": percentile(ordered, 0.10),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def analyze_field(
    noise: Sequence[float], speech: Sequence[float], *, budget: float = SPEECH_BUDGET
) -> dict[str, Any] | None:
    """Both thresholds and the distributions for one field, or None without both groups."""
    noise = [float(value) for value in noise]
    speech = [float(value) for value in speech]
    if not noise or not speech:
        return None
    options = {}
    for direction in DIRECTIONS:
        options[direction] = (
            full_noise_threshold(noise, speech, direction),
            budget_threshold(noise, speech, direction, budget),
        )
    # The better direction vetoes every noise step and costs the fewest speech
    # steps; on a tie, the one that leaves fewer noise steps under the budget.
    chosen = min(
        DIRECTIONS,
        key=lambda direction: (
            options[direction][0].speech_veto_share,
            options[direction][1].noise_surviving if options[direction][1] else math.inf,
            direction != "below",
        ),
    )
    return {
        "noise": distribution(noise),
        "speech": distribution(speech),
        "direction": chosen,
        "all_noise": options[chosen][0],
        "budget": options[chosen][1],
    }


# MARK: - run timelines


@dataclass
class FieldStats:
    """Collected values of one extra field, split by clip group."""

    noise: list[float] = field(default_factory=list)
    speech: list[float] = field(default_factory=list)
    noise_skipped: int = 0
    speech_skipped: int = 0


@dataclass
class RunEvidence:
    engine: str
    noise_clips: int = 0
    speech_clips: int = 0
    other_clips: set[str] = field(default_factory=set)
    noise_steps: int = 0
    speech_steps: int = 0
    other_steps: int = 0
    fields: dict[str, FieldStats] = field(default_factory=dict)
    seen_fields: set[str] = field(default_factory=set)


def clip_sets(engine_dir: Path) -> dict[str, str]:
    """clip -> set for one engine run, from its own clip log or the committed manifest."""
    path = engine_dir / "clips.jsonl"
    if not path.exists():
        path = CLIPS_PATH
    sets: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("clip") and row.get("set"):
            sets[row["clip"]] = row["set"]
    return sets


def group_of(set_name: str | None) -> str:
    if set_name == NOISE_SET:
        return "noise"
    if set_name in SPEECH_SETS:
        return "speech"
    return "other"


def read_engine(engine_dir: Path, fields: Sequence[str] | None) -> RunEvidence:
    """Collect decode-step values of the requested fields across one engine's timelines."""
    evidence = RunEvidence(engine=engine_dir.name)
    sets = clip_sets(engine_dir)
    counted_noise: set[str] = set()
    counted_speech: set[str] = set()
    decode_rows: list[tuple[str, dict[str, Any]]] = []
    timeline_dir = engine_dir / "timeline"
    for path in sorted(timeline_dir.glob("*.jsonl")):
        clip = path.stem
        group = group_of(sets.get(clip))
        if group == "noise":
            counted_noise.add(clip)
        elif group == "speech":
            counted_speech.add(clip)
        else:
            evidence.other_clips.add(clip)
        for step in read_steps(path):
            if not step.decoded:
                continue
            evidence.seen_fields |= set(step.extra)
            if group == "noise":
                evidence.noise_steps += 1
            elif group == "speech":
                evidence.speech_steps += 1
            else:
                evidence.other_steps += 1
                continue
            decode_rows.append((group, step.extra))
    evidence.noise_clips = len(counted_noise)
    evidence.speech_clips = len(counted_speech)
    chosen = list(fields) if fields is not None else sorted(evidence.seen_fields)
    evidence.fields = {name: FieldStats() for name in chosen}
    for group, extras in decode_rows:
        for name in chosen:
            stats = evidence.fields[name]
            value = extras.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                (stats.noise if group == "noise" else stats.speech).append(float(value))
            elif group == "noise":
                stats.noise_skipped += 1
            else:
                stats.speech_skipped += 1
    return evidence


# MARK: - rendering


def _number(value: float) -> str:
    return f"{value:.4g}"


def _share(part: int, total: int) -> str:
    return f"{part / total * 100:.1f}%" if total else "—"


def _distribution_line(name: str, stats: dict[str, Any]) -> str:
    return (
        f"- {name}: {stats['steps']} steps, min {_number(stats['min'])}, "
        f"p10 {_number(stats['p10'])}, p50 {_number(stats['p50'])}, "
        f"p90 {_number(stats['p90'])}, max {_number(stats['max'])}"
    )


def _threshold_text(threshold: Threshold) -> str:
    comparison = "<=" if threshold.direction == "below" else ">="
    return f"veto if value {comparison} {_number(threshold.value)}"


def render_field(name: str, stats: FieldStats, budget: float = SPEECH_BUDGET) -> list[str]:
    lines = [f"### `{name}`", ""]
    if not stats.noise:
        lines.append(
            "_No noise-only decode step carries this field; no threshold can be searched._"
        )
        lines.append("")
        return lines
    if not stats.speech:
        lines.append(
            "_No speech-set decode step carries this field; the speech veto share is undefined._"
        )
        lines.append("")
        return lines
    analysis = analyze_field(stats.noise, stats.speech, budget=budget)
    assert analysis is not None
    lines.append(_distribution_line(NOISE_SET, analysis["noise"]))
    lines.append(_distribution_line("speech sets", analysis["speech"]))
    everything = analysis["all_noise"]
    lines.append(
        f"- {_threshold_text(everything)}: {everything.noise_vetoed}/{everything.noise_steps} "
        f"noise-only steps vetoed ({_share(everything.noise_vetoed, everything.noise_steps)}), "
        f"{everything.speech_vetoed}/{everything.speech_steps} speech steps vetoed "
        f"({_share(everything.speech_vetoed, everything.speech_steps)})"
    )
    budgeted = analysis["budget"]
    if budgeted is None:
        lines.append(
            f"- {budget * 100:.0f}% speech budget: no observed value stays inside it; "
            f"all {everything.noise_steps} noise-only steps survive"
        )
    else:
        lines.append(
            f"- {budget * 100:.0f}% speech budget: {_threshold_text(budgeted)}: "
            f"{budgeted.noise_vetoed}/{budgeted.noise_steps} noise-only steps vetoed "
            f"({_share(budgeted.noise_vetoed, budgeted.noise_steps)}), "
            f"{budgeted.speech_vetoed}/{budgeted.speech_steps} speech steps vetoed "
            f"({_share(budgeted.speech_vetoed, budgeted.speech_steps)}), "
            f"{budgeted.noise_surviving} noise-only steps survive"
        )
    if stats.noise_skipped or stats.speech_skipped:
        lines.append(
            f"- skipped steps without the field: {stats.noise_skipped} noise-only, "
            f"{stats.speech_skipped} speech"
        )
    lines.append("")
    return lines


def render(label: str, root: Path, evidence: Sequence[RunEvidence], fields: Sequence[str] | None,
           budget: float = SPEECH_BUDGET) -> str:
    lines = [f"# Dictation evidence: `{label}`", ""]
    lines.append(
        f"Data root: `{root}`. Sets compared: `{NOISE_SET}` versus "
        + ", ".join(f"`{name}`" for name in SPEECH_SETS)
        + "."
    )
    lines.append("")
    for engine in evidence:
        lines.append(f"## Engine `{engine.engine}`")
        lines.append("")
        lines.append(
            f"{engine.noise_clips} noise-only clips / {engine.noise_steps} decode steps; "
            f"{engine.speech_clips} speech clips / {engine.speech_steps} decode steps."
        )
        if engine.other_clips:
            lines.append(
                f"Skipped {len(engine.other_clips)} clips in other sets "
                f"({engine.other_steps} decode steps)."
            )
        lines.append("")
        chosen = list(fields) if fields is not None else sorted(engine.fields)
        if not chosen:
            lines.append(
                "_The timelines in this run carry no per-step evidence fields: this adapter ref "
                "writes the shared step schema only._"
            )
            lines.append("")
            continue
        for name in chosen:
            stats = engine.fields.get(name)
            if stats is None or (not stats.noise and not stats.speech):
                lines.append(f"### `{name}`")
                lines.append("")
                lines.append("_No decode step in the compared sets carries this field; skipped._")
                lines.append("")
                continue
            lines.extend(render_field(name, stats, budget=budget))
    return "\n".join(lines) + "\n"


# MARK: - entry point


def load_engines(root: Path, label: str, engines: Sequence[str] | None) -> list[Path]:
    run_dir = root / "runs" / label
    if not run_dir.exists():
        raise SystemExit(f"no timelines for run `{label}` under {run_dir}; run `dictation run` first")
    directory = run_dir / "engines"
    available = sorted(path for path in directory.iterdir() if path.is_dir()) if directory.exists() else []
    if engines:
        wanted = list(engines)
        missing = [key for key in wanted if key not in {path.name for path in available}]
        if missing:
            raise SystemExit(f"run `{label}` has no engine(s) {', '.join(missing)}: {directory}")
        return [path for key in wanted for path in available if path.name == key]
    if not available:
        raise SystemExit(f"run `{label}` wrote no engine timelines under {directory}")
    return available


def main(
    *,
    label: str,
    fields: Sequence[str] | None,
    engines: Sequence[str] | None,
    root_arg: Path | None,
    out: Path | None = None,
) -> int:
    root = resolve_root(root_arg)
    if not root.exists():
        raise SystemExit(f"data root {root} does not exist; run `dictation prepare` first")
    evidence = [read_engine(path, fields) for path in load_engines(root, label, engines)]
    text = render(label, root, evidence, fields)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"wrote {out}")
    else:
        print(text, end="")
    return 0
