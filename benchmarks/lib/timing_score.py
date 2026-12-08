"""Consensus references and boundary-error scoring for the word-timing set.

A reference clip is `{clip, text, units: [{text, token, start, end, start_pause,
end_pause}], tokens: [{text, units: [first, last + 1]}]}`; `start`/`end` are
seconds or null where the aligners did not agree. A hypothesis clip is `{clip,
items: [{text, start, end}]}` in seconds: words, tokens or characters, whatever
the system emits.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from .timing_text import normalize_chars, normalize_word

PAUSE_GAP_SECONDS = 0.1
THRESHOLDS_MS = (20, 50, 100)


# MARK: - Consensus


def consensus(votes: list[float | None], spread_limit: float,
              anchor: int | None = None) -> tuple[float | None, float | None]:
    """(reference, spread) of one boundary across voters. The reference is None unless every voter times it
    and all agree within the limit; it is the anchor voter's time, or the median when there is no anchor."""
    if not votes or any(v is None for v in votes):
        return None, None
    values = [float(v) for v in votes if v is not None]
    spread = max(values) - min(values)
    if spread > spread_limit + 1e-9:
        return None, spread
    return (statistics.median(values) if anchor is None else values[anchor]), spread


def tie_abutting_ends(units: list[list[float | None]], anchor: list[list[float | None]]) -> list[list[float | None]]:
    """Where the anchor voter has no pause between two units, take a CTC voter's end of the first from its start
    of the second. A CTC spike marks where a token begins; the frame after its last spike says little about where
    the token ends, and with no pause both edges are one boundary."""
    out = [list(u) for u in units]
    for index in range(len(units) - 1):
        end, next_start = anchor[index][1], anchor[index + 1][0]
        if end is not None and next_start is not None and abs(end - next_start) < 1e-3:
            out[index][1] = units[index + 1][0]
    return out


def calibration(voter_clips: list[dict[str, list[list[float | None]]]], anchor: int) -> list[tuple[float, float]]:
    """Per voter (start, end) offset: the median of its times minus the anchor voter's over one set.

    CTC aligners place word starts late and ends early by a steady amount; subtracting that set-level
    offset leaves agreement to test only the boundary-to-boundary scatter. No human label is used.
    """
    out: list[tuple[float, float]] = []
    for voter in voter_clips:
        offsets = []
        for slot in (0, 1):
            diffs = [v[slot] - a[slot] for clip, units in voter.items()
                     for v, a in zip(units, voter_clips[anchor][clip], strict=True)
                     if v[slot] is not None and a[slot] is not None]
            offsets.append(statistics.median(diffs) if diffs else 0.0)
        out.append((offsets[0], offsets[1]))
    return out


def pause_flags(units: list[dict[str, Any]], starts: list[float | None], ends: list[float | None]) -> None:
    """Mark boundaries next to silence: clip edges, punctuation, or a gap of 100 ms or more."""
    for index, unit in enumerate(units):
        gap_before = (
            index > 0 and starts[index] is not None and ends[index - 1] is not None
            and starts[index] - ends[index - 1] >= PAUSE_GAP_SECONDS
        )
        unit["start_pause"] = index == 0 or bool(unit.get("pause_before")) or gap_before
    for index, unit in enumerate(units):
        unit["end_pause"] = index == len(units) - 1 or units[index + 1]["start_pause"]
    for unit in units:
        unit.pop("pause_before", None)


def build_consensus_clip(clip: dict[str, Any], voter_clips: list[list[list[float | None]]], spread_limit: float,
                         anchor: int | None = None, offsets: list[tuple[float, float]] | None = None,
                         ) -> tuple[dict[str, Any], list[float | None], list[float | None]]:
    """Reference clip from the voters' unit timings (each minus its calibration offset), plus the
    per-boundary spreads (None where a vote is missing)."""
    if offsets is not None:
        voter_clips = [[[None if s is None else s - off[0], None if e is None else e - off[1]] for s, e in units]
                       for units, off in zip(voter_clips, offsets, strict=True)]
    units = [{"text": u["text"], "token": u["token"], "pause_before": u.get("pause_before", False)}
             for u in clip["units"]]
    start_spreads: list[float | None] = []
    end_spreads: list[float | None] = []
    medians_start: list[float | None] = []
    medians_end: list[float | None] = []
    for index, unit in enumerate(units):
        starts = [v[index][0] for v in voter_clips]
        ends = [v[index][1] for v in voter_clips]
        unit["start"], spread = consensus(starts, spread_limit, anchor)
        start_spreads.append(spread)
        unit["end"], spread = consensus(ends, spread_limit, anchor)
        end_spreads.append(spread)
        present_starts = [s for s in starts if s is not None]
        present_ends = [e for e in ends if e is not None]
        medians_start.append(statistics.median(present_starts) if present_starts else None)
        medians_end.append(statistics.median(present_ends) if present_ends else None)
    pause_flags(units, medians_start, medians_end)
    for unit in units:
        for key in ("start", "end"):
            if unit[key] is not None:
                unit[key] = round(unit[key], 4)
    out = {"clip": clip["clip"], "text": clip["text"], "units": units, "tokens": clip["tokens"]}
    return out, start_spreads, end_spreads


# MARK: - Boundaries


@dataclass(frozen=True)
class Boundary:
    """One reference boundary: a unit's start or end."""

    unit: int
    kind: str  # "start" | "end"
    time: float | None
    pause: bool
    token_edge: bool


def boundaries(clip: dict[str, Any]) -> list[Boundary]:
    token_starts = {t["units"][0] for t in clip["tokens"]}
    token_ends = {t["units"][1] - 1 for t in clip["tokens"]}
    out: list[Boundary] = []
    for index, unit in enumerate(clip["units"]):
        out.append(Boundary(index, "start", unit["start"], unit["start_pause"], index in token_starts))
        out.append(Boundary(index, "end", unit["end"], unit["end_pause"], index in token_ends))
    return out


def _elements(language: str, text: str) -> list[str]:
    if language == "ja":
        return list(normalize_chars(text))
    return [w for w in (normalize_word(part) for part in text.split()) if w]


def matched_times(clip: dict[str, Any], items: list[dict[str, Any]], language: str) -> dict[tuple[int, str], float]:
    """Hypothesis time for each (unit, kind) whose edge is also an edge of a correctly recognised hypothesis item."""
    ref: list[tuple[int, bool, bool]] = []  # (unit, first element of unit, last element of unit)
    for index, unit in enumerate(clip["units"]):
        pieces = _elements(language, unit["text"])
        ref.extend((index, i == 0, i == len(pieces) - 1) for i in range(len(pieces)))
    ref_seq = [e for unit in clip["units"] for e in _elements(language, unit["text"])]
    hyp: list[tuple[int, bool, bool]] = []
    hyp_seq: list[str] = []
    for index, item in enumerate(items):
        pieces = _elements(language, str(item.get("text", "")))
        hyp.extend((index, i == 0, i == len(pieces) - 1) for i in range(len(pieces)))
        hyp_seq.extend(pieces)
    out: dict[tuple[int, str], float] = {}
    for block in Levenshtein.opcodes(ref_seq, hyp_seq):
        if block.tag != "equal":
            continue
        for offset in range(block.src_end - block.src_start):
            unit, unit_first, unit_last = ref[block.src_start + offset]
            item_index, item_first, item_last = hyp[block.dest_start + offset]
            item = items[item_index]
            if unit_first and item_first:
                out[(unit, "start")] = float(item["start"])
            if unit_last and item_last:
                out[(unit, "end")] = float(item["end"])
    return out


@dataclass(frozen=True)
class Scored:
    kind: str
    pause: bool
    token_edge: bool
    error: float | None  # seconds, hypothesis − reference; None = reference kept but not scored


def score_clip(clip: dict[str, Any], items: list[dict[str, Any]], language: str) -> list[Scored]:
    times = matched_times(clip, items, language)
    out: list[Scored] = []
    for boundary in boundaries(clip):
        if boundary.time is None:
            continue
        hyp = times.get((boundary.unit, boundary.kind))
        out.append(Scored(boundary.kind, boundary.pause, boundary.token_edge,
                          None if hyp is None else hyp - boundary.time))
    return out


def compare_references(reference: dict[str, Any], gold: dict[str, Any]) -> list[Scored]:
    """Kept reference boundaries against a gold reference over the same units; unkept ones count as not scored."""
    out: list[Scored] = []
    for ref_b, gold_b in zip(boundaries(reference), boundaries(gold), strict=True):
        if gold_b.time is None:
            continue
        error = None if ref_b.time is None else ref_b.time - gold_b.time
        out.append(Scored(gold_b.kind, gold_b.pause, gold_b.token_edge, error))
    return out


# MARK: - Summary


def stats(scored: Iterable[Scored]) -> dict[str, Any]:
    rows = list(scored)
    errors_ms = [s.error * 1000 for s in rows if s.error is not None]
    absolute = sorted(abs(e) for e in errors_ms)
    out: dict[str, Any] = {"reference": len(rows), "scored": len(errors_ms),
                           "coverage": len(errors_ms) / len(rows) if rows else None}
    if not absolute:
        return out | {"mean_abs_ms": None, "median_abs_ms": None, "p90_abs_ms": None, "bias_ms": None,
                      **{f"within_{t}ms": None for t in THRESHOLDS_MS}}
    p90_index = min(len(absolute) - 1, round(0.9 * (len(absolute) - 1)))
    return out | {
        "mean_abs_ms": statistics.fmean(absolute),
        "median_abs_ms": statistics.median(absolute),
        "p90_abs_ms": absolute[p90_index],
        "bias_ms": statistics.fmean(errors_ms),
        **{f"within_{t}ms": sum(a <= t for a in absolute) / len(absolute) for t in THRESHOLDS_MS},
    }


def summarize(scored: list[Scored], language: str) -> dict[str, Any]:
    """Nested tables: level (word | character, token) × boundary kind × pause adjacency."""
    levels = {"word": lambda s: True} if language == "en" else {
        "character": lambda s: True, "token": lambda s: s.token_edge}
    out: dict[str, Any] = {}
    for level, keep in levels.items():
        rows = [s for s in scored if keep(s)]
        out[level] = {
            kind: {
                "all": stats(r for r in rows if kind in ("both", r.kind)),
                "pause_adjacent": stats(r for r in rows if kind in ("both", r.kind) and r.pause),
                "inner": stats(r for r in rows if kind in ("both", r.kind) and not r.pause),
            }
            for kind in ("both", "start", "end")
        }
    return out


def render(summary: dict[str, Any], title: str) -> str:
    def fmt(value: Any, pct: bool = False) -> str:
        if value is None:
            return "—"
        return f"{value * 100:.1f}%" if pct else f"{value:.1f}"

    lines = [f"### {title}", "",
             "| level | boundary | context | n | coverage | mean ms | median ms | p90 ms | bias ms | ≤20 | ≤50 | ≤100 |",
             "| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for level, kinds in summary.items():
        for kind, contexts in kinds.items():
            for context, s in contexts.items():
                lines.append(
                    f"| {level} | {kind} | {context} | {s['scored']}/{s['reference']} | {fmt(s['coverage'], True)} | "
                    f"{fmt(s['mean_abs_ms'])} | {fmt(s['median_abs_ms'])} | {fmt(s['p90_abs_ms'])} | "
                    f"{fmt(s['bias_ms'])} | {fmt(s['within_20ms'], True)} | {fmt(s['within_50ms'], True)} | "
                    f"{fmt(s['within_100ms'], True)} |")
    return "\n".join(lines) + "\n"


# MARK: - Files


def load_hypotheses(path: Path) -> dict[str, list[dict[str, Any]]]:
    """`{clip, items}` objects from a JSONL file, a JSON list, or a single JSON object."""
    text = path.read_text()
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        loaded = json.loads(text)
        records = loaded if isinstance(loaded, list) else [loaded]
    out: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        items = record["items"]
        for item in items:
            if not isinstance(item.get("text"), str) or float(item["end"]) < float(item["start"]):
                raise ValueError(f"{record['clip']}: bad item {item}")
        out[str(record["clip"])] = items
    return out


def score_reference(reference: dict[str, Any], hypotheses: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    language = reference["language"]
    scored: list[Scored] = []
    missing = 0
    for clip in reference["clips"]:
        items = hypotheses.get(clip["clip"])
        if items is None:
            missing += 1
            items = []
        scored.extend(score_clip(clip, items, language))
    return {"set": reference["set"], "language": language, "clips": len(reference["clips"]),
            "clips_without_hypothesis": missing, "summary": summarize(scored, language)}
