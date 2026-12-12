"""Silero speech probability joined onto replay steps.

`cohere-bench vad-probs` runs Yuwp's own `SileroVAD` per clip once, offline, and
writes one JSONL row per clip:

    {"id": str, "dur": float, "frame_samples": 576, "sample_rate": 16000,
     "probs": [float, ...]}   # one probability per 36 ms frame, in order

This module joins four per-step evidence fields from it onto an engine's step
timeline, so `dictation evidence` can ask whether a VAD hears speech where the
decoder hallucinates it:

- `silero_max_tail`, `silero_mean_tail`: over the newest 0.5 s of the step's
  audio, the chunk whose arrival triggered the decode;
- `silero_max_window`, `silero_mean_window`: over the whole decode window, i.e.
  the adapter's `window_start_sample ..< window_end_sample`.

A frame counts for a range when its centre (frame start + half a frame) lies
inside it, so the 0.5 s tail holds 13-14 of the 36 ms frames. Steps without a
decode, a window, or a frame in the range get no fields and are counted as
skipped by the evidence report.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .dictation_metrics import Step

# SileroVAD.chunkSize: 36 ms at 16 kHz (the VAD runs on 576-sample frames).
FRAME_SAMPLES = 576
SAMPLE_RATE = 16_000
TAIL_SECONDS = 0.5
FIELDS = (
    "silero_max_tail",
    "silero_mean_tail",
    "silero_max_window",
    "silero_mean_window",
)
WINDOW_START_KEY = "window_start_sample"
WINDOW_END_KEY = "window_end_sample"


def load_probs(path: Path) -> dict[str, list[float]]:
    """Clip -> its Silero speech probability per 36 ms frame, in order."""
    probs: dict[str, list[float]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        clip = row.get("id")
        if not clip:
            continue
        frame_samples = int(row.get("frame_samples") or FRAME_SAMPLES)
        if frame_samples != FRAME_SAMPLES:
            raise ValueError(f"{path}: {clip} has {frame_samples}-sample frames, expected {FRAME_SAMPLES}")
        probs[clip] = [float(value) for value in row.get("probs") or []]
    return probs


def frame_span(count: int, start_sample: int, end_sample: int) -> tuple[int, int]:
    """Half-open frame indices whose centres lie inside `[start_sample, end_sample)`."""
    first = math.ceil(start_sample / FRAME_SAMPLES - 0.5)
    last = math.ceil(end_sample / FRAME_SAMPLES - 0.5)
    return max(0, first), max(0, min(count, last))


def stats(values: Sequence[float]) -> tuple[float, float] | None:
    """Max and mean of a non-empty sequence."""
    if not values:
        return None
    return max(values), sum(values) / len(values)


def range_stats(probs: Sequence[float], start_sample: int, end_sample: int) -> tuple[float, float] | None:
    first, last = frame_span(len(probs), start_sample, end_sample)
    return stats(probs[first:last])


def step_fields(probs: Sequence[float], step: Step) -> dict[str, float]:
    """The four Silero fields for one decoded step; empty when the step has no range."""
    if not step.decoded:
        return {}
    window_start = step.extra.get(WINDOW_START_KEY)
    window_end = step.extra.get(WINDOW_END_KEY)
    if not isinstance(window_start, int) or not isinstance(window_end, int):
        return {}
    fields: dict[str, float] = {}
    tail = range_stats(probs, step.audio_end_sample - int(TAIL_SECONDS * SAMPLE_RATE), step.audio_end_sample)
    if tail is not None:
        fields["silero_max_tail"], fields["silero_mean_tail"] = tail
    window = range_stats(probs, window_start, window_end)
    if window is not None:
        fields["silero_max_window"], fields["silero_mean_window"] = window
    return fields


def attach(steps: Sequence[Step], probs: dict[str, list[float]], clip: str) -> int:
    """Joins the four fields onto `steps` in place; returns how many steps got them."""
    clip_probs = probs.get(clip)
    if clip_probs is None:
        raise KeyError(f"no Silero probabilities for clip {clip}")
    attached = 0
    for step in steps:
        fields = step_fields(clip_probs, step)
        if fields:
            step.extra.update(fields)
            attached += 1
    return attached


def missing_clips(probs: dict[str, list[float]], clips: Sequence[str]) -> list[str]:
    return [clip for clip in clips if clip not in probs]


def describe(probs: dict[str, list[float]]) -> dict[str, Any]:
    """Run-metadata record of the Silero probabilities that were joined."""
    frames = [len(values) for values in probs.values()]
    return {
        "clips": len(probs),
        "frame_ms": round(FRAME_SAMPLES * 1000 / SAMPLE_RATE, 3),
        "frames_total": sum(frames),
        "fields": list(FIELDS),
    }
