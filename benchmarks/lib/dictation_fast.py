"""The fast subset of the dictation clip sets: a fixed, stratified fifth of each set.

`dictation run --fast` screens a change on this sample in a fraction of a full
run's time, before the full run. The sample is a pure function of the clip
manifest (`clips.jsonl`; the personal lane's manifest for `--personal`): no random
draw and no list to keep in sync, so every machine and every run gets the same
clips.

Per clip set, the sample is every clip at evenly spaced ranks of the set sorted by
stratum, then duration. A stratum is the clip's language plus whatever its recipe
records as a category (noise environment, noise source, pause kind, code switching,
the personal lane's level tags). Sorting by stratum first spreads the sample over
all of them in proportion to their size, and the duration order inside a stratum
spreads it over short and long takes. A set of n clips contributes
round(n / 5), at least one. The HFP twin of a set sorts the same way as its clean
set, so it samples the same utterances.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# One clip in five of every set (rounded, never zero).
FAST_SHARE = 5

# Where a clip's recipe records a category worth covering.
STRATUM_FIELDS: tuple[tuple[str, ...], ...] = (
    ("language",),
    ("source", "kind"),
    ("source", "code_switching"),
    ("mix", "noise"),
    ("mix", "pause_kind"),
    ("subsets",),
)


def stratum_of(row: dict[str, Any]) -> tuple[str, ...]:
    """The clip's categories as strings (sortable even where a field is absent)."""
    values = []
    for path in STRATUM_FIELDS:
        value: Any = row
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        values.append("" if value is None else str(value))
    return tuple(values)


def sample_size(count: int) -> int:
    return max(1, (count + FAST_SHARE // 2) // FAST_SHARE)


def fast_subset(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fast sample of `rows` (manifest rows of any clip sets), in manifest order."""
    by_set: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_set.setdefault(row["set"], []).append(row)
    chosen: set[str] = set()
    for members in by_set.values():
        ordered = sorted(members, key=lambda row: (stratum_of(row), row["duration_s"], row["clip"]))
        size = len(ordered)
        count = sample_size(size)
        # The lower middle of each of `count` equal slices of the order.
        chosen.update(
            ordered[((2 * index + 1) * size - 1) // (2 * count)]["clip"] for index in range(count)
        )
    return [row for row in rows if row["clip"] in chosen]
