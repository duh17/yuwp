"""Unit tests for the fast subset: its size, its spread over strata and durations, its determinism."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from benchmarks.lib.dictation_fast import fast_subset, sample_size

CLIPS = Path(__file__).resolve().parents[1] / "fixtures" / "dictation-replay" / "clips.jsonl"


def clip(set_name: str, name: str, duration: float, language: str = "en", **recipe: object) -> dict:
    return {"set": set_name, "clip": f"{set_name}-{name}", "duration_s": duration, "language": language, **recipe}


def names(rows: list[dict]) -> list[str]:
    return [row["clip"] for row in rows]


def test_each_set_gives_a_fifth_and_is_never_empty() -> None:
    sizes = (1, 2, 3, 8, 12, 15, 50)
    rows = [clip(f"set{size}", str(index), 5.0 + index) for size in sizes for index in range(size)]
    counts = Counter(row["set"] for row in fast_subset(rows))
    assert [counts[f"set{size}"] for size in sizes] == [1, 1, 1, 2, 2, 3, 10]
    assert [sample_size(size) for size in sizes] == [1, 1, 1, 2, 2, 3, 10]


def test_the_sample_spreads_over_the_strata() -> None:
    languages = ("de", "en", "ja", "zh")
    rows = [clip("multi", f"{language}-{index}", 5.0 + index, language) for language in languages for index in range(5)]
    picked = fast_subset(rows)
    assert sorted(row["language"] for row in picked) == list(languages)


def test_recipe_categories_are_strata_too() -> None:
    kinds = ("silence", "room_tone", "real_noise", "noise_under")
    rows = [
        clip("pause", f"{kind}-{index}", 20.0 + index, mix={"pause_kind": kind})
        for kind in kinds for index in range(5)
    ]
    assert sorted(row["mix"]["pause_kind"] for row in fast_subset(rows)) == sorted(kinds)


def test_the_sample_spans_short_and_long_takes() -> None:
    rows = [clip("one", f"{index:02d}", float(index + 1)) for index in range(10)]
    durations = sorted(row["duration_s"] for row in fast_subset(rows))
    assert len(durations) == 2
    assert durations[0] <= 5 < durations[1]


def test_the_sample_depends_only_on_the_clips() -> None:
    rows = [clip("set", str(index), float(index % 7), "en" if index % 3 else "zh") for index in range(40)]
    expected = names(fast_subset(rows))
    shuffled = rows[:]
    random.Random(7).shuffle(shuffled)
    assert sorted(names(fast_subset(shuffled))) == sorted(expected)
    assert names(fast_subset(rows)) == expected
    # Manifest order is kept.
    assert expected == [row["clip"] for row in rows if row["clip"] in expected]


def test_an_hfp_twin_samples_the_same_utterances() -> None:
    clean = [clip("clean", f"u{index:02d}", 3.0 + index % 9) for index in range(30)]
    twin = [clip("clean-hfp", f"hfp-u{index:02d}", 3.0 + index % 9) for index in range(30)]
    picked = {row["clip"].split("-")[-1] for row in fast_subset(clean + twin) if row["set"] == "clean"}
    picked_twin = {row["clip"].split("-")[-1] for row in fast_subset(clean + twin) if row["set"] == "clean-hfp"}
    assert picked == picked_twin


def test_the_committed_clip_sets_keep_their_variety() -> None:
    rows = [json.loads(line) for line in CLIPS.read_text().splitlines() if line.strip()]
    picked = fast_subset(rows)
    for set_name in {row["set"] for row in rows}:
        members = [row for row in rows if row["set"] == set_name]
        sample = [row for row in picked if row["set"] == set_name]
        assert len(sample) == sample_size(len(members)), set_name
    pauses = [row for row in picked if row["set"] == "pause-36"]
    assert {row["mix"]["pause_kind"] for row in pauses} == {
        row["mix"]["pause_kind"] for row in rows if row["set"] == "pause-36"
    }
    assert {row["language"] for row in pauses} >= {"en", "ja", "zh"}
    # The reported on-device case: Mandarin with an English word inside it.
    assert any(row["source"].get("code_switching") for row in picked if row["set"] == "zh-conversation")
    utterances = {
        name: {json.dumps(row["source"], sort_keys=True) for row in picked if row["set"] == name}
        for name in ("librispeech-50", "librispeech-50-hfp", "fleurs-28", "fleurs-28-hfp")
    }
    assert utterances["librispeech-50"] == utterances["librispeech-50-hfp"]
    assert utterances["fleurs-28"] == utterances["fleurs-28-hfp"]
