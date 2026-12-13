"""Unit tests for the personal dictation lane: subset tags, take scoring, the aggregate-only guard."""

from __future__ import annotations

import pytest

from benchmarks.lib.dictation_metrics import Step
from benchmarks.lib.dictation_personal import (
    assert_aggregate_only,
    score_personal,
    subsets_of,
    summarize,
)

RATE = 16_000


def step(index: int, seconds: float, committed: str = "", active: str = "") -> Step:
    return Step(step=index, audio_end_sample=int(seconds * RATE), audio_end_s=seconds,
                committed_text=committed, active_text=active, decoded=True)


def take(**overrides: object) -> dict:
    # Speech 0.5-2.0 s, a pause to 4.0 s, speech to 5.0 s, then silence to 7.0 s.
    row = {
        "clip": "take-1", "language": "en", "subsets": ["has_pause"], "samples": 7 * RATE,
        "regions": [[int(0.5 * RATE), 2 * RATE], [4 * RATE, 5 * RATE]],
        "reference": "hello there general kenobi",
    }
    return row | overrides


def test_subsets_follow_the_stated_thresholds() -> None:
    assert subsets_of(pauses=0, speech_dbfs=-25.0, floor_dbfs=-70.0) == []
    assert subsets_of(pauses=2, speech_dbfs=-25.0, floor_dbfs=-70.0) == ["has_pause"]
    assert subsets_of(pauses=0, speech_dbfs=-45.0, floor_dbfs=-75.0) == ["quiet"]
    assert subsets_of(pauses=0, speech_dbfs=-25.0, floor_dbfs=-48.0) == ["noisy"]
    # A quiet take over a normal floor is also low-SNR.
    assert subsets_of(pauses=0, speech_dbfs=-45.0, floor_dbfs=-60.0) == ["quiet", "noisy"]


def test_phantoms_split_into_lead_in_pause_and_tail() -> None:
    steps = [
        step(0, 0.4, active="um"),  # lead-in, before any speech
        step(1, 2.0, committed="hello there"),
        step(2, 3.0, committed="hello there", active="banana"),  # in the pause, not in the sidecar
        step(3, 5.0, committed="hello there general kenobi"),
        step(4, 6.5, committed="hello there general kenobi", active="yes"),  # tail silence
    ]
    meta = {"live_text": "hello there general kenobi yes", "final_text": "hello there general kenobi"}
    record = score_personal(take(), steps, meta)
    assert record["silence_phantom_tentative"] == 2
    assert record["silence_phantom_committed"] == 0
    assert record["pause_phantom_tentative"] == 1
    assert record["pauses"] == 1
    assert record["live_errors"] == 1 and record["final_errors"] == 0
    # Drift scores live against Cohere's own final: the stray tail word.
    assert (record["drift_errors"], record["drift_units"]) == (1, 4)


def test_kana_counts_only_in_zh_takes() -> None:
    row = take(language="zh", reference="今天天气很好", regions=[[0, 7 * RATE - 1]], subsets=[])
    record = score_personal(row, [step(0, 7.0, committed="今天天气很好です")],
                            {"live_text": "今天天气很好です", "final_text": "今天天气很好"})
    assert (record["kana_live"], record["kana_final"]) == (2, 0)
    assert (record["stray_live"], record["stray_final"]) == (2, 0)


def test_summaries_hold_no_text_and_pass_the_guard() -> None:
    record = score_personal(take(), [step(0, 7.0, committed="hello there general kenobi")],
                            {"live_text": "hello there general kenobi", "final_text": "hello there"})
    groups = summarize([record])
    assert set(groups) == {"all", "en", "has_pause", "has_pause/en"}
    assert groups["en"]["final_error_rate"] == 0.5
    assert_aggregate_only({"label": "personal-x", "engines": {"oppi-cohere": {"groups": groups}}})


@pytest.mark.parametrize(
    "artifact",
    [
        {"groups": {"all": {"live_text": "hello there"}}},  # a text field
        {"label": "今天"},  # CJK in an allowed field
        {"determinism": {"clips": [{"clip": "take-1"}]}},  # per-take ids
        {"groups": {"hello there": 1}},  # text as a key
        {"rates": list(range(100))},  # per-take values
    ],
)
def test_guard_rejects_take_content(artifact: dict) -> None:
    with pytest.raises(ValueError):
        assert_aggregate_only(artifact)


def test_run_refuses_remote_lanes_before_touching_data():
    from benchmarks.lib.dictation_personal import run

    with pytest.raises(SystemExit, match="--remote is refused"):
        run(label="personal-x", engines=["oppi-cohere"], binary=None, oppi_ref=None, repeat=1,
            root_arg=None, bench_args=None, jobs=1, remote="")
