"""Unit tests for shard assignment and merging with a remote lane (no ssh)."""

from __future__ import annotations

import pytest

from benchmarks.lib.dictation_lanes import (
    Lane,
    Remote,
    merge_lane_results,
    parse_remote,
    plan_lanes,
)


def clips(count: int) -> list[dict[str, object]]:
    return [{"clip": f"clip-{index:02d}"} for index in range(count)]


def names(lane_clips: tuple[dict[str, object], ...]) -> list[str]:
    return [str(clip["clip"]) for clip in lane_clips]


def test_local_only_plan_keeps_the_existing_interleave() -> None:
    lanes = plan_lanes(clips(7), local_jobs=3)
    assert [lane.index for lane in lanes] == [0, 1, 2]
    assert all(lane.host is None for lane in lanes)
    assert [names(lane.clips) for lane in lanes] == [
        ["clip-00", "clip-03", "clip-06"],
        ["clip-01", "clip-04"],
        ["clip-02", "clip-05"],
    ]


def test_remote_lanes_take_an_interleaved_share() -> None:
    lanes = plan_lanes(clips(10), local_jobs=1, remote=Remote("mac-mini", 2))
    assert [(lane.index, lane.host) for lane in lanes] == [
        (0, None),
        (1, "mac-mini"),
        (2, "mac-mini"),
    ]
    assert [names(lane.clips) for lane in lanes] == [
        ["clip-00", "clip-03", "clip-06", "clip-09"],
        ["clip-01", "clip-04", "clip-07"],
        ["clip-02", "clip-05", "clip-08"],
    ]


def test_one_lane_per_machine_splits_the_run_in_half() -> None:
    lanes = plan_lanes(clips(6), local_jobs=1, remote=Remote("mac-mini"))
    assert [names(lane.clips) for lane in lanes] == [
        ["clip-00", "clip-02", "clip-04"],
        ["clip-01", "clip-03", "clip-05"],
    ]
    assert lanes[0].host is None
    assert lanes[1].host == "mac-mini"


def test_every_clip_runs_exactly_once() -> None:
    lanes = plan_lanes(clips(17), local_jobs=2, remote=Remote("mac-mini", 3))
    assigned = [name for lane in lanes for name in names(lane.clips)]
    assert sorted(assigned) == sorted(str(clip["clip"]) for clip in clips(17))
    assert len(assigned) == len(set(assigned))


def test_known_assignments_keep_a_rerun_on_the_same_machine() -> None:
    first = plan_lanes(clips(10), local_jobs=1, remote=Remote("mac-mini", 1))
    assignment = {clip["clip"]: lane.index for lane in first for clip in lane.clips}
    subset = clips(10)[::4]
    rerun = plan_lanes(
        subset, local_jobs=1, remote=Remote("mac-mini", 1), assignments=assignment
    )
    assert sorted(name for lane in rerun for name in names(lane.clips)) == [
        "clip-00",
        "clip-04",
        "clip-08",
    ]
    for lane in rerun:
        for clip in lane.clips:
            assert assignment[clip["clip"]] == lane.index


def test_merge_lane_results_orders_by_lane_and_rejects_gaps() -> None:
    lanes = plan_lanes(clips(4), local_jobs=1, remote=Remote("mac-mini"))
    results = {
        0: {"clip-00": "studio", "clip-02": "studio"},
        1: {"clip-01": "mini", "clip-03": "mini"},
    }
    assert merge_lane_results(lanes, results) == {
        "clip-00": "studio",
        "clip-02": "studio",
        "clip-01": "mini",
        "clip-03": "mini",
    }
    with pytest.raises(ValueError, match="no result for clip-03"):
        merge_lane_results(lanes, {0: results[0], 1: {"clip-01": "mini"}})


def test_merge_rejects_a_clip_in_two_lanes() -> None:
    lanes = [
        Lane(index=0, host=None, clips=(({"clip": "clip-00"}),)),
        Lane(index=1, host="mac-mini", clips=(({"clip": "clip-00"}),)),
    ]
    with pytest.raises(ValueError, match="more than one lane"):
        merge_lane_results(lanes, {0: {"clip-00": 1}, 1: {"clip-00": 2}})


def test_parse_remote_reads_the_lane_count() -> None:
    assert parse_remote("mac-mini") == Remote("mac-mini", 1)
    assert parse_remote("mac-mini:3") == Remote("mac-mini", 3)
    with pytest.raises(ValueError, match="lane count"):
        parse_remote("mac-mini:0")
    with pytest.raises(ValueError, match="needs a host"):
        parse_remote(":2")
    with pytest.raises(ValueError, match="not a lane count"):
        parse_remote("mac-mini:two")
