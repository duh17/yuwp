"""Unit tests for shard assignment and merging with a remote lane (no ssh)."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from benchmarks.lib import dictation_lanes
from benchmarks.lib.dictation_lanes import (
    DEFAULT_REMOTE,
    Lane,
    Remote,
    ensure_remote_dir,
    merge_lane_results,
    parse_remote,
    plan_lanes,
    resolve_remote,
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


def test_zero_local_jobs_puts_every_clip_on_the_remote() -> None:
    lanes = plan_lanes(clips(5), local_jobs=0, remote=Remote("mac-mini", 2))
    assert [(lane.index, lane.host) for lane in lanes] == [(0, "mac-mini"), (1, "mac-mini")]
    assert [names(lane.clips) for lane in lanes] == [
        ["clip-00", "clip-02", "clip-04"],
        ["clip-01", "clip-03"],
    ]


def test_zero_local_jobs_without_a_remote_still_runs_here() -> None:
    lanes = plan_lanes(clips(2), local_jobs=0)
    assert [(lane.host, names(lane.clips)) for lane in lanes] == [(None, ["clip-00", "clip-01"])]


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


def test_a_public_run_takes_the_mac_mini_unless_told_otherwise() -> None:
    assert DEFAULT_REMOTE == Remote("mac-mini", 1)
    assert resolve_remote(None) == (DEFAULT_REMOTE, False)
    assert resolve_remote("none") == (None, True)
    assert resolve_remote("mac-mini") == (Remote("mac-mini", 1), True)
    assert resolve_remote("studio-2:2") == (Remote("studio-2", 2), True)
    with pytest.raises(ValueError, match="lane count"):
        resolve_remote("mac-mini:0")


class FakeRemote:
    """`ssh` and `rsync` against a directory on this machine: the same scripts, run by local bash."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rsyncs = 0
        self.failing = False

        def ssh_script(host: str, script: str, *, check: bool = True, capture_output: bool = False) -> object:
            return subprocess.run(["bash", "-s"], input=script, text=True, check=check, capture_output=capture_output)

        def rsync_push(host: str, sources: object, remote_dir: str, files_from: object = None) -> None:
            self.rsyncs += 1
            if self.failing:
                raise subprocess.CalledProcessError(23, ["rsync"])
            Path(remote_dir).mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", *map(str, sources), remote_dir + "/"], check=True)  # type: ignore[attr-defined]

        monkeypatch.setattr(dictation_lanes, "ssh_script", ssh_script)
        monkeypatch.setattr(dictation_lanes, "rsync_push", rsync_push)


def age(path: Path, minutes: float) -> None:
    stamp = time.time() - minutes * 60
    os.utime(path, (stamp, stamp))


def test_a_remote_directory_is_copied_once_and_only_complete_copies_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    remote = FakeRemote(monkeypatch)
    local = tmp_path / "model"
    local.mkdir()
    (local / "weights.bin").write_bytes(b"w" * 100)
    # A path with a space: quoting must hold up through the remote shell.
    target = str(tmp_path / "remote home" / "cache" / "model-0123456789abcdef")

    remote.failing = True
    with pytest.raises(subprocess.CalledProcessError):
        ensure_remote_dir("mini", local, target)
    # A copy that died is not there, and leaves nothing behind: the next call copies again
    # instead of trusting half a model.
    assert not Path(target).exists()
    assert [path.name for path in Path(target).parent.iterdir()] == []
    remote.failing = False
    assert ensure_remote_dir("mini", local, target) is False
    assert (Path(target) / "weights.bin").read_bytes() == b"w" * 100
    assert (Path(target) / ".complete").exists()
    copies = remote.rsyncs

    (local / "weights.bin").write_bytes(b"changed")  # the name is the content: a present directory is trusted
    assert ensure_remote_dir("mini", local, target) is True
    assert remote.rsyncs == copies
    assert (Path(target) / "weights.bin").read_bytes() == b"w" * 100
    assert [path.name for path in Path(target).parent.iterdir()] == [Path(target).name]


def test_old_unused_copies_are_pruned_but_the_newest_and_any_recent_one_stay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    FakeRemote(monkeypatch)
    cache = tmp_path / "cache"
    for name, minutes in (("model-a", 1), ("model-b", 30), ("model-c", 90), ("model-d", 3 * 24 * 60)):
        (cache / name).mkdir(parents=True)
        (cache / name / ".complete").touch()
        age(cache / name, minutes)
    (cache / "other-1").mkdir()
    age(cache / "other-1", 5 * 24 * 60)
    local = tmp_path / "model"
    local.mkdir()
    (local / "weights.bin").write_bytes(b"w")

    (cache / ".partial-model-x-1234").mkdir()
    age(cache / ".partial-model-x-1234", 3 * 60)
    (cache / ".partial-model-y-5678").mkdir()
    age(cache / ".partial-model-y-5678", 2)

    ensure_remote_dir("mini", local, str(cache / "model-new"))
    # model-new, -a and -b are the newest three; -c is beyond them but was used 90 minutes ago;
    # -d is old and unused; a sibling with another name prefix is none of the prune's business.
    # A hidden partial copy goes once it is hours old, not while a copy may still be running.
    assert sorted(path.name for path in cache.iterdir()) == [
        ".partial-model-y-5678", "model-a", "model-b", "model-c", "model-new", "other-1",
    ]
