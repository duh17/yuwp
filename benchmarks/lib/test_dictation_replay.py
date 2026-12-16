"""Unit tests for sweeping settings through one engine and for which Mac a run may use (no engine, no ssh)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.lib import dictation_replay
from benchmarks.lib.dictation_engines import EngineSpec, Variant
from benchmarks.lib.dictation_lanes import DEFAULT_REMOTE
from benchmarks.lib.dictation_metrics import Step

OPPI = EngineSpec(key="oppi-cohere", kind="oppi-cohere")
CLIPS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "dictation-replay" / "clips.jsonl"


def step(text: str) -> Step:
    return Step(step=0, audio_end_sample=1600, audio_end_s=0.1, committed_text=text, active_text="", decoded=True)


def test_recorded_paths_inside_the_repo_are_repo_relative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = Path.home() / ".config" / "oppi" / "worktrees" / "id" / "wt_run"
    monkeypatch.setattr(dictation_replay, "REPO_ROOT", repo)
    dictionary = repo / "benchmarks" / "fixtures" / "dictation-replay" / "dict-terms" / "dictionary.txt"
    notes = Path.home() / "notes.txt"
    assert dictation_replay.scrub_home(
        {"bench_args": ["--dictionary", str(dictionary)], "notes": [str(notes)]}
    ) == {
        "bench_args": ["--dictionary", "benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt"],
        "notes": ["~/notes.txt"],
    }


def manifest_rows(count: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in CLIPS_PATH.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["set"] == "librispeech-50"][:count]


def clip_dicts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"clip": row["clip"], "audio_path": Path(f"/audio/{row['clip']}.wav"), "row": row} for row in rows]


class FakeEngine:
    """An engine whose settings 'differ' only in the text they return; `unstable` varies on a rerun."""

    def __init__(self, unstable: tuple[str, ...] = (), fail: bool = False) -> None:
        self.unstable = unstable
        self.fail = fail
        self.cleaned = 0
        self.runs = 0
        self.clip_hosts: dict[str, str] = {}

    def prepare(self) -> dict[str, Any]:
        return {"engine": "oppi-cohere", "bench_args": ["--shared"], "shards": []}

    def result(self, name: str | None, clips: list[dict[str, Any]]) -> dict[str, tuple[list[Step], dict[str, Any]]]:
        suffix = "!" if name in self.unstable and self.runs > 1 else ""
        return {
            clip["clip"]: ([step(f"{name}{suffix}")], {"live_text": f"{name}{suffix}", "final_text": "f"})
            for clip in clips
        }

    def run(self, clips: Any, *, manifest_path: Path, jobs: int = 1) -> Any:
        self.runs += 1
        return self.result(None, list(clips))

    def run_variants(self, clips: Any, *, manifest_path: Path, jobs: int = 1, variants: Any) -> Any:
        self.runs += 1
        if self.fail:
            raise RuntimeError("engine died")
        return {variant.name: self.result(variant.name, list(clips)) for variant in variants}

    def cleanup(self) -> None:
        self.cleaned += 1


def sweep(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine: FakeEngine, variants: list[Variant],
          repeat: int = 2) -> dict[str | None, dictation_replay.Replay]:
    monkeypatch.setattr(dictation_replay, "build_engine", lambda *args, **kwargs: engine)
    clips = clip_dicts(manifest_rows(2))
    names = [variant.name for variant in variants] or [None]
    return dictation_replay.replay_sweep(
        OPPI,
        label="sweep",
        root=tmp_path,
        engine_dirs={name: tmp_path / "runs" / dictation_replay.label_of("sweep", name) for name in names},
        variants=variants,
        clips=clips,
        determinism_clips=clips[:1],
        binary=Path("yuwp-asr"),
        oppi_ref="main",
        repeat=repeat,
        realtime=False,
        bench_args=["--shared"],
    )


def test_each_variant_gets_its_own_timelines_metadata_and_determinism(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = FakeEngine(unstable=("b",))
    variants = [Variant("a", ("--veto", "0.8")), Variant("b", ())]
    done = sweep(monkeypatch, tmp_path, engine, variants)
    assert list(done) == ["a", "b"]
    for name in ("a", "b"):
        timelines = sorted((tmp_path / "runs" / f"sweep-{name}" / "timeline").glob("*.jsonl"))
        assert len(timelines) == 2
        assert json.loads(timelines[0].read_text().splitlines()[0])["committed_text"] == name
    # What a run of that setting alone would have recorded.
    assert done["a"].metadata["bench_args"] == ["--shared", "--veto", "0.8"]
    assert done["b"].metadata["bench_args"] == ["--shared"]
    assert done["a"].metadata["variant"] == "a"
    assert done["a"].metadata["sweep"]["variants"] == ["a", "b"]
    # The rerun differs for one variant only, and says so for that variant only.
    assert done["a"].determinism["identical"] is True
    assert done["b"].determinism["identical"] is False
    # One engine, prepared and cleaned up once, for the whole sweep.
    assert engine.cleaned == 1
    assert engine.runs == 2


def test_the_settings_of_a_sweep_share_its_run_time_so_the_artifacts_add_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ticks = itertools.count(0, 10)
    monkeypatch.setattr(dictation_replay.time, "monotonic", lambda: float(next(ticks)))
    variants = [Variant("a", ()), Variant("b", ()), Variant("c", ())]
    done = sweep(monkeypatch, tmp_path, FakeEngine(), variants, repeat=1)
    assert [replay.run_seconds for replay in done.values()] == [10 / 3] * 3
    assert done["a"].metadata["sweep"]["run_s"] == 10.0
    alone = sweep(monkeypatch, tmp_path / "alone", FakeEngine(), [], repeat=1)
    assert alone[None].run_seconds == 10.0


def test_a_run_without_variants_is_one_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = FakeEngine()
    done = sweep(monkeypatch, tmp_path, engine, [])
    assert list(done) == [None]
    assert done[None].metadata["bench_args"] == ["--shared"]
    assert "variant" not in done[None].metadata
    assert done[None].determinism["identical"] is True
    assert (tmp_path / "runs" / "sweep" / "timeline").is_dir()


def test_the_engine_is_cleaned_up_when_a_sweep_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = FakeEngine(fail=True)
    with pytest.raises(RuntimeError, match="engine died"):
        sweep(monkeypatch, tmp_path, engine, [Variant("a", ())])
    assert engine.cleaned == 1


def test_a_sweep_is_scored_and_labelled_per_variant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(dictation_replay, "build_engine", lambda *args, **kwargs: engine)
    scored = dictation_replay.run_engine(
        OPPI,
        label="veto",
        root=tmp_path,
        rows=manifest_rows(2),
        binary=Path("yuwp-asr"),
        oppi_ref="main",
        repeat=1,
        realtime=False,
        load_before={},
        bench_args=["--shared"],
        variants=[Variant("w08", ("--veto", "0.8")), Variant("w09", ("--veto", "0.9"))],
    )
    assert list(scored) == ["w08", "w09"]
    for name, (summary, records) in scored.items():
        assert summary["label"] == f"veto-{name}"
        assert summary["engine"] == "oppi-cohere"
        assert len(records) == 2
        assert summary["params"]["clips"] == 2
        assert summary["params"]["remote"] is None
        assert (tmp_path / "runs" / f"veto-{name}" / "engines" / "oppi-cohere" / "clips.jsonl").exists()
    assert scored["w09"][0]["metadata"]["bench_args"] == ["--shared", "--veto", "0.9"]


def test_the_recorded_remote_is_the_one_the_run_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class RemoteEngine(FakeEngine):
        def prepare(self) -> dict[str, Any]:
            return {**super().prepare(), "remote": {"host": "mac-mini", "shards": 1}}

    monkeypatch.setattr(dictation_replay, "build_engine", lambda *args, **kwargs: RemoteEngine())
    kwargs: dict[str, Any] = {
        "label": "r", "root": tmp_path, "rows": manifest_rows(1), "binary": Path("yuwp-asr"),
        "oppi_ref": "main", "repeat": 1, "realtime": False, "load_before": {},
    }
    used = dictation_replay.run_engine(OPPI, **kwargs, remote=DEFAULT_REMOTE, remote_optional=True)
    assert used[None][0]["params"]["remote"] == {"host": "mac-mini", "shards": 1}
    # A default remote that gave way left no `remote` in the engine's metadata, so none is recorded.
    monkeypatch.setattr(dictation_replay, "build_engine", lambda *args, **kwargs: FakeEngine())
    dropped = dictation_replay.run_engine(OPPI, **kwargs, remote=DEFAULT_REMOTE, remote_optional=True)
    assert dropped[None][0]["params"]["remote"] is None


class Selection:
    """What `run` handed to `run_engine` and `write_summary`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.engine_calls: list[dict[str, Any]] = []
        self.labels: list[str] = []
        rows = manifest_rows(1)
        monkeypatch.setattr(dictation_replay, "read_clips", lambda path: rows)
        monkeypatch.setattr(dictation_replay, "verify_clips", lambda selected, root: None)
        monkeypatch.setattr(dictation_replay, "host_load", lambda: {"gpu_processes": []})

        def run_engine(spec: EngineSpec, **kwargs: Any) -> dict[str | None, Any]:
            self.engine_calls.append({"engine": spec.key, **kwargs})
            names = [variant.name for variant in kwargs["variants"]] or [None]
            return {name: ({"sets": {}}, []) for name in names}

        monkeypatch.setattr(dictation_replay, "run_engine", run_engine)
        monkeypatch.setattr(
            dictation_replay, "write_summary", lambda label, engines_run, **kwargs: self.labels.append(label)
        )
        self.tmp_path = tmp_path

    def run(self, engines: list[str], **kwargs: Any) -> int:
        return dictation_replay.run(
            label="x", engines=engines, sets=None, binary=Path("yuwp-asr"), oppi_ref="main", repeat=1,
            realtime=False, root_arg=self.tmp_path, **kwargs,
        )


def test_the_default_remote_applies_to_oppi_cohere_runs_and_gives_way_for_other_engines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    selection = Selection(monkeypatch, tmp_path)
    selection.run(["oppi-cohere"], remote=DEFAULT_REMOTE, remote_optional=True)
    assert selection.engine_calls[-1]["remote"] == DEFAULT_REMOTE
    assert selection.engine_calls[-1]["remote_optional"] is True
    selection.run(["yuwp-stream:r2t2"], remote=DEFAULT_REMOTE, remote_optional=True)
    assert selection.engine_calls[-1]["remote"] is None
    selection.run(["oppi-cohere", "yuwp-stream:r2t2"], remote=DEFAULT_REMOTE, remote_optional=True)
    assert [call["remote"] for call in selection.engine_calls[-2:]] == [DEFAULT_REMOTE, None]


def test_the_default_remote_gives_way_to_a_setting_that_names_a_file_on_this_mac(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    selection = Selection(monkeypatch, tmp_path)
    selection.run(["oppi-cohere"], remote=DEFAULT_REMOTE, remote_optional=True, bench_args=["--silero-model", "/m"])
    assert selection.engine_calls[-1]["remote"] is None
    selection.run(
        ["oppi-cohere"], remote=DEFAULT_REMOTE, remote_optional=True,
        variants=[Variant("a", ()), Variant("b", ("--silero-probs", "/p.jsonl"))],
    )
    assert selection.engine_calls[-1]["remote"] is None
    # A host the caller named keeps the run, and the failure is theirs to see.
    selection.run(["oppi-cohere"], remote=DEFAULT_REMOTE, remote_optional=False, bench_args=["--silero-model", "/m"])
    assert selection.engine_calls[-1]["remote"] == DEFAULT_REMOTE
    # Settings that name no file leave the default lane alone.
    selection.run(["oppi-cohere"], remote=DEFAULT_REMOTE, remote_optional=True, bench_args=["--pause-pass", "on"])
    assert selection.engine_calls[-1]["remote"] == DEFAULT_REMOTE


def test_a_named_remote_is_refused_for_other_engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    selection = Selection(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="oppi-cohere engine only"):
        selection.run(["yuwp-stream:r2t2"], remote=DEFAULT_REMOTE, remote_optional=False)
    assert selection.engine_calls == []


def test_a_sweep_writes_one_label_per_variant_and_only_for_oppi_cohere(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    selection = Selection(monkeypatch, tmp_path)
    variants = [Variant("a", ("--x", "1")), Variant("b", ())]
    assert selection.run(["oppi-cohere"], variants=variants) == 0
    assert selection.labels == ["x-a", "x-b"]
    with pytest.raises(SystemExit, match="oppi-cohere engine only"):
        selection.run(["yuwp-stream:r2t2"], variants=variants)


def test_fast_and_a_per_set_limit_are_two_ways_to_pick_a_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    selection = Selection(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="use one of them"):
        selection.run(["oppi-cohere"], fast=True, limit_per_set=3)
