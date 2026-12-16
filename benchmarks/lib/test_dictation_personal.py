"""Unit tests for the personal dictation lane: subset tags, take scoring, the aggregate-only guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmarks.lib.dictation_buildcache import build_key
from benchmarks.lib.dictation_metrics import Step
from benchmarks.lib.dictation_personal import (
    assert_aggregate_only,
    score_personal,
    subsets_of,
    summarize,
)

RATE = 16_000
SHA = "dcb83fce29fd1a2b3c4d5e6f708192a3b4c5d6e7"
TOOLCHAIN = "Xcode 27.0 Build version 27A266a; Apple metal version 32023.921"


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


def test_the_run_metadata_the_engine_now_records_passes_the_guard() -> None:
    # What `OppiCohereEngine.prepare` and a sweep put in the artifact's metadata: setting names,
    # a toolchain line and cache status are settings, not take content.
    metadata = {
        "engine": "oppi-cohere", "ref": "main", "sha": "dcb83fce29fd1a2b3c4d5e6f708192a3b4c5d6e7",
        "build_cache": "hit", "build_key": build_key(SHA, TOOLCHAIN),
        "toolchain": "Xcode 27.0 Build version 27A266a; Apple metal version 32023.921 (metalfe-32023.921.6)",
        "bench_args": ["--veto-step-ctc-window", "0.8"], "variant": "w08",
        "sweep": {"variants": ["off", "w08", "w09"], "run_s": 41.2},
    }
    assert_aggregate_only({"engines": {"oppi-cohere": {"metadata": metadata}}})


class SyntheticLane:
    """A personal directory of ten made-up takes, and a replay that returns a fixed text for each."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        from benchmarks.lib import dictation_personal
        from benchmarks.lib.dictation_engines import sha256_file
        from benchmarks.lib.dictation_replay import Replay

        self.root = tmp_path / "root"
        self.runs = tmp_path / "runs"
        personal = self.root / "personal"
        (personal / "audio").mkdir(parents=True)
        rows = []
        for index in range(10):
            clip = f"take-{index:02d}"
            audio = personal / "audio" / f"{clip}.wav"
            audio.write_bytes(b"RIFF" + bytes([index]) * 40)
            rows.append({
                "clip": clip, "set": "personal", "language": "zh" if index % 4 == 0 else "en",
                "month": "2026-11", "kind": "dictation", "audio": f"audio/{clip}.wav",
                "audio_sha256": sha256_file(audio), "samples": 7 * RATE, "duration_s": 7.0 + index,
                "regions": [[int(0.5 * RATE), 2 * RATE], [4 * RATE, 5 * RATE]], "speech_dbfs": -30.0,
                "floor_dbfs": -60.0, "subsets": ["has_pause"] if index % 2 else [], "topup": False,
                "reference": "a private sentence",
            })
        (personal / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.replayed: list[list[str]] = []

        def replay_sweep(spec, *, label, root, engine_dirs, variants, clips, **kwargs):
            self.replayed.append([clip["clip"] for clip in clips])
            done = {}
            for name, directory in engine_dirs.items():
                directory.mkdir(parents=True)
                results = {
                    clip["clip"]: ([step(0, 7.0, committed="a private sentence")],
                                   {"live_text": "a private sentence", "final_text": "a private sentence"})
                    for clip in clips
                }
                metadata = {
                    "engine": "oppi-cohere", "build_cache": "hit", "build_key": build_key(SHA, TOOLCHAIN),
                    "toolchain": "Xcode 27.0 Build version 27A266a", "bench_args": [],
                    **({"variant": name, "sweep": {"variants": [v.name for v in variants], "run_s": 1.0}}
                       if name else {}),
                }
                done[name] = Replay(metadata=metadata, results=results, hosts={}, run_seconds=1.0,
                                    determinism={"repeat": 1, "clips": [], "identical": None})
            return done

        monkeypatch.setattr(dictation_personal, "replay_sweep", replay_sweep)
        monkeypatch.setattr(dictation_personal, "RUNS_DIR", self.runs)
        monkeypatch.setattr(dictation_personal, "REPO_ROOT", tmp_path)
        self.run = dictation_personal.run

    def go(self, label: str = "personal-t", **kwargs: object) -> int:
        return self.run(label=label, engines=["oppi-cohere"], binary=Path("yuwp-asr"), oppi_ref="main", repeat=1,
                        root_arg=self.root, bench_args=None, jobs=1, remote=None, **kwargs)


def test_a_personal_sweep_writes_an_aggregate_only_artifact_per_variant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from benchmarks.lib.dictation_engines import Variant

    lane = SyntheticLane(monkeypatch, tmp_path)
    assert lane.go(variants=[Variant("off", ("--pause-pass", "off")), Variant("on", ("--pause-pass", "on"))]) == 0
    assert lane.replayed == [[f"take-{index:02d}" for index in range(10)]]
    assert sorted(path.name for path in lane.runs.glob("*.json")) == ["personal-t-off.json", "personal-t-on.json"]
    for name in ("off", "on"):
        text = (lane.runs / f"personal-t-{name}.json").read_text()
        artifact = json.loads(text)
        assert artifact["label"] == f"personal-t-{name}"
        assert artifact["kind"] == "personal"
        assert artifact["engines"]["oppi-cohere"]["metadata"]["variant"] == name
        assert artifact["engines"]["oppi-cohere"]["groups"]["all"]["clips"] == 10
        assert "private sentence" not in text
        assert "take-0" not in text


def test_a_personal_fast_run_takes_a_fifth_and_will_not_overwrite_a_full_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lane = SyntheticLane(monkeypatch, tmp_path)
    assert lane.go(label="personal-fast", fast=True) == 0
    assert len(lane.replayed[0]) == 2
    artifact = json.loads((lane.runs / "personal-fast.json").read_text())
    assert artifact["inputs"]["fast"] is True
    assert artifact["inputs"]["clip_count"] == 2
    assert lane.go(label="personal-full") == 0
    with pytest.raises(SystemExit, match="would overwrite the full-run artifact personal-full.json"):
        lane.go(label="personal-full", fast=True)
    with pytest.raises(SystemExit, match="use one of them"):
        lane.go(label="personal-both", fast=True, limit=3)


def run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    from benchmarks.lib import dictation

    monkeypatch.setattr(sys, "argv", ["benchmarks/dictation", *argv])
    dictation.main()


def test_the_command_line_refuses_a_remote_for_personal_takes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = ("run", "--personal", "--label", "personal-x", "--engine", "oppi-cohere", "--oppi-ref", "main",
            "--root", str(tmp_path))
    for remote in ("mac-mini", "mac-mini:2", "none"):
        with pytest.raises(SystemExit, match="personal recordings stay on this Mac"):
            run_cli(monkeypatch, *base, "--remote", remote)


def test_the_kit_ref_and_its_old_oppi_ref_name_are_both_accepted() -> None:
    from benchmarks.lib import dictation

    for flag in ("--kit-ref", "--oppi-ref"):
        args = dictation.parse_args(["run", flag, "v0.1.1"])
        assert args.oppi_ref == "v0.1.1"


def test_the_mac_mini_default_never_reaches_the_personal_lane(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from benchmarks.lib import dictation_personal, dictation_replay
    from benchmarks.lib.dictation_lanes import DEFAULT_REMOTE

    personal: dict[str, object] = {}
    public: dict[str, object] = {}
    monkeypatch.setattr(dictation_personal, "run", lambda **kwargs: personal.update(kwargs) or 0)
    monkeypatch.setattr(dictation_replay, "run", lambda **kwargs: public.update(kwargs) or 0)
    flags = ("--label", "x", "--engine", "oppi-cohere", "--oppi-ref", "main")
    run_cli(monkeypatch, "run", "--personal", *flags)
    assert personal["remote"] is None
    run_cli(monkeypatch, "run", *flags)
    assert (public["remote"], public["remote_optional"]) == (DEFAULT_REMOTE, True)
    run_cli(monkeypatch, "run", *flags, "--remote", "none")
    assert (public["remote"], public["remote_optional"]) == (None, False)
    run_cli(monkeypatch, "run", *flags, "--remote", "studio-2:2")
    assert public["remote"].host == "studio-2"  # type: ignore[attr-defined]
    assert public["remote_optional"] is False
