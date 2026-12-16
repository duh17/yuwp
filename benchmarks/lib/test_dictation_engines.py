"""Unit tests for the oppi-cohere adapter's sweep, lane and remote handling (no GPU, no ssh, no build)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from benchmarks.lib import dictation_engines
from benchmarks.lib.dictation_engines import (
    OppiCohereEngine,
    Variant,
    parse_variant,
    parse_variants,
    read_cohere_summaries,
)
from benchmarks.lib.dictation_lanes import Remote, RemoteUnavailable

# Stands in for dictation-replay: reads the same command line, writes the step files and summary
# rows a real one would, one pass per `--variant` (or one plain pass), and records the setting
# flags each pass was given.
FAKE_COHERE_BENCH = """#!{python}
import json, os, sys

args = sys.argv[1:]
manifest, out = args[2], args[args.index("--out-dir") + 1]
rows = [json.loads(line) for line in open(manifest)]
passes, shared, current = [], [], None
index = 3
while index < len(args):
    flag = args[index]
    if flag in ("--out-dir", "--metallib", "--mode", "--preferred", "--chunk-ms"):
        index += 2
        continue
    if flag == "--variant":
        current = [args[index + 1], []]
        passes.append(current)
        index += 2
        continue
    (current[1] if current else shared).append(flag)
    index += 1
if not passes:
    passes = [[None, []]]
for name, own in passes:
    directory = out if name is None else os.path.join(out, name)
    os.makedirs(directory, exist_ok=True)
    for row in rows:
        step = {{"type": "step", "id": row["id"], "step": 0, "audio_end_sample": 1600,
                 "decoded": True, "committed_text": "", "active_text": "x", "step_ms": 1.0}}
        with open(os.path.join(directory, row["id"] + ".jsonl"), "w") as handle:
            handle.write(json.dumps(step) + "\\n")
        summary = {{"type": "summary", "id": row["id"], "live_text": str(name) + ":" + row["id"],
                    "final_text": "f", "final_proc_s": 0.01, "flags": shared + own}}
        if name is not None:
            summary["variant"] = name
        print(json.dumps(summary), flush=True)
"""


def engine(tmp_path: Path, **fields: Any) -> OppiCohereEngine:
    defaults: dict[str, Any] = {
        "scratch": tmp_path / "scratch",
        "oppi_ref": "main",
        "live_root": tmp_path,
        "label": "sweep",
        "supports_preferred": True,
        "supports_chunk_ms": True,
        "supports_evidence": True,
        "supports_variants": True,
    }
    return OppiCohereEngine(**(defaults | fields))


def with_fake_cohere_bench(engine_: OppiCohereEngine, tmp_path: Path) -> OppiCohereEngine:
    binary = tmp_path / "dictation-replay"
    binary.write_text(FAKE_COHERE_BENCH.format(python=sys.executable))
    binary.chmod(0o755)
    (tmp_path / "model").mkdir(exist_ok=True)
    engine_.binary = binary
    engine_.model_dir = tmp_path / "model"
    return engine_


def test_a_recorded_binary_path_never_names_a_private_folder(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    build = repo / ".build" / "yuwp-asr"
    elsewhere = tmp_path / "private" / "worktree" / "yuwp-asr"
    assert dictation_engines.recorded_binary_path(build, repo) == ".build/yuwp-asr"
    assert dictation_engines.recorded_binary_path(elsewhere, repo) == "yuwp-asr"
    app = Path("/Applications/Yuwp.app/Contents/MacOS/yuwp-asr")
    assert dictation_engines.recorded_binary_path(app, repo) == str(app)


def clips(count: int) -> list[dict[str, Any]]:
    return [{"clip": f"clip-{index}", "audio_path": Path(f"/audio/clip-{index}.wav")} for index in range(count)]


def test_a_variant_is_a_name_and_its_flags() -> None:
    assert parse_variant("w08=--veto-step-ctc-window 0.8") == Variant("w08", ("--veto-step-ctc-window", "0.8"))
    assert parse_variant("base=") == Variant("base", ())
    quoted = parse_variant("probe=--silero-model '/models/with space/silero.mlmodelc'")
    assert quoted.args == ("--silero-model", "/models/with space/silero.mlmodelc")


@pytest.mark.parametrize(
    "value",
    ["no-flags", "bad name=--evidence", "=--evidence", "a/b=--evidence", "..=--evidence", ".=--evidence", "-x=--evidence"],
)
def test_a_variant_name_must_be_a_label_and_directory_name(value: str) -> None:
    with pytest.raises(ValueError, match="NAME=FLAGS"):
        parse_variant(value)


def test_settings_that_name_files_on_this_mac_are_recognised() -> None:
    from benchmarks.lib.dictation_engines import names_local_files

    assert not names_local_files([], [])
    assert not names_local_files(["--pause-pass", "on"], [Variant("a", ("--veto-step-ctc-window", "0.8"))])
    assert names_local_files(["--silero-model", "/Users/me/silero.mlmodelc"], [])
    assert names_local_files([], [Variant("a", ()), Variant("b", ("--silero-probs", "/tmp/probs.jsonl"))])


def test_variant_names_are_distinct() -> None:
    assert [variant.name for variant in parse_variants(["a=", "b=--evidence"])] == ["a", "b"]
    assert parse_variants(None) == []
    with pytest.raises(ValueError, match="distinct"):
        parse_variants(["a=", "a=--evidence"])


def test_variants_follow_the_shared_flags_and_precede_the_output_directory(tmp_path: Path) -> None:
    sweep = engine(tmp_path, bench_args=["--pause-pass", "on"])
    command = sweep._live_command(
        binary="bench", model="model", manifest="manifest", out_dir="out",
        variants=[Variant("a", ("--veto-step-ctc-window", "0.8")), Variant("b", ())],
    )
    first = command.index("--variant")
    assert command[:first] == [
        "bench", "live", "model", "manifest", "--mode", "clean", "--preferred", "en,zh,ja",
        "--chunk-ms", "100", "--evidence", "--pause-pass", "on",
    ]
    assert command[first:] == [
        "--variant", "a", "--veto-step-ctc-window", "0.8", "--variant", "b",
        "--out-dir", "out",
    ]


def test_summaries_are_read_for_one_variant_at_a_time(tmp_path: Path) -> None:
    rows = [
        {"type": "summary", "id": "c1", "variant": "a", "live_text": "A"},
        {"type": "summary", "id": "c1", "variant": "b", "live_text": "B"},
        {"type": "summary", "id": "c2", "live_text": "plain"},
        {"type": "step", "id": "c1", "variant": "a"},
    ]
    log = tmp_path / "run.log"
    log.write_text("a progress line\n" + "\n".join(json.dumps(row) for row in rows) + "\n")
    assert read_cohere_summaries(log, "a")["c1"]["live_text"] == "A"
    assert read_cohere_summaries(log, "b")["c1"]["live_text"] == "B"
    assert list(read_cohere_summaries(log)) == ["c2"]


def test_a_sweep_runs_every_clip_once_per_variant_across_lanes(tmp_path: Path) -> None:
    sweep = with_fake_cohere_bench(engine(tmp_path, bench_args=["--pause-pass", "on"]), tmp_path)
    variants = [Variant("off", ("--veto-step-ctc-window", "off")), Variant("w08", ("--veto-step-ctc-window", "0.8"))]
    results = sweep.run_variants(
        clips(5), manifest_path=tmp_path / "manifest.jsonl", jobs=2, variants=variants
    )
    assert list(results) == ["off", "w08"]
    for variant in variants:
        per_clip = results[variant.name]
        assert sorted(per_clip) == [f"clip-{index}" for index in range(5)]
        for clip, (steps, meta) in per_clip.items():
            assert len(steps) == 1
            # Each variant's result comes from its own pass.
            assert meta["live_text"] == f"{variant.name}:{clip}"
    # Each pass ran with the shared flags and its own, and nothing of another variant's.
    logs = sorted(tmp_path.glob("scratch/live-*.stdout.log"))
    assert len(logs) == 2
    shared = ["--evidence", "--pause-pass", "on"]
    for log in logs:
        for variant in variants:
            rows = read_cohere_summaries(log, variant.name)
            assert rows
            assert {tuple(row["flags"]) for row in rows.values()} == {(*shared, *variant.args)}


def test_a_run_without_variants_is_unchanged(tmp_path: Path) -> None:
    solo = with_fake_cohere_bench(engine(tmp_path), tmp_path)
    results = solo.run(clips(3), manifest_path=tmp_path / "manifest.jsonl", jobs=1)
    assert sorted(results) == ["clip-0", "clip-1", "clip-2"]
    assert results["clip-1"][1]["live_text"] == "None:clip-1"
    assert (tmp_path / "scratch" / "live" / "clip-0.jsonl").exists()


def test_an_older_ref_gets_one_process_per_variant_on_the_same_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def fake_run(self: OppiCohereEngine, clips_: Any, *, manifest_path: Path, jobs: int,
                 variants: Any = (), extra_args: Any = ()) -> dict[str | None, dict[str, Any]]:
        calls.append((tuple(variant.name for variant in variants), tuple(extra_args)))
        return {variant.name: {"c": ([], {})} for variant in variants} or {None: {"c": ([], {})}}

    monkeypatch.setattr(OppiCohereEngine, "_run", fake_run)
    variants = [Variant("a", ("--x", "1")), Variant("b", ())]
    old = engine(tmp_path, supports_variants=False)
    assert list(old.run_variants(clips(1), manifest_path=tmp_path / "m.jsonl", variants=variants)) == ["a", "b"]
    assert calls == [((), ("--x", "1")), ((), ())]
    calls.clear()
    new = engine(tmp_path, supports_variants=True)
    assert list(new.run_variants(clips(1), manifest_path=tmp_path / "m.jsonl", variants=variants)) == ["a", "b"]
    assert calls == [(("a", "b"), ())]


def test_a_default_remote_that_cannot_take_the_run_gives_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def too_old(self: OppiCohereEngine) -> dict[str, Any]:
        raise RemoteUnavailable("dictation-replay needs macOS 26.0 but mac-mini runs 15.4")

    monkeypatch.setattr(OppiCohereEngine, "_prepare_remote", too_old)
    optional = engine(tmp_path, remote=Remote("mac-mini"), remote_optional=True)
    optional._attach_remote()
    assert optional.remote is None
    assert "remote" not in optional.metadata

    named = engine(tmp_path, remote=Remote("mac-mini"))
    with pytest.raises(SystemExit, match="needs macOS 26.0"):
        named._attach_remote()
    assert named.remote == Remote("mac-mini")


def test_a_failed_copy_to_a_named_remote_fails_the_run_but_not_a_default_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(self: OppiCohereEngine) -> dict[str, Any]:
        raise subprocess.CalledProcessError(255, ["rsync"])

    monkeypatch.setattr(OppiCohereEngine, "_prepare_remote", broken)
    optional = engine(tmp_path, remote=Remote("mac-mini"), remote_optional=True)
    optional._attach_remote()
    assert optional.remote is None
    with pytest.raises(subprocess.CalledProcessError):
        engine(tmp_path, remote=Remote("mac-mini"))._attach_remote()


def test_only_a_default_remote_is_dropped_when_ssh_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    probed: list[str] = []

    def unreachable(host: str) -> bool:
        probed.append(host)
        return False

    monkeypatch.setattr(dictation_engines, "remote_reachable", unreachable)
    optional = engine(tmp_path, remote=Remote("mac-mini"), remote_optional=True)
    optional._drop_unreachable_remote()
    assert optional.remote is None
    named = engine(tmp_path, remote=Remote("studio-2"))
    named._drop_unreachable_remote()
    assert named.remote == Remote("studio-2")
    assert probed == ["mac-mini"]


SWIFT_WITH_VARIANTS = 'flags "--preferred" "--evidence" "--chunk-ms" "--variant"; let final_text: String'
SWIFT_BEFORE_VARIANTS = 'flags "--preferred" "--evidence" "--chunk-ms"; let final_text: String'


class BuildEnvironment:
    """Stands in for git, tar, swift build and `dictation-replay convert`, and records what ran."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.sha = "a" * 40
        self.toolchain = "Apple Swift version 6.4; Xcode 27.0 Build version 27A266a"
        self.oppi_toolchain = "Xcode 27.0 Build version 27A266a; Apple metal version 32023.921"
        self.source = SWIFT_WITH_VARIANTS
        self.commands: list[list[str]] = []
        self.builds = 0
        self.oppi_builds = 0
        self.kit_has_ref = True
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        environment = self

        class FakeArchive:
            stdout = object()
            returncode = 0

            def __init__(self, command: list[str], **kwargs: Any) -> None:
                environment.commands.append(command)

            def wait(self) -> int:
                return 0

        monkeypatch.setattr(subprocess, "run", self.run)
        monkeypatch.setattr(subprocess, "Popen", FakeArchive)
        monkeypatch.setattr(dictation_engines.dictation_buildcache, "toolchain", lambda: self.toolchain)
        monkeypatch.setattr(
            dictation_engines.dictation_buildcache, "oppi_toolchain", lambda: self.oppi_toolchain
        )
        monkeypatch.setattr(dictation_engines, "hf_snapshot", lambda repo: snapshot)

    def count(self, program: str, word: str = "") -> int:
        return sum(
            1 for command in self.commands if Path(command[0]).name == program and (not word or word in command)
        )

    def run(self, command: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        program = Path(command[0]).name
        if program == "git" and "rev-parse" in command:
            repo = Path(command[command.index("-C") + 1])
            if repo.name == "yuwp-kit" and not self.kit_has_ref:
                return subprocess.CompletedProcess(command, 128, stdout="", stderr="not found")
            return subprocess.CompletedProcess(command, 0, stdout=self.sha + "\n", stderr="")
        if program == "tar":
            export_dir = Path(command[command.index("-C") + 1])
            if self.kit_has_ref:
                replay = export_dir / "Sources" / "dictation-replay"
                replay.mkdir(parents=True)
                (export_dir / "Package.swift").write_text("// swift-tools-version: 6.0\n")
                (replay / "main.swift").write_text(self.source)
            else:
                apple = export_dir / "clients" / "apple"
                (apple / "CohereBench").mkdir(parents=True)
                (apple / "project.yml").write_text("name: Oppi\n")
                (apple / "CohereBench" / "main.swift").write_text(self.source)
        elif program == "swift":
            export_dir = Path(kwargs["cwd"])
            bin_path = export_dir / ".build" / "release"
            if "--show-bin-path" in command:
                return subprocess.CompletedProcess(command, 0, stdout=str(bin_path) + "\n", stderr="")
            assert command == ["swift", "build", "-c", "release"]
            self.builds += 1
            bin_path.mkdir(parents=True, exist_ok=True)
            (bin_path / "dictation-replay").write_bytes(
                b"binary " + self.sha.encode() + self.toolchain.encode()
            )
            bundle = bin_path / "YuwpKit_CohereKit.bundle" / "Contents" / "Resources" / "Metal"
            bundle.mkdir(parents=True)
            (bundle / "Cohere-macosx.metallib").write_bytes(b"metallib")
        elif program == "bash" and command[1] == "scripts/generate-project.sh":
            pass
        elif program == "xcodebuild":
            self.oppi_builds += 1
            products = (
                Path(command[command.index("-derivedDataPath") + 1])
                / "Build" / "Products" / "Release"
            )
            products.mkdir(parents=True)
            (products / "CohereBench").write_bytes(
                b"binary " + self.sha.encode() + self.oppi_toolchain.encode()
            )
            (products / "Cohere.metallib").write_bytes(b"metallib")
            bundle = products / "CohereKit_CohereKit.bundle" / "Contents"
            bundle.mkdir(parents=True)
            (bundle / "silero.mlmodelc").write_bytes(b"silero")
        elif program in {"dictation-replay", "CohereBench"} and command[1] == "convert":
            Path(command[3]).mkdir(parents=True)
            (Path(command[3]) / "config.json").write_text("{}")
        else:
            raise AssertionError(f"unexpected command {command}")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def prepared(tmp_path: Path, label: str) -> OppiCohereEngine:
    # The scratch directory of a run does not exist before `prepare`.
    cohere = engine(tmp_path, scratch=tmp_path / "work" / f"oppi-cohere-{label}", label=label, supports_variants=False)
    cohere.prepare()
    return cohere


def test_a_second_run_at_the_same_commit_builds_nothing_and_a_changed_input_builds_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = BuildEnvironment(monkeypatch, tmp_path)
    first = prepared(tmp_path, "one")
    assert (env.builds, env.count("git", "archive")) == (1, 1)
    assert first.metadata["build_cache"] == "miss"
    assert first.supports_variants and first.supports_preferred
    assert [bundle.name for bundle in first.resource_bundles] == ["YuwpKit_CohereKit.bundle"]
    assert (first.resource_bundles[0] / "Contents" / "Resources" / "Metal" /
            "Cohere-macosx.metallib").exists()

    second = prepared(tmp_path, "two")
    assert (env.builds, env.count("git", "archive")) == (1, 1)
    assert second.metadata["build_cache"] == "hit"
    assert second.metadata["build_key"] == first.metadata["build_key"]
    assert (second.metadata["build_s"], second.metadata["export_s"]) == (0.0, 0.0)
    assert second.binary == first.binary
    assert second.binary is not None and second.binary.exists()
    # What the kit's dictation-replay accepts comes from the entry, not from a fresh export.
    assert second.supports_variants and second.supports_evidence and second.supports_chunk_ms
    # The packed model is converted for every run; only the build is shared.
    assert env.count("dictation-replay", "convert") == 2

    env.sha = "b" * 40
    assert prepared(tmp_path, "three").metadata["build_cache"] == "miss"
    assert env.builds == 2
    env.sha = "a" * 40
    assert prepared(tmp_path, "four").metadata["build_cache"] == "hit"
    assert env.builds == 2

    env.toolchain = "Apple Swift version 6.4.1; Xcode 27.1 Build version 27B100"
    assert prepared(tmp_path, "five").metadata["build_cache"] == "miss"
    assert env.builds == 3


def test_a_damaged_cached_build_is_rebuilt_and_an_older_ref_is_remembered_as_older(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = BuildEnvironment(monkeypatch, tmp_path)
    env.source = SWIFT_BEFORE_VARIANTS
    old = prepared(tmp_path, "old")
    assert not old.supports_variants
    assert prepared(tmp_path, "older-again").supports_variants is False
    assert old.binary is not None
    old.binary.write_bytes(b"cut short")
    rebuilt = prepared(tmp_path, "repaired")
    assert rebuilt.metadata["build_cache"] == "miss"
    assert env.builds == 2


def test_an_old_oppi_ref_still_builds_its_coherebench_and_metallib(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = BuildEnvironment(monkeypatch, tmp_path)
    env.kit_has_ref = False
    env.sha = "c" * 40
    old = prepared(tmp_path, "old-oppi")
    assert old.metadata["build_cache"] == "miss"
    assert old.binary is not None and old.binary.name == "CohereBench"
    assert old.metallib is not None and old.metallib.name == "Cohere.metallib"
    assert (env.builds, env.oppi_builds, env.count("git", "archive")) == (0, 1, 1)
    assert [bundle.name for bundle in old.resource_bundles] == ["CohereKit_CohereKit.bundle"]
    command = old._live_command(
        binary=old.binary, model="model", manifest="manifest", out_dir="out", metallib=old.metallib
    )
    assert command[-2:] == ["--metallib", str(old.metallib)]
    again = prepared(tmp_path, "old-oppi-again")
    assert again.metadata["build_cache"] == "hit"
    assert again.metadata["build_key"] == old.metadata["build_key"]
    assert (env.builds, env.oppi_builds) == (0, 1)
