"""`dictation run`: feed every prepared clip through the engine adapters and score it.

One run is one label (`--label`) with one or more engine configs. Each engine
writes, under the git-ignored `benchmarks/data/dictation-replay/runs/<label>/engines/<key>/`:

- `timeline/<clip>.jsonl`: the shared step timeline (one JSON object per step)
- `clips.jsonl`: per-clip live text at stop, final text, stop time and references

The committed artifact is `benchmarks/fixtures/dictation-replay/runs/<label>.json`:
run metadata (host load, engine settings, model conversion time, chunk size), the
per-set metric summaries and the determinism check. `--repeat 2` re-runs a few
clips and compares their step timelines exactly: audio positions, committed and
active text and the decoded/cap flags must match, because results are expressed
in audio time and must not depend on GPU speed.
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import dictation_silero
from .dictation_engines import (
    APPLE_KINDS,
    AppleSpeechEngine,
    EngineSpec,
    OppiCohereEngine,
    Variant,
    YuwpStreamEngine,
    eprint,
    host_load,
    names_local_files,
    parse_engine,
    sha256_file,
)
from .dictation_fast import fast_subset
from .dictation_lanes import Remote
from .dictation_metrics import (
    STEP_ROW_FIELDS,
    ClipResult,
    PauseSpan,
    RefUnit,
    Step,
    score_clip,
    summarize_engine,
    timelines_equal,
)
from .dictation_sets import (
    CLIPS_PATH,
    FIXTURES_DIR,
    PLAN_PATH,
    read_clips,
    resolve_root,
    verify_clips,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = REPO_ROOT / ".build" / "out" / "Products" / "Release" / "yuwp-asr"
RUNS_DIR = FIXTURES_DIR / "runs"
DETERMINISM_CLIPS = ("librispeech-50", "noise-only", "pause-36")


def clip_result(
    row: dict[str, Any], steps: Sequence[Step], meta: dict[str, Any], engine: str
) -> ClipResult:
    pause = None
    if row.get("pause"):
        span = row["pause"]
        pause = PauseSpan(
            a_start_sample=int(span["a_start_sample"]),
            a_end_sample=int(span["a_end_sample"]),
            pause_end_sample=int(span["pause_end_sample"]),
            b_end_sample=int(span["b_end_sample"]),
            a_reference=span["a_reference"],
            b_reference=span["b_reference"],
        )
    units = tuple(
        RefUnit(text=unit["text"], start=unit.get("start"), end=unit.get("end"))
        for unit in row.get("units", [])
    )
    return ClipResult(
        clip=row["clip"],
        set_name=row["set"],
        engine=engine,
        language=row.get("language"),
        steps=tuple(steps),
        live_text=meta.get("live_text") or "",
        final_text=meta.get("final_text") or "",
        reference=row.get("reference") or "",
        ref_units=units,
        onset_s=row.get("onset_s"),
        pause=pause,
        audio_samples=round(row["duration_s"] * 16000),
        stop_ms=float(meta.get("stop_ms") or 0.0),
    )


def write_timeline(directory: Path, clip: str, steps: Sequence[Step]) -> None:
    lines = [
        json.dumps(
            {
                "clip": clip,
                "type": "step",
                "step": step.step,
                "audio_end_sample": step.audio_end_sample,
                "audio_end_s": round(step.audio_end_s, 4),
                "committed_text": step.committed_text,
                "active_text": step.active_text,
                "decoded": step.decoded,
                "at_cap": step.at_cap,
                "forced": step.forced,
                "step_ms": round(step.step_ms, 3),
                # Per-step engine evidence (e.g. mean_logprob) passes through unchanged.
                **{key: value for key, value in step.extra.items() if key not in STEP_ROW_FIELDS},
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for step in steps
    ]
    (directory / f"{clip}.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))


def scrub_home(value: Any) -> Any:
    """Record paths inside the repo relative to it and the home directory as `~`."""
    home = str(Path.home())
    repo = str(REPO_ROOT)
    if isinstance(value, str):
        # The repo first: a checkout under the home directory must stay repo-relative.
        value = value.replace(repo + "/", "")
        if value == repo:
            value = "."
        return value.replace(home, "~")
    if isinstance(value, list):
        return [scrub_home(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub_home(item) for key, item in value.items()}
    return value


def determinism_subset(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """A few clips across the sets that exercise text, silence and pauses."""
    chosen: list[dict[str, Any]] = []
    for set_name in DETERMINISM_CLIPS:
        for row in rows:
            if row["set"] == set_name:
                chosen.append(row)
                break
    for row in rows:
        if len(chosen) >= 4:
            break
        if row not in chosen:
            chosen.append(row)
    return chosen[:4]


def build_engine(
    spec: EngineSpec,
    *,
    root: Path,
    binary: Path,
    oppi_ref: str | None,
    realtime: bool,
    label: str,
    remote: Remote | None = None,
    remote_optional: bool = False,
    silero_probs: Path | None = None,
    bench_args: Sequence[str] = (),
    scratch_name: str | None = None,
    work_root: Path | None = None,
) -> Any:
    work = work_root or root / "work"
    if spec.kind == "oppi-cohere":
        if not oppi_ref:
            raise SystemExit("--oppi-ref is required for the oppi-cohere engine")
        engine = OppiCohereEngine(
            scratch=work / (scratch_name or spec.key),
            oppi_ref=oppi_ref,
            live_root=root,
            label=label,
            remote=remote,
            remote_optional=remote_optional,
        )
        if silero_probs is not None:
            engine.silero_probs = dictation_silero.load_probs(silero_probs)
            engine.silero_path = silero_probs
        engine.bench_args = list(bench_args)
        return engine
    if spec.kind in APPLE_KINDS:
        return AppleSpeechEngine(spec=spec, scratch=work / (scratch_name or spec.key))
    return YuwpStreamEngine(spec=spec, binary=binary, scratch=work / spec.key, realtime=realtime)


@dataclass
class Replay:
    """One engine's pass over the clips: per-clip steps and engine meta, and the rerun check."""

    metadata: dict[str, Any]
    results: dict[str, tuple[list[Step], dict[str, Any]]]
    hosts: dict[str, str]
    run_seconds: float
    determinism: dict[str, Any]


def label_of(label: str, variant: str | None) -> str:
    """The run label a sweep's variant is scored and written under."""
    return label if variant is None else f"{label}-{variant}"


def replay_sweep(
    spec: EngineSpec,
    *,
    label: str,
    root: Path,
    engine_dirs: Mapping[str | None, Path],
    variants: Sequence[Variant] = (),
    clips: Sequence[dict[str, Any]],
    determinism_clips: Sequence[dict[str, Any]],
    binary: Path,
    oppi_ref: str | None,
    repeat: int,
    realtime: bool,
    silero_probs: Path | None = None,
    bench_args: Sequence[str] = (),
    jobs: int = 1,
    remote: Remote | None = None,
    remote_optional: bool = False,
    work_root: Path | None = None,
) -> dict[str | None, Replay]:
    """Run the clips (`{clip, audio_path, row}`) through one engine and write their timelines.

    Without `variants` that is one run, keyed None. With them the engine prepares once (one
    build, one model conversion, one copy to the other Mac) and runs every clip under each
    variant's settings; the result is one `Replay` per variant, each written to its own
    `engine_dirs` entry and carrying the settings it would have had as a run of its own.
    `repeat > 1` re-runs `determinism_clips` and compares their step timelines exactly.
    """
    for engine_dir in engine_dirs.values():
        if engine_dir.exists():
            shutil.rmtree(engine_dir)
        (engine_dir / "timeline").mkdir(parents=True)
    first_dir = next(iter(engine_dirs.values()))
    engine = build_engine(
        spec,
        root=root,
        binary=binary,
        oppi_ref=oppi_ref,
        realtime=realtime,
        label=label,
        remote=remote,
        remote_optional=remote_optional,
        silero_probs=silero_probs,
        bench_args=bench_args,
        # One scratch dir per label: concurrent runs never share a binary, model or output dir.
        scratch_name=f"{spec.key}-{label}",
        work_root=work_root,
    )
    if isinstance(engine, OppiCohereEngine) and engine.silero_probs is not None:
        missing = dictation_silero.missing_clips(engine.silero_probs, [clip["clip"] for clip in clips])
        if missing:
            raise SystemExit(
                f"{silero_probs} has no Silero probabilities for {len(missing)} clips, "
                f"starting with {missing[0]}; re-run `vad-bench vad-probs` on the full manifest"
            )

    started = time.monotonic()
    try:
        metadata = engine.prepare()
        eprint(f"[dictation] {spec.key}: prepared in {time.monotonic() - started:.1f}s")

        def execute(selected: Sequence[dict[str, Any]], manifest: str) -> dict[str | None, Any]:
            manifest_path = first_dir / manifest
            if variants:
                return engine.run_variants(selected, manifest_path=manifest_path, jobs=jobs, variants=variants)
            kwargs = {"jobs": jobs} if isinstance(engine, OppiCohereEngine | AppleSpeechEngine) else {}
            return {None: engine.run(selected, manifest_path=manifest_path, **kwargs)}

        run_started = time.monotonic()
        results = execute(clips, "manifest.jsonl")
        run_seconds = time.monotonic() - run_started
        hosts = dict(getattr(engine, "clip_hosts", {}))
        for name, per_clip in results.items():
            for clip in clips:
                write_timeline(engine_dirs[name] / "timeline", clip["clip"], per_clip[clip["clip"]][0])

        determinism: dict[str | None, dict[str, Any]] = {
            name: {"repeat": repeat, "clips": [], "identical": None} for name in results
        }
        if repeat > 1:
            rerun = execute(list(determinism_clips), "manifest-repeat.jsonl")
            for name, check in determinism.items():
                identical = True
                for clip in determinism_clips:
                    same, difference = timelines_equal(
                        results[name][clip["clip"]][0], rerun[name][clip["clip"]][0]
                    )
                    identical = identical and same
                    check["clips"].append(
                        {"clip": clip["clip"], "identical": same, "difference": difference}
                    )
                check["identical"] = identical
        return {
            name: Replay(
                metadata=variant_metadata(metadata, variants, name, bench_args, run_seconds),
                results=per_clip,
                hosts=hosts,
                # The settings of a sweep share one run: each is charged its share, so the
                # `run_seconds` of a sweep's artifacts add up to the time it took.
                run_seconds=run_seconds / len(results),
                determinism=determinism[name],
            )
            for name, per_clip in results.items()
        }
    finally:
        engine.cleanup()


def variant_metadata(
    metadata: dict[str, Any],
    variants: Sequence[Variant],
    name: str | None,
    bench_args: Sequence[str],
    run_seconds: float,
) -> dict[str, Any]:
    """One variant's metadata: the engine's, with the flags a run of that setting alone would carry."""
    if name is None:
        return metadata
    variant = next(variant for variant in variants if variant.name == name)
    return {
        **metadata,
        "bench_args": [*bench_args, *variant.args],
        "variant": name,
        "sweep": {"variants": [variant.name for variant in variants], "run_s": round(run_seconds, 1)},
    }


def run_engine(
    spec: EngineSpec,
    *,
    label: str,
    root: Path,
    rows: Sequence[dict[str, Any]],
    binary: Path,
    oppi_ref: str | None,
    repeat: int,
    realtime: bool,
    load_before: dict[str, Any],
    silero_probs: Path | None = None,
    bench_args: Sequence[str] = (),
    jobs: int = 1,
    remote: Remote | None = None,
    remote_optional: bool = False,
    variants: Sequence[Variant] = (),
) -> dict[str | None, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Replay and score the rows: variant name (None without variants) -> (engine summary, records).

    A sweep's variant is scored and written under the label `<label>-<name>`, as the run
    it would have been alone.
    """
    names = [variant.name for variant in variants] or [None]
    engine_dirs = {name: root / "runs" / label_of(label, name) / "engines" / spec.key for name in names}

    def as_clip(row: dict[str, Any]) -> dict[str, Any]:
        return {"clip": row["clip"], "audio_path": root / row["audio"], "row": row}

    clips = [as_clip(row) for row in rows]
    done = replay_sweep(
        spec,
        label=label,
        root=root,
        engine_dirs=engine_dirs,
        variants=variants,
        clips=clips,
        determinism_clips=[as_clip(row) for row in determinism_subset(rows)],
        binary=binary,
        oppi_ref=oppi_ref,
        repeat=repeat,
        realtime=realtime,
        silero_probs=silero_probs,
        bench_args=bench_args,
        jobs=jobs,
        remote=remote,
        remote_optional=remote_optional,
    )
    return {
        name: score_replay(
            spec,
            label=label_of(label, name),
            engine_dir=engine_dirs[name],
            clips=clips,
            done=done[name],
            repeat=repeat,
            realtime=realtime,
            load_before=load_before,
            jobs=jobs,
        )
        for name in names
    }


def score_replay(
    spec: EngineSpec,
    *,
    label: str,
    engine_dir: Path,
    clips: Sequence[dict[str, Any]],
    done: Replay,
    repeat: int,
    realtime: bool,
    load_before: dict[str, Any],
    jobs: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    clip_meta_lines: list[str] = []
    for clip in clips:
        steps, meta = done.results[clip["clip"]]
        row = clip["row"]
        host = done.hosts.get(clip["clip"], "local")
        result = clip_result(row, steps, meta, spec.key)
        record = score_clip(result)
        record["host"] = host
        records.append(record)
        clip_meta_lines.append(
            json.dumps(
                {
                    "clip": clip["clip"],
                    "set": row["set"],
                    "engine": spec.key,
                    "host": host,
                    "live_text": result.live_text,
                    "final_text": result.final_text,
                    "stop_ms": round(result.stop_ms, 1),
                    "steps": len(steps),
                    "reference": result.reference,
                    **{key: value for key, value in meta.items() if key != "raw_summary"},
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    (engine_dir / "clips.jsonl").write_text("\n".join(clip_meta_lines) + "\n")

    sets = summarize_engine(records)
    for summary in sets.values():
        for detail in summary.get("clips_detail", []):
            detail.pop("commit_latency_s", None)
    summary = {
        "schema_version": 1,
        "label": label,
        "engine": spec.key,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": done.metadata,
        "params": {
            "repeat": repeat,
            "realtime": realtime,
            "sets": sorted(sets),
            "clips": len(records),
            "reference_units": sum(value["reference_units"] for value in sets.values()),
            "run_seconds": round(done.run_seconds, 1),
            "jobs": jobs,
            # What the run used: a default remote that was not reachable is not recorded.
            "remote": (
                {"host": used["host"], "shards": used["shards"]}
                if (used := done.metadata.get("remote")) else None
            ),
        },
        "load": {"before": load_before, "after": host_load()},
        "determinism": done.determinism,
        "sets": sets,
    }
    return summary, records


def run(
    *,
    label: str,
    engines: Sequence[str],
    sets: list[str] | None,
    binary: Path,
    oppi_ref: str | None,
    repeat: int,
    realtime: bool,
    root_arg: Path | None,
    silero_probs: Path | None = None,
    bench_args: Sequence[str] | None = None,
    limit_per_set: int | None = None,
    fast: bool = False,
    jobs: int = 1,
    remote: Remote | None = None,
    remote_optional: bool = False,
    variants: Sequence[Variant] = (),
) -> int:
    """Replay the selected clips through each engine and write one run summary per label.

    `variants` sweep the oppi-cohere engine over the same clips in one engine process,
    each written as the run `<label>-<name>`. A `remote_optional` remote (the default one)
    is for the oppi-cohere engine only, and gives way to a local-only run when its Mac
    cannot take the run.
    """
    if fast and limit_per_set:
        raise SystemExit("--fast and --limit-per-set each pick a subset; use one of them")
    root = resolve_root(root_arg)
    rows = read_clips(CLIPS_PATH)
    if sets:
        rows = [row for row in rows if row["set"] in sets]
    if fast:
        rows = fast_subset(rows)
    elif limit_per_set and limit_per_set > 0:
        seen: dict[str, int] = {}
        limited: list[dict[str, Any]] = []
        for row in rows:
            count = seen.get(row["set"], 0)
            if count >= limit_per_set:
                continue
            seen[row["set"]] = count + 1
            limited.append(row)
        rows = limited
    if not rows:
        raise SystemExit("no clips selected; run `dictation prepare` first")
    verify_clips(rows, root)
    specs = [parse_engine(spec_string) for spec_string in engines]
    other = next((spec for spec in specs if spec.kind != "oppi-cohere"), None)
    if variants and other is not None:
        raise SystemExit(f"--variant sweeps the oppi-cohere engine only, not {other.key}")
    if remote is not None and other is not None and not remote_optional:
        raise SystemExit(f"--remote runs the oppi-cohere engine only, not {other.key}")
    if remote is not None and remote_optional and names_local_files(bench_args or (), variants):
        eprint(
            f"[dictation] not using {remote.host}: a setting names a file on this Mac "
            "(--silero-probs, --silero-model or --dictionary)"
        )
        remote = None

    load_before = host_load()
    eprint(f"[dictation] other GPU work: {json.dumps(load_before['gpu_processes'])}")

    engines_by_label: dict[str, dict[str, Any]] = {}
    for spec in specs:
        eprint(
            f"[dictation] {label}: running {spec.key} on {len(rows)} clips"
            + (f" under {len(variants)} settings" if variants else "")
        )
        scored = run_engine(
            spec,
            label=label,
            root=root,
            rows=rows,
            binary=binary,
            oppi_ref=oppi_ref,
            repeat=repeat,
            realtime=realtime,
            load_before=load_before,
            silero_probs=silero_probs,
            bench_args=bench_args or (),
            # `--jobs 0` keeps every lane on the remote; the other engines need one here.
            jobs=max(0 if remote is not None and spec.kind == "oppi-cohere" else 1, jobs),
            # The default remote is for oppi-cohere; the other engines run on this Mac.
            remote=remote if spec.kind == "oppi-cohere" else None,
            remote_optional=remote_optional,
            variants=variants,
        )
        for name, (engine_summary, _records) in scored.items():
            engines_by_label.setdefault(label_of(label, name), {})[spec.key] = engine_summary
    for run_label, engines_run in engines_by_label.items():
        write_summary(
            run_label, engines_run, rows=rows, silero_probs=silero_probs, fast=fast
        )
    return 0


def write_summary(
    label: str,
    engines_run: dict[str, Any],
    *,
    rows: Sequence[dict[str, Any]],
    silero_probs: Path | None,
    fast: bool,
) -> None:
    """Write the committed artifact of one label: its engines (the ones already there stay) and inputs."""
    summary_path = RUNS_DIR / f"{label}.json"
    existing: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    engines_summary = {**existing.get("engines", {}), **engines_run}
    summary = {
        "schema_version": 1,
        "label": label,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "inputs": {
            "plan": {"path": str(PLAN_PATH.relative_to(REPO_ROOT)), "sha256": sha256_file(PLAN_PATH)},
            "clips": {"path": str(CLIPS_PATH.relative_to(REPO_ROOT)), "sha256": sha256_file(CLIPS_PATH)},
            "clip_count": len(rows),
            "fast": fast,
            "sets": sorted({row["set"] for row in rows}),
            "silero_probs": (
                {
                    "path": str(silero_probs),
                    "sha256": sha256_file(silero_probs),
                    **dictation_silero.describe(dictation_silero.load_probs(silero_probs)),
                }
                if silero_probs is not None else None
            ),
        },
        "engines": engines_summary,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(scrub_home(summary), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    eprint(f"[dictation] wrote {summary_path}")
    for key, engine_summary in engines_summary.items():
        for set_name, summary_set in engine_summary["sets"].items():
            eprint(
                f"[dictation] {label} {key:24s} {set_name:22s} "
                f"live {summary_set['live_error_rate'] * 100:6.2f}% "
                f"final {summary_set['final_error_rate'] * 100:6.2f}% "
                f"({summary_set['metric']}) clips {summary_set['clips']}"
            )
