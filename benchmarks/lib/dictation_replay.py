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
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import dictation_silero
from .dictation_fast import fast_subset
from .dictation_engines import (
    EngineSpec,
    OppiCohereEngine,
    YuwpStreamEngine,
    eprint,
    host_load,
    parse_engine,
    sha256_file,
)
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
        audio_samples=int(round(row["duration_s"] * 16000)),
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
    """Replace the home directory in recorded paths with `~` (no private paths in commits)."""
    home = str(Path.home())
    if isinstance(value, str):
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
        )
        if silero_probs is not None:
            engine.silero_probs = dictation_silero.load_probs(silero_probs)
            engine.silero_path = silero_probs
        engine.bench_args = list(bench_args)
        return engine
    return YuwpStreamEngine(spec=spec, binary=binary, scratch=work / spec.key, realtime=realtime)


@dataclass
class Replay:
    """One engine's pass over the clips: per-clip steps and engine meta, and the rerun check."""

    metadata: dict[str, Any]
    results: dict[str, tuple[list[Step], dict[str, Any]]]
    hosts: dict[str, str]
    run_seconds: float
    determinism: dict[str, Any]


def replay(
    spec: EngineSpec,
    *,
    label: str,
    root: Path,
    engine_dir: Path,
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
    work_root: Path | None = None,
) -> Replay:
    """Run the clips (`{clip, audio_path, row}`) through one engine and write their timelines.

    `repeat > 1` re-runs `determinism_clips` and compares their step timelines exactly.
    """
    if engine_dir.exists():
        shutil.rmtree(engine_dir)
    timeline_dir = engine_dir / "timeline"
    timeline_dir.mkdir(parents=True)
    engine = build_engine(
        spec,
        root=root,
        binary=binary,
        oppi_ref=oppi_ref,
        realtime=realtime,
        label=label,
        remote=remote,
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
                f"starting with {missing[0]}; re-run `cohere-bench vad-probs` on the full manifest"
            )

    started = time.monotonic()
    try:
        metadata = engine.prepare()
        eprint(f"[dictation] {spec.key}: prepared in {time.monotonic() - started:.1f}s")
        run_started = time.monotonic()
        run_kwargs = {"manifest_path": engine_dir / "manifest.jsonl"}
        if isinstance(engine, OppiCohereEngine):
            run_kwargs["jobs"] = jobs
        results = engine.run(clips, **run_kwargs)
        run_seconds = time.monotonic() - run_started
        hosts = dict(getattr(engine, "clip_hosts", {}))
        for clip in clips:
            write_timeline(timeline_dir, clip["clip"], results[clip["clip"]][0])

        determinism: dict[str, Any] = {"repeat": repeat, "clips": [], "identical": None}
        if repeat > 1:
            repeat_kwargs = {"manifest_path": engine_dir / "manifest-repeat.jsonl"}
            if isinstance(engine, OppiCohereEngine):
                repeat_kwargs["jobs"] = jobs
            rerun = engine.run(list(determinism_clips), **repeat_kwargs)
            identical = True
            for clip in determinism_clips:
                same, difference = timelines_equal(results[clip["clip"]][0], rerun[clip["clip"]][0])
                identical = identical and same
                determinism["clips"].append(
                    {"clip": clip["clip"], "identical": same, "difference": difference}
                )
            determinism["identical"] = identical
        return Replay(
            metadata=metadata,
            results=results,
            hosts=hosts,
            run_seconds=run_seconds,
            determinism=determinism,
        )
    finally:
        engine.cleanup()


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
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    engine_dir = root / "runs" / label / "engines" / spec.key

    def as_clip(row: dict[str, Any]) -> dict[str, Any]:
        return {"clip": row["clip"], "audio_path": root / row["audio"], "row": row}

    clips = [as_clip(row) for row in rows]
    done = replay(
        spec,
        label=label,
        root=root,
        engine_dir=engine_dir,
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
    )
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
            "remote": (
                {"host": remote.host, "shards": remote.shards} if remote is not None else None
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
) -> int:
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
    if remote is not None:
        for spec_string in engines:
            spec = parse_engine(spec_string)
            if spec.kind != "oppi-cohere":
                raise SystemExit(f"--remote runs the oppi-cohere engine only, not {spec.key}")

    load_before = host_load()
    eprint(f"[dictation] other GPU work: {json.dumps(load_before['gpu_processes'])}")

    summary_path = RUNS_DIR / f"{label}.json"
    existing: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    engines_summary = dict(existing.get("engines", {}))
    for spec_string in engines:
        spec = parse_engine(spec_string)
        eprint(f"[dictation] {label}: running {spec.key} on {len(rows)} clips")
        engine_summary, _records = run_engine(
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
            jobs=max(1, jobs),
            remote=remote,
        )
        engines_summary[spec.key] = engine_summary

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
                f"[dictation] {key:24s} {set_name:22s} "
                f"live {summary_set['live_error_rate'] * 100:6.2f}% "
                f"final {summary_set['final_error_rate'] * 100:6.2f}% "
                f"({summary_set['metric']}) clips {summary_set['clips']}"
            )
    return 0
