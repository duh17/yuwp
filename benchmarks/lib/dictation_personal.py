"""`dictation prepare|run|report --personal`: the owner's saved Yuwp recordings as a replay lane.

PRIVACY (same rules as `turn_personal`): the owner approved these recordings for
local evaluation only. Transcripts are read in memory and kept only in local-only
files under `<dictation data root>/personal/` (the manifest with its references,
CohereBench's output and the per-clip timelines and `clips.jsonl`); nothing here
prints or logs them, and the prepare and run commands refuse a personal directory
that git would track. The committed artifact
`fixtures/dictation-replay/runs/personal-<label>.json` holds aggregate metrics
only, and `assert_aggregate_only` rejects any per-clip row, any id list and any
string outside the run's settings before it is written. Personal clips run on
this Mac only (`--remote` is refused) and are never used for training.

Set: `turn_personal.scan()` candidates (3-60 s, nonempty and not a replayed
fixture), stratified by month x language (zh = the transcript contains a CJK
character) with `turn_personal.stratified`: up to ZH_PER_MONTH zh takes per
month, the rest of SAMPLE_N en, month-proportional. The original recording is
resampled to 16 kHz mono; no synthetic tail is added. When the draw has fewer
than MIN_SUBSET quiet or noisy takes, more candidates (seeded order) are analysed
and only takes in the short subset are added (`topup` in the manifest).

Labels: Yuwp's own Silero VAD (`vad-bench vad-probs`, 36 ms frames) through
`turn_personal.voiced_regions` (hysteresis 0.5/0.35, gaps under 300 ms merged,
edges refined to the voiced 10 ms window). Levels are dBFS: speech = RMS over
the voiced regions, floor = 10th percentile of the 10 ms frame levels.

Subsets (a take can be in several):
  * has_pause: at least one internal gap >= 300 ms between voiced regions;
  * quiet: speech level below QUIET_SPEECH_DBFS;
  * noisy: floor above NOISY_FLOOR_DBFS or speech-to-floor below NOISY_SNR_DB.

Reference: the sidecar transcript is the Yuwp server model's own output at
recording time, not a human transcript. Live and final are scored against it,
and live is also scored against Cohere's own final text (live -> final drift).

Metrics per take, summed or micro-averaged per group (all, en, zh, each subset,
each subset x language):
  * live / final error: WER for en, CER for zh (`transcript_metrics`), against
    the sidecar; groups mixing languages add word and character errors.
  * drift: live error with Cohere's final as the reference.
  * phantoms in silence: units displayed before the first voiced region
    (lead-in) and units newly displayed after the last voiced region + 0.3 s
    (tail); phantoms in pauses: `dictation_metrics.pause_phantom` per internal
    pause (`PauseSpan` from the voiced regions). A phantom is a displayed unit
    absent from the sidecar transcript (which has no per-pause split), so counts
    are approximate both ways: a real phantom that the sidecar happens to contain
    is missed, and a late correction spelled unlike the sidecar is counted.
    `silence_phantom_final` covers the tail only; `pause_s` is total pause time,
    not the narrower window `pause_phantom` scores.
  * stray script: `script_drift` (units in a script the sidecar never uses) and
    kana units in zh takes.
  * time to first word (first voiced region -> first step showing text, audio time)
    and stop -> final wall time, p50/p90.
"""

from __future__ import annotations

import json
import platform
import random
import re
import subprocess
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import turn_personal
from .dictation_engines import (
    EngineSpec,
    Variant,
    eprint,
    host_load,
    parse_engine,
    sha256_file,
)
from .dictation_fast import fast_subset
from .dictation_metrics import (
    SAMPLE_RATE,
    ClipResult,
    PauseSpan,
    Step,
    error_metric,
    is_runaway,
    normalize_units,
    pause_phantom,
    script_drift,
    script_of,
)
from .dictation_paths import REPO_ROOT, resolve_root
from .dictation_replay import RUNS_DIR, Replay, label_of, replay_sweep, scrub_home
from .dictation_sets import write_wav
from .transcript_metrics import ErrorRateAccumulator
from .turn_common import read_wav, resample

SEED = 20260
SAMPLE_N = 300
ZH_PER_MONTH = 14
MIN_SUBSET = 30
TOPUP_MAX_ANALYSED = 1500
QUIET_SPEECH_DBFS = -42.0
NOISY_FLOOR_DBFS = -50.0
NOISY_SNR_DB = 20.0
SUBSETS = ("has_pause", "quiet", "noisy")
LANGUAGES = ("en", "zh")
LABEL_PREFIX = "personal-"
TAIL_SKIP_S = 0.3


# MARK: - local-only directory


def personal_dir(root: Path) -> Path:
    """`<root>/personal`, refused when a git work tree would track it."""
    path = (root / "personal").expanduser().resolve()
    probe = path
    while not probe.exists():
        probe = probe.parent
    inside = subprocess.run(
        ["git", "-C", str(probe), "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True, check=False,
    )
    if inside.returncode == 0 and inside.stdout.strip() == "true":
        ignored = subprocess.run(["git", "-C", str(probe), "check-ignore", "-q", str(path)], check=False)
        if ignored.returncode != 0:
            raise SystemExit(f"{path} is not git-ignored; personal data must stay out of commits")
    return path


# MARK: - set


def subsets_of(*, pauses: int, speech_dbfs: float, floor_dbfs: float) -> list[str]:
    tags = []
    if pauses > 0:
        tags.append("has_pause")
    if speech_dbfs < QUIET_SPEECH_DBFS:
        tags.append("quiet")
    if floor_dbfs > NOISY_FLOOR_DBFS or speech_dbfs - floor_dbfs < NOISY_SNR_DB:
        tags.append("noisy")
    return tags


def speech_level(audio16: np.ndarray, regions: Sequence[tuple[int, int]]) -> float:
    voiced = np.concatenate([audio16[start : end + 1] for start, end in regions]).astype(np.float64)
    return float(10 * np.log10(np.mean(voiced**2) + 1e-12))


def vad_probs(vad_bin: Path, personal: Path, ids: Sequence[str]) -> dict[str, np.ndarray]:
    """Yuwp's Silero VAD per 36 ms frame (`vad-bench vad-probs`), for these clips."""
    manifest = personal / "vad-manifest.jsonl"
    out = personal / "vad-probs.jsonl"
    manifest.write_text("".join(
        json.dumps({"id": clip, "wav": str(personal / "audio" / f"{clip}.wav")}) + "\n" for clip in ids
    ))
    subprocess.run([str(vad_bin), "vad-probs", "--manifest", str(manifest), "--out", str(out)], check=True)
    probs = {}
    for line in out.read_text().splitlines():
        row = json.loads(line)
        probs[row["id"]] = np.asarray(row["probs"], dtype=np.float32)
    return probs


def analyse(candidates: Sequence[dict], personal: Path, vad_bin: Path, force: bool) -> list[dict]:
    """Manifest rows for these scan rows: 16 kHz audio, voiced regions, levels and subsets."""
    audio_dir = personal / "audio"
    audio: dict[str, np.ndarray] = {}
    for rec in candidates:
        path = audio_dir / f"{rec['id']}.wav"
        raw, rate = read_wav(turn_personal.RECORDINGS / f"{rec['id']}.wav")
        audio16 = resample(raw, rate, SAMPLE_RATE)
        if force or not path.exists():
            write_wav(path, audio16)
        audio[rec["id"]] = audio16
    probs = vad_probs(vad_bin, personal, [rec["id"] for rec in candidates])
    rows = []
    for rec in candidates:
        audio16 = audio[rec["id"]]
        regions, floor = turn_personal.voiced_regions(audio16, probs[rec["id"]])
        if not regions:
            continue
        speech = speech_level(audio16, regions)
        meta = json.loads((turn_personal.RECORDINGS / f"{rec['id']}.json").read_text())
        path = audio_dir / f"{rec['id']}.wav"
        rows.append({
            "clip": rec["id"],
            "set": "personal",
            "language": rec["language"],
            "month": rec["month"],
            "kind": rec["kind"],
            "audio": f"audio/{rec['id']}.wav",
            "audio_sha256": sha256_file(path),
            "samples": len(audio16),
            "duration_s": round(len(audio16) / SAMPLE_RATE, 3),
            "regions": [[int(start), int(end)] for start, end in regions],
            "speech_dbfs": round(speech, 1),
            "floor_dbfs": round(floor, 1),
            "subsets": subsets_of(pauses=len(regions) - 1, speech_dbfs=speech, floor_dbfs=floor),
            "topup": False,
            "reference": (meta.get("transcript") or "").strip(),
        })
    return rows


def composition(rows: Sequence[dict]) -> dict[str, Any]:
    """Aggregate counts and level quantiles of a manifest (no ids, no text)."""
    def quantiles(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        return {f"p{q}": round(ordered[int(q / 100 * (len(ordered) - 1))], 1) for q in (10, 50, 90)}

    return {
        "clips": len(rows),
        "month_language": dict(sorted(Counter(f"{r['month']}/{r['language']}" for r in rows).items())),
        "language": dict(sorted(Counter(r["language"] for r in rows).items())),
        "subsets": {name: sum(name in r["subsets"] for r in rows) for name in SUBSETS},
        "subset_language": {
            f"{name}/{language}": sum(name in r["subsets"] and r["language"] == language for r in rows)
            for name in SUBSETS for language in LANGUAGES
        },
        "topup": sum(r["topup"] for r in rows),
        "kind": dict(sorted(Counter(r["kind"] for r in rows).items())),
        "audio_s": round(sum(r["duration_s"] for r in rows), 1),
        "pauses": sum(len(r["regions"]) - 1 for r in rows),
        "speech_dbfs": quantiles([r["speech_dbfs"] for r in rows]),
        "floor_dbfs": quantiles([r["floor_dbfs"] for r in rows]),
        "snr_db": quantiles([r["speech_dbfs"] - r["floor_dbfs"] for r in rows]),
    }


def thresholds() -> dict[str, Any]:
    return {
        "seed": SEED,
        "sample_n": SAMPLE_N,
        "zh_per_month": ZH_PER_MONTH,
        "min_subset": MIN_SUBSET,
        "duration_s": [turn_personal.MIN_S, turn_personal.MAX_S],
        "min_pause_s": turn_personal.MIN_PAUSE_S,
        "quiet_speech_dbfs_below": QUIET_SPEECH_DBFS,
        "noisy_floor_dbfs_above": NOISY_FLOOR_DBFS,
        "noisy_snr_db_below": NOISY_SNR_DB,
    }


def prepare(*, root_arg: Path | None, binary: Path, force: bool) -> int:
    personal = personal_dir(resolve_root(root_arg))
    vad_bin = binary.parent / "vad-bench"
    if not vad_bin.exists():
        raise SystemExit(f"{vad_bin} is missing; build it with `swift build -c release --product vad-bench`")
    candidates = turn_personal.scan()
    picked = turn_personal.stratified(candidates, SEED, SAMPLE_N, ZH_PER_MONTH)
    rows = analyse(picked, personal, vad_bin, force)

    # Top up thin level subsets from the rest of the candidates, in a seeded order.
    chosen = {rec["id"] for rec in picked}
    rest = [rec for rec in candidates if rec["id"] not in chosen]
    random.Random(SEED + 1).shuffle(rest)
    analysed = 0
    while rest and analysed < TOPUP_MAX_ANALYSED:
        short = [name for name in ("quiet", "noisy") if sum(name in r["subsets"] for r in rows) < MIN_SUBSET]
        if not short:
            break
        batch, rest = rest[:100], rest[100:]
        analysed += len(batch)
        for row in analyse(batch, personal, vad_bin, force):
            short = [name for name in ("quiet", "noisy") if sum(name in r["subsets"] for r in rows) < MIN_SUBSET]
            if any(name in row["subsets"] for name in short):
                rows.append(row | {"topup": True})
            else:
                (personal / row["audio"]).unlink(missing_ok=True)

    rows.sort(key=lambda row: row["clip"])
    manifest = personal / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))
    kept = {row["clip"] for row in rows}
    for path in (personal / "audio").glob("*.wav"):
        if path.stem not in kept:
            path.unlink()
    summary = {"candidates": len(candidates), "topup_analysed": analysed, "thresholds": thresholds(),
               **composition(rows)}
    (personal / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


def read_manifest(personal: Path) -> list[dict]:
    path = personal / "manifest.jsonl"
    if not path.exists():
        raise SystemExit("no personal manifest; run `dictation prepare --personal` first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# MARK: - scoring


def _window_units(steps: Sequence[Step], end_s: float) -> tuple[int, int]:
    """Lead-in phantoms: the most tentative and committed units shown at any step ending by `end_s`."""
    tentative = committed = 0
    for step in steps:
        if step.audio_end_s > end_s:
            break
        tentative = max(tentative, len(step.active_units))
        committed = max(committed, len(step.committed_units))
    return tentative, committed


def score_personal(row: dict, steps: Sequence[Step], meta: dict) -> dict[str, Any]:
    """Numeric metrics of one take. The record carries no text."""
    language = row["language"]
    metric = error_metric(language)
    reference = row["reference"]
    live_text = meta.get("live_text") or ""
    final_text = meta.get("final_text") or ""
    live = ErrorRateAccumulator(metric)
    live.add(reference, live_text)
    final = ErrorRateAccumulator(metric)
    final.add(reference, final_text)
    drift = ErrorRateAccumulator(metric)
    drift.add(final_text, live_text)

    result = ClipResult(
        clip=row["clip"], set_name="personal", engine="", language=language, steps=tuple(steps),
        live_text=live_text, final_text=final_text, reference=reference, audio_samples=int(row["samples"]),
    )
    regions = row["regions"]
    first, last = regions[0][0], regions[-1][1]

    def span(a_end: int, pause_end: int) -> PauseSpan:
        return PauseSpan(a_start_sample=first, a_end_sample=a_end, pause_end_sample=pause_end,
                         b_end_sample=max(last, pause_end), a_reference=reference, b_reference="")

    lead_tentative, lead_committed = _window_units(steps, first / SAMPLE_RATE)
    tail = pause_phantom(replace(result, pause=span(last, int(row["samples"]))))
    pauses = [pause_phantom(replace(result, pause=span(regions[i][1], regions[i + 1][0])))
              for i in range(len(regions) - 1)]
    pause_s = sum((regions[i + 1][0] - regions[i][1]) / SAMPLE_RATE for i in range(len(regions) - 1))
    silence_s = first / SAMPLE_RATE + max(0.0, (int(row["samples"]) - last) / SAMPLE_RATE - TAIL_SKIP_S)
    stray = script_drift(result)
    # Time to first word: the first voiced region's start -> the first step that shows text.
    shown = next((step for step in steps if step.committed_text.strip() or step.active_text.strip()), None)
    kana = lambda text: sum(1 for unit in normalize_units(text) if script_of(unit) == "kana")
    sidecar_kana = kana(reference) > 0
    return {
        "language": language,
        "subsets": list(row["subsets"]),
        "ref_units": live.reference_units,
        "live_errors": live.errors,
        "final_errors": final.errors,
        "drift_units": drift.reference_units,
        "drift_errors": drift.errors,
        "silence_s": silence_s,
        "silence_phantom_tentative": lead_tentative + tail.get("pause_phantom_tentative", 0),
        "silence_phantom_committed": lead_committed + tail.get("pause_phantom_committed", 0),
        "silence_phantom_final": tail.get("survive_to_final", 0),
        "pauses": len(pauses),
        "pause_s": pause_s,
        "pause_phantom_tentative": sum(p["pause_phantom_tentative"] for p in pauses),
        "pause_phantom_committed": sum(p["pause_phantom_committed"] for p in pauses),
        "pause_phantom_final": sum(p["survive_to_final"] for p in pauses),
        "stray_live": stray["script_drift_live"],
        "stray_final": stray["script_drift_final"],
        "kana_live": kana(live_text) if language == "zh" and not sidecar_kana else 0,
        "kana_final": kana(final_text) if language == "zh" and not sidecar_kana else 0,
        "runaway": is_runaway(result),
        "final_empty": not final_text.strip(),
        "live_empty": not live_text.strip(),
        "pause_passes": int(meta.get("pause_passes") or 0),
        "pause_pass_failures": int(meta.get("pause_pass_failures") or 0),
        "stop_ms": float(meta.get("stop_ms") or 0.0),
        "ttfw_s": None if shown is None else shown.audio_end_s - first / SAMPLE_RATE,
    }


SUM_FIELDS = (
    "ref_units", "live_errors", "final_errors", "drift_units", "drift_errors",
    "silence_phantom_tentative", "silence_phantom_committed", "silence_phantom_final",
    "pauses", "pause_phantom_tentative", "pause_phantom_committed", "pause_phantom_final",
    "stray_live", "stray_final", "kana_live", "kana_final",
    "runaway", "final_empty", "live_empty", "pause_passes", "pause_pass_failures",
)


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sums and micro rates over takes; no per-take values survive."""
    totals = {name: int(sum(record[name] for record in records)) for name in SUM_FIELDS}
    metrics = sorted({error_metric(record["language"]) for record in records})

    def rate(errors: int, units: int) -> float | None:
        return round(errors / units, 5) if units else None

    return {
        "clips": len(records),
        "metric": metrics[0] if len(metrics) == 1 else "mixed",
        **totals,
        "live_error_rate": rate(totals["live_errors"], totals["ref_units"]),
        "final_error_rate": rate(totals["final_errors"], totals["ref_units"]),
        "drift_rate": rate(totals["drift_errors"], totals["drift_units"]),
        "silence_s": round(sum(record["silence_s"] for record in records), 1),
        "pause_s": round(sum(record["pause_s"] for record in records), 1),
        "stop_ms_p50": _quantile([record["stop_ms"] for record in records], 0.5),
        "stop_ms_p90": _quantile([record["stop_ms"] for record in records], 0.9),
        "ttfw_s_p50": _quantile([record["ttfw_s"] for record in records if record.get("ttfw_s") is not None], 0.5),
        "ttfw_s_p90": _quantile([record["ttfw_s"] for record in records if record.get("ttfw_s") is not None], 0.9),
    }


def _quantile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank quantile, rounded; None without values."""
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, max(0, round(q * len(ordered)) - 1))], 3)


def group_names(record: dict[str, Any]) -> list[str]:
    names = ["all", record["language"]]
    for subset in record["subsets"]:
        names += [subset, f"{subset}/{record['language']}"]
    return names


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        for name in group_names(record):
            groups.setdefault(name, []).append(record)
    return {name: aggregate(members) for name, members in sorted(groups.items())}


# MARK: - aggregate-only guard

# Keys whose string values the artifact may hold: run settings, never take content.
STRING_KEYS = frozenset({
    "label", "kind", "created_at", "engine", "ref", "sha", "model", "snapshot", "mode", "preferred",
    "preferred_note", "summary_final_source", "speech_gate", "chunk_ms_note", "bench_args", "host",
    "platform", "machine", "python", "command", "captured_at", "metric", "set", "manifest_sha256",
    "reference_source", "limits", "build_cache", "build_key", "toolchain", "variant", "variants",
    # yuwp-stream settings: the binary, its server and model roles.
    "config", "binary", "binary_version", "binary_sha256", "server", "batch_model", "stop_pass",
    "family", "streaming", "source", "id", "languages",
})
KEY_PATTERN = re.compile(r"^[A-Za-z0-9_.:/+-]{1,64}$")
MAX_STRING = 400


def assert_aggregate_only(value: Any, key: str = "", path: str = "$") -> None:
    """Raise when the artifact could carry take content: unknown string fields, CJK, per-take rows."""
    if isinstance(value, dict):
        for child_key, child in value.items():
            if not isinstance(child_key, str) or not KEY_PATTERN.match(child_key):
                raise ValueError(f"{path}: key {child_key!r} is not an aggregate field name")
            assert_aggregate_only(child, child_key, f"{path}.{child_key}")
    elif isinstance(value, list):
        if len(value) > 64:
            raise ValueError(f"{path}: a {len(value)}-item list looks per-take")
        for index, item in enumerate(value):
            assert_aggregate_only(item, key, f"{path}[{index}]")
    elif isinstance(value, str):
        if key not in STRING_KEYS:
            raise ValueError(f"{path}: string field {key!r} is not a run setting")
        if len(value) > MAX_STRING or any(ord(character) > 0x2FFF for character in value):
            raise ValueError(f"{path}: string value is not a setting")


# MARK: - run


def determinism_rows(rows: Sequence[dict]) -> list[dict]:
    """Up to four distinct takes: a paused en take, a zh take, a quiet take, a noisy take."""
    wanted = [
        lambda r: r["language"] == "en" and "has_pause" in r["subsets"],
        lambda r: r["language"] == "zh",
        lambda r: "quiet" in r["subsets"],
        lambda r: "noisy" in r["subsets"],
    ]
    chosen: list[dict] = []
    for test in wanted:
        match = next((r for r in rows if test(r) and r not in chosen), None)
        if match is not None:
            chosen.append(match)
    return chosen


def run(
    *,
    label: str,
    engines: Sequence[str],
    binary: Path,
    oppi_ref: str | None,
    repeat: int,
    root_arg: Path | None,
    bench_args: Sequence[str] | None,
    jobs: int,
    remote: Any,
    limit: int | None = None,
    fast: bool = False,
    variants: Sequence[Variant] = (),
) -> int:
    """Replay the saved takes; `variants` sweep settings in one engine process, one artifact each."""
    if remote is not None:
        raise SystemExit("personal recordings stay on this Mac: --remote is refused with --personal")
    if not label.startswith(LABEL_PREFIX):
        raise SystemExit(f"a personal run label starts with {LABEL_PREFIX!r}")
    root = resolve_root(root_arg)
    personal = personal_dir(root)
    rows = read_manifest(personal)
    if fast and limit:
        raise SystemExit("--fast and --limit-per-set each pick a subset; use one of them")
    if limit or fast:
        rows = fast_subset(rows) if fast else rows[:limit]
        for run_label in [label_of(label, variant.name) for variant in variants] or [label]:
            if (RUNS_DIR / f"{run_label}.json").exists():
                raise SystemExit(
                    f"a subset run would overwrite the full-run artifact {run_label}.json; pick another label"
                )
    for row in rows:
        if sha256_file(personal / row["audio"]) != row["audio_sha256"]:
            raise SystemExit(f"personal audio changed since prepare: {row['clip']}")
    manifest_sha = sha256_file(personal / "manifest.jsonl")

    load_before = host_load()
    engines_by_label: dict[str, dict[str, Any]] = {}
    for spec_string in engines:
        spec = parse_engine(spec_string)
        if spec.kind not in {"oppi-cohere", "yuwp-stream"}:
            raise SystemExit("the personal lane replays through oppi-cohere or yuwp-stream")
        eprint(
            f"[dictation] {label}: running {spec.key} on {len(rows)} personal clips"
            + (f" under {len(variants)} settings" if variants else "")
        )
        as_clip = lambda row: {"clip": row["clip"], "audio_path": personal / row["audio"], "row": row}
        clips = [as_clip(row) for row in rows]
        names = [variant.name for variant in variants] or [None]
        engine_dirs = {
            name: personal / "runs" / label_of(label, name) / "engines" / spec.key for name in names
        }
        done = replay_sweep(
            spec, label=label, root=root, engine_dirs=engine_dirs, variants=variants, clips=clips,
            determinism_clips=[as_clip(row) for row in determinism_rows(rows)],
            binary=binary, oppi_ref=oppi_ref, repeat=repeat, realtime=False,
            bench_args=bench_args or (), jobs=max(1, jobs), work_root=personal / "work",
        )
        for name in names:
            engines_by_label.setdefault(label_of(label, name), {})[spec.key] = score_engine(
                spec, rows, done[name], engine_dirs[name], repeat=repeat, jobs=max(1, jobs),
                load_before=load_before,
            )
    for run_label, engines_run in engines_by_label.items():
        write_artifact(run_label, engines_run, rows, manifest_sha=manifest_sha, limit=limit, fast=fast)
    return 0


def score_engine(
    spec: EngineSpec,
    rows: Sequence[dict],
    done: Replay,
    engine_dir: Path,
    *,
    repeat: int,
    jobs: int,
    load_before: dict[str, Any],
) -> dict[str, Any]:
    """Score every take of one run, write its local-only `clips.jsonl`, return the aggregate summary."""
    records = []
    lines = []
    for row in rows:
        steps, meta = done.results[row["clip"]]
        record = score_personal(row, steps, meta)
        records.append(record)
        lines.append(json.dumps(
            {"clip": row["clip"], "live_text": meta.get("live_text") or "",
             "final_text": meta.get("final_text") or "", "reference": row["reference"],
             **record,
             **{k: v for k, v in meta.items() if k not in {"raw_summary", "live_text", "final_text"}}},
            ensure_ascii=False, sort_keys=True,
        ))
    (engine_dir / "clips.jsonl").write_text("\n".join(lines) + "\n")
    determinism = done.determinism
    metadata = {k: v for k, v in done.metadata.items() if k != "silero_probs"}
    return {
        "engine": spec.key,
        "metadata": metadata,
        "params": {"repeat": repeat, "clips": len(records), "jobs": jobs,
                   "run_seconds": round(done.run_seconds, 1)},
        "load": {"before": load_before, "after": host_load()},
        "determinism": {
            "repeat": determinism["repeat"],
            "clips": len(determinism["clips"]),
            "identical_clips": sum(1 for clip in determinism["clips"] if clip["identical"]),
            "identical": determinism["identical"],
        },
        "groups": summarize(records),
    }


def write_artifact(
    label: str,
    engines_run: dict[str, Any],
    rows: Sequence[dict],
    *,
    manifest_sha: str,
    limit: int | None,
    fast: bool,
) -> None:
    """Write the committed aggregate-only artifact of one label (engines already there stay)."""
    summary_path = RUNS_DIR / f"{label}.json"
    existing = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    engines_summary = {**existing.get("engines", {}), **engines_run}
    summary = scrub_home({
        "schema_version": 1,
        "kind": "personal",
        "label": label,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python": platform.python_version()},
        "inputs": {
            "set": "personal",
            "manifest_sha256": manifest_sha,
            "clip_count": len(rows),
            "limit": limit,
            "fast": fast,
            "reference_source": "sidecar transcript: the Yuwp server model's output at recording time",
            "selection": thresholds(),
            "composition": composition(rows),
        },
        "engines": engines_summary,
    })
    assert_aggregate_only(summary)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    eprint(f"[dictation] wrote {summary_path.relative_to(REPO_ROOT)}")
    for key, engine in engines_summary.items():
        for name in ("all", "en", "zh"):
            group = engine["groups"].get(name)
            if group:
                eprint(f"[dictation] {label} {key} {name:4s} live {group['live_error_rate']} final "
                       f"{group['final_error_rate']} drift {group['drift_rate']} clips {group['clips']}")


# MARK: - report

REPORT_ROWS = (
    ("clips", "clips"),
    ("live err", "live_error_rate"),
    ("final err", "final_error_rate"),
    ("live→final drift", "drift_rate"),
    ("silence phantoms tentative", "silence_phantom_tentative"),
    ("silence phantoms committed", "silence_phantom_committed"),
    ("pause phantoms tentative", "pause_phantom_tentative"),
    ("pause phantoms committed", "pause_phantom_committed"),
    ("pause phantoms in final", "pause_phantom_final"),
    ("stray-script units live", "stray_live"),
    ("stray-script units final", "stray_final"),
    ("kana units in zh live", "kana_live"),
    ("kana units in zh final", "kana_final"),
    ("pause passes", "pause_passes"),
    ("time to first word p50 (s)", "ttfw_s_p50"),
    ("stop to final p50 (ms)", "stop_ms_p50"),
    ("stop to final p90 (ms)", "stop_ms_p90"),
)


def report(labels: Sequence[str], out: Path | None) -> int:
    """One table per group: each label's aggregates side by side (aggregates only)."""
    runs = []
    for label in labels:
        data = json.loads((RUNS_DIR / f"{label}.json").read_text())
        if data.get("kind") != "personal":
            raise SystemExit(f"{label} is not a personal run")
        for key, engine in data["engines"].items():
            runs.append((label if len(data["engines"]) == 1 else f"{label} {key}", engine["groups"]))
    order = ["all", *LANGUAGES, *(f"{s}{suffix}" for s in SUBSETS for suffix in ("", "/en", "/zh"))]
    lines = ["# Personal dictation replay", ""]
    for group in order:
        if not any(group in groups for _, groups in runs):
            continue
        lines += [f"## {group}", "", "| metric | " + " | ".join(label for label, _ in runs) + " |",
                  "|---|" + "---:|" * len(runs)]
        for title, field in REPORT_ROWS:
            cells = []
            for _, groups in runs:
                value = groups.get(group, {}).get(field)
                cells.append("–" if value is None else f"{value * 100:.2f}%" if field.endswith("rate") else str(value))
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    if out is not None:
        out.write_text(text)
    print(text)
    return 0
