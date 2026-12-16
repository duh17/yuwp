"""`dictation report`: compare two run labels per engine and per clip set.

Reads the committed summaries (`benchmarks/fixtures/dictation-replay/runs/<label>.json`)
and writes `benchmarks/fixtures/dictation-replay/report.md` (or `--out`) with one
table per engine and clip set: live and final error rate, time to first word,
commit latency, flicker, burst rate, phantom words, pause phantoms and runaways,
plus a speech-level breakdown per set read from the committed clip manifest.
A row is flagged as a regression when the after label is worse by more than the
noise thresholds below; the thresholds are stated in the report so a reader can
judge them.

Metric definitions live in `dictation_metrics.py` (module docstring); the report
repeats the short form.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Iterable

from .dictation_sets import CLIPS_PATH, FIXTURES_DIR, read_clips

RUNS_DIR = FIXTURES_DIR / "runs"
DEFAULT_OUT = FIXTURES_DIR / "report.md"

ERROR_NOISE_PT = 0.10
LATENCY_NOISE_MS = 20.0
RATE_NOISE = 0.002

SET_ORDER = [
    "librispeech-50",
    "librispeech-50-hfp",
    "fleurs-28",
    "fleurs-28-hfp",
    "noise-under-20db",
    "noise-under-10db",
    "noise-under-5db",
    "noise-lead-in",
    "noise-only",
    "pause-36",
    "zh-conversation",
    "ja-pekopeko-podcast",
]


def load_run(label: str, runs_dir: Path = RUNS_DIR) -> dict[str, Any]:
    path = runs_dir / f"{label}.json"
    if not path.exists():
        raise SystemExit(f"missing run summary {path}")
    return json.loads(path.read_text())


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f} s"


def _millis(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} ms"


def _count(value: int | None) -> str:
    return "—" if value is None else str(value)


def _ttfw_regressed(before: float | None, after: float | None) -> bool:
    """A negative TTFW is text shown before the reference onset, i.e. a phantom."""
    if before is None or after is None:
        return False
    if after < 0 and before >= 0:
        return True
    if before < 0 <= after:
        return False
    return after - before > LATENCY_NOISE_MS / 1000


def _rows_for_set(
    before: dict[str, Any], after: dict[str, Any], metric: str, set_name: str
) -> list[tuple[str, Any, Any, bool]]:
    """(metric label, before, after, regressed) rows for one set pair: the set's own rows,
    then the wall time from stop to the final text, which every set has."""
    return _set_rows(before, after, metric, set_name) + [
        (
            "stop to final p50 / p90 (wall)",
            f"{_millis(before.get('stop_ms_p50'))} / {_millis(before.get('stop_ms_p90'))}",
            f"{_millis(after.get('stop_ms_p50'))} / {_millis(after.get('stop_ms_p90'))}",
            (after.get("stop_ms_p50") or 0) - (before.get("stop_ms_p50") or 0) > LATENCY_NOISE_MS,
        )
    ]


def _set_rows(
    before: dict[str, Any], after: dict[str, Any], metric: str, set_name: str
) -> list[tuple[str, Any, Any, bool]]:
    rows: list[tuple[str, Any, Any, bool]] = []
    error_label = {"wer": "live WER", "cer": "live CER", "mixed": "live WER/CER"}.get(metric, "live WER")
    pause_take = set_name == "pause-36"
    if pause_take:
        # A and B may be different languages, so a single WER/CER over the take
        # says nothing about the engine; the pause metrics below are the point.
        rows.append(("time to first word p50", _seconds(before.get("ttfw_s_p50")),
                     _seconds(after.get("ttfw_s_p50")), False))
        rows.append((
            "commit latency p50 / p90",
            f"{_seconds(before.get('commit_latency_s_p50'))} / {_seconds(before.get('commit_latency_s_p90'))}",
            f"{_seconds(after.get('commit_latency_s_p50'))} / {_seconds(after.get('commit_latency_s_p90'))}",
            (after.get("commit_latency_s_p50") or 0) - (before.get("commit_latency_s_p50") or 0)
            > LATENCY_NOISE_MS / 1000,
        ))
        rows.append((
            "flicker committed (per ref unit)",
            f"{_count(before.get('flicker_committed'))} ({(before.get('flicker_committed_per_ref_unit') or 0) * 100:.2f}%)",
            f"{_count(after.get('flicker_committed'))} ({(after.get('flicker_committed_per_ref_unit') or 0) * 100:.2f}%)",
            (after.get("flicker_committed_per_ref_unit") or 0) - (before.get("flicker_committed_per_ref_unit") or 0)
            > RATE_NOISE,
        ))
        rows.append(("burst rate", _percent(before.get("burst_rate")), _percent(after.get("burst_rate")), False))
        rows.append((
            "script drift live / final",
            f"{_count(before.get('script_drift_live'))} / {_count(before.get('script_drift_final'))}",
            f"{_count(after.get('script_drift_live'))} / {_count(after.get('script_drift_final'))}",
            (after.get("script_drift_live") or 0) > (before.get("script_drift_live") or 0)
            or (after.get("script_drift_final") or 0) > (before.get("script_drift_final") or 0),
        ))
        rows.append((
            "live lag at stop (after frontier / missing / audio behind p50)",
            f"{_count(before.get('live_lag_units'))} / {_count(before.get('live_missing_units'))} / "
            f"{_seconds(before.get('live_lag_s_p50'))}",
            f"{_count(after.get('live_lag_units'))} / {_count(after.get('live_missing_units'))} / "
            f"{_seconds(after.get('live_lag_s_p50'))}",
            (after.get("live_lag_units") or 0) > (before.get("live_lag_units") or 0),
        ))
        rows.append((
            "final-pass regressions / fixes",
            f"{_count(before.get('final_regressions'))} / {_count(before.get('final_fixes'))}",
            f"{_count(after.get('final_regressions'))} / {_count(after.get('final_fixes'))}",
            (after.get("final_regressions") or 0) > (before.get("final_regressions") or 0),
        ))
        return rows + _pause_rows(before, after) + [
            (
                "runaway clips",
                str(len(before.get("runaway_clips") or [])),
                str(len(after.get("runaway_clips") or [])),
                bool(after.get("runaway_clips")) and not bool(before.get("runaway_clips")),
            )
        ]
    if (before.get("reference_units") or 0) == 0:
        return [
            (
                "phantom words displayed / committed",
                f"{_count(before.get('phantom_displayed'))} / {_count(before.get('phantom_committed'))}",
                f"{_count(after.get('phantom_displayed'))} / {_count(after.get('phantom_committed'))}",
                (after.get("phantom_displayed") or 0) > (before.get("phantom_displayed") or 0),
            ),
            (
                "survive to stop / final",
                f"{_count(before.get('survive_to_stop'))} / {_count(before.get('survive_to_final'))}",
                f"{_count(after.get('survive_to_stop'))} / {_count(after.get('survive_to_final'))}",
                (after.get("survive_to_final") or 0) > (before.get("survive_to_final") or 0),
            ),
            (
                "runaway clips",
                str(len(before.get("runaway_clips") or [])),
                str(len(after.get("runaway_clips") or [])),
                bool(after.get("runaway_clips")) and not bool(before.get("runaway_clips")),
            ),
        ]
    rows.append(
        (
            error_label,
            _percent(before.get("live_error_rate")),
            _percent(after.get("live_error_rate")),
            (after.get("live_error_rate") or 0) - (before.get("live_error_rate") or 0) > ERROR_NOISE_PT / 100,
        )
    )
    rows.append(
        (
            "final WER/CER" if metric != "wer" else "final WER",
            _percent(before.get("final_error_rate")),
            _percent(after.get("final_error_rate")),
            (after.get("final_error_rate") or 0) - (before.get("final_error_rate") or 0) > ERROR_NOISE_PT / 100,
        )
    )
    if (before.get("reference_units") or 0) > 0:
        rows.append(
            (
                "time to first word p50",
                _seconds(before.get("ttfw_s_p50")),
                _seconds(after.get("ttfw_s_p50")),
                _ttfw_regressed(before.get("ttfw_s_p50"), after.get("ttfw_s_p50")),
            )
        )
        rows.append(
            (
                "commit latency p50 / p90",
                f"{_seconds(before.get('commit_latency_s_p50'))} / {_seconds(before.get('commit_latency_s_p90'))}",
                f"{_seconds(after.get('commit_latency_s_p50'))} / {_seconds(after.get('commit_latency_s_p90'))}",
                (after.get("commit_latency_s_p50") or 0) - (before.get("commit_latency_s_p50") or 0)
                > LATENCY_NOISE_MS / 1000,
            )
        )
        rows.append(
            (
                "flicker tentative / committed (per ref unit)",
                f"{_count(before.get('flicker_tentative'))} / {_count(before.get('flicker_committed'))} "
                f"({(before.get('flicker_tentative_per_ref_unit') or 0) * 100:.2f}% / "
                f"{(before.get('flicker_committed_per_ref_unit') or 0) * 100:.2f}%)",
                f"{_count(after.get('flicker_tentative'))} / {_count(after.get('flicker_committed'))} "
                f"({(after.get('flicker_tentative_per_ref_unit') or 0) * 100:.2f}% / "
                f"{(after.get('flicker_committed_per_ref_unit') or 0) * 100:.2f}%)",
                (after.get("flicker_tentative_per_ref_unit") or 0) - (before.get("flicker_tentative_per_ref_unit") or 0)
                > RATE_NOISE,
            )
        )
        rows.append(
            (
                "burst rate",
                _percent(before.get("burst_rate")),
                _percent(after.get("burst_rate")),
                False,
            )
        )
        rows.append(
            (
                "script drift live / final",
                f"{_count(before.get('script_drift_live'))} / {_count(before.get('script_drift_final'))}",
                f"{_count(after.get('script_drift_live'))} / {_count(after.get('script_drift_final'))}",
                (after.get("script_drift_live") or 0) > (before.get("script_drift_live") or 0)
                or (after.get("script_drift_final") or 0) > (before.get("script_drift_final") or 0),
            )
        )
        rows.append(
            (
                "live lag at stop (after frontier / missing / audio behind p50)",
                f"{_count(before.get('live_lag_units'))} / {_count(before.get('live_missing_units'))} / "
                f"{_seconds(before.get('live_lag_s_p50'))}",
                f"{_count(after.get('live_lag_units'))} / {_count(after.get('live_missing_units'))} / "
                f"{_seconds(after.get('live_lag_s_p50'))}",
                (after.get("live_lag_units") or 0) > (before.get("live_lag_units") or 0)
                or (after.get("live_lag_s_p50") or 0) - (before.get("live_lag_s_p50") or 0)
                > LATENCY_NOISE_MS / 1000,
            )
        )
        rows.append(
            (
                "final-pass regressions / fixes",
                f"{_count(before.get('final_regressions'))} / {_count(before.get('final_fixes'))}",
                f"{_count(after.get('final_regressions'))} / {_count(after.get('final_fixes'))}",
                (after.get("final_regressions") or 0) > (before.get("final_regressions") or 0),
            )
        )
    if metric == "none" or before.get("phantom_displayed"):
        rows.append(
            (
                "phantom words displayed / committed",
                f"{_count(before.get('phantom_displayed'))} / {_count(before.get('phantom_committed'))}",
                f"{_count(after.get('phantom_displayed'))} / {_count(after.get('phantom_committed'))}",
                (after.get("phantom_displayed") or 0) > (before.get("phantom_displayed") or 0),
            )
        )
        rows.append(
            (
                "survive to stop / final",
                f"{_count(before.get('survive_to_stop'))} / {_count(before.get('survive_to_final'))}",
                f"{_count(after.get('survive_to_stop'))} / {_count(after.get('survive_to_final'))}",
                (after.get("survive_to_final") or 0) > (before.get("survive_to_final") or 0),
            )
        )
    rows.append(
        (
            "runaway clips",
            str(len(before.get("runaway_clips") or [])),
            str(len(after.get("runaway_clips") or [])),
            bool(after.get("runaway_clips")) and not bool(before.get("runaway_clips")),
        )
    )
    return rows


def _pause_rows(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, Any, Any, bool]]:
    return [
        (
            "pause phantom tentative / committed",
            f"{_count(before.get('pause_phantom_tentative'))} / {_count(before.get('pause_phantom_committed'))}",
            f"{_count(after.get('pause_phantom_tentative'))} / {_count(after.get('pause_phantom_committed'))}",
            (after.get("pause_phantom_tentative") or 0) > (before.get("pause_phantom_tentative") or 0),
        ),
        (
            "pause survive stop / final",
            f"{_count(before.get('survive_to_stop'))} / {_count(before.get('survive_to_final'))}",
            f"{_count(after.get('survive_to_stop'))} / {_count(after.get('survive_to_final'))}",
            (after.get("survive_to_final") or 0) > (before.get("survive_to_final") or 0),
        ),
        (
            "missing before pause / vanished in pause",
            f"{_count(before.get('missing_before_pause'))} / {_count(before.get('vanished_in_pause'))}",
            f"{_count(after.get('missing_before_pause'))} / {_count(after.get('vanished_in_pause'))}",
            (after.get("missing_before_pause") or 0) > (before.get("missing_before_pause") or 0),
        ),
        (
            "decodes in pause",
            _count(before.get("decodes_in_pause")),
            _count(after.get("decodes_in_pause")),
            False,
        ),
    ]


def _set_order(set_names: Iterable[str]) -> list[str]:
    present = list(set_names)
    ordered = [name for name in SET_ORDER if name in present]
    return ordered + [name for name in present if name not in ordered]


LEVEL_COLUMNS = ("speech_dbfs", "noise_dbfs")


def _level_range(values: Iterable[float]) -> str:
    ordered = sorted(values)
    if not ordered:
        return "—"
    return f"{ordered[0]:.1f} / {statistics.median(ordered):.1f} / {ordered[-1]:.1f}"


def level_rows(
    clips: Iterable[dict[str, Any]], sets: Iterable[str] | None = None
) -> list[tuple[str, int, str, str]]:
    """(set, clips, speech level, noise/pause level) ranges in dBFS from the clip manifest."""
    wanted = set(sets or ())
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in clips:
        if wanted and row.get("set") not in wanted:
            continue
        level = row.get("level") or {}
        if not any(level.get(column) is not None for column in LEVEL_COLUMNS):
            continue
        grouped.setdefault(row["set"], []).append(level)
    return [
        (
            set_name,
            len(grouped[set_name]),
            _level_range(
                level["speech_dbfs"] for level in grouped[set_name] if level.get("speech_dbfs") is not None
            ),
            _level_range(
                level["noise_dbfs"] for level in grouped[set_name] if level.get("noise_dbfs") is not None
            ),
        )
        for set_name in _set_order(grouped)
    ]


def _level_section(clips: Iterable[dict[str, Any]], sets: Iterable[str] | None) -> list[str]:
    rows = level_rows(clips, sets)
    lines = ["## Speech level", ""]
    if not rows:
        lines.append(
            "_The committed clip manifest carries no level data; run `dictation prepare` to add it._"
        )
        lines.append("")
        return lines
    lines.append(
        "Active-speech level is the RMS of the clip audio over the reference unit spans (dBFS); "
        "the noise/pause level is the RMS over the pause span (`pause-36`), the 3 s noise lead-in "
        "(`noise-lead-in`) or the 8 s of noise after the 1 s silence (`noise-only`). Both are "
        "measured on the committed clip audio (`clips.jsonl`), so they describe the data both "
        "labels replay."
    )
    lines.append("")
    lines.append("| set | clips with level | speech dBFS min / median / max | noise or pause dBFS min / median / max |")
    lines.append("| --- | --- | --- | --- |")
    for set_name, count, speech, noise in rows:
        lines.append(f"| `{set_name}` | {count} | {speech} | {noise} |")
    lines.append("")
    return lines


def _run_sets(run: dict[str, Any]) -> list[str]:
    return list(run.get("inputs", {}).get("sets", []))


def engine_pairs(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, str]]:
    """Engine configs to compare: the ones both labels ran, or, when each label ran a single
    different config (an R2T2 baseline against a Cohere live run), those two."""
    shared = [(key, key) for key in before if key in after]
    if not shared and len(before) == 1 and len(after) == 1:
        return [(next(iter(before)), next(iter(after)))]
    return shared


def pair_name(before_key: str, after_key: str) -> str:
    return before_key if before_key == after_key else f"{before_key} → {after_key}"


def render(
    before_label: str,
    after_label: str,
    before: dict[str, Any],
    after: dict[str, Any],
    clips: Iterable[dict[str, Any]] = (),
) -> str:
    lines: list[str] = []
    lines.append(f"# Dictation replay: `{before_label}` → `{after_label}`")
    lines.append("")
    engines_before = before.get("engines", {})
    engines_after = after.get("engines", {})
    pairs = engine_pairs(engines_before, engines_after)
    only_before = [key for key in engines_before if key not in {before_key for before_key, _ in pairs}]
    only_after = [key for key in engines_after if key not in {after_key for _, after_key in pairs}]
    regressions: list[str] = []
    for before_key, after_key in pairs:
        engine_key = pair_name(before_key, after_key)
        engine_before = engines_before[before_key]
        engine_after = engines_after[after_key]
        for set_name in _set_order(set(engine_before.get("sets", {})) | set(engine_after.get("sets", {}))):
            before_set = engine_before.get("sets", {}).get(set_name)
            after_set = engine_after.get("sets", {}).get(set_name)
            if before_set is None or after_set is None:
                regressions.append(f"`{set_name}` ({engine_key}) is missing from one label")
                continue
            for label, before_value, after_value, regressed in _rows_for_set(
                before_set, after_set, after_set.get("metric", "wer"), set_name
            ):
                if regressed:
                    regressions.append(
                        f"`{engine_key}` / `{set_name}` / {label}: {before_value} → {after_value}"
                    )
    lines.append(
        f"**{len(regressions)} regression flag(s)** across {len(pairs)} compared engine config(s) "
        f"({len(before.get('inputs', {}).get('sets', []))} clip sets, "
        f"{before.get('inputs', {}).get('clip_count')} clips)."
    )
    if regressions:
        lines.append("")
        for entry in regressions:
            lines.append(f"- ⚠ {entry}")
    for key in only_before:
        lines.append(f"- `{key}` ran only in `{before_label}`")
    for key in only_after:
        lines.append(f"- `{key}` ran only in `{after_label}`")
    lines.append("")

    lines.extend(_level_section(clips, _run_sets(before) or _run_sets(after)))

    lines.append("## What ran")
    lines.append("")
    for before_key, after_key in pairs:
        for side, run, engine_key in (("before", before, before_key), ("after", after, after_key)):
            metadata = run["engines"][engine_key].get("metadata", {})
            bits = [
                f"`{engine_key}`",
                side,
                run["label"],
            ]
            if metadata.get("sha"):
                bits.append(f"oppi `{metadata['sha'][:9]}`")
            if metadata.get("ref"):
                bits.append(f"ref `{metadata['ref']}`")
            if metadata.get("roles"):
                roles = metadata["roles"]
                live = roles.get("live", {}).get("model", "?")
                batch = roles.get("batch", {}).get("model", "?")
                bits.append(f"live `{live}`, batch `{batch}`")
            if metadata.get("chunk_ms"):
                bits.append(f"{metadata['chunk_ms']} ms chunks")
            if metadata.get("preferred"):
                bits.append("preferred " + ",".join(metadata["preferred"]) + ", language auto")
            elif metadata.get("preferred_note"):
                bits.append("no --preferred at this ref (language auto, session language only)")
            if metadata.get("conversion_s"):
                bits.append(f"model conversion {metadata['conversion_s']:.0f} s")
            if metadata.get("binary_version"):
                bits.append(f"yuwp-asr {metadata['binary_version']}")
            memory = metadata.get("server_memory") or {}
            if memory.get("peak_phys_footprint_gb") is not None:
                bits.append(f"server peak footprint {memory['peak_phys_footprint_gb']:.2f} GB")
            if memory.get("cohere_resident_gb") is not None:
                bits.append(f"CohereKit resident {memory['cohere_resident_gb']:.2f} GB")
            if memory.get("rss_at_stop_gb") is not None:
                bits.append(f"server RSS at stop {memory['rss_at_stop_gb']:.2f} GB")
            determinism = run["engines"][engine_key].get("determinism") or {}
            if determinism.get("identical") is not None:
                bits.append(
                    f"determinism repeat {determinism.get('repeat')}: "
                    + ("identical timelines" if determinism["identical"] else "NOT identical")
                )
            load = run["engines"][engine_key].get("load", {}).get("before", {}).get("gpu_processes", [])
            if load:
                bits.append("other GPU work: " + ", ".join(sorted({item["command"] for item in load})))
            lines.append("- " + ", ".join(bits))
    lines.append("")

    lines.append("## Metric definitions")
    lines.append("")
    lines.append(
        "All latencies are **audio time**: the audio position of the step that first showed or "
        "committed a word, not wall time, so they do not depend on GPU speed (`step_ms` is kept as a "
        "side metric only). Units are Yuwp-normalized words for spaced scripts and characters inside "
        "CJK tokens. A set's error rate is WER for spaced scripts, CER for zh/ja; FLEURS mixes both "
        "per clip. Live = text at stop before the final pass; final = the stop-pass text."
    )
    lines.append("")
    lines.append(
        "- **TTFW**: reference speech onset → first displayed word.\n"
        "- **Commit latency**: reference word end → the audio time the word became committed "
        "(p50/p90 over reference units).\n"
        "- **Flicker**: displayed units later changed or removed, per reference unit, separately for "
        "tentative (never committed) and committed text.\n"
        "- **Burst rate**: share of newly committed units arriving in a step that commits ≥ 3 units "
        "or that the engine flags as a window-cap/forced commit.\n"
        "- **Script drift**: units in a script the reference never uses (kana or Latin in a "
        "Han-only reference, Han in an English one), live and final; digits are not a script.\n"
        "- **Live lag at stop**: reference units after the last displayed one (the frontier), all "
        "reference units missing including interior misses, and the audio behind = clip end − "
        "reference end of the last displayed unit.\n"
        "- **Final-pass regressions / fixes**: units the live text had right and the final pass got "
        "wrong (e.g. 身体→尸体), and units it fixed.\n"
        f"- **Regression flag thresholds**: error +{ERROR_NOISE_PT:.2f} pt, latency +{LATENCY_NOISE_MS:.0f} ms, "
        f"flicker rate +{RATE_NOISE * 100:.2f} pp, any increase in phantoms or missing-before-pause, "
        "or a new runaway clip."
    )
    lines.append("")

    for before_key, after_key in pairs:
        lines.append(f"## Engine `{pair_name(before_key, after_key)}`")
        lines.append("")
        before_sets = before["engines"][before_key].get("sets", {})
        after_sets = after["engines"][after_key].get("sets", {})
        for set_name in _set_order(set(before_sets) | set(after_sets)):
            before_set = before_sets.get(set_name)
            after_set = after_sets.get(set_name)
            lines.append(f"### `{set_name}`")
            lines.append("")
            if before_set is None or after_set is None:
                lines.append("_missing from one run_")
                lines.append("")
                continue
            metric = after_set.get("metric", "wer")
            note = (
                " Pause takes mix A/B languages, so accuracy is scored on the other sets."
                if set_name == "pause-36" else ""
            )
            lines.append(
                f"{after_set['clips']} clips, {after_set['reference_units']} reference units "
                f"(metric: {metric}).{note}"
            )
            lines.append("")
            lines.append("| metric | before | after | Δ |")
            lines.append("| --- | --- | --- | --- |")
            for label, before_value, after_value, regressed in _rows_for_set(
                before_set, after_set, metric, set_name
            ):
                flag = " ⚠" if regressed else ""
                lines.append(f"| {label} | {before_value} | {after_value} |{flag} |")
            lines.append("")
        lines.append("")

    lines.append("## Determinism")
    lines.append("")
    for side, run in (("before", before), ("after", after)):
        for engine_key, engine_summary in run.get("engines", {}).items():
            determinism = engine_summary.get("determinism") or {}
            if determinism.get("identical") is None:
                lines.append(f"- {side} `{engine_key}` `{run['label']}`: not checked (no `--repeat`).")
                continue
            clips = ", ".join(entry["clip"] for entry in determinism.get("clips", []))
            verdict = "identical" if determinism["identical"] else "NOT identical"
            lines.append(
                f"- {side} `{engine_key}` `{run['label']}`: {verdict} timelines on "
                f"{len(determinism.get('clips', []))} clips ({clips})."
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(
    *,
    before_label: str,
    after_label: str,
    out: Path | None,
    runs_dir: Path | None = None,
    clips_path: Path | None = None,
) -> int:
    directory = runs_dir or RUNS_DIR
    before = load_run(before_label, directory)
    after = load_run(after_label, directory)
    manifest = clips_path or CLIPS_PATH
    clips = read_clips(manifest) if manifest.exists() else []
    text = render(before_label, after_label, before, after, clips)
    destination = out or DEFAULT_OUT
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)
    print(f"wrote {destination}")
    return 0
