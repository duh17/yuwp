"""`turn report`: markdown tables from replay runs, agreement checks, and sim sweeps.

Sections: dataset composition + disk sizes, real-time replay baselines per
set, fast-vs-real-time agreement (same set/config, different --speed),
sim-vs-server agreement (`turn sim agree`), simulated server_vad and the
Smart Turn Pareto frontiers per eagerness, and the recommended policy per
eagerness.

Recommendation rule (per eagerness; max timeout T = 2/4/8 s): candidates are
Smart Turn policies with that T whose designed-pause false cut-off rate AND
turn cut-off rate (any commit inside a turn) are within budget on BOTH the
`full` set and the `personal_tune` split; budgets are the simulated server_vad
rates on that same set:
  high    <= server_vad 1000
  medium  <= server_vad 2000   (today's Oppi setting)
  low     <= 0.5 x server_vad 2000
Among candidates pick the lowest mean endpoint latency (expected wait; p50 alone
rewards policies that commit confident turns at the gate and park every doubtful
one at the max timeout), averaged over the selection sets (ties: p95, then
false cut-off). Reported personal numbers use the disjoint
`personal_test` split. Without personal sweeps the rule runs on `full` alone.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from .turn_common import eval_root, load_label, load_set, set_file, write_json
from .turn_metrics import score_run

BUDGETS = {"high": ("server_vad-1000", 1.0), "medium": ("server_vad-2000", 1.0), "low": ("server_vad-2000", 0.5)}
TYPES = ("complete_single", "midthought", "between_thought", "personal_dictation")


def ms(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if math.isinf(value):
        return "∞"
    return f"{value * 1000:.0f}"


def pct(entry: dict | None, ci: bool = True) -> str:
    if not entry or not entry.get("n"):
        return "–"
    text = f"{entry['rate'] * 100:.1f}%"
    if ci:
        text += f" [{entry['ci95'][0] * 100:.1f}, {entry['ci95'][1] * 100:.1f}]"
    return text + f" ({entry['k']}/{entry['n']})"


def short_pct(entry: dict | None) -> str:
    if not entry or not entry.get("n"):
        return "–"
    return f"{entry['rate'] * 100:.0f}% ({entry['k']}/{entry['n']})"


def bucket_key(key: str) -> float:
    try:
        return float(key.split("-")[0])
    except ValueError:
        return math.inf


def buckets_of(summaries: list[dict]) -> list[str]:
    keys = {k for s in summaries for k in s["false_cutoff"]["by_pause"]}
    return sorted(keys, key=bucket_key)


def du(path: Path) -> str:
    if not path.exists():
        return "–"
    out = subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()
    return out[0] if out else "–"


# ----------------------------------------------------------------------------
# Composition


def composition(root: Path) -> list[str]:
    lines = ["## Dataset composition", ""]
    for set_name in ("headline", "full", "personal_headline", "personal_tune", "personal_test"):
        if not set_file(root, set_name).exists():
            continue
        ids = load_set(root, set_name)
        counts: Counter = Counter()
        seconds = speech = 0.0
        pause_kinds: Counter = Counter()
        for trial_id in ids:
            label = load_label(root, trial_id)
            source = label["source"] + ("" if label["condition"] == "clean" else f"-{label['condition']}")
            key = label["pause_s"] if "pause_kinds" not in label else label["language"]
            counts[(label["type"], source, key)] += 1
            seconds += label["samples"] / label["rate"]
            speech += (label["final_speech_end"] - label["segments"][0]["speech_start"]) / label["rate"]
            pause_kinds.update(label.get("pause_kinds", []))
        lines += [f"### `{set_name}`: {len(ids)} trials, {seconds / 3600:.2f} h of trial audio "
                  f"({speech / 3600:.2f} h from first to last voiced sample)", "",
                  "| type | source | pause (s) / language | trials |", "|---|---|---|---:|"]
        for (kind, source, key), n in sorted(counts.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
            lines.append(f"| {kind} | {source} | {key if key is not None else '–'} | {n} |")
        if pause_kinds:
            lines.append(f"\nLabeled internal pauses: {dict(pause_kinds)}")
        lines.append("")
    for name, path in (("human", root / "sources/human/index.jsonl"), ("synth", root / "sources/synth/index.jsonl")):
        if not path.exists():
            continue
        records = list({json.loads(l).get("take_id") or json.loads(l)["clip_id"]: json.loads(l)
                        for l in path.read_text().splitlines() if l.strip()}.values())
        if name == "human":
            c = Counter((x["dataset"], x["language"], "complete" if x["complete"] else "incomplete") for x in records)
            lines += ["Test-set source clips: " + ", ".join(f"{d}/{l}/{k} {n}" for (d, l, k), n in sorted(c.items())), ""]
        else:
            gaps = sorted(t["natural_gap_s"] for t in records)
            spoken = sum(1 for t in records if t.get("filler_spoken", True))
            lines += [f"Synthetic takes: {len(records)} over {len(Counter(t['voice'] for t in records))} voices; "
                      f"filler spoken in {spoken}; natural gap at the filler median {gaps[len(gaps) // 2]:.2f} s, "
                      f"p90 {gaps[int(0.9 * (len(gaps) - 1))]:.2f} s, max {gaps[-1]:.2f} s", ""]
    personal_summary = root / "personal" / "summary.json"
    if personal_summary.exists():
        summary = json.loads(personal_summary.read_text())
        lines += [f"Personal dictation: {summary['recordings']} recordings sampled from {summary['candidates']} eligible "
                  f"({summary['speech_seconds'] / 60:.0f} min of speech span). Labeling: {summary['labeling']}.", "",
                  "| pause kind | n | p10 | p25 | p50 | p75 | p90 | p95 | p99 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for kind, q in summary["pause_quantiles"].items():
            lines.append(f"| {kind} | {q.get('n', 0)} | " + " | ".join(f"{q.get(f'p{p}', math.nan):.2f}" for p in (10, 25, 50, 75, 90, 95, 99)) + " |")
        lines += ["", "| pause kind | " + " | ".join(next(iter(summary["pause_histogram"].values())).keys()) + " |",
                  "|---|" + "---:|" * len(next(iter(summary["pause_histogram"].values())))]
        for kind, hist in summary["pause_histogram"].items():
            lines.append(f"| {kind} | " + " | ".join(str(v) for v in hist.values()) + " |")
        check = root / "personal" / "label-check-asr.json"
        if check.exists():
            c = json.loads(check.read_text())
            lines += ["", f"Second-rule label check (ASR prefix punctuation): {c['pauses']} pauses, agreement "
                      f"{c['agreement'] * 100:.1f}%, confusion (rule1|rule2) {c['confusion']}"]
        lines.append("")
    lines += ["Disk (local-only, `eval/`):", "", "| path | size |", "|---|---:|"]
    for sub in ("hf", "sources/human", "sources/synth", "sets", "personal", "runs", "sim", "models"):
        lines.append(f"| `{sub}` | {du(root / sub)} |")
    lines += [f"| total `eval/` | {du(root)} |", ""]
    return lines


# ----------------------------------------------------------------------------
# Replay runs


def load_runs(root: Path, names: list[str] | None) -> list[dict]:
    runs_dir = root / "runs"
    dirs = [runs_dir / n if not Path(n).is_absolute() else Path(n) for n in names] if names else sorted(runs_dir.glob("*"))
    runs = []
    for run_dir in dirs:
        # Re-score from the raw event log so every run uses the current metric code.
        if (run_dir / "summary.json").exists():
            summary = score_run(root, run_dir)
            write_json(run_dir / "summary.json", summary)
            summary["dir"] = run_dir
            runs.append(summary)
    return runs


def baseline_table(runs: list[dict]) -> list[str]:
    realtime = [r for r in runs if r["meta"]["speed"] == 1.0]
    lines: list[str] = []
    for set_name in sorted({r["meta"]["set"] for r in realtime}):
        group = [r for r in realtime if r["meta"]["set"] == set_name]
        buckets = buckets_of(group)
        lines += [f"## Real-time replay: `{set_name}`", "",
                  "| run | config | trials | harness errors | designed-pause false cut-off (95% CI) | turn cut-off (95% CI) | "
                  + " | ".join(f"P {b}s" for b in buckets)
                  + " | latency p50 / p90 / p95 ms | > 2 s | ASR p50 / p95 ms | splits | intra-seg commits/trial | load start→end | pacing p50 / max late ms |",
                  "|---|---|---:|---:|---|---|" + "---|" * len(buckets) + "---|---:|---|---|---:|---|---|"]
        for run in group:
            fc, lat, asr, meta = run["false_cutoff"], run["latency"]["overall"], run.get("asr_latency", {}), run["meta"]
            load = f"{meta.get('loadavg_start', [math.nan])[0]:.1f}→{meta.get('loadavg_end', [math.nan])[0]:.1f}" if "loadavg_start" in meta else "–"
            lines.append(
                f"| `{meta['run_id']}` | {meta['turn_label']} | {run['trials']} | {len(run['harness_errors'])} | {pct(fc['overall'])} | "
                f"{pct(run['turn_cutoff']['overall'])} | "
                + " | ".join(short_pct(fc["by_pause"].get(b)) for b in buckets)
                + f" | {ms(lat['p50'])} / {ms(lat['p90'])} / {ms(lat['p95'])} | {lat['frac_gt_2s'] * 100:.1f}% | "
                f"{ms(asr.get('p50'))} / {ms(asr.get('p95'))} | {short_pct(run['splits']['overall'])} | "
                f"{run['intra_segment_commits_per_trial']:.2f} | {load} | "
                f"{run['pacing_ms']['p50_of_p50']:.2f} / {run['pacing_ms']['max_late']:.1f} |")
        sources = sorted({s for r in group for s in r["false_cutoff"]["by_source"]})
        lines += ["", "False cut-off by source:", "", "| config | " + " | ".join(sources) + " |", "|---|" + "---|" * len(sources)]
        for run in group:
            lines.append(f"| {run['meta']['turn_label']} | " + " | ".join(pct(run["false_cutoff"]["by_source"].get(s)) for s in sources) + " |")
        lines += ["", "Latency by trial type (p50 / p95 ms), audio-time latency, and arrival-vs-audio cut disagreements:", "",
                  "| config | " + " | ".join(TYPES) + " | audio-time p50 / p95 | disagreements |", "|---|" + "---|" * len(TYPES) + "---|---:|"]
        for run in group:
            by = run["latency"]["by_type"]
            audio = run.get("latency_audio", {})
            lines.append(f"| {run['meta']['turn_label']} | "
                         + " | ".join(f"{ms(by[t]['p50'])} / {ms(by[t]['p95'])}" if t in by else "–" for t in TYPES)
                         + f" | {ms(audio.get('p50'))} / {ms(audio.get('p95'))} | {run['false_cutoff'].get('arrival_vs_audio_disagree', '–')} |")
        lines.append("")
    return lines


def speed_agreement(runs: list[dict]) -> list[str]:
    rows = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        groups.setdefault((run["meta"]["set"], run["meta"]["turn_label"]), []).append(run)
    for (set_name, label), group in sorted(groups.items()):
        realtime = [r for r in group if r["meta"]["speed"] == 1.0]
        for base in realtime[-1:]:
            base_points = {o["trial_id"]: o["commit_points"] for o in base["outcomes"]}
            for other in (r for r in group if r["meta"]["speed"] != 1.0):
                other_points = {o["trial_id"]: o["commit_points"] for o in other["outcomes"]}
                common = sorted(set(base_points) & set(other_points))
                exact = sum(base_points[t] == other_points[t] for t in common)
                rows.append(f"| {set_name} | {label} | x{other['meta']['speed']:g} | {len(common)} | {exact} | "
                            f"{pct(base['false_cutoff']['audio_time_overall'], False)} vs {pct(other['false_cutoff']['overall'], False)} | "
                            f"{len(other['harness_errors'])} | {other['meta'].get('wall_minutes', '–')} vs {base['meta'].get('wall_minutes', '–')} |")
    if not rows:
        return []
    return ["## Fast vs real-time agreement (audio-time commit points)", "",
            "| set | config | speed | trials | identical commit lists | false cut-off, audio-time: real-time vs fast | fast errors | wall min fast vs rt |",
            "|---|---|---|---:|---:|---|---:|---|", *rows, ""]


def sim_agreement(runs: list[dict]) -> list[str]:
    rows = []
    for run in runs:
        path = run["dir"] / "sim-agreement.json"
        if path.exists():
            a = json.loads(path.read_text())
            frames = a.get("final_delta_frames")
            spread = ", ".join(f"{k}: {v}" for k, v in frames.items()) if frames else "–"
            mean = a.get("final_delta_mean_ms")
            rows.append(f"| {run['meta']['set']} | {run['meta']['turn_label']} x{run['meta']['speed']:g} | "
                        f"{run['meta'].get('server_build') or '–'} | `{a.get('policy', '–')}` | {a['trials']} | "
                        f"{a['exact_commit_lists']} | {a['pause_decisions_agree']} | "
                        f"{a['final_commit_exact']}/{a['finals_compared']} | {a['final_commit_within_1_frame']}/{a['finals_compared']} | "
                        f"{spread} | {'–' if mean is None else f'{mean:+.0f}'} |")
    if not rows:
        return []
    return ["## Simulator vs server (commit points)", "",
            "Final-commit offset = sim minus server in 36 ms Silero frames (positive: sim commits later).", "",
            "| set | run | server build | sim policy | trials | identical commit lists | pause cut decisions agree | "
            "final commit exact | final within 1 frame | final offset frames: count | mean offset ms |",
            "|---|---|---|---|---:|---:|---:|---|---|---|---:|", *rows, ""]


DECISION_CONFIGS = ("semantic_vad-high", "semantic_vad-medium", "semantic_vad-low",
                    "server_vad-500", "server_vad-1000", "server_vad-2000")
SIM_EQUIVALENT = {"semantic_vad-high": "map-high-g216-y0.5-r504-wnow",
                  "semantic_vad-medium": "map-medium-g1008-y0.5-r144-wnow",
                  "semantic_vad-low": "map-low-g1008-y0.5-rnone-wnow"}


def decision_tables(runs: list[dict], sweeps: dict[str, dict]) -> list[str]:
    """The headline decision tables: latest real-time run per config on headline and
    personal_headline, plus the simulated held-out personal_test rows for the same configs."""
    lines = ["## Decision tables", ""]
    header = ("| config | build | false cut-off at thinking pauses (95% CI) | turn cut-off (95% CI) | "
              "endpoint latency p50 / p95 ms | > 2 s | ASR commit→completed p50 / p95 ms | load start→end |")
    for set_name in ("headline", "personal_headline"):
        latest = {}
        for run in runs:
            meta = run["meta"]
            if meta["set"] == set_name and meta["speed"] == 1.0 and meta["turn_label"] in DECISION_CONFIGS:
                if meta["turn_label"] not in latest or meta["run_id"] > latest[meta["turn_label"]]["meta"]["run_id"]:
                    latest[meta["turn_label"]] = run
        if not latest:
            continue
        lines += [f"### Real time, `{set_name}`", "", header, "|---|---|---|---|---|---:|---|---|"]
        for config in DECISION_CONFIGS:
            run = latest.get(config)
            if not run:
                continue
            lat, asr, meta = run["latency"]["overall"], run.get("asr_latency", {}), run["meta"]
            load = (f"{meta['loadavg_start'][0]:.1f}→{meta['loadavg_end'][0]:.1f}"
                    if meta.get("loadavg_start") and meta.get("loadavg_end") else "–")
            lines.append(f"| {config} | {meta.get('server_build') or 'master eafdf6e'} | {pct(run['false_cutoff']['overall'])} | "
                         f"{pct(run['turn_cutoff']['overall'])} | {ms(lat['p50'])} / {ms(lat['p95'])} | "
                         f"{lat['frac_gt_2s'] * 100:.1f}% | {ms(asr.get('p50'))} / {ms(asr.get('p95'))} | {load} |")
        lines.append("")
    if "personal_test" in sweeps:
        policies = sweeps["personal_test"]["policies"]
        lines += ["### Simulated, held-out `personal_test` (the decision set; audio-time, no processing latency)", "",
                  "| config | sim policy | false cut-off at thinking pauses (95% CI) | turn cut-off (95% CI) | "
                  "endpoint latency mean / p50 / p95 ms | > 2 s |", "|---|---|---|---|---|---:|"]
        for config in DECISION_CONFIGS:
            name = SIM_EQUIVALENT.get(config, config)
            p = policies.get(name)
            if not p:
                continue
            lat = p["latency"]["overall"]
            lines.append(f"| {config} | `{name}` | {pct(p['false_cutoff']['overall'])} | {pct(p['turn_cutoff']['overall'])} | "
                         f"{ms(lat['mean_finite'])} / {ms(lat['p50'])} / {ms(lat['p95'])} | {lat['frac_gt_2s'] * 100:.1f}% |")
        lines.append("")
    return lines


# ----------------------------------------------------------------------------
# Sim sweeps


def load_sweep(root: Path, set_name: str) -> dict | None:
    for name in ("sweep.json", "sweep-server-vad.json"):
        path = root / "sim" / set_name / name
        if path.exists():
            return json.loads(path.read_text())
    return None


def pareto(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    frontier, best = [], math.inf
    for fcr, lat, name in sorted(points, key=lambda p: (p[0], p[1])):
        if lat < best:
            frontier.append((fcr, lat, name))
            best = lat
    return frontier


def policy_header(buckets: list[str], lead: str = "| policy ") -> list[str]:
    return [lead + "| designed-pause false cut-off (95% CI) | turn cut-off (95% CI) | " + " | ".join(f"P {b}s" for b in buckets)
            + " | latency mean / p50 / p90 / p95 ms | > 2 s | splits | intra-seg/trial |",
            "|---" * lead.count("|") + "|---|---|" + "---|" * len(buckets) + "---|---:|---|---:|"]


def policy_cells(s: dict, buckets: list[str]) -> str:
    fc, lat = s["false_cutoff"], s["latency"]["overall"]
    return (f"{pct(fc['overall'])} | {pct(s['turn_cutoff']['overall'])} | "
            + " | ".join(short_pct(fc["by_pause"].get(b)) for b in buckets)
            + f" | {ms(lat['mean_finite'])} / {ms(lat['p50'])} / {ms(lat['p90'])} / {ms(lat['p95'])} | "
            f"{lat['frac_gt_2s'] * 100:.1f}% | {short_pct(s['splits']['overall'])} | {s['intra_segment_commits_per_trial']:.2f} |")


def sim_section(sweep: dict, set_name: str, frontier_rows: int) -> list[str]:
    policies = sweep["policies"]
    buckets = buckets_of(list(policies.values()))
    lines = [f"## Simulated policies on `{set_name}` ({sweep['trials']} trials; audio-time, no processing latency)", "",
             "### server_vad", "", *policy_header(buckets)]
    lines += [f"| `{n}` | " + policy_cells(s, buckets) for n, s in policies.items() if s["policy"]["kind"] == "server_vad"]
    lines.append("")
    for eagerness in ("high", "medium", "low"):
        group = {n: s for n, s in policies.items() if s["policy"].get("eagerness") == eagerness}
        if not group:
            continue
        for cut, metric in (("turn_cutoff", "mean_finite"), ("false_cutoff", "p95")):
            front = pareto([(s[cut]["overall"]["rate"], s["latency"]["overall"][metric], n) for n, s in group.items()])
            step = max(1, math.ceil(len(front) / frontier_rows))
            cut_name = "turn cut-off" if cut == "turn_cutoff" else "designed-pause false cut-off"
            metric_name = "mean latency" if metric == "mean_finite" else f"latency {metric}"
            lines += [f"### Pareto frontier `{eagerness}` (T = {group[next(iter(group))]['policy']['timeout_ms']} ms): "
                      f"{cut_name} vs {metric_name} ({len(front)} of {len(group)} policies on the frontier, every {step}th shown)",
                      "", *policy_header(buckets)]
            lines += [f"| `{name}` | " + policy_cells(group[name], buckets) for _, _, name in front[::step]]
            lines.append("")
    return lines


def recommend(sweeps: dict[str, dict], window: str | None = None) -> dict[str, dict]:
    """Best policy per eagerness under the budget rule; `window` restricts the scored-window variant."""
    selection_sets = [name for name in ("full", "personal_tune") if name in sweeps]
    picks = {}
    for eagerness, (ref, factor) in BUDGETS.items():
        budgets = {s: sweeps[s]["policies"][ref]["false_cutoff"]["overall"]["rate"] * factor for s in selection_sets}
        turn_budgets = {s: sweeps[s]["policies"][ref]["turn_cutoff"]["overall"]["rate"] * factor for s in selection_sets}
        names = [n for n, p in sweeps["full"]["policies"].items()
                 if p["policy"].get("eagerness") == eagerness and not p["policy"].get("tag")
                 and (window is None or p["policy"].get("window", "now") == window)]
        candidates = []
        for name in names:
            per_set = [sweeps[s]["policies"][name] for s in selection_sets]
            if all(p["false_cutoff"]["overall"]["rate"] <= budgets[s] + 1e-12
                   and p["turn_cutoff"]["overall"]["rate"] <= turn_budgets[s] + 1e-12
                   for s, p in zip(selection_sets, per_set)):
                mean = sum(p["latency"]["overall"]["mean_finite"] for p in per_set) / len(per_set)
                p95 = sum(p["latency"]["overall"]["p95"] for p in per_set) / len(per_set)
                fcr = sum(p["false_cutoff"]["overall"]["rate"] for p in per_set) / len(per_set)
                candidates.append((mean, p95, fcr, name))
        if candidates:
            _, _, _, name = min(candidates)
            picks[eagerness] = {"name": name, "policy": sweeps["full"]["policies"][name]["policy"], "budgets": budgets,
                                "turn_budgets": turn_budgets,
                                "ref": ref, "factor": factor, "candidates": len(candidates), "selection_sets": selection_sets}
    return picks


def window_section(sweeps: dict[str, dict]) -> list[str]:
    """Best policy per scored-window variant and eagerness, plus the port's current table."""
    full = sweeps["full"]["policies"]
    windows = sorted({p["policy"].get("window", "now") for p in full.values() if p["policy"]["kind"] != "server_vad"})
    report_sets = [s for s in ("full", "personal_tune", "personal_test") if s in sweeps]
    lines = ["## Scored window variants (best policy per variant under the budget rule)", "",
             "| eagerness | window | policy | " + " | ".join(f"{s} pause / turn cut-off" for s in report_sets)
             + " | " + " | ".join(f"{s} mean / p50 / p95 ms" for s in report_sets) + " |",
             "|---|---|---|" + "---|" * (2 * len(report_sets))]

    def row(eagerness: str, window: str, name: str) -> str:
        cells = [f"{pct(sweeps[s]['policies'][name]['false_cutoff']['overall'], False)} / "
                 f"{pct(sweeps[s]['policies'][name]['turn_cutoff']['overall'], False)}" for s in report_sets]
        cells += [f"{ms(sweeps[s]['policies'][name]['latency']['overall']['mean_finite'])} / "
                  f"{ms(sweeps[s]['policies'][name]['latency']['overall']['p50'])} / "
                  f"{ms(sweeps[s]['policies'][name]['latency']['overall']['p95'])}" for s in report_sets]
        return f"| {eagerness} | {window} | `{name}` | " + " | ".join(cells) + " |"

    for eagerness in BUDGETS:
        for name, summary in full.items():
            if summary["policy"].get("tag") == "port" and summary["policy"]["eagerness"] == eagerness:
                lines.append(row(eagerness, "now (port bb16e7f)", name))
        for window in windows:
            pick = recommend(sweeps, window).get(eagerness)
            lines.append(row(eagerness, window, pick["name"]) if pick else f"| {eagerness} | {window} | none within budget |"
                         + " |" * (2 * len(report_sets)))
    return lines + [""]


def recommendation_section(sweeps: dict[str, dict]) -> list[str]:
    if "full" not in sweeps or sweeps["full"]["policies"].get("server_vad-2000") is None:
        return []
    if not any(p["policy"]["kind"] != "server_vad" for p in sweeps["full"]["policies"].values()):
        return []
    picks = recommend(sweeps)
    if not picks:
        return ["## Recommendation", "", "No Smart Turn policy met the budgets.", ""]
    report_sets = [s for s in ("full", "personal_test", "headline", "personal_tune") if s in sweeps]
    lines = ["## Recommended policy per eagerness", "",
             f"Selected on {', '.join(f'`{s}`' for s in picks[next(iter(picks))]['selection_sets'])}; "
             "Personal numbers below are the held-out `personal_test` split.", ""]
    for eagerness, pick in picks.items():
        lines += [f"### `{eagerness}`: `{pick['name']}`", "",
                  f"Policy {json.dumps(pick['policy'])}; budget = {pick['ref']}{'' if pick['factor'] == 1 else ' x ' + str(pick['factor'])} "
                  + ", ".join(f"{s} pause ≤ {b * 100:.1f}% / turn ≤ {pick['turn_budgets'][s] * 100:.1f}%" for s, b in pick["budgets"].items())
                  + f"; {pick['candidates']} candidates met it.", ""]
        for set_name in report_sets:
            policies = sweeps[set_name]["policies"]
            buckets = buckets_of([policies[pick["name"]]])
            lines += [f"`{set_name}`:", "", *policy_header(buckets, "| policy ")]
            for name in (pick["name"], pick["ref"], "server_vad-500", "server_vad-1000", "server_vad-2000"):
                if name in policies and (name == pick["name"] or name.startswith("server_vad")):
                    row = f"| `{name}` | " + policy_cells(policies[name], buckets)
                    if row not in lines:
                        lines.append(row)
            sources = policies[pick["name"]]["false_cutoff"]["by_source"]
            by_type = policies[pick["name"]]["latency"]["by_type"]
            lines += ["", "By source (false cut-off): " + ", ".join(f"{k} {short_pct(v)}" for k, v in sorted(sources.items()))
                      + "; latency p50/p95 by type: " + ", ".join(f"{t} {ms(v['p50'])}/{ms(v['p95'])}" for t, v in by_type.items()), ""]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py turn report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-root")
    parser.add_argument("--runs", nargs="*", help="run ids/dirs (default: every run with summary.json)")
    parser.add_argument("--frontier-rows", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = eval_root(args.eval_root)
    runs = load_runs(root, args.runs)
    sweeps = {name: sweep for name in ("headline", "full", "personal_headline", "personal_tune", "personal_test")
              if (sweep := load_sweep(root, name))}
    lines = ["# Turn-detection eval tables", ""]
    lines += decision_tables(runs, sweeps)
    lines += composition(root)
    lines += baseline_table(runs)
    lines += speed_agreement(runs)
    lines += sim_agreement(runs)
    lines += recommendation_section(sweeps)
    if "full" in sweeps and any(p["policy"]["kind"] != "server_vad" for p in sweeps["full"]["policies"].values()):
        lines += window_section(sweeps)
    for set_name, sweep in sweeps.items():
        lines += sim_section(sweep, set_name, args.frontier_rows)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0
