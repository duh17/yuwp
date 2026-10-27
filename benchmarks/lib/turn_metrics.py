"""Turn-detection metrics shared by replay runs and the offline simulator.

Timeline: trial audio is 24 kHz; sample s is captured at sched(s) = (s + 1) / 24000 / speed
seconds after t0 (the replay sends frame k at (k + 1) * 20 ms / speed).

Commit point (audio time): `speech_stopped.audio_end_ms` of the committed item
(server) or the deciding frame end (sim), in 24 kHz samples. When a server sends
no speech_stopped for an item, the point is the audio sent when the commit
arrived (an upper bound).

Per pause between segment i and i+1 (window = after seg_i's last voiced sample,
before seg_{i+1}'s first voiced sample):
  cut (arrival)  some `committed` arrived with sched(end_i) < t < sched(start_{i+1})  [real-time runs]
  cut (audio)    some commit point p with end_i < p <= start_{i+1}                   [sim, fast runs]
A cut in a midthought pause is a false cut-off; in a between_thought pause, a split.

Edges: a commit point p means the decision saw samples [0, p). p <= last voiced
sample of a segment is inside it (speech_start < p <= speech_end); p ==
speech_start of the next segment still counts as a pause cut (it used none of
that segment).

Final commit: the first commit whose point is past the last voiced sample of the
trial (p > final_end), i.e. a decision that heard all of the speech. Endpoint latency = its arrival time - sched(final voiced sample)
(wall, real-time runs) and (point - final voiced sample) / 24000 (audio,
algorithmic). No final commit before the cap = censored: +inf latency, counted
in "> 2 s" and listed separately. ASR latency = final committed -> its
transcription.completed arrival. Intra-segment commits: points inside a
segment's voiced span (splits inside one utterance); spurious: before the first
voiced sample.

Turn cut-off (trial level): each segment is one user turn or part of one (a
test-set clip, a TTS take or its halves, a span of personal dictation), so a trial is
cut off when any commit lands inside a segment's voiced span or in a midthought
pause. A pause counts as cut here when either the audio-time or (real time) the
arrival test says so, so a commit decided inside the pause but delivered after
the resume still cuts the turn. The headline false cut-off stays the
arrival-based test for real-time runs (audio-time for sim/fast) per the brief. Rate over trials with a Wilson CI; between_thought pauses may split
freely. The designed-pause false cut-off above only sees the inserted pause;
this one also catches commits at a clip's own internal pauses.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from .turn_common import WIRE_RATE, load_label, percentile, wilson

COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"


PAUSE_BINS = ((0.3, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, math.inf))


def pause_bin(seconds: float) -> str:
    for lo, hi in PAUSE_BINS:
        if seconds < hi:
            return f"{lo}-{hi}"
    return "?"


def server_commits(result: dict) -> list[dict]:
    """Commits from a replay trial's event log, in arrival order."""
    stopped: dict[str, int] = {}
    completed: dict[str, float] = {}
    commits = []
    for event in result.get("events", []):
        kind = event["type"]
        if kind == "input_audio_buffer.speech_stopped":
            stopped[event.get("item_id", "")] = int(event["audio_end_ms"]) * WIRE_RATE // 1000
        elif kind == "input_audio_buffer.committed":
            item = event.get("item_id", "")
            commits.append({
                "item_id": item,
                "point": stopped.get(item, event.get("sent_samples", 0)),
                "point_from": "speech_stopped" if item in stopped else "sent_samples",
                "t": event["t"],
            })
        elif kind in (COMPLETED, FAILED):
            completed[event.get("item_id", "")] = event["t"]
    for commit in commits:
        commit["t_completed"] = completed.get(commit["item_id"])
    return commits


def trial_outcome(label: dict, commits: list[dict], speed: float = 1.0, wall: bool = False) -> dict:
    def sched(sample: int) -> float:
        return (sample + 1) / WIRE_RATE / speed

    segments = label["segments"]
    final_end = label["final_speech_end"]
    pauses = []
    for index in range(len(segments) - 1):
        end_i = segments[index]["speech_end"]
        start_next = segments[index + 1]["speech_start"]
        cut_audio = any(end_i < c["point"] <= start_next for c in commits)
        cut_arrival = any(sched(end_i) < c["t"] < sched(start_next) for c in commits) if wall else None
        if "pause_kinds" in label:  # natural recordings label each pause
            kind = label["pause_kinds"][index]
            pause_s = pause_bin(label["pause_durations"][index])
        else:
            kind = "midthought" if label["type"] == "midthought" else "between_thought"
            pause_s = label["pause_s"]
        pauses.append({
            "kind": kind,
            "pause_s": pause_s,
            "cut_audio": cut_audio,
            "cut_arrival": cut_arrival,
            "cut": cut_arrival if wall else cut_audio,
            "first_cut_ms": min(((c["point"] - end_i) * 1000 / WIRE_RATE for c in commits
                                 if end_i < c["point"] <= start_next), default=None),
        })
    final = next((c for c in commits if c["point"] > final_end), None)
    intra = sum(1 for c in commits for s in segments if s["speech_start"] < c["point"] <= s["speech_end"])
    # Each segment is one user turn (or one part of one): a commit inside its voiced
    # span or in a midthought pause ends the turn early.
    turn_cutoff = intra > 0 or any(p["cut_audio"] or bool(p["cut_arrival"]) for p in pauses if p["kind"] == "midthought")
    spurious = sum(1 for c in commits if c["point"] < segments[0]["speech_start"])
    outcome = {
        "trial_id": label["trial_id"],
        "type": label["type"],
        "source": label["source"],
        "condition": label["condition"],
        "pause_s": label["pause_s"],
        "pauses": pauses,
        "commits": len(commits),
        "intra_segment_commits": intra,
        "turn_cutoff": turn_cutoff,
        "spurious_commits": spurious,
        "censored": final is None,
        "latency_audio_s": math.inf if final is None else (final["point"] - final_end) / WIRE_RATE,
    }
    if wall:
        outcome["latency_wall_s"] = math.inf if final is None else final["t"] - sched(final_end)
        if final is not None and final.get("t_completed") is not None:
            outcome["asr_latency_s"] = final["t_completed"] - final["t"]
        outcome["point_sources"] = sorted({c.get("point_from", "") for c in commits})
    return outcome


def rate(flags: list[bool]) -> dict:
    hits = sum(1 for f in flags if f)
    p, lo, hi = wilson(hits, len(flags))
    return {"n": len(flags), "k": hits, "rate": p, "ci95": [lo, hi]}


def latency_stats(values: list[float]) -> dict:
    finite = [v for v in values if math.isfinite(v)]
    return {
        "n": len(values),
        "censored": len(values) - len(finite),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "mean_finite": sum(finite) / len(finite) if finite else math.nan,
        "frac_gt_2s": sum(1 for v in values if v > 2.0) / len(values) if values else math.nan,
    }


def aggregate(outcomes: list[dict], wall: bool) -> dict:
    mid = [(o, p) for o in outcomes for p in o["pauses"] if p["kind"] == "midthought"]
    between = [(o, p) for o in outcomes for p in o["pauses"] if p["kind"] == "between_thought"]
    summary: dict = {"trials": len(outcomes)}

    def grouped(pairs, key):
        groups = defaultdict(list)
        for o, p in pairs:
            groups[key(o, p)].append(p["cut"])
        return {str(k): rate(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}

    summary["false_cutoff"] = {
        "overall": rate([p["cut"] for _, p in mid]),
        "by_pause": grouped(mid, lambda o, p: p["pause_s"]),
        "by_source": grouped(mid, lambda o, p: o["source"] if o["condition"] == "clean" else f"{o['source']}-{o['condition']}"),
    }
    if wall:
        summary["false_cutoff"]["audio_time_overall"] = rate([p["cut_audio"] for _, p in mid])
        summary["false_cutoff"]["arrival_vs_audio_disagree"] = sum(1 for _, p in mid if p["cut_audio"] != p["cut_arrival"])
    summary["splits"] = {
        "overall": rate([p["cut"] for _, p in between]),
        "by_pause": grouped(between, lambda o, p: p["pause_s"]),
    }
    key = "latency_wall_s" if wall else "latency_audio_s"
    summary["latency"] = {"overall": latency_stats([o[key] for o in outcomes])}
    by_type = defaultdict(list)
    for o in outcomes:
        by_type[o["type"]].append(o[key])
    summary["latency"]["by_type"] = {k: latency_stats(v) for k, v in sorted(by_type.items())}
    if wall:
        summary["latency_audio"] = latency_stats([o["latency_audio_s"] for o in outcomes])
        asr = [o["asr_latency_s"] for o in outcomes if "asr_latency_s" in o]
        summary["asr_latency"] = {"n": len(asr), "p50": percentile(asr, 50), "p95": percentile(asr, 95)}
    by_source = defaultdict(list)
    by_type_cut = defaultdict(list)
    for o in outcomes:
        by_source[o["source"] if o["condition"] == "clean" else f"{o['source']}-{o['condition']}"].append(o["turn_cutoff"])
        by_type_cut[o["type"]].append(o["turn_cutoff"])
    summary["turn_cutoff"] = {
        "overall": rate([o["turn_cutoff"] for o in outcomes]),
        "by_type": {k: rate(v) for k, v in sorted(by_type_cut.items())},
        "by_source": {k: rate(v) for k, v in sorted(by_source.items())},
    }
    summary["intra_segment_commits_per_trial"] = (
        sum(o["intra_segment_commits"] for o in outcomes) / len(outcomes) if outcomes else math.nan
    )
    summary["trials_with_intra_segment_commit"] = rate([o["intra_segment_commits"] > 0 for o in outcomes])
    summary["spurious_commits"] = sum(o["spurious_commits"] for o in outcomes)
    summary["censored"] = [o["trial_id"] for o in outcomes if o["censored"]]
    return summary


def score_run(root: Path, run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    speed = meta.get("speed", 1.0)
    wall = speed == 1.0
    outcomes, errors, pacing = [], [], []
    for line in (run_dir / "trials.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        result = json.loads(line)
        if result.get("errors"):
            errors.append({"trial_id": result["trial_id"], "errors": result["errors"]})
        if not result.get("events") and result.get("errors"):
            continue
        label = load_label(root, result["trial_id"])
        outcome = trial_outcome(label, server_commits(result), speed, wall)
        outcome["commit_points"] = [c["point"] for c in server_commits(result)]
        outcomes.append(outcome)
        if result.get("pacing_ms"):
            pacing.append(result["pacing_ms"])
    summary = aggregate(outcomes, wall)
    summary["harness_errors"] = errors
    summary["pacing_ms"] = {
        "trials": len(pacing),
        "p50_of_p50": percentile([p["p50"] for p in pacing], 50),
        "max_p99": max((p["p99"] for p in pacing), default=math.nan),
        "max_late": max((p["max"] for p in pacing), default=math.nan),
        "max_last_frame": max((p["last"] for p in pacing), default=math.nan),
    }
    summary["meta"] = meta
    summary["headline"] = {
        "turn": meta["turn_label"],
        "speed": speed,
        "trials": len(outcomes),
        "harness_errors": len(errors),
        "false_cutoff": summary["false_cutoff"]["overall"],
        "latency_p50": summary["latency"]["overall"]["p50"],
        "latency_p95": summary["latency"]["overall"]["p95"],
        "asr_p50": summary.get("asr_latency", {}).get("p50"),
        "pacing_max_late_ms": summary["pacing_ms"]["max_late"],
    }
    summary["outcomes"] = outcomes
    return summary
