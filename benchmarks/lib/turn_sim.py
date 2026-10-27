"""`turn sim`: offline turn-detection simulator over the labeled trial sets.

Reproduces the server's RealtimeTurnDetector (RealtimeAudio.swift) on the same
16 kHz timeline the server sees (PCM16 wire quantization + a numpy port of
PCMResampler24kTo16k), scoring Silero v6 (ONNX) on 576-sample frames:
speech starts on a frame >= threshold (0.5), frames >= threshold - 0.15 keep
the turn alive, and the turn commits once audio since the last such frame
reaches silence_duration_ms. Turn audio starts prefix_padding_ms (300) before
the start frame, limited to audio since the previous commit (the server's ring).

Semantic policies add Pipecat Smart Turn v3.2 (reference ONNX, preprocessing
of ref/smart-turn/inference.py) on the current turn's audio:

  threshold  g/theta/r/T: once silence >= g, score the turn; commit if
             P(complete) >= theta, else re-score every r ms of continued
             silence (r = none: score once), force-commit at silence >= T.
  wait-map   g/gamma/r/T: at silence >= g, score p and wait until silence >=
             g + (T - g) * (1 - p)^gamma (re-scoring every r ms updates the
             wait), so confident ends commit at g and doubtful ones wait up to T.

Speech resuming (a frame >= threshold - 0.15) cancels the pending decision and
the turn continues. All times are on the Silero 36 ms frame grid.

Scored window (`window`), first-class axis:
  now      turn start (incl. prefix) .. the deciding frame's end (all silence so far)
  trimR<k> turn start .. min(now, lastSpeechEnd + k ms), lastSpeechEnd = end of the
           latest frame scoring >= threshold - 0.15 (the detector's keep-alive
           edge, RealtimeTurnDetector.lastSpeechEnd)
  trimS<k> same, but the edge is the end of the latest frame scoring >= threshold
A trimmed window stops growing once now >= edge + k, so re-scoring it returns the
same P; trimmed policies score once (r = none).

`port-*` policies reproduce the first semvad-port table (bb16e7f, superseded):
gate 200 ms, P > 0.5, re-score every 500 ms, max 2/4/8 s, window = now. The
shipped table (46ea54b) is the wait-map in SHIPPED_POLICY, which `agree` uses
by default for semantic_vad runs.

Subcommands
  sweep   run server_vad baselines + the policy grid over a set; writes
          <eval>/sim/<set>/sweep.json (+ per-trial Smart Turn score cache)
  agree   compare sim server_vad commit points with a replay run
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .turn_common import (
    SILERO_FRAME,
    VAD_RATE,
    WIRE_RATE,
    SileroFrames,
    SmartTurn,
    eval_root,
    load_label,
    load_set,
    read_wav,
    server_vad_audio,
    silero_model_path,
    sim_cache,
    smart_turn_path,
    trial_file,
    write_json,
)
from .turn_metrics import aggregate, server_commits, trial_outcome

THRESHOLD = 0.5
PREFIX_MS = 300
EAGERNESS_T = {"high": 2000, "medium": 4000, "low": 8000}  # OpenAI semantic_vad max timeouts
# The shipped semantic_vad table (SemanticTurnPolicy.forEagerness since semvad-port 46ea54b).
SHIPPED_POLICY = {
    "high": "map-high-g216-y0.5-r504-wnow",
    "medium": "map-medium-g1008-y0.5-r144-wnow",
    "low": "map-low-g1008-y0.5-rnone-wnow",
}

SERVER_VAD_MS = (300, 500, 700, 1000, 1500, 2000, 3000)
# Gates and re-score periods are whole multiples of two Silero frames (72 ms), so
# every policy scores on one shared grid and the Smart Turn cache stays small.
GATES_MS = (72, 144, 216, 360, 504, 720, 1008)
THETAS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
RESCORE_MS = (None, 144, 288, 504)
GAMMAS = (0.5, 1.0, 2.0, 4.0)
TRIM_MS = (0, 100, 200)
WINDOWS = [("now", r) for r in RESCORE_MS] + [(f"trim{edge}{k}", None) for edge in "RS" for k in TRIM_MS]


def policy_grid() -> list[dict]:
    policies = [{"kind": "server_vad", "silence_ms": ms} for ms in SERVER_VAD_MS]
    for eagerness, timeout in EAGERNESS_T.items():
        policies.append({"kind": "threshold", "eagerness": eagerness, "gate_ms": 200, "theta": 0.5,
                         "rescore_ms": 500, "timeout_ms": timeout, "window": "now", "tag": "port"})
        for gate, theta, (window, rescore) in itertools.product(GATES_MS, THETAS, WINDOWS):
            policies.append({"kind": "threshold", "eagerness": eagerness, "gate_ms": gate, "theta": theta,
                             "rescore_ms": rescore, "timeout_ms": timeout, "window": window})
        for gate, gamma, (window, rescore) in itertools.product(GATES_MS, GAMMAS, WINDOWS):
            policies.append({"kind": "waitmap", "eagerness": eagerness, "gate_ms": gate, "gamma": gamma,
                             "rescore_ms": rescore, "timeout_ms": timeout, "window": window})
    return policies


def policy_name(policy: dict) -> str:
    if policy["kind"] == "server_vad":
        return f"server_vad-{policy['silence_ms']}"
    window = policy.get("window", "now")
    tail = f"-r{policy['rescore_ms'] or 'none'}-w{window}"
    if policy.get("tag"):
        return f"{policy['tag']}-{policy['eagerness']}-g{policy['gate_ms']}-t{policy['theta']}{tail}"
    if policy["kind"] == "threshold":
        return f"thr-{policy['eagerness']}-g{policy['gate_ms']}-t{policy['theta']}{tail}"
    return f"map-{policy['eagerness']}-g{policy['gate_ms']}-y{policy['gamma']}{tail}"


class Scorer:
    """Smart Turn scores memoized per (turn start, frame end) with a JSON cache per trial."""

    def __init__(self, model: SmartTurn | None, audio16: np.ndarray, cache_path: Path | None):
        self.model = model
        self.audio16 = audio16
        self.cache_path = cache_path
        self.cache: dict[str, float] = {}
        self.dirty = False
        if cache_path and cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text())
            except json.JSONDecodeError:  # a killed sweep can leave a partial file
                self.cache = {}

    def __call__(self, start: int, end: int) -> float:
        key = f"{start}:{end}"
        value = self.cache.get(key)
        if value is None:
            value = self.model.probability(self.audio16[start:end])
            self.cache[key] = value
            self.dirty = True
        return value

    def save(self) -> None:
        if self.dirty and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache))
            tmp.replace(self.cache_path)


def simulate(probs: np.ndarray, policy: dict, scorer: Scorer | None, stop_frame: int,
             threshold: float = THRESHOLD, prefix_ms: int = PREFIX_MS) -> list[int]:
    """Commit points (16 kHz frame-end samples) for one policy over one trial."""
    release = max(0.01, threshold - 0.15)
    prefix = prefix_ms * VAD_RATE // 1000
    kind = policy["kind"]
    if kind == "server_vad":
        silence_needed = policy["silence_ms"] * VAD_RATE // 1000
    else:
        gate = policy["gate_ms"] * VAD_RATE // 1000
        timeout = policy["timeout_ms"] * VAD_RATE // 1000
        rescore = policy["rescore_ms"] * VAD_RATE // 1000 if policy["rescore_ms"] else None
        theta = policy.get("theta")
        gamma = policy.get("gamma")
        strict = policy.get("tag") == "port"  # the port commits on P > theta
        window = policy.get("window", "now")
        trim_edge = window[4] if window.startswith("trim") else None
        trim = int(window[5:]) * VAD_RATE // 1000 if trim_edge else 0
    commits: list[int] = []
    active = False
    last = 0
    last_strong = 0  # end of the latest frame >= threshold
    ring = 0
    turn_start = 0
    next_score = None  # silence (samples) at which to (re)score; None = not yet scored this gap
    required = None  # wait-map: silence needed to commit
    for index in range(min(len(probs), stop_frame)):
        p = probs[index]
        frame_end = (index + 1) * SILERO_FRAME
        if not active:
            if p >= threshold:
                active = True
                last = last_strong = frame_end
                turn_start = index * SILERO_FRAME - ring
                ring = 0
                next_score = None
                required = None
            else:
                ring = min(prefix, ring + SILERO_FRAME)
            continue
        if p >= release:
            last = frame_end
            if p >= threshold:
                last_strong = frame_end
            next_score = None
            required = None
            continue
        silence = frame_end - last
        commit = False
        if kind == "server_vad":
            commit = silence >= silence_needed
        elif silence >= timeout:
            commit = True
        elif silence >= gate:
            # Scores are scheduled at silence g, g + r, g + 2r, ... (as the port's
            # nextScoreSilence), each taken at the first frame reaching it.
            scheduled = gate if next_score is None else next_score
            if silence >= scheduled:
                end = frame_end
                if trim_edge:
                    end = min(frame_end, (last if trim_edge == "R" else last_strong) + trim)
                score = scorer(turn_start, end)
                next_score = scheduled + rescore if rescore is not None else math.inf
                if kind == "threshold":
                    commit = score > theta if strict else score >= theta
                else:
                    required = gate + (timeout - gate) * (1.0 - score) ** gamma
            if kind == "waitmap" and required is not None and silence >= required:
                commit = True
        if commit:
            commits.append(frame_end)
            active = False
            ring = 0
    return commits


def to_wire(points16: list[int]) -> list[int]:
    return [p * WIRE_RATE // VAD_RATE for p in points16]


# ----------------------------------------------------------------------------
# Workers

_silero: SileroFrames | None = None
_smart: SmartTurn | None = None
_root: Path | None = None
_policies: list[dict] = []


def _init(root: str, policies: list[dict], with_smart: bool) -> None:
    global _silero, _smart, _root, _policies
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _root = Path(root)
    _silero = SileroFrames(silero_model_path(_root))
    _smart = SmartTurn(smart_turn_path(_root)) if with_smart else None
    _policies = policies


def trial_probs(root: Path, trial_id: str, silero: SileroFrames) -> tuple[np.ndarray, np.ndarray]:
    audio, rate = read_wav(trial_file(root, trial_id, "wav"))
    assert rate == WIRE_RATE
    audio16 = server_vad_audio(audio)
    cache = sim_cache(root, trial_id, "silero.npy")
    if cache.exists():
        probs = np.load(cache)
    else:
        probs = silero.probabilities(audio16)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, probs)
    return audio16, probs


def _run_trial(trial_id: str) -> tuple[str, dict[str, list[int]], float]:
    started = time.monotonic()
    audio16, probs = trial_probs(_root, trial_id, _silero)
    label = load_label(_root, trial_id)
    scorer = Scorer(_smart, audio16, sim_cache(_root, trial_id, "smartturn.json")) if _smart else None
    # Nothing after the final voiced sample + the longest timeout matters.
    final16 = label["final_speech_end"] * VAD_RATE // WIRE_RATE
    stop = (final16 + 9 * VAD_RATE) // SILERO_FRAME + 1
    results = {}
    for policy in _policies:
        results[policy_name(policy)] = to_wire(simulate(probs, policy, scorer, stop))
    if scorer:
        scorer.save()
    return trial_id, results, time.monotonic() - started


def run_sweep(root: Path, set_name: str, policies: list[dict], workers: int, with_smart: bool) -> dict:
    trial_ids = load_set(root, set_name)
    labels = {t: load_label(root, t) for t in trial_ids}
    points: dict[str, dict[str, list[int]]] = {policy_name(p): {} for p in policies}
    started = time.monotonic()
    with Pool(workers, initializer=_init, initargs=(str(root), policies, with_smart)) as pool:
        for index, (trial_id, results, _) in enumerate(pool.imap_unordered(_run_trial, trial_ids, chunksize=1)):
            for name, commit_points in results.items():
                points[name][trial_id] = commit_points
            if (index + 1) % 100 == 0:
                print(f"  {index + 1}/{len(trial_ids)} trials, {(time.monotonic() - started) / 60:.1f} min", flush=True)
    summaries = {}
    for policy in policies:
        name = policy_name(policy)
        outcomes = [
            trial_outcome(labels[t], [{"point": p, "t": math.nan} for p in points[name][t]])
            for t in trial_ids
        ]
        summary = aggregate(outcomes, wall=False)
        summary.pop("censored", None)
        summaries[name] = {"policy": policy, **summary}
    return {"set": set_name, "trials": len(trial_ids), "policies": summaries,
            "points": {name: pts for name, pts in points.items() if name.startswith("server_vad")}}


# ----------------------------------------------------------------------------
# Agreement with a replay run


def agree(root: Path, run_dir: Path, policy_name_override: str | None = None) -> dict:
    """Sim vs server commit points. semantic_vad runs are compared with `--policy`
    (a policy name from policy_grid, default the shipped wait-map for that eagerness)."""
    meta = json.loads((run_dir / "run.json").read_text())
    turn = meta["turn"] or {}
    smart = None
    if turn.get("type") == "server_vad":
        silence = int(turn.get("silence_duration_ms", 500))
        policy = {"kind": "server_vad", "silence_ms": silence}
    elif turn.get("type") == "semantic_vad":
        eagerness = {"auto": "medium"}.get(turn.get("eagerness", "auto"), turn.get("eagerness", "medium"))
        wanted = policy_name_override or SHIPPED_POLICY[eagerness]
        policy = next(p for p in policy_grid() if policy_name(p) == wanted)
        smart = SmartTurn(smart_turn_path(root))
    else:
        raise SystemExit("agree compares server_vad or semantic_vad runs")
    silero = SileroFrames(silero_model_path(root))
    rows = []
    for line in (run_dir / "trials.jsonl").read_text().splitlines():
        result = json.loads(line)
        if not result.get("events"):
            continue
        label = load_label(root, result["trial_id"])
        _, probs = trial_probs(root, result["trial_id"], silero)
        # Frames the server could score from the audio actually sent (resampler output count).
        sent24 = min(label["samples"], result.get("frames_sent", 0) * 480)
        sent16 = (2 * sent24 - 73) // 3 + 1 if 2 * sent24 >= 73 else 0
        scorer = None
        if smart:
            audio16, _ = trial_probs(root, result["trial_id"], silero)
            scorer = Scorer(smart, audio16, sim_cache(root, result["trial_id"], "smartturn.json"))
        sim = to_wire(simulate(probs, policy, scorer, sent16 // SILERO_FRAME))
        if scorer:
            scorer.save()
        server = [c["point"] for c in server_commits(result)]
        sim_out = trial_outcome(label, [{"point": p, "t": math.nan} for p in sim])
        srv_out = trial_outcome(label, [{"point": p, "t": math.nan} for p in server])
        deltas = [(a - b) * 1000 / WIRE_RATE for a, b in zip(sim, server)]
        rows.append({
            "trial_id": result["trial_id"],
            "exact": sim == server,
            "sim": sim,
            "server": server,
            "deltas_ms": deltas,
            "cut_agree": [a["cut_audio"] for a in sim_out["pauses"]] == [b["cut_audio"] for b in srv_out["pauses"]],
            "final_delta_ms": (sim_out["latency_audio_s"] - srv_out["latency_audio_s"]) * 1000
            if math.isfinite(sim_out["latency_audio_s"]) and math.isfinite(srv_out["latency_audio_s"]) else None,
        })
    n = len(rows)
    all_deltas = [abs(d) for r in rows for d in r["deltas_ms"]]
    signed = [r["final_delta_ms"] for r in rows if r["final_delta_ms"] is not None]
    finals = [abs(d) for d in signed]
    # Final-commit offset in Silero frames (sim - server; positive = sim commits later).
    frames = Counter(int(round(d / 36)) for d in signed)
    return {
        "run": meta["run_id"],
        "policy": policy_name(policy),
        "trials": n,
        "exact_commit_lists": sum(r["exact"] for r in rows),
        "same_commit_count": sum(len(r["sim"]) == len(r["server"]) for r in rows),
        "pause_decisions_agree": sum(r["cut_agree"] for r in rows),
        "final_commit_within_1_frame": sum(1 for f in finals if f <= 36.5),
        "final_commit_exact": sum(1 for f in finals if f < 0.5),
        "finals_compared": len(finals),
        "final_delta_frames": {str(k): v for k, v in sorted(frames.items())},
        "final_delta_mean_ms": sum(signed) / len(signed) if signed else None,
        "final_delta_abs_p90_ms": sorted(finals)[int(0.9 * (len(finals) - 1))] if finals else None,
        "max_abs_delta_ms": max(all_deltas, default=0.0),
        "mismatches": [r for r in rows if not r["exact"]][:40],
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py turn sim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sweep = sub.add_parser("sweep")
    sweep.add_argument("--set", default="full")
    sweep.add_argument("--eval-root")
    sweep.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    sweep.add_argument("--server-vad-only", action="store_true", help="skip Smart Turn policies")
    agree_p = sub.add_parser("agree")
    agree_p.add_argument("runs", nargs="+", type=Path, help="replay run dirs (server_vad or semantic_vad)")
    agree_p.add_argument("--eval-root")
    agree_p.add_argument("--policy", help="sim policy name for semantic_vad runs (default: the shipped wait-map per eagerness)")
    args = parser.parse_args()
    root = eval_root(args.eval_root)
    if args.command == "sweep":
        policies = policy_grid()
        if args.server_vad_only:
            policies = [p for p in policies if p["kind"] == "server_vad"]
        started = time.monotonic()
        result = run_sweep(root, args.set, policies, args.workers, with_smart=not args.server_vad_only)
        result["wall_minutes"] = round((time.monotonic() - started) / 60, 2)
        out = root / "sim" / args.set / ("sweep-server-vad.json" if args.server_vad_only else "sweep.json")
        write_json(out, result)
        print(f"{len(policies)} policies x {result['trials']} trials in {result['wall_minutes']} min -> {out}")
        return 0
    for run in args.runs:
        run_dir = run if run.is_absolute() else root / "runs" / run
        report = agree(root, run_dir, args.policy)
        write_json(run_dir / "sim-agreement.json", report)
        printable = {k: v for k, v in report.items() if k != "mismatches"}
        print(json.dumps(printable, indent=1))
    return 0
