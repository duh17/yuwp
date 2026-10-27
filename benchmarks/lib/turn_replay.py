"""`turn replay`: stream trials to a Yuwp `/v1/realtime` socket and record events.

One fresh WebSocket session per trial: wait for session.created, send a
session.update with the turn_detection under test (24 kHz PCM16 input, no
prompt, no language, as Oppi Live Voice sends), wait for session.updated, then
send 20 ms `input_audio_buffer.append` frames on an absolute monotonic
schedule: frame k (samples 480k..480k+479) leaves at t0 + (k+1)*20 ms / speed,
the moment a live microphone would have finished capturing it.

A trial ends 0.5 s (audio time) after its final commit — the first
`input_audio_buffer.committed` whose audio-time commit point is at or after the
last voiced sample — or when the audio runs out at the cap. The harness then
waits for that item's `transcription.completed` / `failed` (15 s max) and
closes. Every received event is logged with its monotonic receipt time.

--turn accepts `server_vad:<silence_ms>`, `semantic_vad:<eagerness>`,
`none`, or raw JSON for turn_detection, e.g.
  --turn server_vad:2000 --turn semantic_vad:medium --turn '{"type":"semantic_vad","eagerness":"low"}'
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .turn_common import (
    WIRE_FRAME,
    WIRE_RATE,
    eval_root,
    is_personal,
    is_loopback,
    load_label,
    load_set,
    read_wav,
    to_pcm16,
    trial_file,
    write_json,
)
from .turn_metrics import score_run

POST_COMMIT_S = 0.5
COMPLETE_TIMEOUT_S = 15.0
CAP_EXTRA_WAIT_S = 3.0
SPIN_S = 0.0025
FRAME_SECONDS = WIRE_FRAME / WIRE_RATE


def parse_turn(spec: str) -> dict | None:
    spec = spec.strip()
    if spec in {"none", "null", "manual"}:
        return None
    if spec.startswith("{"):
        return json.loads(spec)
    kind, _, value = spec.partition(":")
    if kind == "server_vad":
        config = {"type": "server_vad"}
        if value:
            config["silence_duration_ms"] = int(value)
        return config
    if kind == "semantic_vad":
        config = {"type": "semantic_vad"}
        if value:
            config["eagerness"] = value
        return config
    raise ValueError(f"unknown --turn spec: {spec}")


def turn_label(spec: str) -> str:
    config = parse_turn(spec)
    if config is None:
        return "manual"
    if config["type"] == "server_vad" and set(config) <= {"type", "silence_duration_ms"}:
        return f"server_vad-{config.get('silence_duration_ms', 'default')}"
    if config["type"] == "semantic_vad" and set(config) <= {"type", "eagerness"}:
        return f"semantic_vad-{config.get('eagerness', 'auto')}"
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    return f"{config['type']}-{digest}"


async def run_trial(url: str, label: dict, audio: np.ndarray, turn: dict | None, speed: float) -> dict:
    import websockets

    pcm = to_pcm16(audio).tobytes()
    frame_bytes = WIRE_FRAME * 2
    total_frames = math.ceil(len(pcm) / frame_bytes)
    events: list[dict] = []
    send_late: list[float] = []
    result: dict = {"trial_id": label["trial_id"], "speed": speed, "errors": []}
    final_end = label["final_speech_end"]
    stop_at_frame: int | None = None
    final_item: str | None = None
    final_done = asyncio.Event()
    audio_end_by_item: dict[str, int] = {}
    t0 = 0.0
    sent_samples = 0

    async with websockets.connect(url, max_size=None, ping_interval=None, open_timeout=10) as ws:
        created = json.loads(await asyncio.wait_for(ws.recv(), 10))
        if created.get("type") != "session.created":
            raise RuntimeError(f"expected session.created, got {created.get('type')}")
        update = {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": WIRE_RATE}, "turn_detection": turn}},
            },
        }
        await ws.send(json.dumps(update))
        updated = json.loads(await asyncio.wait_for(ws.recv(), 10))
        if updated.get("type") != "session.updated":
            raise RuntimeError(f"session.update failed: {json.dumps(updated)[:400]}")
        result["session"] = updated.get("session", {}).get("audio", {}).get("input", {}).get("turn_detection")

        async def receiver() -> None:
            nonlocal stop_at_frame, final_item
            async for message in ws:
                now = time.monotonic()
                event = json.loads(message)
                kind = event.get("type", "")
                record = {"t": now - t0, "type": kind, "sent_samples": sent_samples}
                # Transcripts are never recorded: no metric reads them, and personal ones are private.
                for key in ("item_id", "audio_start_ms", "audio_end_ms", "previous_item_id", "error"):
                    if key in event:
                        record[key] = event[key]
                events.append(record)
                if kind == "error":
                    result["errors"].append(event.get("error"))
                elif kind == "input_audio_buffer.speech_stopped":
                    audio_end_by_item[event.get("item_id", "")] = int(event["audio_end_ms"]) * WIRE_RATE // 1000
                elif kind == "input_audio_buffer.committed" and final_item is None:
                    item = event.get("item_id", "")
                    # Audio-time commit point: speech_stopped.audio_end_ms when the server
                    # sent one for this item, else the audio sent when the commit arrived.
                    point = audio_end_by_item.get(item, sent_samples)
                    if point > final_end:
                        final_item = item
                        stop_at_frame = min(total_frames, math.ceil((point + POST_COMMIT_S * WIRE_RATE) / WIRE_FRAME))
                elif kind in {"conversation.item.input_audio_transcription.completed",
                              "conversation.item.input_audio_transcription.failed"}:
                    if final_item is not None and event.get("item_id") == final_item:
                        final_done.set()

        t0 = time.monotonic() + 0.05
        recv_task = asyncio.create_task(receiver())
        frame = 0
        try:
            while frame < total_frames and (stop_at_frame is None or frame < stop_at_frame):
                target = t0 + (frame + 1) * (FRAME_SECONDS / speed)
                # asyncio sleeps overshoot ~2 ms on macOS; sleep short and spin the rest.
                # The spin can delay event receipt stamps by at most SPIN_S.
                delay = target - time.monotonic()
                if delay > SPIN_S:
                    await asyncio.sleep(delay - SPIN_S)
                while time.monotonic() < target:
                    pass
                chunk = pcm[frame * frame_bytes : (frame + 1) * frame_bytes]
                payload = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
                sent_at = time.monotonic()
                await ws.send(payload)
                send_late.append(sent_at - target)
                sent_samples = min(len(audio), (frame + 1) * WIRE_FRAME)
                frame += 1
                if recv_task.done():
                    break
            result["frames_sent"] = frame
            result["capped"] = final_item is None
            wait = COMPLETE_TIMEOUT_S if final_item is not None else CAP_EXTRA_WAIT_S
            if final_item is None:
                await asyncio.sleep(wait)
            else:
                try:
                    await asyncio.wait_for(final_done.wait(), wait)
                except asyncio.TimeoutError:
                    result["errors"].append({"code": "harness_completed_timeout", "item_id": final_item})
        finally:
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, Exception) as error:  # noqa: BLE001
                if not isinstance(error, asyncio.CancelledError):
                    result["errors"].append({"code": "harness_receiver", "message": repr(error)})
    late = np.asarray(send_late) * 1000
    result["pacing_ms"] = {
        "p50": float(np.percentile(late, 50)) if len(late) else None,
        "p99": float(np.percentile(late, 99)) if len(late) else None,
        "max": float(late.max()) if len(late) else None,
        "last": float(late[-1]) if len(late) else None,
    }
    result["events"] = events
    result["final_item"] = final_item
    return result


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


async def replay(args: argparse.Namespace) -> int:
    root = eval_root(args.eval_root)
    trial_ids = load_set(root, args.set)
    if args.filter:
        trial_ids = [t for t in trial_ids if any(f in t for f in args.filter)]
    if args.limit:
        trial_ids = trial_ids[: args.limit]
    url = args.url.rstrip("/")
    if not url.endswith("/v1/realtime"):
        url += "/v1/realtime"
    url += "?intent=transcription"
    info = {}
    try:
        import requests

        info = requests.get(args.url.replace("ws://", "http://").rstrip("/") + "/v1/info", timeout=5).json()
    except Exception as error:  # noqa: BLE001
        info = {"error": repr(error)}

    for spec in args.turn:
        turn = parse_turn(spec)
        label_name = turn_label(spec)
        run_id = args.run_id or f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{args.set}-{label_name}-x{args.speed:g}"
        run_dir = root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        trials_path = run_dir / "trials.jsonl"
        done = set()
        if trials_path.exists():
            done = {json.loads(line)["trial_id"] for line in trials_path.read_text().splitlines() if line.strip()}
        meta = {
            "run_id": run_id, "set": args.set, "turn": turn, "turn_label": label_name, "speed": args.speed,
            "url": url, "server_info": info, "git": git_rev(), "host": platform.node(),
            "started": datetime.now(UTC).isoformat(), "trials": len(trial_ids),
            "loadavg_start": os.getloadavg(),
            "server_build": args.server_build,
        }
        write_json(run_dir / "run.json", meta)
        print(f"[{run_id}] {len(trial_ids)} trials ({len(done)} already done) turn={json.dumps(turn)} speed={args.speed}")
        started = time.monotonic()
        for index, trial_id in enumerate(trial_ids):
            if trial_id in done:
                continue
            label = load_label(root, trial_id)
            audio, rate = read_wav(trial_file(root, trial_id, "wav"))
            assert rate == WIRE_RATE
            try:
                result = await run_trial(url, label, audio, turn, args.speed)
            except Exception as error:  # noqa: BLE001
                result = {"trial_id": trial_id, "speed": args.speed, "errors": [{"code": "harness_exception",
                                                                                   "message": repr(error)}], "events": []}
            with trials_path.open("a") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if (index + 1) % 10 == 0 or result["errors"]:
                elapsed = time.monotonic() - started
                note = f" errors={result['errors']}" if result["errors"] else ""
                print(f"  {index + 1}/{len(trial_ids)} {elapsed / 60:.1f} min{note}", flush=True)
            if args.gap:
                await asyncio.sleep(args.gap)
        meta["finished"] = datetime.now(UTC).isoformat()
        meta["wall_minutes"] = round((time.monotonic() - started) / 60, 2)
        meta["loadavg_end"] = os.getloadavg()
        write_json(run_dir / "run.json", meta)
        summary = score_run(root, run_dir)
        write_json(run_dir / "summary.json", summary)
        print(json.dumps(summary["headline"], indent=1))
        args.run_id = None
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py turn replay", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://127.0.0.1:7950", help="server base URL (never the live :7936)")
    parser.add_argument("--set", default="headline")
    parser.add_argument("--turn", action="append", required=True, help="repeatable; runs configs in order")
    parser.add_argument("--speed", type=float, default=1.0, help="send-schedule speedup (1 = real time)")
    parser.add_argument("--eval-root")
    parser.add_argument("--run-id", help="resume/name a run directory (single --turn only)")
    parser.add_argument("--filter", action="append", help="substring filter on trial ids (repeatable)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gap", type=float, default=0.2, help="seconds idle between trials")
    parser.add_argument("--server-build", help="recorded in run.json: what the server was built from (e.g. a git SHA)")
    args = parser.parse_args()
    if ":7936" in args.url:
        parser.error("refusing to load the live Yuwp ASR server on :7936; use a scratch port")
    if is_personal(args.set) and not is_loopback(args.url):
        parser.error("Personal recordings stay on this Mac: --url must be a loopback host (127.0.0.1, localhost, ::1)")
    return asyncio.run(replay(args))
