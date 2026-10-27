#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.2.6",
#   "mlx==0.32.4",
# ]
# ///
"""Smart Turn v3.2 latency on this Mac: Core ML compute units, MLX comparison, ASR contention.

Needs `smart_turn_parity.py build` (clip set) and `smart_turn_convert.py` (models + weights npz).

  coreml      per-call latency (feature extraction included) for each model variant x compute unit,
              each in a fresh process: load, first call, warm p50/p95
  mlx         same weights in Python MLX (front end + encoder + head on the GPU), fp32 and fp16 encoder,
              plus a probability check against the ONNX reference for the first clips
  contention  Core ML scorer vs a concurrent `asr-bench` (MLX ASR) run, both directions
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path.home() / "workspace/yuwp/benchmarks/data/semantic-turn"
REPO = Path(__file__).resolve().parent.parent
HARNESS = Path("/tmp/smart-turn-harness")
SR = 16_000


def build_harness() -> None:
    subprocess.run(["swiftc", "-O", "-parse-as-library", str(REPO / "scripts/smart_turn_harness.swift"),
                    str(REPO / "Sources/NativeASR/SmartTurn.swift"), "-o", str(HARNESS)], check=True)


def harness_bench(data: Path, model: Path, units: str, extra: list[str]) -> dict:
    clips = data / "port/clips"
    cmd = [str(HARNESS), "bench", "--model", str(model), "--units", units, "--clips", str(clips / "eng_zho.i16"),
           "--index", str(clips / "eng_zho.index.json"), "--dtype", "i16", *extra]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def coreml(data: Path, iters: int) -> None:
    build_harness()
    models = data / "port/models"
    variants = [("smart_turn_ane_fp16", False), ("smart_turn_fp16", False), ("smart_turn_fp32", False),
                ("smart_turn_w8", False),
                ("smart_turn_e2e_fp16", True), ("smart_turn_e2e_mixed", True)]
    print("| model | units | load ms (run 1 / run 2) | first call ms (run 1 / run 2) | warm p50 ms | warm p95 ms "
          "| Swift front end p50 ms |")
    print("| :-- | :-- | --: | --: | --: | --: | --: |")
    results = []
    for name, e2e in variants:
        for units in ("cpu", "gpu", "ane", "all"):
            extra = ["--iters", str(iters)] + (["--e2e"] if e2e else [])
            runs = [harness_bench(data, models / f"{name}.mlmodelc", units, extra) for _ in range(2)]
            r = runs[1]
            fe = f"{r['frontend_p50_ms']:.2f}" if "frontend_p50_ms" in r else "in-graph"
            print(f"| {name} | {units} | {runs[0]['load_ms']:.0f} / {r['load_ms']:.0f} | "
                  f"{runs[0]['first_call_ms']:.1f} / {r['first_call_ms']:.1f} | {r['p50_ms']:.2f} | "
                  f"{r['p95_ms']:.2f} | {fe} |", flush=True)
            results.append(runs)
    (data / "port/bench").mkdir(parents=True, exist_ok=True)
    (data / "port/bench/coreml.json").write_text(json.dumps(results, indent=1))


# ------------------------------------------------------------------------------ MLX

def mlx_model(weights: dict, encoder_dtype):
    import mlx.core as mx
    import mlx.nn as nn

    w = {k: mx.array(v) for k, v in weights.items()}
    n = np.arange(400)
    k = np.arange(201)
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * n / 400)
    angle = 2 * np.pi * ((np.outer(n, k)) % 400) / 400
    basis = mx.array(np.concatenate([np.cos(angle), np.sin(angle)], axis=1) * hann[:, None], dtype=mx.float32)
    mel = w["mel_filters"]
    cast = {key: (v.astype(encoder_dtype) if key != "mel_filters" else v) for key, v in w.items()}
    conv1 = cast["conv1.weight"].transpose(0, 2, 1)
    conv2 = cast["conv2.weight"].transpose(0, 2, 1)

    def linear(x, name):
        y = x @ cast[f"{name}.weight"].T
        bias = cast.get(f"{name}.bias")
        return y + bias if bias is not None else y

    def layer_norm(x, name):
        return mx.fast.layer_norm(x, cast[f"{name}.weight"], cast[f"{name}.bias"], 1e-5)

    def forward(audio):  # (128000,) float32, already truncated/left-padded
        mean = audio.mean()
        x = (audio - mean) / mx.sqrt(((audio - mean) ** 2).mean() + 1e-7)
        x = mx.concatenate([x[1:201][::-1], x, x[-201:-1][::-1]])
        frames = mx.as_strided(x, shape=(800, 400), strides=(160, 1))
        spec = frames @ basis
        power = spec[:, :201] ** 2 + spec[:, 201:] ** 2
        log_spec = mx.log10(mx.maximum(power @ mel, 1e-10))
        log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
        feats = ((log_spec + 4.0) / 4.0).astype(encoder_dtype)[None]  # (1, 800, 80) NLC
        h = nn.gelu(mx.conv1d(feats, conv1, padding=1) + cast["conv1.bias"])
        h = nn.gelu(mx.conv1d(h, conv2, stride=2, padding=1) + cast["conv2.bias"])
        h = h + cast["embed_positions"]
        for i in range(4):
            p = f"layers.{i}"
            a = layer_norm(h, f"{p}.self_attn_layer_norm")
            q, kk, v = (linear(a, f"{p}.{proj}").reshape(1, 400, 6, 64).transpose(0, 2, 1, 3)
                        for proj in ("q_proj", "k_proj", "v_proj"))
            o = mx.fast.scaled_dot_product_attention(q, kk, v, scale=64 ** -0.5)
            h = h + linear(o.transpose(0, 2, 1, 3).reshape(1, 400, 384), f"{p}.out_proj")
            f = layer_norm(h, f"{p}.final_layer_norm")
            h = h + linear(nn.gelu(linear(f, f"{p}.fc1")), f"{p}.fc2")
        h = layer_norm(h, "layer_norm")
        attn = mx.softmax(linear(mx.tanh(linear(h, "pool_0")), "pool_2").astype(mx.float32), axis=1)
        pooled = (h.astype(mx.float32) * attn).sum(axis=1).astype(encoder_dtype)
        c = nn.gelu(layer_norm(linear(pooled, "cls_0"), "cls_1"))
        c = nn.gelu(linear(c, "cls_4"))
        return linear(c, "cls_6").astype(mx.float32)[0, 0]

    return mx.compile(forward)


def pad_window(clip: np.ndarray) -> np.ndarray:
    out = np.zeros(8 * SR, np.float32)
    tail = clip[-8 * SR:]
    if len(tail):
        out[-len(tail):] = tail
    return out


def mlx_bench(data: Path, iters: int) -> None:
    import mlx.core as mx

    weights = dict(np.load(data / "port/models/smart_turn_weights.npz"))
    clips_dir = data / "port/clips"
    raw = np.memmap(clips_dir / "eng_zho.i16", dtype=np.int16, mode="r")
    ranges = json.loads((clips_dir / "eng_zho.index.json").read_text())
    ref = np.load(data / "port/reference/eng_zho.ref.onnx_gpu.npy")
    check = 400
    windows = [pad_window(np.asarray(raw[o:o + n], np.float32) / 32768.0) for o, n in ranges[:check]]
    print(f"MLX {mx.__version__} on {mx.default_device()}")
    print("| MLX encoder dtype | load+compile+first ms | warm p50 ms | warm p95 ms | max |Δp| vs ONNX "
          f"(first {check} clips) | decision flips |")
    print("| :-- | --: | --: | --: | --: | --: |")
    for label, dtype in (("float32", mx.float32), ("float16", mx.float16)):
        t0 = time.perf_counter()
        forward = mlx_model(weights, dtype)
        first = forward(mx.array(windows[0])).item()
        load_ms = (time.perf_counter() - t0) * 1000
        del first
        probs = np.array([1 / (1 + np.exp(-forward(mx.array(w)).item())) for w in windows])
        for i in range(20):
            forward(mx.array(windows[i % 64])).item()
        times = []
        for i in range(iters):
            t = time.perf_counter()
            forward(mx.array(windows[i % 64])).item()
            times.append((time.perf_counter() - t) * 1000)
        d = np.abs(probs - ref[:check])
        flips = int(((probs > 0.5) != (ref[:check] > 0.5)).sum())
        print(f"| {label} | {load_ms:.0f} | {statistics.median(times):.2f} | {np.percentile(times, 95):.2f} | "
              f"{d.max():.2e} | {flips} |", flush=True)


# ------------------------------------------------------------------------ contention

def run_with_asr(asr_bench: Path, model_dir: Path, wav_dir: Path, cycles: int, window_s: float, scorer) -> dict:
    """Interleaved A/B inside one asr-bench run, so background load drift cancels out.

    After ASR's first iteration: `cycles` x (window_s idle, then window_s of `scorer()`),
    then ASR is stopped. ASR iterations lying fully inside an idle ("off") or scorer
    ("on") window are compared; on-windows skip their first second (scorer process
    launch, model load, warm-up).
    """
    proc = subprocess.Popen([str(asr_bench), str(model_dir), str(wav_dir), "--iterations", "100000"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    ends: list[tuple[float, float]] = []
    first = threading.Event()

    def reader() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            m = re.search(r"Iteration \d+/\d+: ([0-9.]+)s", line)
            if m:
                ends.append((time.monotonic(), float(m.group(1))))
                first.set()

    thread = threading.Thread(target=reader)
    thread.start()
    first.wait()
    windows: list[tuple[str, float, float]] = []
    scores = []
    for _ in range(cycles):
        start = time.monotonic()
        time.sleep(window_s)
        windows.append(("off", start + 0.2, time.monotonic()))
        start = time.monotonic()
        scores.append(scorer())
        windows.append(("on", start + 1.0, time.monotonic()))
    proc.terminate()
    proc.wait()
    thread.join()

    def inside(kind: str) -> list[float]:
        return [d for end, d in ends for k, lo, hi in windows if k == kind and end - d >= lo and end <= hi]

    off, on = inside("off"), inside("on")
    return {"off": off, "on": on, "off_median_s": statistics.median(off), "on_median_s": statistics.median(on),
            "scorer_runs": scores}


def contention(data: Path, asr_bench: Path, model_dir: Path, cycles: int, window_s: float,
               units_list: list[str]) -> None:
    build_harness()
    model = REPO / "Sources/NativeASR/Resources/smart_turn_v3_2.mlmodelc"
    wav_dir = Path(tempfile.mkdtemp(prefix="smart-turn-asr-"))
    for name in ("jfk.wav", "asr_zh.wav", "asr_en_long.wav"):
        shutil.copy(REPO / "Tests/fixtures" / name, wav_dir / name)

    results: dict = {}
    print(f"ASR: asr-bench {model_dir.parent.parent.name}, 3 files / 45.3 s audio per iteration. "
          f"Per row: one ASR run with {cycles} x ({window_s:g} s SmartTurn off, {window_s:g} s on); "
          "ASR iterations fully inside off vs on windows are compared.\n")
    print("| SmartTurn units | mode | SmartTurn alone p50/p95 ms | SmartTurn during ASR p50/p95 ms | calls "
          "| ASR iteration median s: off \u2192 on (n off/on) |")
    print("| :-- | :-- | --: | --: | --: | --: |")
    for units in units_list:
        for mode, extra in (("back-to-back", []), ("paced 100 ms", ["--interval-ms", "100"])):
            args = ["--duration-seconds", f"{window_s:g}", *extra]
            alone = harness_bench(data, model, units, args)
            run = run_with_asr(asr_bench, model_dir, wav_dir, cycles, window_s,
                               lambda: harness_bench(data, model, units, args))
            runs = run["scorer_runs"]
            p50 = statistics.median(r["p50_ms"] for r in runs)
            p95 = statistics.median(r["p95_ms"] for r in runs)
            results[f"{units}/{mode}"] = {"alone": alone, "asr": run}
            change = (run["on_median_s"] / run["off_median_s"] - 1) * 100
            print(f"| {units} | {mode} | {alone['p50_ms']:.2f} / {alone['p95_ms']:.2f} | {p50:.2f} / {p95:.2f} | "
                  f"{sum(r['calls'] for r in runs)} | {run['off_median_s']:.3f} \u2192 {run['on_median_s']:.3f} "
                  f"({change:+.1f}%, n={len(run['off'])}/{len(run['on'])}) |", flush=True)
    (data / "port/bench").mkdir(parents=True, exist_ok=True)
    (data / "port/bench" / f"contention-{model_dir.parent.parent.name}.json").write_text(json.dumps(results, indent=1))
    shutil.rmtree(wav_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coreml")
    p.add_argument("--iters", type=int, default=300)
    p = sub.add_parser("mlx")
    p.add_argument("--iters", type=int, default=300)
    p = sub.add_parser("contention")
    p.add_argument("--asr-bench", type=Path, default=REPO / ".build/out/Products/Release/asr-bench")
    p.add_argument("--asr-model", type=Path, required=True)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--window-seconds", type=float, default=6)
    p.add_argument("--units", nargs="+", default=["ane", "gpu", "cpu"])
    args = parser.parse_args()
    if args.cmd == "coreml":
        coreml(args.data, args.iters)
    elif args.cmd == "mlx":
        mlx_bench(args.data, args.iters)
    else:
        contention(args.data, args.asr_bench, args.asr_model, args.cycles, args.window_seconds, args.units)


if __name__ == "__main__":
    main()
