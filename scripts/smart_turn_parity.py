#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.2.6",
#   "onnxruntime==1.23.2",
#   "transformers==4.48.2",
#   "pyarrow",
#   "soundfile",
# ]
# ///
"""Smart Turn v3.2 parity: Swift/Core ML scorer vs the reference ONNX pipeline.

Reference = pipecat-ai/smart-turn inference.py exactly: the repo's
truncate_audio_to_last_n_seconds (last 8 s, left zero-pad), then
WhisperFeatureExtractor(chunk_length=8)(..., padding="max_length",
max_length=128000, truncation=True, do_normalize=True) and ONNX Runtime with
inference.py's session options. This environment deliberately has no torch, so
transformers takes the numpy feature path exactly like requirements_inference.txt;
`uv run --with torch==2.7.0 ... reference --tag torchfe` reproduces train.py's
torch feature path for comparison.

Subcommands (all paths under --data, default ~/workspace/yuwp/benchmarks/data/semantic-turn):
  build       decode eng+zho of pipecat-ai/smart-turn-data-v3.2-test (+ synthetic edge cases)
  reference   ONNX probabilities (gpu fp32 + cpu int8) and reference log-mel for a few clips
  native      run the Swift harness on every set for the given model/units
  compare     parity + accuracy tables (markdown) from reference and native outputs
  fixtures    reference probabilities for the Swift test (Tests/fixtures speech + generated audio)
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path.home() / "workspace/yuwp/benchmarks/data/semantic-turn"
SR = 16_000
SETS = ("eng_zho", "edge")
FEATURE_IDS = {"eng_zho": [0, 1, 2, 3, 4, 5, 6, 7], "edge": list(range(12))}


def ref_repo(data: Path) -> Path:
    return data / "ref/smart-turn"


def clip_paths(data: Path, name: str) -> tuple[Path, Path, Path]:
    d = data / "port/clips"
    ext = "i16" if name == "eng_zho" else "f32"
    return d / f"{name}.{ext}", d / f"{name}.index.json", d / f"{name}.meta.json"


def load_set(data: Path, name: str) -> tuple[list[np.ndarray], list[dict]]:
    blob, index, meta = clip_paths(data, name)
    ranges = json.loads(index.read_text())
    if name == "eng_zho":
        raw = np.memmap(blob, dtype=np.int16, mode="r")
        clips = [np.asarray(raw[o:o + n], dtype=np.float32) / 32768.0 for o, n in ranges]
    else:
        raw = np.memmap(blob, dtype=np.float32, mode="r")
        clips = [np.array(raw[o:o + n]) for o, n in ranges]
    return clips, json.loads(meta.read_text())


def write_set(data: Path, name: str, clips: list[np.ndarray], meta: list[dict]) -> None:
    blob, index, meta_path = clip_paths(data, name)
    blob.parent.mkdir(parents=True, exist_ok=True)
    ranges, offset = [], 0
    with open(blob, "wb") as f:
        for clip in clips:
            arr = clip if name == "eng_zho" else clip.astype(np.float32)
            f.write(arr.tobytes())
            ranges.append([offset, int(len(arr))])
            offset += len(arr)
    index.write_text(json.dumps(ranges))
    meta_path.write_text(json.dumps(meta))
    print(f"{name}: {len(clips)} clips, {blob.stat().st_size / 1e9:.2f} GB -> {blob}")


# ---------------------------------------------------------------------------- build

def build(data: Path) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf

    files = sorted(glob.glob(str(data / "ref/datasets/smart-turn-data-v3.2-test/*.parquet")))
    assert len(files) == 10, files
    clips: list[np.ndarray] = []
    meta: list[dict] = []
    for path in files:
        table = pq.read_table(path, columns=["audio", "id", "language", "endpoint_bool", "dataset"])
        for row in table.to_pylist():
            if row["language"] not in ("eng", "zho"):
                continue
            pcm, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
            assert sr == SR and pcm.ndim == 1, (row["id"], sr, pcm.shape)
            clips.append(pcm)
            meta.append({k: row[k] for k in ("id", "language", "endpoint_bool", "dataset")})
    # Fixed order independent of shard layout.
    order = sorted(range(len(meta)), key=lambda i: meta[i]["id"])
    write_set(data, "eng_zho", [clips[i] for i in order], [meta[i] for i in order])

    position = {m["id"]: i for i, m in enumerate(meta)}
    ordered = [meta[i] for i in order]

    def floats(clip_id: str) -> np.ndarray:
        return clips[position[clip_id]].astype(np.float32) / 32768.0

    def first(ds: str, label: bool) -> np.ndarray:
        return floats(next(m["id"] for m in ordered if m["dataset"] == ds and m["endpoint_bool"] == label
                           and len(clips[position[m["id"]]]) > 3 * SR))

    complete, incomplete = first("human_5", True), first("human_5", False)
    zh_complete = first("chirp3_1", True)
    rng = np.random.default_rng(0)
    long_ids = [m["id"] for m in ordered if m["dataset"] in ("liva_1", "midcentury_1")][:6]
    long_concat = np.concatenate([floats(i) for i in long_ids])
    edge = {
        "empty": np.zeros(0, np.float32),
        "one_sample": np.array([0.1], np.float32),
        "complete_tail_0.25s": complete[-SR // 4:],
        "complete_tail_0.5s": complete[-SR // 2:],
        "complete_tail_0.9s": complete[-int(0.9 * SR):],
        "incomplete_tail_0.25s": incomplete[-SR // 4:],
        "incomplete_tail_0.5s": incomplete[-SR // 2:],
        "incomplete_tail_0.9s": incomplete[-int(0.9 * SR):],
        "zeros_3s": np.zeros(3 * SR, np.float32),
        "noise_1e-4_3s": (rng.standard_normal(3 * SR) * 1e-4).astype(np.float32),
        "noise_1e-5_3s": (rng.standard_normal(3 * SR) * 1e-5).astype(np.float32),
        "dc_0.01_2s": np.full(2 * SR, 0.01, np.float32),
        "tone_440_3s": (0.3 * np.sin(2 * np.pi * 440 * np.arange(3 * SR) / SR)).astype(np.float32),
        "exact_8s": np.resize(np.concatenate([complete, incomplete, complete]), 8 * SR)[-8 * SR:],
        "two_clips_gt8s": np.concatenate([incomplete, complete]),
        "long_concat_gt20s": long_concat,
        "clipped_x20": np.clip(complete * 20, -1, 1),
        "quiet_x0.01": complete * 0.01,
        "complete_then_2s_silence": np.concatenate([complete, np.zeros(2 * SR, np.float32)]),
        "zh_complete_then_noise": np.concatenate([zh_complete, (rng.standard_normal(SR) * 1e-3).astype(np.float32)]),
    }
    edge_meta = [{"id": k, "language": "edge", "dataset": "edge", "endpoint_bool": None, "seconds": len(v) / SR}
                 for k, v in edge.items()]
    write_set(data, "edge", list(edge.values()), edge_meta)


# ------------------------------------------------------------------------ reference

def reference_pipeline(data: Path):
    """inference.py, minus its hard-coded model path."""
    sys.path.insert(0, str(ref_repo(data)))
    import onnxruntime as ort
    from audio_utils import truncate_audio_to_last_n_seconds
    from transformers import WhisperFeatureExtractor
    from transformers.utils import is_torch_available

    feature_extractor = WhisperFeatureExtractor(chunk_length=8)

    def build_session(onnx_path: Path):
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(onnx_path), sess_options=so)

    def features(audio: np.ndarray) -> np.ndarray:
        audio = truncate_audio_to_last_n_seconds(audio, n_seconds=8)
        inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="np", padding="max_length",
                                   max_length=8 * 16000, truncation=True, do_normalize=True)
        return np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)

    print(f"feature path: {'torch (train.py)' if is_torch_available() else 'numpy (inference.py)'}")
    return build_session, features


def reference(data: Path, tag: str) -> None:
    build_session, features = reference_pipeline(data)
    sessions = {"gpu": build_session(data / "ref/smart-turn-v3.2-gpu.onnx")}
    if tag == "ref":
        sessions["cpu"] = build_session(data / "ref/smart-turn-v3.2-cpu.onnx")
    out = data / "port/reference"
    out.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        clips, _ = load_set(data, name)
        probs = {k: np.zeros(len(clips), np.float32) for k in sessions}
        keep = []
        for i, clip in enumerate(clips):
            feats = features(clip)
            for k, session in sessions.items():
                probs[k][i] = session.run(None, {"input_features": feats})[0][0].item()
            if i in FEATURE_IDS[name]:
                keep.append(feats[0])
        for k, p in probs.items():
            np.save(out / f"{name}.{tag}.onnx_{k}.npy", p)
        np.save(out / f"{name}.{tag}.features.npy", np.stack(keep))
        print(f"{name}: {len(clips)} clips -> {out}/{name}.{tag}.*")


# --------------------------------------------------------------------------- native

def harness_binary(repo: Path) -> Path:
    binary = Path("/tmp/smart-turn-harness")
    subprocess.run(["swiftc", "-O", "-parse-as-library", str(repo / "scripts/smart_turn_harness.swift"),
                    str(repo / "Sources/NativeASR/SmartTurn.swift"), "-o", str(binary)], check=True)
    return binary


def native(data: Path, model: Path, units: str, tag: str, e2e: bool) -> None:
    repo = Path(__file__).resolve().parent.parent
    binary = harness_binary(repo)
    out = data / "port/native"
    out.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        blob, index, _ = clip_paths(data, name)
        dtype = "i16" if name == "eng_zho" else "f32"
        common = ["--model", str(model), "--clips", str(blob), "--index", str(index), "--dtype", dtype]
        cmd = [str(binary), "score", *common, "--units", units, "--out", str(out / f"{name}.{tag}.logits.f32")]
        subprocess.run(cmd + (["--e2e"] if e2e else []), check=True)
        if not e2e:
            ids = ",".join(map(str, FEATURE_IDS[name]))
            subprocess.run([str(binary), "features", *common, "--ids", ids,
                            "--out", str(out / f"{name}.swift.features.f32")], check=True)


# -------------------------------------------------------------------------- compare

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x.astype(np.float64)))


def accuracy(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = probs > 0.5  # benchmark.py / inference.py rule
    tp = int((preds & labels).sum())
    tn = int((~preds & ~labels).sum())
    fp = int((preds & ~labels).sum())
    fn = int((~preds & labels).sum())
    n = len(labels)
    return {"n": n, "acc": (tp + tn) / n, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "fpr": fp / n, "fnr": fn / n}


def delta_row(label: str, native_p: np.ndarray, ref_p: np.ndarray) -> str:
    d = np.abs(native_p - ref_p)
    agree = ((native_p > 0.5) == (ref_p > 0.5))
    flips = np.where(~agree)[0]
    flip_refs = ", ".join(f"{ref_p[i]:.4f}" for i in flips[:6])
    return (f"| {label} | {len(d)} | {d.max():.2e} | {np.percentile(d, 99):.2e} | {d.mean():.2e} | "
            f"{agree.mean() * 100:.3f}% ({len(flips)} flips{': refs ' + flip_refs if len(flips) else ''}) |")


def compare(data: Path, tags: list[str]) -> None:
    ref_dir, native_dir = data / "port/reference", data / "port/native"
    meta = json.loads(clip_paths(data, "eng_zho")[2].read_text())
    edge_meta = json.loads(clip_paths(data, "edge")[2].read_text())
    ref = {name: np.load(ref_dir / f"{name}.ref.onnx_gpu.npy").astype(np.float64) for name in SETS}
    labels = np.array([m["endpoint_bool"] for m in meta])
    langs = np.array([m["language"] for m in meta])
    datasets = np.array([m["dataset"] for m in meta])

    print("## Front end: Swift log-mel vs reference (numpy path) features\n")
    for name in SETS:
        swift = np.fromfile(native_dir / f"{name}.swift.features.f32", dtype=np.float32).reshape(-1, 80, 800)
        refs = np.load(ref_dir / f"{name}.ref.features.npy")
        print(f"- {name} ({len(refs)} clips): max |Δ| = {np.abs(swift - refs).max():.2e}, "
              f"mean |Δ| = {np.abs(swift - refs).mean():.2e}")
    torchfe = ref_dir / "eng_zho.torchfe.onnx_gpu.npy"
    if torchfe.exists():
        tf = np.load(torchfe).astype(np.float64)
        tf_feats = np.load(ref_dir / "eng_zho.torchfe.features.npy")
        np_feats = np.load(ref_dir / "eng_zho.ref.features.npy")
        print(f"- train.py torch feature path vs inference.py numpy path: features max |Δ| = "
              f"{np.abs(tf_feats - np_feats).max():.2e}; ONNX prob max |Δp| = {np.abs(tf - ref['eng_zho']).max():.2e}, "
              f"decision flips = {int(((tf > 0.5) != (ref['eng_zho'] > 0.5)).sum())}/{len(tf)}")

    print("\n## Probability parity vs ONNX gpu fp32 (|Δp|; decisions at p > 0.5)\n")
    print("| variant / subset | clips | max | p99 | mean | decision agreement |")
    print("| :-- | --: | --: | --: | --: | :-- |")
    cpu = np.load(ref_dir / "eng_zho.ref.onnx_cpu.npy").astype(np.float64)
    print(delta_row("reference cpu int8 ONNX, eng+zho", cpu, ref["eng_zho"]))
    natives = {}
    for tag in tags:
        p = {name: sigmoid(np.fromfile(native_dir / f"{name}.{tag}.logits.f32", dtype=np.float32)) for name in SETS}
        natives[tag] = p
        print(delta_row(f"{tag}, eng+zho", p["eng_zho"], ref["eng_zho"]))
        for subset, mask in (("eng", langs == "eng"), ("zho", langs == "zho"),
                             ("eng human_*", np.char.startswith(datasets.astype(str), "human_")),
                             ("eng liva_1", datasets == "liva_1"), ("eng midcentury_1", datasets == "midcentury_1"),
                             ("complete", labels), ("incomplete", ~labels)):
            print(delta_row(f"{tag}, {subset}", p["eng_zho"][mask], ref["eng_zho"][mask]))
        print(delta_row(f"{tag}, edge cases", p["edge"], ref["edge"]))

    print("\n## Edge cases (reference vs native)\n")
    print("| case | seconds | ref p | " + " | ".join(tags) + " |")
    print("| :-- | --: | --: | " + " | ".join("--:" for _ in tags) + " |")
    for i, m in enumerate(edge_meta):
        cells = " | ".join(f"{natives[t]['edge'][i]:.4f}" for t in tags)
        print(f"| {m['id']} | {m['seconds']:.2f} | {ref['edge'][i]:.4f} | {cells} |")

    print("\n## Stock model accuracy (full test subsets, p > 0.5)\n")
    print("| scorer | subset | n | accuracy | precision | recall | FPR | FNR |")
    print("| :-- | :-- | --: | --: | --: | --: | --: | --: |")
    scorers = {"ONNX gpu fp32": ref["eng_zho"], "ONNX cpu int8": cpu}
    scorers.update({f"native {t}": natives[t]["eng_zho"] for t in tags})
    for name, p in scorers.items():
        for lang in ("eng", "zho"):
            mask = langs == lang
            a = accuracy(p[mask], labels[mask])
            print(f"| {name} | {lang} | {a['n']} | {a['acc'] * 100:.2f}% | {a['precision']:.3f} | "
                  f"{a['recall']:.3f} | {a['fpr'] * 100:.2f}% | {a['fnr'] * 100:.2f}% |")


# ------------------------------------------------------------------------- fixtures

def fixtures(data: Path) -> None:
    import soundfile as sf

    build_session, features = reference_pipeline(data)
    session = build_session(data / "ref/smart-turn-v3.2-gpu.onnx")
    repo = Path(__file__).resolve().parent.parent
    jfk, _ = sf.read(repo / "Tests/fixtures/jfk.wav", dtype="float32")
    zh, _ = sf.read(repo / "Tests/fixtures/asr_zh.wav", dtype="float32")
    t = np.arange(2 * SR) / SR
    cases = {
        "jfk.wav (11 s, truncated to last 8 s)": jfk,
        "jfk.wav first 4.2 s (mid-sentence cut)": jfk[: int(4.2 * SR)],
        "asr_zh.wav": zh,
        "asr_zh.wav first 2.2 s (mid-sentence cut)": zh[: int(2.2 * SR)],
        "silence (zeros, 1 s)": np.zeros(SR, np.float32),
        "tone 440 Hz 0.3 amplitude 2 s": (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
    }
    for name, audio in cases.items():
        prob = session.run(None, {"input_features": features(audio)})[0][0].item()
        print(f"{name}: {prob:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("reference")
    p.add_argument("--tag", default="ref", help="'ref' (inference.py env) or 'torchfe' (with --with torch)")
    p = sub.add_parser("native")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--units", default="ane")
    p.add_argument("--tag", required=True)
    p.add_argument("--e2e", action="store_true")
    p = sub.add_parser("compare")
    p.add_argument("--tags", nargs="+", required=True)
    sub.add_parser("fixtures")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.data)
    elif args.cmd == "reference":
        reference(args.data, args.tag)
    elif args.cmd == "native":
        native(args.data, args.model, args.units, args.tag, args.e2e)
    elif args.cmd == "compare":
        compare(args.data, args.tags)
    else:
        fixtures(args.data)


if __name__ == "__main__":
    main()
