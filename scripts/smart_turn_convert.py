#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.7.0",
#   "coremltools==9.0",
#   "onnx==1.19.1",
#   "onnxruntime==1.23.2",
#   "numpy==2.2.6",
#   "transformers==4.48.2",
# ]
# ///
"""Convert Pipecat Smart Turn v3.2 (fp32 ONNX) to Core ML for Yuwp.

Source of truth: `smart-turn-v3.2-gpu.onnx` (fp32). Weights are lifted into the
PyTorch `SmartTurn` module (scripts/smart_turn_model.py), checked against ONNX
Runtime, then converted with coremltools.

Also writes <out>/smart_turn_weights.npz (same weights, for the MLX benchmark).

Variants written to <out>/ (mlpackage + compiled mlmodelc):
  smart_turn_ane_fp16   log-mel (1,80,800) -> logit, fp16, ANE transformer layout ((B,C,1,S),
                        1x1 convs, per-head attention)  (shipped as smart_turn_v3_2.mlmodelc)
  smart_turn_fp16   same function, plain (B,S,C) layout, fp16 compute
  smart_turn_fp32   same function, plain layout, fp32 compute
  smart_turn_w8     plain layout, fp16 compute, int8 linear-quantized weights
  smart_turn_e2e_fp16   padded audio (1,128000) -> logit, Whisper log-mel in-graph, fp16
  smart_turn_e2e_mixed  same, front end kept fp32, encoder fp16

The e2e variants exist only to compare "front end in the Core ML graph" against
"front end in Swift/Accelerate" (see the port report). Ship by copying
<out>/smart_turn_ane_fp16.mlmodelc to Sources/NativeASR/Resources/smart_turn_v3_2.mlmodelc.

Usage:
  scripts/smart_turn_convert.py --onnx <smart-turn-v3.2-gpu.onnx> --out <dir>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F
from transformers.audio_utils import mel_filter_bank

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smart_turn_model import N_FRAMES, N_MELS, SmartTurn, SmartTurnANE, load_reference_model  # noqa: E402

SAMPLE_RATE = 16_000
N_SAMPLES = 8 * SAMPLE_RATE
N_FFT = 400
HOP = 160


def whisper_mel_filters() -> np.ndarray:
    """(201, 80) slaney mel filters, exactly WhisperFeatureExtractor's."""
    return mel_filter_bank(
        num_frequency_bins=1 + N_FFT // 2,
        num_mel_filters=N_MELS,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=SAMPLE_RATE,
        norm="slaney",
        mel_scale="slaney",
    )


class EndToEnd(nn.Module):
    """Padded 8 s audio -> logit, with WhisperFeatureExtractor(do_normalize=True) in-graph.

    STFT is a stride-160 conv1d with a fixed windowed DFT basis (cos rows then
    -sin rows), followed by power, mel projection, log10 floor, Whisper's
    global-max clamp and (x + 4) / 4.
    """

    def __init__(self, core: SmartTurn) -> None:
        super().__init__()
        self.core = core
        n = np.arange(N_FFT)
        k = np.arange(1 + N_FFT // 2)
        window = np.hanning(N_FFT + 1)[:-1]  # periodic Hann, as in transformers window_function
        angle = 2 * np.pi * np.outer(k, n) / N_FFT
        basis = np.concatenate([np.cos(angle), -np.sin(angle)]) * window[None, :]
        self.register_buffer("basis", torch.from_numpy(basis[:, None, :].astype(np.float32)))
        self.register_buffer("mel", torch.from_numpy(whisper_mel_filters().T.astype(np.float32)))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        mean = audio.mean(dim=-1, keepdim=True)
        var = ((audio - mean) ** 2).mean(dim=-1, keepdim=True)
        x = (audio - mean) / torch.sqrt(var + 1e-7)
        x = F.pad(x[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.basis, stride=HOP)[:, :, :N_FRAMES]
        bins = 1 + N_FFT // 2
        power = spec[:, :bins] ** 2 + spec[:, bins:] ** 2
        mel = torch.matmul(self.mel, power)
        log_spec = torch.log(torch.clamp(mel, min=1e-10)) * (1.0 / np.log(10.0))
        peak = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        return self.core((log_spec + 4.0) / 4.0)


def onnx_probs(session: ort.InferenceSession, features: np.ndarray) -> np.ndarray:
    return session.run(None, {"input_features": features.astype(np.float32)})[0][:, 0]


def compile_model(package: Path, out_dir: Path) -> Path:
    compiled = out_dir / f"{package.stem}.mlmodelc"
    if compiled.exists():
        shutil.rmtree(compiled)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(out_dir)], check=True,
                   stdout=subprocess.DEVNULL)
    return compiled


def save(mlmodel: ct.models.MLModel, name: str, out_dir: Path, description: str) -> None:
    mlmodel.short_description = description
    mlmodel.author = "Pipecat Smart Turn v3.2 (BSD-2-Clause), converted for Yuwp"
    mlmodel.version = "3.2"
    package = out_dir / f"{name}.mlpackage"
    if package.exists():
        shutil.rmtree(package)
    mlmodel.save(str(package))
    compiled = compile_model(package, out_dir)
    size = sum(f.stat().st_size for f in compiled.rglob("*") if f.is_file())
    print(f"  {name}: {compiled} ({size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = load_reference_model(str(args.onnx))
    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    # Realistic log-mel range is [-1.5, ~2.5]; random normal also exercises the head.
    probes = np.concatenate([
        rng.standard_normal((4, N_MELS, N_FRAMES)),
        rng.uniform(-1.5, 1.5, (4, N_MELS, N_FRAMES)),
    ]).astype(np.float32)
    with torch.no_grad():
        torch_probs = torch.sigmoid(model(torch.from_numpy(probes)))[:, 0].numpy()
    ref = onnx_probs(session, probes)
    print(f"torch vs onnx: max |dp| = {np.abs(torch_probs - ref).max():.2e} over {len(ref)} probes "
          f"(probs {np.round(ref, 4).tolist()})")
    assert np.abs(torch_probs - ref).max() < 1e-5, "weight mapping mismatch"
    # Same weights for the MLX comparison point (scripts/smart_turn_bench.py mlx).
    np.savez(args.out / "smart_turn_weights.npz",
             **{k: v.detach().numpy() for k, v in model.state_dict().items()},
             mel_filters=whisper_mel_filters().astype(np.float32))

    features = torch.zeros(1, N_MELS, N_FRAMES)
    traced = torch.jit.trace(model, features)
    feature_input = [ct.TensorType(name="input_features", shape=(1, N_MELS, N_FRAMES), dtype=np.float32)]
    logit_output = [ct.TensorType(name="logit", dtype=np.float32)]
    common = dict(convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14)

    print("converting:")
    fp16 = ct.convert(traced, inputs=feature_input, outputs=logit_output,
                      compute_precision=ct.precision.FLOAT16, **common)
    save(fp16, "smart_turn_fp16", args.out,
         "Smart Turn v3.2: Whisper log-mel (1,80,800) -> end-of-turn logit (fp16)")
    fp32 = ct.convert(traced, inputs=feature_input, outputs=logit_output,
                      compute_precision=ct.precision.FLOAT32, **common)
    save(fp32, "smart_turn_fp32", args.out,
         "Smart Turn v3.2: Whisper log-mel (1,80,800) -> end-of-turn logit (fp32)")
    w8 = ct.optimize.coreml.linear_quantize_weights(
        fp16, ct.optimize.coreml.OptimizationConfig(
            global_config=ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric")))
    save(w8, "smart_turn_w8", args.out,
         "Smart Turn v3.2: Whisper log-mel (1,80,800) -> end-of-turn logit (int8 weights)")

    ane = SmartTurnANE(model).eval()
    with torch.no_grad():
        ane_probs = torch.sigmoid(ane(torch.from_numpy(probes)))[:, 0].numpy()
    print(f"ANE layout vs onnx: max |dp| = {np.abs(ane_probs - ref).max():.2e}")
    assert np.abs(ane_probs - ref).max() < 1e-5, "ANE layout mismatch"
    ane_fp16 = ct.convert(torch.jit.trace(ane, features), inputs=feature_input, outputs=logit_output,
                          compute_precision=ct.precision.FLOAT16, **common)
    save(ane_fp16, "smart_turn_ane_fp16", args.out,
         "Smart Turn v3.2: Whisper log-mel (1,80,800) -> end-of-turn logit (fp16, ANE layout)")

    e2e = EndToEnd(model).eval()
    e2e_traced = torch.jit.trace(e2e, torch.zeros(1, N_SAMPLES))
    audio_input = [ct.TensorType(name="audio", shape=(1, N_SAMPLES), dtype=np.float32)]
    e2e_fp16 = ct.convert(e2e_traced, inputs=audio_input, outputs=logit_output,
                          compute_precision=ct.precision.FLOAT16, **common)
    save(e2e_fp16, "smart_turn_e2e_fp16", args.out,
         "Smart Turn v3.2: padded 8 s audio -> logit, log-mel in-graph (fp16)")

    # Keep everything up to and including the log-mel normalisation in fp32: the
    # power spectrum of unit-variance speech overflows fp16 (>65504) and the
    # 1e-10 floor underflows it. The encoder starts at the first conv.
    # The fp16 pass visits ops in program order, so flip to fp16 at the first conv
    # that consumes the 80-bin features.
    in_encoder = False

    def encoder_op(op) -> bool:
        nonlocal in_encoder
        if op.op_type == "conv" and op.inputs["x"].shape[1] == N_MELS:
            in_encoder = True
        return in_encoder

    e2e_mixed = ct.convert(
        e2e_traced, inputs=audio_input, outputs=logit_output,
        compute_precision=ct.transform.FP16ComputePrecision(op_selector=encoder_op), **common)
    save(e2e_mixed, "smart_turn_e2e_mixed", args.out,
         "Smart Turn v3.2: padded 8 s audio -> logit, fp32 log-mel in-graph, fp16 encoder")


if __name__ == "__main__":
    main()
