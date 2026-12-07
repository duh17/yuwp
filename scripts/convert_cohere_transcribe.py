#!/usr/bin/env -S uv run --python 3.11 --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "mlx>=0.29",
#     "numpy",
#     "safetensors",
# ]
# ///
"""Convert the Cohere Transcribe 2 checkpoint (CohereAsrV2, NeMo-style names) to MLX bf16.

Reads `model.safetensors` of the official snapshot, renames the NeMo tensor names to the
transformers modeling names with the official table (`transformers/conversion_mapping.py`,
`"cohere_asr_v2"`), transposes the convolution kernels to MLX's layout, drops the timestamp
(CTC) head, the word boundary head and the mel filterbank, and writes one bf16
`model.safetensors` plus the tokenizer/config files and `conversion.json`.

Layouts written:
  * `Linear`/embedding weights keep PyTorch's `(out_features, in_features)`.
  * `Conv1d` weights become `(out_channels, kernel, in_channels)` (not `/ groups`).
  * `Conv2d` weights become `(out_channels, kernel_h, kernel_w, in_channels)`.
  * Everything is bfloat16; nothing is quantized.

The LM head is tied to the decoder's token embedding (`tie_word_embeddings: true`, and the
checkpoint has no `proj_out.weight`), so it is stored once as `decoder.embed_tokens.weight`.

    uv run --script scripts/convert_cohere_transcribe.py \
        --source ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots/<sha> \
        --out "$HOME/Library/Application Support/Yuwp/models/cohere-transcribe-2.0-mlx-bf16"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

WEIGHT_FILE = "model.safetensors"

# The official `cohere_asr_v2` renames from transformers/conversion_mapping.py, plus the
# filterbank and window that only the feature extractor used (dropped: the reference computes
# them in fp32 from the slaney formula, the checkpoint's bf16 copy is not what it feeds).
RENAMES: list[tuple[str, str]] = [
    (r"^encoder\.pre_encode\.conv\.", "encoder.subsampler.layers."),
    (r"^encoder\.pre_encode\.out\.", "encoder.subsampler.linear."),
    (r"^encoder\.final_norm\.", "encoder.out_norm."),
    (r"^(encoder\.layers\.\d+)\.self_attn\.linear_q\.", r"\1.self_attn.q_proj."),
    (r"^(encoder\.layers\.\d+)\.self_attn\.linear_k\.", r"\1.self_attn.k_proj."),
    (r"^(encoder\.layers\.\d+)\.self_attn\.linear_v\.", r"\1.self_attn.v_proj."),
    (r"^(encoder\.layers\.\d+)\.self_attn\.linear_out\.", r"\1.self_attn.o_proj."),
    (r"^(encoder\.layers\.\d+)\.conv\.batch_norm\.", r"\1.conv.norm."),
    (r"^transf_decoder\._decoder\.embedding\.token_embedding\.", "decoder.embed_tokens."),
    (r"^transf_decoder\._decoder\.encoder_bridge\.", "multi_modal_projector.linear."),
    (r"^transf_decoder\._decoder\.final_norm\.", "decoder.norm."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.self_norm\.", r"decoder.layers.\1.input_layernorm."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.self_attention\.", r"decoder.layers.\1.self_attn."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.cross_norm\.", r"decoder.layers.\1.post_attention_layernorm."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.cross_attention\.", r"decoder.layers.\1.encoder_attn."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.ffn_norm\.", r"decoder.layers.\1.final_layernorm."),
    (r"^transf_decoder\._decoder\.layers\.(\d+)\.ffn\.", r"decoder.layers.\1.mlp."),
]

# Tensor names nothing downstream needs, with the reason recorded in conversion.json.
DROPPED: dict[str, str] = {
    "aux_ctc.": "word timestamp (CTC) and word boundary heads: only used to time words",
    "preprocessor.featurizer.": "bf16 mel filterbank and window: the fp32 front end computes its own",
    "num_batches_tracked": "BatchNorm training counter: inference uses the running statistics",
}
# Tensor name suffixes that need a transpose, and the permutation applied.
CONV1D = (".conv.pointwise_conv1.weight", ".conv.depthwise_conv.weight", ".conv.pointwise_conv2.weight")
CONV2D = tuple(f"encoder.subsampler.layers.{index}.weight" for index in (0, 2, 3, 5, 6))
# The inverse permutation, which the self-check uses to put a converted kernel
# back into PyTorch's layout.
TORCH_PERMUTATION = {"conv1d": (0, 2, 1), "conv2d": (0, 3, 1, 2)}

COPY = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def target_name(source: str) -> str | None:
    for prefix in DROPPED:
        if source.startswith(prefix) or source.endswith(prefix):
            return None
    for pattern, replacement in RENAMES:
        if re.search(pattern, source):
            return re.sub(pattern, replacement, source)
    return source  # the official renaming leaves unmatched names as they are


def snapshot_sha(source: Path) -> str | None:
    parts = source.resolve().parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def convert_tensor(name: str, array):
    import mlx.core as mx

    if name.endswith(CONV1D):
        array = mx.transpose(array, (0, 2, 1))
    elif name in CONV2D:
        array = mx.transpose(array, (0, 2, 3, 1))
    return array.astype(mx.bfloat16)


def to_torch_layout(kind: str, array):
    """A converted tensor back in PyTorch's layout (the inverse of `convert_tensor`)."""
    import mlx.core as mx

    permutation = TORCH_PERMUTATION.get(kind)
    return array if permutation is None else mx.transpose(array, permutation)


def check_converted(source, converted, kind: str, *, stride, padding, groups) -> float:
    """Compare one converted tensor with the checkpoint's own tensor.

    `source` is the checkpoint's PyTorch-layout tensor and `converted` the
    MLX-layout tensor this script wrote. The round trip puts the converted kernel
    back into PyTorch's layout, and both sides then run the same random input.
    """
    import mlx.core as mx
    import torch

    # The conversion rounds every tensor to bf16; the layout check compares
    # against the checkpoint rounded the same way.
    expected = source.astype(mx.bfloat16).astype(mx.float32)
    round_trip = to_torch_layout(kind, converted.astype(mx.float32))
    if tuple(round_trip.shape) != tuple(expected.shape) or not np.array_equal(
        np.array(round_trip), np.array(expected)
    ):
        raise SystemExit(
            f"self-check layout failed for {kind}: converted {tuple(converted.shape)} in MLX layout "
            f"is {tuple(round_trip.shape)} in PyTorch layout, not {tuple(source.shape)}"
        )

    torch_weight = torch.from_numpy(np.array(expected))
    rng = np.random.default_rng(0)
    if kind == "linear":
        in_channels = expected.shape[1]
        x_np = rng.standard_normal((4, 7, in_channels), dtype=np.float32)
        expected_output = torch.nn.functional.linear(torch.from_numpy(x_np), torch_weight)
        got = mx.matmul(mx.array(x_np), mx.transpose(converted, (1, 0)))
    elif kind == "conv1d":
        channels = groups * expected.shape[1]
        x_np = rng.standard_normal((2, 37, channels), dtype=np.float32)
        expected_output = torch.nn.functional.conv1d(
            torch.from_numpy(x_np).permute(0, 2, 1),
            torch_weight,
            stride=stride,
            padding=padding,
            groups=groups,
        ).permute(0, 2, 1)
        got = mx.conv1d(mx.array(x_np), converted, stride=stride, padding=padding, groups=groups)
    elif kind == "conv2d":
        channels = groups * expected.shape[1]
        x_np = rng.standard_normal((2, 13, 17, channels), dtype=np.float32)
        expected_output = torch.nn.functional.conv2d(
            torch.from_numpy(x_np).permute(0, 3, 1, 2),
            torch_weight,
            stride=stride,
            padding=padding,
            groups=groups,
        ).permute(0, 2, 3, 1)
        got = mx.conv2d(mx.array(x_np), converted, stride=stride, padding=padding, groups=groups)
    else:
        raise ValueError(f"unknown tensor kind {kind}")
    return float(np.abs(expected_output.detach().numpy() - np.array(got)).max())


def self_check(source_tensors: dict, key_map: dict[str, str], converted: dict) -> list[tuple[str, str, float]]:
    """Compare the converted kernels and a linear against the checkpoint's tensors and PyTorch."""
    source_by_target = {target: source for source, target in key_map.items()}
    results = []
    for name, kind, groups, stride, padding in [
        ("encoder.subsampler.layers.2.weight", "conv2d", 256, (2, 2), (1, 1)),
        ("encoder.layers.0.conv.depthwise_conv.weight", "conv1d", 1280, 1, 4),
        ("encoder.layers.0.conv.pointwise_conv1.weight", "conv1d", 1, 1, 0),
        ("encoder.layers.0.feed_forward1.up_proj.weight", "linear", 1, None, None),
    ]:
        source_name = source_by_target.get(name, name)
        if source_name not in source_tensors or name not in converted:
            raise SystemExit(f"self-check cannot find {name} in the checkpoint")
        difference = check_converted(
            source_tensors[source_name], converted[name], kind, stride=stride, padding=padding, groups=groups
        )
        results.append((kind, name, difference))
        log(f"self-check {kind} {name}: max |torch - mlx| = {difference:.3e}")
        if difference > 2e-4:
            raise SystemExit(f"self-check failed for {name}")
    return results


def prepare_output(source: Path, out: Path, force: bool) -> Path:
    """Create `out`, refusing to delete the checkpoint directory it reads."""
    if out.resolve() == source.resolve():
        raise SystemExit(f"--out must differ from --source ({out})")
    if out.exists():
        if not force:
            raise SystemExit(f"{out} already exists: pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, type=Path, help="the HF snapshot directory to convert")
    parser.add_argument("--out", required=True, type=Path, help="output directory (created, must not exist)")
    parser.add_argument("--force", action="store_true", help="replace an existing output directory")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="also check the transposes against PyTorch (needs torch in the environment)",
    )
    args = parser.parse_args()

    import mlx.core as mx

    source = args.source.expanduser()
    weights_path = source / WEIGHT_FILE
    if not weights_path.is_file():
        raise SystemExit(f"no {WEIGHT_FILE} in {source}")
    out = prepare_output(source, args.out.expanduser(), args.force)

    log(f"reading {weights_path} ({weights_path.stat().st_size / 1e9:.2f} GB)")
    source_tensors = mx.load(str(weights_path))
    log(f"{len(source_tensors)} source tensors")

    converted = {}
    key_map: dict[str, str] = {}
    dropped: dict[str, str] = {}
    for source_name in sorted(source_tensors):
        target = target_name(source_name)
        if target is None:
            reason = next(
                reason
                for prefix, reason in DROPPED.items()
                if source_name.startswith(prefix) or source_name.endswith(prefix)
            )
            dropped[source_name] = reason
            continue
        if target in converted:
            raise SystemExit(f"two source tensors map to {target}")
        converted[target] = convert_tensor(target, source_tensors[source_name])
        key_map[source_name] = target

    if not any(name.startswith("decoder.embed_tokens.") for name in converted):
        raise SystemExit("the token embedding is missing: the tied LM head would be lost")
    leftovers = [
        name
        for name in converted
        if name.startswith(("aux_ctc.", "preprocessor.", "transf_decoder.", "encoder.pre_encode."))
    ]
    if leftovers:
        raise SystemExit(f"names the renaming missed: {leftovers[:3]}")

    if args.self_check:
        self_check(source_tensors, key_map, converted)

    log(f"writing {len(converted)} tensors")
    mx.save_safetensors(str(out / WEIGHT_FILE), converted, metadata={"format": "mlx-bf16"})

    for name in COPY:
        shutil.copyfile(source / name, out / name)

    config = json.loads((source / "config.json").read_text())
    encoder_config = config.get("encoder_config", {})
    decoder_config = config.get("decoder_config", {})

    def head_dim(section: dict) -> int | None:
        if section.get("head_dim"):
            return section["head_dim"]
        if section.get("hidden_size") and section.get("num_attention_heads"):
            return section["hidden_size"] // section["num_attention_heads"]
        return None

    conversion = {
        "format": "mlx-bf16",
        "source": "CohereLabs/cohere-transcribe-2.0",
        "source_sha": snapshot_sha(source),
        "script": "scripts/convert_cohere_transcribe.py",
        "weight_file": WEIGHT_FILE,
        "dtype": "bfloat16",
        "quantization": None,
        "layouts": {
            "linear": "(out_features, in_features), as PyTorch",
            "conv1d": "(out_channels, kernel, in_channels), transposed from PyTorch",
            "conv2d": "(out_channels, kernel_h, kernel_w, in_channels), transposed from PyTorch",
            "embedding": "(vocab_size, hidden_size), shared with the LM head",
        },
        "tied_weights": {"lm_head.weight": "decoder.embed_tokens.weight"},
        "key_map": key_map,
        "dropped_tensors": dropped,
        "notes": {
            "encoder_layers": encoder_config.get("num_hidden_layers"),
            "encoder_hidden_size": encoder_config.get("hidden_size"),
            "encoder_head_dim": head_dim(encoder_config),
            "decoder_layers": decoder_config.get("num_hidden_layers"),
            "decoder_hidden_size": decoder_config.get("hidden_size"),
            "decoder_head_dim": head_dim(decoder_config),
            "decoder_kv_heads": decoder_config.get("num_key_value_heads"),
            "batch_norm_eps": 1e-5,
            "time_reduction": (
                f"{encoder_config.get('subsampling_factor')}x, "
                f"{int(math.log2(encoder_config.get('subsampling_factor') or 1))} stride-2 Conv2d layers"
            ),
            "mel_flatten_order": "channel-major: the subsampler's linear sees [channel][mel_bin] flattened",
        },
    }
    (out / "conversion.json").write_text(json.dumps(conversion, indent=2) + "\n")

    total = sum((out / name).stat().st_size for name in [WEIGHT_FILE, *COPY, "conversion.json"])
    log(f"wrote {out} ({total / 1e9:.2f} GB, {len(converted)} tensors, {len(dropped)} dropped)")
    for name in [WEIGHT_FILE, "config.json", "tokenizer.json", "conversion.json"]:
        log(f"  {name}: {(out / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
