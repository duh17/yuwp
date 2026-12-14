#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy",
#   "safetensors",
#   "soundfile",
#   "torch==2.8.0",
#   "transformers==5.19.0",
# ]
# ///
"""Realtime1 Thinker parity: Swift/MLX (`yuwp-tts converse --dump`) vs the PyTorch reference on CPU.

Reference = the whole-utterance path of sglang-omni's fish_realtime/thinker.py (PR #5261): pad the
PCM to a multiple of 640 samples, Fish ATD `audio_mel.LogMelSpectrogram` with `mel_calibration.json`,
ATD `audio_encoder_fish_atd.FishAtdAudioEncoder` (bf16), the chat template with one
<|audio_start|>…<|audio_end|> span per 13 audio rows, and the transformers Qwen3.5-MoE backbone
(bf16) for the first reply token's logits.

  --thinker   official fishaudio/realtime1-mini-thinker snapshot (bf16 safetensors)
  --atd-code  directory with the ATD repo's audio_mel.py, audio_encoder_fish_atd.py,
              configuration_fish_atd.py and mel_calibration.json
  --input     16 kHz mono PCM16 WAV (the same file given to `converse --dump`)
  --dump      safetensors written by `yuwp-tts converse --thinker <dir> --input <wav> --dump <file>`
  --skip-backbone  compare mel, encoder rows and prompt IDs only (no 70 GB backbone load)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import soundfile
import torch
from safetensors import safe_open
from safetensors.numpy import load_file

AUDIO_PAD = "<|audio_pad|>"
# fish_omni_text keys the transformers Qwen3.5-MoE text config has no field for.
FISH_ONLY_TEXT_KEYS = {
    "model_type", "layer_types", "mlp_layer_types", "rotary_interleaved", "use_qk_norm",
    "layernorm_zero_centered_gamma", "shared_expert_gate", "mtp_num_hidden_layers",
}


def import_from(directory: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensors_with_prefix(thinker: Path, prefix: str):
    index = json.loads((thinker / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted({s for k, s in index.items() if k.startswith(prefix)}):
        with safe_open(thinker / shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name.startswith(prefix):
                    yield name, tensors.get_tensor(name)


def compare(label: str, swift: np.ndarray, ref: np.ndarray) -> None:
    swift = swift.astype(np.float64)
    ref = ref.astype(np.float64)
    if swift.shape != ref.shape:
        raise SystemExit(f"{label}: shape {swift.shape} (Swift) != {ref.shape} (reference)")
    diff = np.abs(swift - ref)
    flat = float(np.dot(swift.ravel(), ref.ravel()) / (np.linalg.norm(swift) * np.linalg.norm(ref)))
    line = f"{label}: shape {ref.shape} max_abs {diff.max():.3e} mean_abs {diff.mean():.3e} cosine {flat:.6f}"
    if swift.ndim == 2:
        rows = (swift * ref).sum(-1) / (np.linalg.norm(swift, axis=-1) * np.linalg.norm(ref, axis=-1))
        line += f" min_row_cosine {rows.min():.6f}"
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--thinker", type=Path, required=True)
    parser.add_argument("--atd-code", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--skip-backbone", action="store_true")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    swift = load_file(str(args.dump))
    raw = json.loads((args.thinker / "config.json").read_text())

    pcm, rate = soundfile.read(args.input, dtype="int16")
    if rate != 16000 or pcm.ndim != 1:
        raise SystemExit("input must be 16 kHz mono PCM16")
    pcm = torch.from_numpy(pcm.astype("float32") / 32768)
    pcm = torch.nn.functional.pad(pcm, (0, (-pcm.numel()) % 640))

    mel_module = import_from(args.atd_code, "audio_mel")
    import_from(args.atd_code, "configuration_fish_atd")
    encoder_module = import_from(args.atd_code, "audio_encoder_fish_atd")
    transform = mel_module.LogMelSpectrogram(mel_module.MelCalibration.load(args.atd_code / "mel_calibration.json"))
    features = transform(pcm)
    compare("mel", swift["mel"], features.T.numpy())

    audio_kwargs = dict(raw["audio_encoder_config"])
    audio_kwargs.pop("model_type")
    audio_kwargs["conv_block_limit"] = audio_kwargs.pop("conv_chunksize")
    audio_config = encoder_module.FishAtdAudioEncoderConfig(**audio_kwargs)
    state = {name.removeprefix("audio_encoder."): value for name, value in tensors_with_prefix(args.thinker, "audio_encoder.")}

    def encode(dtype: torch.dtype) -> torch.Tensor:
        encoder = encoder_module.FishAtdAudioEncoder(audio_config).to(dtype)
        encoder.load_state_dict({k: v.to(dtype) for k, v in state.items()}, strict=True)
        encoder._reset_non_persistent_buffers()
        return encoder.eval()(features, torch.tensor([features.shape[-1]])).hidden_states

    rows = encode(torch.bfloat16)
    compare("audio rows vs reference bf16", swift["audio_rows"], rows.float().numpy())
    # A few rows are sensitive to bf16 rounding across 32 layers; the float32 reference shows how far
    # the reference's own bf16 run drifts, as the noise floor for the Swift error.
    rows32 = encode(torch.float32).numpy()
    compare("audio rows vs reference fp32", swift["audio_rows"], rows32)
    compare("reference bf16 vs reference fp32 (noise floor)", rows.float().numpy(), rows32)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.thinker), local_files_only=True)
    content = "".join("<|audio_start|>" + AUDIO_PAD * block.shape[0] + "<|audio_end|>" for block in rows.split(13))
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    swift_ids = swift["prompt_ids"].astype(np.int64).tolist()
    print(f"prompt ids: {len(ids)} tokens, {'identical' if ids == swift_ids else 'DIFFERENT'} to Swift")
    if ids != swift_ids:
        raise SystemExit(f"reference {ids[:24]}… vs Swift {swift_ids[:24]}…")
    if args.skip_backbone:
        return

    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    text = raw["text_config"]
    kwargs = {k: v for k, v in text.items() if k not in FISH_ONLY_TEXT_KEYS}
    kwargs["full_attention_interval"] = text["layer_types"].index("full_attention") + 1
    config = Qwen3_5MoeTextConfig(**kwargs)
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(config)
    state = {}
    for name, value in tensors_with_prefix(args.thinker, "model.language_model."):
        state["model." + name.removeprefix("model.language_model.")] = value
    for name, value in tensors_with_prefix(args.thinker, "lm_head."):
        state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
    # Built on the meta device: rebuild the float32 RoPE buffers on the CPU; weights stay as loaded (bf16).
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
    model.eval()
    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise SystemExit(f"buffer {name} was not initialized")

    input_ids = torch.tensor([ids])
    embeddings = model.get_input_embeddings()(input_ids)
    embeddings[input_ids == raw["audio_pad_token_id"]] = rows.to(embeddings.dtype)
    logits = model(inputs_embeds=embeddings, attention_mask=torch.ones_like(input_ids)).logits[0, -1].float().numpy()
    swift_logits = swift["logits"]
    compare("first-token logits", swift_logits[None], logits[None])
    ref_top = np.argsort(-logits)[:5]
    swift_top = np.argsort(-swift_logits)[:5]
    print(f"top-1: reference {ref_top[0]} {tokenizer.decode([int(ref_top[0])])!r}, Swift {swift_top[0]} "
          f"{tokenizer.decode([int(swift_top[0])])!r} -> {'MATCH' if ref_top[0] == swift_top[0] else 'MISMATCH'}")
    print(f"top-5 reference {ref_top.tolist()} Swift {swift_top.tolist()}")


if __name__ == "__main__":
    main()
