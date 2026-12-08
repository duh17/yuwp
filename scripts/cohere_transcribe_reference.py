#!/usr/bin/env -S uv run --python 3.11 --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy",
#     "soundfile",
#     "torch",
#     "torchaudio",
#     "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0",
# ]
# ///
"""Float-level reference artifacts for Cohere Transcribe 2 (CohereAsrV2).

Runs the official transformers implementation of a Cohere Transcribe 2 checkpoint
(`CohereLabs/cohere-transcribe-2.0` or `CohereLabs/cohere-transcribe-2.0-nano`, whichever `--model`
names; the manifest's `source` is its repo) on WAV clips and writes, per clip, everything a port has to match: the processor's normalized log-mel
features, the encoder's last hidden state, the decoder prompt ids, the greedy token ids and the
decoded text. One `manifest.json` records shapes, versions, device and dtype.

Every clip is run twice. The `official` variant is the processor as published, which dithers the
waveform by 1e-5 with a torch RNG seeded from the clip's sample count; the `portable` variant is
the same pipeline with `dither=0`, which NeMo (and so a port without torch's RNG) produces. They
decode the same text on most audio, not always, and their features differ where the audio is
silent, so both are kept under `<clip>/` and `<clip>/*_nodither.*`.

The model is loaded once, in fp32, and run with eager attention so the reference is the plain
unfused graph. With `--device auto` (the default) the first clip is transcribed on CPU and on
MPS, and MPS is used for the remaining clips only when the two texts are identical. Clips must
be at most 30 s: the feature extractor chunks longer audio, and this script refuses it rather
than write ambiguous artifacts. A file that is not 16 kHz mono is loaded with the processor's
own `load_audio`, so it is resampled exactly as the official call would.

    uv run --script scripts/cohere_transcribe_reference.py \
        --model ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots/<sha> \
        --out $HOME/scratch/cohere-parity \
        path/to/en_us.wav path/to/cmn.wav:zh path/to/en_us2.wav

The output also holds `frontend/mel_filters.npy` (128 x 257) and `frontend/hann_window_400.npy`,
the fp32 front-end constants the reference feeds the model.

Each positional clip is `PATH` or `PATH:LANGUAGE` (the suffix wins only when `PATH` itself does
not exist). `--language` (default `en`) applies to clips without a suffix.

`--word-timestamps FIXTURE.json` instead times every clip of the snapshot's `tests/samples.json`
with the official `align_word_timestamps`, in the checkpoint's own dtype (bf16 weights, fp32
alignment heads) on CPU with dither off, and writes one compact JSON fixture: per clip the
transcript, each word with its 10 ms start and end, and the word timestamp head's (CTC-only)
start and end. `Tests/fixtures/cohere/word_timestamps.json` (2B) and `word_timestamps_nano.json`
(Nano) are that output:

    uv run --script scripts/cohere_transcribe_reference.py \
        --model ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots/<sha> \
        --word-timestamps Tests/fixtures/cohere/word_timestamps.json --force
    uv run --script scripts/cohere_transcribe_reference.py \
        --model ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/<sha> \
        --word-timestamps Tests/fixtures/cohere/word_timestamps_nano.json --force

The Swift tests read the artifacts of the clip mode from `COHERE_PARITY` (2B) and
`COHERE_NANO_PARITY` (Nano), each written from that checkpoint's `tests/audio` clips
`en_us-1671__row_000110.wav`, `cmn_hans_cn-1759__row_000709.wav:zh` and `en_us-1852__row_000300.wav`.

`--alignment-cases FIXTURE.json` writes seeded random cases of the two algorithms the word times
rest on, with torchaudio's and the processor's answers: `forced_align` + `merge_tokens` on small
log-probability matrices full of ties, and `_place_word_boundaries` on small score tracks, some
of them infeasible (`Tests/fixtures/cohere/alignment_cases.json`; the model is not loaded).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# The feature extractor's fast path is `max_audio_clip_s - overlap_chunk_second`
# (35 s - 5 s). Longer audio is split into chunks, which a reference cannot use.
MAX_CLIP_SECONDS = 30


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def prepare_output(out: Path, force: bool) -> Path:
    """Expand and create the output directory; replacing one needs `--force`."""
    out = out.expanduser()
    if out.exists():
        if not force:
            raise SystemExit(f"{out} already exists: pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_clip(spec: str, default_language: str) -> tuple[Path, str]:
    """`PATH` -> (PATH, default), `PATH:LANG` -> (PATH, LANG) when LANG is not part of PATH."""
    path = Path(spec).expanduser()
    if path.is_file():
        return path, default_language
    if ":" in spec:
        candidate, language = spec.rsplit(":", 1)
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_file() and 2 <= len(language) <= 3 and language.isalpha():
            return candidate_path, language
    raise SystemExit(f"no such WAV file: {spec}")


def snapshot_sha(model_dir: Path) -> str | None:
    """The commit sha of a Hugging Face snapshot directory (`.../snapshots/<sha>`)."""
    parts = model_dir.resolve().parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def repo_id(model_dir: Path) -> str:
    """The Hugging Face repo of a cache snapshot (`models--<org>--<name>/snapshots/<sha>`), else the path."""
    for part in reversed(model_dir.expanduser().resolve().parts):
        if part.startswith("models--"):
            return part.removeprefix("models--").replace("--", "/", 1)
    return str(model_dir)


def read_wav(path: Path) -> tuple[np.ndarray, int | None]:
    """16 kHz mono samples, and the original rate when the file had to be resampled."""
    import soundfile
    from transformers.audio_utils import load_audio

    audio, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if sample_rate == 16000 and audio.shape[1] == 1:
        return audio[:, 0].copy(), None
    # The processor's own loader, so a resampled file sees the samples the official call sees.
    waveform = load_audio(str(path), sampling_rate=16000)
    return np.asarray(waveform, dtype=np.float32).reshape(-1), sample_rate


def word_timestamp_entry(sample: dict, timed: dict, ctc: dict) -> dict:
    """One clip of the fixture: the 10 ms words and the CTC-only times of the same words."""
    words = [[chunk["text"], *chunk["timestamp"]] for chunk in timed["chunks"]]
    ctc_words = [chunk["text"] for chunk in ctc["chunks"]]
    if ctc_words != [word for word, _, _ in words]:
        raise SystemExit(f"{sample['sample_id']}: the CTC-only pass timed other words than the 10 ms pass")
    return {
        "id": sample["sample_id"],
        "audio": sample["audio"],
        "language": sample["language"],
        "text": timed["text"],
        "words": words,
        "ctc": [list(chunk["timestamp"]) for chunk in ctc["chunks"]],
        "alignment_error": timed["alignment_error"],
        "ctc_alignment_error": ctc["alignment_error"],
        "unaligned_words": len(timed["unaligned_words"]),
    }


def write_word_timestamps(model_dir: Path, out: Path, force: bool) -> None:
    """The official word times of every snapshot test clip, in the checkpoint's dtype, dither off."""
    import torch
    import torchaudio
    import transformers
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    out = out.expanduser()
    if out.exists() and not force:
        raise SystemExit(f"{out} already exists: pass --force to replace it")
    processor = AutoProcessor.from_pretrained(model_dir)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(model_dir, dtype="auto")
    model.eval()
    log(f"transformers {transformers.__version__} torch {torch.__version__} torchaudio {torchaudio.__version__} "
        f"dtype {model.dtype}")
    published = json.loads((model_dir / "tests" / "samples.json").read_text())
    samples = published["samples"]
    clips = []
    for sample in samples:
        waveform, _ = read_wav(model_dir / "tests" / sample["audio"])
        language = sample["language"]
        inputs = processor.apply_transcription_request(audio=waveform, language=language).to("cpu", dtype=model.dtype)
        started = time.time()
        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True, do_sample=False, num_beams=1)
        texts = processor.decode(outputs.sequences, skip_special_tokens=True)
        texts = [texts] if isinstance(texts, str) else texts
        logits = outputs.alignment_logits
        common = {"language": language, "audio_chunk_index": inputs["audio_chunk_index"]}
        timed = processor.align_word_timestamps(texts, logits, inputs["attention_mask"], **common)[0]
        ctc_only = CohereAsrV2AlignmentLogits(word_timestamp_logits=logits.word_timestamp_logits)
        ctc = processor.align_word_timestamps(texts, ctc_only, inputs["attention_mask"], **common)[0]
        clips.append(word_timestamp_entry(sample, timed, ctc))
        log(f"{sample['sample_id']}: {len(clips[-1]['words'])} words {time.time() - started:.1f}s  {timed['text']}")
    fixture = {
        "source": published.get("model") or repo_id(model_dir),
        "source_sha": snapshot_sha(model_dir),
        "script": "scripts/cohere_transcribe_reference.py --word-timestamps",
        "transformers": transformers.__version__,
        "transformers_commit": "4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0",
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "device": "cpu",
        "dtype": str(model.dtype).removeprefix("torch."),
        "dither": 0.0,
        "clips": clips,
    }
    # one clip per line: small, and a diff names the clip that moved
    lines = [json.dumps(clip, ensure_ascii=False) for clip in clips]
    header = json.dumps({key: value for key, value in fixture.items() if key != "clips"}, ensure_ascii=False)
    out.write_text(header[:-1] + ', "clips": [\n' + ",\n".join(lines) + "\n]}\n")
    log(f"wrote {out}")


def write_alignment_cases(out: Path, force: bool, seed: int = 20260515) -> None:
    """Random small cases of torchaudio's CTC alignment and the word boundary placement."""
    import torch
    from torchaudio.functional import forced_align, merge_tokens
    from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries

    out = out.expanduser()
    if out.exists() and not force:
        raise SystemExit(f"{out} already exists: pass --force to replace it")
    rng = np.random.default_rng(seed)
    ctc = []
    while len(ctc) < 80:
        frames, classes = int(rng.integers(1, 15)), int(rng.integers(2, 7))
        blank = int(rng.integers(0, classes))
        labels = [int(label) for label in rng.choice([c for c in range(classes) if c != blank], rng.integers(1, 7))]
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        if frames < len(labels) + repeats:
            continue
        # few distinct logits, so equal scores (ties) are common
        logits = torch.tensor(rng.integers(0, 3, (frames, classes)), dtype=torch.float32)
        log_probs = logits.log_softmax(-1)
        path, scores = forced_align(log_probs[None], torch.tensor([labels]), blank=blank)
        spans = merge_tokens(path[0], scores[0], blank=blank)
        ctc.append(
            {
                "log_probs": log_probs.flatten().tolist(),
                "classes": classes,
                "blank": blank,
                "targets": labels,
                "path": path[0].tolist(),
                "spans": [[span.start, span.end] for span in spans],
            }
        )
    boundaries = []
    while len(boundaries) < 80:
        positions, words = int(rng.integers(12, 60)), int(rng.integers(1, 6))
        cuts = sorted(int(cut) for cut in rng.choice(positions, 2 * words, replace=False))
        anchors = [(cuts[2 * word], cuts[2 * word + 1]) for word in range(words)]
        # rounded scores, so equal running maxima (ties) are common
        start_scores = np.round(rng.normal(-2.0, 1.5, positions), 1)
        end_scores = np.round(rng.normal(-2.0, 1.5, positions), 1)
        window, min_duration = int(rng.integers(1, 12)), int(rng.integers(1, 7))
        placed = _place_word_boundaries(
            start_scores, end_scores, anchors, window=window, penalty=0.05, min_duration=min_duration
        )
        boundaries.append(
            {
                "start_scores": start_scores.tolist(),
                "end_scores": end_scores.tolist(),
                "anchors": [list(anchor) for anchor in anchors],
                "window": window,
                "penalty": 0.05,
                "min_duration": min_duration,
                "placed": None if placed is None else [list(pair) for pair in placed],
            }
        )
    out.write_text(json.dumps({"seed": seed, "ctc": ctc, "boundaries": boundaries}, separators=(",", ":")) + "\n")
    log(f"wrote {out}: {sum(case['placed'] is None for case in boundaries)} infeasible placements")


def run_clip(model, processor, waveform: np.ndarray, language: str, mode: str, device: str, dither: bool) -> dict:
    """One processor pass (with or without dither), one encoder pass and one greedy decode."""
    import torch

    feature_extractor = processor.feature_extractor
    saved_dither = feature_extractor.dither
    feature_extractor.dither = saved_dither if dither else 0.0
    try:
        with torch.inference_mode():
            inputs = processor.apply_transcription_request(audio=waveform, language=language, transcript_mode=mode)
            chunk_index = inputs["audio_chunk_index"]
            if len(inputs["decoder_input_ids"]) != 1 or chunk_index != [(0, None)]:
                raise SystemExit(
                    f"expected one unchunked audio, got chunk index {chunk_index}: "
                    "keep clips shorter than max_audio_clip_s - overlap_chunk_second ("
                    f"{MAX_CLIP_SECONDS} s)"
                )

            features = inputs["input_features"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            decoder_input_ids = inputs["decoder_input_ids"].to(device)

            encoder_outputs = model.model.encoder(features, attention_mask=attention_mask)
            sequences = model.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
            )
    finally:
        feature_extractor.dither = saved_dither

    prompt_ids = decoder_input_ids[0].tolist()
    full_ids = sequences[0].tolist()
    return {
        "features": features[0].float().cpu().numpy(),
        "encoder_hidden": encoder_outputs.last_hidden_state[0].float().cpu().numpy(),
        "encoder_attention_mask": encoder_outputs.attention_mask[0].int().cpu().numpy()
        if encoder_outputs.attention_mask is not None
        else None,
        "prompt_ids": prompt_ids,
        "prompt_tokens": processor.tokenizer.convert_ids_to_tokens(prompt_ids),
        "prompt_text": processor.tokenizer.decode(prompt_ids),
        "generated_ids": full_ids[len(prompt_ids) :],
        "full_ids": full_ids,
        "text": processor.decode(sequences[0], skip_special_tokens=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="the HF snapshot directory (or a model id)")
    parser.add_argument("--out", type=Path, help="output directory (required with clips)")
    parser.add_argument(
        "--word-timestamps",
        type=Path,
        help="write the official word times of the snapshot's tests/samples.json clips to this JSON fixture",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing output directory")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "mps"),
        help="auto: MPS when its text matches CPU on the first clip, else CPU (default: auto)",
    )
    parser.add_argument("--language", default="en", help="language for clips without a :LANG suffix (default: en)")
    parser.add_argument("--mode", default="verbatim", choices=("verbatim", "clean"), help="transcript mode")
    parser.add_argument(
        "--golden",
        type=Path,
        help="optional golden fixture (token_ids + transcriptions, one row per clip, in clip order)",
    )
    parser.add_argument(
        "--alignment-cases",
        type=Path,
        help="write random torchaudio forced_align and word boundary placement cases to this JSON fixture",
    )
    parser.add_argument("clips", nargs="*", help="WAV path, or WAV path:LANG")
    args = parser.parse_args()
    if args.alignment_cases is not None:
        write_alignment_cases(args.alignment_cases, args.force)
        return
    if args.word_timestamps is not None:
        write_word_timestamps(args.model.expanduser(), args.word_timestamps, args.force)
        return
    if not args.clips or args.out is None:
        parser.error("pass --out and at least one clip, or --word-timestamps")

    import torch
    import transformers
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    model_dir = args.model.expanduser()
    args.out = args.out.expanduser()
    if args.golden is not None:
        args.golden = args.golden.expanduser()
    clips = [parse_clip(spec, args.language) for spec in args.clips]
    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"transformers {transformers.__version__} torch {torch.__version__} requested device {device}")

    load_started = time.time()
    processor = AutoProcessor.from_pretrained(model_dir)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    model.to(device)
    log(f"model loaded in {time.time() - load_started:.1f}s")

    device_check = None
    if args.device == "auto" and device == "mps":
        first_waveform, _ = read_wav(clips[0][0])
        log("device check: first clip on CPU fp32")
        cpu_run = run_clip(model.to("cpu"), processor, first_waveform, clips[0][1], args.mode, "cpu", dither=True)
        log("device check: first clip on MPS fp32")
        mps_run = run_clip(model.to("mps"), processor, first_waveform, clips[0][1], args.mode, "mps", dither=True)
        texts_equal = cpu_run["text"] == mps_run["text"]
        device_check = {
            "clip": str(clips[0][0]),
            "cpu_text": cpu_run["text"],
            "mps_text": mps_run["text"],
            "text_equal": texts_equal,
            "mps_max_abs_diff_encoder_hidden": float(
                np.abs(cpu_run["encoder_hidden"] - mps_run["encoder_hidden"]).max()
            ),
            "mps_max_abs_diff_features": float(
                np.abs(cpu_run["features"] - mps_run["features"]).max()
            ),
            "device_used": "mps" if texts_equal else "cpu",
        }
        device = device_check["device_used"]
        log(f"device check: text_equal={texts_equal} -> using {device}")

    args.out = prepare_output(args.out, args.force)
    model.to(device)

    # The fp32 front-end constants, so a port can compare its own instead of rebuilding them.
    frontend_dir = args.out / "frontend"
    frontend_dir.mkdir()
    np.save(frontend_dir / "mel_filters.npy", processor.feature_extractor.mel_filters.float().numpy())
    window = torch.hann_window(processor.feature_extractor.win_length, periodic=False)
    np.save(frontend_dir / "hann_window_400.npy", window.numpy())

    golden = None
    if args.golden is not None:
        golden = json.loads(args.golden.read_text())
        if len(golden["token_ids"]) > len(clips):
            raise SystemExit(f"{args.golden}: {len(golden['token_ids'])} rows for {len(clips)} clips")

    manifest_clips = []
    dither = processor.feature_extractor.dither
    for index, (wav_path, language) in enumerate(clips, start=1):
        waveform, original_rate = read_wav(wav_path)
        started = time.time()
        official = run_clip(model, processor, waveform, language, args.mode, device, dither=True)
        # torch's dither is seeded from the sample count and cannot be repeated outside torch, so the
        # same pipeline without it is what a port reproduces; keep both when they differ.
        portable = (
            run_clip(model, processor, waveform, language, args.mode, device, dither=False)
            if dither > 0
            else official
        )
        elapsed = time.time() - started

        clip_dir = args.out / f"{index:02d}-{wav_path.stem}"
        clip_dir.mkdir()
        np.save(clip_dir / "features.npy", official["features"])
        np.save(clip_dir / "encoder_hidden.npy", official["encoder_hidden"])
        np.save(clip_dir / "features_nodither.npy", portable["features"])
        np.save(clip_dir / "encoder_hidden_nodither.npy", portable["encoder_hidden"])
        for suffix, result in (("", official), ("_nodither", portable)):
            (clip_dir / f"token_ids{suffix}.json").write_text(
                json.dumps(
                    {
                        "prompt_ids": result["prompt_ids"],
                        "prompt_tokens": result["prompt_tokens"],
                        "generated_ids": result["generated_ids"],
                        "full_ids": result["full_ids"],
                        "text": result["text"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            (clip_dir / f"text{suffix}.txt").write_text(result["text"] + "\n")

        entry = {
            "index": index,
            "wav": str(wav_path),
            "wav_sha256": sha256_file(wav_path),
            "samples": int(waveform.shape[0]),
            "resampled_from_hz": original_rate,
            "duration_s": round(waveform.shape[0] / 16000, 4),
            "language": language,
            "transcript_mode": args.mode,
            "prompt_ids": official["prompt_ids"],
            "prompt_tokens": official["prompt_tokens"],
            "prompt_text": official["prompt_text"],
            "feature_shape": list(official["features"].shape),
            "encoder_hidden_shape": list(official["encoder_hidden"].shape),
            "encoder_attention_mask": None
            if official["encoder_attention_mask"] is None
            else int(official["encoder_attention_mask"].sum()),
            "generated_ids": official["generated_ids"],
            "full_ids": official["full_ids"],
            "text": official["text"],
            "nodither": {
                "feature_shape": list(portable["features"].shape),
                "encoder_hidden_shape": list(portable["encoder_hidden"].shape),
                "generated_ids": portable["generated_ids"],
                "text": portable["text"],
                "text_equal": portable["text"] == official["text"],
                "features_max_abs_diff": float(np.abs(official["features"] - portable["features"]).max())
                if dither > 0
                else 0.0,
                "encoder_hidden_max_abs_diff": float(
                    np.abs(official["encoder_hidden"] - portable["encoder_hidden"]).max()
                )
                if dither > 0
                else 0.0,
            },
            "decode_seconds": round(elapsed, 2),
        }
        if golden is not None and index <= len(golden["token_ids"]):
            expected_ids = golden["token_ids"][index - 1]
            expected_text = golden["transcriptions"][index - 1]
            entry["golden"] = {
                "path": str(args.golden),
                "token_ids_match": official["full_ids"] == expected_ids,
                "text_match": official["text"] == expected_text,
                "expected_text": expected_text,
            }
        manifest_clips.append(entry)
        log(
            f"[{index}] {wav_path.name} {entry['duration_s']:.2f}s lang={language} "
            f"features={tuple(official['features'].shape)} encoder={tuple(official['encoder_hidden'].shape)} "
            f"tokens={len(official['generated_ids'])} nodither_text_equal={entry['nodither']['text_equal']} "
            f"{elapsed:.1f}s\n    {official['text']}"
        )

    manifest = {
        "model": str(model_dir),
        "source": repo_id(model_dir),
        "source_sha": snapshot_sha(model_dir),
        "script": "scripts/cohere_transcribe_reference.py",
        "device": device,
        "dtype": "float32",
        "attn_implementation": "eager",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "decoding": {
            "greedy": True,
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_length": model.generation_config.max_length,
            "decoder_start_token_id": model.generation_config.decoder_start_token_id,
            "eos_token_id": model.generation_config.eos_token_id,
            "pad_token_id": model.generation_config.pad_token_id,
        },
        "feature_extractor": {
            "sampling_rate": processor.feature_extractor.sampling_rate,
            "feature_size": processor.feature_extractor.feature_size,
            "n_fft": processor.feature_extractor.n_fft,
            "hop_length": processor.feature_extractor.hop_length,
            "win_length": processor.feature_extractor.win_length,
            "preemphasis": processor.feature_extractor.preemphasis,
            "dither": processor.feature_extractor.dither,
            "max_audio_clip_s": processor.feature_extractor.max_audio_clip_s,
            "overlap_chunk_second": processor.feature_extractor.overlap_chunk_second,
        },
        "frontend": {
            "mel_filters_npy": "frontend/mel_filters.npy",
            "mel_filters_shape": list(processor.feature_extractor.mel_filters.shape),
            "mel_filters_use": "mel_filters @ power_spectrum, then log(x + 2**-24)",
            "hann_window_npy": "frontend/hann_window_400.npy",
            "hann_window_shape": [processor.feature_extractor.win_length],
        },
        "device_check": device_check,
        "reference_variants": {
            "official": (
                "features.npy, encoder_hidden.npy, token_ids.json, text.txt: the processor with its dither, "
                "which torch seeds from each clip's sample count (dither 1e-5)"
            ),
            "portable": (
                "features_nodither.npy, encoder_hidden_nodither.npy, token_ids_nodither.json, text_nodither.txt: "
                "the same pipeline with dither off, which a port that cannot repeat torch's RNG should match"
            ),
        },
        "clips": manifest_clips,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    log(f"wrote {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
