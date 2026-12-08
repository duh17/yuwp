#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# dependencies = ["numpy", "soundfile", "torch", "transformers>=4.57", "tokenizers"]
# ///
"""Reference voter: CTC forced alignment with a Hugging Face CTC model.

    hf_ctc.py --clips clips.jsonl --out votes.json --model facebook/wav2vec2-base-960h

wav2vec2 models align characters (English) or longest-match vocabulary pieces
(Japanese); Parakeet CTC aligns its SentencePiece tokens. Frames are 20 ms for
wav2vec2 and 80 ms for Parakeet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctc_common import (
    ctc_align,
    greedy_tokens,
    log,
    read_clips,
    unit_times,
    write_votes,
)

SAMPLE_RATE = 16000
PAD_SECONDS = 0.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--voter", required=True)
    args = parser.parse_args()

    torch.set_num_threads(8)
    from transformers import AutoConfig, AutoModelForCTC, AutoProcessor

    pinned = {"revision": args.revision}
    config = AutoConfig.from_pretrained(args.model, **pinned)
    parakeet = config.model_type == "parakeet_ctc"
    processor = AutoProcessor.from_pretrained(args.model, **pinned)
    model = AutoModelForCTC.from_pretrained(args.model, dtype=torch.float32, **pinned).eval()
    tokenizer = processor.tokenizer
    blank = int(config.pad_token_id)
    seconds_per_frame = (1280 if parakeet else 320) / SAMPLE_RATE
    vocab = tokenizer.get_vocab()
    clips = read_clips(args.clips)
    out: dict[str, list[list[float | None]]] = {}
    for number, clip in enumerate(clips, 1):
        units = [u["text"] for u in clip["units"]]
        audio, rate = soundfile.read(clip["audio"], dtype="float32")
        assert rate == SAMPLE_RATE
        offset = 0.0
        if parakeet:
            text = " ".join(units)
            encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(encoding["input_ids"])
            # Offsets in the space-joined text -> offsets in the concatenated unit string.
            squash, position = [], 0
            for char in text:
                squash.append(position)
                position += char != " "
            squash.append(position)
            chars = [(squash[a], squash[b]) for a, b in encoding["offset_mapping"]]
            features = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.inference_mode():
                logits = model(**features).logits[0]
        else:
            if config.vocab_size > 100:  # Japanese wav2vec2: vocabulary pieces
                ids, chars = greedy_tokens("".join(units), {k: v for k, v in vocab.items() if k != tokenizer.pad_token})
            else:  # English wav2vec2: characters with "|" between words
                ids, chars, position = [], [], 0
                for index, unit in enumerate(units):
                    if index:
                        ids.append(vocab["|"])
                        chars.append((position, position))
                    for char in unit.upper():
                        if char in vocab:
                            ids.append(vocab[char])
                            chars.append((position, position + 1))
                        position += 1
            padded = np.pad(audio, int(PAD_SECONDS * SAMPLE_RATE))
            offset = PAD_SECONDS
            inputs = processor.feature_extractor(padded, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.inference_mode():
                logits = model(inputs.input_values).logits[0]
        log_probs = torch.log_softmax(logits.float(), dim=-1).numpy()
        spans = ctc_align(log_probs, ids, blank)
        if spans is not None:
            # Word delimiters ("|", a bare "▁") carry no characters: drop them before timing units.
            pairs = [(c, s) for c, s, i in zip(chars, spans, ids) if c[1] > c[0]]
            chars, spans = [c for c, _ in pairs], [s for _, s in pairs]
        out[clip["clip"]] = unit_times(units, chars, spans, seconds_per_frame, offset)
        if number % 20 == 0:
            log(f"[{args.voter}] {number}/{len(clips)}")
    write_votes(args.out, args.voter, args.model, "ctc", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
