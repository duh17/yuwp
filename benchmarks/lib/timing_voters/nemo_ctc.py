#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# dependencies = ["numpy", "soundfile", "torch", "nemo_toolkit[asr]", "huggingface_hub"]
# ///
"""Reference voter: CTC forced alignment with the CTC head of a NeMo hybrid TDT/CTC model.

    nemo_ctc.py --clips clips.jsonl --out votes.json --model nvidia/parakeet-tdt_ctc-0.6b-ja --revision <sha>

Same Viterbi as NeMo Forced Aligner over the model's SentencePiece tokens;
FastConformer frames are 80 ms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctc_common import ctc_align, log, read_clips, unit_times, write_votes

SAMPLE_RATE = 16000
SECONDS_PER_FRAME = 0.08


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--voter", required=True)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import ASRModel

    checkpoint = hf_hub_download(args.model, f"{args.model.split('/')[-1]}.nemo", revision=args.revision)
    model = ASRModel.restore_from(checkpoint, map_location="cpu").eval()
    tokenizer = model.tokenizer
    blank = len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else tokenizer.vocab_size
    out: dict[str, list[list[float | None]]] = {}
    clips = read_clips(args.clips)
    for number, clip in enumerate(clips, 1):
        units = [u["text"] for u in clip["units"]]
        text = "".join(units)
        ids = tokenizer.text_to_ids(text)
        pieces = tokenizer.ids_to_tokens(ids)
        chars, position = [], 0
        for piece in pieces:
            length = len(piece.replace("▁", ""))
            chars.append((position, position + length))
            position += length
        if position != len(text):
            log(f"[{args.voter}] {clip['clip']}: tokenizer pieces do not spell the text; skipped")
            out[clip["clip"]] = [[None, None] for _ in units]
            continue
        audio, rate = soundfile.read(clip["audio"], dtype="float32")
        assert rate == SAMPLE_RATE
        signal = torch.from_numpy(audio)[None]
        length = torch.tensor([signal.shape[1]])
        with torch.inference_mode():
            features, feature_length = model.preprocessor(input_signal=signal, length=length)
            encoded, encoded_length = model.encoder(audio_signal=features, length=feature_length)
            log_probs = model.ctc_decoder(encoder_output=encoded)[0, : int(encoded_length[0])]
        log_probs = torch.log_softmax(log_probs.float(), dim=-1).numpy()
        assert log_probs.shape[1] == blank + 1, (log_probs.shape, blank)
        spans = ctc_align(log_probs, list(ids), blank)
        if spans is not None:
            pairs = [(c, s) for c, s in zip(chars, spans) if c[1] > c[0]]
            chars_kept, spans = [c for c, _ in pairs], [s for _, s in pairs]
        else:
            chars_kept = chars
        out[clip["clip"]] = unit_times(units, chars_kept, spans, SECONDS_PER_FRAME)
        if number % 20 == 0:
            log(f"[{args.voter}] {number}/{len(clips)}")
    write_votes(args.out, args.voter, args.model, "ctc", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
