"""CTC forced alignment shared by the CTC reference voters (numpy only).

Viterbi over the blank-interleaved target sequence, as torchaudio's
`forced_align` and NeMo Forced Aligner do: a token starts at the first frame the
best path spends on it and ends one frame after its last frame.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def ctc_align(log_probs: np.ndarray, targets: list[int], blank: int) -> list[tuple[int, int]] | None:
    """(first frame, last frame + 1) per target token, or None when the audio is too short for the targets."""
    frames = log_probs.shape[0]
    if not targets:
        return []
    ext = np.full(2 * len(targets) + 1, blank, dtype=np.int64)
    ext[1::2] = targets
    states = len(ext)
    skip = np.zeros(states, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    score = np.full(states, -np.inf)
    score[0] = log_probs[0, blank]
    score[1] = log_probs[0, ext[1]]
    back = np.zeros((frames, states), dtype=np.int8)
    for t in range(1, frames):
        stay = score
        one = np.concatenate(([-np.inf], score[:-1]))
        two = np.where(skip, np.concatenate(([-np.inf, -np.inf], score[:-2])), -np.inf)
        stacked = np.stack([stay, one, two])
        choice = np.argmax(stacked, axis=0)
        score = stacked[choice, np.arange(states)] + log_probs[t, ext]
        back[t] = choice
    end_state = states - 1 if score[states - 1] >= score[states - 2] else states - 2
    if not np.isfinite(score[end_state]):
        return None
    path = np.empty(frames, dtype=np.int64)
    state = end_state
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    spans: list[list[int]] = [[-1, -1] for _ in targets]
    for t, state in enumerate(path):
        if state % 2 == 1:
            token = state // 2
            if spans[token][0] < 0:
                spans[token][0] = t
            spans[token][1] = t + 1
    return [(a, b) for a, b in spans]


def unit_times(units: list[str], token_chars: list[tuple[int, int]], spans: list[tuple[int, int]] | None,
               seconds_per_frame: float, offset: float = 0.0) -> list[list[float | None]]:
    """Per unit [start, end]: a unit edge is timed only where a token edge falls on it."""
    edges: list[tuple[int, int]] = []
    position = 0
    for unit in units:
        edges.append((position, position + len(unit)))
        position += len(unit)
    starts: dict[int, float] = {}
    ends: dict[int, float] = {}
    if spans is not None:
        for (char_start, char_end), (first, last) in zip(token_chars, spans):
            starts.setdefault(char_start, max(0.0, first * seconds_per_frame - offset))
            ends[char_end] = max(0.0, last * seconds_per_frame - offset)
    return [[starts.get(a), ends.get(b)] for a, b in edges]


def greedy_tokens(text: str, vocab: dict[str, int], max_len: int = 12) -> tuple[list[int], list[tuple[int, int]]]:
    """Longest-match tokenization of a normalized string against a CTC vocabulary, with character ranges.

    A character outside the vocabulary gets no token, so the unit edges next to it stay untimed.
    """
    ids: list[int] = []
    chars: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        for length in range(min(max_len, len(text) - index), 0, -1):
            piece = text[index:index + length]
            if piece in vocab:
                ids.append(vocab[piece])
                chars.append((index, index + length))
                index += length
                break
        else:
            index += 1
    return ids, chars


def read_clips(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_votes(path: Path, voter: str, model: str, family: str, clips: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"voter": voter, "model": model, "family": family, "clips": clips}) + "\n")


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
