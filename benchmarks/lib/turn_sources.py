"""`turn sources`: materialize labeled source clips for the turn eval.

human: English human speech (liva_1, midcentury_1, human_5,
human_convcollector_1) and Chinese (chirp3_1 zho, the only zho in the set) from
pipecat-ai/smart-turn-data-v3.2-test, complete and incomplete clips.

synth: coding-agent instructions (fixtures/semantic-turn/instructions.json)
spoken by Qwen3-TTS VoiceDesign voices through `yuwp-tts`, each take aligned
with the Qwen3 ForcedAligner (`align-test`) to find the filler, so build-set
can cut the take after it.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .turn_common import (
    FIXTURES,
    SILERO_FRAME,
    VAD_RATE,
    WIRE_RATE,
    SileroFrames,
    eval_root,
    noise_floor_db,
    read_jsonl,
    read_wav,
    resample,
    silero_model_path,
    voiced_bounds,
    write_wav,
)

HF_REPO = "pipecat-ai/smart-turn-data-v3.2-test"
HF_REVISION = "dfc179241fee65b0efe81ca37786f41ce26f38ec"

# (dataset, language) -> clips per class (complete / incomplete)
HUMAN_QUOTA = {
    ("liva_1", "eng"): 110,
    ("midcentury_1", "eng"): 70,
    ("human_5", "eng"): 60,
    ("human_convcollector_1", "eng"): 30,
    ("chirp3_1", "zho"): 130,
}

MAX_CLIP_S = 12.0
MIN_VOICED_S = 0.8
MAX_VOICED_S = 8.0
MAX_FLOOR_DB = -45.0


def labeled_clip(audio: np.ndarray, rate: int, silero: SileroFrames) -> dict | None:
    audio16 = resample(audio, rate, VAD_RATE)
    probs = silero.probabilities(audio16)
    bounds = voiced_bounds(audio16, VAD_RATE, probs, SILERO_FRAME)
    if bounds is None:
        return None
    start, end = bounds
    return {
        "voiced_start": start,
        "voiced_end": end,
        "floor_db": round(noise_floor_db(audio16, VAD_RATE), 1),
        "silero_max": round(float(probs.max()) if len(probs) else 0.0, 3),
    }


def build_human(root: Path, seed: int) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf

    data_dir = root / "hf" / "smart-turn-data-v3.2-test" / "data"
    shards = sorted(data_dir.glob("train-*.parquet"))
    if not shards:
        print(
            f"Missing {data_dir}. Download first:\n  uvx --from huggingface_hub hf download {HF_REPO} "
            f"--repo-type dataset --revision {HF_REVISION} --local-dir {data_dir.parent}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    out_dir = root / "sources" / "human"
    index_path = out_dir / "index.jsonl"
    if index_path.exists():
        print(f"{index_path} exists; delete it to rebuild human sources.")
        return

    rows = []
    for shard_index, shard in enumerate(shards):
        meta = pq.read_table(shard, columns=["id", "language", "endpoint_bool", "dataset"]).to_pylist()
        for row_index, row in enumerate(meta):
            if (row["dataset"], row["language"]) in HUMAN_QUOTA:
                rows.append((shard_index, row_index, row))
    rng = random.Random(seed)
    rng.shuffle(rows)

    silero = SileroFrames(silero_model_path(root))
    wanted = {(ds, lang, complete): quota for (ds, lang), quota in HUMAN_QUOTA.items() for complete in (True, False)}
    # Candidates in shuffled order, oversampled 4x; audio is read shard by shard.
    candidates: list[tuple[int, int, dict]] = []
    per_key: Counter = Counter()
    for shard_index, row_index, row in rows:
        key = (row["dataset"], row["language"], bool(row["endpoint_bool"]))
        if per_key[key] < 4 * wanted[key]:
            per_key[key] += 1
            candidates.append((shard_index, row_index, row))
    blobs: dict[tuple[int, int], bytes] = {}
    for shard_index in sorted({c[0] for c in candidates}):
        column = pq.read_table(shards[shard_index], columns=["audio"]).column("audio")
        for _, row_index, _ in (c for c in candidates if c[0] == shard_index):
            blobs[(shard_index, row_index)] = column[row_index].as_py()["bytes"]

    taken: Counter = Counter()
    rejected: Counter = Counter()
    records = []
    for shard_index, row_index, row in candidates:
        key = (row["dataset"], row["language"], bool(row["endpoint_bool"]))
        if taken[key] >= wanted[key]:
            continue
        audio, rate = sf.read(io.BytesIO(blobs[(shard_index, row_index)]), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration = len(audio) / rate
        if duration > MAX_CLIP_S:
            rejected["too_long"] += 1
            continue
        label = labeled_clip(audio, rate, silero)
        if label is None:
            rejected["no_voice"] += 1
            continue
        voiced_s = (label["voiced_end"] - label["voiced_start"]) / VAD_RATE
        if not (MIN_VOICED_S <= voiced_s <= MAX_VOICED_S):
            rejected["voiced_len"] += 1
            continue
        if label["floor_db"] > MAX_FLOOR_DB:
            rejected["noisy_floor"] += 1
            continue
        audio16 = resample(audio, rate, VAD_RATE)
        clip_id = f"{row['dataset']}-{row['id'][:8]}"
        write_wav(out_dir / f"{clip_id}.wav", audio16, VAD_RATE)
        records.append({
            "clip_id": clip_id,
            "hf_id": row["id"],
            "dataset": row["dataset"],
            "language": row["language"],
            "complete": bool(row["endpoint_bool"]),
            "rate": VAD_RATE,
            "samples": len(audio16),
            **label,
        })
        taken[key] += 1
        if all(taken[k] >= v for k, v in wanted.items()):
            break
        if len(records) % 50 == 0:
            print(f"  {len(records)} clips", flush=True)

    with index_path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"human clips: {dict(taken)}; rejected: {dict(rejected)} -> {index_path}")


# ----------------------------------------------------------------------------
# Synthetic coding-agent takes


def take_text(item: dict) -> str:
    if item["lang"] == "Chinese":
        sep_before = "" if item["before"].endswith(("，", "。")) else "，"
        return f"{item['before']}{sep_before}{item['filler']}，{item['after']}"
    return f"{item['before']}, {item['filler']}, {item['after']}"


ALIGN_LINE = re.compile(r"^\s*([0-9.]+)\s*→\s*([0-9.]+)\s+(.*)$")


def align_take(align_bin: Path, aligner_model: Path, audio24k: np.ndarray, text: str) -> list[dict]:
    audio16 = resample(audio24k, WIRE_RATE, VAD_RATE)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "take.wav"
        write_wav(wav, audio16, VAD_RATE)  # align-test reads a 44-byte-header PCM16 WAV
        result = subprocess.run(
            [str(align_bin), str(aligner_model), str(wav), text],
            capture_output=True, text=True, check=True,
        )
    words = []
    for line in result.stdout.splitlines():
        match = ALIGN_LINE.match(line)
        if match:
            words.append({"start": float(match[1]), "end": float(match[2]), "text": match[3].strip()})
    return words


def normalize_token(token: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", token.lower())


def filler_span(words: list[dict], item: dict) -> tuple[int, int] | None:
    """Indices [first, last] of the filler's aligned tokens (the first match after `before`)."""
    filler = normalize_token(item["filler"])
    tokens = [normalize_token(w["text"]) for w in words]
    before_tokens = len([t for t in (normalize_token(x) for x in re.split(r"\s+", item["before"])) if t])
    # Chinese aligns per character; English per word. Search the whole take for
    # the filler sequence and take the occurrence nearest the expected position.
    candidates = []
    for start in range(len(tokens)):
        joined = ""
        for end in range(start, min(len(tokens), start + 4)):
            joined += tokens[end]
            if joined == filler:
                candidates.append((start, end))
                break
            if not filler.startswith(joined):
                break
    if not candidates:
        return None
    expected = before_tokens if item["lang"] == "English" else len(normalize_token(item["before"]))
    return min(candidates, key=lambda span: abs(span[0] - expected))


def split_point(audio24k: np.ndarray, filler_end_s: float, next_start_s: float) -> dict:
    """Cut between the filler and the next word at the quietest 20 ms window.

    Returns the cut sample and the voiced end/start on each side (24 kHz).
    """
    rate = WIRE_RATE
    lo = int(max(0.0, filler_end_s - 0.08) * rate)
    hi = int(min(len(audio24k) / rate, next_start_s + 0.08) * rate)
    window = rate // 50
    if hi - lo < window:
        cut = int((filler_end_s + next_start_s) / 2 * rate)
    else:
        energy = np.convolve(audio24k[lo:hi].astype(np.float64) ** 2, np.ones(window), mode="valid")
        cut = lo + int(np.argmin(energy)) + window // 2
    level_win = rate // 100
    levels = 20 * np.log10(
        np.sqrt(np.convolve(audio24k.astype(np.float64) ** 2, np.ones(level_win) / level_win, mode="same")) + 1e-9
    )
    peak = float(np.percentile(levels, 99))
    threshold = peak - 35.0
    left = np.flatnonzero(levels[:cut] > threshold)
    right = np.flatnonzero(levels[cut:] > threshold)
    seg1_end = int(left[-1]) if len(left) else cut - 1
    seg2_start = cut + int(right[0]) if len(right) else cut
    return {"cut": cut, "seg1_voiced_end": seg1_end, "seg2_voiced_start": seg2_start}


MIN_FILLER_S = 0.12  # an aligned filler shorter than this means the TTS skipped it
MAX_ATTEMPTS = 3


def filler_spoken(record: dict) -> bool:
    return record.get("filler_spoken", record["filler_aligned"][1] - record["filler_aligned"][0] >= MIN_FILLER_S)


def synth_done(record: dict) -> bool:
    return filler_spoken(record) or record.get("attempts", 1) >= MAX_ATTEMPTS


def synth_take(args: argparse.Namespace, item: dict, voice_id: str, description: str, wav: Path,
               silero: SileroFrames) -> dict | None:
    """Generate one take into `wav` and label it; None when the filler cannot be aligned."""
    text = take_text(item)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.wav"
        subprocess.run(
            [str(args.tts_bin), "--model", str(args.tts_model), "--voice", description,
             "--language", item["lang"], "--text", text, "--out", str(raw)],
            check=True, capture_output=True,
        )
        audio, rate = read_wav(raw)
    write_wav(wav, resample(audio, rate, WIRE_RATE), WIRE_RATE)
    audio, _ = read_wav(wav)
    words = align_take(args.align_bin, args.aligner_model, audio, text)
    span = filler_span(words, item)
    if span is None or span[1] + 1 >= len(words):
        return None
    filler_start = words[span[0]]["start"]
    filler_end = words[span[1]]["end"]
    next_start = words[span[1] + 1]["start"]
    split = split_point(audio, filler_end, next_start)
    audio16 = resample(audio, WIRE_RATE, VAD_RATE)
    probs = silero.probabilities(audio16)
    bounds16 = voiced_bounds(audio16, VAD_RATE, probs, SILERO_FRAME)
    if bounds16 is None:
        return None
    return {
        "take_id": wav.stem,
        "instruction_id": item["id"],
        "voice": voice_id,
        "lang": item["lang"],
        "text": text,
        "seg1_text": f"{item['before']} {item['filler']}",
        "seg2_text": item["after"],
        "rate": WIRE_RATE,
        "samples": len(audio),
        "voiced_start": int(bounds16[0] * 3 // 2),
        "voiced_end": int(bounds16[1] * 3 // 2),
        "filler_aligned": [filler_start, filler_end],
        "filler_spoken": filler_end - filler_start >= MIN_FILLER_S,
        "next_word_aligned": [next_start, words[span[1] + 1]["end"], words[span[1] + 1]["text"]],
        "natural_gap_s": round((split["seg2_voiced_start"] - split["seg1_voiced_end"]) / WIRE_RATE, 3),
        **split,
        "floor_db": round(noise_floor_db(audio, WIRE_RATE), 1),
    }


def build_synth(root: Path, args: argparse.Namespace) -> None:
    """One take per instruction x voice.

    The TTS sometimes drops the filler (the aligner then gives it ~0 s); such
    takes are regenerated up to MAX_ATTEMPTS times and kept with
    `filler_spoken: false` if it never appears. The index is append-only; the
    last record per take wins.
    """
    spec = json.loads((FIXTURES / "instructions.json").read_text())
    out_dir = root / "sources" / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.jsonl"
    done = {r["take_id"]: r for r in read_jsonl(index_path)}
    silero = SileroFrames(silero_model_path(root))
    voices = spec["voices"]
    items = spec["instructions"][: args.limit] if args.limit else spec["instructions"]
    failures = 0
    for item in items:
        for voice_id, description in voices.items():
            take_id = f"{item['id']}-{voice_id}"
            previous = done.get(take_id)
            if previous and synth_done(previous):
                continue
            attempts = previous.get("attempts", 1) if previous else 0
            record = None
            while attempts < MAX_ATTEMPTS:
                attempts += 1
                record = synth_take(args, item, voice_id, description, out_dir / f"{take_id}.wav", silero)
                if record and record["filler_spoken"]:
                    break
            if record is None:
                print(f"  {take_id}: filler not aligned; skipped", file=sys.stderr)
                failures += 1
                continue
            record["attempts"] = attempts
            with index_path.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[take_id] = record
            print(f"  {take_id}: attempts {attempts} filler {record['filler_spoken']} "
                  f"gap {record['natural_gap_s']:.2f}s cut {record['cut'] / WIRE_RATE:.2f}s", flush=True)
    spoken = sum(1 for r in done.values() if filler_spoken(r))
    print(f"synth takes: {len(done)}, filler spoken in {spoken} ({failures} failed) -> {index_path}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py turn sources", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["human", "synth", "personal"],
                        help="personal: your private dictation recordings, eval-only (see lib/turn_personal.py)")
    parser.add_argument("--eval-root")
    parser.add_argument("--seed", type=int, default=20260)
    parser.add_argument("--tts-bin", type=Path, default=Path(".build/out/Products/Release/yuwp-tts"))
    parser.add_argument("--tts-model", type=Path, help="Qwen3-TTS-12Hz-1.7B-VoiceDesign snapshot dir")
    parser.add_argument("--align-bin", type=Path, default=Path(".build/out/Products/Release/align-test"))
    parser.add_argument("--aligner-model", type=Path, help="Qwen3-ForcedAligner model dir")
    parser.add_argument("--limit", type=int, help="first N instructions (synth) or recordings (personal) only")
    parser.add_argument("--check-asr", metavar="URL", help="personal: second-rule label check against a scratch yuwp-asr")
    parser.add_argument("--check-limit", type=int, default=300)
    args = parser.parse_args()
    root = eval_root(args.eval_root)
    if args.kind == "human":
        build_human(root, args.seed)
    elif args.kind == "personal":
        from .turn_personal import main as personal_main

        if not args.check_asr and not args.aligner_model:
            parser.error("personal needs --aligner-model")
        personal_main(args, root)
    else:
        if not args.tts_model or not args.aligner_model:
            parser.error("synth needs --tts-model and --aligner-model")
        build_synth(root, args)
    return 0
