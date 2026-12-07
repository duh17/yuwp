#!/usr/bin/env -S uv run --python 3.11 --script
# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy",
#   "soundfile",
# ]
# ///
"""Batch-ASR quality and cost benchmark: Cohere Transcribe 2 against the current model.

Every clip runs through the real CLI in its own process, the way dictation's final pass
does:

    yuwp-asr transcribe <clip.wav> --model <model-dir> --format json --language <code>

so each measurement includes process start and model load, and the JSON the CLI prints
carries the model's own `processingTime` (inference only, load excluded).

Corpora
  librispeech  a TSV of `<flac-or-wav path><TAB><reference transcript>`. The English set
               used in the README is 50 LibriSpeech test-clean clips, 38 speakers, one
               deterministic every-52nd pick of the 2620-clip corpus. Every word of the
               reference is upper-case with no punctuation, as LibriSpeech publishes it.
  samples      `tests/samples.json` from the Cohere Transcribe 2 snapshot: 28 FLEURS test
               clips, two per language across the checkpoint's 14 languages, each with its
               published `reference` transcript. Every clip runs with its own language.

Scoring (one normalizer for every model and every clip, see `normalize`)
  Upper-case (NFKC first), drop apostrophes, turn every other Unicode punctuation mark into
  a space, collapse whitespace. Reference and hypothesis both go through it. Text with
  CJK or kana in the reference is scored per character (those scripts have no word spaces);
  everything else is scored per whitespace-separated word. WER is edit distance over the
  reference tokens; the corpus figure is total errors / total reference tokens, not a mean
  of per-clip rates. `zh`/`ja` figures are therefore character error rates, as the README's
  other Chinese and Japanese tables are.

Numbers reported per clip and in aggregate
  wer                 edit distance / reference tokens
  rtf                 audio seconds / wall seconds (the literal audio-over-wall ratio,
                      lower than the warm figure because it carries process start + load)
  warm_rtf            audio seconds / the CLI's `processingTime`: the model pass alone
  rss_peak_bytes      `maximum resident set size` from /usr/bin/time -l
  footprint_peak_bytes `peak memory footprint` from /usr/bin/time -l, which also counts the
                      GPU buffers MLX allocates
  load_overhead_s     wall - processingTime: process start, model load and audio decode

Copy the output somewhere before the scratch dir goes away:

  scripts/cohere_asr_bench.py --model <dir> --label cohere --corpus librispeech \\
      --tsv /path/to/librispeech50.tsv --language en \\
      --json /tmp/cohere-librispeech.json --markdown /tmp/cohere-librispeech.md
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIN = REPO / ".build/out/Products/Release/yuwp-asr"
SR = 16_000
TIME_BIN = "/usr/bin/time"


@dataclass
class Clip:
    clip_id: str
    audio: Path
    reference: str
    language: str


@dataclass
class Run:
    clip: Clip
    hypothesis: str = ""
    error: str | None = None
    wall_s: float = 0.0
    processing_s: float = 0.0
    audio_s: float = 0.0
    rss_peak: int = 0
    footprint_peak: int = 0
    errors: int = 0
    ref_tokens: int = 0
    unit: str = "word"

    @property
    def wer(self) -> float:
        if self.ref_tokens == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.ref_tokens

    @property
    def rtf(self) -> float:
        return self.audio_s / self.wall_s if self.wall_s > 0 else 0.0

    @property
    def warm_rtf(self) -> float:
        return self.audio_s / self.processing_s if self.processing_s > 0 else 0.0

    @property
    def load_overhead_s(self) -> float:
        return max(self.wall_s - self.processing_s, 0.0)


# MARK: - Corpora


def load_librispeech(tsv: Path, limit: int | None) -> list[Clip]:
    clips: list[Clip] = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        path, _, reference = line.partition("\t")
        audio = Path(path)
        if not audio.is_file():
            raise SystemExit(f"missing audio file: {audio}")
        clips.append(Clip(clip_id=audio.stem, audio=audio, reference=reference.strip(), language="en"))
    if limit is not None:
        clips = clips[:limit]
    if not clips:
        raise SystemExit(f"no clips in {tsv}")
    return clips


def load_samples(samples_json: Path, limit: int | None, language: str | None) -> list[Clip]:
    payload = json.loads(samples_json.read_text(encoding="utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    clips: list[Clip] = []
    for sample in samples:
        audio = samples_json.parent / sample["audio"]
        if not audio.is_file():
            raise SystemExit(f"missing audio file: {audio}")
        clips.append(
            Clip(
                clip_id=sample["sample_id"],
                audio=audio,
                reference=sample["reference"],
                language=language or sample["language"],
            )
        )
    if limit is not None:
        clips = clips[:limit]
    if not clips:
        raise SystemExit(f"no samples in {samples_json}")
    return clips


# MARK: - Audio


def write_wav16k(src: Path, dst: Path) -> float:
    """Write a 16 kHz mono PCM-16 copy of `src`; return its duration in seconds."""
    audio, rate = sf.read(str(src), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != SR:
        # Both corpora are already 16 kHz; this keeps an unexpected file usable.
        count = int(round(len(mono) * SR / rate))
        mono = np.interp(
            np.linspace(0.0, len(mono) - 1.0, count, dtype=np.float64),
            np.arange(len(mono), dtype=np.float64),
            mono.astype(np.float64),
        ).astype(np.float32)
    sf.write(str(dst), mono, SR, subtype="PCM_16")
    return len(mono) / SR


# MARK: - Scoring


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper()
    out: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if char in "'’":
            continue
        if category.startswith("P"):
            out.append(" ")
            continue
        out.append(char)
    return " ".join("".join(out).split())


def has_cjk(text: str) -> bool:
    for char in text:
        code = ord(char)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3040 <= code <= 0x30FF
            or 0x31F0 <= code <= 0x31FF
            or 0xF900 <= code <= 0xFAFF
        ):
            return True
    return False


def tokens(text: str, unit: str) -> list[str]:
    if unit == "char":
        return [char for char in text if not char.isspace()]
    return text.split()


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    if not reference:
        return len(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp in enumerate(hypothesis, start=1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref != hyp),
            )
        previous = current
    return previous[-1]


def score(run: Run) -> None:
    unit = "char" if has_cjk(normalize(run.clip.reference)) else "word"
    reference = tokens(normalize(run.clip.reference), unit)
    hypothesis = tokens(normalize(run.hypothesis), unit)
    run.unit = unit
    run.ref_tokens = len(reference)
    run.errors = edit_distance(reference, hypothesis)


# MARK: - Running


def parse_time_output(text: str) -> tuple[int, int]:
    rss = time_field(text, "maximum resident set size")
    footprint = time_field(text, "peak memory footprint")
    return rss, footprint


def time_field(text: str, label: str) -> int:
    for line in text.splitlines():
        if line.strip().endswith(label):
            value = line.strip()[: -len(label)].strip()
            if value.isdigit():
                return int(value)
    return 0


TIME_LABELS = (
    "maximum resident set size",
    "peak memory footprint",
    "average shared memory size",
    "average unshared data size",
    "average unshared stack size",
    "page reclaims",
    "page faults",
    "swaps",
    "block input operations",
    "block output operations",
    "messages sent",
    "messages received",
    "signals received",
    "voluntary context switches",
    "involuntary context switches",
    "instructions retired",
    "cycles elapsed",
)


def error_line(stderr: str) -> str:
    """The CLI's own failure line, without /usr/bin/time's trailer."""
    lines = [line for line in stderr.splitlines() if line.strip()]
    lines = [line for line in lines if not line.strip().endswith(TIME_LABELS) and " real " not in line]
    for line in reversed(lines):
        if "error" in line.lower():
            return line.strip()
    return lines[-1].strip() if lines else "no output"


def transcribe(
    binary: Path,
    model: str,
    wav: Path,
    language: str,
    timeout: float,
) -> tuple[str, str, float, int, int]:
    """Run the CLI once. Returns (stdout, stderr, wall seconds, peak RSS, peak footprint)."""
    command = [
        TIME_BIN,
        "-l",
        str(binary),
        "transcribe",
        str(wav),
        "--model",
        model,
        "--format",
        "json",
        "--language",
        language,
    ]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
        wall = time.perf_counter() - started
    except subprocess.TimeoutExpired as expired:
        wall = time.perf_counter() - started
        stderr = (expired.stderr or "") if isinstance(expired.stderr, str) else ""
        return "", f"timeout after {timeout:.0f}s\n{stderr}", wall, 0, 0
    rss, footprint = parse_time_output(completed.stderr)
    if completed.returncode != 0:
        return completed.stdout, f"exit {completed.returncode}\n{completed.stderr}", wall, rss, footprint
    return completed.stdout, completed.stderr, wall, rss, footprint


def run_clip(binary: Path, model: str, clip: Clip, wav: Path, timeout: float) -> Run:
    run = Run(clip=clip)
    stdout, stderr, wall, rss, footprint = transcribe(
        binary, model, wav, clip.language, timeout
    )
    run.wall_s = wall
    run.rss_peak = rss
    run.footprint_peak = footprint
    if not stdout.strip():
        run.error = error_line(stderr)
        run.hypothesis = ""
        score(run)
        return run
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        run.error = f"unparsable JSON: {stdout.strip()[:200]}"
        run.hypothesis = ""
        score(run)
        return run
    run.hypothesis = payload.get("text", "")
    run.processing_s = float(payload.get("processingTime", 0.0))
    run.audio_s = float(payload.get("duration", 0.0))
    score(run)
    return run


def load_probe(binary: Path, model: str, scratch: Path, timeout: float, repeats: int = 2) -> dict:
    """Wall time of the CLI on half a second of silence: process start + model load.

    Runs last and twice, so the weights are in the page cache and the second number is
    the warm load time the app sees when it launches the server.
    """
    wav = scratch / "_load-probe.wav"
    sf.write(str(wav), np.zeros(SR // 2, dtype=np.float32), SR, subtype="PCM_16")
    walls: list[float] = []
    rss = footprint = 0
    ok = True
    error: str | None = None
    for _ in range(repeats):
        stdout, stderr, wall, rss, footprint = transcribe(binary, model, wav, "en", timeout)
        walls.append(round(wall, 3))
        if not stdout.strip():
            ok = False
            error = error_line(stderr)
    return {
        "wall_s": walls[-1],
        "wall_s_all": walls,
        "rss_peak_bytes": rss,
        "footprint_peak_bytes": footprint,
        "ok": ok,
        "error": error,
    }


# MARK: - Report


def summarize(runs: list[Run]) -> dict:
    scored = [run for run in runs if run.ref_tokens > 0]
    total_errors = sum(run.errors for run in scored)
    total_tokens = sum(run.ref_tokens for run in scored)
    wers = [run.wer for run in scored]
    return {
        "clips": len(runs),
        "failures": sum(1 for run in runs if run.error),
        "wer": (total_errors / total_tokens) if total_tokens else 0.0,
        "wer_mean_per_clip": statistics.fmean(wers) if wers else 0.0,
        "wer_median_per_clip": statistics.median(wers) if wers else 0.0,
        "wer_p10": percentile(wers, 10),
        "wer_p90": percentile(wers, 90),
        "wer_perfect_clips": sum(1 for run in wers if run == 0.0),
        "reference_tokens": total_tokens,
        "audio_s": round(sum(run.audio_s for run in runs), 3),
        "wall_s_median": round(statistics.median([run.wall_s for run in runs]), 3) if runs else 0.0,
        "rtf_mean": statistics.fmean([run.rtf for run in runs]) if runs else 0.0,
        "rtf_median": statistics.median([run.rtf for run in runs]) if runs else 0.0,
        "warm_rtf_mean": statistics.fmean(warm) if (warm := [run.warm_rtf for run in runs if run.processing_s > 0]) else 0.0,
        "warm_rtf_median": statistics.median(warm) if (warm := [run.warm_rtf for run in runs if run.processing_s > 0]) else 0.0,
        "wall_over_audio_mean": statistics.fmean(
            [run.wall_s / run.audio_s for run in runs if run.audio_s > 0]
        )
        if any(run.audio_s > 0 for run in runs)
        else 0.0,
        "load_overhead_s_median": statistics.median([run.load_overhead_s for run in runs]) if runs else 0.0,
        "cold_first_s": runs[0].wall_s if runs else 0.0,
        "rss_peak_bytes": max((run.rss_peak for run in runs), default=0),
        "rss_peak_median_bytes": statistics.median([run.rss_peak for run in runs]) if runs else 0,
        "footprint_peak_bytes": max((run.footprint_peak for run in runs), default=0),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * pct / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def gib(value: int) -> float:
    return value / (1 << 30)


def markdown(run_set: dict, runs: list[Run]) -> str:
    summary = run_set["summary"]
    lines = [
        f"### {run_set['label']}",
        "",
        f"`{run_set['command']}`",
        "",
        "| Clip | Lang | Audio s | WER | RTF | Warm RTF | Peak RSS GiB | Error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in runs:
        lines.append(
            "| {id} | {lang} | {audio:.2f} | {wer:.1%} | {rtf:.3f} | {warm:.3f} | {rss:.2f} | {error} |".format(
                id=run.clip.clip_id,
                lang=run.clip.language,
                audio=run.audio_s,
                wer=run.wer,
                rtf=run.rtf,
                warm=run.warm_rtf,
                rss=gib(run.rss_peak),
                error=(run.error or "").replace("|", "/").replace("\n", " ")[:80],
            )
        )
    lines += [
        "",
        "| Aggregate | Value |",
        "| --- | ---: |",
        f"| Clips | {summary['clips']} |",
        f"| Failures | {summary['failures']} |",
        f"| WER (corpus) | {summary['wer']:.2%} |",
        f"| WER median / p10 / p90 per clip | {summary['wer_median_per_clip']:.2%} / {summary['wer_p10']:.2%} / {summary['wer_p90']:.2%} |",
        f"| Clips at 0 WER | {summary['wer_perfect_clips']} |",
        f"| RTF mean / median (audio/wall) | {summary['rtf_mean']:.3f} / {summary['rtf_median']:.3f} |",
        f"| Warm RTF mean / median (audio/processing) | {summary['warm_rtf_mean']:.3f} / {summary['warm_rtf_median']:.3f} |",
        f"| Wall/audio mean (warm, README convention) | {summary['wall_over_audio_mean']:.4f} |",
        f"| Load overhead median (wall - processing) | {summary['load_overhead_s_median']:.2f} s |",
        f"| Cold first transcript | {summary['cold_first_s']:.2f} s |",
        f"| Load probe (0.5 s silence, warm page cache) | {run_set['load_probe']['wall_s']:.2f} s |",
        f"| Peak RSS | {gib(summary['rss_peak_bytes']):.2f} GiB |",
        f"| Peak memory footprint | {gib(summary['footprint_peak_bytes']):.2f} GiB |",
        "",
    ]
    return "\n".join(lines)


def per_language(runs: list[Run]) -> dict:
    groups: dict[str, list[Run]] = {}
    for run in runs:
        groups.setdefault(run.clip.language, []).append(run)
    return {
        language: {
            "clips": len(group),
            "error_rate": sum(run.errors for run in group) / max(sum(run.ref_tokens for run in group), 1),
            "unit": group[0].unit,
            "warm_rtf_median": statistics.median([run.warm_rtf for run in group]),
        }
        for language, group in sorted(groups.items())
    }


# MARK: - Entry point


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model directory or repo id for --model")
    parser.add_argument("--label", required=True, help="name this run in the report")
    parser.add_argument("--corpus", choices=["librispeech", "samples"], required=True)
    parser.add_argument("--tsv", type=Path, help="librispeech corpus: <path><TAB><reference> lines")
    parser.add_argument("--samples-json", type=Path, help="samples corpus: snapshot's tests/samples.json")
    parser.add_argument("--limit", type=int, help="score the first N clips only")
    parser.add_argument("--language", help="force one language code for every clip")
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN, help=f"yuwp-asr binary (default: {DEFAULT_BIN})")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per clip")
    parser.add_argument("--json", type=Path, help="write the raw results here")
    parser.add_argument("--markdown", type=Path, help="write the tables here")
    args = parser.parse_args()

    if not args.bin.is_file():
        raise SystemExit(f"missing binary: {args.bin} (run scripts/build.sh release)")
    if args.corpus == "librispeech":
        if args.tsv is None:
            raise SystemExit("--corpus librispeech needs --tsv <path>")
        clips = load_librispeech(args.tsv, args.limit)
        if args.language is None:
            for clip in clips:
                clip.language = "en"
    else:
        if args.samples_json is None:
            raise SystemExit("--corpus samples needs --samples-json <path to tests/samples.json>")
        clips = load_samples(args.samples_json, args.limit, args.language)

    scratch = Path(tempfile.mkdtemp(prefix="yuwp-cohere-bench-"))
    runs: list[Run] = []
    try:
        for index, clip in enumerate(clips, start=1):
            wav = scratch / f"{index:03d}-{clip.clip_id}.wav"
            write_wav16k(clip.audio, wav)
            run = run_clip(args.bin, args.model, clip, wav, args.timeout)
            runs.append(run)
            print(
                f"[{args.label}] {index}/{len(clips)} {clip.clip_id} {clip.language} "
                f"wer={run.wer:.1%} warm_rtf={run.warm_rtf:.2f} wall={run.wall_s:.2f}s "
                f"rss={gib(run.rss_peak):.2f}GiB"
                + (f" ERROR {run.error}" if run.error else ""),
                file=sys.stderr,
            )
        probe = load_probe(args.bin, args.model, scratch, args.timeout)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    summary = summarize(runs)
    run_set = {
        "label": args.label,
        "model": args.model,
        "corpus": args.corpus,
        "binary": str(args.bin),
        "command": f"{args.bin} transcribe <clip.wav> --model {args.model} --format json --language <code>",
        "load_probe": probe,
        "summary": summary,
        "per_language": per_language(runs),
        "clips": [
            {
                "clip_id": run.clip.clip_id,
                "language": run.clip.language,
                "audio_s": round(run.audio_s, 3),
                "wall_s": round(run.wall_s, 3),
                "processing_s": round(run.processing_s, 3),
                "rtf": round(run.rtf, 4),
                "warm_rtf": round(run.warm_rtf, 4),
                "rss_peak_bytes": run.rss_peak,
                "footprint_peak_bytes": run.footprint_peak,
                "errors": run.errors,
                "reference_tokens": run.ref_tokens,
                "unit": run.unit,
                "wer": round(run.wer, 4),
                "reference": run.clip.reference,
                "hypothesis": run.hypothesis,
                "error": run.error,
            }
            for run in runs
        ],
    }

    table = markdown(run_set, runs)
    print(table)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(run_set, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[{args.label}] wrote {args.json}", file=sys.stderr)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(table + "\n", encoding="utf-8")
        print(f"[{args.label}] wrote {args.markdown}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
