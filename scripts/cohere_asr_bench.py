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

    yuwp-asr transcribe <clip.wav> --model <model-dir> --format json \
        --language <prompt> --timestamp-source none

so each measurement includes process start, model load and audio decode, and the JSON the
CLI prints carries the model's own `processingTime` (the model pass, load excluded).

No forced aligner. `--format json` alone would load and run the 0.6B
Qwen3-ForcedAligner on any model without native timestamps, which would inflate every
clock and both memory figures. The harness always passes `--timestamp-source none`, fails
a run whose JSON carries `segments`, and measures the aligner's footprint once per run set
(`aligner_probe`) as evidence that the measured runs did not load it.

Language prompts are per model, because the two tokenizers read them differently:
`--language-prompt iso` passes the corpus's 2-letter code (Cohere's native `<|lang|>`
tokens), `--language-prompt english-name` passes the canonical English name the Qwen3
tokenizer family expects (`Chinese`, `Japanese`, ...), whose `buildPromptTokens` only
special-cases `en`/`english` and otherwise puts the string into the prompt verbatim.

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
  other Chinese and Japanese tables are. Failed clips are counted and left out of every
  aggregate.

Numbers reported per clip and in aggregate
  wer                     edit distance / reference tokens
  inference_rtf           audio seconds / the CLI's `processingTime`: the model pass
                          alone, no process start, no load. Higher is faster.
  cold_wall_over_audio    full-process wall seconds / audio seconds: start, load, audio
                          decode and the model pass. Lower is faster.
  rss_peak_bytes          `maximum resident set size` from /usr/bin/time -l
  footprint_peak_bytes    `peak memory footprint` from /usr/bin/time -l, which also counts
                          the GPU buffers MLX allocates
  load_overhead_s         wall - processingTime: process start, model load and audio decode

Timing hygiene: a number measured while another build runs is not publishable. The harness
refuses to start when the 1-minute load average is above `--max-load` (default 6) and
records the load average before, after and at every clip.

Copy the output somewhere before the scratch dir goes away:

  scripts/cohere_asr_bench.py --model <dir> --label cohere --corpus librispeech \\
      --tsv /path/to/librispeech50.tsv --language en --language-prompt iso \\
      --json /tmp/cohere-librispeech.json --markdown /tmp/cohere-librispeech.md
"""

from __future__ import annotations

import argparse
import json
import os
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

# The Cohere checkpoint's 14 languages, as the canonical names the Qwen3 tokenizer
# family expects in `language <Name><asr_text>`.
LANGUAGE_NAMES = {
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


@dataclass
class Clip:
    clip_id: str
    audio: Path
    reference: str
    language: str


@dataclass
class Run:
    clip: Clip
    prompt_language: str = ""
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
    def ok(self) -> bool:
        return self.error is None

    @property
    def wer(self) -> float:
        if self.ref_tokens == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.ref_tokens

    @property
    def inference_rtf(self) -> float | None:
        """Audio / the CLI's processingTime: the model pass alone, higher is faster."""
        if self.processing_s <= 0:
            return None
        return self.audio_s / self.processing_s

    @property
    def cold_wall_over_audio(self) -> float | None:
        """Full-process wall / audio: start + load + decode + model pass, lower is faster."""
        if self.audio_s <= 0:
            return None
        return self.wall_s / self.audio_s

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


def prompt_language(code: str, style: str) -> str:
    """What the model receives as its language prompt, by style."""
    if style == "iso":
        return code
    name = LANGUAGE_NAMES.get(code.lower())
    if name is None:
        raise SystemExit(f"no English language name for code {code!r}; extend LANGUAGE_NAMES")
    return name


def transcribe(
    binary: Path,
    model: str,
    wav: Path,
    language: str,
    timeout: float,
    timestamps: str,
) -> tuple[str, str, float, int, int, int]:
    """Run the CLI once.

    Returns (stdout, stderr, wall seconds, peak RSS, peak footprint, returncode).
    """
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
    if timestamps == "none":
        command += ["--timestamp-source", "none"]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
        wall = time.perf_counter() - started
    except subprocess.TimeoutExpired as expired:
        wall = time.perf_counter() - started
        stderr = (expired.stderr or "") if isinstance(expired.stderr, str) else ""
        return "", f"timeout after {timeout:.0f}s\n{stderr}", wall, 0, 0, -1
    rss, footprint = parse_time_output(completed.stderr)
    return completed.stdout, completed.stderr, wall, rss, footprint, completed.returncode


def run_clip(
    binary: Path,
    model: str,
    clip: Clip,
    wav: Path,
    audio_s: float,
    language: str,
    timestamps: str,
    timeout: float,
) -> Run:
    run = Run(clip=clip, prompt_language=language)
    # The WAV we wrote is the audio the model saw; keep its duration even if the run fails.
    run.audio_s = audio_s
    stdout, stderr, wall, rss, footprint, returncode = transcribe(
        binary, model, wav, language, timeout, timestamps
    )
    run.wall_s = wall
    run.rss_peak = rss
    run.footprint_peak = footprint
    if returncode != 0:
        run.error = f"exit {returncode}: {error_line(stderr)}"
        score(run)
        return run
    if not stdout.strip():
        run.error = error_line(stderr)
        score(run)
        return run
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        run.error = f"unparsable JSON: {stdout.strip()[:200]}"
        score(run)
        return run
    if timestamps == "none" and payload.get("segments") is not None:
        # --timestamp-source none ignored: the measured run timed words (and loaded the aligner).
        run.error = "segments present with --timestamp-source none"
        score(run)
        return run
    run.hypothesis = payload.get("text", "")
    run.processing_s = float(payload.get("processingTime", 0.0))
    score(run)
    return run


def aligner_probe(
    binary: Path,
    model: str,
    wav: Path,
    language: str,
    timeout: float,
) -> dict:
    """Same clip twice: word timing on (the default, loads the aligner) and off.

    The footprint drop is the evidence that the measured runs below never load the
    aligner. When the aligner is not installed the timed run fails; the probe then says so
    instead of pretending.
    """
    timed_stdout, timed_stderr, _, timed_rss, timed_footprint, timed_rc = transcribe(
        binary, model, wav, language, timeout, "aligner"
    )
    plain_stdout, plain_stderr, _, plain_rss, plain_footprint, plain_rc = transcribe(
        binary, model, wav, language, timeout, "none"
    )
    timed = json.loads(timed_stdout) if timed_rc == 0 and timed_stdout.strip() else {}
    plain = json.loads(plain_stdout) if plain_rc == 0 and plain_stdout.strip() else {}
    probe = {
        "timed_exit": timed_rc,
        "plain_exit": plain_rc,
        "timed_segments": timed.get("segments") is not None,
        "plain_segments": plain.get("segments") is not None,
        "timed_footprint_bytes": timed_footprint,
        "plain_footprint_bytes": plain_footprint,
        "timed_rss_bytes": timed_rss,
        "plain_rss_bytes": plain_rss,
        "timed_error": None if timed_rc == 0 else error_line(timed_stderr),
        "plain_error": None if plain_rc == 0 else error_line(plain_stderr),
    }
    if plain_rc != 0:
        probe["status"] = "broken"
        probe["detail"] = f"--timestamp-source none failed: {probe['plain_error']}"
    elif timed_rc != 0:
        probe["status"] = "no-aligner"
        probe["detail"] = f"aligner path failed ({probe['timed_error']}); footprint contrast skipped"
    elif plain.get("segments") is not None:
        probe["status"] = "broken"
        probe["detail"] = "--timestamp-source none still returned segments"
    elif timed.get("segments") is None:
        probe["status"] = "broken"
        probe["detail"] = "timed run returned no segments, so the contrast proves nothing"
    else:
        delta = timed_footprint - plain_footprint
        probe["footprint_delta_bytes"] = delta
        # The 0.6B 8-bit aligner needs hundreds of MiB; anything under this means the
        # timed run never loaded it and the contrast is meaningless.
        probe["status"] = "ok" if delta >= 256 << 20 else "inconclusive"
        probe["detail"] = f"peak footprint {gib(timed_footprint):.2f} GiB with timing, {gib(plain_footprint):.2f} GiB without"
    return probe


def load_probe(binary: Path, model: str, scratch: Path, timeout: float, timestamps: str, repeats: int = 2) -> dict:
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
        stdout, stderr, wall, rss, footprint, returncode = transcribe(
            binary, model, wav, "en", timeout, timestamps
        )
        walls.append(round(wall, 3))
        if returncode != 0 or not stdout.strip():
            ok = False
            error = error_line(stderr) if returncode != 0 else f"no output (exit {returncode})"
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
    succeeded = [run for run in runs if run.ok]
    scored = [run for run in succeeded if run.ref_tokens > 0]
    total_errors = sum(run.errors for run in scored)
    total_tokens = sum(run.ref_tokens for run in scored)
    wers = [run.wer for run in scored]
    inference = [run.inference_rtf for run in succeeded if run.inference_rtf is not None]
    cold = [run.cold_wall_over_audio for run in succeeded if run.cold_wall_over_audio is not None]
    return {
        "clips": len(runs),
        "succeeded": len(succeeded),
        "failures": len(runs) - len(succeeded),
        "failure_details": [
            {"clip_id": run.clip.clip_id, "language": run.clip.language, "error": run.error}
            for run in runs
            if not run.ok
        ],
        "wer": (total_errors / total_tokens) if total_tokens else 0.0,
        "wer_mean_per_clip": statistics.fmean(wers) if wers else 0.0,
        "wer_median_per_clip": statistics.median(wers) if wers else 0.0,
        "wer_p10": percentile(wers, 10),
        "wer_p90": percentile(wers, 90),
        "wer_perfect_clips": sum(1 for run in wers if run == 0.0),
        "reference_tokens": total_tokens,
        "audio_s": round(sum(run.audio_s for run in succeeded), 3),
        "wall_s_median": round(statistics.median([run.wall_s for run in succeeded]), 3) if succeeded else 0.0,
        "inference_rtf_mean": statistics.fmean(inference) if inference else 0.0,
        "inference_rtf_median": statistics.median(inference) if inference else 0.0,
        "cold_wall_over_audio_mean": statistics.fmean(cold) if cold else 0.0,
        "cold_wall_over_audio_median": statistics.median(cold) if cold else 0.0,
        "load_overhead_s_median": statistics.median([run.load_overhead_s for run in succeeded]) if succeeded else 0.0,
        "cold_first_s": runs[0].wall_s if runs else 0.0,
        "rss_peak_bytes": max((run.rss_peak for run in succeeded), default=0),
        "rss_peak_median_bytes": statistics.median([run.rss_peak for run in succeeded]) if succeeded else 0,
        "footprint_peak_bytes": max((run.footprint_peak for run in succeeded), default=0),
        "footprint_peak_median_bytes": statistics.median([run.footprint_peak for run in succeeded]) if succeeded else 0,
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
        f"Timestamps: `{run_set['timestamps']}`"
        + (" (no forced aligner loaded)" if run_set["timestamps"] == "none" else ""),
        f"Language prompt: `{run_set['language_prompt']}` → e.g. `{run_set['prompt_example']}`",
        f"Load average (1 min) before / after: {run_set['load']['before']} / {run_set['load']['after']}"
        f", max during the run {run_set['load']['max_1m']}",
        "",
        "| Clip | Lang | Prompt | Audio s | WER | Inference RTF | Cold wall/audio | Peak RSS GiB | Error |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in runs:
        lines.append(
            "| {id} | {lang} | {prompt} | {audio:.2f} | {wer} | {rtf} | {cold} | {rss:.2f} | {error} |".format(
                id=run.clip.clip_id,
                lang=run.clip.language,
                prompt=run.prompt_language,
                audio=run.audio_s,
                wer=f"{run.wer:.1%}" if run.ok else "—",
                rtf=f"{run.inference_rtf:.2f}" if run.inference_rtf is not None else "",
                cold=f"{run.cold_wall_over_audio:.3f}" if run.cold_wall_over_audio is not None else "",
                rss=gib(run.rss_peak),
                error=(run.error or "").replace("|", "/").replace("\n", " ")[:80],
            )
        )
    probe = run_set["aligner_probe"]
    lines += [
        "",
        "| Aggregate | Value |",
        "| --- | ---: |",
        f"| Clips / measured / failed | {summary['clips']} / {summary['succeeded']} / {summary['failures']} |",
        f"| WER (corpus, measured clips) | {summary['wer']:.2%} |",
        f"| WER median / p10 / p90 per clip | {summary['wer_median_per_clip']:.2%} / {summary['wer_p10']:.2%} / {summary['wer_p90']:.2%} |",
        f"| Clips at 0 WER | {summary['wer_perfect_clips']} |",
        f"| Inference RTF mean / median (audio / processingTime, higher is faster) | {summary['inference_rtf_mean']:.2f}× / {summary['inference_rtf_median']:.2f}× |",
        f"| Cold wall/audio mean / median (load included, lower is faster) | {summary['cold_wall_over_audio_mean']:.4f} / {summary['cold_wall_over_audio_median']:.4f} |",
        f"| Load overhead median (wall - processingTime) | {summary['load_overhead_s_median']:.2f} s |",
        f"| Cold first transcript | {summary['cold_first_s']:.2f} s |",
        f"| Load probe (0.5 s silence, page cache warm) | {run_set['load_probe']['wall_s']:.2f} s |",
        f"| Peak RSS / median | {gib(summary['rss_peak_bytes']):.2f} / {gib(int(summary['rss_peak_median_bytes'])):.2f} GiB |",
        f"| Peak footprint / median | {gib(summary['footprint_peak_bytes']):.2f} / {gib(int(summary['footprint_peak_median_bytes'])):.2f} GiB |",
        f"| Aligner probe | {probe['status']}: {probe.get('detail', '')} |",
        "",
        "| Language | Clips | Error rate | Unit |",
        "| --- | ---: | ---: | --- |",
    ]
    for language, group in run_set["per_language"].items():
        lines.append(
            f"| {language} | {group['clips']} | {group['error_rate']:.2%} | {group['unit']} |"
        )
    lines.append("")
    return "\n".join(lines)


def per_language(runs: list[Run]) -> dict:
    groups: dict[str, list[Run]] = {}
    for run in runs:
        if run.ok:
            groups.setdefault(run.clip.language, []).append(run)
    return {
        language: {
            "clips": len(group),
            "failures": sum(1 for run in runs if run.clip.language == language and not run.ok),
            "error_rate": sum(run.errors for run in group) / max(sum(run.ref_tokens for run in group), 1),
            "unit": group[0].unit,
            "inference_rtf_median": statistics.median(
                [run.inference_rtf for run in group if run.inference_rtf is not None]
            )
            if any(run.inference_rtf is not None for run in group)
            else 0.0,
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
    parser.add_argument(
        "--language-prompt",
        choices=["iso", "english-name"],
        default="iso",
        help="iso: the corpus's 2-letter code (Cohere's native <|lang|> tokens). "
        "english-name: the canonical English name the Qwen3 tokenizer family expects.",
    )
    parser.add_argument(
        "--timestamps",
        choices=["none", "aligner"],
        default="none",
        help="none (default): --timestamp-source none, so no forced aligner loads. "
        "aligner: the plain --format json default, which loads the 0.6B aligner; "
        "for a contaminated control only.",
    )
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN, help=f"yuwp-asr binary (default: {DEFAULT_BIN})")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per clip")
    parser.add_argument(
        "--max-load",
        type=float,
        default=6.0,
        help="refuse to start above this 1-minute load average (default: 6)",
    )
    parser.add_argument(
        "--allow-loaded-machine",
        action="store_true",
        help="measure anyway when the load average is above --max-load",
    )
    parser.add_argument("--json", type=Path, help="write the raw results here")
    parser.add_argument("--markdown", type=Path, help="write the tables here")
    args = parser.parse_args()

    if not args.bin.is_file():
        raise SystemExit(f"missing binary: {args.bin} (run scripts/build.sh release)")
    load_before = round(os.getloadavg()[0], 2)
    if load_before > args.max_load and not args.allow_loaded_machine:
        raise SystemExit(
            f"1-minute load average is {load_before}, above --max-load {args.max_load}: "
            "a loaded machine does not publish numbers. Wait, or pass --allow-loaded-machine."
        )

    if args.corpus == "librispeech":
        if args.tsv is None:
            raise SystemExit("--corpus librispeech needs --tsv <path>")
        clips = load_librispeech(args.tsv, args.limit)
        if args.language is not None:
            for clip in clips:
                clip.language = args.language
    else:
        if args.samples_json is None:
            raise SystemExit("--corpus samples needs --samples-json <path to tests/samples.json>")
        clips = load_samples(args.samples_json, args.limit, args.language)

    for clip in clips:
        if args.language_prompt == "english-name" and clip.language.lower() not in LANGUAGE_NAMES:
            raise SystemExit(f"no English language name for {clip.language!r}")

    scratch = Path(tempfile.mkdtemp(prefix="yuwp-cohere-bench-"))
    runs: list[Run] = []
    load_samples_1m: list[float] = [load_before]
    try:
        probe_wav = scratch / "_aligner-probe.wav"
        write_wav16k(clips[0].audio, probe_wav)
        probe = aligner_probe(
            args.bin,
            args.model,
            probe_wav,
            prompt_language(clips[0].language, args.language_prompt),
            args.timeout,
        )
        if probe["status"] in {"broken", "inconclusive"}:
            raise SystemExit(f"aligner probe failed ({probe['status']}): {probe['detail']}")

        for index, clip in enumerate(clips, start=1):
            wav = scratch / f"{index:03d}-{clip.clip_id}.wav"
            audio_s = write_wav16k(clip.audio, wav)
            language = prompt_language(clip.language, args.language_prompt)
            run = run_clip(args.bin, args.model, clip, wav, audio_s, language, args.timestamps, args.timeout)
            runs.append(run)
            load_samples_1m.append(round(os.getloadavg()[0], 2))
            print(
                f"[{args.label}] {index}/{len(clips)} {clip.clip_id} {clip.language}->{language} "
                f"wer={run.wer:.1%} inference_rtf={run.inference_rtf or 0:.2f} wall={run.wall_s:.2f}s "
                f"rss={gib(run.rss_peak):.2f}GiB load={load_samples_1m[-1]:.2f}"
                + (f" ERROR {run.error}" if run.error else ""),
                file=sys.stderr,
            )
        probe_load = load_probe(args.bin, args.model, scratch, args.timeout, args.timestamps)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    load_after = round(os.getloadavg()[0], 2)
    load_max = max(load_samples_1m + [load_after])
    summary = summarize(runs)
    prompt_example = f"{clips[0].language} -> {prompt_language(clips[0].language, args.language_prompt)}"
    command = (
        f"{args.bin} transcribe <clip.wav> --model {args.model} --format json "
        f"--language <{'iso code' if args.language_prompt == 'iso' else 'canonical English name'}>"
        + (" --timestamp-source none" if args.timestamps == "none" else "")
    )
    run_set = {
        "label": args.label,
        "model": args.model,
        "corpus": args.corpus,
        "binary": str(args.bin),
        "command": command,
        "timestamps": args.timestamps,
        "language_prompt": args.language_prompt,
        "prompt_example": prompt_example,
        "load": {"before": load_before, "after": load_after, "max_1m": load_max},
        "aligner_probe": probe,
        "load_probe": probe_load,
        "summary": summary,
        "per_language": per_language(runs),
        "clips": [
            {
                "clip_id": run.clip.clip_id,
                "language": run.clip.language,
                "prompt_language": run.prompt_language,
                "audio_s": round(run.audio_s, 3),
                "wall_s": round(run.wall_s, 3),
                "processing_s": round(run.processing_s, 3),
                "inference_rtf": round(run.inference_rtf, 4) if run.inference_rtf is not None else None,
                "cold_wall_over_audio": round(run.cold_wall_over_audio, 4)
                if run.cold_wall_over_audio is not None
                else None,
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
    if load_max > args.max_load:
        print(
            f"[{args.label}] WARNING: load average reached {load_max} during the run "
            f"(limit {args.max_load}); re-run before publishing",
            file=sys.stderr,
        )
    if summary["failures"]:
        print(f"[{args.label}] WARNING: {summary['failures']} clip(s) failed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
