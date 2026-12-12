"""Clip sets and deterministic mixing for the dictation replay harness.

Public audio only, one plan at `benchmarks/fixtures/dictation-replay/plan.json`
(assets with URL, size, SHA-256 and licence) and one committed clip manifest at
`benchmarks/fixtures/dictation-replay/clips.jsonl`. Audio, downloads and scratch
state live under the git-ignored `benchmarks/data/dictation-replay/`.

Sets (the labels `report` groups by):

- `librispeech-50` / `librispeech-50-hfp`: the 50 LibriSpeech test-clean
  utterances the Oppi Cohere harnesses used, clean and through the quiet
  headset filter `highpass=f=300:poles=2,lowpass=f=3400:poles=2,volume=-15dB`.
- `fleurs-28` / `fleurs-28-hfp`: two FLEURS clips per Cohere language (the
  snapshot's own `tests/audio`, FLEURS ground truth from its `tests/samples.json`
  `reference` field), clean and HFP.
- `noise-under-20db` / `-10db` / `-5db`: eight LibriSpeech clips with DEMAND
  office noise added at that SNR over the whole take.
- `noise-only`: nine-second takes that are one second of digital silence and
  eight seconds of noise (DEMAND office/street/cafeteria at -50/-43/-35 dBFS,
  synthetic pink and brown room tone at -50/-43/-35 dBFS) — the owner's case:
  the app is open, nobody speaks, outside noise is audible.
- `noise-lead-in`: three seconds of noise, then a clean LibriSpeech clip with no
  noise under the speech.
- `pause-36`: the 36-take mid-take pause recipe ported from the Cohere
  pause-phantom harness (3 language sets x 4 pause kinds x 3 pause lengths,
  clean 16 kHz), with exact A/pause/B sample spans in each clip record.
- `ja-pekopeko-podcast`: the public Japanese podcast whose first 60 s make
  Yuwp's live committer loop (`ja-pekopeko-podcast-24__s0`).

Every mix is deterministic: fixed seeds per clip (recorded in the clip), noise
offsets in samples (recorded), PCM arithmetic in float64, 16-bit output.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tarfile
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .external_benchmark_data import download_asset, verify_asset
from .dictation_metrics import SAMPLE_RATE, normalize_units
from .dictation_engines import ScratchServer, force_align, hf_snapshot, sha256_file
from .dictation_paths import MAIN_CHECKOUT, REPO_ROOT, resolve_root

FIXTURES_DIR = REPO_ROOT / "benchmarks" / "fixtures" / "dictation-replay"
PLAN_PATH = FIXTURES_DIR / "plan.json"
CLIPS_PATH = FIXTURES_DIR / "clips.jsonl"
WORD_TIMING_REFS = REPO_ROOT / "benchmarks" / "fixtures" / "word-timing" / "references" / "librispeech.json"
YUWP_MAIN_DATA = MAIN_CHECKOUT / "benchmarks" / "data"

HFP_FILTER = "highpass=f=300:poles=2,lowpass=f=3400:poles=2,volume=-15dB"
TARGET_SPEECH_RMS = 0.10
ONSET_FRAME_S = 0.01


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


# MARK: - audio primitives


def decode_16k(source: Path, af: str | None = None) -> np.ndarray:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source)]
    if af:
        command += ["-af", af]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1:
            raise ValueError(f"{path} is not 16 kHz mono")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2))) if len(samples) else 0.0


def dbfs_level(samples: np.ndarray) -> float | None:
    """RMS level in dBFS, or None for digital silence (a level of -inf dBFS)."""
    level = rms(samples)
    return None if level < 1e-9 else round(20.0 * math.log10(level), 1)


def span_level(samples: np.ndarray, spans: Iterable[tuple[int, int]]) -> float | None:
    """RMS level in dBFS over the union of sample spans; None when no span has audio."""
    mask = np.zeros(len(samples), dtype=bool)
    for start, end in spans:
        mask[max(0, start):min(len(samples), max(0, end))] = True
    return dbfs_level(samples[mask]) if mask.any() else None


def speech_level(samples: np.ndarray, units: Iterable[dict[str, Any]]) -> float | None:
    """Active-speech level: RMS over the reference unit spans that have times."""
    spans = [
        (int(round(float(unit["start"]) * SAMPLE_RATE)), int(round(float(unit["end"]) * SAMPLE_RATE)))
        for unit in units
        if unit.get("start") is not None and unit.get("end") is not None
    ]
    return span_level(samples, spans)


def apply_edge_fade(samples: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    output = samples.copy()
    count = min(int(fade_ms * SAMPLE_RATE / 1000.0), len(output) // 2)
    if count > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, count, dtype=np.float32)))
        output[:count] *= ramp
        output[-count:] *= ramp[::-1]
    return output


def speech_onset(samples: np.ndarray) -> float:
    """First 10 ms frame above 2% of the 95th-percentile frame RMS.

    A low threshold catches a soft first word ("he" at 0.48 s in LibriSpeech
    1089-134686-0000); the 95th percentile ignores a single loud click.
    """
    frame = int(ONSET_FRAME_S * SAMPLE_RATE)
    if len(samples) < frame:
        return 0.0
    count = len(samples) // frame
    frames = samples[: count * frame].reshape(count, frame).astype(np.float64)
    energies = np.sqrt(np.mean(frames**2, axis=1))
    threshold = max(0.02 * float(np.percentile(energies, 95)), 1e-4)
    above = np.flatnonzero(energies > threshold)
    return round(float(above[0]) * ONSET_FRAME_S, 3) if len(above) else 0.0


def prep_speech(raw: np.ndarray) -> np.ndarray:
    """Trim edge silence and normalize active RMS (the pause harness's recipe)."""
    peak = float(np.abs(raw).max())
    if peak < 1e-9:
        return raw.copy()
    samples = raw * (0.9 / peak)
    hop = int(0.02 * SAMPLE_RATE)
    count = max(1, len(samples) // hop)
    energies = np.array([rms(samples[index * hop:(index + 1) * hop]) for index in range(count)])
    above = np.where(energies > 0.005)[0]
    if len(above):
        margin = int(0.10 * SAMPLE_RATE)
        start = max(0, int(above[0]) * hop - margin)
        end = min(len(samples), (int(above[-1]) + 1) * hop + margin)
        samples = samples[start:end]
    current = rms(samples)
    if current > 1e-9:
        scale = TARGET_SPEECH_RMS / current
        limit = 0.95 / max(1e-9, float(np.abs(samples).max()))
        samples = samples * min(scale, limit)
    return apply_edge_fade(samples, fade_ms=10.0)


def synth_colored_noise(count: int, color: str, target_dbfs: float, seed: int) -> np.ndarray:
    """FFT-shaped pink or brown noise above 20 Hz at an exact target RMS."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(count).astype(np.float64)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(count, d=1.0 / SAMPLE_RATE)
    alpha = 0.5 if color == "pink" else 1.0
    weights = np.zeros_like(frequencies)
    mask = frequencies >= 20.0
    weights[mask] = 1.0 / (frequencies[mask] ** alpha)
    shaped = np.fft.irfft(spectrum * weights, n=count).astype(np.float32)
    shaped -= float(np.mean(shaped))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    shaped *= target_rms / max(1e-12, rms(shaped))
    return apply_edge_fade(shaped, fade_ms=10.0)


def slice_noise(buffer: np.ndarray, offset: int, count: int) -> np.ndarray:
    """Contiguous, DC-removed slice of a noise buffer, looping with wrap."""
    length = len(buffer)
    start = offset % length
    if start + count <= length:
        block = buffer[start:start + count].copy()
    else:
        pieces = [buffer[start:]]
        remaining = count - len(pieces[0])
        while remaining > 0:
            take = min(remaining, length)
            pieces.append(buffer[:take])
            remaining -= take
        block = np.concatenate(pieces)
    block -= float(np.mean(block))
    return block


def db_to_rms(dbfs: float) -> float:
    return 10.0 ** (dbfs / 20.0)


# MARK: - plan and assets


def load_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    plan = json.loads(path.read_text())
    if plan.get("schema_version") != 1:
        raise ValueError(f"unsupported dictation plan schema: {plan.get('schema_version')!r}")
    return plan


def asset_path(root: Path, asset: dict[str, Any]) -> Path:
    return root / "downloads" / asset["file"]


def ensure_asset(root: Path, asset: dict[str, Any], *, download: bool) -> Path:
    path = asset_path(root, asset)
    seed = asset.get("seed")
    if seed and not path.exists():
        seed_path = Path(seed).expanduser()
        if seed_path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(seed_path, path)
            eprint(f"[dictation] {asset['file']}: seeded from {seed_path}")
    if "sha256" in asset and path.exists():
        verify_asset(path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
        return path
    if asset.get("url", "").startswith("local:"):
        seed = Path(asset["url"][len("local:"):]).expanduser()
        if not seed.exists():
            raise FileNotFoundError(
                f"{asset['file']} is missing and its local seed {seed} does not exist; "
                "download it from the URL recorded in the plan and place it there"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            shutil.copy2(seed, path)
        verify_asset(path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
        return path
    if not download:
        raise FileNotFoundError(f"missing asset {path}; run `dictation prepare` without --check-only")
    download_asset(asset["url"], path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
    return path


def extract_archive(
    archive: Path, destination: Path, member_filters: tuple[str, ...] | None = None
) -> None:
    """Extract an archive, optionally only members whose path contains one of the filters."""
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".extracted"
    if marker.exists():
        return
    wanted = (lambda name: not member_filters or any(f in name for f in member_filters))
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            for name in handle.namelist():
                if wanted(name):
                    handle.extract(name, destination)
    else:
        with tarfile.open(archive) as handle:
            members = [member for member in handle.getmembers() if wanted(member.name)]
            handle.extractall(destination, members=members, filter="data")
    marker.write_text("ok\n")


def librispeech_base(root: Path) -> Path:
    return root / "extracted" / "LibriSpeech" / "test-clean"


def demand_channel(root: Path, environment: str) -> Path:
    """First channel WAV of a DEMAND 16 kHz environment zip."""
    directory = root / "extracted" / f"demand-{environment.lower()}"
    candidates = sorted(directory.glob("**/ch01.wav"))
    if not candidates:
        raise FileNotFoundError(f"no ch01.wav under {directory}; run `dictation prepare`")
    return candidates[0]


def librispeech_transcripts(base: Path) -> dict[str, str]:
    transcripts: dict[str, str] = {}
    for path in sorted(base.glob("*/*/*.trans.txt")):
        for line in path.read_text().splitlines():
            utterance, _, text = line.partition(" ")
            transcripts[utterance] = " ".join(text.split())
    return transcripts


def fleurs_rows() -> dict[str, dict[str, Any]]:
    """FLEURS reference transcripts and per-file hashes from the Cohere snapshot's samples.json."""
    snapshot = hf_snapshot("models--CohereLabs--cohere-transcribe-2.0-nano")
    payload = json.loads((snapshot / "tests" / "samples.json").read_text())
    rows: dict[str, dict[str, Any]] = {}
    for sample in payload["samples"]:
        sample_id = sample["sample_id"]
        rows[sample_id] = {
            "language": sample["language"],
            "reference": sample["reference"],
            "audio_sha256": sample["audio_sha256"],
            "audio": snapshot / "tests" / sample["audio"],
        }
    return rows


def parse_vtt(path: Path, keep_until_s: float) -> str:
    """Plain text of the cues that start before `keep_until_s`."""
    stamp = re.compile(r"^(\d+):(\d+):(\d+)\.\d+\s+-->")
    cues: list[str] = []
    current: list[str] = []
    keeping = False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        match = stamp.match(line)
        if match:
            if current:
                cues.append(" ".join(current))
            current = []
            seconds = int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])
            keeping = seconds < keep_until_s
            continue
        if not line or line == "WEBVTT" or line.startswith(("NOTE", "STYLE", "REGION")) or line.isdigit():
            continue
        if keeping:
            current.append(re.sub(r"<[^>]+>", "", line))
    if current:
        cues.append(" ".join(current))
    return " ".join(cue for cue in cues if cue).strip()


# MARK: - reference word times


def word_timing_reference(clip_id: str) -> list[dict[str, Any]] | None:
    """Committed LibriSpeech consensus word times when the clip is in that set."""
    if not WORD_TIMING_REFS.exists():
        return None
    payload = json.loads(WORD_TIMING_REFS.read_text())
    for clip in payload["clips"]:
        if clip["clip"] != clip_id:
            continue
        words = []
        for unit in clip["units"]:
            if unit.get("start") is None or unit.get("end") is None:
                words = []
                break
            words.append({"word": unit["text"], "start": unit["start"], "end": unit["end"]})
        if words:
            return words
    return None


def shifted_units(units: Iterable[dict[str, Any]], offset_s: float) -> list[dict[str, Any]]:
    """Move timed units by `offset_s`, leaving untimed units untimed."""
    shifted = []
    for unit in units:
        start = unit.get("start")
        end = unit.get("end")
        shifted.append(
            {
                **unit,
                "start": None if start is None else round(start + offset_s, 3),
                "end": None if end is None else round(end + offset_s, 3),
            }
        )
    return shifted


def untimed_units(text: str) -> list[dict[str, Any]]:
    """Normalized units without times (a clip scored for length and error only)."""
    return [{"text": unit, "start": None, "end": None} for unit in normalize_units(text)]


def units_with_times(words: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split aligner words into harness units, spreading each word's span over its units."""
    units: list[dict[str, Any]] = []
    for word in words:
        pieces = normalize_units(word["word"])
        if not pieces:
            continue
        start = float(word["start"])
        end = float(word["end"])
        span = max(end - start, 0.0) / len(pieces)
        for index, piece in enumerate(pieces):
            units.append(
                {
                    "text": piece,
                    "start": round(start + span * index, 3),
                    "end": round(start + span * (index + 1), 3),
                }
            )
    return units


def align_units(
    wav_path: Path,
    text: str,
    language: str | None,
    cache_path: Path,
    server: ScratchServer | None,
) -> list[dict[str, Any]]:
    """Reference units with times from the committed consensus or the forced aligner."""
    if cache_path.exists():
        payload = json.loads(cache_path.read_text())
        return payload["units"]
    if server is None:
        raise RuntimeError(f"need a forced aligner for {wav_path.name} ({cache_path})")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        words = force_align(server, wav_path, text, language)
    except Exception as error:  # noqa: BLE001 - a failed alignment must not drop the clip
        eprint(f"[dictation] warning: forced alignment failed for {wav_path.name}: {error}")
        units = untimed_units(text)
        cache_path.write_text(
            json.dumps({"text": text, "words": [], "units": units, "alignment_failed": True},
                       ensure_ascii=False) + "\n"
        )
        return units
    units = units_with_times(words)
    cache_path.write_text(json.dumps({"text": text, "words": words, "units": units}, ensure_ascii=False) + "\n")
    return units


# MARK: - AliMeeting (Mandarin conversational, near-field)


def parse_alimeeting_textgrid(path: Path) -> list[tuple[str, float, float]]:
    """Sentence intervals (text, start, end) of one near-field speaker TextGrid."""
    intervals: list[tuple[str, float, float]] = []
    start = end = None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("xmin = "):
            start = float(line.split("=", 1)[1])
        elif line.startswith("xmax = "):
            end = float(line.split("=", 1)[1])
        elif line.startswith("text = ") and start is not None and end is not None:
            text = line.split("=", 1)[1].strip().strip('"')
            if text and text != "<sil>":
                intervals.append((text, start, end))
            start = end = None
    intervals.sort(key=lambda item: item[1])
    return intervals


def pack_alimeeting_takes(
    intervals: list[tuple[str, float, float]], *, min_seconds: float, max_seconds: float
) -> list[tuple[float, float, list[str]]]:
    """Pack consecutive sentence intervals into 20-60 s takes (greedy, deterministic).

    Always advances: a sentence longer than `max_seconds` is skipped rather than
    retried, so a pathological transcript cannot loop.
    """
    takes: list[tuple[float, float, list[str]]] = []
    index = 0
    while index < len(intervals):
        start = intervals[index][1]
        last = None
        cursor = index
        while cursor < len(intervals):
            span = intervals[cursor][2] - start
            if span > max_seconds:
                break
            if cursor > index and span >= min_seconds:
                last = cursor
                break
            cursor += 1
        if last is None:
            index += 1
            continue
        takes.append(
            (start, intervals[last][2], [text for text, _, _ in intervals[index:last + 1]])
        )
        index = last + 1
    return takes


def select_alimeeting_takes(
    candidates: list[dict[str, Any]], *, max_takes: int, code_switch_min: int
) -> list[dict[str, Any]]:
    """Spread takes across speakers and keep a few with English inside the Mandarin."""
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_speaker.setdefault(candidate["speaker"], []).append(candidate)
    for speaker in by_speaker:
        by_speaker[speaker].sort(key=lambda item: item["start"])
    chosen: list[dict[str, Any]] = []
    code_switch = [c for c in candidates if c["code_switching"]]
    code_switch.sort(key=lambda item: (item["speaker"], item["start"]))
    seen: set[tuple[str, float]] = set()
    for candidate in code_switch[:code_switch_min]:
        chosen.append(candidate)
        seen.add((candidate["speaker"], candidate["start"]))
    speakers = sorted(by_speaker)
    round_index = 0
    while len(chosen) < max_takes and round_index < max(len(v) for v in by_speaker.values()):
        for speaker in speakers:
            if len(chosen) >= max_takes:
                break
            pool = by_speaker[speaker]
            if round_index >= len(pool):
                continue
            candidate = pool[round_index]
            if (candidate["speaker"], candidate["start"]) in seen:
                continue
            chosen.append(candidate)
            seen.add((candidate["speaker"], candidate["start"]))
        round_index += 1
    chosen.sort(key=lambda item: (item["speaker"], item["start"]))
    return chosen


# MARK: - clip construction


@dataclass
class Component:
    """A clean 16 kHz speech source and its reference."""

    key: str
    path: Path
    language: str
    text: str
    samples: np.ndarray
    units: list[dict[str, Any]]
    onset_s: float


def build_clips(
    plan: dict[str, Any],
    root: Path,
    *,
    sets: list[str] | None,
    force: bool,
    aligner: ScratchServer | None,
) -> list[dict[str, Any]]:
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    components: dict[str, Component] = {}
    rows: list[dict[str, Any]] = []

    def wanted(name: str) -> bool:
        return sets is None or name in sets

    def component(key: str) -> Component:
        return components[key]

    # --- LibriSpeech sources -------------------------------------------------
    base = librispeech_base(root)
    transcripts = librispeech_transcripts(base)
    for utterance in plan["librispeech_50"] + plan["pause_extra_librispeech"]:
        if utterance in components:
            continue
        source = base / utterance.split("-")[0] / utterance.split("-")[1] / f"{utterance}.flac"
        if not source.exists():
            raise FileNotFoundError(f"missing LibriSpeech utterance {source}; is the archive extracted?")
        cached = root / "components" / f"libri-{utterance}.wav"
        if force or not cached.exists():
            write_wav(cached, decode_16k(source))
        samples = read_wav(cached)
        text = transcripts[utterance].lower()
        reference = word_timing_reference(utterance)
        cache_path = root / "references" / f"libri-{utterance}.json"
        if reference is not None:
            units = units_with_times(reference)
        else:
            units = align_units(cached, text, "en", cache_path, aligner)
        components[utterance] = Component(
            key=utterance,
            path=cached,
            language="en",
            text=text,
            samples=samples,
            units=units,
            onset_s=speech_onset(samples),
        )

    # --- FLEURS sources ------------------------------------------------------
    fleurs = fleurs_rows()
    for sample_id in plan["fleurs_28"]:
        row = fleurs[sample_id]
        cached = root / "components" / f"fleurs-{sample_id}.wav"
        if force or not cached.exists():
            write_wav(cached, decode_16k(row["audio"]))
        samples = read_wav(cached)
        text = row["reference"]
        units = align_units(
            cached, text, row["language"], root / "references" / f"fleurs-{sample_id}.json", aligner
        )
        components[sample_id] = Component(
            key=sample_id,
            path=cached,
            language=row["language"],
            text=text,
            samples=samples,
            units=units,
            onset_s=speech_onset(samples),
        )

    # --- the podcast clip ----------------------------------------------------
    podcast_asset = plan["assets"]["ja_pekopeko_podcast"]
    podcast_audio: Path | None = None
    podcast_vtt: Path | None = None
    if wanted("ja-pekopeko-podcast"):
        podcast_audio = ensure_asset(root, podcast_asset, download=False)
        local_vtt = YUWP_MAIN_DATA / "subtitle-multilingual" / "ja-pekopeko-podcast-24" / "reference.vtt"
        if local_vtt.exists():
            podcast_vtt = local_vtt
        else:
            raise FileNotFoundError(
                f"missing the podcast's subtitle track at {local_vtt}; "
                "it is in the Yuwp main checkout's local-only subtitle-multilingual data"
            )

    def add_row(
        clip: str,
        set_name: str,
        samples: np.ndarray,
        *,
        language: str,
        reference: str,
        units: list[dict[str, Any]],
        onset_s: float | None,
        source: dict[str, Any],
        mix: dict[str, Any] | None = None,
        pause: dict[str, Any] | None = None,
        noise_span: tuple[int, int] | None = None,
    ) -> None:
        path = audio_dir / f"{clip}.wav"
        if force or not path.exists():
            write_wav(path, samples)
        rendered = read_wav(path)
        duration = len(samples) / SAMPLE_RATE
        rows.append(
            {
                "clip": clip,
                "set": set_name,
                "language": language,
                "audio": str(path.relative_to(root)),
                "duration_s": round(duration, 3),
                "reference": reference,
                "units": units,
                "onset_s": onset_s,
                "source": source,
                "mix": mix,
                "pause": pause,
                "level": {
                    "speech_dbfs": speech_level(rendered, units),
                    "noise_dbfs": span_level(rendered, [noise_span]) if noise_span else None,
                },
            }
        )

    def hfp(clip: str, samples: np.ndarray) -> np.ndarray:
        """The quiet headset filter, applied to the clean take."""
        source = root / "hfp" / f"{clip}.source.wav"
        path = root / "hfp" / f"{clip}.wav"
        if force or not path.exists():
            write_wav(source, samples)
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-af", HFP_FILTER,
                 "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(path)],
                check=True,
            )
            source.unlink(missing_ok=True)
        return read_wav(path)

    # (a) LibriSpeech-50, (c) the same through HFP
    for set_name, filtered in (("librispeech-50", False), ("librispeech-50-hfp", True)):
        if not wanted(set_name):
            continue
        for utterance in plan["librispeech_50"]:
            source = component(utterance)
            prefix = "libri-hfp" if filtered else "libri"
            samples = hfp(f"{prefix}-{utterance}", source.samples) if filtered else source.samples
            add_row(
                f"{prefix}-{utterance}", set_name, samples,
                language="en", reference=source.text, units=source.units, onset_s=source.onset_s,
                source={"asset": "librispeech", "utterance": utterance},
            )

    # (b) FLEURS-28, (c) the same through HFP
    for set_name, filtered in (("fleurs-28", False), ("fleurs-28-hfp", True)):
        if not wanted(set_name):
            continue
        for sample_id in plan["fleurs_28"]:
            source = component(sample_id)
            prefix = "fleurs-hfp" if filtered else "fleurs"
            samples = hfp(f"{prefix}-{sample_id}", source.samples) if filtered else source.samples
            add_row(
                f"{prefix}-{sample_id}", set_name, samples,
                language=source.language, reference=source.text, units=source.units,
                onset_s=source.onset_s,
                source={"asset": "fleurs_28", "sample": sample_id},
            )

    # noise buffers
    noise_sources: dict[str, np.ndarray] = {}
    for kind, environment in (("office", "OOFFICE"), ("street", "STRAFFIC"), ("cafeteria", "PCAFETER")):
        channel = demand_channel(root, environment)
        cached = root / "noise" / f"{kind}.wav"
        if force or not cached.exists():
            write_wav(cached, decode_16k(channel, af="highpass=f=100:poles=2"))
        noise_sources[kind] = read_wav(cached)

    # (d) noise under speech at 20/10/5 dB SNR
    for snr_db in (20.0, 10.0, 5.0):
        set_name = f"noise-under-{int(snr_db)}db"
        if not wanted(set_name):
            continue
        for index, utterance in enumerate(plan["noise_under_librispeech"]):
            source = component(utterance)
            seed = 900 + index
            noise = slice_noise(
                noise_sources["office"], offset=(index * 13 + 5) * SAMPLE_RATE, count=len(source.samples)
            )
            speech_rms = rms(source.samples)
            noise *= (speech_rms / (10.0 ** (snr_db / 20.0))) / max(1e-12, rms(noise))
            mixed = np.clip(source.samples + noise, -0.99, 0.99).astype(np.float32)
            add_row(
                f"noise-under-snr{int(snr_db)}-{utterance}", set_name, mixed,
                language="en", reference=source.text, units=source.units, onset_s=source.onset_s,
                source={"asset": "librispeech", "utterance": utterance},
                mix={
                    "noise": "demand-ooffice-ch01",
                    "snr_db": snr_db,
                    "noise_offset_samples": (index * 13 + 5) * SAMPLE_RATE,
                    "seed": seed,
                    "speech_rms": round(speech_rms, 6),
                },
            )

    # (e) noise-only takes: one second of digital silence, then eight seconds of noise
    if wanted("noise-only"):
        slots = [
            ("office", "demand", -50.0), ("office", "demand", -43.0), ("office", "demand", -35.0),
            ("street", "demand", -50.0), ("street", "demand", -43.0), ("street", "demand", -35.0),
            ("cafeteria", "demand", -50.0), ("cafeteria", "demand", -43.0), ("cafeteria", "demand", -35.0),
            ("room", "pink", -50.0), ("room", "brown", -43.0), ("room", "pink", -35.0),
        ]
        for index, (kind, family, level_dbfs) in enumerate(slots):
            count = 8 * SAMPLE_RATE
            seed = 4100 + index
            if family == "demand":
                noise = slice_noise(
                    noise_sources[kind], offset=(index * 17 + 2) * SAMPLE_RATE, count=count
                )
                noise *= db_to_rms(level_dbfs) / max(1e-12, rms(noise))
            else:
                noise = synth_colored_noise(count, kind, level_dbfs, seed)
            samples = np.concatenate([np.zeros(SAMPLE_RATE, dtype=np.float32), noise.astype(np.float32)])
            tag = f"{kind}-{family}-{int(abs(level_dbfs))}dbfs"
            add_row(
                f"noise-only-{tag}", "noise-only", samples,
                language="en", reference="", units=[], onset_s=None,
                source={"asset": "demand" if family == "demand" else "synth", "kind": kind},
                mix={"level_dbfs": level_dbfs, "seed": seed, "silence_s": 1.0, "noise_s": 8.0},
                noise_span=(SAMPLE_RATE, len(samples)),
            )

    # (f) noise lead-in: three seconds of noise, then clean speech
    if wanted("noise-lead-in"):
        for index, utterance in enumerate(plan["noise_under_librispeech"]):
            source = component(utterance)
            kind = "office" if index % 2 == 0 else "street"
            level_dbfs = -40.0 if index % 2 == 0 else -45.0
            count = 3 * SAMPLE_RATE
            noise = slice_noise(
                noise_sources[kind], offset=(index * 23 + 7) * SAMPLE_RATE, count=count
            )
            noise *= db_to_rms(level_dbfs) / max(1e-12, rms(noise))
            samples = np.concatenate([noise.astype(np.float32), source.samples])
            units = shifted_units(source.units, 3.0)
            add_row(
                f"noise-lead-in-{kind}-{utterance}", "noise-lead-in", samples,
                language="en", reference=source.text, units=units,
                onset_s=round(source.onset_s + 3.0, 3),
                source={"asset": "librispeech", "utterance": utterance},
                mix={"noise": f"demand-{kind}", "level_dbfs": level_dbfs,
                     "noise_offset_samples": (index * 23 + 7) * SAMPLE_RATE, "lead_in_s": 3.0},
                noise_span=(0, 3 * SAMPLE_RATE),
            )

    # (g) the 36 mid-take pause takes
    if wanted("pause-36"):
        take_index = 0
        for lang_set, pairs in plan["pause"]["pairs"].items():
            for slot_index, ((a_id, b_id), slot) in enumerate(zip(pairs, plan["pause"]["slots"])):
                a = component(a_id)
                b = component(b_id)
                pause_kind, pause_s, spec_name, params = slot
                length = int(round(pause_s * SAMPLE_RATE))
                seed = 10_000 + take_index
                if pause_kind == "silence":
                    pause = np.zeros(length, dtype=np.float32)
                elif pause_kind == "room_tone":
                    pause = synth_colored_noise(length, params["color"], params["dbfs"], seed)
                elif pause_kind == "real_noise":
                    raw = slice_noise(
                        noise_sources["office"], offset=(take_index * 7 + 3) * SAMPLE_RATE, count=length
                    )
                    pause = apply_edge_fade(
                        raw * (db_to_rms(params["dbfs"]) / max(1e-12, rms(raw))), fade_ms=10.0
                    )
                elif pause_kind == "noise_under":
                    base = np.concatenate([a.samples, np.zeros(length, dtype=np.float32), b.samples])
                    raw = slice_noise(
                        noise_sources["office"], offset=(take_index * 11 + 5) * SAMPLE_RATE, count=len(base)
                    )
                    speech_rms = rms(np.concatenate([a.samples, b.samples]))
                    raw *= (speech_rms / (10.0 ** (params["snr_db"] / 20.0))) / max(1e-12, rms(raw))
                    samples = np.clip(base + raw, -0.99, 0.99).astype(np.float32)
                    pause = None
                else:
                    raise ValueError(pause_kind)
                if pause is not None:
                    samples = np.concatenate([a.samples, pause, b.samples]).astype(np.float32)
                a_end = len(a.samples)
                pause_end = a_end + length
                b_start = pause_end
                units = list(a.units) + shifted_units(b.units, b_start / SAMPLE_RATE)
                clip = f"pause-{lang_set}-{pause_kind}-p{int(pause_s)}s-{slot_index:02d}"
                add_row(
                    clip, "pause-36", samples,
                    language="en" if lang_set == "en" else a.language,
                    reference=(a.text + " " + b.text).strip(), units=units,
                    onset_s=a.onset_s,
                    source={"a": {"asset": "librispeech" if a.language == "en" else "fleurs_28", "id": a_id},
                            "b": {"asset": "librispeech" if b.language == "en" else "fleurs_28", "id": b_id}},
                    mix={"pause_kind": pause_kind, "pause_spec": spec_name, "pause_s": pause_s, "seed": seed},
                    pause={
                        "a_start_sample": 0,
                        "a_end_sample": a_end,
                        "pause_end_sample": pause_end,
                        "b_end_sample": len(samples),
                        "a_reference": a.text,
                        "b_reference": b.text,
                    },
                    noise_span=(a_end, pause_end),
                )
                take_index += 1

    # (i) Mandarin conversational speech: AliMeeting near-field headset takes
    if wanted("zh-conversation"):
        config = plan["zh_conversation"]
        near = root / "extracted" / "alimeeting" / "Eval_Ali" / "Eval_Ali_near"
        textgrids = sorted((near / "textgrid_dir").glob("*.TextGrid"))
        if not textgrids:
            raise FileNotFoundError(f"no AliMeeting near-field TextGrids under {near}; run `dictation prepare`")
        candidates: list[dict[str, Any]] = []
        for grid in textgrids:
            speaker = grid.stem
            for start, end, texts in pack_alimeeting_takes(
                parse_alimeeting_textgrid(grid),
                min_seconds=config["min_seconds"],
                max_seconds=config["max_seconds"],
            ):
                text = "".join(texts)
                if len(normalize_units(text)) < config["min_units"]:
                    continue
                candidates.append(
                    {
                        "speaker": speaker,
                        "start": start,
                        "end": end,
                        "text": text,
                        "code_switching": bool(re.search(r"[A-Za-z]{2,}", text)),
                    }
                )
        chosen = select_alimeeting_takes(
            candidates, max_takes=config["max_takes"], code_switch_min=config["code_switch_min"]
        )
        for take in chosen:
            speaker = take["speaker"]
            audio_source = near / "audio_dir" / f"{speaker}.wav"
            if not audio_source.exists():
                raise FileNotFoundError(f"missing AliMeeting near-field audio {audio_source}")
            pad = config["window_pad_s"]
            start_s = max(0.0, take["start"] - pad)
            end_s = take["end"] + pad
            clip = f"zh-conv-{speaker}-{int(round(take['start']))}s"
            cached = root / "components" / f"{clip}.wav"
            if force or not cached.exists():
                raw = decode_16k(
                    audio_source, af=f"atrim=start={start_s:.3f}:end={end_s:.3f},asetpts=PTS-STARTPTS"
                )
                write_wav(cached, raw)
            samples = read_wav(cached)
            units = align_units(
                cached, take["text"], "zh", root / "references" / f"{clip}.json", aligner
            )
            add_row(
                clip, "zh-conversation", samples,
                language="zh", reference=take["text"], units=units,
                onset_s=round(speech_onset(samples) + (take["start"] - start_s), 3),
                source={
                    "asset": "alimeeting_eval",
                    "kind": "near-field",
                    "speaker": speaker,
                    "meeting": speaker.split("_")[0],
                    "source_start_s": round(take["start"], 3),
                    "source_end_s": round(take["end"], 3),
                    "code_switching": take["code_switching"],
                },
            )

    # (h) the public Japanese podcast clip
    if wanted("ja-pekopeko-podcast") and podcast_audio is not None and podcast_vtt is not None:
        segment = root / "components" / "ja-pekopeko-podcast-s0.wav"
        if force or not segment.exists():
            write_wav(segment, decode_16k(podcast_audio, af="atrim=0:60"))
        samples = read_wav(segment)
        text = parse_vtt(podcast_vtt, keep_until_s=60.0)
        units = untimed_units(text)
        add_row(
            "ja-pekopeko-podcast-s0", "ja-pekopeko-podcast", samples,
            language="ja", reference=text, units=units, onset_s=speech_onset(samples),
            source={
                "asset": "ja_pekopeko_podcast",
                "segment": "0-60s",
                "subtitle_track": "reference.vtt (subtitle-multilingual data, Yuwp main checkout)",
            },
        )

    return rows


# MARK: - manifest


def clip_record(row: dict[str, Any], root: Path) -> dict[str, Any]:
    """The committed manifest record: clip definition, source ids and audio hash."""
    path = root / row["audio"]
    record = dict(row)
    record["audio_sha256"] = sha256_file(path)
    record["audio_bytes"] = path.stat().st_size
    return record


def write_clips(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )


def read_clips(path: Path = CLIPS_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_clips(rows: Iterable[dict[str, Any]], root: Path) -> None:
    for row in rows:
        path = root / row["audio"]
        if not path.exists():
            raise FileNotFoundError(f"missing clip audio {path}; run `dictation prepare`")
        if sha256_file(path) != row["audio_sha256"]:
            raise ValueError(f"clip audio changed since the manifest was written: {path}")


def plan_asset_summary(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {key: asset[key] for key in ("url", "sha256", "license") if key in asset}
        for name, asset in plan["assets"].items()
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# MARK: - prepare


def prepare(
    *,
    sets: list[str] | None,
    force: bool,
    check_only: bool,
    binary: Path | None,
    root_arg: Path | None,
    plan_path: Path = PLAN_PATH,
) -> int:
    """Fetch pinned public assets, build the clip audio and the committed manifest."""
    plan = load_plan(plan_path)
    root = resolve_root(root_arg)
    root.mkdir(parents=True, exist_ok=True)

    for name, asset in plan["assets"].items():
        if name in {"ja_pekopeko_podcast", "fleurs_28"}:
            # The podcast is a local-only m4a verified by build_clips; FLEURS audio
            # is read from the local Hugging Face cache with per-file hashes.
            continue
        if check_only:
            path = asset_path(root, asset)
            verify_asset(path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
            eprint(f"[dictation] {name}: ok")
            continue
        path = ensure_asset(root, asset, download=True)
        eprint(f"[dictation] {name}: {path}")
        if name == "librispeech":
            extract_archive(path, root / "extracted")
        elif name == "alimeeting_eval":
            # Near-field headset audio and its per-speaker TextGrids; the far-field
            # array audio is not needed and stays in the archive.
            extract_archive(
                path, root / "extracted" / "alimeeting",
                member_filters=("Eval_Ali_near/audio_dir/", "Eval_Ali_near/textgrid_dir/"),
            )
        elif asset.get("environment"):
            environment = asset["environment"]
            extract_archive(
                path, root / "extracted" / f"demand-{environment.lower()}", member_filters=("ch01.wav",)
            )

    if check_only:
        if CLIPS_PATH.exists():
            manifest = read_clips(CLIPS_PATH)
            verify_clips(manifest, root)
            eprint(f"[dictation] clips: {len(manifest)} audio hashes match {CLIPS_PATH.name} in {root}")
        return 0

    server: ScratchServer | None = None
    if binary is not None and binary.exists():
        server = ScratchServer(
            binary=binary,
            model=Path(plan["aligner_server_model"]).expanduser(),
            aligner_model=Path(plan["aligner_model"]).expanduser(),
            log_path=root / "work" / "aligner" / "server.log",
        )
        server.start()
    elif not CLIPS_PATH.exists():
        raise SystemExit("building the manifest needs a yuwp-asr binary for the forced aligner; build it first")
    else:
        eprint("[dictation] warning: no yuwp-asr binary; only already-aligned clips can be rebuilt")

    try:
        rows = build_clips(plan, root, sets=sets, force=force, aligner=server)
    finally:
        if server is not None:
            server.stop()

    records = [clip_record(row, root) for row in rows]
    if sets and CLIPS_PATH.exists():
        keep = [row for row in read_clips(CLIPS_PATH) if row["set"] not in sets]
        records = keep + records
    records.sort(key=lambda row: (row["set"], row["clip"]))
    write_clips(CLIPS_PATH, records)
    total = sum(row["duration_s"] for row in records) / 60.0
    by_set: dict[str, int] = {}
    for row in records:
        by_set[row["set"]] = by_set.get(row["set"], 0) + 1
    eprint(f"[dictation] {len(records)} clips, {total:.1f} min audio -> {CLIPS_PATH}")
    for name, count in sorted(by_set.items()):
        eprint(f"[dictation]   {name:24s} {count:3d}")
    return 0
