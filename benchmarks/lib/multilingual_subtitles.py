"""Long-form multilingual subtitle benchmark: transcript error and word timing
against human subtitles, through `yuwp-asr serve`.

    uv run benchmarks/cli.py asr multilingual-subtitles prepare
    uv run benchmarks/cli.py asr multilingual-subtitles run --run-id <id>
    uv run benchmarks/cli.py asr multilingual-subtitles score --run-id <id>

`prepare` downloads the pinned recordings and their human subtitle tracks into
the ignored data directory and verifies their SHA-256. `run` starts one scratch
server per system (never :7936), posts every recording with
`response_format=json&debug=true` and keeps the raw JSON, an SRT and the
wall-clock/memory record. `score` compares the outputs with the human cues.
The manifest, scoring rules and caveats are in
benchmarks/fixtures/subtitle-multilingual/README.md.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import html
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from .transcript_metrics import normalize_for_cer, normalize_for_wer

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "benchmarks" / "fixtures" / "subtitle-multilingual" / "manifest.json"
DATA_ROOT = REPO_ROOT / "benchmarks" / "data" / "subtitle-multilingual"
SERVER_BIN = REPO_ROOT / ".build" / "out" / "Products" / "Release" / "yuwp-asr"
MODELS = Path.home() / "Library" / "Application Support" / "Yuwp" / "models"
NEMOTRON = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--nativ-community--Nemotron-3.5-Transcribe-30B-A4B-EA-4bit"
    / "snapshots" / "c47153ca2ce4024d43e216b81e6db4f67b886545"
)
QWEN_17 = MODELS / "mlx-community--Qwen3-ASR-1.7B-bf16"
QWEN_06 = MODELS / "mlx-community--Qwen3-ASR-0.6B-bf16"
R2T2 = MODELS / "mlx-community--Confucius4-R2T2-8bit"
COHERE = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--CohereLabs--cohere-transcribe-2.0"
    / "snapshots" / "48365bd792a8542f8a833ee468c261106a9dc80d"
)
COHERE_NANO = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--CohereLabs--cohere-transcribe-2.0-nano"
    / "snapshots" / "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
)
ALIGNER = MODELS / "mlx-community--Qwen3-ForcedAligner-0.6B-8bit"

# Live model for batch-only Nemotron servers: the smallest streaming model.
SYSTEMS: dict[str, dict[str, Any]] = {
    "nemotron-native": {
        "label": "Nemotron + native CTC timestamps",
        "serve": ["--model", QWEN_06, "--batch-model", NEMOTRON, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "native"},
    },
    "nemotron-aligner": {
        "label": "Nemotron + Qwen3-ForcedAligner",
        "serve": ["--model", QWEN_06, "--batch-model", NEMOTRON, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "aligner"},
    },
    "qwen3-1.7b-aligner": {
        "label": "Qwen3-ASR 1.7B bf16 + aligner",
        "serve": ["--model", QWEN_17, "--aligner-model", ALIGNER],
        "fields": {},
    },
    "r2t2-8bit-aligner": {
        "label": "R2T2 8-bit + aligner",
        "serve": ["--model", R2T2, "--aligner-model", ALIGNER],
        "fields": {},
    },
    # Batch-only family with its own word timing heads.
    "cohere-2-native": {
        "label": "Cohere Transcribe 2 bf16 + native timestamps",
        "serve": ["--model", QWEN_06, "--batch-model", COHERE, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "native"},
    },
    "cohere-2-aligner": {
        "label": "Cohere Transcribe 2 bf16 + aligner",
        "serve": ["--model", QWEN_06, "--batch-model", COHERE, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "aligner"},
    },
    "cohere-nano-native": {
        "label": "Cohere Transcribe 2 Nano bf16 + native timestamps",
        "serve": ["--model", QWEN_06, "--batch-model", COHERE_NANO, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "native"},
    },
    "cohere-nano-aligner": {
        "label": "Cohere Transcribe 2 Nano bf16 + aligner",
        "serve": ["--model", QWEN_06, "--batch-model", COHERE_NANO, "--aligner-model", ALIGNER],
        "fields": {"timestamp_source": "aligner"},
    },
}

METRIC = {"en": "wer", "zh": "cer", "ja": "cer"}
# The default web client hits YouTube's bot check under repeated requests;
# the embedded player client still serves CC videos' formats and manual tracks.
YT_DLP_CLIENT = ["--extractor-args", "youtube:player_client=web_embedded"]
INSIDE_TOLERANCES = (0.25, 1.0)
GAP_MIN_SECONDS = 5.0
GAP_MARGIN_SECONDS = 1.0
MISSED_CUE_MARGIN = 0.5


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported manifest schema {manifest.get('schema_version')!r}")
    return manifest


def selected(manifest: dict[str, Any], languages: list[str] | None, ids: list[str] | None) -> list[dict[str, Any]]:
    recordings = manifest["recordings"]
    if languages:
        recordings = [r for r in recordings if r["language"] in languages]
    if ids:
        recordings = [r for r in recordings if r["id"] in ids]
    return recordings


# MARK: - Data


def recording_paths(data_root: Path, recording: dict[str, Any]) -> tuple[Path, Path]:
    directory = data_root / recording["id"]
    return directory / f"audio.{recording['audio']['ext']}", directory / "reference.vtt"


def prepare(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    failures = 0
    for recording in selected(manifest, args.language, args.id):
        audio, reference = recording_paths(args.data_root, recording)
        audio.parent.mkdir(parents=True, exist_ok=True)
        url = recording["url"]
        if not audio.exists():
            subprocess.run(
                ["yt-dlp", "-q", "--no-playlist", *YT_DLP_CLIENT, "-f", recording["audio"]["format_id"],
                 "-o", str(audio.with_suffix("")) + ".%(ext)s", url],
                check=True,
            )
        if not reference.exists():
            track = recording["reference"]["track"]
            stem = audio.parent / "reference"
            subprocess.run(
                ["yt-dlp", "-q", "--no-playlist", *YT_DLP_CLIENT, "--skip-download", "--write-subs",
                 "--no-write-auto-subs",
                 "--sub-langs", track, "--sub-format", "vtt", "-o", str(stem), url],
                check=True,
            )
            Path(f"{stem}.{track}.vtt").rename(reference)
        for label, path, expected in (
            ("audio", audio, recording["audio"].get("sha256")),
            ("reference", reference, recording["reference"].get("sha256")),
        ):
            actual = sha256_file(path)
            if args.print_hashes:
                print(f"{recording['id']} {label} {actual}")
            elif expected != actual:
                eprint(f"{recording['id']}: {label} sha256 {actual} != manifest {expected}")
                failures += 1
    if failures:
        eprint("Hash mismatches mean the upstream file changed; do not mix results across versions.")
    return 1 if failures else 0


# MARK: - Reference subtitles

_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")


def _seconds(text: str) -> float:
    match = _TIME.fullmatch(text.strip())
    if not match:
        raise ValueError(f"bad timestamp {text!r}")
    hours, minutes, seconds, millis = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000


@dataclass
class Cue:
    start: float
    end: float
    text: str


def parse_vtt(text: str) -> list[Cue]:
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [line for line in block.split("\n") if line.strip()]
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            continue
        start, end = lines[timing].split("-->")
        body = " ".join(lines[timing + 1:])
        cues.append(Cue(_seconds(start), _seconds(end.split()[0]), body))
    return cues


_ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|【[^】]*】|♪+|♫+")
_SPEAKER = re.compile(r"^(?:>>|-|–)\s*|(?<=\s)(?:>>)\s*")


def spoken_cue_text(text: str) -> str:
    """Human subtitle text without markup, annotations, or speaker turn markers."""
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = _ANNOTATION.sub(" ", text)
    text = _SPEAKER.sub(" ", text)
    # "NAME:" speaker labels at a line start (all caps Latin).
    text = re.sub(r"(?:^|\s)[A-Z][A-Z .'-]{1,30}:\s", " ", text)
    return " ".join(text.split())


def reference_cues(path: Path) -> list[Cue]:
    cues = []
    for cue in parse_vtt(path.read_text(encoding="utf-8")):
        spoken = spoken_cue_text(cue.text)
        if spoken and cue.end > cue.start:
            cues.append(Cue(cue.start, cue.end, spoken))
    return cues


# MARK: - Normalization and tokens

_T2S = None


def to_simplified(text: str) -> str:
    global _T2S
    if _T2S is None:
        import opencc  # opencc-python-reimplemented

        _T2S = opencc.OpenCC("t2s")
    return _T2S.convert(text)


def normalize(text: str, language: str) -> str:
    """Chinese folded to Simplified; `tokens` and the WER/CER scorer then apply
    transcript_metrics' NFKC (full-width -> half-width), casefold and
    punctuation/symbol removal. Identical for every system."""
    if language == "zh":
        text = to_simplified(text)
    return text


def tokens(text: str, language: str) -> list[str]:
    text = normalize(text, language)
    if METRIC[language] == "wer":
        return normalize_for_wer(text, strip_annotations=False).split()
    return list(normalize_for_cer(text, strip_annotations=False))


# MARK: - Serving


class Footprint:
    """phys_footprint of a process (MLX buffers live in unified memory and count here)."""

    class _RUsage(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]

    _libproc = ctypes.CDLL("/usr/lib/libproc.dylib")

    @classmethod
    def read(cls, pid: int) -> tuple[int, int]:
        """(current, lifetime max) footprint in bytes."""
        info = cls._RUsage()
        if cls._libproc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
            return 0, 0
        # rusage_info_v4: ri_phys_footprint is field 8, ri_lifetime_max_phys_footprint field 29 (1-based after uuid).
        return info.f7, info.f28


class PeakSampler:
    def __init__(self, pid: int, interval: float = 0.2) -> None:
        self.pid, self.interval, self.peak = pid, interval, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> PeakSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, Footprint.read(self.pid)[0])
            self._stop.wait(self.interval)


def free_port(start: int) -> int:
    for port in range(start, start + 200):
        if port == 7936:
            continue
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("no free scratch port")


def get_json(url: str, timeout: float = 5) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def post_multipart(url: str, file_path: Path, fields: dict[str, str]) -> bytes:
    boundary = f"yuwp-{uuid.uuid4().hex}"
    body = b"".join(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
        for name, value in fields.items()
    )
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_path.name}\"\r\n"
             "Content-Type: application/octet-stream\r\n\r\n").encode() + file_path.read_bytes()
    body += f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(request, timeout=4 * 3600) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        return error.read()


def srt(segments: list[dict[str, Any]]) -> str:
    def stamp(seconds: float) -> str:
        millis = int(round(seconds * 1000))
        return f"{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}"

    return "".join(
        f"{index}\n{stamp(s['start'])} --> {stamp(s['end'])}\n{s['text']}\n\n"
        for index, s in enumerate(segments, start=1)
    )


def run(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    recordings = selected(manifest, args.language, args.id)
    run_dir = args.data_root / "runs" / args.run_id
    systems = args.system or list(SYSTEMS)
    for name in systems:
        system = SYSTEMS[name]
        out = run_dir / name
        out.mkdir(parents=True, exist_ok=True)
        pending = [r for r in recordings if args.force or not (out / f"{r['id']}.json").exists()]
        if not pending:
            continue
        port = free_port(args.port)
        command = [str(args.server), "serve", "--transport", "http", "--host", "127.0.0.1", "--port", str(port),
                   *[str(part) for part in system["serve"]], *args.serve_arg]
        log = (out / "server.log").open("a")
        eprint(f"[{name}] {' '.join(command)}")
        started = time.perf_counter()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            info = None
            while time.perf_counter() - started < 900:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited; see {out / 'server.log'}")
                try:
                    info = get_json(f"http://127.0.0.1:{port}/v1/info")
                    if info.get("status") == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            load_seconds = time.perf_counter() - started
            (out / "info.json").write_text(json.dumps(info, indent=2))
            for recording in pending:
                audio, _ = recording_paths(args.data_root, recording)
                fields = {"response_format": "json", "debug": "true", **system["fields"]}
                if args.send_language:
                    fields["language"] = recording["language"]
                eprint(f"[{name}] {recording['id']} ({recording['duration_sec'] / 60:.1f} min)")
                before = Footprint.read(process.pid)[0]
                load_before = os.getloadavg()[0]
                with PeakSampler(process.pid) as sampler:
                    t0 = time.perf_counter()
                    raw = post_multipart(f"http://127.0.0.1:{port}/v1/audio/transcriptions", audio, fields)
                    wall = time.perf_counter() - t0
                payload = json.loads(raw)
                (out / f"{recording['id']}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
                if "segments" in payload:
                    (out / f"{recording['id']}.srt").write_text(srt(payload["segments"]))
                record = {
                    "recording": recording["id"], "system": name, "wall_seconds": wall,
                    "audio_seconds": payload.get("duration"), "load_seconds": load_seconds,
                    "footprint_before_bytes": before, "footprint_peak_bytes": sampler.peak,
                    "load_1m_before": load_before, "load_1m_after": os.getloadavg()[0],
                    "error": payload.get("error"),
                }
                with (out / "timing.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                eprint(f"[{name}]   wall {wall:.1f}s  rtf {wall / max(payload.get('duration') or 1, 1):.3f}  "
                       f"peak {sampler.peak / 2**30:.1f} GiB")
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
            log.close()
    return 0


# MARK: - Scoring


@dataclass
class HypToken:
    text: str
    start: float
    end: float


def hypothesis_tokens(payload: dict[str, Any], language: str) -> list[HypToken]:
    out: list[HypToken] = []
    for chunk in payload.get("debug", {}).get("chunks", []):
        for item in chunk.get("items", []):
            for token in tokens(item["text"], language):
                out.append(HypToken(token, item["start"], item["end"]))
    return out


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


@dataclass
class EditCounts:
    """Corpus C/S/D/I over transcript_metrics-normalized units (minimum edit
    distance; rapidfuzz's C++ Levenshtein instead of the pure-Python one, which
    is too slow for hour-long transcripts)."""

    reference_units: int = 0
    correct: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    def add(self, opcodes: Any, reference_units: int) -> None:
        self.reference_units += reference_units
        for op in opcodes:
            ref_span, hyp_span = op.src_end - op.src_start, op.dest_end - op.dest_start
            if op.tag == "equal":
                self.correct += ref_span
            elif op.tag == "replace":
                self.substitutions += ref_span
            elif op.tag == "delete":
                self.deletions += ref_span
            else:
                self.insertions += hyp_span

    def merge(self, other: EditCounts) -> None:
        for name in ("reference_units", "correct", "substitutions", "deletions", "insertions"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    @property
    def error_rate(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / max(self.reference_units, 1)

    def summary(self) -> dict[str, Any]:
        return {"reference_units": self.reference_units, "correct": self.correct,
                "substitutions": self.substitutions, "deletions": self.deletions,
                "insertions": self.insertions, "error_rate": self.error_rate}


@dataclass
class FileScore:
    recording: str
    language: str
    errors: EditCounts = field(default_factory=EditCounts)
    matched: int = 0
    reference_tokens: int = 0
    inside: dict[float, int] = field(default_factory=dict)
    onset_distance: list[float] = field(default_factory=list)
    offset_distance: list[float] = field(default_factory=list)
    cue_onset_error: list[float] = field(default_factory=list)
    cue_offset_error: list[float] = field(default_factory=list)
    gap_seconds: float = 0.0
    gap_tokens: int = 0
    gap_examples: list[str] = field(default_factory=list)
    cues: int = 0
    missed_cues: int = 0
    non_monotonic: int = 0
    segments: int = 0
    latin_segments: int = 0
    reference_fillers: int = 0
    hypothesis_fillers: int = 0


FILLERS = {
    "en": re.compile(r"\b(?:um+|uh+|erm|hmm+|mhm|mm+|ah|er)\b", re.IGNORECASE),
    "ja": re.compile(r"えー+|えっと|あのー|ええと|うーん|まあ|あー"),
    "zh": re.compile(r"嗯+|呃+|那个|就是说|然后呢"),
}


def count_fillers(text: str, language: str) -> int:
    """Hesitation fillers a verbatim transcript keeps and edited subtitles drop."""
    return len(FILLERS[language].findall(text))


def distance_outside(value: float, start: float, end: float) -> float:
    return max(0.0, start - value, value - end)


def score_file(recording: dict[str, Any], cues: list[Cue], payload: dict[str, Any]) -> FileScore:
    language = recording["language"]
    result = FileScore(recording["id"], language)
    ref: list[tuple[str, int]] = [(token, index) for index, cue in enumerate(cues)
                                  for token in tokens(cue.text, language)]
    ref_tokens = [t for t, _ in ref]
    result.errors.add(Levenshtein.opcodes(ref_tokens, tokens(payload.get("text", ""), language)), len(ref_tokens))

    hyp = hypothesis_tokens(payload, language)
    result.reference_tokens = len(ref)
    result.non_monotonic = sum(1 for a, b in zip(hyp, hyp[1:]) if b.start < a.start - 1e-6)
    alignment = [op for op in Levenshtein.opcodes(ref_tokens, [t.text for t in hyp]) if op.tag == "equal"]
    first_of_cue: dict[int, int] = {}
    last_of_cue: dict[int, int] = {}
    for index, (_, cue) in enumerate(ref):
        first_of_cue.setdefault(cue, index)
        last_of_cue[cue] = index
    inside = {tolerance: 0 for tolerance in INSIDE_TOLERANCES}
    for block in alignment:
        for offset in range(block.src_end - block.src_start):
            ref_index, hyp_index = block.src_start + offset, block.dest_start + offset
            cue = cues[ref[ref_index][1]]
            token = hyp[hyp_index]
            result.matched += 1
            onset = distance_outside(token.start, cue.start, cue.end)
            result.onset_distance.append(onset)
            result.offset_distance.append(distance_outside(token.end, cue.start, cue.end))
            for tolerance in INSIDE_TOLERANCES:
                inside[tolerance] += onset <= tolerance
            cue_index = ref[ref_index][1]
            if first_of_cue[cue_index] == ref_index:
                result.cue_onset_error.append(token.start - cue.start)
            if last_of_cue[cue_index] == ref_index:
                result.cue_offset_error.append(token.end - cue.end)
    result.inside = inside

    # Non-speech by the human track: gaps of 5 s or more between cues.
    duration = payload.get("duration") or recording["duration_sec"]
    edges = [(0.0, 0.0)] + [(c.start, c.end) for c in cues] + [(duration, duration)]
    covered_until = 0.0
    for start, end in edges:
        if start - covered_until >= GAP_MIN_SECONDS:
            lo, hi = covered_until + GAP_MARGIN_SECONDS, start - GAP_MARGIN_SECONDS
            result.gap_seconds += hi - lo
            words = [t for t in hyp if lo <= t.start <= hi]
            result.gap_tokens += len(words)
            if words and len(result.gap_examples) < 3:
                joiner = " " if language == "en" else ""
                result.gap_examples.append(f"{lo:.0f}-{hi:.0f}s: {joiner.join(t.text for t in words)[:80]}")
        covered_until = max(covered_until, end)

    # Drift: subtitle segments written mostly in Latin letters (a translation
    # into English on Chinese or Japanese audio).
    if language != "en":
        for segment in payload.get("segments", []):
            letters = [c for c in segment["text"] if c.isalpha()]
            if letters:
                result.segments += 1
                latin = sum(1 for c in letters if c.isascii())
                result.latin_segments += latin > len(letters) / 2
    else:
        result.segments = len(payload.get("segments", []))
    result.reference_fillers = count_fillers(" ".join(c.text for c in cues), language)
    result.hypothesis_fillers = count_fillers(payload.get("text", ""), language)

    starts = sorted(t.start for t in hyp)
    result.cues = len(cues)
    for cue in cues:
        lo = bisect.bisect_left(starts, cue.start - MISSED_CUE_MARGIN)
        if lo >= len(starts) or starts[lo] > cue.end + MISSED_CUE_MARGIN:
            result.missed_cues += 1
    return result


def score(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    recordings = selected(manifest, args.language, args.id)
    run_dir = args.data_root / "runs" / args.run_id
    systems = args.system or [s for s in SYSTEMS if (run_dir / s).exists()]
    cue_cache = {r["id"]: reference_cues(recording_paths(args.data_root, r)[1]) for r in recordings}
    rows: list[dict[str, Any]] = []
    for name in systems:
        timings = {}
        timing_path = run_dir / name / "timing.jsonl"
        if timing_path.exists():
            for line in timing_path.read_text().splitlines():
                record = json.loads(line)
                timings[record["recording"]] = record
        for recording in recordings:
            path = run_dir / name / f"{recording['id']}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            if payload.get("error"):
                eprint(f"{name}/{recording['id']}: {payload['error']}")
                continue
            file_score = score_file(recording, cue_cache[recording["id"]], payload)
            rows.append({"system": name, "recording": recording, "score": file_score,
                         "timing": timings.get(recording["id"], {})})
    summary = summarize(rows)
    report = render(summary, rows)
    print(report)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (run_dir / "report.md").write_text(report)
    return 0


def _stats(values: list[float]) -> dict[str, float | None]:
    absolute = [abs(v) for v in values]
    return {
        "n": len(values),
        "median_abs": statistics.median(absolute) if absolute else None,
        "p90_abs": percentile(absolute, 0.9),
        "median_signed": statistics.median(values) if values else None,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for row in rows:
        score_ = row["score"]
        key = f"{row['system']}|{score_.language}"
        group = summary.setdefault(key, {
            "system": row["system"], "language": score_.language,
            "errors": EditCounts(), "files": [],
            "matched": 0, "reference_tokens": 0, "inside": {t: 0 for t in INSIDE_TOLERANCES},
            "onset": [], "offset": [], "cue_onset": [], "cue_offset": [],
            "gap_seconds": 0.0, "gap_tokens": 0, "cues": 0, "missed_cues": 0, "non_monotonic": 0,
            "wall": 0.0, "audio": 0.0, "peak": 0, "load": None,
        })
        group["errors"].merge(score_.errors)
        group["matched"] += score_.matched
        group["reference_tokens"] += score_.reference_tokens
        for tolerance in INSIDE_TOLERANCES:
            group["inside"][tolerance] += score_.inside[tolerance]
        group["onset"] += score_.onset_distance
        group["offset"] += score_.offset_distance
        group["cue_onset"] += score_.cue_onset_error
        group["cue_offset"] += score_.cue_offset_error
        group["gap_seconds"] += score_.gap_seconds
        group["gap_tokens"] += score_.gap_tokens
        group["cues"] += score_.cues
        group["missed_cues"] += score_.missed_cues
        group["non_monotonic"] += score_.non_monotonic
        timing = row["timing"]
        group["wall"] += timing.get("wall_seconds") or 0
        group["audio"] += timing.get("audio_seconds") or row["recording"]["duration_sec"]
        group["peak"] = max(group["peak"], timing.get("footprint_peak_bytes") or 0)
        group["load"] = timing.get("load_seconds", group["load"])
        group["files"].append({
            "recording": score_.recording,
            "error_rate": score_.errors.error_rate,
            "inside_0.25": score_.inside[0.25] / max(score_.matched, 1),
            "cue_onset_median_abs": _stats(score_.cue_onset_error)["median_abs"],
            "gap_tokens": score_.gap_tokens, "gap_examples": score_.gap_examples,
            "missed_cues": score_.missed_cues, "cues": score_.cues,
            "counts": score_.errors.summary(),
            "latin_segments": score_.latin_segments, "segments": score_.segments,
            "reference_fillers": score_.reference_fillers, "hypothesis_fillers": score_.hypothesis_fillers,
            "rtf": (timing.get("wall_seconds") or 0) / max(timing.get("audio_seconds") or 1, 1),
        })
    out = {}
    for key, group in summary.items():
        out[key] = {
            "system": group["system"], "language": group["language"],
            "metric": METRIC[group["language"]], **group["errors"].summary(),
            "matched_share": group["matched"] / max(group["reference_tokens"], 1),
            **{f"inside_{t}": group["inside"][t] / max(group["matched"], 1) for t in INSIDE_TOLERANCES},
            "token_onset_outside": _stats(group["onset"]),
            "token_offset_outside": _stats(group["offset"]),
            "cue_onset_error": _stats(group["cue_onset"]),
            "cue_offset_error": _stats(group["cue_offset"]),
            "gap_seconds": group["gap_seconds"], "gap_tokens": group["gap_tokens"],
            "gap_tokens_per_minute": group["gap_tokens"] / max(group["gap_seconds"] / 60, 1e-9),
            "missed_cue_share": group["missed_cues"] / max(group["cues"], 1),
            "non_monotonic": group["non_monotonic"],
            "latin_segment_share": sum(f["latin_segments"] for f in group["files"])
            / max(sum(f["segments"] for f in group["files"]), 1),
            "reference_fillers": sum(f["reference_fillers"] for f in group["files"]),
            "hypothesis_fillers": sum(f["hypothesis_fillers"] for f in group["files"]),
            "rtf": group["wall"] / max(group["audio"], 1e-9), "audio_minutes": group["audio"] / 60,
            "peak_footprint_gib": group["peak"] / 2**30, "load_seconds": group["load"],
            "files": group["files"],
        }
    return out


def render(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    def fmt(value: float | None, digits: int = 2) -> str:
        return "–" if value is None else f"{value:.{digits}f}"

    lines: list[str] = []
    for language in ("en", "zh", "ja"):
        groups = [g for g in summary.values() if g["language"] == language]
        if not groups:
            continue
        metric = METRIC[language].upper()
        minutes = max(g["audio_minutes"] for g in groups)
        lines += [f"\n### {language} ({minutes:.0f} min)\n",
                  f"| System | {metric} | matched | onset in cue ±0.25 s | ±1 s | word onset outside cue med / p90 (s) "
                  f"| cue onset err med / p90 / bias (s) | cue offset err med / p90 / bias (s) | missed cues "
                  f"| words in ≥5 s gaps (/min) | wall/audio | peak GiB |",
                  "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
        for g in groups:
            on, off = g["cue_onset_error"], g["cue_offset_error"]
            lines.append(
                f"| {SYSTEMS.get(g['system'], {}).get('label', g['system'])} | {g['error_rate'] * 100:.2f}% "
                f"| {g['matched_share'] * 100:.0f}% | {g['inside_0.25'] * 100:.1f}% | {g['inside_1.0'] * 100:.1f}% "
                f"| {fmt(g['token_onset_outside']['median_abs'])} / {fmt(g['token_onset_outside']['p90_abs'])} "
                f"| {fmt(on['median_abs'])} / {fmt(on['p90_abs'])} / {fmt(on['median_signed'])} "
                f"| {fmt(off['median_abs'])} / {fmt(off['p90_abs'])} / {fmt(off['median_signed'])} "
                f"| {g['missed_cue_share'] * 100:.1f}% | {g['gap_tokens']} ({fmt(g['gap_tokens_per_minute'], 1)}) "
                f"| {fmt(g['rtf'], 3)} | {fmt(g['peak_footprint_gib'], 1)} |"
            )
    lines.append("\n### Transcript error breakdown\n")
    lines.append("| Language | System | error | sub / del / ins (of ref units) | fillers ref → hyp | mostly-Latin segments |")
    lines.append("| :-- | :-- | --: | --: | --: | --: |")
    for g in summary.values():
        units = max(g["reference_units"], 1)
        drift = "–" if g["language"] == "en" else f"{g['latin_segment_share'] * 100:.1f}%"
        lines.append(
            f"| {g['language']} | {g['system']} | {g['error_rate'] * 100:.2f}% "
            f"| {g['substitutions'] / units * 100:.2f}% / {g['deletions'] / units * 100:.2f}% / "
            f"{g['insertions'] / units * 100:.2f}% | {g['reference_fillers']} → {g['hypothesis_fillers']} "
            f"| {drift} |"
        )
    lines.append("\n### Per file\n")
    lines.append("| System | Recording | error | S / D / I | onset in cue ±0.25 s | cue onset err med (s) | missed cues "
                 "| gap words | Latin segments | wall/audio |")
    lines.append("| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |")
    for g in summary.values():
        for f in g["files"]:
            c = f["counts"]
            lines.append(
                f"| {g['system']} | {f['recording']} | {f['error_rate'] * 100:.2f}% "
                f"| {c['substitutions']} / {c['deletions']} / {c['insertions']} | {f['inside_0.25'] * 100:.1f}% "
                f"| {fmt(f['cue_onset_median_abs'])} | {f['missed_cues']}/{f['cues']} | {f['gap_tokens']} "
                f"| {f['latin_segments']}/{f['segments']} | {fmt(f['rtf'], 3)} |"
            )
    return "\n".join(lines) + "\n"


# MARK: - CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "score"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", type=Path, default=MANIFEST)
        command.add_argument("--data-root", type=Path, default=DATA_ROOT)
        command.add_argument("--language", action="append", choices=list(METRIC))
        command.add_argument("--id", action="append", help="recording id (repeatable)")
        if name == "prepare":
            command.add_argument("--print-hashes", action="store_true", help="print hashes instead of verifying")
        else:
            command.add_argument("--run-id", required=True)
            command.add_argument("--system", action="append", choices=list(SYSTEMS))
        if name == "run":
            command.add_argument("--server", type=Path, default=SERVER_BIN)
            command.add_argument("--port", type=int, default=7961, help="first scratch port to try (never 7936)")
            command.add_argument("--serve-arg", action="append", default=[], help="extra `serve` argument")
            command.add_argument("--force", action="store_true", help="rerun recordings that already have output")
            command.add_argument("--send-language", action="store_true",
                                 help="send each recording's language as the request's `language` field")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "prepare":
        if not shutil.which("yt-dlp"):
            eprint("yt-dlp is required")
            return 1
        return prepare(args)
    if args.command == "run":
        return run(args)
    return score(args)
