"""Engine adapters for the dictation replay harness.

Each adapter feeds the same prepared WAVs through one live dictation pipeline and
returns the shared step timeline from `dictation_metrics`:

- `oppi-cohere`: Oppi's phone pipeline through YuwpKit's `dictation-replay live`
  CLI (formerly CohereBench: `Sources/dictation-replay/main.swift`, engine
  `Sources/CohereKit/` at https://github.com/duh17/yuwp-kit). The yuwp-kit ref is
  exported with `git -C <kit checkout> archive <ref>` into a scratch dir under the
  benchmark data root (the kit checkout is never touched), then built with
  `swift build -c release`. The products are kept in the build cache
  (`dictation_buildcache`), keyed by the kit commit, the swift build flags and the
  toolchain, so a second run at the same commit builds nothing. CohereKit's
  metallibs and Silero model ship inside its SwiftPM resource bundle
  (`YuwpKit_CohereKit.bundle`) next to the executable. Oppi needs a converted
  packed model, so `dictation-replay convert` builds one from the official
  full-precision snapshot inside the run's scratch dir; it is deleted when the run
  ends and its conversion time is recorded. When `--silero-probs` names
  `vad-bench vad-probs` output (`dictation_silero`), each decoded step also
  carries the Silero speech probability of its newest 0.5 s and of its window.
  `--remote host[:N]` copies that binary, its resource bundle and the lane's audio
  to the other Mac and runs lanes there over ssh; the converted model goes to a
  content-named directory there that later runs reuse. Its step rows and summaries
  come back as JSON and merge with the local lanes per clip.
  A sweep (`run_variants`) runs several settings over the same clips in one
  dictation-replay process per lane, loading the model once, when the yuwp-kit
  ref's dictation-replay has `--variant`, and one process per setting otherwise.
  A ref that yuwp-kit does not have is resolved in the old oppi clone instead;
  an oppi commit before baf61343e still builds its `CohereBench` with the old
  `xcodebuild` path and runs it with its `Cohere.metallib`.
- `yuwp-stream`: Yuwp's own server dictation route (`POST
  /v1/audio/transcriptions/stream` -> feed -> `DELETE`) on a scratch
  `yuwp-asr serve --transport http` on a free port (never 7936). One config per
  model role pair, every one with the Cohere 2B stop pass: `r2t2` is today's
  default (R2T2 8-bit live), `cohere-nano` runs Cohere Nano live and
  `cohere-2b` runs Cohere 2B live (live and stop pass on one loaded model).
  `--binary` picks the yuwp-asr build, e.g. the installed app's
  `/Applications/Yuwp.app/Contents/MacOS/yuwp-asr` as a baseline. The run records
  the server's peak physical footprint (`vmmap --summary` at shutdown, the
  kernel's lifetime peak; it leaves out CohereKit's memory-mapped weights, so
  CohereKit's own resident figure from the server log is recorded beside it), its
  RSS, and each clip's stop-to-final wall time.
- `apple-speech` / `apple-dictation`: Apple's on-device SpeechAnalyzer with
  SpeechTranscriber / DictationTranscriber, set up as Oppi's Apple path sets it up
  (`benchmarks/apple-speech/main.swift`, built with `swiftc` into the scratch dir).
  Audio is fed in 100 ms chunks paced to the wall clock, like a microphone, and
  `stop_ms` is the wall time from the end of the audio to the last finalized result
  after `finalizeAndFinishThroughEndOfInput`. A variant's flags (`--dictionary
  <file>`) go to the CLI, which sets them as the analyzer's contextual strings.

The adapters report `audio_end_sample` as the audio position at the end of the
chunk whose response produced the step, so every derived latency is in audio
time. Only `step_ms` describes the machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import requests

from . import dictation_buildcache, dictation_silero
from .dictation_buildcache import BuildCache, CachedBuild
from .dictation_lanes import (
    Lane,
    Remote,
    RemoteUnavailable,
    ensure_remote_dir,
    merge_lane_results,
    plan_lanes,
    quote,
    remote_reachable,
    rsync_pull,
    rsync_push,
    ssh_popen,
    ssh_script,
)
from .dictation_metrics import SAMPLE_RATE, STEP_ROW_FIELDS, Step
from .dictation_paths import REPO_ROOT

# Local clones: yuwp-kit carries dictation-replay; old refs before oppi baf61343e still have CohereBench.
YUWP_KIT_REPO = Path.home() / "workspace" / "yuwp-kit"
OPPI_REPO = Path.home() / "workspace" / "oppi"
YUWP_MODELS = Path.home() / "Library" / "Application Support" / "Yuwp" / "models"
R2T2_LIVE = YUWP_MODELS / "mlx-community--Confucius4-R2T2-8bit"
QWEN3_ALIGNER = YUWP_MODELS / "mlx-community--Qwen3-ForcedAligner-0.6B-8bit"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
COHERE_2B = "models--CohereLabs--cohere-transcribe-2.0"
COHERE_NANO = "models--CohereLabs--cohere-transcribe-2.0-nano"
FORBIDDEN_PORT = 7936
# yuwp-stream configs: live model, and the Cohere 2B stop pass for all of them.
YUWP_STREAM_CONFIGS = ("r2t2", "cohere-nano", "cohere-2b")
CHUNK_MS = 100
# One scratch directory per run label on the remote Mac: binary, its resource bundle
# and the audio that run needs. Removed when the run ends, success or failure.
REMOTE_SCRATCH_PARENT = "yuwp-bench/dictation-lane"
# Converted models on the remote Mac, one directory per content digest, kept across
# runs (the newest few; see `ensure_remote_dir`).
REMOTE_MODEL_CACHE = "yuwp-bench/dictation-cache"


def resolve_source(ref: str) -> tuple[Path, str, str]:
    """Resolve `ref` in yuwp-kit first, then the old oppi clone: (repo, sha, source)."""
    for repo, source in ((YUWP_KIT_REPO, "yuwp-kit"), (OPPI_REPO, "oppi")):
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"{ref}^{{commit}}"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return repo, result.stdout.strip(), source
    raise SystemExit(f"cannot resolve {ref!r} in {YUWP_KIT_REPO} or {OPPI_REPO}")


def macos_version(value: str) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", value)
    return tuple(int(number) for number in numbers[:2])


def binary_min_macos(binary: Path) -> str | None:
    """The `minos` the Mach-O binary was built for, from its load commands."""
    listing = subprocess.run(
        ["otool", "-l", str(binary)], capture_output=True, text=True, check=False
    ).stdout
    for block in listing.split("cmd LC_BUILD_VERSION")[1:]:
        match = re.search(r"^\s*minos\s+([\d.]+)", block, re.MULTILINE)
        if match:
            return match.group(1)
    return None


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def hf_snapshot(repo_dir: str) -> Path:
    """Newest snapshot of a Hugging Face cache repo directory."""
    snapshots = sorted((HF_HUB / repo_dir / "snapshots").iterdir(), key=lambda path: path.stat().st_mtime)
    if not snapshots:
        raise FileNotFoundError(f"no snapshot in {HF_HUB / repo_dir / 'snapshots'}")
    return snapshots[-1]


def pick_port() -> int:
    """A free loopback port, never the app's own server port."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        if port != FORBIDDEN_PORT:
            return port


def host_load() -> dict[str, Any]:
    """Other GPU work on this Mac, recorded in the run metadata."""
    try:
        listing = subprocess.run(
            ["ps", "-Ao", "pid,pcpu,comm"], check=True, capture_output=True, text=True
        ).stdout.splitlines()[1:]
    except subprocess.SubprocessError:
        listing = []
    busy = []
    for line in listing:
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        pid, cpu, command = parts
        if re.search(r"omlx|lada|mlx_server|yuwp-asr|llama|vllm|ollama", command, re.IGNORECASE):
            busy.append({"pid": int(pid), "cpu": float(cpu), "command": Path(command).name})
    load = os.getloadavg()
    return {
        "gpu_processes": busy,
        "load_avg": [round(value, 2) for value in load],
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# MARK: - scratch yuwp-asr server


@dataclass
class ScratchServer:
    """A `yuwp-asr serve` child process on its own port and log."""

    binary: Path
    model: Path
    log_path: Path
    batch_model: Path | None = None
    aligner_model: Path | None = None
    env_extra: dict[str, str] = field(default_factory=dict)
    port: int = 0
    process: subprocess.Popen[bytes] | None = None
    memory: dict[str, Any] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def start(self) -> None:
        self.port = pick_port()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(self.binary), "serve",
            "--model", str(self.model),
            "--transport", "http",
            "--port", str(self.port),
            "--host", "127.0.0.1",
        ]
        if self.batch_model is not None:
            command += ["--batch-model", str(self.batch_model), "--keep-loaded", str(self.batch_model)]
        if self.aligner_model is not None:
            command += ["--aligner-model", str(self.aligner_model)]
        env = {**os.environ, **self.env_extra}
        log = self.log_path.open("wb")
        eprint(f"[dictation] {self.log_path.parent.name}: {' '.join(command)}")
        self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        self.wait_ready()

    def wait_ready(self, timeout_s: float = 600.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_error: str | None = None
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"yuwp-asr exited with {self.process.returncode}; see {self.log_path}"
                )
            try:
                response = requests.get(f"{self.base_url}/v1/info", timeout=2)
                if response.status_code == 200:
                    return response.json()
            except requests.RequestException as error:
                last_error = str(error)
            time.sleep(0.25)
        raise TimeoutError(f"server on {self.port} not ready: {last_error}")

    def peak_memory(self) -> dict[str, Any] | None:
        """The server's memory at shutdown. `vmmap --summary` gives the kernel's lifetime peak
        physical footprint, which counts MLX's GPU buffers but not clean file-backed pages, so
        CohereKit's memory-mapped weights are missing from it (and from vmmap's `mapped file`
        pages), so CohereKit's own resident figure from the server log is recorded beside it.
        `ps` RSS is recorded too."""
        if self.process is None or self.process.poll() is not None:
            return None
        pid = str(self.process.pid)
        memory: dict[str, Any] = {
            "source": "vmmap --summary physical footprint peak; CohereKit resident from the server log; ps rss",
        }
        summary = subprocess.run(
            ["vmmap", "--summary", pid], capture_output=True, text=True, check=False
        ).stdout
        match = re.search(r"Physical footprint \(peak\):\s+([\d.]+)([KMG])", summary)
        if match:
            unit = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}[match.group(2)]
            memory["peak_phys_footprint_gb"] = round(float(match.group(1)) * unit / 1e9, 2)
        # CohereKit maps its weights into Metal buffers that neither figure counts; it logs
        # its own resident bytes per loaded model.
        cohere = re.findall(r"\[Cohere\] Loaded .* \(([\d.]+) GB resident", self.log_path.read_text(errors="replace"))
        if cohere:
            memory["cohere_resident_gb"] = round(sum(float(value) for value in cohere), 2)
        rss = subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True, check=False).stdout
        if rss.strip():
            memory["rss_at_stop_gb"] = round(int(rss) * 1024 / 1e9, 2)
        return memory

    def stop(self) -> None:
        if self.process is None:
            return
        self.memory = self.peak_memory()
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=10)
        self.process = None


def force_align(server: ScratchServer, wav_path: Path, text: str, language: str | None) -> list[dict[str, Any]]:
    """Reference word times from the server's forced aligner (no ASR: the text is given)."""
    # `text` is a supplied transcript: the aligner times it and no ASR runs.
    # `timestamp_granularities[]=word` is what makes verbose_json carry `words`.
    fields: list[tuple[str, str]] = [
        ("text", text),
        ("response_format", "verbose_json"),
        ("timestamp_source", "aligner"),
        ("timestamp_granularities[]", "word"),
    ]
    if language:
        fields.append(("language", language))
    with wav_path.open("rb") as handle:
        response = requests.post(
            f"{server.base_url}/v1/audio/transcriptions",
            data=fields,
            files={"file": (wav_path.name, handle, "audio/wav")},
            timeout=600,
        )
    response.raise_for_status()
    payload = response.json()
    words = payload.get("words") or []
    if not words:
        raise RuntimeError(f"no forced-alignment words for {wav_path.name}: {json.dumps(payload)[:400]}")
    return [
        {"word": str(word["word"]), "start": float(word["start"]), "end": float(word["end"])}
        for word in words
    ]


# MARK: - engine specs


@dataclass(frozen=True)
class EngineSpec:
    key: str
    kind: str
    config: str = ""

    @property
    def label(self) -> str:
        return f"{self.kind}/{self.config}" if self.config else self.kind


# Engine kind -> the transcriber `apple-speech-bench --transcriber` runs.
APPLE_KINDS = {"apple-speech": "speech", "apple-dictation": "dictation"}
# The locale the Apple engines run; takes in another language are left out of their runs.
APPLE_LOCALE = "en-US"
APPLE_LANGUAGE = "en"
APPLE_BENCH_SOURCE = Path(__file__).resolve().parents[1] / "apple-speech" / "main.swift"
# The oppi commit whose Apple dictation settings `main.swift` copies.
APPLE_OPPI_MIRROR = "14bd6df9c9a0d7447259443cc30e3a1036636c0a"


def parse_engine(spec: str) -> EngineSpec:
    name, _, config = spec.partition(":")
    if name == "oppi-cohere":
        return EngineSpec(key="oppi-cohere", kind="oppi-cohere")
    if name in APPLE_KINDS and not config:
        return EngineSpec(key=name, kind=name)
    if name == "yuwp-stream":
        config = config or "r2t2"
        if config not in YUWP_STREAM_CONFIGS:
            raise ValueError(f"unknown yuwp-stream config: {config}")
        return EngineSpec(key=f"yuwp-stream/{config}", kind="yuwp-stream", config=config)
    raise ValueError(f"unknown engine: {spec}")


# MARK: - variants

# Starts with a letter or digit, so a name is never `.` or `..` (dictation-replay writes a directory by it).
VARIANT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# dictation-replay flags whose value is a file on the Mac that runs the harness, which another Mac lacks.
LOCAL_FILE_FLAGS = frozenset({"--silero-probs", "--silero-model", "--dictionary"})


@dataclass(frozen=True)
class Variant:
    """One setting of a sweep: a name (it ends up in a label and a directory) and dictation-replay flags."""

    name: str
    args: tuple[str, ...] = ()


def parse_variant(value: str) -> Variant:
    """`NAME=FLAGS`, e.g. `w08=--veto-step-ctc-window 0.8`; `NAME=` is the shared settings alone."""
    name, separator, flags = value.partition("=")
    if not separator or not VARIANT_NAME.fullmatch(name):
        raise ValueError(
            f"--variant {value!r}: use NAME=FLAGS with a name of letters, digits, dot, dash or "
            "underscore that starts with a letter or digit"
        )
    return Variant(name=name, args=tuple(shlex.split(flags)))


def names_local_files(bench_args: Sequence[str], variants: Sequence[Variant]) -> bool:
    """Whether a setting points dictation-replay at a file that exists on this Mac only."""
    flags = [*bench_args, *(arg for variant in variants for arg in variant.args)]
    return any(flag in LOCAL_FILE_FLAGS for flag in flags)


def parse_variants(values: Sequence[str] | None) -> list[Variant]:
    variants = [parse_variant(value) for value in values or ()]
    names = [variant.name for variant in variants]
    if len(set(names)) != len(names):
        raise ValueError(f"--variant names must be distinct, got {', '.join(names)}")
    return variants


# MARK: - oppi-cohere


@dataclass
class OppiCohereEngine:
    """Oppi's phone pipeline via yuwp-kit's `dictation-replay live`, built once per kit commit and toolchain."""

    scratch: Path
    oppi_ref: str  # yuwp-kit git ref
    live_root: Path
    label: str
    remote: Remote | None = None
    # A default remote gives way when the second Mac cannot take the run; one the caller
    # named does not.
    remote_optional: bool = False
    silero_probs: dict[str, list[float]] | None = None
    silero_path: Path | None = None
    bench_args: list[str] = field(default_factory=list)

    metadata: dict[str, Any] = field(default_factory=dict)
    binary: Path | None = None
    metallib: Path | None = None
    resource_bundles: list[Path] = field(default_factory=list)
    model_dir: Path | None = None
    supports_preferred: bool = False
    summary_has_final_text: bool = False
    supports_evidence: bool = False
    supports_chunk_ms: bool = False
    supports_variants: bool = False
    # Clip id -> host label ("local" or the remote host), for run rows and
    # so a determinism rerun keeps each clip on the Mac that ran it.
    clip_hosts: dict[str, str] = field(default_factory=dict)
    _lane_by_clip: dict[str, int] = field(default_factory=dict)
    _remote_root: str | None = None
    _remote_model: str | None = None
    _remote_audio: set[str] = field(default_factory=set)
    _remote_audio_bytes: int = 0
    _converted: bool = False

    def prepare(self) -> dict[str, Any]:
        repo, sha, source = resolve_source(self.oppi_ref)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._drop_unreachable_remote()
        if source == "yuwp-kit":
            toolchain = dictation_buildcache.toolchain()
            args = None
        else:
            toolchain = dictation_buildcache.oppi_toolchain()
            args = dictation_buildcache.OPPI_BUILD_ARGS
        key = dictation_buildcache.build_key(sha, toolchain, args)
        cache = BuildCache(self.live_root / "cache" / "oppi-cohere")
        build = cache.lookup(key)
        hit = build is not None
        export_seconds = build_seconds = 0.0
        if build is None:
            with cache.building(
                on_wait=lambda: eprint(f"[dictation] oppi-cohere: another run is building {key}; waiting for it")
            ):
                # A run that missed first may have finished the build while this one waited.
                build = cache.lookup(key)
                hit = build is not None
                if build is None:
                    build, export_seconds, build_seconds = self._build(
                        repo, sha, key, source, toolchain, cache
                    )
        eprint(f"[dictation] oppi-cohere: build {key} {'cached' if hit else 'built'}")
        self.binary = build.binary
        self.metallib = build.metallib
        self.resource_bundles = build.bundles
        # The CLI changes between refs: `--preferred en,zh,ja` (the language-split
        # final pass) lands after some candidate branches, so drive only what the
        # ref actually parses.
        capabilities = build.capabilities
        self.supports_preferred = capabilities["preferred"]
        self.summary_has_final_text = capabilities["final_text"]
        self.supports_evidence = capabilities["evidence"]
        self.supports_chunk_ms = capabilities["chunk_ms"]
        self.supports_variants = capabilities["variants"]

        conversion_start = time.monotonic()
        self.model_dir = self.scratch / f"model-{sha[:9]}"
        if self.model_dir.exists():
            shutil.rmtree(self.model_dir)
        convert_log = self.scratch / "convert.log"
        snapshot = hf_snapshot(COHERE_NANO)
        with convert_log.open("wb") as log:
            subprocess.run(
                [str(self.binary), "convert", str(snapshot), str(self.model_dir)],
                check=True, stdout=log, stderr=subprocess.STDOUT,
            )
        # The converter copies the snapshot's files, and in a Hugging Face cache
        # those are symlinks into ../../blobs. From a scratch dir they dangle, so
        # materialize the JSON files the engine reads at load.
        for path in sorted(self.model_dir.rglob("*")):
            if not path.is_symlink():
                continue
            source = snapshot / path.relative_to(self.model_dir)
            if not source.exists():
                continue
            path.unlink()
            shutil.copy2(source.resolve(), path)
        self._converted = True
        conversion_seconds = time.monotonic() - conversion_start

        self.metadata = {
            "engine": "oppi-cohere",
            "ref": self.oppi_ref,
            "sha": sha,
            "build_cache": "hit" if hit else "miss",
            "build_key": key,
            "toolchain": toolchain,
            "export_s": round(export_seconds, 1),
            "build_s": round(build_seconds, 1),
            "conversion_s": round(conversion_seconds, 1),
            "model": "cohere-transcribe-2.0-nano (official snapshot, converted to nano8 in scratch)",
            "snapshot": str(hf_snapshot(COHERE_NANO)),
            "mode": "clean",
            "preferred": ["en", "zh", "ja"] if self.supports_preferred else None,
            "preferred_note": None if self.supports_preferred else
            "this yuwp-kit ref's dictation-replay has no --preferred flag; the run omits it and the "
            "stop pass uses the session language only",
            "summary_final_source": "final_text" if self.summary_has_final_text else "final_batch_text",
            "language": None,
            "speech_gate": "default (RMS 0.003, two-slice opening)",
            "chunk_ms": 100 if self.supports_chunk_ms else 160,
            "chunk_ms_note": (
                None if self.supports_chunk_ms else
                "dictation-replay has no chunk-size flag at this yuwp-kit ref; the CLI feeds 160 ms steps "
                "(the app's tap size is 100 ms)"
            ),
            "step_evidence": self.supports_evidence,
            "bench_args": self.bench_args,
            "silero_probs": (
                {"path": str(self.silero_path), **dictation_silero.describe(self.silero_probs)}
                if self.silero_probs is not None and self.silero_path is not None else None
            ),
        }
        self._attach_remote()
        return self.metadata

    def _drop_unreachable_remote(self) -> None:
        """A default remote that does not answer ssh is dropped before anything is built."""
        if self.remote is not None and self.remote_optional and not remote_reachable(self.remote.host):
            eprint(f"[dictation] {self.remote.host} is not reachable over ssh; running on this Mac only")
            self.remote = None

    def _attach_remote(self) -> None:
        """Copy what the other Mac needs. A default remote that cannot take the run gives way to
        this Mac alone; one the caller named fails the run."""
        if self.remote is None:
            return
        try:
            self.metadata["remote"] = self._prepare_remote()
        except (RemoteUnavailable, subprocess.CalledProcessError) as error:
            if not self.remote_optional:
                if isinstance(error, RemoteUnavailable):
                    raise SystemExit(str(error)) from error
                raise
            eprint(f"[dictation] {self.remote.host}: {error}; running on this Mac only")
            self._cleanup_remote()
            self.remote = None

    @staticmethod
    def _capabilities(bench_source: str) -> dict[str, bool]:
        return {
            "preferred": '"--preferred"' in bench_source,
            "final_text": "let final_text: String" in bench_source,
            "evidence": '"--evidence"' in bench_source,
            "chunk_ms": '"--chunk-ms"' in bench_source,
            "variants": '"--variant"' in bench_source,
        }

    def _export(self, repo: Path, sha: str, marker: str) -> tuple[Path, float]:
        start = time.monotonic()
        export_dir = self.scratch / f"src-{sha[:9]}"
        if not (export_dir / marker).exists():
            export_dir.mkdir(parents=True, exist_ok=True)
            archive = subprocess.Popen(
                ["git", "-C", str(repo), "archive", sha], stdout=subprocess.PIPE
            )
            assert archive.stdout is not None
            subprocess.run(["tar", "-x", "-C", str(export_dir)], stdin=archive.stdout, check=True)
            archive.wait()
            if archive.returncode:
                raise RuntimeError(f"git archive {sha} failed")
        return export_dir, time.monotonic() - start

    def _build(
        self, repo: Path, sha: str, key: str, source: str, toolchain: str, cache: BuildCache
    ) -> tuple[CachedBuild, float, float]:
        """Export the ref, build its CLI and cache the products."""
        if source == "oppi":
            return self._build_oppi(repo, sha, key, toolchain, cache)
        return self._build_kit(repo, sha, key, toolchain, cache)

    def _build_kit(
        self, repo: Path, sha: str, key: str, toolchain: str, cache: BuildCache
    ) -> tuple[CachedBuild, float, float]:
        """Export the yuwp-kit commit, build dictation-replay and cache the products."""
        export_dir, export_seconds = self._export(repo, sha, "Sources/dictation-replay/main.swift")
        main_swift = export_dir / "Sources" / "dictation-replay" / "main.swift"
        capabilities = self._capabilities(main_swift.read_text())
        build_start = time.monotonic()
        with (self.scratch / "build.log").open("wb") as log:
            subprocess.run(
                dictation_buildcache.swift_build_command(),
                cwd=export_dir, check=True, stdout=log, stderr=subprocess.STDOUT,
            )
        bin_path = Path(
            subprocess.run(
                dictation_buildcache.bin_path_command(),
                cwd=export_dir, check=True, capture_output=True, text=True,
            ).stdout.strip()
        )
        build_seconds = time.monotonic() - build_start
        build = cache.publish(
            key,
            bin_path,
            {
                "sha": sha,
                "ref": self.oppi_ref,
                "binary": "dictation-replay",
                "toolchain": toolchain,
                "capabilities": capabilities,
                "export_s": round(export_seconds, 1),
                "build_s": round(build_seconds, 1),
            },
            product_names=dictation_buildcache.PRODUCTS,
        )
        return build, export_seconds, time.monotonic() - build_start

    def _build_oppi(
        self, repo: Path, sha: str, key: str, toolchain: str, cache: BuildCache
    ) -> tuple[CachedBuild, float, float]:
        """Export an old oppi commit, build its CohereBench with xcodebuild and cache the products."""
        export_dir, export_seconds = self._export(repo, sha, "clients/apple/CohereBench/main.swift")
        apple_dir = export_dir / "clients" / "apple"
        main_swift = apple_dir / "CohereBench" / "main.swift"
        if not main_swift.exists():
            raise SystemExit(
                f"oppi ref {sha[:9]} has no CohereBench (deleted at baf61343e); use a yuwp-kit ref"
            )
        capabilities = self._capabilities(main_swift.read_text())
        build_start = time.monotonic()
        derived = self.scratch / f"derived-{sha[:9]}"
        with (self.scratch / "build.log").open("wb") as log:
            subprocess.run(
                ["bash", "scripts/generate-project.sh"],
                cwd=apple_dir, check=True, stdout=log, stderr=subprocess.STDOUT,
            )
            subprocess.run(
                dictation_buildcache.xcodebuild_command(apple_dir / "Oppi.xcodeproj", derived),
                check=True, stdout=log, stderr=subprocess.STDOUT,
            )
        build_seconds = time.monotonic() - build_start
        build = cache.publish(
            key,
            derived / "Build" / "Products" / "Release",
            {
                "sha": sha,
                "ref": self.oppi_ref,
                "binary": "CohereBench",
                "toolchain": toolchain,
                "capabilities": capabilities,
                "export_s": round(export_seconds, 1),
                "build_s": round(build_seconds, 1),
            },
            product_names=dictation_buildcache.OPPI_PRODUCTS,
        )
        return build, export_seconds, time.monotonic() - build_start

    def cleanup(self) -> None:
        """Delete the converted model, the scratch export and the remote scratch.

        Only the official full-precision snapshot and the build cache stay on disk;
        the packed model and the exported checkout are rebuilt when a run needs them.
        The remote scratch goes away on success and failure alike; the remote copy of
        the converted model stays for the next run.
        """
        self._cleanup_remote()
        if self._converted and self.model_dir is not None and self.model_dir.exists():
            shutil.rmtree(self.model_dir)
        for pattern in ("src-*", "derived-*", "live-shard*", "live-remote*"):
            for path in self.scratch.glob(pattern):
                shutil.rmtree(path, ignore_errors=True)

    def run(
        self,
        clips: Iterable[dict[str, Any]],
        *,
        manifest_path: Path,
        jobs: int = 1,
    ) -> dict[str, tuple[list[Step], dict[str, Any]]]:
        """Run every clip through dictation-replay, split across local and remote lanes.

        Each lane is a normal dictation-replay process on the same binary and converted
        model, with its own manifest, output directory and logs. A remote lane runs
        that process on the other Mac over ssh and brings its step rows back as
        JSON, then results merge per clip, so callers see exactly what one solo
        process would return.
        """
        return self._run(clips, manifest_path=manifest_path, jobs=jobs)[None]

    def run_variants(
        self,
        clips: Iterable[dict[str, Any]],
        *,
        manifest_path: Path,
        jobs: int = 1,
        variants: Sequence[Variant],
    ) -> dict[str, dict[str, tuple[list[Step], dict[str, Any]]]]:
        """Run every clip once per variant: variant name -> what `run` returns for that setting.

        With a dictation-replay that has `--variant`, each lane loads the model once and
        makes one pass per variant. An older yuwp-kit ref's dictation-replay takes one
        setting per process, so each variant gets its own run on the same build and model.
        """
        clip_list = list(clips)
        if self.supports_variants:
            return self._run(clip_list, manifest_path=manifest_path, jobs=jobs, variants=variants)
        eprint("[dictation] this yuwp-kit ref's dictation-replay has no --variant flag: one process per setting")
        return {
            variant.name: self._run(
                clip_list, manifest_path=manifest_path, jobs=jobs, extra_args=variant.args
            )[None]
            for variant in variants
        }

    def _run(
        self,
        clips: Iterable[dict[str, Any]],
        *,
        manifest_path: Path,
        jobs: int,
        variants: Sequence[Variant] = (),
        extra_args: Sequence[str] = (),
    ) -> dict[str | None, dict[str, tuple[list[Step], dict[str, Any]]]]:
        """One pass over the lanes: results per variant name (None without variants)."""
        if self.binary is None or self.model_dir is None:
            raise RuntimeError("prepare() must run before run()")
        clip_list = list(clips)
        local_jobs = max(0 if self.remote is not None else 1, min(jobs, len(clip_list) or 1))
        lanes = plan_lanes(
            clip_list,
            local_jobs=local_jobs,
            remote=self.remote,
            assignments=self._lane_by_clip or None,
        )
        multiple = sum(1 for lane in lanes if lane.clips) > 1
        plans: list[dict[str, Any]] = []
        for lane in lanes:
            if not lane.clips:
                continue
            if lane.host is None:
                if multiple:
                    shard_manifest = manifest_path.with_name(
                        f"{manifest_path.stem}-shard{lane.index}{manifest_path.suffix}"
                    )
                    out_dir = self.scratch / f"live-shard{lane.index}"
                    suffix = f"-shard{lane.index}"
                else:
                    shard_manifest = manifest_path
                    out_dir = self.scratch / "live"
                    suffix = ""
                plans.append(
                    self._plan_shard(
                        list(lane.clips), shard_manifest, out_dir, suffix, lane.index, variants, extra_args
                    )
                )
            else:
                plans.append(self._plan_remote_shard(lane, variants, extra_args))
        self._lane_by_clip.update({clip["clip"]: lane.index for lane in lanes for clip in lane.clips})
        self.clip_hosts = {clip["clip"]: lane.label for lane in lanes for clip in lane.clips}
        remote_clips = [clip for lane in lanes if lane.host is not None for clip in lane.clips]
        if remote_clips:
            self._push_remote_audio(remote_clips)
        self._execute(plans)
        for plan in plans:
            if plan.get("remote"):
                rsync_pull(plan["host"], plan["remote_out_dir"], plan["out_dir"])
        # The remote processes have exited: drop their pid files so cleanup never
        # signals a pid the system has reused. A failed run keeps them for cleanup.
        remote_hosts = {plan["host"] for plan in plans if plan.get("remote")}
        for host in remote_hosts:
            ssh_script(
                host,
                f"rm -f {quote(self._remote_root_required())}/out/*.pid",
                check=False,
            )

        results: dict[str | None, dict[str, tuple[list[Step], dict[str, Any]]]] = {}
        for name in [variant.name for variant in variants] or [None]:
            results_by_lane: dict[int, dict[str, tuple[list[Step], dict[str, Any]]]] = {}
            for plan in plans:
                # dictation-replay writes step rows per clip and prints one summary row per
                # clip (and variant) to stdout, which the run log holds.
                summaries = read_cohere_summaries(plan["run_log"], name)
                steps_dir = plan["out_dir"] if name is None else plan["out_dir"] / name
                lane_results: dict[str, tuple[list[Step], dict[str, Any]]] = {}
                for clip in plan["clips"]:
                    path = steps_dir / f"{clip['clip']}.jsonl"
                    if not path.exists():
                        raise FileNotFoundError(
                            f"dictation-replay wrote no steps for {clip['clip']} ({path})"
                        )
                    if clip["clip"] not in summaries:
                        raise RuntimeError(
                            f"dictation-replay printed no summary for {clip['clip']} in {plan['run_log']}"
                        )
                    steps = read_cohere_steps(path)
                    if self.silero_probs is not None:
                        dictation_silero.attach(steps, self.silero_probs, clip["clip"])
                    lane_results[clip["clip"]] = (steps, cohere_clip_meta(summaries[clip["clip"]]))
                results_by_lane[plan["lane"]] = lane_results
            results[name] = merge_lane_results(lanes, results_by_lane)
        if len(plans) > 1:
            for plan in plans:
                plan["manifest"].unlink(missing_ok=True)
        self.metadata["shards"] = self.metadata.get("shards") or [
            {
                "lane": plan["lane"],
                "host": plan.get("host") or "local",
                "clips": len(plan["clips"]),
                "seconds": plan.get("seconds"),
            }
            for plan in plans
        ]
        return results

    # MARK: - remote lane

    def _prepare_remote(self) -> dict[str, Any]:
        """Copy the built binary and its resource bundle to the other Mac and make sure it has the model.

        The build stays on this Mac when the remote macOS meets the binary's
        minimum; a remote build from a `git archive` export is not done here. The
        converted model lives in a directory named by its content digest, copied only
        when the remote does not have that one yet.
        """
        if self.remote is None or self.binary is None:
            raise RuntimeError("prepare() must build the local artifacts before the remote copy")
        if self.model_dir is None:
            raise RuntimeError("prepare() must convert the model before the remote copy")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", self.label):
            raise RemoteUnavailable(
                f"--label {self.label!r} is not a directory name; use letters, digits, dot, "
                "dash or underscore for a remote run"
            )
        probe = ssh_script(
            self.remote.host,
            'printf "%s\\n" "$HOME"\nsw_vers -productVersion\nuname -m',
            capture_output=True,
        )
        lines = probe.stdout.strip().splitlines()
        if not lines:
            raise RuntimeError(f"ssh {self.remote.host} printed no home directory")
        home = lines[0]
        macos = lines[1] if len(lines) > 1 else "unknown"
        machine = lines[2] if len(lines) > 2 else "unknown"
        minimum = binary_min_macos(self.binary)
        if minimum is not None and macos != "unknown" and macos_version(macos) < macos_version(minimum):
            raise RemoteUnavailable(
                f"dictation-replay needs macOS {minimum} but {self.remote.host} runs {macos}; "
                "build dictation-replay on that Mac instead of copying this one"
            )
        root = f"{home}/{REMOTE_SCRATCH_PARENT}/{self.label}"
        self._remote_root = root
        ssh_script(
            self.remote.host,
            "\n".join(
                ["set -eu", f"rm -rf {quote(root)}"]
                + [f"mkdir -p {quote(root + '/' + part)}" for part in ("bin", "audio", "manifests", "out")]
            ),
        )
        copy_start = time.monotonic()
        copied = [self.binary, *([self.metallib] if self.metallib is not None else []), *self.resource_bundles]
        rsync_push(self.remote.host, copied, f"{root}/bin")
        copied_bytes = self.binary.stat().st_size + (
            self.metallib.stat().st_size if self.metallib is not None else 0
        ) + sum(
            path.stat().st_size for bundle in self.resource_bundles
            for path in bundle.rglob("*") if path.is_file()
        )
        digest = dictation_buildcache.tree_digest(self.model_dir)
        self._remote_model = f"{home}/{REMOTE_MODEL_CACHE}/model-{digest[:16]}"
        model_cached = ensure_remote_dir(self.remote.host, self.model_dir, self._remote_model)
        if not model_cached:
            copied_bytes += sum(path.stat().st_size for path in self.model_dir.rglob("*") if path.is_file())
        eprint(
            f"[dictation] {self.remote.host}: copied {copied_bytes / 1e6:.0f} MB to {root} "
            f"in {time.monotonic() - copy_start:.1f}s (model {'cached' if model_cached else 'copied'})"
        )
        return {
            "host": self.remote.host,
            "shards": self.remote.shards,
            "scratch": root,
            "macos": macos,
            "machine": machine,
            "binary_min_macos": minimum,
            "copied_mb": round(copied_bytes / 1e6, 1),
            "model_cache": "hit" if model_cached else "miss",
        }

    def _remote_root_required(self) -> str:
        if self._remote_root is None:
            raise RuntimeError("the remote scratch is not prepared")
        return self._remote_root

    def _push_remote_audio(self, clips: Sequence[dict[str, Any]]) -> None:
        """Copy only the WAVs these lanes need, never the whole clip set."""
        if self.remote is None:
            return
        root = self._remote_root_required()
        pending = [clip for clip in clips if clip["audio_path"].name not in self._remote_audio]
        if not pending:
            return
        parents = {clip["audio_path"].parent for clip in pending}
        if len(parents) != 1:
            raise RuntimeError(
                f"remote audio must share one directory, got {sorted(str(path) for path in parents)}"
            )
        listing = self.scratch / "remote-audio-files.txt"
        listing.write_text("\n".join(sorted({clip["audio_path"].name for clip in pending})) + "\n")
        rsync_push(self.remote.host, [parents.pop()], f"{root}/audio", files_from=listing)
        self._remote_audio.update(clip["audio_path"].name for clip in pending)
        self._remote_audio_bytes += sum(clip["audio_path"].stat().st_size for clip in pending)
        self.metadata.setdefault("remote", {})["audio_mb"] = round(
            self._remote_audio_bytes / 1e6, 1
        )

    def _plan_remote_shard(
        self, lane: Lane, variants: Sequence[Variant], extra_args: Sequence[str]
    ) -> dict[str, Any]:
        if (
            self.remote is None
            or self.binary is None
            or self._remote_model is None
        ):
            raise RuntimeError("prepare() must run before run()")
        root = self._remote_root_required()
        clips = list(lane.clips)
        local_manifest = self.scratch / f"remote-manifest-lane{lane.index}.jsonl"
        rows = [
            json.dumps(
                {
                    "id": clip["clip"],
                    "audio": f"{root}/audio/{clip['audio_path'].name}",
                    "language": None,
                }
            )
            for clip in clips
        ]
        local_manifest.write_text("\n".join(rows) + "\n")
        rsync_push(self.remote.host, [local_manifest], f"{root}/manifests")
        remote_out = f"{root}/out/shard{lane.index}"
        command = self._live_command(
            binary=f"{root}/bin/{self.binary.name}",
            model=self._remote_model,
            manifest=f"{root}/manifests/{local_manifest.name}",
            out_dir=remote_out,
            metallib=f"{root}/bin/Cohere.metallib" if self.metallib is not None else None,
            variants=variants,
            extra_args=extra_args,
        )
        eprint(f"[dictation] {self.remote.host}: {' '.join(command)}")
        return {
            "remote": True,
            "host": self.remote.host,
            "lane": lane.index,
            "clips": clips,
            "manifest": local_manifest,
            "out_dir": self.scratch / f"live-remote{lane.index}",
            "remote_out_dir": remote_out,
            "pid_file": f"{root}/out/shard{lane.index}.pid",
            "run_log": self.scratch / f"live-remote{lane.index}.stdout.log",
            "error_log": self.scratch / f"live-remote{lane.index}.stderr.log",
            "command": command,
        }

    def _cleanup_remote(self) -> None:
        if self.remote is None or self._remote_root is None:
            return
        root = self._remote_root
        self._remote_root = None
        script = "\n".join(
            [
                "set -u",
                f"for pid_file in {quote(root)}/out/*.pid; do",
                '  [ -f "$pid_file" ] || continue',
                '  kill "$(cat "$pid_file")" 2>/dev/null || true',
                "done",
                f"rm -rf {quote(root)}",
            ]
        )
        try:
            ssh_script(self.remote.host, script, check=False)
        except OSError as error:
            eprint(f"[dictation] {self.remote.host}: could not remove {root}: {error}")

    def _live_command(
        self,
        *,
        binary: str | Path,
        model: str | Path,
        manifest: str | Path,
        out_dir: str | Path,
        metallib: str | Path | None = None,
        variants: Sequence[Variant] = (),
        extra_args: Sequence[str] = (),
    ) -> list[str]:
        command = [str(binary), "live", str(model), str(manifest), "--mode", "clean"]
        if self.supports_preferred:
            command += ["--preferred", "en,zh,ja"]
        if self.supports_chunk_ms:
            command += ["--chunk-ms", "100"]
        if self.supports_evidence:
            command += ["--evidence"]
        # The setting flags before the first --variant are every variant's base.
        command += [*self.bench_args, *extra_args]
        for variant in variants:
            command += ["--variant", variant.name, *variant.args]
        command += ["--out-dir", str(out_dir)]
        if metallib is not None:
            command += ["--metallib", str(metallib)]
        return command

    def _plan_shard(
        self,
        clips: list[dict[str, Any]],
        manifest_path: Path,
        out_dir: Path,
        suffix: str,
        lane: int,
        variants: Sequence[Variant],
        extra_args: Sequence[str],
    ) -> dict[str, Any]:
        if self.binary is None or self.model_dir is None:
            raise RuntimeError("prepare() must run before run()")
        rows = [
            json.dumps({"id": clip["clip"], "audio": str(clip["audio_path"]), "language": None})
            for clip in clips
        ]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("\n".join(rows) + "\n")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        run_log = self.scratch / f"live-{manifest_path.stem}{suffix}.stdout.log"
        error_log = self.scratch / f"live-{manifest_path.stem}{suffix}.stderr.log"
        command = self._live_command(
            binary=self.binary,
            model=self.model_dir,
            manifest=manifest_path,
            out_dir=out_dir,
            metallib=self.metallib,
            variants=variants,
            extra_args=extra_args,
        )
        eprint(f"[dictation] {' '.join(command)}")
        return {
            "remote": False,
            "host": None,
            "lane": lane,
            "clips": clips,
            "manifest": manifest_path,
            "out_dir": out_dir,
            "run_log": run_log,
            "error_log": error_log,
            "command": command,
        }

    @staticmethod
    def _execute(plans: list[dict[str, Any]]) -> None:
        running = []
        failures: list[tuple[dict[str, Any], int]] = []
        try:
            for plan in plans:
                # dictation-replay prints one summary row per clip to stdout and progress and
                # errors to stderr. They must stay in separate files: sharing one stream
                # interleaves stderr mid-JSON and corrupts the summaries.
                stdout = plan["run_log"].open("wb")
                stderr = plan["error_log"].open("wb")
                started = time.monotonic()
                if plan.get("remote"):
                    # Write the pid before `exec`, so cleanup can stop a hung remote
                    # process before it removes the scratch directory.
                    script = "\n".join(
                        [
                            "set -eu",
                            f"mkdir -p {quote(plan['remote_out_dir'])}",
                            f"printf '%s\\n' $$ > {quote(plan['pid_file'])}",
                            f"exec {shlex.join(plan['command'])}",
                        ]
                    )
                    process = ssh_popen(plan["host"], script, stdout=stdout, stderr=stderr)
                else:
                    process = subprocess.Popen(plan["command"], stdout=stdout, stderr=stderr)
                running.append((plan, process, stdout, stderr, started))
            for plan, process, stdout, stderr, started in running:
                code = process.wait()
                plan["seconds"] = round(time.monotonic() - started, 1)
                stdout.close()
                stderr.close()
                if code != 0:
                    failures.append((plan, code))
        finally:
            for _plan, process, stdout, stderr, _started in running:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                stdout.close()
                stderr.close()
        if failures:
            plan, code = failures[0]
            raise subprocess.CalledProcessError(code, plan["command"])


def read_cohere_summaries(log_path: Path, variant: str | None = None) -> dict[str, dict[str, Any]]:
    """The per-clip summary rows dictation-replay prints to stdout, for one variant (None: a run without)."""
    summaries: dict[str, dict[str, Any]] = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == "summary" and row.get("id") and row.get("variant") == variant:
            summaries[row["id"]] = row
    return summaries


def read_cohere_steps(path: Path) -> list[Step]:
    """dictation-replay live step rows -> the shared step schema, keeping its evidence fields."""
    steps: list[Step] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") != "step":
            continue
        steps.append(
            Step(
                step=int(row["step"]),
                audio_end_sample=int(row["audio_end_sample"]),
                audio_end_s=row["audio_end_sample"] / 16000.0,
                committed_text=row.get("committed_text") or "",
                active_text=row.get("active_text") or "",
                decoded=bool(row.get("decoded", False)),
                at_cap=row.get("at_cap"),
                forced=None,
                step_ms=float(row.get("step_ms") or 0.0),
                # dictation-replay may add per-step evidence such as mean_logprob,
                # blank_fraction, slice_rms or noise_floor_rms; keep whatever the
                # ref emits without this adapter knowing the field names.
                extra={key: value for key, value in row.items() if key not in STEP_ROW_FIELDS},
            )
        )
    steps.sort(key=lambda step: step.step)
    return steps


def cohere_clip_meta(summary: dict[str, Any]) -> dict[str, Any]:
    # Refs before the language-split final pass report only `final_batch_text`.
    final_text = summary.get("final_text") or summary.get("final_batch_text") or ""
    final_seconds = summary.get("final_proc_s")
    if final_seconds is None:
        final_seconds = summary.get("batch_proc_s")
    return {
        "live_text": summary.get("live_text") or "",
        "final_text": final_text,
        "stop_ms": float(final_seconds or 0.0) * 1000.0,
        "engine_steps": summary.get("steps_count"),
        "decodes": summary.get("decode_count"),
        "step_p50_ms": summary.get("step_p50_ms"),
        "step_p99_ms": summary.get("step_p99_ms"),
        # Refs with `--pause-pass` report the passes each take ran (absent before).
        "pause_passes": summary.get("pause_pass_count"),
        "pause_pass_failures": summary.get("pause_pass_failures"),
        "raw_summary": {
            key: summary.get(key)
            for key in (
                "live_committed_text", "live_active_text", "live_text", "finalize_text",
                "final_batch_text", "final_text", "final_segment_languages", "steps_coalesced",
                "first_committed_audio_sec", "step_p50_ms", "step_p99_ms",
            )
        },
    }


# MARK: - apple


@dataclass
class AppleSpeechEngine:
    """Apple's on-device SpeechAnalyzer through `apple-speech-bench`, as Oppi's Apple path runs it."""

    spec: EngineSpec
    scratch: Path
    chunk_ms: int = CHUNK_MS

    binary: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def prepare(self) -> dict[str, Any]:
        digest = sha256_file(APPLE_BENCH_SOURCE)[:16]
        self.binary = self.scratch / f"apple-speech-bench-{digest}"
        build_s = 0.0
        if not self.binary.exists():
            self.scratch.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            subprocess.run(
                ["xcrun", "swiftc", "-O", "-swift-version", "6", "-o", str(self.binary), str(APPLE_BENCH_SOURCE)],
                check=True,
            )
            build_s = round(time.monotonic() - started, 1)
        self.metadata = {
            "engine": self.spec.kind,
            "transcriber": {"speech": "SpeechTranscriber", "dictation": "DictationTranscriber"}[
                APPLE_KINDS[self.spec.kind]
            ],
            "preset": {
                "speech": "transcriptionOptions [], reportingOptions [.volatileResults], attributeOptions []",
                "dictation": ".progressiveLongDictation",
            }[APPLE_KINDS[self.spec.kind]],
            "analyzer_options": "priority .userInitiated, modelRetention .processLifetime",
            "locale": APPLE_LOCALE,
            "oppi_mirror": APPLE_OPPI_MIRROR,
            "source_sha256": sha256_file(APPLE_BENCH_SOURCE),
            "build_s": build_s,
            "macos": subprocess.run(
                ["sw_vers", "-productVersion"], check=True, capture_output=True, text=True
            ).stdout.strip(),
            "chunk_ms": self.chunk_ms,
            "realtime": True,
            "stop_ms": "end of real-time audio -> results drained after finalizeAndFinishThroughEndOfInput",
        }
        return self.metadata

    def cleanup(self) -> None:
        pass

    def run(
        self, clips: Iterable[dict[str, Any]], *, manifest_path: Path, jobs: int = 1
    ) -> dict[str, tuple[list[Step], dict[str, Any]]]:
        return self.run_variants(clips, manifest_path=manifest_path, jobs=jobs, variants=[Variant("base")])["base"]

    def run_variants(
        self,
        clips: Iterable[dict[str, Any]],
        *,
        manifest_path: Path,
        jobs: int = 1,
        variants: Sequence[Variant],
    ) -> dict[str, dict[str, tuple[list[Step], dict[str, Any]]]]:
        """Every clip under every variant, split over `jobs` CLI processes that run at once."""
        if self.binary is None:
            raise RuntimeError("prepare() must run before run()")
        clip_list = list(clips)
        shards = [clip_list[index::jobs] for index in range(max(1, jobs))]
        plans = []
        for index, shard in enumerate(shard for shard in shards if shard):
            manifest = manifest_path.with_name(f"{manifest_path.stem}-shard{index}{manifest_path.suffix}")
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("".join(
                json.dumps({"id": clip["clip"], "audio": str(clip["audio_path"])}) + "\n" for clip in shard
            ))
            out_dir = self.scratch / f"out-{manifest_path.stem}-shard{index}"
            shutil.rmtree(out_dir, ignore_errors=True)
            command = [str(self.binary), "--transcriber", APPLE_KINDS[self.spec.kind], "--locale", APPLE_LOCALE,
                       "--manifest", str(manifest), "--out", str(out_dir), "--chunk-ms", str(self.chunk_ms)]
            for variant in variants:
                command += ["--variant", variant.name, *variant.args]
            eprint(f"[dictation] {' '.join(command)}")
            log = (self.scratch / f"{manifest_path.stem}-shard{index}.stderr.log").open("wb")
            plans.append((out_dir, shard, subprocess.Popen(command, stderr=log), log))
        failed = []
        try:
            for _out_dir, _shard, process, log in plans:
                if process.wait() != 0:
                    failed.append(process.args)
                log.close()
        finally:
            for _out_dir, _shard, process, log in plans:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                log.close()
        if failed:
            raise subprocess.CalledProcessError(1, failed[0])
        results: dict[str, dict[str, tuple[list[Step], dict[str, Any]]]] = {}
        for variant in variants:
            per_clip: dict[str, tuple[list[Step], dict[str, Any]]] = {}
            for out_dir, _shard, _process, _log in plans:
                for line in (out_dir / f"{variant.name}.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    per_clip[row["id"]] = apple_clip_result(row)
            missing = [clip["clip"] for clip in clip_list if clip["clip"] not in per_clip]
            if missing:
                raise RuntimeError(f"apple-speech-bench wrote no {variant.name} row for {missing[0]}")
            results[variant.name] = per_clip
        self.metadata["set_context"] = {
            variant: dict(sorted(Counter(meta["set_context"] for _steps, meta in per_clip.values()).items()))
            for variant, per_clip in results.items()
        }
        return results


def apple_clip_result(row: dict[str, Any]) -> tuple[list[Step], dict[str, Any]]:
    """One `apple-speech-bench` summary row -> the shared step timeline and clip meta."""
    if row.get("error"):
        raise RuntimeError(f"apple-speech-bench failed on {row['id']}: {row['error']}")
    steps = [
        Step(
            step=int(step["step"]),
            audio_end_sample=int(step["audio_end_sample"]),
            audio_end_s=step["audio_end_sample"] / SAMPLE_RATE,
            committed_text=step["committed_text"],
            active_text=step["active_text"],
            decoded=True,
            at_cap=None,
            forced=None,
            step_ms=0.0,
            extra={"is_final": step["is_final"]},
        )
        for step in row["steps"]
    ]
    return steps, {
        "live_text": row["live_text"],
        "final_text": row["final_text"],
        "stop_ms": float(row["stop_ms"]),
        "late_ms": row.get("late_ms"),
        "set_context": row["set_context"],
        "context_phrases": row.get("context_phrases"),
    }


# MARK: - yuwp-stream


@dataclass
class YuwpStreamEngine:
    """Yuwp's HTTP stream route on a scratch server."""

    spec: EngineSpec
    binary: Path
    scratch: Path
    realtime: bool = False
    chunk_ms: int = CHUNK_MS
    clip_timeout_s: float = 240.0

    server: ScratchServer | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def prepare(self) -> dict[str, Any]:
        batch = hf_snapshot(COHERE_2B)
        model = {
            "r2t2": R2T2_LIVE,
            "cohere-nano": hf_snapshot(COHERE_NANO),
            "cohere-2b": batch,
        }[self.spec.config]
        self.server = ScratchServer(
            binary=self.binary,
            model=model,
            batch_model=batch,
            aligner_model=QWEN3_ALIGNER if QWEN3_ALIGNER.exists() else None,
            log_path=self.scratch / "server.log",
        )
        self.server.start()
        info = requests.get(f"{self.server.base_url}/v1/info", timeout=10).json()
        self.metadata = {
            "engine": "yuwp-stream",
            "config": self.spec.config,
            "binary": recorded_binary_path(self.binary),
            "binary_version": binary_version(self.binary),
            "binary_sha256": sha256_file(self.binary),
            "server": self.server.base_url,
            "roles": info.get("roles"),
            "chunk_ms": self.chunk_ms,
            "realtime": self.realtime,
            "model": str(model),
            "batch_model": str(batch),
            "stop_pass": "batch role (Cohere Transcribe 2) on every take",
        }
        return self.metadata

    def cleanup(self) -> None:
        if self.server is not None:
            self.server.stop()
            # The run's metadata is this same dict, scored after cleanup: the peak covers
            # every clip and the determinism rerun.
            self.metadata["server_memory"] = self.server.memory

    def run(self, clips: Iterable[dict[str, Any]], *, manifest_path: Path) -> dict[str, tuple[list[Step], dict[str, Any]]]:
        if self.server is None:
            raise RuntimeError("prepare() must run before run()")
        session = requests.Session()
        results: dict[str, tuple[list[Step], dict[str, Any]]] = {}
        for index, clip in enumerate(clips, start=1):
            samples = read_pcm16(clip["audio_path"])
            started = time.monotonic()
            steps, meta = self.run_clip(session, clip, samples)
            results[clip["clip"]] = (steps, meta)
            eprint(
                f"[dictation] {self.spec.key} {index}/{len(clips)} {clip['clip']} "
                f"{len(samples) / SAMPLE_RATE:.1f}s steps={len(steps)} "
                f"wall={time.monotonic() - started:.1f}s"
                + (" TIMEOUT" if meta.get("timed_out") else "")
            )
        session.close()
        return results

    def run_clip(
        self, session: requests.Session, clip: dict[str, Any], samples: np.ndarray
    ) -> tuple[list[Step], dict[str, Any]]:
        assert self.server is not None
        url = f"{self.server.base_url}/v1/audio/transcriptions/stream"
        created = session.post(url, timeout=60)
        created.raise_for_status()
        sid = created.json()["session_id"]
        chunk = max(1, SAMPLE_RATE * self.chunk_ms // 1000)
        steps: list[Step] = []
        previous_text: str | None = None
        last_text = ""
        timed_out = False
        started = time.monotonic()
        budget = self.clip_timeout_s + (len(samples) / SAMPLE_RATE if self.realtime else 0.0)
        try:
            for index, start in enumerate(range(0, len(samples), chunk)):
                if time.monotonic() - started > budget:
                    timed_out = True
                    eprint(
                        f"[dictation] {self.spec.key}: {clip['clip']} stopped feeding after "
                        f"{budget:.0f}s at {start / SAMPLE_RATE:.1f}s of audio (known loop clip)"
                    )
                    break
                if self.realtime:
                    target = started + (start + min(chunk, len(samples) - start)) / SAMPLE_RATE
                    delay = target - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                body = samples[start:start + chunk].astype("<i2").tobytes()
                begin = time.perf_counter()
                response = session.post(f"{url}/{sid}", data=body, timeout=300)
                step_ms = (time.perf_counter() - begin) * 1000.0
                response.raise_for_status()
                payload = response.json()
                committed = payload.get("committed_text") or ""
                active = payload.get("active_text") or ""
                text = payload.get("text") or ""
                decoded = text != previous_text
                previous_text = text
                last_text = text
                steps.append(
                    Step(
                        step=index,
                        audio_end_sample=min(start + chunk, len(samples)),
                        audio_end_s=min(start + chunk, len(samples)) / SAMPLE_RATE,
                        committed_text=committed,
                        active_text=active,
                        decoded=decoded,
                        at_cap=None,
                        forced=None,
                        step_ms=step_ms,
                    )
                )
            stop_begin = time.perf_counter()
            try:
                stopped = session.delete(f"{url}/{sid}", timeout=180)
                stopped.raise_for_status()
                final = stopped.json()
            except requests.RequestException as error:
                eprint(f"[dictation] {self.spec.key}: {clip['clip']} stop failed: {error}")
                final = {"text": ""}
            stop_ms = (time.perf_counter() - stop_begin) * 1000.0
        except BaseException:
            session.delete(f"{url}/{sid}?discard=true", timeout=60)
            raise
        live_text = last_text
        if not live_text and steps:
            live_text = (steps[-1].committed_text + " " + steps[-1].active_text).strip()
        meta = {
            "live_text": live_text,
            "final_text": final.get("text") or "",
            "timed_out": timed_out,
            "stop_ms": stop_ms,
            "raw_summary": {key: final.get(key) for key in ("text", "batch_model", "is_final")},
        }
        return steps, meta


def recorded_binary_path(binary: Path, repo: Path = REPO_ROOT) -> str:
    """The binary as a committed run records it: relative inside this checkout, an
    `/Applications` app as is, else only the file name (no private paths in commits)."""
    resolved = binary.resolve()
    if resolved.is_relative_to(repo.resolve()):
        return str(resolved.relative_to(repo.resolve()))
    if resolved.is_relative_to("/Applications"):
        return str(resolved)
    return resolved.name


def binary_version(binary: Path) -> str:
    """The app version for a yuwp-asr inside an installed Yuwp.app, else the branch commit."""
    plist = binary.resolve().parent.parent / "Info.plist"
    if binary.resolve().parent.name == "MacOS" and plist.exists():
        version = subprocess.run(
            ["defaults", "read", str(plist), "CFBundleShortVersionString"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        return f"Yuwp.app {version}" if version else "Yuwp.app"
    sha = subprocess.run(
        ["git", "-C", str(binary.resolve().parent), "rev-parse", "--short=9", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return f"branch build {sha}" if sha else "branch build"


def read_pcm16(path: Path) -> np.ndarray:
    """Raw PCM from a 16 kHz mono s16le WAV."""
    data = path.read_bytes()
    return np.frombuffer(data[44:], dtype="<i2").copy()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()
