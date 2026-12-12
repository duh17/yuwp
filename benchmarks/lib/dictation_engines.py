"""Engine adapters for the dictation replay harness.

Each adapter feeds the same prepared WAVs through one live dictation pipeline and
returns the shared step timeline from `dictation_metrics`:

- `oppi-cohere`: Oppi's phone pipeline through its dev CLI `CohereBench live`
  (client code `clients/apple/CohereBench/main.swift`, engine
  `clients/apple/Packages/CohereKit/`). The ref is exported with
  `git -C <oppi> archive <ref>` into a scratch dir under the benchmark data
  root (the oppi checkout is never touched), its Xcode project is generated with
  `clients/apple/scripts/generate-project.sh`, and `xcodebuild -scheme
  CohereBench` writes into a private `-derivedDataPath`. Oppi needs a converted
  packed model, so `CohereBench convert` builds one from the official
  full-precision snapshot inside the run's scratch dir; it is deleted when the
  run ends and its conversion time is recorded. When `--silero-probs` names
  `cohere-bench vad-probs` output (`dictation_silero`), each decoded step also
  carries the Silero speech probability of its newest 0.5 s and of its window.
- `yuwp-stream`: Yuwp's own server dictation route (`POST
  /v1/audio/transcriptions/stream` -> feed -> `DELETE`) on a scratch
  `yuwp-asr serve --transport http` on a free port (never 7936). One config per
  model role pair: `r2t2` is today's default (R2T2 8-bit live, Cohere 2B stop
  pass) and `cohere-nano` runs the experimental Cohere live role
  (`YUWP_EXPERIMENTAL_LIVE_COHERE=1`).

Both adapters report `audio_end_sample` as the audio position at the end of the
chunk whose response produced the step, so every derived latency is in audio
time. Only `step_ms` describes the machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests

from . import dictation_silero
from .dictation_metrics import SAMPLE_RATE, STEP_ROW_FIELDS, Step

OPPI_REPO = Path.home() / "workspace" / "oppi"
YUWP_MODELS = Path.home() / "Library" / "Application Support" / "Yuwp" / "models"
R2T2_LIVE = YUWP_MODELS / "mlx-community--Confucius4-R2T2-8bit"
QWEN3_ALIGNER = YUWP_MODELS / "mlx-community--Qwen3-ForcedAligner-0.6B-8bit"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
COHERE_2B = "models--CohereLabs--cohere-transcribe-2.0"
COHERE_NANO = "models--CohereLabs--cohere-transcribe-2.0-nano"
FORBIDDEN_PORT = 7936
CHUNK_MS = 100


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

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> ScratchServer:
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

    def stop(self) -> None:
        if self.process is None:
            return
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


def parse_engine(spec: str) -> EngineSpec:
    name, _, config = spec.partition(":")
    if name == "oppi-cohere":
        return EngineSpec(key="oppi-cohere", kind="oppi-cohere")
    if name == "yuwp-stream":
        config = config or "r2t2"
        if config not in {"r2t2", "cohere-nano"}:
            raise ValueError(f"unknown yuwp-stream config: {config}")
        return EngineSpec(key=f"yuwp-stream/{config}", kind="yuwp-stream", config=config)
    raise ValueError(f"unknown engine: {spec}")


# MARK: - oppi-cohere


@dataclass
class OppiCohereEngine:
    """Oppi's `CohereBench live` at a git ref, in a scratch export."""

    scratch: Path
    oppi_ref: str
    live_root: Path
    silero_probs: dict[str, list[float]] | None = None
    silero_path: Path | None = None
    bench_args: list[str] = field(default_factory=list)

    metadata: dict[str, Any] = field(default_factory=dict)
    binary: Path | None = None
    metallib: Path | None = None
    model_dir: Path | None = None
    supports_preferred: bool = False
    summary_has_final_text: bool = False
    supports_evidence: bool = False
    supports_chunk_ms: bool = False
    _converted: bool = False

    def prepare(self) -> dict[str, Any]:
        start = time.monotonic()
        sha = subprocess.run(
            ["git", "-C", str(OPPI_REPO), "rev-parse", f"{self.oppi_ref}^{{commit}}"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        export_dir = self.scratch / f"src-{sha[:9]}"
        if not (export_dir / "clients" / "apple" / "project.yml").exists():
            export_dir.mkdir(parents=True, exist_ok=True)
            archive = subprocess.Popen(
                ["git", "-C", str(OPPI_REPO), "archive", sha], stdout=subprocess.PIPE
            )
            assert archive.stdout is not None
            subprocess.run(["tar", "-x", "-C", str(export_dir)], stdin=archive.stdout, check=True)
            archive.wait()
            if archive.returncode:
                raise RuntimeError(f"git archive {sha} failed")
        export_seconds = time.monotonic() - start

        # The CLI changes between refs: `--preferred en,zh,ja` (the language-split
        # final pass) lands after some candidate branches, so drive only what the
        # ref actually parses.
        bench_source = (export_dir / "clients" / "apple" / "CohereBench" / "main.swift").read_text()
        self.supports_preferred = '"--preferred"' in bench_source
        self.summary_has_final_text = "let final_text: String" in bench_source
        self.supports_evidence = '"--evidence"' in bench_source
        self.supports_chunk_ms = '"--chunk-ms"' in bench_source
        build_start = time.monotonic()
        log_path = self.scratch / "build.log"
        with log_path.open("wb") as log:
            subprocess.run(
                ["bash", "scripts/generate-project.sh"],
                cwd=export_dir / "clients" / "apple", check=True, stdout=log, stderr=subprocess.STDOUT,
            )
            subprocess.run(
                [
                    "xcodebuild", "-project", str(export_dir / "clients" / "apple" / "Oppi.xcodeproj"),
                    "-scheme", "CohereBench", "-configuration", "Release",
                    # One derived-data directory per ref: `git archive` restores the
                    # commit's (older) mtimes, so a shared directory lets Xcode keep a
                    # stale binary and Metal library from another ref.
                    "-derivedDataPath", str(self.scratch / f"derived-{sha[:9]}"), "build",
                ],
                check=True, stdout=log, stderr=subprocess.STDOUT,
            )
        products = self.scratch / f"derived-{sha[:9]}" / "Build" / "Products" / "Release"
        bin_dir = self.scratch / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        self.binary = bin_dir / "CohereBench"
        shutil.copy2(products / "CohereBench", self.binary)
        self.metallib = bin_dir / "Cohere.metallib"
        shutil.copy2(products / "Cohere.metallib", self.metallib)
        build_seconds = time.monotonic() - build_start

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
            "export_s": round(export_seconds, 1),
            "build_s": round(build_seconds, 1),
            "conversion_s": round(conversion_seconds, 1),
            "model": "cohere-transcribe-2.0-nano (official snapshot, converted to nano8 in scratch)",
            "snapshot": str(hf_snapshot(COHERE_NANO)),
            "mode": "clean",
            "preferred": ["en", "zh", "ja"] if self.supports_preferred else None,
            "preferred_note": None if self.supports_preferred else
            "this ref's CohereBench has no --preferred flag; the run omits it and the "
            "stop pass uses the session language only",
            "summary_final_source": "final_text" if self.summary_has_final_text else "final_batch_text",
            "language": None,
            "speech_gate": "default (RMS 0.003, two-slice opening)",
            "chunk_ms": 100 if self.supports_chunk_ms else 160,
            "chunk_ms_note": (
                None if self.supports_chunk_ms else
                "CohereBench has no chunk-size flag at this ref; the CLI feeds 160 ms steps "
                "(the app's tap size is 100 ms)"
            ),
            "step_evidence": self.supports_evidence,
            "bench_args": self.bench_args,
            "silero_probs": (
                {"path": str(self.silero_path), **dictation_silero.describe(self.silero_probs)}
                if self.silero_probs is not None and self.silero_path is not None else None
            ),
        }
        return self.metadata

    def cleanup(self) -> None:
        """Delete the converted model and the scratch export.

        Only the official full-precision snapshot stays on disk; the packed model
        and the exported checkout are rebuilt on the next run.
        """
        if self._converted and self.model_dir is not None and self.model_dir.exists():
            shutil.rmtree(self.model_dir)
        for pattern in ("src-*", "derived-*", "live-shard*"):
            for path in self.scratch.glob(pattern):
                shutil.rmtree(path, ignore_errors=True)

    def run(
        self,
        clips: Iterable[dict[str, Any]],
        *,
        manifest_path: Path,
        jobs: int = 1,
    ) -> dict[str, tuple[list[Step], dict[str, Any]]]:
        """Run every clip through CohereBench, optionally split across `jobs` processes.

        Each shard is a normal CohereBench process on the same binary and converted
        model, with its own manifest, output directory and logs. Results are merged
        per clip, so callers see exactly what one solo process would return.
        """
        if self.binary is None or self.model_dir is None:
            raise RuntimeError("prepare() must run before run()")
        clip_list = list(clips)
        jobs = max(1, min(jobs, len(clip_list) or 1))
        shards = [clip_list[index::jobs] for index in range(jobs)]
        plans = []
        for index, shard in enumerate(shards):
            if not shard:
                continue
            if jobs == 1:
                shard_manifest = manifest_path
                out_dir = self.scratch / "live"
                suffix = ""
            else:
                shard_manifest = manifest_path.with_name(
                    f"{manifest_path.stem}-shard{index}{manifest_path.suffix}"
                )
                out_dir = self.scratch / f"live-shard{index}"
                suffix = f"-shard{index}"
            plans.append(self._plan_shard(shard, shard_manifest, out_dir, suffix))
        self._execute(plans)

        results: dict[str, tuple[list[Step], dict[str, Any]]] = {}
        for plan in plans:
            # CohereBench writes step rows per clip and prints one summary row per
            # clip to stdout, which the run log holds.
            summaries = read_cohere_summaries(plan["run_log"])
            for clip in plan["clips"]:
                path = plan["out_dir"] / f"{clip['clip']}.jsonl"
                if not path.exists():
                    raise FileNotFoundError(f"CohereBench wrote no steps for {clip['clip']} ({path})")
                if clip["clip"] not in summaries:
                    raise RuntimeError(
                        f"CohereBench printed no summary for {clip['clip']} in {plan['run_log']}"
                    )
                steps = read_cohere_steps(path)
                if self.silero_probs is not None:
                    dictation_silero.attach(steps, self.silero_probs, clip["clip"])
                results[clip["clip"]] = (steps, cohere_clip_meta(summaries[clip["clip"]]))
        if jobs > 1:
            for plan in plans:
                plan["manifest"].unlink(missing_ok=True)
        return results

    def _plan_shard(
        self,
        clips: list[dict[str, Any]],
        manifest_path: Path,
        out_dir: Path,
        suffix: str,
    ) -> dict[str, Any]:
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
        command = [
            str(self.binary), "live", str(self.model_dir), str(manifest_path),
            "--mode", "clean",
        ]
        if self.supports_preferred:
            command += ["--preferred", "en,zh,ja"]
        if self.supports_chunk_ms:
            command += ["--chunk-ms", "100"]
        if self.supports_evidence:
            command += ["--evidence"]
        command += self.bench_args
        command += ["--out-dir", str(out_dir), "--metallib", str(self.metallib)]
        eprint(f"[dictation] {' '.join(command)}")
        return {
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
                # CohereBench prints one summary row per clip to stdout and progress and
                # errors to stderr. They must stay in separate files: sharing one stream
                # interleaves stderr mid-JSON and corrupts the summaries.
                stdout = plan["run_log"].open("wb")
                stderr = plan["error_log"].open("wb")
                process = subprocess.Popen(plan["command"], stdout=stdout, stderr=stderr)
                running.append((plan, process, stdout, stderr))
            for plan, process, stdout, stderr in running:
                code = process.wait()
                stdout.close()
                stderr.close()
                if code != 0:
                    failures.append((plan, code))
        finally:
            for _plan, process, stdout, stderr in running:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                stdout.close()
                stderr.close()
        if failures:
            plan, code = failures[0]
            raise subprocess.CalledProcessError(code, plan["command"])


def read_cohere_summaries(log_path: Path) -> dict[str, dict[str, Any]]:
    """The per-clip summary rows CohereBench prints to stdout."""
    summaries: dict[str, dict[str, Any]] = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == "summary" and row.get("id"):
            summaries[row["id"]] = row
    return summaries


def read_cohere_steps(path: Path) -> list[Step]:
    """CohereBench live step rows -> the shared step schema, keeping its evidence fields."""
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
                # CohereBench may add per-step evidence such as mean_logprob,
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
        "raw_summary": {
            key: summary.get(key)
            for key in (
                "live_committed_text", "live_active_text", "live_text", "finalize_text",
                "final_batch_text", "final_text", "final_segment_languages", "steps_coalesced",
                "first_committed_audio_sec", "step_p50_ms", "step_p99_ms",
            )
        },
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
        if self.spec.config == "r2t2":
            model = R2T2_LIVE
            batch = hf_snapshot(COHERE_2B)
            env: dict[str, str] = {}
        else:
            model = hf_snapshot(COHERE_NANO)
            batch = hf_snapshot(COHERE_2B)
            env = {"YUWP_EXPERIMENTAL_LIVE_COHERE": "1"}
        self.server = ScratchServer(
            binary=self.binary,
            model=model,
            batch_model=batch,
            aligner_model=QWEN3_ALIGNER if QWEN3_ALIGNER.exists() else None,
            env_extra=env,
            log_path=self.scratch / "server.log",
        )
        self.server.start()
        info = requests.get(f"{self.server.base_url}/v1/info", timeout=10).json()
        self.metadata = {
            "engine": "yuwp-stream",
            "config": self.spec.config,
            "binary": str(self.binary),
            "server": self.server.base_url,
            "env": env,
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
