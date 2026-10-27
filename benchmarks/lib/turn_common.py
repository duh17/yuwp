"""Shared pieces for the `turn` benchmark area (realtime turn-detection eval).

Paths, WAV I/O, the Yuwp 24 kHz -> 16 kHz resampler port, Silero v6 frame
scoring as the server does it (576 fresh samples per frame), Pipecat Smart Turn
v3.2 scoring exactly as `ref/smart-turn/inference.py`, voiced-boundary
labeling, noise floors, and Wilson intervals.
"""

from __future__ import annotations

import json
import math
import os
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

import numpy as np

WIRE_RATE = 24_000
VAD_RATE = 16_000
FRAME_MS = 20
WIRE_FRAME = WIRE_RATE * FRAME_MS // 1000  # 480 samples per append
SILERO_FRAME = 576  # 36 ms at 16 kHz, as RealtimeTurnDetector.frameSamples

DEFAULT_EVAL_ROOT = Path.home() / "workspace/yuwp/benchmarks/data/semantic-turn/eval"
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "semantic-turn"


def eval_root(arg: str | None = None) -> Path:
    return Path(arg or os.environ.get("YUWP_TURN_EVAL") or DEFAULT_EVAL_ROOT).expanduser()


def ref_root(root: Path) -> Path:
    return root.parent / "ref"


# Personal dictation (eval-only, private) keeps every derived file under <eval>/personal/.


def is_personal(name: str) -> bool:
    return name.startswith("personal")


def is_loopback(url: str) -> bool:
    """True when `url` points at this machine (personal audio may only go there)."""
    from urllib.parse import urlparse

    return (urlparse(url).hostname or "") in {"127.0.0.1", "localhost", "::1"}


def trial_file(root: Path, trial_id: str, ext: str) -> Path:
    folder = root / "personal" / "trials" if is_personal(trial_id) else root / "sets" / "trials"
    return folder / f"{trial_id}.{ext}"


def load_label(root: Path, trial_id: str) -> dict:
    return json.loads(trial_file(root, trial_id, "json").read_text())


def set_file(root: Path, name: str) -> Path:
    return (root / "personal" / "sets" if is_personal(name) else root / "sets") / f"{name}.json"


def load_set(root: Path, name: str) -> list[str]:
    return json.loads(set_file(root, name).read_text())["trials"]


def sim_cache(root: Path, trial_id: str, suffix: str) -> Path:
    folder = root / "personal" / "sim-cache" if is_personal(trial_id) else root / "sim" / "cache"
    return folder / f"{trial_id}.{suffix}"


# ----------------------------------------------------------------------------
# WAV I/O


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(rate)


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1, 1), rate, subtype="PCM_16")


def to_pcm16(audio: np.ndarray) -> np.ndarray:
    return np.round(np.clip(audio, -1, 1) * 32767).astype("<i2")


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio.astype(np.float32)
    import soxr

    return soxr.resample(audio, src, dst, quality="VHQ").astype(np.float32)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# Yuwp server resampler (Sources/ASRServerSupport/RealtimeAudio.swift)


def _yuwp_kernel() -> np.ndarray:
    half, up = 72, 2
    cutoff = 2.0 * math.pi * 7_200.0 / 48_000.0
    beta = 8.0

    def i0(x: float) -> float:
        total, term, quarter = 1.0, 1.0, x * x / 4
        for k in range(1, 50):
            term *= quarter / (k * k)
            total += term
        return total

    norm = i0(beta)
    taps = []
    for k in range(-half, half + 1):
        sinc = cutoff / math.pi if k == 0 else math.sin(cutoff * k) / (math.pi * k)
        ratio = k / half
        window = i0(beta * math.sqrt(max(0.0, 1 - ratio * ratio))) / norm
        taps.append(sinc * window * up)
    return np.asarray(taps, dtype=np.float32)


YUWP_KERNEL = _yuwp_kernel()


def yuwp_resample_24k_to_16k(wire: np.ndarray) -> np.ndarray:
    """Offline equivalent of PCMResampler24kTo16k over a whole stream.

    Output n is sum_i kernel[3n - 2i + 72] * x[i]; the streaming version emits
    the same samples, only later (<= 1.5 ms lookahead).
    """
    n_in = len(wire)
    # Output n exists once floor((3n + 72) / 2) < n_in, i.e. 3n <= 2 * n_in - 73.
    count = (2 * n_in - 73) // 3 + 1 if 2 * n_in >= 73 else 0
    up = np.zeros(2 * n_in, dtype=np.float32)
    up[0::2] = wire
    full = np.convolve(up, YUWP_KERNEL)
    out = full[72::3][:count]
    return out.astype(np.float32)


def wire_quantize(audio24k: np.ndarray) -> np.ndarray:
    """What the server decodes from the wire: PCM16 / 32768."""
    return to_pcm16(audio24k).astype(np.float32) / 32768.0


def server_vad_audio(audio24k: np.ndarray) -> np.ndarray:
    """The 16 kHz timeline the server's Silero and items see for a trial."""
    return yuwp_resample_24k_to_16k(wire_quantize(audio24k))


# ----------------------------------------------------------------------------
# Silero v6 (ONNX) scored the way Yuwp scores it


class SileroFrames:
    """Silero v6 ONNX fed 576 fresh samples per frame with carried LSTM state.

    The Yuwp Core ML conversion takes 576-sample frames with no overlap; the
    upstream ONNX graph sees 64 context + 512 new samples, so feeding it 576
    fresh samples reproduces the server's input exactly.
    """

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])

    def probabilities(self, audio16k: np.ndarray) -> np.ndarray:
        frames = len(audio16k) // SILERO_FRAME
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(VAD_RATE, dtype=np.int64)
        out = np.empty(frames, dtype=np.float32)
        for index in range(frames):
            chunk = audio16k[index * SILERO_FRAME : (index + 1) * SILERO_FRAME][None, :].astype(np.float32)
            prob, state = self.session.run(None, {"input": chunk, "state": state, "sr": sr})
            out[index] = float(prob.reshape(-1)[0])
        return out


def silero_model_path(root: Path) -> Path:
    return root / "models" / "silero_vad_v6.0.onnx"


# ----------------------------------------------------------------------------
# Smart Turn v3.2 reference scoring (ref/smart-turn/inference.py)


class SmartTurn:
    def __init__(self, onnx_path: Path):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.extractor = WhisperFeatureExtractor(chunk_length=8)

    def probability(self, audio16k: np.ndarray) -> float:
        max_samples = 8 * VAD_RATE
        audio = audio16k[-max_samples:]
        if len(audio) < max_samples:
            audio = np.pad(audio, (max_samples - len(audio), 0), mode="constant", constant_values=0)
        inputs = self.extractor(
            audio,
            sampling_rate=VAD_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=max_samples,
            truncation=True,
            do_normalize=True,
        )
        features = inputs.input_features.squeeze(0).astype(np.float32)[None, ...]
        return float(self.session.run(None, {"input_features": features})[0].reshape(-1)[0])


def smart_turn_path(root: Path) -> Path:
    return ref_root(root) / "smart-turn-v3.2-gpu.onnx"


# ----------------------------------------------------------------------------
# Labels: voiced boundaries of a clean clip


def frame_rms_db(audio: np.ndarray, rate: int, window_ms: float = 10.0) -> np.ndarray:
    size = max(1, int(rate * window_ms / 1000))
    frames = len(audio) // size
    if frames == 0:
        return np.full(1, -120.0)
    blocks = audio[: frames * size].reshape(frames, size).astype(np.float64)
    rms = np.sqrt((blocks**2).mean(axis=1))
    return 20 * np.log10(rms + 1e-9)


def noise_floor_db(audio: np.ndarray, rate: int) -> float:
    return float(np.percentile(frame_rms_db(audio, rate, 20.0), 10))


def voiced_bounds(audio: np.ndarray, rate: int, probs: np.ndarray | None = None, prob_rate_frame: int = 0) -> tuple[int, int] | None:
    """First and last voiced sample of a clean clip.

    10 ms RMS windows count as voiced when above max(peak - 35 dB, floor + 12 dB).
    When Silero frame probabilities are given (frames of `prob_rate_frame`
    samples at `rate`), the search is confined to Silero speech (p >= 0.5)
    widened by 150 ms, so isolated clicks outside speech do not count.
    """
    window = rate // 100
    levels = frame_rms_db(audio, rate, 10.0)
    peak = float(np.percentile(levels, 99))
    floor = float(np.percentile(levels, 10))
    threshold = max(peak - 35.0, floor + 12.0)
    voiced = levels > threshold
    if probs is not None and prob_rate_frame and np.any(probs >= 0.5):
        speech = np.flatnonzero(probs >= 0.5)
        lo = max(0, speech[0] * prob_rate_frame - int(0.15 * rate))
        hi = min(len(audio), (speech[-1] + 1) * prob_rate_frame + int(0.15 * rate))
        mask = np.zeros_like(voiced)
        mask[lo // window : -(-hi // window)] = True
        voiced &= mask
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return None
    return int(idx[0] * window), int(min(len(audio), (idx[-1] + 1) * window) - 1)


# ----------------------------------------------------------------------------
# Noise


def pink_noise(n: int, rms_db: float, seed: int) -> np.ndarray:
    """Stationary pink-ish noise (1/f power) at the given RMS dBFS."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n + 1)
    spectrum = np.fft.rfft(white)
    freqs = np.arange(len(spectrum))
    freqs[0] = 1
    spectrum = spectrum / np.sqrt(freqs)
    pink = np.fft.irfft(spectrum, n=n + 1)[:n]
    pink /= np.sqrt(np.mean(pink**2)) + 1e-12
    return (pink * 10 ** (rms_db / 20)).astype(np.float32)


# ----------------------------------------------------------------------------
# Stats


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    if total == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: Iterable[float], q: float) -> float:
    data = sorted(values)
    if not data:
        return float("nan")
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return data[lo]
    if math.isinf(data[hi]):  # censored (no commit) values sort last and stay infinite
        return math.inf
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)
