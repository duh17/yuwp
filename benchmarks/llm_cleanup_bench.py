#!/usr/bin/env -S uv run --python 3.14 --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Bench an LLM cleanup pass over existing Cohere dictation final text.

Reads Cohere ``final_text`` saved by the dictation-replay harness (never
re-transcribes audio), sends each non-empty transcript through a local model one
call at a time, and scores before vs after:

- WER/CER against the reference with ``lib/dictation_metrics`` /
  ``lib/transcript_metrics`` (CER for zh/ja, WER otherwise; both are reported),
- dictionary-term exact/loose recall and false insertions with
  ``lib/dictation_terms``,
- meaning errors: a cleanup-introduced non-filler substitution/insertion/deletion
  vs the before text that does not reduce edit distance to the reference,
- wall-clock latency p50/p95 and output tokens/s from the endpoint usage block.

Inputs
------
- ``--set librispeech-50|librispeech-50-hfp|mixed-zh-en``: public harness runs in
  the main checkout's git-ignored ``benchmarks/data/dictation-replay/runs/``.
  The run labels below are the most recent no-correction Cohere runs that saved
  the set's final texts.
- ``--group synthetic|negative|personal``: the dict-terms lane's per-clip files
  written by ``lib/dictation_dict.py``: public groups (synthetic, negative) at
  ``<data root>/dict-terms/runs/<label>/engines/oppi-cohere/clips.jsonl`` and the
  personal group at
  ``<data root>/personal/dict-terms/runs/<label>/engines/oppi-cohere/clips.jsonl``
  (label: ``dict-phase2b-base-auto`` else ``dict-phase2-base``). They carry
  ``reference``, ``final_text`` and ``group`` per row. Only an Anthropic session
  runs the dict-terms groups; public sets live outside ``personal/``.

Modes and backends
------------------
- ``off`` / ``low``: Qwen on oMLX's OpenAI-compatible chat endpoint (``--url``,
  ``--model``), thinking disabled or ``reasoning_effort="low"``. The API key is
  read inside the script from ``~/.omlx/settings.json`` and is never printed,
  logged, or written to outputs.
- ``fm-text`` / ``fm-text-permissive`` / ``fm-guided``: Apple's on-device
  ``SystemLanguageModel.default`` through ``benchmarks/apple-fm/main.swift``,
  compiled with ``swiftc`` into ``<data root>/llm-cleanup/apple-fm-build/``:
  plain-text response with default or ``permissiveContentTransformations``
  guardrails, or guided generation of a one-field ``@Generable`` struct. Same
  system prompt as instructions, greedy sampling, streamed for TTFT.

A failed call (HTTP error, guardrail, refusal, context overflow, ...) passes the
before text through, is counted by kind, and is left out of latency.

Outputs under ``--out``: ``clips-<mode>.jsonl`` (git-ignored path: per-clip
texts and scores), ``aggregate.json`` and ``report.md`` merged over the modes
present in that directory. ``--include DIR`` adds another output directory's
clip files to the aggregate (personal rows stay in their own directory);
``--report-only`` rebuilds the aggregate and report without model calls.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BENCHMARK_ROOT = Path(__file__).resolve().parent
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from lib.dictation_metrics import error_metric, normalize_units
from lib.dictation_paths import resolve_root
from lib.dictation_terms import load_dictionary, score_terms
from lib.transcript_metrics import ErrorRateAccumulator, edit_counts

DEFAULT_URL = "http://127.0.0.1:8444"
DEFAULT_MODEL = "qwen4-35b-a3b"
DICT_PATH = BENCHMARK_ROOT / "fixtures" / "dictation-replay" / "dict-terms" / "dictionary.txt"
CLIPS_PATH = BENCHMARK_ROOT / "fixtures" / "dictation-replay" / "clips.jsonl"
OMLX_SETTINGS = Path.home() / ".omlx" / "settings.json"
DICT_TERMS_GROUPS = ("synthetic", "negative", "personal")
DICT_TERMS_LABELS = ("dict-phase2b-base-auto", "dict-phase2-base")
PUBLIC_SET_SOURCES: dict[str, dict[str, Any]] = {
    # Latest no-correction oppi-cohere run that saved this set's final_text.
    "librispeech-50": {
        "run_label": "oppi-pause-pass-fix2-d49b97d9e",
        "set": "librispeech-50",
        "clip_prefix": None,
    },
    "librispeech-50-hfp": {
        "run_label": "oppi-pause-pass-fix-71e6b15a3",
        "set": "librispeech-50-hfp",
        "clip_prefix": None,
    },
    "mixed-zh-en": {
        "run_label": "ready-fast-branch",
        "set": "pause-36",
        "clip_prefix": "pause-en+zh-",
    },
}
SET_ALIASES = {"pause-en+zh": "mixed-zh-en", "headset-en": "librispeech-50-hfp"}
MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 180.0
OMLX_MODES = ("off", "low")
# Apple mode -> (apple-fm-cleanup --mode, --guardrails).
APPLE_MODES: dict[str, tuple[str, str]] = {
    "fm-text": ("text", "default"),
    "fm-text-permissive": ("text", "permissive"),
    "fm-guided": ("guided", "default"),
}
ALL_MODES = (*OMLX_MODES, *APPLE_MODES)
APPLE_MODEL = "SystemLanguageModel.default"
APPLE_SOURCE = BENCHMARK_ROOT / "apple-fm" / "main.swift"
MODE_NOTES = {
    "off": "thinking disabled (`chat_template_kwargs.enable_thinking=false`)",
    "low": "`reasoning_effort=\"low\"`; reasoning blocks are stripped from the output",
    "fm-text": "plain-text response, default guardrails",
    "fm-text-permissive": "plain-text response, `.permissiveContentTransformations` guardrails",
    "fm-guided": ("guided generation of a `@Generable` struct with one `text` field, default "
                  "guardrails (the permissive setting covers String responses only)"),
}
FILLER_UNITS = frozenset({
    "um", "umm", "uh", "uhh", "uhm", "uh-huh", "uhhuh", "um-hum", "erm", "er",
    "ah", "ahh", "eh", "ehh", "hm", "hmm", "mm", "mhm", "mm-hmm", "mmm", "huh",
    "嗯", "呃", "额", "啊", "唔", "哦", "诶", "哎", "唉",
})

SYSTEM_PROMPT = """You correct speech-recognition transcripts. Fix only words that were misheard, especially the user's dictionary terms listed below. Do not rephrase, summarize, reorder, or rewrite punctuation or style beyond what is needed for the correction. Keep all fillers, hesitation sounds, and disfluencies exactly as transcribed. Keep the language(s) as spoken: never translate, and keep mixed Chinese/English text in both languages. Output only the corrected transcript text, with no explanation, quotes, or markup. If nothing needs fixing, return the input text unchanged.

Dictionary terms (use this exact spelling when a term was misheard):
{terms}"""


# MARK: - inputs


def read_language_map() -> dict[str, dict[str, Any]]:
    """Clip metadata from the committed public manifest (language, duration)."""
    rows: dict[str, dict[str, Any]] = {}
    if not CLIPS_PATH.exists():
        return rows
    for line in CLIPS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[row["clip"]] = {
            "language": row.get("language"),
            "duration_s": row.get("duration_s"),
            "set": row.get("set"),
        }
    return rows


def infer_language(reference: str) -> str:
    return "zh" if any(ord(char) >= 0x3400 for char in reference) else "en"


def resolve_dict_terms_file(
    data_root: Path, label: str | None, *, personal: bool = False
) -> tuple[str, Path]:
    labels = (label,) if label else DICT_TERMS_LABELS
    base = (
        data_root / "personal" / "dict-terms" / "runs"
        if personal else data_root / "dict-terms" / "runs"
    )
    for candidate in labels:
        path = base / candidate / "engines" / "oppi-cohere" / "clips.jsonl"
        if path.exists():
            return candidate, path
    tried = ", ".join(labels)
    where = "personal" if personal else "public"
    raise SystemExit(
        f"no dict-terms per-clip file with final_text found for {where} groups "
        f"(tried labels: {tried}); run `benchmarks/cli.py dictation run --dict-terms` first"
    )


def load_dict_terms_clips(data_root: Path, wanted: set[str], label: str | None) -> list[dict[str, Any]]:
    """Read the schema written by dictation_dict.score_engine: one JSON per clip."""
    if not wanted:
        return []
    sources: list[tuple[str, Path, bool]] = []
    if wanted - {"personal"}:
        public_label, public_path = resolve_dict_terms_file(data_root, label, personal=False)
        sources.append((public_label, public_path, False))
    if "personal" in wanted:
        personal_label, personal_path = resolve_dict_terms_file(data_root, label, personal=True)
        sources.append((personal_label, personal_path, True))
    public_manifest = BENCHMARK_ROOT / "fixtures" / "dictation-replay" / "dict-terms" / "clips.jsonl"
    languages: dict[str, str] = {}
    durations: dict[str, float | None] = {}
    if public_manifest.exists():
        for line in public_manifest.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                languages[row["clip"]] = row.get("language") or "en"
                durations[row["clip"]] = row.get("duration_s")
    if "personal" in wanted:
        personal_manifest = data_root / "personal" / "dict-terms" / "manifest.jsonl"
        if personal_manifest.exists():
            for line in personal_manifest.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    languages[row["clip"]] = row.get("language") or "en"
                    durations[row["clip"]] = row.get("duration_s")
    selected: list[dict[str, Any]] = []
    for chosen_label, path, personal_file in sources:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            group = row.get("group")
            if group not in wanted:
                continue
            # Public and personal files are split; keep an old combined personal
            # file from supplying public rows and vice versa.
            if personal_file != (group == "personal"):
                continue
            reference = row.get("reference") or ""
            clip_name = row["clip"]
            selected.append({
                "group": group,
                "source": row.get("source") or "",
                "clip": clip_name,
                "language": languages.get(clip_name) or infer_language(reference),
                "reference": reference,
                "before": row.get("final_text") or "",
                "duration_s": row.get("duration_s", durations.get(clip_name)),
                "run_label": chosen_label,
            })
    if not selected:
        # A selected group may simply be absent from a limited run; keep the
        # other selected groups and let the caller see the empty selection.
        labels_text = ", ".join(sorted({chosen for chosen, _path, _personal in sources}))
        print(f"warning: no rows for groups {sorted(wanted)} in {labels_text}", file=sys.stderr)
    return selected

def load_clips(
    data_root: Path, groups: set[str], sets: set[str], dict_label: str | None
) -> list[dict[str, Any]]:
    clips: list[dict[str, Any]] = []
    if sets:
        metadata = read_language_map()
        for name in sorted(sets):
            source = PUBLIC_SET_SOURCES[name]
            path = data_root / "runs" / source["run_label"] / "engines" / "oppi-cohere" / "clips.jsonl"
            if not path.exists():
                raise SystemExit(f"missing public run file for {name}: {path}")
            prefix = source["clip_prefix"]
            found = 0
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("set") != source["set"]:
                    continue
                if prefix is not None and not str(row.get("clip", "")).startswith(prefix):
                    continue
                clip_name = row["clip"]
                meta = metadata.get(clip_name, {})
                reference = row.get("reference") or ""
                clips.append({
                    "group": name,
                    "source": "public-run",
                    "clip": clip_name,
                    "language": meta.get("language") or infer_language(reference),
                    "reference": reference,
                    "before": row.get("final_text") or "",
                    "duration_s": meta.get("duration_s"),
                    "run_label": source["run_label"],
                })
                found += 1
            if not found:
                raise SystemExit(f"no rows for {name} in {path}")
    if groups:
        clips.extend(load_dict_terms_clips(data_root, groups, dict_label))
    return clips


# MARK: - model call


def load_api_key() -> str:
    data = json.loads(OMLX_SETTINGS.read_text())
    key = (data.get("auth") or {}).get("api_key")
    if not isinstance(key, str) or not key:
        raise SystemExit(f"no oMLX API key in {OMLX_SETTINGS}")
    return key


def build_system_prompt(terms: list[str]) -> str:
    return SYSTEM_PROMPT.format(terms="\n".join(terms))


def request_body(mode: str, system_prompt: str, text: str, model: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    if mode == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode == "low":
        body["reasoning_effort"] = "low"
    else:
        raise ValueError(f"unsupported mode: {mode}")
    return body


THINK_BLOCK = re.compile(r"<think(?::opensource)?>.*?</think(?::opensource)?>", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Remove reasoning blocks from a response, leaving only the corrected text."""
    cleaned = (
        text.replace("<mm:think>", "<think>")
        .replace("</mm:think>", "</think>")
        .replace("<think:opensource>", "<think>")
        .replace("</think:opensource>", "</think>")
    )
    cleaned = THINK_BLOCK.sub("", cleaned)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    return cleaned.strip()


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    return content if isinstance(content, str) else ""


def call_cleanup(
    *,
    url: str,
    api_key: str,
    model: str,
    mode: str,
    system_prompt: str,
    text: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> tuple[str, float, dict[str, Any], str | None, str | None]:
    """Return (cleaned_text, latency_s, usage, finish_reason, error)."""
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps(request_body(mode, system_prompt, text, model)).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout_s) as response:
            raw = response.read()
        latency_s = time.perf_counter() - started
        data = json.loads(raw.decode("utf-8"))
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message_text(message)
        cleaned = strip_reasoning(content)
        usage = data.get("usage") or {}
        finish_reason = choice.get("finish_reason")
        return cleaned, latency_s, usage, finish_reason, None
    except urllib.error.HTTPError as error:
        latency_s = time.perf_counter() - started
        return "", latency_s, {}, None, f"HTTP {error.code}: {error.reason}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        latency_s = time.perf_counter() - started
        return "", latency_s, {}, None, f"{type(error).__name__}: {error}"


class AppleCleanup:
    """One apple-fm-cleanup process per mode; requests go one at a time over stdin/stdout."""

    def __init__(self, mode: str, system_prompt: str, scratch: Path) -> None:
        scratch.mkdir(parents=True, exist_ok=True)
        source = APPLE_SOURCE.read_bytes()
        binary = scratch / f"apple-fm-cleanup-{hashlib.sha256(source).hexdigest()[:12]}"
        if not binary.exists():
            subprocess.run(["swiftc", "-O", str(APPLE_SOURCE), "-o", str(binary)], check=True)
        instructions = scratch / "instructions.txt"
        instructions.write_text(system_prompt)
        helper_mode, guardrails = APPLE_MODES[mode]
        self.process = subprocess.Popen(
            [str(binary), "--mode", helper_mode, "--guardrails", guardrails,
             "--instructions-file", str(instructions)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        ready = json.loads(self.read_line() or "{}")
        if not ready.get("ready"):
            self.close()
            raise SystemExit(
                "Apple Foundation Model not usable: "
                + str(ready.get("availability", "apple-fm-cleanup exited before ready"))
            )
        self.context_size = ready["context_size"]

    def read_line(self) -> str:
        assert self.process.stdout is not None
        return self.process.stdout.readline()

    def call(self, clip_id: str, text: str) -> dict[str, Any]:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"id": clip_id, "text": text}) + "\n")
        self.process.stdin.flush()
        line = self.read_line()
        if not line:
            raise SystemExit(f"apple-fm-cleanup exited during {clip_id}")
        return json.loads(line)

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        self.process.wait()


# MARK: - scoring


def is_filler(unit: str) -> bool:
    return unit.casefold() in FILLER_UNITS


def score_text(reference: str, text: str, language: str, terms: list[str]) -> dict[str, Any]:
    ref_units = normalize_units(reference)
    hyp_units = normalize_units(text)
    ref_joined = " ".join(ref_units)
    hyp_joined = " ".join(hyp_units)
    wer = ErrorRateAccumulator("wer")
    wer.add(ref_joined, hyp_joined)
    cer = ErrorRateAccumulator("cer")
    cer.add(ref_joined, hyp_joined)
    metric = error_metric(language)
    primary = cer if metric == "cer" else wer
    term_score = score_terms(reference, text, terms)
    return {
        "metric": metric,
        "errors": primary.errors,
        "units": primary.reference_units,
        "error_rate": round(primary.errors / max(primary.reference_units, 1), 6),
        "wer_errors": wer.errors,
        "wer_units": wer.reference_units,
        "wer": round(wer.errors / max(wer.reference_units, 1), 6),
        "cer_errors": cer.errors,
        "cer_units": cer.reference_units,
        "cer": round(cer.errors / max(cer.reference_units, 1), 6),
        "terms": {
            "terms": term_score["terms"],
            "loose_hits": term_score["loose_hits"],
            "exact_hits": term_score["exact_hits"],
            "insertions_loose": term_score["insertions_loose"],
            "insertions_exact": term_score["insertions_exact"],
            "misses": term_score["misses"],
            "inserted_loose": term_score["inserted_loose"],
            "inserted_exact": term_score["inserted_exact"],
        },
    }


def meaning_errors(before: str, after: str | None, reference: str) -> list[dict[str, Any]]:
    """Cleanup edits (non-filler) that do not reduce edit distance to the reference."""
    if after is None:
        return []
    before_units = normalize_units(before)
    after_units = normalize_units(after)
    if before_units == after_units:
        return []
    reference_units = normalize_units(reference)
    baseline = edit_counts(reference_units, before_units).errors
    matcher = difflib.SequenceMatcher(None, before_units, after_units, autojunk=False)
    changes: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        old = before_units[i1:i2]
        new = after_units[j1:j2]
        if not any(not is_filler(unit) for unit in [*old, *new]):
            continue
        modified = before_units[:i1] + new + before_units[i2:]
        modified_errors = edit_counts(reference_units, modified).errors
        if modified_errors < baseline:
            continue
        changes.append({
            "kind": tag,
            "before": old,
            "after": new,
            "before_errors": baseline,
            "after_errors": modified_errors,
        })
    return changes


def score_clip(clip: dict[str, Any], mode: str, terms: list[str], after: str | None,
               latency_s: float | None, usage: dict[str, Any], finish_reason: str | None,
               error: str | None, skipped_empty: bool) -> dict[str, Any]:
    before = clip["before"]
    before_scores = score_text(clip["reference"], before, clip["language"], terms)
    after_scores = (
        score_text(clip["reference"], after, clip["language"], terms)
        if after is not None else None
    )
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    tokens_per_s = (
        round(completion_tokens / latency_s, 3)
        if isinstance(completion_tokens, (int, float)) and latency_s and latency_s > 0
        else None
    )
    reasoning_tokens = None
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            reasoning_tokens = details.get("reasoning_tokens")
    return {
        "mode": mode,
        "group": clip["group"],
        "source": clip["source"],
        "clip": clip["clip"],
        "language": clip["language"],
        "reference": clip["reference"],
        "before": before,
        "after": after,
        "before_scores": before_scores,
        "after_scores": after_scores,
        "meaning_errors": meaning_errors(before, after, clip["reference"]),
        "latency_s": round(latency_s, 4) if latency_s is not None else None,
        "usage": usage if isinstance(usage, dict) else {},
        "tokens_per_s": tokens_per_s,
        "reasoning_tokens": reasoning_tokens,
        "finish_reason": finish_reason,
        "skipped_empty": skipped_empty,
        "error": error,
    }


# MARK: - aggregation


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def is_successful_call(record: dict[str, Any]) -> bool:
    return (
        not record["skipped_empty"] and not record["error"]
        and record["after_scores"] is not None and record["after"] is not None
    )


def failure_kinds(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(r.get("error_kind") or "request" for r in records if r["error"]))


def ttft_summary(successful: list[dict[str, Any]]) -> dict[str, float | None]:
    values = [r["ttft_s"] for r in successful if isinstance(r.get("ttft_s"), (int, float))]
    return {
        "ttft_p50_ms": round(percentile(values, 0.5) * 1000, 2) if values else None,
        "ttft_p95_ms": round(percentile(values, 0.95) * 1000, 2) if values else None,
    }


def aggregate_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if r["after_scores"] is not None]

    def correctness(records_in: list[dict[str, Any]], side: str) -> dict[str, Any]:
        field_source = f"{side}_scores"
        terms_sum = loose = exact = ins_loose = ins_exact = ins_clips = missing = 0
        for record in records_in:
            score = record[field_source]
            if score is None:
                missing += 1
                continue
            ts = score["terms"]
            terms_sum += ts["terms"]
            loose += ts["loose_hits"]
            exact += ts["exact_hits"]
            ins_loose += ts["insertions_loose"]
            ins_exact += ts["insertions_exact"]
            if ts["insertions_loose"] or ts["insertions_exact"]:
                ins_clips += 1
        return {
            "terms": terms_sum,
            "loose_hits": loose,
            "exact_hits": exact,
            "recall_loose": round(loose / terms_sum, 4) if terms_sum else None,
            "recall_exact": round(exact / terms_sum, 4) if terms_sum else None,
            "insertions_loose": ins_loose,
            "insertions_exact": ins_exact,
            "clips_with_insertion": ins_clips,
            "missing_rows": missing,
        }

    before_terms = correctness(records, "before")
    after_terms = correctness(records, "after")
    meaning_clips = sum(1 for r in scored if r["meaning_errors"])
    meaning_ops = sum(len(r["meaning_errors"]) for r in scored)
    changed_clips = sum(
        1 for r in scored
        if normalize_units(r["before"]) != normalize_units(r["after"] or "")
    )
    successful = [r for r in records if is_successful_call(r)]
    latencies = [
        r["latency_s"] for r in successful
        if isinstance(r["latency_s"], (int, float)) and r["latency_s"] is not None
        and r["latency_s"] > 0
    ]
    tok_rates = [
        r["tokens_per_s"] for r in successful
        if isinstance(r["tokens_per_s"], (int, float))
    ]
    completion_tokens = sum(int(r["usage"].get("completion_tokens") or 0) for r in successful)
    prompt_tokens = sum(int(r["usage"].get("prompt_tokens") or 0) for r in successful)
    reasoning_tokens = sum(int(r.get("reasoning_tokens") or 0) for r in successful)
    before_errors = sum(r["before_scores"]["errors"] for r in records)
    before_units = sum(r["before_scores"]["units"] for r in records)
    after_errors = sum(r["after_scores"]["errors"] for r in scored if r["after_scores"])
    after_units = sum(r["after_scores"]["units"] for r in scored if r["after_scores"])
    wer_before_errors = sum(r["before_scores"]["wer_errors"] for r in records)
    wer_before_units = sum(r["before_scores"]["wer_units"] for r in records)
    wer_after_errors = sum(
        r["after_scores"]["wer_errors"] for r in scored if r["after_scores"]
    )
    wer_after_units = sum(
        r["after_scores"]["wer_units"] for r in scored if r["after_scores"]
    )
    cer_before_errors = sum(r["before_scores"]["cer_errors"] for r in records)
    cer_before_units = sum(r["before_scores"]["cer_units"] for r in records)
    cer_after_errors = sum(
        r["after_scores"]["cer_errors"] for r in scored if r["after_scores"]
    )
    cer_after_units = sum(
        r["after_scores"]["cer_units"] for r in scored if r["after_scores"]
    )
    return {
        "clips": len(records),
        "calls": len(successful),
        "scored_after": len(scored),
        "skipped_empty": sum(1 for r in records if r["skipped_empty"]),
        "failed": sum(1 for r in records if r["error"]),
        "failure_kinds": failure_kinds(records),
        "errors_before": int(before_errors),
        "units_before": int(before_units),
        "error_rate_before": round(before_errors / max(before_units, 1), 6),
        "errors_after": int(after_errors),
        "units_after": int(after_units),
        "error_rate_after": round(after_errors / max(after_units, 1), 6),
        "wer_before": round(wer_before_errors / max(wer_before_units, 1), 6),
        "wer_after": round(wer_after_errors / max(wer_after_units, 1), 6),
        "cer_before": round(cer_before_errors / max(cer_before_units, 1), 6),
        "cer_after": round(cer_after_errors / max(cer_after_units, 1), 6),
        "terms_before": before_terms,
        "terms_after": after_terms,
        "meaning_error_clips": meaning_clips,
        "meaning_error_ops": meaning_ops,
        "changed_clips": changed_clips,
        "latency": {
            "calls": len(latencies),
            "p50_ms": round(percentile(latencies, 0.5) * 1000, 2) if latencies else None,
            "p95_ms": round(percentile(latencies, 0.95) * 1000, 2) if latencies else None,
            "median_tokens_per_s": round(statistics.median(tok_rates), 2) if tok_rates else None,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "prompt_tokens": prompt_tokens,
            **ttft_summary(successful),
        },
    }


def example_rows(records: list[dict[str, Any]], *, per_group: int = 2) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    taken: dict[str, int] = {}
    for record in records:
        if record["group"] == "personal" or not record["meaning_errors"]:
            continue
        if taken.get(record["group"], 0) >= per_group:
            continue
        taken[record["group"]] = taken.get(record["group"], 0) + 1
        examples.append({
            "group": record["group"],
            "clip": record["clip"],
            "mode": record["mode"],
            "before": record["before"][:240],
            "after": (record["after"] or "")[:240],
            "reference": record["reference"][:240],
            "edits": record["meaning_errors"][:4],
        })
    return examples


def aggregate_all(records_by_mode: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    modes: dict[str, Any] = {}
    for mode, records in sorted(records_by_mode.items()):
        groups: dict[str, Any] = {}
        group_names = sorted({r["group"] for r in records})
        for group in group_names:
            members = [r for r in records if r["group"] == group]
            groups[group] = aggregate_group(members)
            if group == "negative":
                sources = sorted({r["source"] for r in members if r.get("source")})
                for source in sources:
                    sub = [r for r in members if r.get("source") == source]
                    groups[f"negative/{source}"] = aggregate_group(sub)
        successful = [r for r in records if is_successful_call(r)]
        all_latencies = [
            r["latency_s"] for r in successful
            if isinstance(r["latency_s"], (int, float)) and r["latency_s"] is not None
            and r["latency_s"] > 0
        ]
        tok_rates = [
            r["tokens_per_s"] for r in successful
            if isinstance(r["tokens_per_s"], (int, float))
        ]
        completion_tokens = sum(
            int(r["usage"].get("completion_tokens") or 0) for r in successful
        )
        reasoning_tokens = sum(int(r.get("reasoning_tokens") or 0) for r in successful)
        prompt_tokens = sum(int(r["usage"].get("prompt_tokens") or 0) for r in successful)
        modes[mode] = {
            "groups": groups,
            "latency": {
                "calls": len(all_latencies),
                "skipped_empty": sum(1 for r in records if r["skipped_empty"]),
                "failed": sum(1 for r in records if r["error"]),
                "failure_kinds": failure_kinds(records),
                "p50_ms": round(percentile(all_latencies, 0.5) * 1000, 2)
                if all_latencies else None,
                "p95_ms": round(percentile(all_latencies, 0.95) * 1000, 2)
                if all_latencies else None,
                "median_tokens_per_s": round(statistics.median(tok_rates), 2)
                if tok_rates else None,
                "total_tokens_per_s": round(
                    completion_tokens / sum(all_latencies), 2)
                if all_latencies and completion_tokens else None,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "prompt_tokens": prompt_tokens,
                **ttft_summary(successful),
            },
            "examples_meaning_errors": example_rows(records),
        }
    return modes


# MARK: - report


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.2f}%"


def format_terms_side(side: dict[str, Any]) -> str:
    if side["terms"]:
        return f"{side['exact_hits']}/{side['terms']} ({pct(side['recall_exact'])})"
    return "–"


def mode_order(modes: Any) -> list[str]:
    return sorted(modes, key=lambda m: (ALL_MODES.index(m) if m in ALL_MODES else len(ALL_MODES), m))


def format_failures(failed: int, kinds: dict[str, int]) -> str:
    if not failed:
        return "0"
    return f"{failed} (" + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())) + ")"


def or_dash(value: Any) -> Any:
    return "–" if value is None else value


def render_report(aggregate: dict[str, Any]) -> str:
    lines = [
        "# LLM cleanup over Cohere dictation final text",
        "",
        "Temperature 0 / greedy, sequential calls, same system prompt for every mode.",
        "",
        "| mode | model | settings |",
        "|---|---|---|",
    ]
    for mode in mode_order(aggregate["modes"]):
        backend = aggregate["backends"][mode]
        lines.append(
            f"| `{mode}` | `{backend['model']}` ({backend['endpoint']}) | {MODE_NOTES.get(mode, '')} |"
        )
    lines += [
        "",
        ("Dictionary: `benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt` "
         f"({aggregate['dictionary']['phrases']} terms)."),
        "",
        ("Scoring uses `lib/dictation_metrics`/`lib/transcript_metrics` normalization (WER for "
         "English, CER for zh; both columns shown). Dictionary terms use `lib/dictation_terms` "
         "(exact written-form recall; false insertions loose/exact). A **meaning-error clip** is a "
         "clip where cleanup made a non-filler substitution/insertion/deletion vs the before text "
         "that did not reduce edit distance to the reference. Empty before texts are passed "
         "through without a model call and excluded from latency. A failed call (HTTP error, "
         "guardrail, refusal, context overflow) passes the before text through, is counted under "
         "failed, and is excluded from latency. Latency is wall-clock around each call (HTTP "
         "request for oMLX; the helper's streamed request for Apple, whose TTFT is the first "
         "non-empty snapshot); completion tokens and tok/s come from the usage block and include "
         "reasoning tokens in `low` (stripped before scoring)."),
        "",
        "## Sources",
        "",
    ]
    for group, info in sorted(aggregate["sources"].items()):
        kind = info.get("kind", "run")
        lines.append(f"- `{group}`: {kind} `{info.get('run_label', '–')}`")
    lines += [
        "",
        "## Accuracy (before → after)",
        "",
        ("| group | mode | clips | error (harness) before → after | WER before → after | "
         "CER before → after | term exact before → after | false ins. loose/exact before → after | "
         "meaning-error clips (ops) | failed |"),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    group_order = [
        "synthetic", "negative", "negative/noise", "negative/tts", "negative/librispeech",
        "personal", "librispeech-50", "librispeech-50-hfp", "mixed-zh-en",
    ]
    seen_groups = sorted(
        {group for mode in aggregate["modes"].values() for group in mode["groups"]},
        key=lambda g: (group_order.index(g) if g in group_order else len(group_order), g),
    )
    for group in seen_groups:
        for mode in mode_order(aggregate["modes"]):
            metrics = aggregate["modes"][mode]["groups"].get(group)
            if metrics is None:
                continue
            before_t = metrics["terms_before"]
            after_t = metrics["terms_after"]
            lines.append(
                f"| {group} | {mode} | {metrics['clips']} | "
                f"{pct(metrics['error_rate_before'])} → {pct(metrics['error_rate_after'])} | "
                f"{pct(metrics['wer_before'])} → {pct(metrics['wer_after'])} | "
                f"{pct(metrics['cer_before'])} → {pct(metrics['cer_after'])} | "
                f"{format_terms_side(before_t)} → {format_terms_side(after_t)} | "
                f"{before_t['insertions_loose']}/{before_t['insertions_exact']} → "
                f"{after_t['insertions_loose']}/{after_t['insertions_exact']} | "
                f"{metrics['meaning_error_clips']}/{metrics['clips']} ({metrics['meaning_error_ops']}) | "
                f"{format_failures(metrics['failed'], metrics.get('failure_kinds', {}))} |"
            )
    lines += [
        "",
        "## Latency",
        "",
        ("| mode | calls | skipped empty | failed | p50 ms | p95 ms | TTFT p50/p95 ms | "
         "median completion tok/s | total completion tok/s | completion tokens | "
         "reasoning tokens | prompt tokens |"),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in mode_order(aggregate["modes"]):
        lat = aggregate["modes"][mode]["latency"]
        lines.append(
            f"| {mode} | {lat['calls']} | {lat['skipped_empty']} | "
            f"{format_failures(lat['failed'], lat.get('failure_kinds', {}))} | "
            f"{or_dash(lat['p50_ms'])} | {or_dash(lat['p95_ms'])} | "
            f"{or_dash(lat.get('ttft_p50_ms'))}/{or_dash(lat.get('ttft_p95_ms'))} | "
            f"{or_dash(lat['median_tokens_per_s'])} | {or_dash(lat['total_tokens_per_s'])} | "
            f"{lat['completion_tokens']} | {lat.get('reasoning_tokens', 0)} | {lat['prompt_tokens']} |"
        )
    lines += ["", "### Latency by group", "",
              "| group | mode | calls | p50 ms | p95 ms | TTFT p50/p95 ms | median tok/s |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for group in seen_groups:
        for mode in mode_order(aggregate["modes"]):
            metrics = aggregate["modes"][mode]["groups"].get(group)
            if metrics is None:
                continue
            lat = metrics["latency"]
            lines.append(
                f"| {group} | {mode} | {lat['calls']} | "
                f"{or_dash(lat['p50_ms'])} | {or_dash(lat['p95_ms'])} | "
                f"{or_dash(lat.get('ttft_p50_ms'))}/{or_dash(lat.get('ttft_p95_ms'))} | "
                f"{or_dash(lat['median_tokens_per_s'])} |"
            )
    if any("personal" in mode["groups"] for mode in aggregate["modes"].values()):
        lines += [
            "",
            ("`personal` references are Yuwp-server transcripts of the owner's takes, not human "
             "verbatim transcripts: its WER measures agreement with that transcript, so a cleanup "
             "that fixes a reference error counts as an error. Personal rows stay aggregate-only."),
        ]
    lines += ["", "## Public meaning-error examples", ""]
    examples = []
    for mode in mode_order(aggregate["modes"]):
        examples.extend(aggregate["modes"][mode].get("examples_meaning_errors", []))
    if not examples:
        lines.append("No public meaning-error clips in these modes.")
    else:
        for example in examples:
            edits = "; ".join(
                f"{edit['kind']} {' '.join(edit['before']) or '(∅)'} → "
                f"{' '.join(edit['after']) or '(∅)'}"
                for edit in example["edits"]
            )
            lines.append(
                f"- `{example['clip']}` ({example['group']}, {example['mode']}): "
                f"before “{example['before']}” → after “{example['after']}”; "
                f"reference “{example['reference']}”; edits: {edits}."
            )
    missing_dict_groups = list(aggregate.get("not_covered", {}))
    if missing_dict_groups:
        lines += [
            "",
            "## Not covered in this run",
            "",
            ("dict-terms groups " + ", ".join(f"`{group}`" for group in missing_dict_groups)
             + " are run by the Anthropic step (public per-clip rows live under "
             "`benchmarks/data/dictation-replay/dict-terms/runs/`, personal under "
             "`benchmarks/data/dictation-replay/personal/dict-terms/runs/`)."),
        ]
    return "\n".join(lines) + "\n"


# MARK: - main


def parse_names(values: list[str] | None) -> list[str]:
    names: list[str] = []
    for value in values or []:
        for part in value.split(","):
            name = part.strip()
            if name:
                names.append(name)
    return names


def merge_records(path: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing[(row["group"], row["clip"])] = row
    for record in records:
        existing[(record["group"], record["clip"])] = record
    merged = sorted(existing.values(), key=lambda r: (r["group"], r["clip"]))
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                            for row in merged))
    return merged


def build_aggregate(dirs: list[Path], source_map: dict[str, Any],
                    model: str, url: str, terms: list[str]) -> dict[str, Any]:
    """Aggregate every clips-<mode>.jsonl in ``dirs``; later dirs win on (group, clip)."""
    by_mode: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for directory in dirs:
        for path in sorted(directory.glob("clips-*.jsonl")):
            rows = by_mode.setdefault(path.stem.removeprefix("clips-"), {})
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    rows[(row["group"], row["clip"])] = row
    records_by_mode = {
        mode: [rows[key] for key in sorted(rows)] for mode, rows in by_mode.items()
    }
    modes = aggregate_all(records_by_mode)
    present_groups = {group for mode in modes.values() for group in mode["groups"]}
    not_covered = {
        group: "run by the Anthropic step (dict-terms per-clip rows live under dict-terms/runs/, "
               "personal rows under personal/dict-terms/runs/)"
        for group in DICT_TERMS_GROUPS if group not in present_groups
    }
    backends = {
        mode: (
            {"model": APPLE_MODEL, "endpoint": "on-device FoundationModels"}
            if mode in APPLE_MODES
            else {"model": model, "endpoint": url.rstrip("/") + "/v1/chat/completions"}
        )
        for mode in modes
    }
    return {
        "schema_version": 2,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backends": backends,
        "temperature": 0,
        "prompt_sha256": hashlib.sha256(
            build_system_prompt(terms).encode("utf-8")
        ).hexdigest(),
        "dictionary": {
            "path": str(DICT_PATH.relative_to(BENCHMARK_ROOT.parent)),
            "phrases": len(terms),
            "sha256": hashlib.sha256(DICT_PATH.read_bytes()).hexdigest(),
        },
        "sources": source_map,
        "not_covered": not_covered,
        "modes": modes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", action="append", default=[],
        help="dict-terms group filter (synthetic|negative|personal); repeat or comma-separate",
    )
    parser.add_argument(
        "--set", dest="sets", action="append", default=[],
        help="public harness set filter (librispeech-50|librispeech-50-hfp|mixed-zh-en); "
             "repeat or comma-separate",
    )
    parser.add_argument(
        "--mode", action="append", choices=ALL_MODES, default=None,
        help="cleanup mode: off (Qwen, thinking disabled), low (Qwen, reasoning_effort=low), "
             "fm-text / fm-text-permissive / fm-guided (Apple on-device model); "
             "repeat to run several into one output directory",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--dict-label", default=None,
                        help="dict-terms run label (default: dict-phase2b-base-auto, else dict-phase2-base)")
    parser.add_argument(
        "--include", type=Path, action="append", default=[],
        help="another output directory whose clips-<mode>.jsonl join this aggregate and report "
             "(read only; its per-clip rows are not copied)",
    )
    parser.add_argument("--report-only", action="store_true",
                        help="skip model calls; rebuild aggregate.json and report.md from clip files")
    parser.add_argument("--url", default=DEFAULT_URL, help="oMLX OpenAI-compatible base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="oMLX model name")
    args = parser.parse_args(argv)

    raw_groups = parse_names(args.group)
    raw_sets = parse_names(args.sets)
    unknown_groups = [g for g in raw_groups if g not in DICT_TERMS_GROUPS]
    if unknown_groups:
        parser.error(f"unknown --group: {', '.join(unknown_groups)}; choose from {', '.join(DICT_TERMS_GROUPS)}")
    sets = []
    for name in raw_sets:
        canonical = SET_ALIASES.get(name, name)
        if canonical not in PUBLIC_SET_SOURCES:
            parser.error(
                f"unknown --set: {name}; choose from {', '.join(PUBLIC_SET_SOURCES)}"
            )
        sets.append(canonical)
    modes = []
    for mode in args.mode or ["off"]:
        if mode not in modes:
            modes.append(mode)
    groups = set(raw_groups)
    sets_set = set(sets)
    if not groups and not sets_set:
        # Safe default: only public sets outside personal/.
        sets_set = set(PUBLIC_SET_SOURCES)

    data_root = resolve_root(None)
    terms = load_dictionary(DICT_PATH)
    out_dir = args.out.expanduser().resolve()
    dirs = [out_dir, *(path.expanduser().resolve() for path in args.include)]
    if "personal" in groups:
        # Personal per-clip texts stay on a git-ignored path and never share a run with public rows.
        if groups - {"personal"} or sets_set:
            raise SystemExit(
                "personal groups cannot be mixed with public groups or sets in one invocation"
            )
        personal_root = (data_root / "personal").resolve()
        if out_dir != personal_root and personal_root not in out_dir.parents:
            raise SystemExit(
                f"personal output must live under the git-ignored personal data root {personal_root}"
            )
    if args.report_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_aggregate(out_dir, dirs, {}, args.model, args.url, terms)
        return 0
    clips = load_clips(data_root, groups, sets_set, args.dict_label)
    if not clips:
        raise SystemExit("no clips selected")
    # Record which sources were read (no absolute paths in the aggregate).
    source_map: dict[str, Any] = {}
    for clip in clips:
        if clip["group"] in source_map:
            continue
        source_map[clip["group"]] = {
            "kind": "dict-terms" if clip["group"] in DICT_TERMS_GROUPS else "public-run",
            "run_label": clip.get("run_label"),
        }

    out_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = build_system_prompt(terms)
    api_key: str | None = None
    print(f"[llm-cleanup] {len(clips)} clips, modes={modes}", file=sys.stderr)
    for mode in modes:
        apple = (
            AppleCleanup(mode, system_prompt, data_root / "llm-cleanup" / "apple-fm-build")
            if mode in APPLE_MODES else None
        )
        records: list[dict[str, Any]] = []
        for index, clip in enumerate(clips, start=1):
            before = clip["before"]
            error_kind: str | None = None
            ttft_s: float | None = None
            if not before.strip():
                record = score_clip(clip, mode, terms, before, None, {}, None, None, True)
            else:
                if apple is not None:
                    result = apple.call(clip["clip"], before)
                    after = (result.get("text") or "").strip()
                    latency_s = result["latency_s"]
                    usage = {
                        "prompt_tokens": result.get("prompt_tokens"),
                        "cached_prompt_tokens": result.get("cached_prompt_tokens"),
                        "completion_tokens": result.get("completion_tokens"),
                    }
                    finish_reason = None
                    error_kind = result.get("error_kind")
                    error = f"{error_kind}: {result.get('error')}" if error_kind else None
                    ttft_s = result.get("ttft_s")
                else:
                    if api_key is None:
                        api_key = load_api_key()
                    after, latency_s, usage, finish_reason, error = call_cleanup(
                        url=args.url,
                        api_key=api_key,
                        model=args.model,
                        mode=mode,
                        system_prompt=system_prompt,
                        text=before,
                    )
                if error:
                    print(
                        f"[llm-cleanup] {mode} {index}/{len(clips)} {clip['clip']}: {error}",
                        file=sys.stderr,
                    )
                # A failed call passes the before text through.
                record = score_clip(
                    clip, mode, terms, before if error else after,
                    latency_s, usage, finish_reason, error, False,
                )
            record["mode"] = mode
            record["error_kind"] = error_kind
            record["ttft_s"] = round(ttft_s, 4) if ttft_s is not None else None
            records.append(record)
            if index % 20 == 0 or index == len(clips):
                print(f"[llm-cleanup] {mode}: {index}/{len(clips)}", file=sys.stderr)
        if apple is not None:
            apple.close()
        clip_path = out_dir / f"clips-{mode}.jsonl"
        merge_records(clip_path, records)
    write_aggregate(out_dir, dirs, source_map, args.model, args.url, terms)
    return 0


def write_aggregate(out_dir: Path, dirs: list[Path], source_map: dict[str, Any],
                    model: str, url: str, terms: list[str]) -> None:
    aggregate = build_aggregate(dirs, source_map, model, url, terms)
    # Sources of earlier runs live in each directory's aggregate.json; this run's win.
    sources: dict[str, Any] = {}
    for directory in dirs:
        path = directory / "aggregate.json"
        if path.exists():
            sources.update(json.loads(path.read_text()).get("sources", {}))
    aggregate["sources"] = {**sources, **source_map}
    (out_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    (out_dir / "report.md").write_text(render_report(aggregate))
    print(f"[llm-cleanup] wrote {out_dir}/aggregate.json, report.md", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
