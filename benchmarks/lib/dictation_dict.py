"""`dictation prepare|run|report --dict-terms`: does the final pass write the user's dictionary words?

Three groups of clips, each labelled with its reference text and the dictionary terms
it contains (`dictation_terms`; the dictionary is
`fixtures/dictation-replay/dict-terms/dictionary.txt`, one phrase per line):

- `synthetic`: the plan's dictation sentences that use the terms, voiced by the local
  Yuwp TTS server (Qwen3-TTS VoiceDesign, `plan.json` `tts.url`) in five designed
  voices at 0.9x/1.0x/1.15x (ffmpeg `atempo`). The TTS speaks the plan's `spoken`
  form (`Oppi` -> "Oppy"); the reference keeps the written form.
- `negative`: clips where no term should appear, with near-miss words a biaser might
  rewrite: the plan's synthetic near-miss and sound-alike sentences (`negative/tts`:
  "coherent metal", "OB", "pie", "rex"...; the plan's `relabelled` turns one the owner
  wants written as a term, "tail scale" -> Tailscale, into a synthetic positive), LibriSpeech test-clean
  utterances that contain a `near_miss_words` word (`negative/librispeech`,
  round-robin over the words, utterances in id order, at most `max_s` long), and
  takes with no speech at all (`negative/noise`: the main harness's `noise-only`
  clips and digital silence), where any term the final text holds is an insertion.
- `personal`: the owner's saved Yuwp takes (`turn_personal.scan()` candidates) whose
  sidecar transcript contains a term as written. Local-only like the personal lane:
  manifest, audio, hypotheses and per-clip scores live under
  `<data root>/personal/dict-terms/`; the committed artifact holds aggregates and
  per-term counts only for this group (`assert_personal_aggregate`), never text.

The synthetic and LibriSpeech clips are public: their manifest is committed
(`dict-terms/clips.jsonl`), the audio is git-ignored under `<data root>/dict-terms/`.
A run is local-only (the personal takes never leave this Mac) and writes its
committed summary to `dict-terms/runs/<label>.json`; `report` puts runs side by
side in `dict-terms/report.md`. Public per-clip rows (synthetic and negative) live
under `<data root>/dict-terms/runs/<label>/engines/<key>/clips.jsonl`, and only
personal rows live under `<data root>/personal/dict-terms/runs/...`. A
dictionary-biasing variant is one more `--variant` whose dictation-replay flags
name the dictionary file.
"""

from __future__ import annotations

import json
import platform
import re
import statistics
import tempfile
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests

from . import turn_personal
from .dictation_engines import (
    APPLE_KINDS,
    APPLE_LANGUAGE,
    EngineSpec,
    Variant,
    eprint,
    host_load,
    parse_engine,
    sha256_file,
)
from .dictation_metrics import SAMPLE_RATE, error_metric
from .dictation_paths import REPO_ROOT, resolve_root
from .dictation_personal import personal_dir
from .dictation_replay import Replay, label_of, replay_sweep, scrub_home
from .dictation_sets import (
    CLIPS_PATH,
    FIXTURES_DIR,
    decode_16k,
    librispeech_base,
    librispeech_transcripts,
    prep_speech,
    read_clips,
    write_wav,
)
from .dictation_terms import exact_counts, load_dictionary, score_terms, term_table
from .transcript_metrics import ErrorRateAccumulator
from .turn_common import read_wav, resample

DICT_DIR = FIXTURES_DIR / "dict-terms"
PLAN = DICT_DIR / "plan.json"
DICTIONARY = DICT_DIR / "dictionary.txt"
CLIPS = DICT_DIR / "clips.jsonl"
RUNS = DICT_DIR / "runs"
REPORT = DICT_DIR / "report.md"
GROUPS = ("synthetic", "negative", "personal")
TOP_TERMS = 15
# Hard product names the report follows across every run.
FOCUS_TERMS = ("Oppi", "Yuwp", "cohere-metal", "Herdr", "Qwen", "Jev")


def local_dirs(root: Path) -> tuple[Path, Path]:
    """(public audio dir, local-only personal dir) of the lane."""
    return root / "dict-terms", personal_dir(root) / "dict-terms"


def spoken_form(text: str, spoken: dict[str, str]) -> str:
    """The text the TTS reads: each written term replaced by how the owner says it."""
    pieces: list[tuple[int, int, str]] = []
    for term in sorted(spoken, key=len, reverse=True):
        for match in re.finditer(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", text):
            if any(match.start() < end and start < match.end() for start, end, _ in pieces):
                continue
            pieces.append((match.start(), match.end(), spoken[term]))
    for start, end, replacement in sorted(pieces, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


# MARK: - prepare


def synthesize(url: str, text: str, instructions: str, speed: float, plan_tts: dict[str, Any]) -> np.ndarray:
    response = requests.post(
        f"{url}/v1/audio/speech",
        json={"input": text, "instructions": instructions, "response_format": "wav"},
        timeout=300,
    )
    response.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
        handle.write(response.content)
        handle.flush()
        speech = prep_speech(decode_16k(Path(handle.name), af=f"atempo={speed}"))
    lead = np.zeros(int(plan_tts["lead_silence_s"] * SAMPLE_RATE), dtype=np.float32)
    tail = np.zeros(int(plan_tts["tail_silence_s"] * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate([lead, speech.astype(np.float32), tail])


def librispeech_negatives(root: Path, spec: dict[str, Any]) -> list[tuple[str, str, str, Path]]:
    """(utterance, lowercase reference, near-miss word, flac) picked round-robin over the words."""
    base = librispeech_base(root)
    if not base.exists():
        raise SystemExit(f"no LibriSpeech test-clean under {base}; run `dictation prepare` first")
    transcripts = librispeech_transcripts(base)
    by_word = {
        word: [utt for utt in sorted(transcripts) if word in transcripts[utt].lower().split()]
        for word in spec["near_miss_words"]
    }
    chosen: list[tuple[str, str, str, Path]] = []
    seen: set[str] = set()
    cursor = dict.fromkeys(by_word, 0)
    while len(chosen) < spec["count"] and any(cursor[w] < len(by_word[w]) for w in by_word):
        for word, pool in by_word.items():
            while cursor[word] < len(pool) and len(chosen) < spec["count"]:
                utterance = pool[cursor[word]]
                cursor[word] += 1
                if utterance in seen:
                    continue
                speaker, chapter, _ = utterance.split("-")
                flac = base / speaker / chapter / f"{utterance}.flac"
                seen.add(utterance)
                if len(decode_16k(flac)) / SAMPLE_RATE > spec["max_s"]:
                    continue
                chosen.append((utterance, transcripts[utterance].lower(), word, flac))
                break
    return chosen


def prepare(*, root_arg: Path | None, force: bool) -> int:
    plan = json.loads(PLAN.read_text())
    phrases = load_dictionary(DICTIONARY)
    root = resolve_root(root_arg)
    public, personal = local_dirs(root)
    audio_dir = public / "audio"
    url = plan["tts"]["url"]
    voices = plan["voices"]
    speeds = plan["speeds"]
    rows: list[dict[str, Any]] = []

    def add(clip: str, group: str, source: str, reference: str, samples: np.ndarray | None,
            **extra: Any) -> None:
        path = audio_dir / f"{clip}.wav"
        if samples is not None:
            write_wav(path, samples)
        rows.append({
            "clip": clip, "group": group, "source": source, "language": "en",
            "reference": reference, "terms": dict(sorted(exact_counts(reference, phrases).items())),
            "audio": str(path.relative_to(root)), "audio_sha256": sha256_file(path),
            "duration_s": round(len(read_wav(path)[0]) / SAMPLE_RATE, 3), **extra,
        })

    sentences = [("synthetic", f"dict-pos-{i:02d}", text) for i, text in enumerate(plan["positives"])]
    sentences += [("negative", f"dict-neg-tts-{i:02d}", text) for i, text in enumerate(plan["negatives"])]
    # A negative the owner decided is a term after all (`tail scale` -> Tailscale): same audio,
    # scored as a synthetic positive under its new reference.
    relabelled = plan.get("relabelled", {})
    if force or any(not (audio_dir / f"{clip}.wav").exists() for _, clip, _ in sentences):
        check_tts(url)
    for index, (group, clip, text) in enumerate(sentences):
        voice = voices[index % len(voices)]
        speed = speeds[index % len(speeds)]
        spoken = spoken_form(text, plan["spoken"])
        samples = None
        if force or not (audio_dir / f"{clip}.wav").exists():
            eprint(f"[dict-terms] tts {clip} ({voice['name']}, {speed}x)")
            samples = synthesize(url, spoken, voice["instructions"], speed, plan["tts"])
        if clip in relabelled:
            group, reference = "synthetic", relabelled[clip]
        else:
            reference = text
        add(clip, group, "tts", reference, samples, spoken=spoken, voice=voice["name"], speed=speed)

    for utterance, reference, word, flac in librispeech_negatives(root, plan["librispeech"]):
        clip = f"dict-neg-libri-{utterance}"
        samples = decode_16k(flac) if force or not (audio_dir / f"{clip}.wav").exists() else None
        add(clip, "negative", "librispeech", reference, samples, near_miss=word, utterance=utterance)

    noise = plan["noise"]
    for source_row in read_clips(CLIPS_PATH):
        if source_row["set"] == noise["noise_only_set"]:
            clip = f"dict-neg-{source_row['clip']}"
            missing = force or not (audio_dir / f"{clip}.wav").exists()
            add(clip, "negative", "noise", "", read_wav(root / source_row["audio"])[0] if missing else None,
                from_clip=source_row["clip"])
    for seconds in noise["silence_s"]:
        clip = f"dict-neg-silence-{int(seconds)}s"
        add(clip, "negative", "noise", "", np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32))

    labelled = [row["clip"] for row in rows if row["group"] == "negative" and row["terms"]]
    if labelled:
        raise SystemExit(f"negative clips contain a dictionary term as written: {', '.join(labelled)}")
    CLIPS.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))
    eprint(f"[dict-terms] {len(rows)} public clips -> {CLIPS.relative_to(REPO_ROOT)}: "
           f"{dict(Counter(f'{r['group']}/{r['source']}' for r in rows))}")

    if turn_personal.RECORDINGS.exists():
        print(json.dumps(prepare_personal(personal, phrases, force), indent=1))
    else:
        eprint("[dict-terms] no saved Yuwp recordings on this Mac: the personal group is skipped")
    return 0


def prepare_personal(personal: Path, phrases: Sequence[str], force: bool) -> dict[str, Any]:
    """The owner's saved takes whose transcript has a term as written; local manifest, aggregate summary."""
    audio_dir = personal / "audio"
    rows = []
    for rec in turn_personal.scan():
        meta = json.loads((turn_personal.RECORDINGS / f"{rec['id']}.json").read_text())
        reference = (meta.get("transcript") or "").strip()
        terms = exact_counts(reference, phrases)
        if not terms:
            continue
        path = audio_dir / f"{rec['id']}.wav"
        if force or not path.exists():
            raw, rate = read_wav(turn_personal.RECORDINGS / f"{rec['id']}.wav")
            write_wav(path, resample(raw, rate, SAMPLE_RATE))
        rows.append({
            "clip": rec["id"], "group": "personal", "source": rec["kind"], "language": rec["language"],
            "reference": reference, "terms": dict(sorted(terms.items())),
            "audio": f"audio/{rec['id']}.wav", "audio_sha256": sha256_file(path),
            "duration_s": rec["duration"],
        })
    kept = {row["clip"] for row in rows}
    for path in audio_dir.glob("*.wav"):
        if path.stem not in kept:
            path.unlink()
    (personal / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )
    occurrences: Counter[str] = Counter()
    for row in rows:
        occurrences.update(row["terms"])
    return {
        "personal_clips": len(rows),
        "language": dict(Counter(row["language"] for row in rows)),
        "audio_min": round(sum(row["duration_s"] for row in rows) / 60, 1),
        "term_occurrences": dict(occurrences.most_common()),
    }


# MARK: - scoring


def score_clip(row: dict[str, Any], meta: dict[str, Any], phrases: Sequence[str]) -> dict[str, Any]:
    final_text = meta.get("final_text") or ""
    record = {
        "clip": row["clip"], "group": row["group"], "source": row["source"],
        **score_terms(row["reference"], final_text, phrases),
        "stop_ms": float(meta.get("stop_ms") or 0.0),
        "final_empty": not final_text.strip(),
        "duration_s": float(row["duration_s"]),
    }
    for metric in ("wer", "cer"):
        accumulator = ErrorRateAccumulator(metric)
        # A WER of a CJK take splits nothing; CJK takes count toward CER only.
        if metric == "cer" or error_metric(row["language"]) == "wer":
            accumulator.add(row["reference"], final_text)
        record[f"{metric}_errors"] = accumulator.errors
        record[f"{metric}_units"] = accumulator.reference_units
    return record


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(fraction * len(ordered)))], 1) if ordered else None


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def total(name: str) -> int:
        return int(sum(record[name] for record in records))

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    terms = total("terms")
    stops = [record["stop_ms"] for record in records]
    hours = sum(record["duration_s"] for record in records) / 3600

    def per_hour(count: int) -> float | None:
        return round(count / hours, 1) if hours else None

    return {
        "clips": len(records),
        "audio_s": round(hours * 3600, 1),
        "terms": terms,
        "loose_hits": total("loose_hits"),
        "exact_hits": total("exact_hits"),
        "recall_loose": rate(total("loose_hits"), terms),
        "recall_exact": rate(total("exact_hits"), terms),
        "insertions_loose": total("insertions_loose"),
        "insertions_exact": total("insertions_exact"),
        "clips_with_insertion": sum(1 for record in records if record["insertions_loose"]),
        "insertions_per_clip": round(total("insertions_loose") / len(records), 3) if records else None,
        "insertions_per_hour_loose": per_hour(total("insertions_loose")),
        "insertions_per_hour_exact": per_hour(total("insertions_exact")),
        "wer_errors": total("wer_errors"),
        "wer_units": total("wer_units"),
        "wer": rate(total("wer_errors"), total("wer_units")),
        "cer_errors": total("cer_errors"),
        "cer_units": total("cer_units"),
        "cer": rate(total("cer_errors"), total("cer_units")),
        "final_ms_p50": round(statistics.median(stops), 1) if stops else None,
        "final_ms_p90": _percentile(stops, 0.9),
        "final_empty": sum(1 for record in records if record["final_empty"]),
    }


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["group"], []).append(record)
        if record["group"] == "negative":
            groups.setdefault(f"negative/{record['source']}", []).append(record)
    return {name: aggregate(members) for name, members in sorted(groups.items())}


def term_rows(records: Sequence[dict[str, Any]], *, heard: bool) -> list[dict[str, Any]]:
    """Per-term counts, most missed first; `heard` adds what the misses became (public clips only)."""
    rows = []
    for term, entry in term_table(records).items():
        row = {"term": term, **{k: v for k, v in entry.items() if k != "heard"}}
        if heard:
            row["heard"] = [[text, count] for text, count in entry["heard"].most_common(5)]
        rows.append(row)
    rows.sort(key=lambda row: (-(row["count"] - row["loose"]), -row["count"], row["term"]))
    return rows


PERSONAL_KEYS = frozenset({
    *aggregate([{"terms": 0, "loose_hits": 0, "exact_hits": 0, "insertions_loose": 0, "insertions_exact": 0,
                 "wer_errors": 0, "wer_units": 0, "cer_errors": 0, "cer_units": 0, "stop_ms": 0.0,
                 "final_empty": False, "duration_s": 0.0}]),
    "term", "count", "loose", "exact", "inserted_loose", "inserted_exact", "group", "terms_table",
})


def assert_personal_aggregate(value: Any, phrases: Sequence[str]) -> None:
    """Raise unless the personal section is numbers, known field names and dictionary phrases."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in PERSONAL_KEYS:
                raise ValueError(f"personal section: unexpected key {key!r}")
            assert_personal_aggregate(child, phrases)
    elif isinstance(value, list):
        for item in value:
            assert_personal_aggregate(item, phrases)
    elif isinstance(value, str) and value not in phrases:
        raise ValueError("personal section: a string that is not a dictionary phrase")


# MARK: - run


def read_rows(root: Path, limit: int | None) -> tuple[list[dict[str, Any]], str | None]:
    """Public clips plus the local personal takes (when prepared), with absolute audio paths."""
    personal = local_dirs(root)[1]
    if not CLIPS.exists():
        raise SystemExit("no dict-terms manifest; run `dictation prepare --dict-terms` first")
    rows = [{**row, "audio_path": root / row["audio"]}
            for row in map(json.loads, CLIPS.read_text().splitlines())]
    manifest = personal / "manifest.jsonl"
    personal_sha = None
    if manifest.exists():
        personal_sha = sha256_file(manifest)
        rows += [{**row, "audio_path": personal / row["audio"]}
                 for row in map(json.loads, manifest.read_text().splitlines())]
    if limit:
        taken: Counter[str] = Counter()
        limited = []
        for row in rows:
            taken[row["group"]] += 1
            if taken[row["group"]] <= limit:
                limited.append(row)
        rows = limited
    for row in rows:
        if sha256_file(row["audio_path"]) != row["audio_sha256"]:
            raise SystemExit(f"dict-terms audio changed since prepare: {row['clip']}")
    return rows, personal_sha


def run(
    *,
    label: str,
    engines: Sequence[str],
    binary: Path,
    oppi_ref: str | None,
    repeat: int,
    root_arg: Path | None,
    bench_args: Sequence[str] | None,
    jobs: int,
    remote: Any,
    limit: int | None,
    variants: Sequence[Variant],
) -> int:
    if remote is not None:
        raise SystemExit("the dict-terms lane holds personal takes and runs on this Mac only: drop --remote")
    root = resolve_root(root_arg)
    public, personal = local_dirs(root)
    phrases = load_dictionary(DICTIONARY)
    rows, personal_sha = read_rows(root, limit)
    if limit:
        for run_label in [label_of(label, variant.name) for variant in variants] or [label]:
            if (RUNS / f"{run_label}.json").exists():
                raise SystemExit(f"a limited run would overwrite {run_label}.json; pick another label")
    load_before = host_load()
    by_label: dict[str, dict[str, Any]] = {}
    for spec_string in engines:
        spec = parse_engine(spec_string)
        if variants and spec.kind != "oppi-cohere" and spec.kind not in APPLE_KINDS:
            raise SystemExit(f"--variant sweeps the oppi-cohere and apple engines only, not {spec.key}")
        # The Apple engines run one locale: takes in another language stay out of their runs.
        engine_rows = [row for row in rows if spec.kind not in APPLE_KINDS or row["language"] == APPLE_LANGUAGE]
        skipped = dict(Counter(row["language"] for row in rows
                               if spec.kind in APPLE_KINDS and row["language"] != APPLE_LANGUAGE))
        eprint(f"[dict-terms] {label}: running {spec.key} on {len(engine_rows)} clips"
               + (f" under {len(variants)} settings" if variants else "")
               + (f", skipping {skipped} (not {APPLE_LANGUAGE})" if skipped else ""))
        clips = [{"clip": row["clip"], "audio_path": row["audio_path"], "row": row} for row in engine_rows]
        names = [variant.name for variant in variants] or [None]
        engine_dirs = {name: personal / "runs" / label_of(label, name) / "engines" / spec.key for name in names}
        public_engine_dirs = {
            name: public / "runs" / label_of(label, name) / "engines" / spec.key for name in names
        }
        done = replay_sweep(
            spec, label=label, root=root, engine_dirs=engine_dirs, variants=variants, clips=clips,
            determinism_clips=[clip for clip in clips if clip["row"]["group"] == "synthetic"][:3],
            binary=binary, oppi_ref=oppi_ref, repeat=repeat, realtime=False,
            bench_args=bench_args or (), jobs=max(1, jobs), work_root=personal / "work",
        )
        for name in names:
            summary = score_engine(
                spec, engine_rows, done[name], engine_dirs[name], phrases,
                public_dir=public_engine_dirs[name], repeat=repeat, jobs=max(1, jobs),
                load_before=load_before,
            )
            if skipped:
                summary["params"]["skipped_languages"] = skipped
            by_label.setdefault(label_of(label, name), {})[spec.key] = summary
    for run_label, engines_run in by_label.items():
        write_artifact(run_label, engines_run, rows, phrases, personal_sha=personal_sha, limit=limit)
    return 0


def score_engine(
    spec: EngineSpec,
    rows: Sequence[dict[str, Any]],
    done: Replay,
    engine_dir: Path,
    phrases: Sequence[str],
    *,
    public_dir: Path | None = None,
    repeat: int,
    jobs: int,
    load_before: dict[str, Any],
) -> dict[str, Any]:
    """Score every clip, write public and personal per-clip files, return the committed engine summary."""
    records = []
    lines: list[tuple[str, str]] = []
    for row in rows:
        _steps, meta = done.results[row["clip"]]
        record = score_clip(row, meta, phrases)
        records.append(record)
        lines.append((record["group"], json.dumps(
            {**record, "reference": row["reference"],
             "final_text": meta.get("final_text") or "",
             "live_text": meta.get("live_text") or ""},
            ensure_ascii=False, sort_keys=True)))
    if public_dir is None:
        (engine_dir / "clips.jsonl").write_text("\n".join(line for _group, line in lines) + "\n")
    else:
        public_dir.mkdir(parents=True, exist_ok=True)
        engine_dir.mkdir(parents=True, exist_ok=True)
        public_lines = [line for group, line in lines if group != "personal"]
        personal_lines = [line for group, line in lines if group == "personal"]
        (public_dir / "clips.jsonl").write_text("\n".join(public_lines) + ("\n" if public_lines else ""))
        (engine_dir / "clips.jsonl").write_text("\n".join(personal_lines) + ("\n" if personal_lines else ""))
    public = [record for record in records if record["group"] != "personal"]
    personal = [record for record in records if record["group"] == "personal"]
    groups = summarize(records)
    personal_section = {"group": groups.get("personal"), "terms_table": term_rows(personal, heard=False)}
    assert_personal_aggregate(personal_section, phrases)
    determinism = done.determinism
    return {
        "engine": spec.key,
        # `build_key` repeats `sha` + `toolchain`, and its hex reads as a key to secret scanners.
        "metadata": {k: v for k, v in done.metadata.items() if k not in {"silero_probs", "build_key"}},
        "params": {"repeat": repeat, "clips": len(records), "jobs": jobs,
                   "run_seconds": round(done.run_seconds, 1)},
        "load": {"before": load_before, "after": host_load()},
        "determinism": {"repeat": determinism["repeat"], "identical": determinism["identical"],
                        "clips": [clip["clip"] for clip in determinism["clips"]]},
        "groups": {name: value for name, value in groups.items() if name != "personal"},
        "personal": personal_section,
        "terms_public": term_rows(public, heard=True),
        "clips_public": [
            {key: record[key] for key in ("clip", "group", "source", "terms", "loose_hits", "exact_hits",
                                          "insertions_loose", "insertions_exact", "misses",
                                          "inserted_loose", "inserted_exact", "stop_ms")}
            for record in public
        ],
    }


def write_artifact(
    label: str,
    engines_run: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    phrases: Sequence[str],
    *,
    personal_sha: str | None,
    limit: int | None,
) -> None:
    path = RUNS / f"{label}.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    summary = scrub_home({
        "schema_version": 1,
        "kind": "dict-terms",
        "label": label,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python": platform.python_version()},
        "inputs": {
            "dictionary": {"path": str(DICTIONARY.relative_to(REPO_ROOT)), "sha256": sha256_file(DICTIONARY),
                           "phrases": len(phrases)},
            "clips": {"path": str(CLIPS.relative_to(REPO_ROOT)), "sha256": sha256_file(CLIPS)},
            "personal_manifest_sha256": personal_sha,
            "group_clips": dict(sorted(Counter(row["group"] for row in rows).items())),
            "limit": limit,
        },
        "engines": {**existing.get("engines", {}), **engines_run},
    })
    RUNS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    eprint(f"[dict-terms] wrote {path.relative_to(REPO_ROOT)}")


# MARK: - report


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}"


def personal_subset(root: Path, label: str, key: str, language: str, phrases: Sequence[str]) -> dict[str, Any]:
    """A run's personal section rescored on the takes in one language, from its local per-clip file."""
    personal = local_dirs(root)[1]
    languages = {row["clip"]: row["language"]
                 for row in map(json.loads, (personal / "manifest.jsonl").read_text().splitlines())}
    path = personal / "runs" / label / "engines" / key / "clips.jsonl"
    if not path.exists():
        raise SystemExit(f"no local per-clip file for {label} {key} ({path}); it ran on another Mac")
    records = [record for record in map(json.loads, path.read_text().splitlines())
               if record["group"] == "personal" and languages.get(record["clip"]) == language]
    section = {"group": aggregate(records) if records else None, "terms_table": term_rows(records, heard=False)}
    assert_personal_aggregate(section, phrases)
    return section


def focus_lines(columns: Sequence[tuple[str, str, dict[str, Any]]]) -> list[str]:
    lines = ["## Selected terms", "",
             ("Hits (loose / exact) of the occurrences on public clips and personal takes; heard-as from "
              "public clips only."), "",
             "| term | run | engine | public loose / exact of n | personal loose / exact of n | heard as (public) |",
             "|---|---|---|---:|---:|---|"]
    for term in FOCUS_TERMS:
        for label, key, engine in columns:
            public = next((row for row in engine["terms_public"] if row["term"] == term), None)
            personal = next((row for row in engine["personal"]["terms_table"] if row["term"] == term), None)

            def cell(row: dict[str, Any] | None) -> str:
                return "–" if row is None else f"{row['loose']} / {row['exact']} of {row['count']}"

            heard = ", ".join(f"“{text}” ×{count}" for text, count in (public or {}).get("heard", [])) or "–"
            lines.append(f"| {term} | `{label}` | {key} | {cell(public)} | {cell(personal)} | {heard} |")
    return [*lines, ""]


def render(runs: Sequence[tuple[str, dict[str, Any]]], language: str | None = None) -> str:
    columns = [(label, key, engine) for label, data in runs for key, engine in data["engines"].items()]
    lines = ["# Dictionary-term eval", ""]
    first = runs[0][1]["inputs"]
    lines += [
        (f"Dictionary `{first['dictionary']['path']}` ({first['dictionary']['phrases']} phrases); "
         f"clips per group: {', '.join(f'{k} {v}' for k, v in first['group_clips'].items())}"
         + (f"; personal rows count the `{language}` takes only, every run rescored on that subset."
            if language else ".")),
        "",
        ("Recall counts each term occurrence in a reference (as written, case-sensitive) that the final "
        "text contains: *loose* ignores case, punctuation, hyphens and spacing (`Cohere Metal` counts "
        "for `cohere-metal`, `coherent metal` does not); *exact* needs the written form. False "
        "insertions are term occurrences in the final text above the reference's count (loose: any "
        "case; exact: the written form, so `fish` → `Fish` counts), shown as loose / exact counts, "
        "loose per clip and loose / exact per hour of audio; every dictionary phrase is active on "
        "every clip, including the no-speech `negative/noise` takes. WER on English clips, CER on all. "
        "Final ms is the stop-to-final time: CohereBench's final-pass processing time (`final_proc_s`) "
        "for oppi-cohere; for apple-speech / apple-dictation (audio fed in 100 ms chunks at real time) "
        "the wall time from the end of the audio to the last finalized result after "
        "`finalizeAndFinishThroughEndOfInput`. Personal takes' "
        "references are the Yuwp server's transcript at recording time; only aggregates are shown."),
        "",
        ("| group | run | engine | clips | audio min | terms | recall loose | recall exact "
         "| false ins. loose / exact | per clip | per hour loose / exact | clips w/ ins. "
         "| WER | CER | final ms p50 / p90 |"),
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in ("synthetic", "personal", "negative", "negative/tts", "negative/librispeech", "negative/noise"):
        for label, key, engine in columns:
            value = engine["personal"]["group"] if group == "personal" else engine["groups"].get(group)
            if not value:
                continue
            lines.append(
                f"| {group} | `{label}` | {key} | {value['clips']} | {value['audio_s'] / 60:.1f} | "
                f"{value['terms']} | {_pct(value['recall_loose'])} | {_pct(value['recall_exact'])} | "
                f"{value['insertions_loose']} / {value['insertions_exact']} | {value['insertions_per_clip']} | "
                f"{value['insertions_per_hour_loose']} / {value['insertions_per_hour_exact']} | "
                f"{value['clips_with_insertion']} | "
                f"{_pct(value['wer'])} | {_pct(value['cer'])} | "
                f"{_ms(value['final_ms_p50'])} / {_ms(value['final_ms_p90'])} |"
            )
    lines.append("")
    # A sweep's engine metadata holds every variant's outcomes; each run shows its own.
    contexts = [(label, key, {variant: outcomes for variant, outcomes in engine["metadata"]["set_context"].items()
                              if variant == engine["metadata"].get("variant", variant)})
                for label, key, engine in columns if engine["metadata"].get("set_context")]
    if contexts:
        lines += ["`setContext` outcome per take (Apple engines; `none` is a run without a dictionary):", ""]
        lines += [f"- `{label}` {key}: " + "; ".join(
            f"{variant}: " + ", ".join(f"{outcome} ×{count}" for outcome, count in outcomes.items())
            for variant, outcomes in by_variant.items()
        ) for label, key, by_variant in contexts]
        lines.append("")
    lines += focus_lines(columns)
    for label, key, engine in columns:
        lines += [f"## `{label}` {key}: terms most often missed", "",
                  "Public clips (synthetic + negative), with what the final text had in their place:", "",
                  "| term | occurrences | loose hits | exact hits | false ins. loose / exact | heard as |",
                  "|---|---:|---:|---:|---:|---|"]
        for row in engine["terms_public"][:TOP_TERMS]:
            heard = ", ".join(f"“{text}” ×{count}" for text, count in row["heard"]) or "–"
            lines.append(f"| {row['term']} | {row['count']} | {row['loose']} | {row['exact']} | "
                         f"{row['inserted_loose']} / {row['inserted_exact']} | {heard} |")
        if engine["personal"]["terms_table"]:
            lines += ["", "Personal takes (counts only):", "",
                      "| term | occurrences | loose hits | exact hits | false ins. loose / exact |",
                      "|---|---:|---:|---:|---:|"]
            for row in engine["personal"]["terms_table"][:TOP_TERMS]:
                lines.append(f"| {row['term']} | {row['count']} | {row['loose']} | {row['exact']} | "
                             f"{row['inserted_loose']} / {row['inserted_exact']} |")
        flagged = [clip for clip in engine["clips_public"] if clip["misses"] or clip["inserted_loose"]
                   or clip["inserted_exact"]]
        lines += ["", f"Public clips with a miss or a false insertion ({len(flagged)}):", "",
                  "| clip | missed → heard | inserted (loose / exact) |", "|---|---|---|"]
        for clip in flagged:
            missed = "; ".join(f"{m['term']} → “{m['heard']}”" for m in clip["misses"]) or "–"
            inserted = (", ".join(clip["inserted_loose"]) or "–") + " / " + (", ".join(clip["inserted_exact"]) or "–")
            lines.append(f"| {clip['clip']} | {missed} | {inserted} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def report(labels: Sequence[str], out: Path | None, *, language: str | None = None,
           root_arg: Path | None = None) -> int:
    runs = []
    phrases = load_dictionary(DICTIONARY)
    for label in labels:
        path = RUNS / f"{label}.json"
        if not path.exists():
            raise SystemExit(f"missing dict-terms run {path}")
        data = json.loads(path.read_text())
        if language:
            for key, engine in data["engines"].items():
                engine["personal"] = personal_subset(resolve_root(root_arg), label, key, language, phrases)
        runs.append((label, data))
    text = render(runs, language)
    destination = out or REPORT
    destination.write_text(text)
    print(text)
    return 0


def check_tts(url: str) -> None:
    """Fail early when the TTS server is not up (only needed for missing synthetic audio)."""
    try:
        info = requests.get(f"{url}/v1/info", timeout=5).json()
    except requests.RequestException as error:
        raise SystemExit(f"no TTS server at {url} ({error}); start `yuwp-tts serve` there") from error
    if info.get("status") != "ready":
        raise SystemExit(f"TTS server at {url} is not ready: {info.get('status')}")
