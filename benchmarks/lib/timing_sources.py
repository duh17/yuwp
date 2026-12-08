"""Sources for the word-timing reference sets: fetch, import, clip manifests and votes.

A set is a directory `<root>/sets/<set>/` (the default root is the ignored
`benchmarks/data/word-timing/`):

- `set.json`: `{name, language, selection, sources: {<asset>: {url, sha256, license}},
  commit_reference, external_voters: {<voter>: <family>}}`
- `clips.jsonl`: one clip per line (16 kHz mono WAV path, transcript, scoring units),
  read by every aligner
- `votes/<voter>.json`: one `[start, end]` (seconds or null) per unit
- `human.json` (optional): human unit times in the same form; `build` then checks the
  consensus rule against them and every scorer also scores against them

`fetch` prepares the public sets in `plan.json`; `import_set` turns any other set
(audio + transcript per clip, optional timed words or phones) into the same layout.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from .external_benchmark_data import download_asset, verify_asset
from .timing_text import (
    ClipUnits,
    english_units,
    japanese_units,
    normalize_word,
    phone_morae,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PLAN = REPO_ROOT / "benchmarks" / "fixtures" / "word-timing" / "plan.json"
DATA_ROOT = REPO_ROOT / "benchmarks" / "data" / "word-timing"
SAMPLE_RATE = 16000


def load_plan(path: Path = PLAN) -> dict[str, Any]:
    plan = json.loads(path.read_text())
    if plan.get("schema_version") != 1:
        raise ValueError(f"unsupported word-timing plan schema: {plan.get('schema_version')!r}")
    return plan


def asset_path(root: Path, plan: dict[str, Any], name: str) -> Path:
    return root / "downloads" / plan["assets"][name]["file"]


def fetch_asset(root: Path, plan: dict[str, Any], name: str, *, download: bool) -> Path:
    asset = plan["assets"][name]
    path = asset_path(root, plan, name)
    if download:
        download_asset(asset["url"], path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
    else:
        verify_asset(path, expected_size=int(asset["size"]), expected_sha256=asset["sha256"])
    return path


def to_wav(source: Path, destination: Path) -> float:
    """16 kHz mono s16le WAV with a plain 44-byte header; returns the duration in seconds."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source), "-ac", "1",
                        "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", "-map_metadata", "-1",
                        "-fflags", "+bitexact", "-flags:a", "+bitexact", str(destination)], check=True)
    return (destination.stat().st_size - 44) / 2 / SAMPLE_RATE


def clip_record(clip: str, audio: Path, duration: float, text: str, units: ClipUnits) -> dict[str, Any]:
    return {
        "clip": clip, "audio": str(audio), "duration": round(duration, 4), "language": units.language,
        "text": text,
        "units": [{"text": u.text, "token": u.token, "pause_before": u.pause_before,
                   "morae": list(u.morae) if u.morae is not None else None} for u in units.units],
        "tokens": units.tokens, "mora_keys": units.mora_keys,
    }


def write_clips(set_dir: Path, records: list[dict[str, Any]]) -> None:
    set_dir.mkdir(parents=True, exist_ok=True)
    (set_dir / "clips.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def read_clips(set_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (set_dir / "clips.jsonl").read_text().splitlines() if line.strip()]


def write_votes(path: Path, voter: str, model: str, family: str, clips: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"voter": voter, "model": model, "family": family, "clips": clips}) + "\n")


def write_set(set_dir: Path, meta: dict[str, Any]) -> None:
    set_dir.mkdir(parents=True, exist_ok=True)
    (set_dir / "set.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")


def read_set(set_dir: Path) -> dict[str, Any]:
    return json.loads((set_dir / "set.json").read_text())


def plan_set_meta(plan: dict[str, Any], name: str) -> dict[str, Any]:
    spec = plan["sets"][name]
    return {"name": name, "language": spec["language"], "selection": spec["selection"],
            "sources": {a: {k: plan["assets"][a][k] for k in ("url", "sha256", "license")} for a in spec["assets"]},
            "commit_reference": bool(spec.get("commit_reference")), "external_voters": {}}


# MARK: - Sets


def prepare_librispeech(root: Path, plan: dict[str, Any], download: bool) -> list[dict[str, Any]]:
    archive = fetch_asset(root, plan, "librispeech", download=download)
    base = root / "extracted" / "LibriSpeech" / "test-clean"
    if not base.is_dir():
        with tarfile.open(archive) as tf:
            tf.extractall(root / "extracted", filter="data")
    rng = random.Random(plan["seed"])
    per_speaker = int(plan["sets"]["librispeech"]["per_speaker"])
    set_dir = root / "sets" / "librispeech"
    records = []
    for speaker in sorted(base.iterdir(), key=lambda p: int(p.name)):
        transcripts: dict[str, str] = {}
        for trans in sorted(speaker.glob("*/*.trans.txt")):
            for line in trans.read_text().splitlines():
                utt, _, text = line.partition(" ")
                transcripts[utt] = text
        for utt in sorted(rng.sample(sorted(transcripts), per_speaker)):
            spk, chapter, _ = utt.split("-")
            words = transcripts[utt].split()
            audio = set_dir / "audio" / f"{utt}.wav"
            duration = to_wav(base / spk / chapter / f"{utt}.flac", audio)
            records.append(clip_record(utt, audio, duration, " ".join(words).lower(), english_units(words)))
    write_clips(set_dir, records)
    write_set(set_dir, plan_set_meta(plan, "librispeech"))
    return records


def prepare_fm44(root: Path, plan: dict[str, Any], download: bool) -> list[dict[str, Any]]:
    archive = fetch_asset(root, plan, "fm44", download=download)
    extracted = root / "extracted" / "fm44"
    if not (extracted / "Volume1.1").is_dir():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)
    volume = extracted / "Volume1.1"
    set_dir = root / "sets" / "fm44"
    records = []
    for line in (volume / "transcript_utf8.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, text = line.split(":", 1)
        clip = Path(name).stem
        audio = set_dir / "audio" / f"{clip}.wav"
        duration = to_wav(volume / "flac" / name, audio)
        records.append(clip_record(clip, audio, duration, text, japanese_units(text)))
    write_clips(set_dir, records)
    write_set(set_dir, plan_set_meta(plan, "fm44"))
    return records


PREPARERS = {"librispeech": prepare_librispeech, "fm44": prepare_fm44}


def timed_units(record: dict[str, Any], timed: dict[str, Any]) -> list[list[float | None]]:
    """Unit [start, end] from one clip's timed words (`words`, English) or timed OpenJTalk-style phones
    (`phones`, Japanese), each a list of [start s, end s, label]."""
    if "words" in timed:
        return units_from_words(record, [(float(s), float(e), str(w)) for s, e, w in timed["words"]])
    return units_from_morae(record, phone_morae([(float(s), float(e), str(p)) for s, e, p in timed["phones"]]))


def import_set(root: Path, name: str, clips_path: Path, meta: dict[str, Any], *,
               human: Path | None = None, votes: dict[str, Path] | None = None) -> list[dict[str, Any]]:
    """Bring any word-timing set into `<root>/sets/<name>/`.

    `clips_path` is JSONL, one `{"clip", "audio", "text"}` per line (any audio ffmpeg reads). `meta` is the
    set's `set.json` without `name`; it needs `language` (`en` or `ja`). `human` and each `votes[voter]` are
    JSONL of `{"clip", "words" | "phones": [[start, end, label], ...]}`; an imported voter is not rerun by
    `align`, and `meta["external_voters"][voter]` names its family in the reference."""
    language = meta["language"]
    set_dir = root / "sets" / name
    records = []
    for line in clips_path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        audio = set_dir / "audio" / f"{entry['clip']}.wav"
        duration = to_wav(Path(entry["audio"]), audio)
        units = english_units(entry["text"].split()) if language == "en" else japanese_units(entry["text"])
        records.append(clip_record(entry["clip"], audio, duration, entry["text"], units))
    write_clips(set_dir, records)
    write_set(set_dir, {"name": name, "external_voters": {}, "commit_reference": False, **meta})
    by_clip = {r["clip"]: r for r in records}

    def convert(path: Path) -> dict[str, Any]:
        timed = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return {t["clip"]: timed_units(by_clip[t["clip"]], t) for t in timed if t["clip"] in by_clip}

    if human is not None:
        write_votes(set_dir / "human.json", "human", str(human.name), "human", convert(human))
    for voter, path in (votes or {}).items():
        family = meta.get("external_voters", {}).get(voter, voter)
        write_votes(set_dir / "votes" / f"{voter}.json", voter, family, family, convert(path))
    return records


# MARK: - Phone-based votes


def units_from_morae(clip: dict[str, Any], timed: list[tuple[float, float, str]]) -> list[list[float | None]]:
    """Unit [start, end] from timed morae lined up with the clip's UniDic morae (only identical morae count)."""
    keys = clip["mora_keys"]
    mora_time: dict[int, tuple[float, float]] = {}
    for block in Levenshtein.opcodes(keys, [key for _, _, key in timed]):
        if block.tag == "equal":
            for offset in range(block.src_end - block.src_start):
                start, end, _ = timed[block.dest_start + offset]
                mora_time[block.src_start + offset] = (start, end)
    out: list[list[float | None]] = []
    for unit in clip["units"]:
        if unit["morae"] is None:
            out.append([None, None])
            continue
        first, last = unit["morae"][0], unit["morae"][1] - 1
        out.append([mora_time[first][0] if first in mora_time else None,
                    mora_time[last][1] if last in mora_time else None])
    return out


def units_from_words(clip: dict[str, Any], words: list[tuple[float, float, str]]) -> list[list[float | None]]:
    """English unit [start, end] from an aligner's timed words, matched by normalized spelling."""
    ref = [u["text"] for u in clip["units"]]
    hyp = [(s, e, normalize_word(w)) for s, e, w in words]
    hyp = [h for h in hyp if h[2]]
    out: list[list[float | None]] = [[None, None] for _ in ref]
    for block in Levenshtein.opcodes(ref, [w for _, _, w in hyp]):
        if block.tag == "equal":
            for offset in range(block.src_end - block.src_start):
                start, end, _ = hyp[block.dest_start + offset]
                out[block.src_start + offset] = [start, end]
    return out


# Montreal Forced Aligner `japanese_mfa` IPA phones → OpenJTalk phone names.
_IPA_CONSONANT = {
    "k": "k", "ɡ": "g", "ŋ": "g", "s": "s", "ɕ": "sh", "z": "z", "ʑ": "j", "dʑ": "j", "t": "t", "tɕ": "ch",
    "ts": "ts", "d": "d", "dz": "z", "n": "n", "h": "h", "ɸ": "f", "b": "b", "p": "p", "m": "m", "ɾ": "r",
    "j": "y", "w": "w", "v": "v", "c": "ky", "ɟ": "gy", "ɲ": "ny", "ç": "hy", "ɾʲ": "ry", "mʲ": "my",
    "bʲ": "by", "pʲ": "py", "tʲ": "ty", "dʲ": "dy", "ɸʲ": "fy", "vʲ": "vy", "kʲ": "ky", "ɡʲ": "gy",
}
_IPA_VOWEL = {"a": "a", "i": "i", "ɯ": "u", "ɨ": "u", "e": "e", "o": "o"}
_NASALS = {"n", "m", "ŋ", "ɲ", "mʲ", "ɴ", "ɰ̃"}
_PAUSES = {"", "sil", "sp", "spn"}


def ipa_to_phones(phones: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """MFA Japanese phones to OpenJTalk-style ones: long vowels split in two, geminates become cl (or N) plus an
    onset at the release, nasals before a non-vowel become the moraic N, palatal onsets before i lose the glide."""
    out: list[tuple[float, float, str]] = []
    for index, (start, end, raw) in enumerate(phones):
        phone = raw.replace("\u0325", "")  # devoicing ring
        following = phones[index + 1][2].replace("\u0325", "").rstrip("ː") if index + 1 < len(phones) else ""
        if phone in _PAUSES:
            out.append((start, end, "pau"))
            continue
        long = phone.endswith("ː")
        base = phone.rstrip("ː")
        if base in _IPA_VOWEL:
            vowel = _IPA_VOWEL[base]
            if long:
                middle = (start + end) / 2
                out.extend([(start, middle, vowel), (middle, end, vowel)])
            else:
                out.append((start, end, vowel))
            continue
        if base in ("ɴ", "ɰ̃") or (base in _NASALS and following not in _IPA_VOWEL):
            out.append((start, end, "N"))
            continue
        if base == "ʔ":
            out.append((start, end, "cl"))
            continue
        consonant = _IPA_CONSONANT.get(base, "?")
        if long:
            out.extend([(start, end, "N" if base in _NASALS else "cl"), (end, end, consonant)])
        else:
            out.append((start, end, consonant))
    # キ is "k i" in OpenJTalk; MFA writes the palatal allophone before i.
    for index in range(1, len(out)):
        start, end, phone = out[index - 1]
        if out[index][2] == "i" and len(phone) > 1 and phone.endswith("y"):
            out[index - 1] = (start, end, phone[:-1])
    return out


def mfa_json_tiers(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    data = json.loads(path.read_text())
    return {name: [(float(s), float(e), str(label)) for s, e, label in tier["entries"]]
            for name, tier in data["tiers"].items()}


def run_mfa(root: Path, plan: dict[str, Any], set_name: str, language: str, records: list[dict[str, Any]], *,
            download: bool, jobs: int = 8) -> None:
    voter = plan["voters"][language]["hmm"]
    acoustic = fetch_asset(root, plan, voter["acoustic"], download=download)
    dictionary = fetch_asset(root, plan, voter["dictionary"], download=download)
    mfa = root / "tools" / "mfa" / "bin" / "mfa"
    if not mfa.exists():
        raise SystemExit(f"MFA is not installed at {mfa}; run `benchmarks/cli.py timing setup-mfa` first")
    work = root / "work" / "mfa" / set_name
    corpus, output = work / "corpus", work / "output"
    shutil.rmtree(work, ignore_errors=True)
    corpus.mkdir(parents=True)
    for record in records:
        (corpus / f"{record['clip']}.wav").symlink_to(record["audio"])
        text = " ".join(u["text"] for u in record["units"]) if language == "en" else record["text"]
        (corpus / f"{record['clip']}.lab").write_text(text + "\n")
    env = {"MFA_ROOT_DIR": str(root / "tools" / "mfa-root"), "PATH": f"{mfa.parent}:/usr/bin:/bin"}
    subprocess.run([str(mfa), "align", "--clean", "--overwrite", "-j", str(jobs), "--output_format", "json",
                    str(corpus), str(dictionary), str(acoustic), str(output)], check=True, env=env)
    clips: dict[str, Any] = {}
    for record in records:
        result = output / f"{record['clip']}.json"
        if not result.exists():
            clips[record["clip"]] = [[None, None] for _ in record["units"]]
            continue
        tiers = mfa_json_tiers(result)
        if language == "en":
            clips[record["clip"]] = units_from_words(record, [w for w in tiers["words"] if w[2] not in _PAUSES])
        else:
            clips[record["clip"]] = units_from_morae(record, phone_morae(ipa_to_phones(tiers["phones"])))
    write_votes(root / "sets" / set_name / "votes" / "hmm.json", "hmm", voter["family"], "hmm", clips)
