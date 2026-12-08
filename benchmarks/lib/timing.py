"""Word-timing reference sets (English + Japanese) and their scorer.

    uv run benchmarks/cli.py timing setup-mfa                 # MFA in a scratch micromamba env
    uv run benchmarks/cli.py timing fetch                     # public sets: download, verify, clip manifests
    uv run benchmarks/cli.py timing import --set NAME --clips clips.jsonl --meta set.json  # any other set
    uv run benchmarks/cli.py timing align --set fm44          # run the reference aligners (voters)
    uv run benchmarks/cli.py timing build --set fm44          # consensus (+ method check if human.json)
    uv run benchmarks/cli.py timing score --set fm44 --hyp system.jsonl
    uv run benchmarks/cli.py timing qwen3 --set fm44          # today's Qwen3 forced aligner, scored
    uv run benchmarks/cli.py timing native --set fm44 --model <dir> --label cohere-2b  # a model's own heads
    uv run benchmarks/cli.py timing spotcheck                 # listening pages + TextGrids

Hypothesis input: JSONL (or a JSON list) of `{"clip": id, "items": [{"text",
"start", "end"}]}` with seconds; items are whatever the system emits (words,
tokens, characters). Method, sources and limits:
benchmarks/fixtures/word-timing/README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import timing_sources as sources
from .timing_score import (
    build_consensus_clip,
    calibration,
    compare_references,
    load_hypotheses,
    render,
    score_reference,
    summarize,
    tie_abutting_ends,
)

REPO_ROOT = sources.REPO_ROOT
FIXTURES = REPO_ROOT / "benchmarks" / "fixtures" / "word-timing"
VOTER_DIR = Path(__file__).resolve().parent / "timing_voters"
ALIGN_TEST = REPO_ROOT / ".build" / "out" / "Products" / "Release" / "align-test"
QWEN3_ALIGNER = Path.home() / "Library" / "Application Support" / "Yuwp" / "models" / \
    "mlx-community--Qwen3-ForcedAligner-0.6B-8bit"
VOTERS = ("hmm", "w2v2", "fastconformer")
ANCHOR = 0  # the HMM voter (10 ms frames)
METHOD_GATE = {"median_abs_ms": 15.0, "within_20ms": 0.90}
SWEEP_MS = (20, 30, 40, 60, 80)


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr, flush=True)


def set_dir(root: Path, name: str) -> Path:
    return root / "sets" / name


def reference_path(root: Path, name: str) -> Path:
    local = set_dir(root, name) / "reference.json"
    return local if local.exists() else FIXTURES / "references" / f"{name}.json"


# MARK: - setup / fetch / align


def setup_mfa(args: argparse.Namespace) -> int:
    tools = args.root / "tools"
    micromamba = tools / "bin" / "micromamba"
    if not micromamba.exists():
        tools.mkdir(parents=True, exist_ok=True)
        archive = sources.fetch_asset(args.root, sources.load_plan(), "micromamba", download=True)
        with tarfile.open(archive) as tf:
            tf.extract("bin/micromamba", tools, filter="data")
    env = {**os.environ, "MAMBA_ROOT_PREFIX": str(tools / "mamba")}
    subprocess.run([str(micromamba), "create", "-y", "-p", str(tools / "mfa"), "-c", "conda-forge",
                    "python=3.12", "montreal-forced-aligner=3", "sudachipy", "sudachidict-core", "spacy"],
                   check=True, env=env)
    return 0


def fetch(args: argparse.Namespace) -> int:
    plan = sources.load_plan()
    for name in args.set or list(sources.PREPARERS):
        records = sources.PREPARERS[name](args.root, plan, not args.check_only)
        minutes = sum(r["duration"] for r in records) / 60
        units = sum(len(r["units"]) for r in records)
        eprint(f"[{name}] {len(records)} clips, {minutes:.1f} min, {units} units")
    return 0


def align(args: argparse.Namespace) -> int:
    plan = sources.load_plan()
    for name in args.set:
        directory = set_dir(args.root, name)
        meta = sources.read_set(directory)
        language = meta["language"]
        clips = directory / "clips.jsonl"
        for voter in args.voter or VOTERS:
            if voter in meta["external_voters"]:
                continue  # imported with the set
            spec = plan["voters"][language][voter]
            out = directory / "votes" / f"{voter}.json"
            eprint(f"[{name}] voter {voter}: {spec.get('model', spec['family'])}")
            if voter == "hmm":
                sources.run_mfa(args.root, plan, name, language, sources.read_clips(directory), download=True)
                continue
            script = VOTER_DIR / f"{spec['tool']}.py"
            env = {**os.environ, "HF_HOME": str(args.root / "tools" / "hf")}
            subprocess.run(["uv", "run", "--script", str(script), "--clips", str(clips), "--out", str(out),
                            "--model", spec["model"], "--revision", spec["revision"], "--voter", voter],
                           check=True, env=env)
    return 0


# MARK: - build


def load_votes(directory: Path) -> dict[str, dict[str, Any]]:
    return {voter: json.loads((directory / "votes" / f"{voter}.json").read_text())["clips"] for voter in VOTERS}


def consensus_reference(meta: dict[str, Any], plan: dict[str, Any], clips: list[dict[str, Any]],
                        votes: dict[str, dict[str, Any]], spread_ms: float, voters: tuple[str, ...], *,
                        anchored: bool = True) -> dict[str, Any]:
    """Anchored (adopted): each CTC voter's ends at unpaused boundaries tied to its next start, then shifted by
    its set-level offset to the HMM voter; kept when all voters agree, reference = the HMM time.
    Unanchored (the research plan's rule): raw votes, reference = their median."""
    language = meta["language"]
    voter_clips = [votes[v] for v in voters]
    if anchored:
        anchor_clips = voter_clips[ANCHOR]
        voter_clips = [v if i == ANCHOR else {c: tie_abutting_ends(units, anchor_clips[c]) for c, units in v.items()}
                       for i, v in enumerate(voter_clips)]
    offsets = calibration(voter_clips, ANCHOR) if anchored else None
    out_clips = []
    for clip in clips:
        ref, _, _ = build_consensus_clip(clip, [v[clip["clip"]] for v in voter_clips], spread_ms / 1000,
                                         ANCHOR if anchored else None, offsets)
        out_clips.append(ref)
    rule = (f"a unit start or end is kept only when all {len(voters)} voters time it and, after each CTC voter's "
            f"end at a boundary the HMM voter places with no pause is replaced by its start of the next unit and "
            f"each CTC voter is shifted by its median offset to the HMM voter over the set (start and end "
            f"separately), their spread (max - min) is at most {spread_ms:g} ms; the reference time is the HMM "
            f"voter's" if anchored else
            f"a unit start or end is kept only when all {len(voters)} voters time it and their spread "
            f"(max - min) is at most {spread_ms:g} ms; the reference time is their median")
    return {
        "schema_version": 1, "set": meta["name"], "language": language,
        "selection": meta["selection"],
        "sources": meta["sources"],
        "method": {
            "rule": rule,
            "spread_limit_ms": spread_ms,
            "calibration_ms": None if offsets is None else {
                v: {"start": round(o[0] * 1000, 1), "end": round(o[1] * 1000, 1)} for v, o in zip(voters, offsets)},
            "voters": {v: meta["external_voters"].get(v) or plan["voters"][language][v]["family"] for v in voters},
            "units": "words" if language == "en" else
                     "kana morae and kanji runs inside UniDic short-unit tokens; spelled long vowels join the mora "
                     "before them",
        },
        "clips": out_clips,
    }


def coverage(reference: dict[str, Any]) -> dict[str, Any]:
    total = kept = token_total = token_kept = 0
    for clip in reference["clips"]:
        edges = {(t["units"][0], "start") for t in clip["tokens"]} | {(t["units"][1] - 1, "end")
                                                                       for t in clip["tokens"]}
        for index, unit in enumerate(clip["units"]):
            for kind in ("start", "end"):
                total += 1
                kept += unit[kind] is not None
                if (index, kind) in edges:
                    token_total += 1
                    token_kept += unit[kind] is not None
    minutes = sum(c.get("duration", 0) for c in reference["clips"]) / 60
    return {"clips": len(reference["clips"]), "minutes": round(minutes, 2), "boundaries": total,
            "kept": kept, "coverage": kept / total if total else None,
            "token_boundaries": token_total, "token_kept": token_kept,
            "token_coverage": token_kept / token_total if token_total else None}


def human_reference(directory: Path) -> dict[str, Any] | None:
    """The set's human unit times as a reference, or None when the set has none."""
    path = directory / "human.json"
    if not path.exists():
        return None
    meta = sources.read_set(directory)
    human = json.loads(path.read_text())["clips"]
    out = [build_consensus_clip(clip, [human[clip["clip"]]], 0.0)[0]
           for clip in sources.read_clips(directory) if clip["clip"] in human]
    return {"set": f"{meta['name']}-human", "language": meta["language"], "clips": out}


def method_check(meta: dict[str, Any], plan: dict[str, Any], clips: list[dict[str, Any]], votes: dict[str, Any],
                 human: dict[str, Any]) -> dict[str, Any]:
    language = meta["language"]
    gold = {c["clip"]: c for c in human["clips"]}

    def against_human(reference_clips: list[dict[str, Any]]) -> dict[str, Any]:
        return summarize([s for r in reference_clips if r["clip"] in gold
                          for s in compare_references(r, gold[r["clip"]])], language)

    report: dict[str, Any] = {"voters": {}, "rules": {}, "adopted": rule_label(plan_voters(plan), True),
                              "level": "word" if language == "en" else "character"}
    for voter in VOTERS:
        report["voters"][voter] = against_human(
            [build_consensus_clip(c, [votes[voter][c["clip"]]], 1e9)[0] for c in clips])
    for voters, anchored in ((VOTERS, False), (VOTERS, True), (("hmm", "w2v2"), True)):
        rows = report["rules"].setdefault(rule_label(voters, anchored), {})
        for spread in SWEEP_MS:
            reference = consensus_reference(meta, plan, clips, votes, spread, voters, anchored=anchored)
            rows[spread] = against_human(reference["clips"])
    return report


def rule_label(voters: tuple[str, ...], anchored: bool) -> str:
    return f"{'anchored' if anchored else 'median (plan)'}: {' + '.join(voters)}"


def plan_voters(plan: dict[str, Any]) -> tuple[str, ...]:
    return tuple(plan["consensus_voters"])


def method_table(report: dict[str, Any]) -> str:
    lines = ["| consensus | context | kept / human | median ms | mean ms | p90 ms | bias ms | ≤20 ms | ≤50 ms | gate |",
             "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | :-- |"]

    def row(label: str, context: str, s: dict[str, Any]) -> str:
        if not s["scored"]:
            return f"| {label} | {context} | 0/{s['reference']} | — | — | — | — | — | — | — |"
        gate = s["median_abs_ms"] <= METHOD_GATE["median_abs_ms"] and s["within_20ms"] >= METHOD_GATE["within_20ms"]
        return (f"| {label} | {context} | {s['scored']}/{s['reference']} ({s['coverage'] * 100:.1f}%) | "
                f"{s['median_abs_ms']:.1f} | {s['mean_abs_ms']:.1f} | {s['p90_abs_ms']:.1f} | {s['bias_ms']:+.1f} | "
                f"{s['within_20ms'] * 100:.1f}% | {s['within_50ms'] * 100:.1f}% | {'PASS' if gate else 'FAIL'} |")

    level = report["level"]
    for voter, summary in report["voters"].items():
        lines.append(row(f"{voter} alone", "all", summary[level]["both"]["all"]))
    for label, rows in report["rules"].items():
        contexts = ("all", "inner", "pause_adjacent") if label == report["adopted"] else ("all",)
        for spread, summary in rows.items():
            for context in contexts:
                lines.append(row(f"{label}, ≤ {spread} ms", context, summary[level]["both"][context]))
    return "\n".join(lines) + "\n"


def build(args: argparse.Namespace) -> int:
    plan = sources.load_plan()
    spread_ms = args.spread_ms if args.spread_ms is not None else float(plan["spread_limit_ms"])
    for name in args.set:
        directory = set_dir(args.root, name)
        meta = sources.read_set(directory)
        clips = sources.read_clips(directory)
        votes = load_votes(directory)
        reference = consensus_reference(meta, plan, clips, votes, spread_ms, plan_voters(plan))
        for clip, record in zip(reference["clips"], clips):
            clip["duration"] = record["duration"]
        (directory / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1) + "\n")
        summary = coverage(reference)
        eprint(f"[{name}] {json.dumps(summary)}")
        if meta["commit_reference"]:
            target = FIXTURES / "references" / f"{name}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(reference, ensure_ascii=False, separators=(",", ":")) + "\n")
        human = human_reference(directory)
        if human is not None:
            report = method_check(meta, plan, clips, votes, human)
            (directory / "method-check.json").write_text(json.dumps(report, indent=1) + "\n")
            print(method_table(report))
    return 0


# MARK: - score / qwen3


def score(args: argparse.Namespace) -> int:
    reference = json.loads((args.reference or reference_path(args.root, args.set)).read_text())
    if args.against_human:
        reference = human_reference(set_dir(args.root, args.set))
        if reference is None:
            raise SystemExit(f"{args.set} has no human.json")
    result = score_reference(reference, load_hypotheses(args.hyp))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    print(render(result["summary"], f"{args.hyp.name} vs {result['set']} ({result['clips']} clips, "
                                    f"{result['clips_without_hypothesis']} without output)"))
    return 0


ALIGN_LINE = re.compile(r"^\s*(-?[\d.]+) → \s*(-?[\d.]+)  (.*)$")


def qwen3_items(binary: Path, model: Path, clip: dict[str, Any]) -> dict[str, Any]:
    result = subprocess.run([str(binary), str(model), clip["audio"], clip["text"]],
                            capture_output=True, text=True, check=True)
    items = []
    for line in result.stdout.splitlines():
        match = ALIGN_LINE.match(line)
        if match:
            items.append({"text": match[3], "start": float(match[1]), "end": float(match[2])})
    return {"clip": clip["clip"], "items": items}


def write_and_score(root: Path, name: str, out: Path, records: list[dict[str, Any]], label: str) -> None:
    """Write a system's run of one set and score it (also against human labels when the set has them)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    eprint(f"[{name}] wrote {out}")
    reference = json.loads(reference_path(root, name).read_text())
    hypotheses = load_hypotheses(out)
    result = score_reference(reference, hypotheses)
    (out.with_suffix(".score.json")).write_text(json.dumps(result, indent=1) + "\n")
    print(render(result["summary"], f"{label} vs {name} consensus"))
    human = human_reference(set_dir(root, name))
    if human is not None:
        result = score_reference(human, hypotheses)
        (out.with_name(f"{name}.human.score.json")).write_text(json.dumps(result, indent=1) + "\n")
        print(render(result["summary"], f"{label} vs {name} human labels"))


def qwen3(args: argparse.Namespace) -> int:
    if not args.aligner_bin.exists():
        raise SystemExit(f"missing {args.aligner_bin}: swift build -c release -Xcc -DNDEBUG -Xcxx -DNDEBUG "
                         "--product align-test")
    for name in args.set:
        clips = sources.read_clips(set_dir(args.root, name))
        with ThreadPoolExecutor(args.jobs) as pool:
            records = list(pool.map(lambda c: qwen3_items(args.aligner_bin, args.model, c), clips))
        write_and_score(args.root, name, args.root / "runs" / "qwen3-aligner" / f"{name}.jsonl", records,
                        "Qwen3-ForcedAligner (align-test, reference text)")
    return 0


def native(args: argparse.Namespace) -> int:
    """A batch model's own word timing through a scratch `yuwp-asr serve` (never :7936):
    `verbose_json` words per clip, with the reference text as `text` (forced alignment)
    or without it (the model transcribes and times; the scorer matches the text)."""
    from .multilingual_subtitles import QWEN_06, free_port, get_json, post_multipart

    port = free_port(args.port)
    run_dir = args.root / "runs" / f"{args.label}-{args.mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [str(args.server), "serve", "--transport", "http", "--host", "127.0.0.1", "--port", str(port),
               "--model", str(QWEN_06), "--batch-model", str(args.model)]
    with (run_dir / "server.log").open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise SystemExit(f"server did not start; see {run_dir / 'server.log'}")
                try:
                    if get_json(f"http://127.0.0.1:{port}/v1/info").get("status") == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            for name in args.set:
                records = []
                for clip in sources.read_clips(set_dir(args.root, name)):
                    fields = {"response_format": "verbose_json", "timestamp_granularities[]": "word",
                              "timestamp_source": "native", "language": clip["language"]}
                    if args.mode == "reference":
                        fields["text"] = clip["text"]
                    payload = json.loads(post_multipart(f"http://127.0.0.1:{port}/v1/audio/transcriptions",
                                                        Path(clip["audio"]), fields))
                    if "words" not in payload:
                        raise SystemExit(f"{clip['clip']}: {payload}")
                    records.append({"clip": clip["clip"], "text": payload["text"], "items": [
                        {"text": w["word"], "start": w["start"], "end": w["end"]} for w in payload["words"]]})
                write_and_score(args.root, name, run_dir / f"{name}.jsonl", records,
                                f"{args.label} native timing ({args.mode} text)")
        finally:
            process.terminate()
            process.wait(timeout=30)
    return 0


def spotcheck(args: argparse.Namespace) -> int:
    from .timing_spotcheck import write_spotcheck

    by_language: dict[str, list[str]] = {}
    for directory in sorted((args.root / "sets").iterdir()):
        if (directory / "reference.json").exists():
            by_language.setdefault(sources.read_set(directory)["language"], []).append(directory.name)
    for language, names in by_language.items():
        if args.language and language != args.language:
            continue
        path = write_spotcheck(args.root, language, names, args.count, sources.load_plan()["seed"],
                               args.out or args.root / "spotcheck")
        print(path)
    return 0


def import_(args: argparse.Namespace) -> int:
    meta = json.loads(args.meta.read_text())
    votes = dict(item.split("=", 1) for item in args.vote)
    records = sources.import_set(args.root, args.set, args.clips, meta, human=args.human,
                                 votes={voter: Path(path) for voter, path in votes.items()})
    minutes = sum(r["duration"] for r in records) / 60
    eprint(f"[{args.set}] {len(records)} clips, {minutes:.1f} min, {sum(len(r['units']) for r in records)} units")
    return 0



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=sources.DATA_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup-mfa", help="install Montreal Forced Aligner into a scratch micromamba env")
    p = sub.add_parser("fetch", help="download + verify sources, write clip manifests")
    p.add_argument("--set", action="append", choices=list(sources.PREPARERS))
    p.add_argument("--check-only", action="store_true")
    p = sub.add_parser("import", help="bring any set (audio + transcript, optional timed words/phones) into sets/")
    p.add_argument("--set", required=True, help="set name")
    p.add_argument("--clips", type=Path, required=True, help='JSONL: {"clip", "audio", "text"} per line')
    p.add_argument("--meta", type=Path, required=True,
                   help="set.json without name: language, selection, sources (url, sha256, license), "
                        "external_voters")
    p.add_argument("--human", type=Path, help='JSONL: {"clip", "words"|"phones": [[start, end, label]]}')
    p.add_argument("--vote", action="append", default=[], metavar="VOTER=PATH",
                   help="an imported voter's timed words or phones, same JSONL as --human")
    p = sub.add_parser("align", help="run reference aligners")
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--voter", action="append", choices=VOTERS)
    p = sub.add_parser("build", help="consensus references; method check when the set has human.json")
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--spread-ms", type=float)
    p = sub.add_parser("score", help="score a system's timings")
    p.add_argument("--set", required=True)
    p.add_argument("--hyp", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--against-human", action="store_true", help="score against the set's human.json")
    p.add_argument("--json", type=Path)
    p = sub.add_parser("qwen3", help="run today's Qwen3 forced aligner on the reference text and score it")
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--aligner-bin", type=Path, default=ALIGN_TEST)
    p.add_argument("--model", type=Path, default=QWEN3_ALIGNER)
    p.add_argument("--jobs", type=int, default=2)
    p = sub.add_parser("native", help="run a batch model's own word timing through a scratch server and score it")
    p.add_argument("--set", action="append", required=True)
    p.add_argument("--model", type=Path, required=True, help="batch model directory (Cohere Transcribe 2, Nano)")
    p.add_argument("--label", required=True, help="run name under runs/")
    p.add_argument("--mode", choices=["reference", "transcribe"], default="reference",
                   help="reference: align the reference text; transcribe: the model's own transcript")
    p.add_argument("--server", type=Path, default=ALIGN_TEST.with_name("yuwp-asr"))
    p.add_argument("--port", type=int, default=7971, help="first scratch port to try")
    p = sub.add_parser("spotcheck", help="listening pages + TextGrids for the owner")
    p.add_argument("--language", choices=["en", "ja"])
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--out", type=Path, help="default: <root>/spotcheck")
    args = parser.parse_args()
    args.root = args.root.expanduser().resolve()
    if args.command not in ("fetch", "import"):
        names = args.set if isinstance(getattr(args, "set", None), list) else [getattr(args, "set", None)]
        for name in filter(None, names):
            if not (set_dir(args.root, name) / "set.json").exists():
                parser.error(f"no set {name!r} under {args.root / 'sets'} (fetch or import it first)")
    return args


def main() -> int:
    args = parse_args()
    handlers = {"setup-mfa": setup_mfa, "fetch": fetch, "align": align, "build": build, "score": score,
                "import": import_, "qwen3": qwen3, "native": native, "spotcheck": spotcheck}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
