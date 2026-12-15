"""Dictation replay front door: `benchmarks/cli.py dictation <prepare|run|report|evidence>`.

    uv run benchmarks/cli.py dictation prepare
    uv run benchmarks/cli.py dictation run --label yuwp-master --engine yuwp-stream:r2t2 --repeat 2
    uv run benchmarks/cli.py dictation run --label kit-v0.1.1 --engine oppi-cohere --kit-ref v0.1.1
    uv run benchmarks/cli.py dictation run --label kit-s0b-evidence --engine oppi-cohere --kit-ref <ref> \
        --silero-probs <vad-probs.jsonl>
    uv run benchmarks/cli.py dictation run --label kit-veto-<ref> --engine oppi-cohere --kit-ref <ref> --fast \
        --variant off='--veto-step-ctc-window off' --variant w08='--veto-step-ctc-window 0.8'
    uv run benchmarks/cli.py dictation report --before kit-v0.1.1 --after kit-v0.1.0
    uv run benchmarks/cli.py dictation evidence --label kit-s0b-evidence --field mean_logprob
    uv run benchmarks/cli.py dictation prepare --personal
    uv run benchmarks/cli.py dictation run --personal --label personal-<name> --engine oppi-cohere --kit-ref v0.1.1
    uv run benchmarks/cli.py dictation run --personal --label personal-<name> --engine yuwp-stream:r2t2 \
        --binary /Applications/Yuwp.app/Contents/MacOS/yuwp-asr
    uv run benchmarks/cli.py dictation report --personal --before personal-<a> --after personal-<b>
    uv run benchmarks/cli.py dictation prepare --dict-terms
    uv run benchmarks/cli.py dictation run --dict-terms --label dict-main --engine oppi-cohere --kit-ref v0.1.1
    uv run benchmarks/cli.py dictation run --dict-terms --label dict-proto --engine oppi-cohere --kit-ref <ref> \
        --variant base= --variant dict="--dictionary $PWD/benchmarks/fixtures/dictation-replay/dict-terms/dictionary.txt"
    uv run benchmarks/cli.py dictation report --dict-terms --before dict-proto-base --after dict-proto-dict

`prepare` fetches the pinned public assets, builds the clip sets and writes the
committed manifest; `run` replays them through the engine adapters and writes a
run summary; `report` compares two labels and writes report.md; `evidence`
reads one run's raw step timelines and reports per-step field distributions and
the best single threshold that separates noise-only from speech decode steps.
`--personal` swaps the public clip sets for the owner's saved Yuwp recordings
(`dictation_personal`: local-only data, aggregate-only committed artifact).
`--dict-terms` runs the dictionary-term eval (`dictation_dict`): synthetic term
sentences, near-miss negatives and the owner's takes that use a dictionary term,
scored for term recall and false insertions; it runs on this Mac only.

`run` of the public sets with the oppi-cohere engine builds YuwpKit's `dictation-replay`
CLI from the yuwp-kit ref (`--kit-ref`, or its old name `--oppi-ref`) and uses the Mac mini
as a second lane unless `--remote none`; `--fast` replays a fixed stratified fifth of every
set; each `--variant NAME=FLAGS` is one setting of a sweep that shares one build, one model
conversion and one engine process per lane (`dictation_replay`, `dictation_engines`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import (
    dictation_dict,
    dictation_evidence,
    dictation_personal,
    dictation_replay,
    dictation_report,
    dictation_sets,
)
from .dictation_engines import parse_variants
from .dictation_lanes import resolve_remote

SCENARIOS = {
    "prepare": "Fetch public assets, build the clip sets, write the committed manifest",
    "run": "Replay every clip through one or more engines and write a run summary",
    "report": "Compare two run labels per engine and per clip set",
    "evidence": "Per-step field distributions and the best single noise-veto threshold",
}


def print_usage() -> None:
    print("Usage: benchmarks/cli.py dictation <scenario> [options]\n")
    print("Scenarios:")
    for name, summary in SCENARIOS.items():
        print(f"  {name:<9} {summary}")
    print(
        "\nExamples:\n"
        "  uv run benchmarks/cli.py dictation prepare\n"
        "  uv run benchmarks/cli.py dictation run --label yuwp-master --engine yuwp-stream:r2t2 --repeat 2\n"
        "  uv run benchmarks/cli.py dictation run --label kit-v0.1.1 --engine oppi-cohere --kit-ref v0.1.1\n"
        "  uv run benchmarks/cli.py dictation run --label kit-s0b-evidence --engine oppi-cohere --kit-ref <ref>"
        " --silero-probs <vad-probs.jsonl>\n"
        "  uv run benchmarks/cli.py dictation run --label kit-veto-stepctc-0.9 --engine oppi-cohere"
        " --kit-ref <ref> --bench-arg=--veto-step-ctc --bench-arg=0.9\n"
        "  uv run benchmarks/cli.py dictation run --label kit-quick-shared --engine oppi-cohere"
        " --kit-ref v0.1.1 --jobs 1 --remote mac-mini --set noise-only --limit-per-set 5\n"
        "  uv run benchmarks/cli.py dictation run --label kit-screen-v0.1.1 --engine oppi-cohere"
        " --kit-ref v0.1.1 --fast\n"
        "  uv run benchmarks/cli.py dictation run --label kit-veto-v0.1.1 --engine oppi-cohere --kit-ref v0.1.1"
        " --fast --variant off='--veto-step-ctc-window off' --variant w08='--veto-step-ctc-window 0.8'\n"
        "  uv run benchmarks/cli.py dictation run --label kit-local-v0.1.1 --engine oppi-cohere"
        " --kit-ref v0.1.1 --remote none\n"
        "  uv run benchmarks/cli.py dictation report --before kit-v0.1.0 --after kit-v0.1.1\n"
        "  uv run benchmarks/cli.py dictation evidence --label kit-s0b-evidence\n"
        "  uv run benchmarks/cli.py dictation prepare --personal\n"
        "  uv run benchmarks/cli.py dictation run --personal --label personal-kit --engine oppi-cohere"
        " --kit-ref v0.1.1 --repeat 2 --jobs 3\n"
        "  uv run benchmarks/cli.py dictation report --personal --before personal-base --after personal-kit\n"
        "  uv run benchmarks/cli.py dictation prepare --dict-terms\n"
        "  uv run benchmarks/cli.py dictation run --dict-terms --label dict-proto --engine oppi-cohere"
        " --kit-ref <ref> --variant base= --variant dict='--dictionary <abs path>/dictionary.txt'\n"
        "  uv run benchmarks/cli.py dictation report --dict-terms --before dict-proto-base --after dict-proto-dict\n"
        "  uv run benchmarks/cli.py dictation run --dict-terms --label dict-apple-speech --engine apple-speech"
        " --variant base= --variant dict='--dictionary <abs path>/dictionary.txt'\n"
        "  uv run benchmarks/cli.py dictation report --dict-terms --language en --before dict-proto-base"
        " --after dict-apple-speech-base"
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="benchmarks/cli.py dictation")
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument(
        "--root", type=Path,
        help="benchmark data root (default: the main checkout's benchmarks/data/dictation-replay, "
             "or $YUWP_DICTATION_DATA)",
    )
    parser.add_argument("--set", action="append", dest="sets", help="limit to these clip sets")
    parser.add_argument("--limit-per-set", type=int, metavar="N",
                        help="run: take the first N clips of each selected set")
    parser.add_argument("--fast", action="store_true",
                        help="run: replay only the fast subset, a fixed stratified fifth of each clip set "
                             "(of the personal takes with --personal), to screen a change before a full run")
    parser.add_argument("--jobs", type=int, default=2, metavar="N",
                        help="run: split the clips across N engine processes on this Mac (default 2); "
                             "0 with --remote runs every clip on the remote Mac")
    parser.add_argument("--remote", metavar="HOST[:N]|none",
                        help="run: also run N engine processes on another Mac over ssh "
                             "(default 1); clips interleave over local and remote lanes, and only "
                             "the needed audio, the built dictation-replay, its resource bundle and "
                             "the converted model are copied there. Without the flag, oppi-cohere runs "
                             "of the public clip sets use one lane on mac-mini when it is reachable; "
                             "`none` stays on this Mac. --personal refuses the flag")
    parser.add_argument("--variant", action="append", dest="variants", metavar="NAME=FLAGS",
                        help="run: sweep this setting of the oppi-cohere engine's dictation-replay over "
                             "the same clips in one engine process, scored as the run <label>-NAME "
                             "(repeatable; e.g. --variant 'w08=--veto-step-ctc-window 0.8' "
                             "--variant w09='--veto-step-ctc-window 0.9')")
    parser.add_argument("--label", help="run label")
    parser.add_argument(
        "--engine", action="append",
        help="engine spec: oppi-cohere, yuwp-stream:r2t2, yuwp-stream:cohere-nano, yuwp-stream:cohere-2b; "
             "--dict-terms also apple-speech, apple-dictation (Apple's on-device SpeechAnalyzer, "
             "en-US takes only)",
    )
    parser.add_argument(
        "--kit-ref", "--oppi-ref", dest="oppi_ref", metavar="REF",
        help="yuwp-kit git ref for oppi-cohere (exported to scratch, never checked out); "
             "--oppi-ref is its old name",
    )
    parser.add_argument("--binary", type=Path, default=dictation_replay.DEFAULT_BINARY,
                        help="yuwp-asr binary for yuwp-stream and the reference aligner (default: this "
                             "checkout's release build; e.g. /Applications/Yuwp.app/Contents/MacOS/yuwp-asr "
                             "for the installed app as a baseline)")
    parser.add_argument("--repeat", type=int, default=1, help="re-run a few clips and compare timelines")
    parser.add_argument("--realtime", action="store_true", help="pace yuwp-stream sends at 1x real time")
    parser.add_argument("--force", action="store_true", help="rebuild audio that already exists")
    parser.add_argument("--check-only", action="store_true", help="verify pinned assets without downloading")
    parser.add_argument("--personal", action="store_true",
                        help="prepare/run/report the owner's saved Yuwp recordings (local-only, "
                             "this Mac only; the committed run artifact holds aggregates only)")
    parser.add_argument("--dict-terms", action="store_true",
                        help="prepare/run/report the dictionary-term eval (synthetic, negative and "
                             "personal groups; this Mac only). --limit-per-set limits each group; "
                             "report takes --before alone or with --after columns")
    parser.add_argument("--before", help="report: before run label")
    parser.add_argument("--after", action="append",
                        help="report: after run label (--personal: repeat for more columns)")
    parser.add_argument("--field", action="append", dest="fields",
                        help="evidence: per-step field to analyse (default: every extra field)")
    parser.add_argument("--silero-probs", type=Path,
                        help="run: `vad-bench vad-probs` output to join onto each decoded step")
    parser.add_argument("--bench-arg", action="append", dest="bench_args", metavar="ARG",
                        help="run: extra argument passed through to the engine's CLI (repeatable; "
                             "e.g. --bench-arg=--veto-step-ctc --bench-arg=0.9)")
    parser.add_argument("--out", type=Path, help="report/evidence: output path")
    parser.add_argument("--language", metavar="CODE",
                        help="--dict-terms report: rescore every run's personal group on the takes in "
                             "this language (e.g. en, the Apple engines' subset) from the local per-clip files")
    return parser.parse_args(argv)


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"--help", "-h", "help"}:
        print_usage()
        return 0
    args = parse_args(argv)
    if args.personal and args.dict_terms:
        print("--dict-terms already includes the personal takes; drop --personal", file=sys.stderr)
        return 2
    if args.personal:
        return personal(args)
    if args.dict_terms:
        return dict_terms(args)
    if args.scenario == "prepare":
        return dictation_sets.prepare(
            sets=args.sets,
            force=args.force,
            check_only=args.check_only,
            binary=args.binary,
            root_arg=args.root,
        )
    if args.scenario == "evidence":
        if not args.label:
            print("evidence needs --label", file=sys.stderr)
            return 2
        return dictation_evidence.main(
            label=args.label,
            fields=args.fields,
            engines=args.engine,
            root_arg=args.root,
            out=args.out,
        )
    if args.scenario == "run":
        if not args.label or not args.engine:
            print("run needs --label and at least one --engine", file=sys.stderr)
            return 2
        try:
            remote, explicit = resolve_remote(args.remote)
            variants = parse_variants(args.variants)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        return dictation_replay.run(
            label=args.label,
            engines=args.engine,
            sets=args.sets,
            binary=args.binary,
            oppi_ref=args.oppi_ref,
            repeat=args.repeat,
            realtime=args.realtime,
            root_arg=args.root,
            silero_probs=args.silero_probs,
            bench_args=args.bench_args,
            limit_per_set=args.limit_per_set,
            fast=args.fast,
            jobs=args.jobs,
            remote=remote,
            remote_optional=not explicit,
            variants=variants,
        )
    if not args.before or not args.after or len(args.after) != 1:
        print("report needs --before and one --after", file=sys.stderr)
        return 2
    return dictation_report.main(before_label=args.before, after_label=args.after[0], out=args.out)


def dict_terms(args: argparse.Namespace) -> int:
    if args.scenario == "prepare":
        return dictation_dict.prepare(root_arg=args.root, force=args.force)
    if args.scenario == "run":
        if not args.label or not args.engine:
            print("run needs --label and --engine", file=sys.stderr)
            return 2
        try:
            variants = parse_variants(args.variants)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        return dictation_dict.run(
            label=args.label,
            engines=args.engine,
            binary=args.binary,
            oppi_ref=args.oppi_ref,
            repeat=args.repeat,
            root_arg=args.root,
            bench_args=args.bench_args,
            jobs=args.jobs,
            remote=args.remote,
            limit=args.limit_per_set,
            variants=variants,
        )
    if args.scenario == "report":
        if not args.before:
            print("report needs --before (and optional --after columns)", file=sys.stderr)
            return 2
        return dictation_dict.report([args.before, *(args.after or [])], args.out, language=args.language,
                                     root_arg=args.root)
    print(f"--dict-terms does not apply to {args.scenario}", file=sys.stderr)
    return 2


def personal(args: argparse.Namespace) -> int:
    if args.scenario == "prepare":
        return dictation_personal.prepare(root_arg=args.root, binary=args.binary, force=args.force)
    if args.scenario == "run":
        if not args.label or not args.engine:
            print("run needs --label and an --engine (oppi-cohere or yuwp-stream:<config>)", file=sys.stderr)
            return 2
        try:
            variants = parse_variants(args.variants)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        return dictation_personal.run(
            label=args.label,
            engines=args.engine,
            binary=args.binary,
            oppi_ref=args.oppi_ref,
            repeat=args.repeat,
            root_arg=args.root,
            bench_args=args.bench_args,
            jobs=args.jobs,
            remote=args.remote,
            limit=args.limit_per_set,
            fast=args.fast,
            variants=variants,
        )
    if args.scenario == "report":
        if not args.before or not args.after:
            print("report needs --before and --after", file=sys.stderr)
            return 2
        return dictation_personal.report([args.before, *args.after], args.out)
    print(f"--personal does not apply to {args.scenario}", file=sys.stderr)
    return 2
