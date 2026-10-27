"""Realtime turn-detection eval front door: `benchmarks/cli.py turn <scenario>`."""

from __future__ import annotations

import importlib
import sys

SCENARIOS: dict[str, tuple[str, str, str]] = {
    "sources": (
        "Materialize labeled source clips (human: smart-turn test set; synth: Yuwp TTS + aligner)",
        "lib.turn_sources",
        "benchmarks/cli.py turn sources human",
    ),
    "build-set": (
        "Compose 24 kHz trials + per-trial JSON labels (headline / full sets)",
        "lib.turn_set",
        "benchmarks/cli.py turn build-set",
    ),
    "replay": (
        "Stream a trial set to /v1/realtime on an absolute 20 ms schedule and score it",
        "lib.turn_replay",
        "benchmarks/cli.py turn replay --url ws://127.0.0.1:7950 --set headline --turn server_vad:2000",
    ),
    "sim": (
        "Offline turn-detector simulator: server_vad reproduction + Smart Turn policy sweep",
        "lib.turn_sim",
        "benchmarks/cli.py turn sim sweep --set full",
    ),
    "report": (
        "Markdown tables from replay runs and sim results",
        "lib.turn_report",
        "benchmarks/cli.py turn report",
    ),
}


def print_usage() -> None:
    print("Usage: benchmarks/cli.py turn <scenario> [options]\n")
    print("Scenarios:")
    for name, (summary, _, example) in SCENARIOS.items():
        print(f"  {name:<10} {summary}")
        print(f"             e.g. {example}")
    print("\nRun `benchmarks/cli.py turn <scenario> --help` for options.")


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"--help", "-h", "help"}:
        print_usage()
        return 0
    entry = SCENARIOS.get(argv[0])
    if entry is None:
        print(f"Unknown turn scenario: {argv[0]}\n", file=sys.stderr)
        print_usage()
        return 1
    module = importlib.import_module(entry[1])
    old_argv = sys.argv
    try:
        sys.argv = [f"benchmarks/turn {argv[0]}"] + argv[1:]
        result = module.main()
        return int(result) if result is not None else 0
    finally:
        sys.argv = old_argv
