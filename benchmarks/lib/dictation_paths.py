"""Where the dictation replay harness keeps its local-only data.

Worktrees of one repo share a single `.git`, and removing a worktree must not
delete the downloads and timelines with it. `main_checkout()` therefore resolves
the checkout that owns the git directory through `git rev-parse
--git-common-dir` (the same rule the README states for the `turn` eval root), and
the data root defaults to that checkout's git-ignored
`benchmarks/data/dictation-replay/`.

Override with `--root <dir>` or `YUWP_DICTATION_DATA`.

This module stays free of third-party imports: `dictation_evidence` and its unit
tests read timelines here without numpy.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DICTATION_DATA_ENV = "YUWP_DICTATION_DATA"


def main_checkout() -> Path:
    """The checkout that owns the git directory, i.e. not this linked worktree.

    `<main>/.git` is the common git dir in both a main checkout (`git rev-parse`
    prints `.git`) and a linked worktree (it prints the main checkout's path).
    """
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--git-common-dir"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return REPO_ROOT
    path = Path(common).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    return path.parent if path.name == ".git" else path


MAIN_CHECKOUT = main_checkout()
DATA_DIR = MAIN_CHECKOUT / "benchmarks" / "data" / "dictation-replay"


def resolve_root(explicit: Path | None) -> Path:
    """The local-only data root: the main checkout unless a flag or env var says otherwise."""
    value: Path | str = explicit or os.environ.get(DICTATION_DATA_ENV) or DATA_DIR
    return Path(value).expanduser()
