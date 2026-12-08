"""Datasets whose licence restricts commercial use, or that need an account, are benchmarked
locally only (`benchmarks/local/`, ignored). This test fails when a tracked file's path or
text names one. The names are kept as SHA-256 prefixes so the check does not name them
itself; `benchmarks/local/restricted-names.txt` (one name per line), when present, adds
plain names to the same check.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_NAMES = REPO_ROOT / "benchmarks" / "local" / "restricted-names.txt"
RESTRICTED_SHA256_PREFIXES = {
    "bf295d80c6a6afac", "04c04364bd79d104", "efb2db897053ae0e", "fb2dc5b5d6b1acec", "2891e04535c7f072",
    "60541caefbac96d5", "fe88500ca2d8d16a", "5bf4a9142c55bf58", "ac0fdcea4e85e75b", "901eb03d301b1769",
    "358ff6243f1897f6",
}
COMPOUND = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
PIECE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+|[A-Za-z]+[0-9]+")
SEPARATOR = re.compile(r"([-_.])")


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def candidates(text: str) -> set[str]:
    """Every word a name could hide in: dotted/dashed compounds, runs of up to three of their parts
    joined as written, each alphanumeric part, and camelCase pieces; all lower-cased."""
    out: set[str] = set()
    for compound in COMPOUND.findall(text):
        parts = SEPARATOR.split(compound)  # word, sep, word, sep, ...
        words = parts[0::2]
        for start in range(len(words)):
            for length in range(1, min(3, len(words) - start) + 1):
                out.add("".join(parts[2 * start:2 * (start + length) - 1]).lower())
        for word in words:
            out.update(piece.lower() for piece in PIECE.findall(word))
            out.add(word.lower().strip("0123456789"))
    return out


def restricted_hits(paths: list[str], read, prefixes: set[str], local_names: list[str]) -> list[str]:
    hits = []
    for path in paths:
        data = read(path)
        text = path + "\n" + ("" if data is None or b"\0" in data[:8192] else data.decode("utf-8", "replace"))
        if any(digest(token) in prefixes for token in candidates(text)):
            hits.append(path)
        elif local_names and any(name in text.lower() for name in local_names):
            hits.append(path)
    return hits


class RestrictedDatasetTests(unittest.TestCase):
    def test_tracked_files_name_no_restricted_dataset(self) -> None:
        paths = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True
                               ).stdout.decode().split("\0")
        local = [line.strip().lower() for line in LOCAL_NAMES.read_text().splitlines()
                 if line.strip() and not line.startswith("#")] if LOCAL_NAMES.exists() else []

        def read(path: str) -> bytes | None:
            file = REPO_ROOT / path
            return file.read_bytes() if file.is_file() else None

        self.assertEqual(restricted_hits([p for p in paths if p], read, RESTRICTED_SHA256_PREFIXES, local), [])

    def test_names_are_found_inside_paths_compounds_and_camel_case(self) -> None:
        # Stand-in names, hashed the same way, so this test names nothing restricted.
        prefixes = {digest("zorblax"), digest("ab-cd")}
        texts = {"a.py": b"url = 'http://x/zorblax_v1.1.zip'", "b.py": b"def prepareZorblax(): pass",
                 "c.json": b'{"host": "ab-cd.example.net"}', "zorblax/README.md": b"",
                 "d.txt": b"ZORBLAX5000", "e.txt": b"zorblaxian and abcd are fine"}
        hits = restricted_hits(list(texts), texts.get, prefixes, [])
        self.assertEqual(hits, ["a.py", "b.py", "c.json", "zorblax/README.md", "d.txt"])


if __name__ == "__main__":
    unittest.main()
