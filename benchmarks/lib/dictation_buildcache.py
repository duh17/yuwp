"""Cache of built `dictation-replay`/`CohereBench` products, so a second run at the same ref skips the build.

A build is a pure function of three things, and the cache key holds all three:

- the commit: `git archive <sha>` exports exactly that tree; for yuwp-kit its
  `Package.swift` pins the package (YuwpKit has no external dependencies), and
  an old oppi ref builds its `clients/apple/CohereBench`;
- the build flags (`BUILD_ARGS` for `swift build`, `OPPI_BUILD_ARGS` for the old
  `xcodebuild -scheme CohereBench`; the same tuple builds the command, so a
  change to the flags is a change to every key);
- the toolchain: the Swift compiler and Xcode (or Xcode and the Metal compiler
  for an old oppi ref).

A branch name is never part of the key: it resolves to a sha first, so a branch
that moved builds again and one that did not is a hit. An entry is the products
(`dictation-replay` and the SwiftPM resource bundle that holds CohereKit's
metallibs and Silero model, loading from next to the executable; or the old
`CohereBench` and `Cohere.metallib`) and `build.json`, which records the key's
inputs, what the exported CLI source supports and every file's size. It is
published by one rename from a staging directory, so a killed build leaves nothing
a later run could take for a finished one (its staging directory goes with the
next prune); an entry whose files do not match its record is a miss and is
rebuilt. The newest KEEP_ENTRIES stay, and an entry looked up in the last hour
never goes, so a run in flight keeps its binary; a replay that outlasts the hour
is not protected.

Only `dictation_engines` uses this; it holds no numpy or network import.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# What `swift build` builds for yuwp-kit. The build directory is inside the exported tree and not part of the key.
BUILD_ARGS = ("-c", "release")
# The old oppi CohereBench product, still built for oppi refs before its deletion.
OPPI_BUILD_ARGS = ("-scheme", "CohereBench", "-configuration", "Release")
SCHEMA = 2
KEEP_ENTRIES = 6
IN_USE_SECONDS = 3600
MANIFEST = "build.json"
PRODUCTS = ("dictation-replay",)
OPPI_PRODUCTS = ("CohereBench", "Cohere.metallib")


def swift_build_command() -> list[str]:
    return ["swift", "build", *BUILD_ARGS]


def bin_path_command() -> list[str]:
    return ["swift", "build", *BUILD_ARGS, "--show-bin-path"]


def xcodebuild_command(project: Path, derived_data: Path) -> list[str]:
    return [
        "xcodebuild", "-project", str(project), *OPPI_BUILD_ARGS,
        # One derived-data directory per ref: `git archive` restores the commit's (older)
        # mtimes, so a shared directory lets Xcode keep a stale binary and Metal library
        # from another ref.
        "-derivedDataPath", str(derived_data), "build",
    ]


def toolchain() -> str:
    """Swift compiler and Xcode versions: another toolchain builds another binary."""
    swift = subprocess.run(["swift", "--version"], check=True, capture_output=True, text=True).stdout
    xcode = subprocess.run(["xcodebuild", "-version"], check=True, capture_output=True, text=True).stdout
    return f"{' '.join(swift.split())}; {' '.join(xcode.split())}"


def oppi_toolchain() -> str:
    """Xcode and Metal compiler versions: an old oppi CohereBench build needs both."""
    xcode = subprocess.run(["xcodebuild", "-version"], check=True, capture_output=True, text=True).stdout
    metal = subprocess.run(["xcrun", "metal", "--version"], check=True, capture_output=True, text=True).stdout
    return f"{' '.join(xcode.split())}; {metal.splitlines()[0].strip()}"


def build_key(sha: str, toolchain_id: str, args: Sequence[str] | None = None) -> str:
    """`<sha9>-<digest>`: readable, and different for any change of sha, flags or toolchain."""
    flags = list(BUILD_ARGS if args is None else args)
    identity = {"schema": SCHEMA, "sha": sha, "args": flags, "toolchain": toolchain_id}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"{sha[:9]}-{digest[:12]}"


def tree_digest(directory: Path) -> str:
    """Content digest of every file under `directory` (names and bytes, not mtimes or modes)."""
    digest = hashlib.sha256()
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        digest.update(f"{path.relative_to(directory)}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as handle:
            while block := handle.read(1 << 22):
                digest.update(block)
    return digest.hexdigest()


def file_sizes(directory: Path) -> dict[str, int]:
    return {
        str(path.relative_to(directory)): path.stat().st_size
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != MANIFEST
    }


@dataclass(frozen=True)
class CachedBuild:
    path: Path
    manifest: dict[str, Any]

    @property
    def binary(self) -> Path:
        return self.path / self.manifest.get("binary", "dictation-replay")

    @property
    def metallib(self) -> Path | None:
        path = self.path / "Cohere.metallib"
        return path if path.exists() else None

    @property
    def bundles(self) -> list[Path]:
        return sorted(self.path.glob("*.bundle"))

    @property
    def capabilities(self) -> dict[str, bool]:
        return dict(self.manifest["capabilities"])


class BuildCache:
    def __init__(self, root: Path, keep: int = KEEP_ENTRIES) -> None:
        self.root = root
        self.keep = keep

    def lookup(self, key: str) -> CachedBuild | None:
        """The finished entry for `key`, or None when it is absent or does not match its record."""
        path = self.root / key
        try:
            manifest = json.loads((path / MANIFEST).read_text())
            if manifest.get("schema") != SCHEMA or manifest.get("key") != key:
                return None
            if file_sizes(path) != manifest.get("files"):
                return None
            os.utime(path / MANIFEST)
        except (OSError, ValueError):
            # Absent, unreadable, or removed by another run's prune while it was being checked.
            return None
        return CachedBuild(path=path, manifest=manifest)

    @contextmanager
    def building(self, on_wait: Callable[[], None] | None = None) -> Iterator[None]:
        """Held by the run that builds; another run that misses waits (`on_wait` says so) and then finds the entry."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".build.lock").open("w") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if on_wait is not None:
                    on_wait()
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def publish(
        self, key: str, products: Path, record: dict[str, Any], product_names: Sequence[str] = PRODUCTS
    ) -> CachedBuild:
        """Copy the built products from `products` into the cache and return the entry."""
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self.root / f".{key}.{os.getpid()}.staging"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        try:
            for name in product_names:
                shutil.copy2(products / name, staging / name)
            # SwiftPM resource bundles (CohereKit's metallibs and Silero model) load from next to the executable.
            for bundle in sorted(products.glob("*.bundle")):
                shutil.copytree(bundle, staging / bundle.name, symlinks=True)
            manifest = {
                "schema": SCHEMA,
                "key": key,
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **record,
                "files": file_sizes(staging),
            }
            (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            final = self.root / key
            shutil.rmtree(final, ignore_errors=True)
            os.rename(staging, final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self.prune(keep_key=key)
        return CachedBuild(path=final, manifest=manifest)

    def prune(self, keep_key: str) -> None:
        """Drop all but the newest `keep` entries, never the one in hand or one used in the last hour.

        A staging directory a killed build left behind goes once it is an hour old (a build
        in flight holds the build lock and renames its staging directory before it prunes).
        """
        now = time.time()
        entries = []
        for path in self.root.iterdir():
            manifest = path / MANIFEST
            if path.is_dir() and path.name.startswith(".") and path.name.endswith(".staging"):
                if now - path.stat().st_mtime > IN_USE_SECONDS:
                    shutil.rmtree(path, ignore_errors=True)
            elif path.is_dir() and not path.name.startswith(".") and manifest.exists():
                entries.append((manifest.stat().st_mtime, path))
        entries.sort(reverse=True)
        for used, path in entries[self.keep:]:
            if path.name != keep_key and now - used > IN_USE_SECONDS:
                shutil.rmtree(path, ignore_errors=True)
