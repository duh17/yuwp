"""Unit tests for the dictation-replay build cache from yuwp-kit: what invalidates a key and what counts as a finished entry."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from benchmarks.lib import dictation_buildcache as buildcache
from benchmarks.lib.dictation_buildcache import BuildCache, build_key, tree_digest

SHA = "dcb83fce29fd1a2b3c4d5e6f708192a3b4c5d6e7"
TOOLCHAIN = "Xcode 27.0 Build version 27A266a; Apple metal version 32023.921"
RECORD = {"sha": SHA, "ref": "main", "capabilities": {"variants": True}}


def products(root: Path) -> Path:
    """A fake `swift build -c release` products directory."""
    root.mkdir(parents=True)
    (root / "dictation-replay").write_bytes(b"binary")
    bundle = root / "YuwpKit_CohereKit.bundle" / "Contents" / "Resources"
    metal = bundle / "Metal"
    metal.mkdir(parents=True)
    (metal / "Cohere-macosx.metallib").write_bytes(b"metallib")
    (bundle / "silero.mlmodelc").write_bytes(b"silero")
    (root / "dictation-replay.dSYM").mkdir()
    (root / "dictation-replay.dSYM" / "ignored").write_bytes(b"x" * 100)
    return root


def test_the_key_follows_the_commit_the_flags_and_the_toolchain(monkeypatch: pytest.MonkeyPatch) -> None:
    key = build_key(SHA, TOOLCHAIN)
    assert key == build_key(SHA, TOOLCHAIN)
    assert key.startswith(SHA[:9])
    assert build_key("0" * 40, TOOLCHAIN) != key
    assert build_key(SHA, TOOLCHAIN.replace("27A266a", "27A300")) != key
    monkeypatch.setattr(buildcache, "BUILD_ARGS", (*buildcache.BUILD_ARGS, "-v"))
    assert build_key(SHA, TOOLCHAIN) != key


def test_the_swift_build_command_carries_the_flags_the_key_hashes() -> None:
    command = buildcache.swift_build_command()
    assert command == ["swift", "build", *buildcache.BUILD_ARGS]
    assert buildcache.bin_path_command() == ["swift", "build", *buildcache.BUILD_ARGS, "--show-bin-path"]


def test_a_published_build_is_found_with_its_products_and_record(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache")
    key = build_key(SHA, TOOLCHAIN)
    assert cache.lookup(key) is None
    published = cache.publish(key, products(tmp_path / "out"), RECORD)
    found = cache.lookup(key)
    assert found is not None
    assert found.binary.read_bytes() == b"binary"
    assert [bundle.name for bundle in found.bundles] == ["YuwpKit_CohereKit.bundle"]
    metal = found.bundles[0] / "Contents" / "Resources" / "Metal" / "Cohere-macosx.metallib"
    assert metal.read_bytes() == b"metallib"
    assert (found.bundles[0] / "Contents" / "Resources" / "silero.mlmodelc").read_bytes() == b"silero"
    assert found.capabilities == {"variants": True}
    assert found.manifest["sha"] == SHA
    # The debug symbols are not a product and are not copied.
    assert not (published.path / "dictation-replay.dSYM").exists()


def test_a_damaged_entry_is_a_miss_so_it_gets_rebuilt(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache")
    key = build_key(SHA, TOOLCHAIN)
    entry = cache.publish(key, products(tmp_path / "out"), RECORD)
    entry.binary.write_bytes(b"trunc")
    assert cache.lookup(key) is None
    entry = cache.publish(key, products(tmp_path / "again"), RECORD)
    assert cache.lookup(key) is not None
    (entry.path / "YuwpKit_CohereKit.bundle" / "Contents" / "Resources" / "Metal" /
     "Cohere-macosx.metallib").unlink()
    assert cache.lookup(key) is None


def test_an_entry_without_a_record_is_a_miss(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache")
    key = build_key(SHA, TOOLCHAIN)
    (cache.root / key).mkdir(parents=True)
    (cache.root / key / "dictation-replay").write_bytes(b"half a build")
    assert cache.lookup(key) is None


def test_a_build_that_dies_while_publishing_leaves_no_entry(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache")
    key = build_key(SHA, TOOLCHAIN)
    incomplete = products(tmp_path / "out")
    (incomplete / "dictation-replay").unlink()
    with pytest.raises(FileNotFoundError):
        cache.publish(key, incomplete, RECORD)
    assert cache.lookup(key) is None
    assert list(cache.root.iterdir()) == []


def test_the_newest_entries_stay_and_one_in_use_or_in_hand_never_goes(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache", keep=2)
    now = time.time()
    # Last used: entry 3 20 s ago, 2 30 s, 1 40 s, 4 two days ago (the one just published), 0 five days ago.
    used_ago = {0: 5 * 86_400, 1: 40, 2: 30, 3: 20, 4: 2 * 86_400}
    keys = {index: f"{index:09d}-{index:012d}" for index in used_ago}
    for index, key in keys.items():
        cache.publish(key, products(tmp_path / f"out{index}"), RECORD)
        stamp = now - used_ago[index]
        os.utime(cache.root / key / buildcache.MANIFEST, (stamp, stamp))
    cache.prune(keep_key=keys[4])
    # Only entry 0 is beyond the newest two, not in hand and unused for over an hour.
    assert sorted(path.name for path in cache.root.iterdir() if path.is_dir()) == sorted(
        keys[index] for index in (1, 2, 3, 4)
    )


def test_tree_digest_follows_content_not_timestamps(tmp_path: Path) -> None:
    def tree(root: Path, weights: bytes) -> Path:
        (root / "sub").mkdir(parents=True)
        (root / "config.json").write_text("{}")
        (root / "sub" / "weights.bin").write_bytes(weights)
        return root

    first = tree(tmp_path / "a", b"w" * 1000)
    second = tree(tmp_path / "b", b"w" * 1000)
    os.utime(second / "config.json", (1, 1))
    assert tree_digest(first) == tree_digest(second)
    third = tree(tmp_path / "c", b"w" * 999 + b"x")
    assert tree_digest(third) != tree_digest(first)
    (second / "sub" / "weights.bin").rename(second / "sub" / "other.bin")
    assert tree_digest(second) != tree_digest(first)


def test_a_staging_directory_a_killed_build_left_behind_is_pruned_once_it_is_old(tmp_path: Path) -> None:
    cache = BuildCache(tmp_path / "cache")
    cache.root.mkdir()
    old = cache.root / ".a-0123456789ab.4242.staging"
    recent = cache.root / ".a-0123456789ab.4343.staging"
    other = cache.root / ".not-a-build"
    for directory in (old, recent, other):
        directory.mkdir()
        (directory / "dictation-replay").write_bytes(b"x" * 100)
    for directory in (old, other):
        os.utime(directory, (time.time() - 2 * 3600, time.time() - 2 * 3600))
    cache.prune(keep_key="none")
    assert old.exists() is False
    # A staging directory that may still be filling, and a hidden directory that is not one, stay.
    assert recent.exists() and other.exists()


def test_a_run_that_has_to_wait_for_another_build_says_so_and_then_goes_ahead(tmp_path: Path) -> None:
    import fcntl
    import threading

    cache = BuildCache(tmp_path / "cache")
    cache.root.mkdir()
    messages: list[str] = []
    other_build = (cache.root / ".build.lock").open("w")
    fcntl.flock(other_build, fcntl.LOCK_EX)
    threading.Timer(0.3, lambda: (fcntl.flock(other_build, fcntl.LOCK_UN), other_build.close())).start()
    with cache.building(on_wait=lambda: messages.append("waiting")):
        pass
    assert messages == ["waiting"]
    # With nobody building there is nothing to say.
    with cache.building(on_wait=lambda: messages.append("again")):
        pass
    assert messages == ["waiting"]


@pytest.mark.parametrize("step", ["files", "touch"])
def test_an_entry_a_prune_removed_during_the_lookup_is_a_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: str
) -> None:
    cache = BuildCache(tmp_path / "cache")
    key = build_key(SHA, TOOLCHAIN)
    cache.publish(key, products(tmp_path / "out"), RECORD)

    def gone(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("removed by another run's prune")

    # The prune can land while the entry's files are listed or when its use is recorded.
    if step == "files":
        monkeypatch.setattr(buildcache, "file_sizes", gone)
    else:
        monkeypatch.setattr(os, "utime", gone)
    assert cache.lookup(key) is None
