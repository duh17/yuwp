"""Which machine runs a dictation replay shard, and how shard results merge.

`dictation run --jobs J` splits the clips over J processes on this Mac.
`--remote host[:N]` adds N processes on another Mac (over ssh), and the clips
interleave over all J+N lanes (`clips[i::J+N]`): every clip runs exactly once,
and a run with one lane per Mac splits the clips in half.

Lane assignment stays pure and testable: no ssh happens in it, and the remote
transport (`ssh`, `rsync`) sits at the bottom of this module, driven by
`dictation_engines`. Determinism reruns pass the first run's assignment back
in, so a clip that ran on one Mac is re-run on the same Mac.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# One connection per lane, but never sit on a password prompt: the remote is a
# Mac the caller already reaches without one.
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=15")


@dataclass(frozen=True)
class Remote:
    """A second Mac that runs some lanes, reached as `ssh <host>`."""

    host: str
    shards: int = 1


def parse_remote(value: str) -> Remote:
    """`mac-mini` means one lane there; `mac-mini:2` means two."""
    host, separator, count = value.partition(":")
    if not host:
        raise ValueError(f"--remote needs a host, not {value!r}; use mac-mini or mac-mini:2")
    if not separator:
        return Remote(host=host, shards=1)
    try:
        shards = int(count)
    except ValueError as error:
        raise ValueError(f"--remote {value!r}: {count!r} is not a lane count") from error
    if shards < 1:
        raise ValueError(f"--remote {value!r}: the lane count must be at least 1")
    return Remote(host=host, shards=shards)


@dataclass(frozen=True)
class Lane:
    """One shard: an index into the interleaved order, its Mac and its clips."""

    index: int
    host: str | None  # None is this Mac
    clips: tuple[dict[str, Any], ...]

    @property
    def label(self) -> str:
        return self.host or "local"


def plan_lanes(
    clips: Sequence[dict[str, Any]],
    *,
    local_jobs: int,
    remote: Remote | None = None,
    assignments: Mapping[str, int] | None = None,
) -> list[Lane]:
    """Interleave the clips over the local lanes then the remote ones.

    `assignments` maps clip id -> lane index from an earlier call; clips in it
    keep that lane (a determinism rerun stays on the Mac that ran it), and the
    rest fall back to their position.
    """
    local_jobs = max(1, local_jobs)
    remote_shards = remote.shards if remote is not None else 0
    total = local_jobs + remote_shards
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(total)]
    for position, clip in enumerate(clips):
        index = assignments.get(clip["clip"]) if assignments is not None else None
        if index is None:
            index = position % total
        if not 0 <= index < total:
            raise ValueError(f"clip {clip['clip']} is assigned to lane {index}, which does not exist")
        buckets[index].append(clip)
    return [
        Lane(
            index=index,
            host=None if index < local_jobs else remote.host if remote is not None else None,
            clips=tuple(bucket),
        )
        for index, bucket in enumerate(buckets)
    ]


def merge_lane_results(
    lanes: Iterable[Lane], results_by_lane: Mapping[int, Mapping[str, Any]]
) -> dict[str, Any]:
    """Merge per-lane results into one clip -> result map, in lane order.

    Every lane's clips must have a result exactly once; a missing clip or a
    duplicate is a harness bug, not a partial run to score.
    """
    merged: dict[str, Any] = {}
    for lane in lanes:
        lane_results = results_by_lane.get(lane.index, {})
        for clip in lane.clips:
            name = clip["clip"]
            if name in merged:
                raise ValueError(f"clip {name} appears in more than one lane")
            if name not in lane_results:
                raise ValueError(f"lane {lane.index} ({lane.label}) has no result for {name}")
            merged[name] = lane_results[name]
    return merged


# MARK: - ssh / rsync transport


def quote(value: str | Path) -> str:
    return shlex.quote(str(value))


def remote_target(host: str, path: str | Path) -> str:
    """An rsync destination `host:path` whose path survives the remote shell."""
    return f"{host}:{quote(path)}"


def ssh_script(
    host: str,
    script: str,
    *,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a bash script on the remote Mac (its login shell stays out of the way)."""
    return subprocess.run(
        ["ssh", *SSH_OPTIONS, host, "bash", "-s"],
        input=script,
        text=True,
        check=check,
        capture_output=capture_output,
    )


def ssh_popen(
    host: str,
    script: str,
    *,
    stdout: Any,
    stderr: Any,
) -> subprocess.Popen[bytes]:
    """Start a bash script on the remote Mac and return the local ssh process."""
    process = subprocess.Popen(
        ["ssh", *SSH_OPTIONS, host, "bash", "-s"],
        stdin=subprocess.PIPE,
        stdout=stdout,
        stderr=stderr,
    )
    try:
        assert process.stdin is not None
        process.stdin.write(script.encode())
        process.stdin.close()
    except BrokenPipeError:
        # ssh exited before reading the script; its exit status is the failure.
        pass
    return process


def rsync_push(
    host: str,
    sources: Sequence[str | Path],
    remote_dir: str,
    files_from: Path | None = None,
) -> None:
    command = ["rsync", "-a"]
    if files_from is not None:
        command.append(f"--files-from={files_from}")
    command += [str(source) for source in sources]
    command.append(remote_target(host, remote_dir))
    subprocess.run(command, check=True)


def rsync_pull(host: str, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", remote_target(host, remote_dir) + "/", str(local_dir) + "/"],
        check=True,
    )
