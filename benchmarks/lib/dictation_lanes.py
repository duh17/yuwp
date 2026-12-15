"""Which machine runs a dictation replay shard, and how shard results merge.

`dictation run --jobs J` splits the clips over J processes on this Mac.
`--remote host[:N]` adds N processes on another Mac (over ssh), and the clips
interleave over all J+N lanes (`clips[i::J+N]`): every clip runs exactly once,
and a run with one lane per Mac splits the clips in half.

A run of the public clip sets uses the Mac mini as its second lane by default
(`resolve_remote`; `--remote none` turns it off). The default gives way when the
mini cannot be reached, an explicit `--remote` host never does, and a personal run
never gets one: its recordings stay on this Mac.

Lane assignment stays pure and testable: no ssh happens in it, and the remote
transport (`ssh`, `rsync`) sits at the bottom of this module, driven by
`dictation_engines`. Determinism reruns pass the first run's assignment back
in, so a clip that ran on one Mac is re-run on the same Mac.
"""

from __future__ import annotations

import shlex
import subprocess
import uuid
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


DEFAULT_REMOTE = Remote(host="mac-mini", shards=1)


class RemoteUnavailable(RuntimeError):
    """The second Mac cannot take lanes of this run (not reachable, or too old for the build)."""


def resolve_remote(value: str | None) -> tuple[Remote | None, bool]:
    """The `--remote` flag of a public run as (remote, explicit).

    Without the flag the run gets the default Mac mini lane, which the engine drops
    when the mini is unreachable; `none` is local only; anything else is `HOST[:N]`
    and is never dropped.
    """
    if value is None:
        return DEFAULT_REMOTE, False
    if value == "none":
        return None, True
    return parse_remote(value), True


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
    rest fall back to their position. With a remote, `local_jobs` may be 0: every clip
    runs there and this Mac only builds and scores.
    """
    local_jobs = max(0 if remote is not None else 1, local_jobs)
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


def remote_reachable(host: str) -> bool:
    """Whether `ssh <host>` logs in without a prompt within a few seconds."""
    probe = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, "true"],
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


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


def ensure_remote_dir(host: str, local_dir: Path, remote_dir: str, *, keep: int = 3) -> bool:
    """Make `remote_dir` hold `local_dir`, copying only when it is not there. True when it was.

    `remote_dir` names its content (the caller puts a digest in the name), so a directory
    that is there is the right one. A copy lands in a hidden sibling and moves into place
    with one rename after its `.complete` marker is written, so a copy that died never
    looks finished, and one that failed is removed. Each use refreshes the directory's
    mtime; of the siblings that share its name prefix, all but the newest `keep` go once
    unused for two hours, and so does a hidden partial copy that was left behind.
    """
    parent, _, name = remote_dir.rpartition("/")
    prefix = name.rsplit("-", 1)[0]
    present = ssh_script(host, f"test -e {quote(remote_dir)}/.complete", check=False).returncode == 0
    if not present:
        partial = f"{parent}/.partial-{name}-{uuid.uuid4().hex[:8]}"
        ssh_script(host, f"set -eu\nrm -rf {quote(partial)}\nmkdir -p {quote(partial)}")
        try:
            rsync_push(host, [f"{local_dir}/"], partial)
        except BaseException:
            ssh_script(host, f"rm -rf {quote(partial)}", check=False)
            raise
        ssh_script(
            host,
            "\n".join(
                [
                    "set -eu",
                    f"touch {quote(partial)}/.complete",
                    (
                        f"if [ -e {quote(remote_dir)}/.complete ]; then rm -rf {quote(partial)};"
                        f" else rm -rf {quote(remote_dir)}; mv {quote(partial)} {quote(remote_dir)}; fi"
                    ),
                ]
            ),
        )
    ssh_script(
        host,
        "\n".join(
            [
                "set -u",
                f"touch {quote(remote_dir)}",
                f"cd {quote(parent)} || exit 0",
                "find . -maxdepth 1 -name '.partial-*' -mmin +120 -exec rm -rf {} +",
                f"ls -dt {quote(prefix)}-*/ 2>/dev/null | tail -n +{keep + 1} | while read -r old; do",
                '  [ -n "$(find "$old" -maxdepth 0 -mmin -120)" ] || rm -rf "$old"',
                "done",
            ]
        ),
        check=False,
    )
    return present


def rsync_pull(host: str, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", remote_target(host, remote_dir) + "/", str(local_dir) + "/"],
        check=True,
    )
