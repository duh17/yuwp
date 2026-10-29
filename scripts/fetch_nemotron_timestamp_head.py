#!/usr/bin/env -S uv run --python 3.14 --script
"""
Fetch Nemotron 3.5 Transcribe's CTC word-timestamp head as a sidecar for a
quantized checkpoint that lacks it.

NVIDIA's BF16 checkpoint bundles the head (`ctc_timestamp.*`, NeMo format
`nemo_ctc_timestamp_artifact_v1`) inside one 67 GB `model.safetensors`. The
head's 41 tensors sit in one contiguous byte range at the start of the data
section, so this script reads the safetensors header with an HTTP Range
request, then fetches only that range (about 200 MB). The tensors are written
unchanged, with the original safetensors metadata (decoder config and CTC
vocabulary), next to the alignment tokenizer from the same revision.

Output, `<model-dir>/ctc_timestamp/` by default:
  ctc_timestamp.safetensors   head weights + metadata (bytes identical to the source range)
  tokenizer.json              alignment_tokenizer/tokenizer.json (23,862 SentencePiece BPE pieces)
  tokenizer_config.json       alignment_tokenizer/tokenizer_config.json
  PROVENANCE.json             repo, revision, byte range and SHA-256 of every input and output

Usage:
  scripts/fetch_nemotron_timestamp_head.py --model-dir <Nemotron-3.5-Transcribe 4-bit snapshot>
  scripts/fetch_nemotron_timestamp_head.py --model-dir <dir> --check-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

REPO = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
REVISION = "9d8cd6b79bfdd427b6558a5fdbf76fcaf8c75341"
PREFIX = "ctc_timestamp."
# Pinned at REVISION; a mismatch means the upstream file changed or the download is corrupt.
EXPECTED_SHA256 = {
    "data_range": "6044c6dd29c36a7316b86912cbee3020eeb08c5d49a75e33f1acef85109091ff",
    "alignment_tokenizer/tokenizer.json": "acb39a7390bd09acf4c224e315427faf41c16a61a692ca8781a059b040c1eb34",  # file hash gitleaks:allow
    "alignment_tokenizer/tokenizer_config.json": "e03e01a813c631d270d4d3b7edf3740f5432f6d25b5b7cf23e4ab56103b0c227",  # gitleaks:allow
}


def url(path: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}"


def fetch(path: str, start: int | None = None, end: int | None = None) -> bytes:
    request = urllib.request.Request(url(path), headers={"User-Agent": "yuwp-fetch-timestamp-head"})
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(request, timeout=600) as response:
        data = response.read()
    if start is not None and len(data) != end - start + 1:
        raise SystemExit(f"short read for {path} bytes {start}-{end}: {len(data)}")
    return data


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check(name: str, digest: str) -> None:
    expected = EXPECTED_SHA256[name]
    if expected != digest:
        raise SystemExit(f"{name}: sha256 {digest} != pinned {expected}")


def build() -> tuple[dict[str, bytes], dict]:
    header_length = struct.unpack("<Q", fetch("model.safetensors", 0, 7))[0]
    header = json.loads(fetch("model.safetensors", 8, 8 + header_length - 1))
    metadata = header.pop("__metadata__", {})
    if metadata.get("ctc_timestamp_format") != "nemo_ctc_timestamp_artifact_v1":
        raise SystemExit(f"unexpected ctc_timestamp_format {metadata.get('ctc_timestamp_format')!r}")
    entries = {name: entry for name, entry in header.items() if name.startswith(PREFIX)}
    spans = sorted(entry["data_offsets"] for entry in entries.values())
    if not spans or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        raise SystemExit("the timestamp head is not one contiguous byte range")
    begin, finish = spans[0][0], spans[-1][1]
    data_start = 8 + header_length
    data = fetch("model.safetensors", data_start + begin, data_start + finish - 1)
    check("data_range", sha256(data))

    # Same tensors, offsets rebased to the new data section, original metadata kept.
    sidecar_header = {
        name: {**entry, "data_offsets": [entry["data_offsets"][0] - begin, entry["data_offsets"][1] - begin]}
        for name, entry in sorted(entries.items())
    }
    sidecar_header["__metadata__"] = metadata
    encoded = json.dumps(sidecar_header, separators=(",", ":"), ensure_ascii=False).encode()
    encoded += b" " * (-len(encoded) % 8)
    files = {"ctc_timestamp.safetensors": struct.pack("<Q", len(encoded)) + encoded + data}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        source = f"alignment_tokenizer/{name}"
        files[name] = fetch(source)
        check(source, sha256(files[name]))

    provenance = {
        "description": "CTC word-timestamp head of NVIDIA Nemotron 3.5 Transcribe, unchanged, for Yuwp's native timestamps",
        "repo": REPO,
        "revision": REVISION,
        "license": "OpenMDW-1.1 (https://openmdw.ai/license/1-1/), as the source model card states",
        "source": {
            "model.safetensors": {
                "header_bytes": header_length,
                "data_range": [data_start + begin, data_start + finish],
                "data_range_sha256": sha256(data),
                "tensors": len(entries),
            },
            "alignment_tokenizer/tokenizer.json": sha256(files["tokenizer.json"]),
            "alignment_tokenizer/tokenizer_config.json": sha256(files["tokenizer_config.json"]),
        },
        "files": {name: sha256(content) for name, content in files.items()},
        "fetched_by": "scripts/fetch_nemotron_timestamp_head.py",
    }
    return files, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, type=Path, help="Nemotron Transcribe checkpoint directory")
    parser.add_argument("--output", type=Path, help="sidecar directory (default: <model-dir>/ctc_timestamp)")
    parser.add_argument("--check-only", action="store_true", help="verify an existing sidecar against PROVENANCE.json")
    args = parser.parse_args()
    output = args.output or args.model_dir / "ctc_timestamp"

    if args.check_only:
        provenance = json.loads((output / "PROVENANCE.json").read_text())
        bad = [name for name, digest in provenance["files"].items() if sha256((output / name).read_bytes()) != digest]
        if bad:
            raise SystemExit(f"hash mismatch: {', '.join(bad)}")
        print(f"ok: {output}")
        return

    config = json.loads((args.model_dir / "config.json").read_text())
    if config.get("model_type") != "nemotron_transcribe":
        raise SystemExit(f"{args.model_dir} is not a Nemotron Transcribe checkpoint")
    files, provenance = build()
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    (output / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance["files"], indent=2))
    print(f"wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
