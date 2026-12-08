#!/usr/bin/env -S uv run --python 3.11 --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "numpy",
# ]
# ///
"""Tests for the Cohere Transcribe 2 reference script.

    uv run --script scripts/test_cohere_scripts.py
"""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = load_script("cohere_transcribe_reference")


class ReferenceTests(unittest.TestCase):
    def test_out_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "parity"
            out.mkdir()
            (out / "manifest.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit):
                reference.prepare_output(out, force=False)
            self.assertTrue((out / "manifest.json").exists())
            reference.prepare_output(out, force=True)
            self.assertFalse((out / "manifest.json").exists())

    def test_out_expands_the_home_directory(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            home = Path(root) / "home"
            home.mkdir()
            old_home = os.environ.get("HOME")
            os.environ["HOME"] = str(home)
            try:
                out = reference.prepare_output(Path("~/parity"), force=False)
            finally:
                if old_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = old_home
            self.assertEqual(out, home / "parity")
            self.assertTrue((home / "parity").is_dir())

    def test_repo_id_names_the_snapshots_repo(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            hub = Path(root) / "hub"
            for repo in ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"):
                snapshot = hub / f"models--CohereLabs--{repo}" / "snapshots" / "abc123"
                snapshot.mkdir(parents=True)
                self.assertEqual(reference.repo_id(snapshot), f"CohereLabs/{repo}")
            plain = Path(root) / "local-checkpoint"
            plain.mkdir()
            self.assertEqual(reference.repo_id(plain), str(plain))


if __name__ == "__main__":
    unittest.main()
