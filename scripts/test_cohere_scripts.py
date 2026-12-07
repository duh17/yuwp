#!/usr/bin/env -S uv run --python 3.11 --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "mlx>=0.29",
#     "numpy",
#     "torch",
# ]
# ///
"""Tests for the Cohere Transcribe 2 conversion and reference scripts.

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


convert = load_script("convert_cohere_transcribe")
reference = load_script("cohere_transcribe_reference")


class ConverterTests(unittest.TestCase):
    def test_asymmetric_conv2d_round_trip_and_numeric_check(self) -> None:
        import mlx.core as mx
        import numpy as np

        # (out, in, kh, kw): a kernel, a stride and padding that are asymmetric in
        # both axes, which the old `.transpose(1, 3)` reconstruction cannot encode.
        source = mx.array(
            (np.arange(8 * 4 * 3 * 5, dtype=np.float32) - 240.0).reshape(8, 4, 3, 5) * 1e-3
        )
        converted = convert.convert_tensor("encoder.subsampler.layers.2.weight", source)
        self.assertEqual(converted.shape, (8, 3, 5, 4))

        difference = convert.check_converted(
            source, converted, "conv2d", stride=(2, 3), padding=(1, 2), groups=2
        )
        self.assertLess(difference, 1e-3)

    def test_asymmetric_conv1d_round_trip_and_numeric_check(self) -> None:
        import mlx.core as mx
        import numpy as np

        source = mx.array(
            (np.arange(6 * 3 * 4, dtype=np.float32) - 36.0).reshape(6, 3, 4) * 1e-3
        )
        converted = convert.convert_tensor("encoder.layers.0.conv.depthwise_conv.weight", source)
        self.assertEqual(converted.shape, (6, 4, 3))

        difference = convert.check_converted(
            source, converted, "conv1d", stride=2, padding=1, groups=3
        )
        self.assertLess(difference, 1e-3)

    def test_self_check_compares_against_the_source_tensors(self) -> None:
        import mlx.core as mx
        import numpy as np

        def tensor(shape):
            count = int(np.prod(shape))
            return mx.array((np.arange(count, dtype=np.float32) - count / 2).reshape(shape) * 1e-4)

        sources = {
            "encoder.pre_encode.conv.5.weight": tensor((512, 2, 3, 3)),
            "encoder.layers.0.conv.depthwise_conv.weight": tensor((1280, 1, 9)),
            "encoder.layers.0.conv.pointwise_conv1.weight": tensor((2560, 1280, 1)),
            "encoder.layers.0.feed_forward1.up_proj.weight": tensor((3840, 1280)),
        }
        key_map = {
            "encoder.pre_encode.conv.5.weight": "encoder.subsampler.layers.2.weight",
            "encoder.layers.0.conv.depthwise_conv.weight": "encoder.layers.0.conv.depthwise_conv.weight",
            "encoder.layers.0.conv.pointwise_conv1.weight": "encoder.layers.0.conv.pointwise_conv1.weight",
            "encoder.layers.0.feed_forward1.up_proj.weight": "encoder.layers.0.feed_forward1.up_proj.weight",
        }
        converted = {target: convert.convert_tensor(target, sources[source]) for source, target in key_map.items()}

        results = convert.self_check(sources, key_map, converted)
        self.assertEqual([kind for kind, _, _ in results], ["conv2d", "conv1d", "conv1d", "linear"])
        self.assertTrue(all(difference < 2e-4 for _, _, difference in results))

        # The check is against the checkpoint, not a rebuild of `converted`: a
        # source tensor with one value moved must fail the layout comparison.
        moved_np = np.array(sources["encoder.pre_encode.conv.5.weight"]).copy()
        moved_np[0, 0, 0, 0] += 1.0
        broken = dict(sources)
        broken["encoder.pre_encode.conv.5.weight"] = mx.array(moved_np)
        with self.assertRaises(SystemExit):
            convert.self_check(broken, key_map, converted)

    def test_out_must_differ_from_source(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source"
            source.mkdir()
            with self.assertRaises(SystemExit):
                convert.prepare_output(source, source, force=True)
            self.assertTrue(source.exists())

    def test_out_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source"
            source.mkdir()
            out = Path(root) / "out"
            out.mkdir()
            (out / "keep").write_text("landed weights", encoding="utf-8")
            with self.assertRaises(SystemExit):
                convert.prepare_output(source, out, force=False)
            self.assertTrue((out / "keep").exists())
            convert.prepare_output(source, out, force=True)
            self.assertFalse((out / "keep").exists())


class ReferenceTests(unittest.TestCase):
    def test_clip_limit_is_the_processor_chunk_limit(self) -> None:
        self.assertEqual(reference.MAX_CLIP_SECONDS, 30)
        self.assertIn("at most 30 s", reference.__doc__)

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


if __name__ == "__main__":
    unittest.main()
