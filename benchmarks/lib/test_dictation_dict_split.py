"""Unit tests for the dict-terms row split on synthetic fixtures.

Public rows (synthetic, negative) live under <root>/dict-terms/runs/...; only
personal rows live under <root>/personal/dict-terms/runs/....
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.lib.dictation_engines import EngineSpec
from benchmarks.lib.dictation_replay import Replay

TERMS = ["Oppi", "Yuwp"]
ROOT = Path(__file__).resolve().parents[2]
LLM_CLEANUP = ROOT / "benchmarks" / "llm_cleanup_bench.py"


def row(clip: str, group: str, reference: str = "Ask Oppi now") -> dict[str, Any]:
    return {
        "clip": clip,
        "group": group,
        "source": group,
        "language": "en",
        "reference": reference,
        "duration_s": 1.5,
        "audio_path": Path(f"/audio/{clip}.wav"),
    }


def done_for(rows: list[dict[str, Any]]) -> Replay:
    return Replay(
        metadata={"engine": "oppi-cohere"},
        results={
            item["clip"]: ([], {"final_text": "Ask Oppi now", "live_text": "Ask Opi"})
            for item in rows
        },
        hosts={},
        run_seconds=1.0,
        determinism={"repeat": 1, "clips": [], "identical": None},
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_score_engine_writes_public_and_personal_rows_to_separate_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("numpy")
    from benchmarks.lib import dictation_dict

    monkeypatch.setattr(dictation_dict, "host_load", dict)
    rows = [
        row("syn-1", "synthetic"),
        row("neg-1", "negative", reference="no term here"),
        row("per-1", "personal"),
    ]
    personal_dir = tmp_path / "personal" / "dict-terms" / "runs" / "run" / "engines" / "oppi-cohere"
    public_dir = tmp_path / "dict-terms" / "runs" / "run" / "engines" / "oppi-cohere"
    spec = EngineSpec(key="oppi-cohere", kind="oppi-cohere")
    dictation_dict.score_engine(
        spec,
        rows,
        done_for(rows),
        personal_dir,
        TERMS,
        public_dir=public_dir,
        repeat=1,
        jobs=1,
        load_before={},
    )

    public_rows = read_rows(public_dir / "clips.jsonl")
    personal_rows = read_rows(personal_dir / "clips.jsonl")
    assert [(item["group"], item["clip"]) for item in public_rows] == [
        ("synthetic", "syn-1"),
        ("negative", "neg-1"),
    ]
    assert [(item["group"], item["clip"]) for item in personal_rows] == [("personal", "per-1")]
    assert all("reference" in item and "final_text" in item for item in public_rows + personal_rows)


def test_dict_terms_run_puts_public_rows_under_dict_terms_and_personal_rows_under_personal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("numpy")
    from benchmarks.lib import dictation_dict

    rows = [
        row("syn-1", "synthetic"),
        row("neg-1", "negative", reference="no term here"),
        row("per-1", "personal"),
    ]
    monkeypatch.setattr(dictation_dict, "resolve_root", lambda root_arg: tmp_path)
    monkeypatch.setattr(dictation_dict, "load_dictionary", lambda path: TERMS)
    monkeypatch.setattr(dictation_dict, "read_rows", lambda root, limit: (rows, "sha"))
    monkeypatch.setattr(dictation_dict, "host_load", dict)
    monkeypatch.setattr(dictation_dict, "write_artifact", lambda *a, **k: None)

    def replay_sweep(spec: Any, *, label: str, root: Path, engine_dirs: Any, variants: Any,
                     clips: Any, **kwargs: Any) -> dict[None, Replay]:
        return {None: done_for(rows)}

    monkeypatch.setattr(dictation_dict, "replay_sweep", replay_sweep)
    assert dictation_dict.run(
        label="split",
        engines=["oppi-cohere"],
        binary=Path("yuwp-asr"),
        oppi_ref="main",
        repeat=1,
        root_arg=tmp_path,
        bench_args=None,
        jobs=1,
        remote=None,
        limit=None,
        variants=[],
    ) == 0

    public_file = tmp_path / "dict-terms" / "runs" / "split" / "engines" / "oppi-cohere" / "clips.jsonl"
    personal_file = (
        tmp_path / "personal" / "dict-terms" / "runs" / "split" / "engines" / "oppi-cohere" / "clips.jsonl"
    )
    assert {item["group"] for item in read_rows(public_file)} == {"synthetic", "negative"}
    assert [item["clip"] for item in read_rows(personal_file)] == ["per-1"]


def load_llm_cleanup() -> Any:
    spec = importlib.util.spec_from_file_location("llm_cleanup_bench_under_test", LLM_CLEANUP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))


def test_llm_cleanup_reads_public_dict_terms_rows_from_the_public_dir(tmp_path: Path) -> None:
    module = load_llm_cleanup()
    label = "dict-test"
    write_jsonl(
        tmp_path / "dict-terms" / "runs" / label / "engines" / "oppi-cohere" / "clips.jsonl",
        [
            {"clip": "syn-1", "group": "synthetic", "source": "tts", "reference": "Ask Oppi now",
             "final_text": "Ask Opi now", "duration_s": 1.5},
            {"clip": "neg-1", "group": "negative", "source": "tts", "reference": "coherent metal",
             "final_text": "coherent metal", "duration_s": 1.5},
        ],
    )
    write_jsonl(
        tmp_path / "personal" / "dict-terms" / "manifest.jsonl",
        [{"clip": "per-1", "language": "en", "duration_s": 2.0}],
    )
    write_jsonl(
        tmp_path / "personal" / "dict-terms" / "runs" / label / "engines" / "oppi-cohere" / "clips.jsonl",
        [{"clip": "per-1", "group": "personal", "source": "dictation", "reference": "Ask Oppi now",
          "final_text": "Ask Oppi now", "duration_s": 2.0}],
    )

    public = module.load_dict_terms_clips(tmp_path, {"synthetic", "negative"}, label)
    assert [(item["group"], item["clip"]) for item in public] == [
        ("synthetic", "syn-1"),
        ("negative", "neg-1"),
    ]
    personal = module.load_dict_terms_clips(tmp_path, {"personal"}, label)
    assert [item["clip"] for item in personal] == ["per-1"]
    assert personal[0]["duration_s"] == 2.0


def test_llm_cleanup_does_not_read_public_rows_from_the_personal_dir(tmp_path: Path) -> None:
    module = load_llm_cleanup()
    label = "dict-test"
    write_jsonl(
        tmp_path / "personal" / "dict-terms" / "runs" / label / "engines" / "oppi-cohere" / "clips.jsonl",
        [
            {"clip": "syn-1", "group": "synthetic", "source": "tts", "reference": "Ask Oppi now",
             "final_text": "Ask Opi now", "duration_s": 1.5},
            {"clip": "per-1", "group": "personal", "source": "dictation", "reference": "Ask Oppi now",
             "final_text": "Ask Oppi now", "duration_s": 2.0},
        ],
    )
    with pytest.raises(SystemExit, match="public groups"):
        module.load_dict_terms_clips(tmp_path, {"synthetic"}, label)
    # Personal rows still come from the personal file.
    assert [item["clip"] for item in module.load_dict_terms_clips(tmp_path, {"personal"}, label)] == ["per-1"]


def test_llm_cleanup_keeps_personal_output_under_personal_and_unmixed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load_llm_cleanup()
    monkeypatch.setattr(module, "resolve_root", lambda root_arg: tmp_path)
    for out in (tmp_path, tmp_path / "cleanup"):
        with pytest.raises(SystemExit, match="personal data root"):
            module.main(["--group", "personal", "--out", str(out)])
    personal_out = tmp_path / "personal" / "cleanup"
    for public in (["--group", "synthetic"], ["--set", "librispeech-50"]):
        with pytest.raises(SystemExit, match="cannot be mixed"):
            module.main(["--group", "personal", *public, "--out", str(personal_out)])
