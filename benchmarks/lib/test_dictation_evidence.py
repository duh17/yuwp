"""Unit tests for the dictation evidence pass-through and threshold search."""

from __future__ import annotations

import json

from benchmarks.lib.dictation_evidence import (
    analyze_field,
    budget_threshold,
    full_noise_threshold,
    read_engine,
    render,
)
from benchmarks.lib.dictation_metrics import read_steps
from benchmarks.lib.dictation_paths import DATA_DIR, resolve_root


def test_clean_separation_vetoes_every_noise_step_without_speech() -> None:
    analysis = analyze_field([0.1, 0.2, 0.3], [0.5, 0.6, 0.7])
    assert analysis is not None
    assert analysis["direction"] == "below"
    everything = analysis["all_noise"]
    assert everything.value == 0.3
    assert everything.noise_vetoed == 3
    assert everything.speech_vetoed == 0
    budgeted = analysis["budget"]
    assert budgeted is not None
    assert budgeted.value == 0.3
    assert budgeted.noise_surviving == 0


def test_full_veto_costs_the_overlapping_speech_steps() -> None:
    analysis = analyze_field([1.0, 2.0, 3.0], [2.0, 3.0, 4.0, 5.0])
    assert analysis is not None
    assert analysis["direction"] == "below"
    everything = analysis["all_noise"]
    assert everything.value == 3.0
    assert everything.noise_vetoed == 3
    assert everything.speech_vetoed == 2
    assert everything.speech_veto_share == 0.5


def test_high_is_noisy_fields_use_an_above_threshold() -> None:
    analysis = analyze_field([0.8, 0.9], [0.1, 0.2])
    assert analysis is not None
    assert analysis["direction"] == "above"
    everything = analysis["all_noise"]
    assert everything.value == 0.8
    assert everything.noise_vetoed == 2
    assert everything.speech_vetoed == 0


def test_budget_threshold_spends_at_most_one_percent_of_speech() -> None:
    speech = [1.0 + index / 1000 for index in range(200)]
    noise = [0.5, 1.0, 1.5]
    budgeted = budget_threshold(noise, speech, "below", budget=0.01)
    assert budgeted is not None
    assert budgeted.speech_vetoed == 2  # 1.0 and 1.001, the floor(0.01 * 200) allowed
    assert budgeted.speech_veto_share <= 0.01
    assert budgeted.value == 1.001
    assert budgeted.noise_vetoed == 2  # 0.5 and 1.0
    assert budgeted.noise_surviving == 1  # 1.5


def test_budget_threshold_takes_the_other_extreme_above() -> None:
    budgeted = budget_threshold([5.0, 6.0], [1.0, 2.0, 7.0], "above", budget=0.01)
    assert budgeted is None  # 1% of 3 speech steps is 0; 6.0 and 7.0 both veto speech
    relaxed = budget_threshold([5.0, 6.0], [1.0, 2.0, 7.0], "above", budget=0.34)
    assert relaxed is not None
    assert relaxed.value == 5.0  # spends the one allowed speech step on 7.0
    assert relaxed.speech_vetoed == 1
    assert relaxed.noise_surviving == 0


def test_budget_threshold_can_be_impossible_on_tiny_sets() -> None:
    # floor(0.01 * 2) = 0, and every observed threshold vetoes one of the two
    # speech steps in either direction.
    analysis = analyze_field([2.0, 3.0], [1.0, 3.5])
    assert analysis is not None
    assert analysis["budget"] is None
    assert analysis["all_noise"].noise_vetoed == analysis["all_noise"].noise_steps


def test_analyze_field_needs_both_groups() -> None:
    assert analyze_field([], [1.0]) is None
    assert analyze_field([1.0], []) is None


def test_full_noise_threshold_uses_the_extreme_noise_value() -> None:
    below = full_noise_threshold([0.2, 0.9], [1.0], "below")
    assert below.value == 0.9 and below.speech_vetoed == 0
    above = full_noise_threshold([0.2, 0.9], [0.1], "above")
    assert above.value == 0.2 and above.speech_vetoed == 0


def test_read_steps_keeps_extra_engine_evidence_fields(tmp_path) -> None:
    path = tmp_path / "clip.jsonl"
    rows = [
        {
            "clip": "c", "type": "step", "step": 0, "audio_end_sample": 1600,
            "audio_end_s": 0.1, "committed_text": "", "active_text": "he",
            "decoded": True, "at_cap": None, "forced": None, "step_ms": 12.0,
        },
        {
            "clip": "c", "type": "step", "step": 1, "audio_end_sample": 3200,
            "audio_end_s": 0.2, "committed_text": "he", "active_text": "",
            "decoded": False, "at_cap": True, "forced": None, "step_ms": 13.0,
            "mean_logprob": -0.25, "slice_rms": 0.031, "blank_fraction": 0.5,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    steps = read_steps(path)
    assert steps[0].extra == {}
    assert steps[1].extra == {"mean_logprob": -0.25, "slice_rms": 0.031, "blank_fraction": 0.5}
    assert steps[1].at_cap is True


def test_data_root_defaults_to_the_main_checkout_and_takes_overrides(monkeypatch, tmp_path) -> None:
    assert DATA_DIR.parts[-3:] == ("benchmarks", "data", "dictation-replay")
    monkeypatch.setenv("YUWP_DICTATION_DATA", str(tmp_path / "env-root"))
    assert resolve_root(None) == tmp_path / "env-root"
    assert resolve_root(tmp_path / "flag-root") == tmp_path / "flag-root"


def test_read_engine_groups_sets_and_renders_the_threshold(tmp_path) -> None:
    engine = tmp_path / "runs" / "run" / "engines" / "oppi-cohere"
    (engine / "timeline").mkdir(parents=True)
    (engine / "clips.jsonl").write_text(
        json.dumps({"clip": "noise-1", "set": "noise-only"}) + "\n"
        + json.dumps({"clip": "libri-1", "set": "librispeech-50"}) + "\n"
        + json.dumps({"clip": "pause-1", "set": "pause-36"}) + "\n"
    )

    def timeline(clip: str, values: list[float | None]) -> None:
        rows = [
            {
                "clip": clip, "type": "step", "step": index, "audio_end_sample": 1600 * (index + 1),
                "audio_end_s": 0.1 * (index + 1), "committed_text": "", "active_text": "",
                "decoded": True, "step_ms": 10.0,
                **({} if value is None else {"mean_logprob": value}),
            }
            for index, value in enumerate(values)
        ]
        rows.append({
            "clip": clip, "type": "step", "step": len(values), "audio_end_sample": 16000,
            "audio_end_s": 1.0, "committed_text": "", "active_text": "", "decoded": False,
            "step_ms": 10.0, "mean_logprob": -99.0,
        })
        (engine / "timeline" / f"{clip}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")

    timeline("noise-1", [-3.0, None, -2.5])
    timeline("libri-1", [-0.5, -0.2, 0.1])
    timeline("pause-1", [-1.0])

    evidence = read_engine(engine, None)
    assert evidence.noise_steps == 3 and evidence.speech_steps == 3
    assert evidence.other_steps == 1
    assert evidence.fields["mean_logprob"].noise == [-3.0, -2.5]
    assert evidence.fields["mean_logprob"].noise_skipped == 1
    text = render("run", tmp_path, [evidence], None)
    assert "veto if value <= -2.5" in text
    assert "1 noise-only clips / 3 decode steps" in text
