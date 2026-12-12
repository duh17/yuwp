"""Unit tests for the dictation replay metrics on small hand-built timelines."""

from __future__ import annotations

from benchmarks.lib.dictation_metrics import (
    ClipResult,
    PauseSpan,
    RefUnit,
    Step,
    commit_latencies,
    final_pass_changes,
    first_display_step,
    flicker,
    is_runaway,
    live_lag_at_stop,
    normalize_units,
    pause_phantom,
    phantom_noise_only,
    score_clip,
    script_drift,
    timelines_equal,
    bursts,
)

RATE = 16_000


def step(
    index: int,
    seconds: float,
    committed: str = "",
    active: str = "",
    *,
    decoded: bool = True,
    at_cap: bool | None = None,
) -> Step:
    return Step(
        step=index,
        audio_end_sample=int(seconds * RATE),
        audio_end_s=seconds,
        committed_text=committed,
        active_text=active,
        decoded=decoded,
        at_cap=at_cap,
        forced=None,
    )


def clip(
    steps: list[Step],
    *,
    reference: str = "",
    units: list[RefUnit] | None = None,
    live: str | None = None,
    final: str | None = None,
    onset: float | None = 0.0,
    pause: PauseSpan | None = None,
    language: str = "en",
) -> ClipResult:
    return ClipResult(
        clip="test",
        set_name="unit",
        engine="test",
        language=language,
        steps=tuple(steps),
        live_text=steps[-1].committed_text + steps[-1].active_text if live is None and steps else (live or ""),
        final_text=(final if final is not None else (steps[-1].committed_text if steps else "")),
        reference=reference,
        ref_units=tuple(units or []),
        onset_s=onset,
        pause=pause,
        audio_samples=(int(steps[-1].audio_end_s * RATE) if steps else 0),
    )


def test_normalize_units_splits_cjk_tokens_into_characters() -> None:
    assert normalize_units("Hello, world!") == ["hello", "world"]
    assert normalize_units("東京は晴れ") == ["東", "京", "は", "晴", "れ"]
    assert normalize_units("ok 東京") == ["ok", "東", "京"]


def test_first_display_step_uses_committed_or_active_text() -> None:
    steps = [
        step(0, 0.1),
        step(1, 0.2, active="he"),
        step(2, 0.3, committed="he", active="llo"),
    ]
    assert first_display_step(steps) is steps[1]


def test_commit_latency_is_reference_end_to_commit_audio_time() -> None:
    steps = [
        step(0, 1.0, committed="alpha", active="beta"),
        step(1, 1.5, committed="alpha beta", active="gamma"),
        step(2, 2.5, committed="alpha beta gamma"),
    ]
    units = [
        RefUnit("alpha", 0.0, 0.8),
        RefUnit("beta", 0.8, 1.4),
        RefUnit("gamma", 1.4, 2.0),
    ]
    result = clip(steps, reference="alpha beta gamma", units=units)
    assert commit_latencies(result) == [0.2, 0.1, 0.5]


def test_commit_latency_ignores_units_never_committed() -> None:
    steps = [step(0, 1.0, committed="alpha")]
    units = [RefUnit("alpha", 0.0, 0.8), RefUnit("beta", 0.8, 1.2)]
    result = clip(steps, reference="alpha beta", units=units)
    assert commit_latencies(result) == [0.2]


def test_flicker_counts_revised_tentative_units_but_not_promotions() -> None:
    steps = [
        step(0, 0.2, committed="i", active="wandr"),
        step(1, 0.4, committed="i", active="wander"),  # "wandr" revised while tentative
        step(2, 0.6, committed="i wander", active="home"),  # "wander" commits (no flicker)
        step(3, 0.8, committed="i wander", active="home"),  # "home" commits
    ]
    result = clip(steps, reference="i wander home", live="i wander home")
    counts = flicker(result)
    assert counts["tentative_units"] == 1
    assert counts["committed_units"] == 0


def test_flicker_counts_committed_units_removed_before_stop() -> None:
    steps = [
        step(0, 0.2, committed="one two"),
        step(1, 0.4, committed="one two three"),
        step(2, 0.6, committed="one"),  # committed text shrank
    ]
    result = clip(steps, reference="one", live="one")
    counts = flicker(result)
    assert counts["committed_units"] == 2  # "two" and "three" left the committed text


def test_bursts_count_multi_unit_steps_and_cap_flags() -> None:
    steps = [
        step(0, 0.2, committed="one"),
        step(1, 0.4, committed="one two three four"),  # 3 new units
        step(2, 0.6, committed="one two three four five"),  # 1 new unit
        step(3, 0.8, committed="one two three four five six", at_cap=True),  # forced single
    ]
    counts = bursts(clip(steps, reference="one two three four five six"))
    assert counts == {"committed_units": 6, "burst_units": 4, "burst_steps": 2}
    record = score_clip(clip(steps, reference="one two three four five six", language="en"))
    assert record["burst_units"] == 4
    assert record["committed_units"] == 6


def test_phantom_words_on_noise_only_count_every_displayed_unit() -> None:
    steps = [
        step(0, 0.5, active="you"),
        step(1, 1.0, committed="you", active="know"),
        step(2, 1.5, committed="you know", active=""),
    ]
    result = clip(steps, reference="", live="you know", final="you know")
    counts = phantom_noise_only(result)
    assert counts == {
        "phantom_displayed": 2,
        "phantom_committed": 2,
        "survive_to_stop": 2,
        "survive_to_final": 2,
    }


def test_pause_phantom_uses_the_pause_window_and_reference_exclusion() -> None:
    pause = PauseSpan(
        a_start_sample=0,
        a_end_sample=RATE * 2,
        pause_end_sample=RATE * 4,
        b_end_sample=RATE * 6,
        a_reference="alpha beta",
        b_reference="gamma",
    )
    steps = [
        step(0, 1.0, committed="alpha"),
        step(1, 2.0, committed="alpha beta"),
        step(2, 2.2, active="alpha beta"),  # inside the 0.3 s skip window
        step(3, 3.0, committed="alpha beta", active="alphabet"),  # phantom in the pause
        step(4, 3.9, committed="alpha beta alphabet"),  # committed phantom in the pause
        step(5, 4.1, committed="alpha beta alphabet"),  # after the pause: not counted
    ]
    result = clip(
        steps,
        reference="alpha beta gamma",
        units=[RefUnit("alpha", 0.0, 0.8), RefUnit("beta", 0.9, 1.6), RefUnit("gamma", 4.2, 5.0)],
        live="alpha beta alphabet",
        final="alpha beta gamma",
        pause=pause,
    )
    phantom = pause_phantom(result)
    assert phantom["pause_phantom_tentative"] == 1
    assert phantom["pause_phantom_committed"] == 1
    assert phantom["survive_to_stop"] == 1
    assert phantom["survive_to_final"] == 0
    assert phantom["missing_before_pause"] == 0
    assert phantom["decodes_in_pause"] == 2  # steps at 3.0 s and 3.9 s


def test_pause_phantom_reports_missing_and_vanished_speech() -> None:
    pause = PauseSpan(
        a_start_sample=0,
        a_end_sample=RATE * 2,
        pause_end_sample=RATE * 3,
        b_end_sample=RATE * 5,
        a_reference="alpha beta",
        b_reference="gamma",
    )
    steps = [
        step(0, 1.0, committed="alpha beta"),
        step(1, 2.0, committed="alpha beta"),  # last step at or before pause_start + 0.3 s
        step(2, 2.9, committed="alpha"),  # beta vanished inside the pause
    ]
    result = clip(steps, reference="alpha beta gamma", live="alpha", pause=pause)
    phantom = pause_phantom(result)
    assert phantom["missing_before_pause"] == 1  # beta
    assert phantom["vanished_in_pause"] == 1


def test_runaway_flags_output_over_three_times_the_reference() -> None:
    reference = "one two three four"
    steps = [step(0, 1.0, committed="one two three four")]
    assert not is_runaway(clip(steps, reference=reference, live=reference))
    looped = " ".join(["one two three four"] * 30)
    assert is_runaway(clip(steps, reference=reference, live=looped))


def test_score_clip_reports_audio_time_and_wall_time_separately() -> None:
    steps = [step(0, 1.2, committed="hello world", active="")]
    steps[0] = Step(
        step=0,
        audio_end_sample=steps[0].audio_end_sample,
        audio_end_s=1.2,
        committed_text="hello world",
        active_text="",
        decoded=True,
        step_ms=17.0,
    )
    units = [RefUnit("hello", 0.0, 0.4), RefUnit("world", 0.4, 1.0)]
    result = clip(steps, reference="hello world", units=units, onset=0.1, final="hello world")
    record = score_clip(result)
    assert record["ttfw_s"] == 1.1
    assert record["commit_latency_s"] == [0.8, 0.2]
    assert record["step_ms_p50"] == 17.0
    assert record["live_error_rate"] == 0.0
    assert record["final_error_rate"] == 0.0


def test_timelines_equal_ignores_wall_time_but_compares_audio_and_text() -> None:
    first = [step(0, 0.2, committed="a"), step(1, 0.4, committed="a b")]
    second = [step(0, 0.2, committed="a"), step(1, 0.4, committed="a b")]
    second[0] = Step(
        step=0, audio_end_sample=second[0].audio_end_sample, audio_end_s=0.2,
        committed_text="a", active_text="", decoded=True, step_ms=999.0,
    )
    assert timelines_equal(first, second) == (True, None)
    third = [step(0, 0.3, committed="a"), step(1, 0.4, committed="a b")]
    same, difference = timelines_equal(first, third)
    assert not same and difference and "audio" in difference


def test_pause_phantom_is_not_double_counted_across_consecutive_steps() -> None:
    pause = PauseSpan(
        a_start_sample=0,
        a_end_sample=RATE * 2,
        pause_end_sample=RATE * 4,
        b_end_sample=RATE * 6,
        a_reference="alpha",
        b_reference="gamma",
    )
    steps = [
        step(0, 2.0, committed="alpha"),
        step(1, 2.5, committed="alpha", active="noise"),
        step(2, 3.0, committed="alpha", active="noise"),
        step(3, 3.5, committed="alpha", active="noise"),
        step(4, 4.5, committed="alpha", active="unrelated"),  # after the pause
    ]
    result = clip(steps, reference="alpha gamma", live="alpha noise unrelated", pause=pause)
    phantom = pause_phantom(result)
    assert phantom["pause_phantom_tentative"] == 1  # shown three times, counted once
    assert phantom["survive_to_stop"] == 1  # only the pause phantom survives, not "unrelated"


def test_units_in_speech_b_do_not_become_pause_phantoms() -> None:
    pause = PauseSpan(
        a_start_sample=0,
        a_end_sample=RATE * 2,
        pause_end_sample=RATE * 3,
        b_end_sample=RATE * 5,
        a_reference="alpha",
        b_reference="gamma",
    )
    steps = [
        step(0, 2.0, committed="alpha"),
        step(1, 2.5, committed="alpha gamma"),  # B's word arrives early, in the pause
    ]
    result = clip(steps, reference="alpha gamma", live="alpha gamma", final="alpha gamma", pause=pause)
    phantom = pause_phantom(result)
    assert phantom["pause_phantom_committed"] == 1
    assert phantom["survive_to_final"] == 0  # it is B's own word, not a phantom that survived


def test_commit_latency_survives_a_dropped_and_restored_prefix() -> None:
    steps = [
        step(0, 0.5, committed="one two three"),
        step(1, 0.9, committed="three four"),  # prefix dropped by the committer
        step(2, 1.3, committed="one two three four"),  # restored
    ]
    units = [
        RefUnit("one", 0.0, 0.3),
        RefUnit("two", 0.3, 0.6),
        RefUnit("three", 0.6, 0.9),
        RefUnit("four", 0.9, 1.2),
    ]
    result = clip(steps, reference="one two three four", units=units)
    # Every unit keeps the first step whose committed text matched it, never
    # before its reference end minus the 0.3 s aligner tolerance:
    # "three" (ends 0.9) waits for the 0.9 s step; "four" matches at 0.9 s.
    assert commit_latencies(result) == [0.2, -0.1, 0.0, -0.3]


def test_commit_latency_skips_runaway_output() -> None:
    reference = "one two three"
    looped = " ".join(["one two three"] * 40)
    steps = [step(0, 1.0, committed=looped)]
    units = [RefUnit("one", 0.0, 0.4), RefUnit("two", 0.4, 0.7), RefUnit("three", 0.7, 1.0)]
    assert commit_latencies(clip(steps, reference=reference, units=units, live=looped)) == []


def test_script_drift_counts_scripts_the_reference_never_uses() -> None:
    steps = [step(0, 1.0, committed="我们今天")]
    result = clip(
        steps,
        reference="我们今天",
        live="我们今天 okay",   # one Latin word inside a Han-only reference
        final="私たち",         # kana in a Han-only reference
        language="zh",
    )
    drift = script_drift(result)
    assert drift["script_drift_live"] == 1
    assert drift["script_drift_final"] == 2  # た, ち
    # Digits are not a script: they never count as drift.
    digits = clip(steps, reference="今天20度", live="今天20度", final="今天20度", language="zh")
    assert script_drift(digits) == {"script_drift_live": 0, "script_drift_final": 0}


def test_script_drift_ignores_latin_inside_a_mixed_reference() -> None:
    steps = [step(0, 1.0)]
    result = clip(
        steps,
        reference="我用 Python 写代码",
        live="我用 Python 写代码",
        final="我用 Python 写代码",
        language="zh",
    )
    assert script_drift(result) == {"script_drift_live": 0, "script_drift_final": 0}


def test_live_lag_reports_missing_units_and_audio_behind() -> None:
    steps = [step(0, 2.0, committed="one two")]
    units = [
        RefUnit("one", 0.0, 0.4),
        RefUnit("two", 0.4, 0.9),
        RefUnit("three", 0.9, 1.4),
        RefUnit("four", 1.4, 1.9),
    ]
    result = ClipResult(
        clip="test", set_name="unit", engine="test", language="en", steps=tuple(steps),
        live_text="one two", final_text="one two three four",
        reference="one two three four", ref_units=tuple(units), onset_s=0.0,
        audio_samples=10 * RATE,
    )
    lag = live_lag_at_stop(result)
    assert lag["live_lag_units"] == 2  # "three" and "four" are past the display frontier
    assert lag["live_missing_units"] == 2
    assert lag["live_lag_s"] == 9.1  # clip end 10 s - reference end of "two" (0.9 s)


def test_live_lag_is_zero_when_everything_is_displayed() -> None:
    steps = [step(0, 2.0, committed="one two")]
    units = [RefUnit("one", 0.0, 0.4), RefUnit("two", 0.4, 0.9)]
    result = ClipResult(
        clip="test", set_name="unit", engine="test", language="en", steps=tuple(steps),
        live_text="one two", final_text="one two", reference="one two",
        ref_units=tuple(units), onset_s=0.0, audio_samples=RATE,
    )
    # 1 s of audio, last displayed reference unit ends at 0.9 s.
    assert live_lag_at_stop(result) == {
        "live_lag_units": 0, "live_missing_units": 0, "live_lag_s": 0.1,
    }


def test_live_lag_separates_frontier_lag_from_interior_misses() -> None:
    steps = [step(0, 2.0, committed="one two four")]
    units = [RefUnit(t, i * 0.3, i * 0.3 + 0.3) for i, t in enumerate(["one", "two", "three", "four"])]
    result = ClipResult(
        clip="test", set_name="unit", engine="test", language="en", steps=tuple(steps),
        live_text="one two four", final_text="one two three four",
        reference="one two three four", ref_units=tuple(units), onset_s=0.0,
        audio_samples=2 * RATE,
    )
    lag = live_lag_at_stop(result)
    assert lag["live_lag_units"] == 0  # the frontier reached "four"
    assert lag["live_missing_units"] == 1  # "three" is an interior miss


def test_final_pass_counts_regressions_and_fixes() -> None:
    steps = [step(0, 1.0)]
    # 身体 -> 尸体 is a regression; 陆下 -> 录下 is a fix.
    result = clip(
        steps,
        reference="身体录下",
        live="身体陆下",
        final="尸体录下",
        language="zh",
    )
    changes = final_pass_changes(result)
    assert changes["final_regressions"] == 1
    assert changes["final_fixes"] == 1
