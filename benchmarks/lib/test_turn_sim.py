from __future__ import annotations

import math
import unittest

import numpy as np

from benchmarks.lib.turn_metrics import trial_outcome
from benchmarks.lib.turn_sim import SILERO_FRAME, simulate


def probs(*runs: tuple[float, int]) -> np.ndarray:
    return np.concatenate([np.full(count, value, dtype=np.float32) for value, count in runs])


class ServerVadReproductionTests(unittest.TestCase):
    def test_commits_once_silence_since_last_speech_frame_reaches_duration(self) -> None:
        # 500 ms = 8000 samples -> 14 frames (8064 samples) after the last speech frame.
        commits = simulate(probs((0.1, 5), (0.9, 10), (0.2, 30)), {"kind": "server_vad", "silence_ms": 500}, None, 10_000)
        self.assertEqual(commits, [(15 + 14) * SILERO_FRAME])

    def test_keep_alive_frames_between_release_and_threshold_extend_the_turn(self) -> None:
        # 0.4 is below the 0.5 start threshold but above the 0.35 release threshold.
        sequence = probs((0.9, 5), (0.2, 10), (0.4, 1), (0.2, 30))
        commits = simulate(sequence, {"kind": "server_vad", "silence_ms": 500}, None, 10_000)
        self.assertEqual(commits, [(16 + 14) * SILERO_FRAME])

    def test_keep_alive_level_does_not_start_a_turn(self) -> None:
        commits = simulate(probs((0.4, 50)), {"kind": "server_vad", "silence_ms": 500}, None, 10_000)
        self.assertEqual(commits, [])


class SemanticPolicyTests(unittest.TestCase):
    def policy(self, **overrides) -> dict:
        base = {"kind": "threshold", "gate_ms": 108, "theta": 0.8, "rescore_ms": 108, "timeout_ms": 2000}
        return {**base, **overrides}

    def test_rescores_until_complete_then_commits(self) -> None:
        calls: list[int] = []

        def scorer(start: int, end: int) -> float:
            calls.append(end)
            return 0.9 if len(calls) == 3 else 0.1

        commits = simulate(probs((0.9, 10), (0.1, 100)), self.policy(), scorer, 10_000)
        # Gate 108 ms = 3 frames, re-score every 3 frames: scores at +3, +6, +9 frames.
        self.assertEqual(calls, [(10 + k) * SILERO_FRAME for k in (3, 6, 9)])
        self.assertEqual(commits, [(10 + 9) * SILERO_FRAME])

    def test_force_commits_at_max_timeout_when_never_confident(self) -> None:
        commits = simulate(probs((0.9, 10), (0.1, 100)), self.policy(rescore_ms=None), lambda s, e: 0.0, 10_000)
        # 2000 ms = 32000 samples -> 56 frames (32256 samples).
        self.assertEqual(commits, [(10 + 56) * SILERO_FRAME])

    def test_speech_resuming_cancels_the_pending_decision(self) -> None:
        sequence = probs((0.9, 10), (0.1, 20), (0.9, 5), (0.1, 150))
        commits = simulate(sequence, self.policy(rescore_ms=None, timeout_ms=4000), lambda s, e: 0.0, 10_000)
        self.assertEqual(commits, [(35 + 112) * SILERO_FRAME])

    def test_turn_audio_starts_prefix_padding_before_speech(self) -> None:
        starts: list[int] = []
        simulate(probs((0.1, 20), (0.9, 5), (0.1, 10)), self.policy(theta=0.0),
                 lambda s, e: starts.append(s) or 1.0, 10_000)
        self.assertEqual(starts, [20 * SILERO_FRAME - 4800])

    def test_trimmed_window_ends_k_ms_after_the_last_keep_alive_frame(self) -> None:
        ends: list[int] = []
        # Last frame >= 0.35 ends at frame 12 (0.4 at index 11); last >= 0.5 ends at frame 10.
        sequence = probs((0.9, 10), (0.2, 1), (0.4, 1), (0.1, 100))
        for window in ("trimR100", "trimS0"):
            simulate(sequence, self.policy(window=window, rescore_ms=None, gate_ms=216), lambda s, e: ends.append(e) or 1.0, 10_000)
        self.assertEqual(ends, [12 * SILERO_FRAME + 1600, 10 * SILERO_FRAME])

    def test_wait_map_commits_confident_turns_at_the_gate(self) -> None:
        policy = {"kind": "waitmap", "gate_ms": 180, "gamma": 1.0, "rescore_ms": None, "timeout_ms": 4000}
        sure = simulate(probs((0.9, 10), (0.1, 200)), policy, lambda s, e: 1.0, 10_000)
        unsure = simulate(probs((0.9, 10), (0.1, 200)), policy, lambda s, e: 0.0, 10_000)
        self.assertEqual(sure, [(10 + 5) * SILERO_FRAME])  # 180 ms gate = 5 frames
        self.assertEqual(unsure, [(10 + 112) * SILERO_FRAME])


class OutcomeTests(unittest.TestCase):
    label = {
        "trial_id": "t", "type": "midthought", "source": "synth", "condition": "clean", "pause_s": 1.0,
        "segments": [{"speech_start": 1000, "speech_end": 5000}, {"speech_start": 29000, "speech_end": 40000}],
        "final_speech_end": 40000,
    }

    def test_commit_decided_without_any_seg2_audio_is_a_cut(self) -> None:
        at_resume = trial_outcome(self.label, [{"point": 29000, "t": math.nan}, {"point": 52000, "t": math.nan}])
        after_resume = trial_outcome(self.label, [{"point": 29001, "t": math.nan}, {"point": 52000, "t": math.nan}])
        self.assertTrue(at_resume["pauses"][0]["cut"])
        self.assertFalse(after_resume["pauses"][0]["cut"])
        self.assertEqual(after_resume["intra_segment_commits"], 1)
        # A commit inside seg2's speech still cuts the turn off.
        self.assertTrue(after_resume["turn_cutoff"])
        clean = trial_outcome(self.label, [{"point": 52000, "t": math.nan}])
        self.assertFalse(clean["turn_cutoff"])

    def test_arrival_cut_uses_send_schedule_of_voiced_samples(self) -> None:
        commits = [{"point": 20000, "t": 29000 / 24000}, {"point": 52000, "t": 3.0}]
        self.assertTrue(trial_outcome(self.label, commits, wall=True)["pauses"][0]["cut_arrival"])
        late = [{"point": 20000, "t": 29001 / 24000}, {"point": 52000, "t": 3.0}]
        self.assertFalse(trial_outcome(self.label, late, wall=True)["pauses"][0]["cut_arrival"])

    def test_late_arriving_pause_commit_still_cuts_the_turn(self) -> None:
        # Decided inside the pause (audio time) but delivered after seg2 resumed.
        commits = [{"point": 20000, "t": 1.5}, {"point": 52000, "t": 3.0}]
        outcome = trial_outcome(self.label, commits, wall=True)
        self.assertFalse(outcome["pauses"][0]["cut_arrival"])
        self.assertTrue(outcome["turn_cutoff"])

    def test_commit_before_hearing_the_last_voiced_sample_is_not_final(self) -> None:
        outcome = trial_outcome(self.label, [{"point": 40000, "t": math.nan}])
        self.assertTrue(outcome["censored"])
        self.assertEqual(outcome["intra_segment_commits"], 1)

    def test_missing_final_commit_is_censored_infinite_latency(self) -> None:
        outcome = trial_outcome(self.label, [{"point": 20000, "t": 1.0}], wall=True)
        self.assertTrue(outcome["censored"])
        self.assertTrue(math.isinf(outcome["latency_wall_s"]))

    def test_endpoint_latency_counts_from_capture_of_last_voiced_sample(self) -> None:
        outcome = trial_outcome(self.label, [{"point": 52000, "t": 40001 / 24000 + 0.75}], wall=True)
        self.assertAlmostEqual(outcome["latency_wall_s"], 0.75)
        self.assertAlmostEqual(outcome["latency_audio_s"], 0.5)


if __name__ == "__main__":
    unittest.main()
