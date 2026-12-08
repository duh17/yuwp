from __future__ import annotations

import unittest

import numpy as np

from benchmarks.lib.timing_score import (
    build_consensus_clip,
    calibration,
    consensus,
    score_clip,
    stats,
    summarize,
    tie_abutting_ends,
)
from benchmarks.lib.timing_sources import ipa_to_phones, units_from_morae
from benchmarks.lib.timing_text import english_units, japanese_units, phone_morae
from benchmarks.lib.timing_voters.ctc_common import ctc_align, greedy_tokens, unit_times


def reference(units: list[tuple[str, float | None, float | None]], tokens: list[list[int]] | None = None,
              pauses: set[tuple[int, str]] = frozenset()) -> dict:
    clip_units = []
    for index, (text, start, end) in enumerate(units):
        clip_units.append({"text": text, "token": index, "start": start, "end": end,
                           "start_pause": (index, "start") in pauses, "end_pause": (index, "end") in pauses})
    tokens = tokens or [[i, i + 1] for i in range(len(units))]
    return {"clip": "c", "units": clip_units, "tokens": [{"text": "", "units": t} for t in tokens]}


class ConsensusTests(unittest.TestCase):
    def test_keeps_the_median_only_when_every_voter_is_within_the_spread(self) -> None:
        self.assertEqual(consensus([1.00, 1.03, 1.01], 0.04), (1.01, 0.030000000000000027))
        self.assertIsNone(consensus([1.00, 1.05, 1.01], 0.04)[0])
        self.assertIsNone(consensus([1.00, None, 1.01], 0.04)[0])
        self.assertEqual(consensus([1.00, 1.03, 1.01], 0.04, anchor=0)[0], 1.00)

    def test_calibration_removes_a_steady_ctc_lag_before_agreement_is_tested(self) -> None:
        hmm = {"c": [[1.0, 1.2], [1.2, 1.5], [2.0, 2.3]]}
        ctc = {"c": [[1.05, 1.17], [1.25, 1.47], [2.12, 2.27]]}  # starts +50 ms (one +120), ends -30 ms
        offsets = calibration([hmm, ctc], anchor=0)
        self.assertEqual([round(x, 3) for x in offsets[1]], [0.05, -0.03])
        clip = {"clip": "c", "text": "", "tokens": [], "units": [{"text": t, "token": i} for i, t in enumerate("abc")]}
        ref, _, _ = build_consensus_clip(clip, [hmm["c"], ctc["c"]], 0.02, anchor=0, offsets=offsets)
        self.assertEqual([(u["start"], u["end"]) for u in ref["units"]], [(1.0, 1.2), (1.2, 1.5), (None, 2.3)])
        raw, _, _ = build_consensus_clip(clip, [hmm["c"], ctc["c"]], 0.02)
        self.assertEqual([(u["start"], u["end"]) for u in raw["units"]], [(None, None)] * 3)

    def test_ctc_end_at_an_unpaused_boundary_is_its_next_start(self) -> None:
        anchor = [[0.0, 0.2], [0.2, 0.4], [0.6, 0.8]]  # pause before the third unit
        ctc = [[0.05, 0.08], [0.24, 0.26], [0.65, 0.66]]
        self.assertEqual(tie_abutting_ends(ctc, anchor), [[0.05, 0.24], [0.24, 0.26], [0.65, 0.66]])

    def test_gap_before_a_unit_marks_both_sides_of_the_pause(self) -> None:
        clip = {"clip": "c", "text": "", "tokens": [], "units": [
            {"text": "a", "token": 0}, {"text": "b", "token": 1}, {"text": "c", "token": 2}]}
        votes = [[[0.0, 0.2], [0.2, 0.4], [0.6, 0.8]]] * 3
        ref, _, _ = build_consensus_clip(clip, votes, 0.04)
        self.assertEqual([u["start_pause"] for u in ref["units"]], [True, False, True])
        self.assertEqual([u["end_pause"] for u in ref["units"]], [False, True, True])


class EnglishScoringTests(unittest.TestCase):
    def test_scores_matched_word_edges_and_skips_misrecognised_and_merged_inner_edges(self) -> None:
        ref = reference([("she", 0.10, 0.30), ("had", 0.30, 0.50), ("your", 0.50, 0.60), ("suit", 0.70, None)])
        items = [
            {"text": "She", "start": 0.12, "end": 0.29},
            {"text": "hat", "start": 0.30, "end": 0.50},  # wrong word: no score for "had"
            {"text": "your suit.", "start": 0.45, "end": 0.95},  # one item over two words
        ]
        scored = score_clip(ref, items, "en")
        errors = {(s.kind, round(s.error * 1000)) for s in scored if s.error is not None}
        self.assertEqual(errors, {("start", 20), ("end", -10), ("start", -50)})
        self.assertEqual(len(scored), 7)  # "suit" end is not in the reference
        summary = summarize(scored, "en")["word"]["both"]["all"]
        self.assertEqual((summary["scored"], summary["reference"]), (3, 7))
        self.assertAlmostEqual(summary["bias_ms"], (20 - 10 - 50) / 3)

    def test_stats_thresholds_and_p90(self) -> None:
        from benchmarks.lib.timing_score import Scored

        rows = [Scored("start", False, True, e / 1000) for e in (5, -15, 25, 60, -120)] + \
            [Scored("end", False, True, None)]
        result = stats(rows)
        self.assertEqual(result["coverage"], 5 / 6)
        self.assertEqual(result["median_abs_ms"], 25)
        self.assertEqual(result["p90_abs_ms"], 120)
        self.assertEqual((result["within_20ms"], result["within_50ms"], result["within_100ms"]), (0.4, 0.6, 0.8))


class JapaneseUnitTests(unittest.TestCase):
    def test_reading_alignment_handles_particles_long_vowels_and_kanji_runs(self) -> None:
        clip = japanese_units("今日は、東京へ行こう。")
        self.assertEqual([u.text for u in clip.units], ["今日", "は", "東京", "へ", "行", "こう"])
        keys = clip.mora_keys
        self.assertEqual([keys[slice(*u.morae)] for u in clip.units],
                         [["ky o", "o"], ["w a"], ["t o", "o", "ky o", "o"], ["e"], ["i"], ["k o", "o"]])
        self.assertEqual([u.pause_before for u in clip.units], [True, False, True, False, False, False])
        self.assertEqual([t["units"] for t in clip.tokens], [[0, 1], [1, 2], [2, 3], [3, 4], [4, 6]])

    def test_scores_per_character_and_per_token_edges(self) -> None:
        # Units: 行 | こう (one token), は (token): token edges are 行 start, こう end, は start/end.
        ref = reference([("行", 1.0, 1.1), ("こう", 1.1, 1.4), ("は", 1.4, 1.6)], tokens=[[0, 2], [2, 3]])
        per_char = [{"text": c, "start": s, "end": e} for c, s, e in
                    [("行", 1.01, 1.12), ("こ", 1.12, 1.3), ("う", 1.3, 1.45), ("は", 1.45, 1.6)]]
        summary = summarize(score_clip(ref, per_char, "ja"), "ja")
        self.assertEqual(summary["character"]["both"]["all"]["scored"], 6)
        self.assertEqual(summary["token"]["both"]["all"]["scored"], 4)
        per_token = [{"text": "行こう", "start": 0.98, "end": 1.38}, {"text": "は", "start": 1.38, "end": 1.6}]
        summary = summarize(score_clip(ref, per_token, "ja"), "ja")
        self.assertEqual(summary["token"]["both"]["all"]["scored"], 4)
        self.assertEqual(summary["character"]["both"]["all"]["scored"], 4)  # inner 行|こう edges unscored
        self.assertAlmostEqual(summary["token"]["start"]["all"]["mean_abs_ms"], 20)


class PhoneVoteTests(unittest.TestCase):
    def test_openjtalk_phones_time_units_and_a_misread_mora_drops_only_its_units(self) -> None:
        clip = japanese_units("水を")
        record = {"mora_keys": clip.mora_keys,
                  "units": [{"morae": list(u.morae)} for u in clip.units]}
        phones = [(0.0, 0.3, "sil"), (0.3, 0.34, "m"), (0.34, 0.42, "i"), (0.42, 0.51, "z"), (0.51, 0.54, "u"),
                  (0.54, 0.6, "pau"), (0.6, 0.7, "o"), (0.7, 0.9, "sil")]
        self.assertEqual(units_from_morae(record, phone_morae(phones)), [[0.3, 0.54], [0.6, 0.7]])
        phones[4] = (0.51, 0.54, "o")  # "z o" instead of "z u"
        self.assertEqual(units_from_morae(record, phone_morae(phones)), [[0.3, None], [0.6, 0.7]])

    def test_mfa_ipa_geminates_nasals_palatals_and_long_vowels(self) -> None:
        # きって + ん + きょう: c i tː e ɴ c oː
        phones = [(0.0, 0.1, "c"), (0.1, 0.2, "i"), (0.2, 0.35, "tː"), (0.35, 0.45, "e"), (0.45, 0.5, "ŋ"),
                  (0.5, 0.55, "c"), (0.55, 0.75, "oː")]
        morae = phone_morae(ipa_to_phones(phones))
        self.assertEqual([m[2] for m in morae], ["k i", "cl", "t e", "N", "ky o", "o"])
        self.assertEqual(morae[2][:2], (0.35, 0.45))
        self.assertEqual(morae[5][:2], (0.65, 0.75))


class CTCTests(unittest.TestCase):
    def test_viterbi_finds_emission_frames_and_separates_repeated_tokens(self) -> None:
        # Frames: blank, A, A, blank, A, blank, B ; targets A A B (blank=0, A=1, B=2).
        best = [0, 1, 1, 0, 1, 0, 2]
        log_probs = np.full((len(best), 3), np.log(0.05))
        log_probs[np.arange(len(best)), best] = np.log(0.9)
        self.assertEqual(ctc_align(log_probs, [1, 1, 2], 0), [(1, 3), (4, 5), (6, 7)])
        self.assertIsNone(ctc_align(log_probs[:2], [1, 1, 2], 0))

    def test_unit_edges_inside_a_multi_character_token_stay_untimed(self) -> None:
        ids, chars = greedy_tokens("ですね", {"です": 5, "ね": 6, "で": 7})
        self.assertEqual((ids, chars), ([5, 6], [(0, 2), (2, 3)]))
        times = unit_times(["で", "す", "ね"], chars, [(10, 12), (14, 15)], 0.02)
        self.assertEqual(times, [[0.2, None], [None, 0.24], [0.28, 0.3]])

    def test_english_units_drop_punctuation_only_words(self) -> None:
        self.assertEqual(english_units(["Don't", "--", "stop."]).norm, ["don't", "stop"])


if __name__ == "__main__":
    unittest.main()
