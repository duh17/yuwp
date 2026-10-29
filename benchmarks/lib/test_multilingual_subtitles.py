from __future__ import annotations

import unittest

from benchmarks.lib.multilingual_subtitles import Cue, parse_vtt, score_file, spoken_cue_text

VTT = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000 position:90%
[Dr. Ada] Hello <i>big</i> world.

00:00:03.000 --> 00:00:05.000
>> Second &amp; final line (laughs)
"""


class ReferenceParsingTests(unittest.TestCase):
    def test_vtt_cues_keep_times_and_lose_markup_annotations_and_turn_markers(self) -> None:
        cues = parse_vtt(VTT)
        self.assertEqual([(c.start, c.end) for c in cues], [(1.0, 3.0), (3.0, 5.0)])
        self.assertEqual(spoken_cue_text(cues[0].text), "Hello big world.")
        self.assertEqual(spoken_cue_text(cues[1].text), "Second & final line")
        self.assertEqual(spoken_cue_text("（笑）そうですね"), "そうですね")


def payload(items: list[tuple[str, float, float]], text: str, duration: float) -> dict:
    return {
        "text": text,
        "duration": duration,
        "segments": [{"text": text, "start": 0, "end": duration}],
        "debug": {"chunks": [{"items": [{"text": t, "start": s, "end": e} for t, s, e in items]}]},
    }


class TimingScoreTests(unittest.TestCase):
    def test_matched_words_measure_distance_to_their_cue_and_cue_edges(self) -> None:
        cues = [Cue(1.0, 3.0, "hello big world"), Cue(4.0, 6.0, "second line")]
        hyp = payload(
            [("Hello", 1.1, 1.4), ("big", 1.5, 1.8), ("world.", 3.6, 3.9),  # world starts 0.6 s late
             ("Second", 4.0, 4.4), ("line.", 5.0, 5.5)],
            "Hello big world. Second line.", 30.0,
        )
        score = score_file({"id": "x", "language": "en", "duration_sec": 30.0}, cues, hyp)
        self.assertEqual(score.errors.error_rate, 0.0)
        self.assertEqual(score.matched, 5)
        self.assertEqual(score.inside[0.25], 4)       # "world" is 0.6 s outside its cue
        self.assertEqual(score.inside[1.0], 5)
        self.assertAlmostEqual(max(score.onset_distance), 0.6)
        self.assertEqual([round(e, 2) for e in score.cue_onset_error], [0.1, 0.0])
        self.assertEqual([round(e, 2) for e in score.cue_offset_error], [0.9, -0.5])

    def test_words_inside_long_uncued_stretches_are_counted_and_cues_without_words_are_missed(self) -> None:
        cues = [Cue(0.0, 2.0, "one two"), Cue(20.0, 22.0, "three")]
        hyp = payload([("one", 0.2, 0.5), ("two", 0.6, 1.0), ("music", 10.0, 10.5)], "one two music", 30.0)
        score = score_file({"id": "x", "language": "en", "duration_sec": 30.0}, cues, hyp)
        self.assertEqual(score.gap_tokens, 1)          # 2-20 s has no cue; "music" starts inside it
        self.assertEqual(score.missed_cues, 1)         # nothing near 20-22 s
        self.assertEqual((score.errors.substitutions, score.errors.deletions, score.errors.insertions), (1, 0, 0))

    def test_chinese_drift_into_english_is_counted_per_segment(self) -> None:
        cues = [Cue(0.0, 2.0, "你好世界")]
        hyp = payload([("你", 0.1, 0.2)], "你好世界", 5.0)
        hyp["segments"] = [{"text": "你好世界。", "start": 0, "end": 2},
                           {"text": "Hello, world.", "start": 2, "end": 4}]
        score = score_file({"id": "x", "language": "zh", "duration_sec": 5.0}, cues, hyp)
        self.assertEqual((score.latin_segments, score.segments), (1, 2))


if __name__ == "__main__":
    unittest.main()
