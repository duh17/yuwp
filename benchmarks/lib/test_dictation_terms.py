"""Unit tests for dictionary-term scoring and the dict-terms lane's personal guard."""

from __future__ import annotations

import pytest

from benchmarks.lib.dictation_terms import exact_counts, loose_counts, score_terms

TERMS = ["Oppi", "Yuwp", "cohere-metal", "CohereKit", "oMLX", "MLX", "mlx serve", "clanker",
         "clanker farm", "Fish", "Fish Audio", "Drama 3", "Pi", "Draw Things", "ds4"]


def test_known_mishears_are_misses_with_what_was_heard() -> None:
    score = score_terms(
        "Push the cohere-metal fix to Oppi and rerun Yuwp's eval.",
        "Push the coherent metal fix to OB and rerun YUWT's eval.",
        TERMS,
    )
    assert (score["terms"], score["loose_hits"], score["exact_hits"]) == (3, 0, 0)
    assert {(miss["term"], miss["heard"]) for miss in score["misses"]} == {
        ("cohere-metal", "coherent metal"), ("Oppi", "ob"), ("Yuwp", "yuwt"),
    }


def test_loose_ignores_case_hyphens_spacing_and_number_words() -> None:
    score = score_terms(
        "Merge cohere-metal, then try Drama 3 with ds4 in Draw Things.",
        "Merge Cohere Metal, then try drama three with DS 4 in DrawThings.",
        TERMS,
    )
    assert (score["terms"], score["loose_hits"], score["exact_hits"]) == (4, 4, 0)
    assert score["misses"] == []


def test_longer_terms_claim_their_words_first() -> None:
    assert exact_counts("Restart oMLX and the clanker farm.", TERMS) == {"oMLX": 1, "clanker farm": 1}
    assert loose_counts("Fish Audio and a fish and pipeline", TERMS) == {"Fish Audio": 1, "Fish": 1}


def test_an_exact_hit_is_a_loose_hit_even_inside_a_longer_phrase() -> None:
    score = score_terms("Check MLX memory", "Check MLX serve memory", TERMS)
    assert (score["loose_hits"], score["exact_hits"]) == (1, 1)
    assert score["misses"] == []


def test_false_insertions_on_a_near_miss_negative() -> None:
    # The loose form ignores a case-only rewrite; the exact form counts it, and a new term counts in both.
    score = score_terms("grill the fish and bake a pie", "Grill the Fish and bake a Pi.", TERMS)
    assert score["terms"] == 0
    assert score["inserted_loose"] == {"Pi": 1}
    assert score["inserted_exact"] == {"Fish": 1, "Pi": 1}


def test_a_dropped_term_is_heard_as_nothing() -> None:
    score = score_terms("Ask Oppi now", "Ask now", TERMS)
    assert score["misses"] == [{"term": "Oppi", "heard": ""}]


def test_personal_section_rejects_text_that_is_not_a_phrase() -> None:
    pytest.importorskip("numpy")
    from benchmarks.lib.dictation_dict import assert_personal_aggregate

    assert_personal_aggregate({"terms_table": [{"term": "Oppi", "count": 3, "loose": 1}]}, TERMS)
    with pytest.raises(ValueError):
        assert_personal_aggregate({"terms_table": [{"term": "Oppi", "heard": "a private phrase"}]}, TERMS)
    with pytest.raises(ValueError):
        assert_personal_aggregate({"terms_table": [{"term": "my private words"}]}, TERMS)


def test_spoken_form_keeps_possessives_and_longest_terms() -> None:
    pytest.importorskip("numpy")
    from benchmarks.lib.dictation_dict import spoken_form

    spoken = {"Oppi": "Oppy", "OppiCore": "Oppy Core", "Yuwp": "Yoop", "MLX": "M L X", "oMLX": "oh M L X"}
    assert spoken_form("Yuwp's OppiCore talks to oMLX and MLX via Oppi.", spoken) == (
        "Yoop's Oppy Core talks to oh M L X and M L X via Oppy."
    )


def test_a_language_subset_rescores_only_that_languages_takes(tmp_path) -> None:
    pytest.importorskip("numpy")
    import json

    from benchmarks.lib.dictation_dict import personal_subset, score_clip

    personal = tmp_path / "personal" / "dict-terms"
    takes = [("en-1", "en", "Ask Oppi now", "Ask Opi now"), ("zh-1", "zh", "问 Oppi 一下", "")]
    rows = [{"clip": clip, "group": "personal", "source": "dictation", "language": language,
             "reference": reference, "duration_s": 2.0} for clip, language, reference, _ in takes]
    (personal / "runs" / "run" / "engines" / "oppi-cohere").mkdir(parents=True)
    (personal / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    records = [score_clip(row, {"final_text": hypothesis, "stop_ms": 10}, TERMS)
               for row, (*_, hypothesis) in zip(rows, takes, strict=True)]
    (personal / "runs" / "run" / "engines" / "oppi-cohere" / "clips.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records))

    section = personal_subset(tmp_path, "run", "oppi-cohere", "en", TERMS)
    assert (section["group"]["clips"], section["group"]["terms"], section["group"]["loose_hits"]) == (1, 1, 0)
    assert [row["term"] for row in section["terms_table"]] == ["Oppi"]
