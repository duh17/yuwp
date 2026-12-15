"""Dictionary-term scoring for the `dict-terms` lane: did the engine write the user's words?

A dictionary is a plain list, one phrase per line (`#` starts a comment). Two match
forms:

- **exact**: the phrase as written, case-sensitive, not inside a longer word
  (`oMLX` does not count as `MLX`, `Yuwp's` counts as `Yuwp`).
- **loose**: case-insensitive on word tokens with punctuation and hyphens split off
  and the number words zero..ten read as digits, where the term's tokens may also
  appear joined or split (`Cohere Metal`, `cohere metal`, `DS 4`, `drawthings` all
  count, `coherent metal` does not).

Overlapping phrases claim text longest first, so `clanker farm` is one `clanker farm`
and not also a `clanker`, and `Fish Audio` is not also a `Fish`.

A clip's labelled terms are the exact occurrences in its reference. Per clip:

- **recall** (loose / exact): per term, min(reference count, hypothesis count) over
  the labelled occurrences;
- **false insertions** (loose / exact): per term, hypothesis count above the
  reference count of the same form. The loose form ignores case, so a reference
  `fish` and a hypothesis `fish` is no insertion; the exact form counts `Fish` for a
  reference `fish`, the rewrite a biaser could make;
- **misses**: each labelled occurrence the hypothesis lacks, with the hypothesis words
  aligned to it (`cohere-metal` heard as `coherent metal`).
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

WORD = re.compile(r"[^\W_]+")
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def load_dictionary(path: Path) -> list[str]:
    phrases = []
    for line in path.read_text().splitlines():
        phrase = line.split("#", 1)[0].strip()
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def loose_tokens(text: str) -> list[str]:
    return [NUMBER_WORDS.get(token, token) for token in (word.lower() for word in WORD.findall(text))]


def _loose_span(tokens: Sequence[str], start: int, compact: str) -> int:
    """Tokens from `start` whose concatenation is `compact`, or 0."""
    joined = ""
    for end in range(start, len(tokens)):
        joined += tokens[end]
        if joined == compact:
            return end - start + 1
        if len(joined) >= len(compact) or not compact.startswith(joined):
            return 0
    return 0


def loose_spans(text: str, terms: Sequence[str]) -> list[tuple[str, int, int]]:
    """(term, first token, end token) of each loose occurrence, longest term first, no overlap."""
    tokens = loose_tokens(text)
    claimed = [False] * len(tokens)
    spans = []
    for term in sorted(terms, key=lambda t: -len("".join(loose_tokens(t)))):
        compact = "".join(loose_tokens(term))
        if not compact:
            continue
        index = 0
        while index < len(tokens):
            length = 0 if claimed[index] else _loose_span(tokens, index, compact)
            if length and not any(claimed[index:index + length]):
                claimed[index:index + length] = [True] * length
                spans.append((term, index, index + length))
                index += length
            else:
                index += 1
    return sorted(spans, key=lambda span: span[1])


def exact_counts(text: str, terms: Sequence[str]) -> Counter[str]:
    """Case-sensitive occurrences of each term as written, longest first, no overlap."""
    claimed: list[tuple[int, int]] = []
    counts: Counter[str] = Counter()
    for term in sorted(terms, key=len, reverse=True):
        for match in re.finditer(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", text):
            if any(match.start() < end and start < match.end() for start, end in claimed):
                continue
            claimed.append(match.span())
            counts[term] += 1
    return counts


def loose_counts(text: str, terms: Sequence[str]) -> Counter[str]:
    return Counter(term for term, _, _ in loose_spans(text, terms))


def _aligned(reference: Sequence[str], hypothesis: Sequence[str], start: int, end: int) -> list[str]:
    """The hypothesis tokens aligned to reference tokens [start, end)."""
    picked: list[str] = []
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            if start < i1 < end:
                picked += hypothesis[j1:j2]
            continue
        low, high = max(start, i1), min(end, i2)
        if low >= high or tag == "delete":
            continue
        if tag == "equal":
            picked += hypothesis[j1 + low - i1:j1 + high - i1]
        else:
            scale = (j2 - j1) / (i2 - i1)
            picked += hypothesis[j1 + round((low - i1) * scale):j1 + round((high - i1) * scale)]
    return picked


def score_terms(reference: str, hypothesis: str, terms: Sequence[str]) -> dict[str, Any]:
    """Term recall, false insertions and misses of one clip (see the module docstring)."""
    labelled = exact_counts(reference, terms)
    ref_loose = loose_counts(reference, terms)
    hyp_loose = loose_counts(hypothesis, terms)
    hyp_exact = exact_counts(hypothesis, terms)
    ref_tokens = loose_tokens(reference)
    hyp_tokens = loose_tokens(hypothesis)
    ref_spans = loose_spans(reference, terms)
    misses = []
    per_term = {}
    for term, count in sorted(labelled.items()):
        exact_hits = min(count, hyp_exact[term])
        # The written form is a loose match too, even where a longer phrase claimed it loosely
        # (`MLX serve` is loosely `mlx serve` but holds an exact `MLX`).
        loose_hits = max(exact_hits, min(count, hyp_loose[term]))
        per_term[term] = {"count": count, "loose": loose_hits, "exact": exact_hits}
        spans = [(start, end) for name, start, end in ref_spans if name == term]
        heard = [" ".join(_aligned(ref_tokens, hyp_tokens, start, end)) for start, end in spans]
        wrong = [text for text in heard if not loose_spans(text, [term])]
        for text in (wrong + heard)[: count - loose_hits]:
            misses.append({"term": term, "heard": text})
    inserted_loose = {t: n - ref_loose[t] for t, n in hyp_loose.items() if n > ref_loose[t]}
    inserted_exact = {t: n - labelled[t] for t, n in hyp_exact.items() if n > labelled[t]}
    return {
        "terms": sum(labelled.values()),
        "loose_hits": sum(entry["loose"] for entry in per_term.values()),
        "exact_hits": sum(entry["exact"] for entry in per_term.values()),
        "insertions_loose": sum(inserted_loose.values()),
        "insertions_exact": sum(inserted_exact.values()),
        "per_term": per_term,
        "misses": misses,
        "inserted_loose": dict(sorted(inserted_loose.items())),
        "inserted_exact": dict(sorted(inserted_exact.items())),
    }


def term_table(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per term over clips: occurrences, loose and exact hits, insertions and what misses became."""
    table: dict[str, dict[str, Any]] = {}

    def entry(term: str) -> dict[str, Any]:
        return table.setdefault(term, {"count": 0, "loose": 0, "exact": 0, "inserted_loose": 0,
                                       "inserted_exact": 0, "heard": Counter()})

    for record in records:
        for term, counts in record["per_term"].items():
            row = entry(term)
            for key in ("count", "loose", "exact"):
                row[key] += counts[key]
        for miss in record["misses"]:
            entry(miss["term"])["heard"][miss["heard"] or "(dropped)"] += 1
        for kind in ("loose", "exact"):
            for term, count in record[f"inserted_{kind}"].items():
                entry(term)[f"inserted_{kind}"] += count
    return table
