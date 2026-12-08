"""Scoring units for the word-timing reference set.

English: one unit per word. Japanese: the written text split into UniDic
short-unit tokens; inside a token, each kana mora is a unit and each kanji run
is one unit, mapped onto the spoken morae of the token's UniDic pronunciation
(`pron`: particle は → ワ, へ → エ, long vowels as ー). Phone-based aligners time
morae; CTC aligners time characters; both meet at unit starts and ends.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import cache
from typing import Any

SMALL_YOON = "ャュョ"
SMALL_VOWELS = "ァィゥェォ"
SMALL_KANA = SMALL_YOON + SMALL_VOWELS + "ヮ"
VOWEL_KANA = {"ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o"}

# (consonant, vowel) for each plain katakana mora, in OpenJTalk phone names.
_ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サシスセソ", "z": "ザジズゼゾ",
    "t": "タチツテト", "d": "ダヂヅデド", "n": "ナニヌネノ", "h": "ハヒフヘホ", "b": "バビブベボ",
    "p": "パピプペポ", "m": "マミムメモ", "r": "ラリルレロ",
}
_SPECIAL = {"シ": ("sh", "i"), "ジ": ("j", "i"), "チ": ("ch", "i"), "ヂ": ("j", "i"), "ツ": ("ts", "u"),
            "ヅ": ("z", "u"), "フ": ("f", "u"), "ヤ": ("y", "a"), "ユ": ("y", "u"), "ヨ": ("y", "o"),
            "ワ": ("w", "a"), "ヲ": ("", "o"), "ヴ": ("v", "u")}
_PLAIN: dict[str, tuple[str, str]] = {}
for _cons, _kana in _ROWS.items():
    for _char, _vowel in zip(_kana, "aiueo"):
        _PLAIN[_char] = (_cons, _vowel)
_PLAIN.update(_SPECIAL)
_SMALL_VOWEL = {"ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}
_SMALL_YOON_VOWEL = {"ャ": "a", "ュ": "u", "ョ": "o"}
# Spellings UniDic's pron rewrites (シュヴァ → シュバ) or that sound alike.
_KANA_EQUIVALENT = {"ヴァ": "バ", "ヴィ": "ビ", "ヴ": "ブ", "ヴェ": "ベ", "ヴォ": "ボ", "ヅ": "ズ", "ヂ": "ジ",
                    "ヲ": "オ", "ハ": "ワ", "ヘ": "エ"}


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def is_kana(char: str) -> bool:
    return "ぁ" <= char <= "ゖ" or "ァ" <= char <= "ヺ" or char == "ー"


def normalize_chars(text: str) -> str:
    """The character string both references and hypotheses are compared on."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def normalize_word(text: str) -> str:
    return re.sub(r"[^a-z0-9']", "", unicodedata.normalize("NFKC", text).lower()).strip("'")


def split_morae(katakana: str) -> list[str]:
    """Katakana into morae: a small kana joins the mora before it; ッ, ン and ー stand alone."""
    morae: list[str] = []
    for char in katakana:
        if char in SMALL_KANA and morae and morae[-1] not in ("ッ", "ン", "ー"):
            morae[-1] += char
        else:
            morae.append(char)
    return morae


def mora_key(mora: str, previous_vowel: str | None) -> str:
    """OpenJTalk-style phone spelling of one mora ("ky o", "a", "N", "cl")."""
    if mora == "ン":
        return "N"
    if mora == "ッ":
        return "cl"
    if mora == "ー":
        return previous_vowel or "?"
    base, small = mora[0], mora[1:]
    cons, vowel = _PLAIN.get(base, ("?", "?"))
    if small and small[0] in _SMALL_YOON_VOWEL:
        vowel = _SMALL_YOON_VOWEL[small[0]]
        if cons not in ("sh", "ch", "j"):
            cons = {"": "y", "v": "vy", "f": "fy"}.get(cons, cons + "y")
    elif small and small[0] in _SMALL_VOWEL:
        vowel = _SMALL_VOWEL[small[0]]
        cons = {"": "w" if base == "ウ" else "y", "ts": "ts"}.get(cons, cons)
    return f"{cons} {vowel}".strip()


def mora_keys(morae: list[str]) -> list[str]:
    keys: list[str] = []
    vowel: str | None = None
    for mora in morae:
        key = mora_key(mora, vowel)
        keys.append(key)
        if key[-1:] in "aiueo" and key:
            vowel = key[-1]
    return keys


def _surface_pieces(surface: str) -> list[str]:
    """Kana morae and kanji (non-kana) runs of a surface form."""
    pieces: list[str] = []
    for char in surface:
        if is_kana(char):
            kata = to_katakana(char)
            if kata in SMALL_KANA and pieces and is_kana(pieces[-1][-1]) and pieces[-1][-1] not in "ッンー":
                pieces[-1] += char
            else:
                pieces.append(char)
        elif pieces and not is_kana(pieces[-1][-1]):
            pieces[-1] += char
        else:
            pieces.append(char)
    return pieces


def _kana_matches(piece: str, mora: str, previous_vowel: str | None) -> bool:
    kata = to_katakana(piece)
    if kata == mora or _KANA_EQUIVALENT.get(kata) == mora:
        return True
    if mora == "ー":
        return kata == "ー" or VOWEL_KANA.get(kata) is not None
    return False


def match_pieces(pieces: list[str], morae: list[str]) -> list[int] | None:
    """Morae count of each surface piece, or None when the spelling cannot be lined up with the reading."""

    @cache
    def solve(piece_index: int, mora_index: int) -> tuple[int, ...] | None:
        if piece_index == len(pieces):
            return () if mora_index == len(morae) else None
        piece = pieces[piece_index]
        remaining = len(pieces) - piece_index - 1
        if is_kana(piece[0]):
            if mora_index < len(morae) and _kana_matches(piece, morae[mora_index], None):
                rest = solve(piece_index + 1, mora_index + 1)
                return None if rest is None else (1, *rest)
            return None
        for count in range(1, len(morae) - mora_index - remaining + 1):
            rest = solve(piece_index + 1, mora_index + count)
            if rest is not None:
                return (count, *rest)
        return None

    result = solve(0, 0)
    return None if result is None else list(result)


@dataclass
class Unit:
    text: str
    chars: tuple[int, int]  # range in the clip's normalized string (ja) or word index (en)
    morae: tuple[int, int] | None = None  # range in the clip's mora list; None when untimeable by phones
    token: int = 0
    pause_before: bool = False


@dataclass
class ClipUnits:
    language: str
    norm: list[str]  # normalized characters (ja) or words (en)
    units: list[Unit]
    tokens: list[dict[str, Any]] = field(default_factory=list)  # {"text", "units": [first, last + 1]}
    mora_keys: list[str] = field(default_factory=list)


def english_units(words: list[str]) -> ClipUnits:
    norm = [n for n in (normalize_word(w) for w in words) if n]
    units = [Unit(w, (i, i + 1), token=i, pause_before=i == 0) for i, w in enumerate(norm)]
    return ClipUnits("en", norm, units, [{"text": w, "units": [i, i + 1]} for i, w in enumerate(norm)])


@cache
def _tagger() -> Any:
    import fugashi

    return fugashi.Tagger()


def japanese_units(text: str) -> ClipUnits:
    norm: list[str] = []
    units: list[Unit] = []
    tokens: list[dict[str, Any]] = []
    morae: list[str] = []
    pause_pending = True
    for word in _tagger()(unicodedata.normalize("NFKC", text)):
        surface = normalize_chars(word.surface)
        if not surface:
            pause_pending = True
            continue
        pron = word.feature.pron
        if (not pron or pron == "*") and all(is_kana(c) for c in surface):
            pron = to_katakana(surface)
        token_morae = split_morae(pron) if pron and pron != "*" else []
        pieces = _surface_pieces(surface)
        counts = match_pieces(pieces, token_morae) if token_morae else None
        first_unit = len(units)
        if counts is None:
            pieces, spans = [surface], [(0, len(token_morae))] if token_morae else [None]
        else:
            spans, offset = [], 0
            for count in counts:
                spans.append((offset, offset + count))
                offset += count
        for piece, span in zip(pieces, spans):
            mora_span = None if span is None else (len(morae) + span[0], len(morae) + span[1])
            long_vowel = (
                span is not None and units and len(units) > first_unit and units[-1].morae is not None
                and all(token_morae[i] == "ー" for i in range(*span))
            )
            start = len(norm)
            norm.extend(piece)
            if long_vowel:
                # A spelled long vowel (こう, ー) has no acoustic edge of its own: it extends the mora before it.
                previous = units[-1]
                previous.text += piece
                previous.chars = (previous.chars[0], len(norm))
                previous.morae = (previous.morae[0], mora_span[1])
                continue
            units.append(Unit(piece, (start, len(norm)), mora_span, len(tokens), pause_pending))
            pause_pending = False
        morae.extend(token_morae)
        tokens.append({"text": surface, "units": [first_unit, len(units)]})
    return ClipUnits("ja", norm, units, tokens, mora_keys(morae))


def phone_morae(phones: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Group OpenJTalk-style phones (pause phones removed) into timed morae keyed like `mora_key`."""
    morae: list[tuple[float, float, str]] = []
    onset: list[tuple[float, float, str]] = []
    for start, end, phone in phones:
        name = phone if phone in ("N", "cl") else phone.lower()
        if name in ("sil", "pau", "sp", "spn", ""):
            onset = []
            continue
        if name in ("a", "i", "u", "e", "o", "N", "cl"):
            begin = onset[0][0] if onset else start
            key = " ".join([*(p for _, _, p in onset), name]) if name not in ("N", "cl") else name
            morae.append((begin, end, key))
            onset = []
        else:
            onset.append((start, end, name))
    return morae
