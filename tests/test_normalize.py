"""Tests for the text normaliser.

Noisy inputs are written with \\u escapes on purpose: the characters under test are
invisible or look identical to ASCII, so literal text would be unreadable here.
"""

import math

import pytest

from address_classifier.confusables import CONFUSABLES
from address_classifier.normalize import clean_text, compact_text


@pytest.mark.parametrize(
    "raw, expected",
    [
        # zero-width space / non-joiner / joiner inside words are removed, not spaced
        ("Fla​t N‌o. 1‍2", "flat no. 12"),
        # Cyrillic homoglyphs: a, o, i, e, s, p, c, k, y, x
        ("Flаt Nо 5", "flat no 5"),
        ("Рlоt", "plot"),  # capital ER looks like P, small O
        ("ѕhoр", "shop"),  # small DZE = s, small ER = p
        ("Кatаrgam", "katargam"),
        # Greek homoglyphs
        ("Νo 7", "no 7"),  # capital NU
        ("Ιn Ζone", "in zone"),
        # fullwidth digits and letters
        ("Plot １０４", "plot 104"),
        ("Ｆｌａｔ", "flat"),
        # newlines, tabs, non-breaking and ideographic spaces, runs of spaces
        ("Plot 5,\n  India,\t 273001", "plot 5, india, 273001"),
        ("a b　c    d", "a b c d"),
        # replacement character becomes a word boundary
        ("Mouza �� Raniganj", "mouza raniganj"),
        # typographic punctuation
        ("“A” – B’s", "'a' - b's"),
        # accents are stripped to the base letter
        ("Café Röad", "cafe road"),
        # other invisibles: BOM, soft hyphen, word joiner, bidi mark
        ("﻿Sh­op⁠ ‎9", "shop 9"),
        # leading/trailing whitespace
        ("   Shop 9  ", "shop 9"),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_homoglyph_with_combining_mark_is_still_mapped():
    # Cyrillic IO (U+0451) decomposes to Cyrillic IE + diaeresis; both must be handled.
    assert clean_text("flаt sёctor") == "flat sector"


@pytest.mark.parametrize("missing", [None, float("nan"), math.nan, ""])
def test_missing_values_become_empty_string(missing):
    assert clean_text(missing) == ""


def test_non_string_input_is_stringified():
    assert clean_text(12345) == "12345"


def test_clean_text_is_idempotent():
    raw = "F‍latΝo １０4N１ St Floor А Wing"
    once = clean_text(raw)
    assert clean_text(once) == once


def test_every_confusable_maps_to_ascii():
    for source, target in CONFUSABLES.items():
        assert not source.isascii()
        assert target.isascii() and target.isalpha() and len(target) == 1
        assert clean_text(source) == target.lower()


def test_real_noisy_row_becomes_pure_ascii():
    raw = (
        "Fla​t No.1０１, １Ѕt Floor, Е Win‍g, Juhu "
        "Abhі‍shek Apartments"
    )
    assert clean_text(raw) == "flat no.101, 1st floor, e wing, juhu abhishek apartments"


def test_compact_text_ignores_spacing_and_punctuation():
    variants = ["flat no. 2 04, sai ap artments", "flatno.204,saiapartments", "flat no 204 sai apartments"]
    assert {compact_text(v) for v in variants} == {"flatno204saiapartments"}


def test_compact_text_can_mask_digits():
    assert compact_text("flat no 204 floor 2", mask_digits=True) == "flatno0floor0"
    assert compact_text("", mask_digits=True) == ""
