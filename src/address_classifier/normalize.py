"""Text normalisation for raw property addresses.

This module is the single source of truth for cleaning: the model pipeline calls
it at fit time and at predict time, so training and inference can never disagree.

The raw text carries four kinds of noise (quantified in reports/data_audit.md):

1. Invisible characters inside words  (zero-width space / joiner / non-joiner)
2. Homoglyphs                         (Cyrillic / Greek letters posing as Latin)
3. Compatibility forms                (fullwidth digits such as U+FF11 for "1")
4. Whitespace damage                  (spaces inserted into or removed between words,
                                       embedded newlines, runs of spaces)

`clean_text` removes 1-3 completely. Number 4 cannot be undone reliably (we cannot
know whether "hy derabad" was one word), so instead of guessing we expose a second
view, `compact_text`, with all separators removed; character n-grams over that view
are unaffected by where the spaces fell.
"""

import re
import unicodedata

from .confusables import CONFUSABLES_TABLE

# Invisible "filler" characters that Unicode classifies as letters or symbols, so the
# generic format-character rule below would not catch them.
_INVISIBLE_FILLERS = frozenset(
    "ᅟ"  # HANGUL CHOSEONG FILLER
    "ᅠ"  # HANGUL JUNGSEONG FILLER
    "ㅤ"  # HANGUL FILLER
    "⠀"  # BRAILLE PATTERN BLANK
)

_REPLACEMENT_CHAR = "�"

_WHITESPACE_RUN = re.compile(r"\s+")
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")
_DIGIT_RUN = re.compile(r"[0-9]+")


def _filter_char(ch: str) -> str:
    """Map one (already NFKD-decomposed) character by its Unicode category."""
    if ch.isascii() and ch.isprintable():
        return ch  # fast path: the overwhelming majority of characters
    if ch == _REPLACEMENT_CHAR:
        # U+FFFD marks bytes that were already lost upstream; it stood where real
        # characters used to be, so keep a word boundary rather than gluing neighbours.
        return " "
    if ch in _INVISIBLE_FILLERS:
        return ""
    category = unicodedata.category(ch)
    if category == "Cf":
        # Format characters: zero-width space/joiner/non-joiner, BOM, soft hyphen,
        # bidi marks... Removed (not replaced by a space) because they sit inside words.
        return ""
    if category in ("Mn", "Me"):
        # Combining marks left over from decomposition (accents, variation selectors).
        return ""
    if category in ("Cc", "Zs", "Zl", "Zp"):
        # Control characters (newline, tab) and every kind of space/line separator.
        return " "
    if category in ("Cs", "Co", "Cn"):
        # Lone surrogates, private-use and unassigned code points carry no meaning.
        return ""
    if category == "Pd":
        return "-"  # en dash, em dash, non-breaking hyphen ...
    if category in ("Pi", "Pf"):
        return "'"  # curly quotes
    return ch


def clean_text(raw: object) -> str:
    """Return a lower-case, Latin, single-spaced version of a raw address.

    Steps, in order (the order matters):
      1. NFKD        - fullwidth digits/letters and other compatibility forms become
                       ASCII, and accented letters split into base letter + mark.
                       Done first so a homoglyph carrying an accent is exposed as a
                       bare homoglyph for step 3.
      2. per-character filter by Unicode category (see `_filter_char`).
      3. homoglyph table - Cyrillic/Greek look-alikes -> Latin.
      4. lower-case and collapse whitespace.

    Missing values (None, NaN) become the empty string.
    """
    if raw is None or raw != raw:  # `x != x` is True only for NaN
        return ""
    text = unicodedata.normalize("NFKD", str(raw))
    text = "".join(map(_filter_char, text))
    text = text.translate(CONFUSABLES_TABLE)
    text = text.lower()
    return _WHITESPACE_RUN.sub(" ", text).strip()


def compact_text(cleaned: str, mask_digits: bool = False) -> str:
    """Squeeze a cleaned address down to its letters and digits only.

    "flat no. 2 04, sai ap artments" -> "flatno204saiapartments"

    Injected and deleted spaces, and inconsistent punctuation ("h.no" / "h no" /
    "hno"), all collapse to the same string. With `mask_digits=True` every run of
    digits becomes a single "0", so "flatno204" and "flatno17" share the n-grams of
    "flatno0" and the model learns the pattern instead of memorising numbers.
    """
    compact = _NON_ALPHANUMERIC.sub("", cleaned)
    if mask_digits:
        compact = _DIGIT_RUN.sub("0", compact)
    return compact
