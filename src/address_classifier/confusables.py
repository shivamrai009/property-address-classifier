"""Homoglyph table: non-Latin characters that render like Latin letters.

Why this exists
---------------
The data audit (reports/data_audit.md) shows ~94% of addresses contain Cyrillic or
Greek letters substituted for visually identical Latin ones, e.g. "Flаt" where the
"a" is U+0430 CYRILLIC SMALL LETTER A. Unicode normalisation (NFKC/NFKD) does NOT fix
this, because these are distinct letters of other alphabets, not compatibility forms.
Left alone, "flat" and "flаt" are different tokens and every keyword is fragmented
into dozens of spellings.

Design choices
--------------
* Visual mapping, not transliteration. Cyrillic "р" looks like Latin "p" and was used
  as "p" ("рlot" = "plot"); a transliteration library would turn it into "r".
* The table covers every common Latin look-alike, not just the characters seen in
  the training file, so the hidden test set can use look-alikes we never observed.
* Everything is written as \\u escapes with the Unicode name alongside, because the
  whole point is that these characters are indistinguishable in an editor.

Assumption: the addresses are Latin-script. Genuine Cyrillic/Greek text would be
garbled by this mapping, which is acceptable for this dataset.
"""

# Cyrillic -> Latin (upper case, then lower case).
_CYRILLIC = {
    "А": "A",  # CYRILLIC CAPITAL LETTER A
    "В": "B",  # CYRILLIC CAPITAL LETTER VE
    "Е": "E",  # CYRILLIC CAPITAL LETTER IE
    "Ѕ": "S",  # CYRILLIC CAPITAL LETTER DZE
    "І": "I",  # CYRILLIC CAPITAL LETTER BYELORUSSIAN-UKRAINIAN I
    "Ј": "J",  # CYRILLIC CAPITAL LETTER JE
    "К": "K",  # CYRILLIC CAPITAL LETTER KA
    "М": "M",  # CYRILLIC CAPITAL LETTER EM
    "Н": "H",  # CYRILLIC CAPITAL LETTER EN
    "О": "O",  # CYRILLIC CAPITAL LETTER O
    "Р": "P",  # CYRILLIC CAPITAL LETTER ER
    "С": "C",  # CYRILLIC CAPITAL LETTER ES
    "Т": "T",  # CYRILLIC CAPITAL LETTER TE
    "У": "Y",  # CYRILLIC CAPITAL LETTER U
    "Х": "X",  # CYRILLIC CAPITAL LETTER HA
    "Ү": "Y",  # CYRILLIC CAPITAL LETTER STRAIGHT U
    "Ӏ": "I",  # CYRILLIC LETTER PALOCHKA
    "Ԛ": "Q",  # CYRILLIC CAPITAL LETTER QA
    "Ԝ": "W",  # CYRILLIC CAPITAL LETTER WE
    "а": "a",  # CYRILLIC SMALL LETTER A
    "в": "b",  # CYRILLIC SMALL LETTER VE (small-capital B shape)
    "е": "e",  # CYRILLIC SMALL LETTER IE
    "ѕ": "s",  # CYRILLIC SMALL LETTER DZE
    "і": "i",  # CYRILLIC SMALL LETTER BYELORUSSIAN-UKRAINIAN I
    "ј": "j",  # CYRILLIC SMALL LETTER JE
    "к": "k",  # CYRILLIC SMALL LETTER KA
    "м": "m",  # CYRILLIC SMALL LETTER EM (small-capital M shape)
    "н": "h",  # CYRILLIC SMALL LETTER EN (small-capital H shape)
    "о": "o",  # CYRILLIC SMALL LETTER O
    "р": "p",  # CYRILLIC SMALL LETTER ER
    "с": "c",  # CYRILLIC SMALL LETTER ES
    "т": "t",  # CYRILLIC SMALL LETTER TE (small-capital T shape)
    "у": "y",  # CYRILLIC SMALL LETTER U
    "х": "x",  # CYRILLIC SMALL LETTER HA
    "ү": "y",  # CYRILLIC SMALL LETTER STRAIGHT U
    "һ": "h",  # CYRILLIC SMALL LETTER SHHA
    "ӏ": "l",  # CYRILLIC SMALL LETTER PALOCHKA
    "ԁ": "d",  # CYRILLIC SMALL LETTER KOMI DE
    "ԛ": "q",  # CYRILLIC SMALL LETTER QA
    "ԝ": "w",  # CYRILLIC SMALL LETTER WE
    "ѵ": "v",  # CYRILLIC SMALL LETTER IZHITSA
}

# Greek -> Latin (upper case, then lower case).
_GREEK = {
    "Α": "A",  # GREEK CAPITAL LETTER ALPHA
    "Β": "B",  # GREEK CAPITAL LETTER BETA
    "Ε": "E",  # GREEK CAPITAL LETTER EPSILON
    "Ζ": "Z",  # GREEK CAPITAL LETTER ZETA
    "Η": "H",  # GREEK CAPITAL LETTER ETA
    "Ι": "I",  # GREEK CAPITAL LETTER IOTA
    "Κ": "K",  # GREEK CAPITAL LETTER KAPPA
    "Μ": "M",  # GREEK CAPITAL LETTER MU
    "Ν": "N",  # GREEK CAPITAL LETTER NU
    "Ο": "O",  # GREEK CAPITAL LETTER OMICRON
    "Ρ": "P",  # GREEK CAPITAL LETTER RHO
    "Τ": "T",  # GREEK CAPITAL LETTER TAU
    "Υ": "Y",  # GREEK CAPITAL LETTER UPSILON
    "Χ": "X",  # GREEK CAPITAL LETTER CHI
    "α": "a",  # GREEK SMALL LETTER ALPHA
    "ι": "i",  # GREEK SMALL LETTER IOTA
    "κ": "k",  # GREEK SMALL LETTER KAPPA
    "ν": "v",  # GREEK SMALL LETTER NU
    "ο": "o",  # GREEK SMALL LETTER OMICRON
    "ρ": "p",  # GREEK SMALL LETTER RHO
    "υ": "u",  # GREEK SMALL LETTER UPSILON
    "χ": "x",  # GREEK SMALL LETTER CHI
}

# Latin-script and other look-alikes that Unicode decomposition does not reduce.
_OTHER = {
    "ı": "i",  # LATIN SMALL LETTER DOTLESS I
    "ɑ": "a",  # LATIN SMALL LETTER ALPHA
    "ɡ": "g",  # LATIN SMALL LETTER SCRIPT G
    "ɪ": "i",  # LATIN LETTER SMALL CAPITAL I
    "օ": "o",  # ARMENIAN SMALL LETTER OH
    "հ": "h",  # ARMENIAN SMALL LETTER HO
    "ս": "u",  # ARMENIAN SMALL LETTER SEH
    "ո": "n",  # ARMENIAN SMALL LETTER VO
}

CONFUSABLES: dict[str, str] = {**_CYRILLIC, **_GREEK, **_OTHER}

# Pre-built table for str.translate (keys must be code points).
CONFUSABLES_TABLE: dict[int, str] = {ord(src): dst for src, dst in CONFUSABLES.items()}
