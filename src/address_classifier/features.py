"""Feature extraction: TF-IDF views of the address plus keyword flags.

Complementary views of the same cleaned text:

* word view     - word unigrams and bigrams. Precise when spacing is intact
                  ("flat no", "survey no"), but breaks when a space is injected
                  ("su rvey") or dropped ("flatno").
* char view     - character n-grams within word boundaries. Survives typos and
                  partially survives spacing damage.
* compact view  - character n-grams over the text with every separator removed
                  ("flatno204saiapartments"). Completely insensitive to where the
                  spaces and punctuation fell, which is the dominant noise left
                  after Unicode cleaning.
* prefix view   - character n-grams over only the first PREFIX_LENGTH characters of
                  the compact view. Addresses usually open with the unit descriptor
                  ("flat no 204 ...", "shop no 12 ...", "survey no 31 ..."), and the
                  TF-IDF vector of a 300-character address dilutes that opening.
* keyword flags - 0/1 indicators for property-type vocabulary; unlike TF-IDF
                  weights they do not shrink as the address gets longer.

Every vectoriser calls the shared normaliser through its `preprocessor`, so a fitted
pipeline accepts raw address strings directly; there is no separate cleaning step
for a caller to forget.
"""

import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from .normalize import clean_text, compact_text

PREFIX_LENGTH = 25

# --- preprocessors (module-level functions so fitted pipelines can be pickled) -------


def to_compact(raw: object) -> str:
    return compact_text(clean_text(raw))


def to_compact_masked(raw: object) -> str:
    return compact_text(clean_text(raw), mask_digits=True)


def to_compact_prefix(raw: object) -> str:
    return to_compact(raw)[:PREFIX_LENGTH]


def to_raw_lower(raw: object) -> str:
    """No Unicode cleaning at all; used only by the 'what if we skip cleaning' ablation."""
    return "" if raw is None or raw != raw else str(raw).lower()


# --- keyword flags -------------------------------------------------------------------

# Vocabulary per property type, matched on the compact view so that "h.no", "h no"
# and "hno" are the same thing. These four patterns are also the whole of the
# rule-based baseline in models.py.
KEYWORD_PATTERNS: dict[str, str] = {
    "flat": r"flat|apartment|floor|tower|wing|bhk|chsl|residency|heights",
    "commercial unit": r"shop|office|showroom|godown|commercial|plaza|mall|market|industrial|factory|shed|gala",
    "houseorplot": r"house|hno|plot|villa|bungalow|dno|doorno|municipalno|ward",
    "landparcel": r"survey|syno|khasra|gatno|land|acre|hectare|guntha|agricultur|khewat|khata|rsno|mouza",
}
_COMPILED_KEYWORDS = {label: re.compile(pattern) for label, pattern in KEYWORD_PATTERNS.items()}

# Individual address terms, each of which becomes its own 0/1 column. The list mixes
# property-type words with administrative and locality words (village, tehsil, ward,
# sector ...) because the kind of locality description is itself a signal: rural
# revenue terms go with land parcels, society/sector terms with flats and houses.
# Terms are matched as substrings of the compact view; the classifier learns how
# much (or how little) weight each one deserves.
DOMAIN_TERMS: tuple[str, ...] = tuple(
    """
    flat apartment apt floor tower wing bhk chsl society residency heights
    shop office showroom godown commercial plaza mall market complex industrial factory shed gala unit hotel
    house hno plot villa bungalow bunglow dno doorno ward site rowhouse duplex
    survey syno sno khasra gat gata land acre hectare guntha agricult khewat khata khatian rsno mouza mauza dag patta arazi
    village gram tehsil taluk mohalla abadi property holding municipal building bazar
    colony nagar sector block phase layout road near opp
    """.split()
)


def keyword_hits(raw: object) -> dict[str, bool]:
    """Which property-type vocabularies appear in this address."""
    compact = to_compact(raw)
    return {label: bool(rx.search(compact)) for label, rx in _COMPILED_KEYWORDS.items()}


class KeywordFlags(BaseEstimator, TransformerMixin):
    """Binary columns: one per property-type pattern, then one per domain term."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            compact = to_compact(raw)
            type_flags = [bool(rx.search(compact)) for rx in _COMPILED_KEYWORDS.values()]
            term_flags = [term in compact for term in DOMAIN_TERMS]
            rows.append(type_flags + term_flags)
        width = len(KEYWORD_PATTERNS) + len(DOMAIN_TERMS)
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float32).reshape(len(rows), width))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            [f"type_{label}" for label in KEYWORD_PATTERNS] + [f"term_{term}" for term in DOMAIN_TERMS]
        )


# --- feature union -------------------------------------------------------------------


def build_features(
    word: bool = True,
    char: bool = True,
    compact: bool = True,
    prefix: bool = True,
    keywords: bool = True,
    mask_digits: bool = False,
    normalise: bool = True,
    min_df: int = 2,
    max_features: int | None = None,
) -> FeatureUnion:
    """Assemble the requested feature blocks.

    The boolean switches exist so experiments/02_compare_models.py can ablate each
    block; `normalise=False` swaps the cleaner for plain lower-casing to measure what
    the Unicode normalisation is worth (the compact and prefix views and the keyword
    flags are defined on cleaned text, so they are not available in that mode).
    """
    preprocess = clean_text if normalise else to_raw_lower
    shared = dict(sublinear_tf=True, min_df=min_df, max_features=max_features, dtype=np.float32)
    blocks = []
    if word:
        blocks.append(
            (
                "word",
                TfidfVectorizer(
                    preprocessor=preprocess,
                    analyzer="word",
                    token_pattern=r"[a-z0-9]+",
                    ngram_range=(1, 2),
                    **shared,
                ),
            )
        )
    if char:
        blocks.append(
            (
                "char",
                TfidfVectorizer(
                    preprocessor=preprocess, analyzer="char_wb", ngram_range=(2, 5), **shared
                ),
            )
        )
    if compact and normalise:
        blocks.append(
            (
                "compact",
                TfidfVectorizer(
                    preprocessor=to_compact_masked if mask_digits else to_compact,
                    analyzer="char",
                    ngram_range=(3, 6),
                    **shared,
                ),
            )
        )
    if prefix and normalise:
        blocks.append(
            (
                "prefix",
                TfidfVectorizer(
                    preprocessor=to_compact_prefix, analyzer="char", ngram_range=(2, 5), **shared
                ),
            )
        )
    if keywords and normalise:
        blocks.append(("keywords", KeywordFlags()))
    if not blocks:
        raise ValueError("At least one feature block must be enabled.")
    return FeatureUnion(blocks)
