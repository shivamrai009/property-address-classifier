"""Loading, validating, grouping and splitting the labelled dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .config import CV_FOLDS, DATA_PATH, LABEL_COL, LABELS, SEED, TEXT_COL
from .normalize import clean_text, compact_text

GROUP_COL = "group"

# Two addresses whose character-trigram TF-IDF cosine similarity is at least this
# are treated as copies of the same underlying address (see `add_duplicate_groups`).
NEAR_DUPLICATE_SIMILARITY = 0.7


def read_table(path: Path) -> pd.DataFrame:
    """Read a .xlsx or .csv file with every cell kept as text.

    `dtype=str` stops pandas from turning an all-digit address into a number, and
    `keep_default_na=False` stops it from turning the literal address "NA" into NaN.
    Truly empty cells come back as "" (csv) or NaN (xlsx); callers handle both.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str, keep_default_na=False, na_values=[""])
    # utf-8-sig transparently drops a byte-order mark if the file has one.
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_training_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Return the labelled data as a two-column frame of raw address and label.

    Only what is needed for a valid supervised set is done here:
      * rows with no address or no label are dropped (2 such rows in the given file);
      * labels are trimmed/lower-cased and checked against the predefined categories.
    The address text is left raw; normalisation belongs to the model pipeline.
    """
    df = read_table(path)
    missing = {TEXT_COL, LABEL_COL} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s): {sorted(missing)}")

    df = df[[TEXT_COL, LABEL_COL]].copy()
    df[LABEL_COL] = df[LABEL_COL].str.strip().str.lower()
    has_text = df[TEXT_COL].map(clean_text).str.len() > 0
    has_label = df[LABEL_COL].notna() & (df[LABEL_COL] != "")
    df = df[has_text & has_label]

    unknown = sorted(set(df[LABEL_COL]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unexpected label(s) in {path}: {unknown}")
    return df.reset_index(drop=True)


def add_duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `group` column that ties together copies of the same address.

    Why: the file contains many addresses more than once, each copy carrying
    different injected noise (and often different house/flat numbers). A plain random
    split puts one copy in train and its twin in validation, so the score partly
    measures memorisation. Splitting by group gives an honest estimate of how the
    model does on addresses it has never seen.

    How: compare addresses on their noise-free skeleton (letters only, digit runs
    masked), link every pair above `NEAR_DUPLICATE_SIMILARITY`, and take connected
    components of that graph as groups.
    """
    skeleton = df[TEXT_COL].map(lambda raw: compact_text(clean_text(raw), mask_digits=True))
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), sublinear_tf=True).fit_transform(
        skeleton
    )
    similarity = vectors @ vectors.T  # rows are L2-normalised, so this is cosine similarity
    similarity.data = (similarity.data >= NEAR_DUPLICATE_SIMILARITY).astype(np.int8)
    similarity.eliminate_zeros()
    _, group_ids = connected_components(similarity, directed=False)

    df = df.copy()
    df[GROUP_COL] = group_ids
    return df


def split_dev_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into development (~80%) and hold-out (~20%), stratified and group-aware.

    No duplicate group is shared between the two parts. The hold-out part is used
    once, for the final report; all model selection happens by cross-validation
    inside the development part. Requires the `group` column.
    """
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    dev_idx, holdout_idx = next(splitter.split(df[TEXT_COL], df[LABEL_COL], df[GROUP_COL]))
    return df.iloc[dev_idx].reset_index(drop=True), df.iloc[holdout_idx].reset_index(drop=True)
