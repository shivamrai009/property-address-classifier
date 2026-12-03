"""Classify property addresses with the trained model.

Usage:
    python predict.py --input unseen_addresses.csv --output predictions.csv

Input : CSV with columns `id`, `property_address` (extra columns are ignored).
Output: CSV with columns `id`, `categories` - one row per input row, same order,
        every `id` copied through unchanged.

The saved model is a complete pipeline (text normalisation -> features -> classifier),
so raw, noisy addresses go straight in; nothing has to be cleaned beforehand.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
import pandas as pd

from address_classifier.config import ID_COL, LABEL_COL, LABELS, MODEL_PATH, TEXT_COL
from address_classifier.normalize import clean_text

# An address with no usable characters carries no evidence for any specific property
# type, so it gets the catch-all category instead of whatever the model's bias favours.
EMPTY_ADDRESS_LABEL = "others"


def read_input(path: Path) -> pd.DataFrame:
    """Read the input CSV with every value kept exactly as text.

    * dtype=str               - ids such as "007" or "1e5" are not reinterpreted as numbers.
    * keep_default_na=False   - an address or id that literally reads "NA" stays a string.
    * utf-8-sig               - a byte-order mark at the start of the file is ignored.
    * encoding_errors=replace - a stray non-UTF-8 byte becomes U+FFFD (which the
                                normaliser already handles) instead of aborting the run.
    """
    if not path.is_file():
        raise SystemExit(f"error: input file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", encoding_errors="replace")
    df.columns = [str(column).strip() for column in df.columns]
    missing = [column for column in (ID_COL, TEXT_COL) if column not in df.columns]
    if missing:
        raise SystemExit(
            f"error: {path} must contain columns '{ID_COL}' and '{TEXT_COL}'; "
            f"missing {missing}, found {list(df.columns)}"
        )
    return df


def predict_labels(model, addresses: pd.Series) -> list[str]:
    """Predict a category for every address; blank addresses get EMPTY_ADDRESS_LABEL."""
    predictions = pd.Series(EMPTY_ADDRESS_LABEL, index=addresses.index, dtype=object)
    has_text = addresses.map(clean_text).str.len() > 0
    if has_text.any():
        predictions[has_text] = model.predict(addresses[has_text])
    return predictions.tolist()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify property addresses into categories.")
    parser.add_argument("--input", required=True, type=Path, help="CSV with columns id, property_address")
    parser.add_argument("--output", required=True, type=Path, help="where to write the CSV with columns id, categories")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="trained pipeline (default: best_model/model.joblib)")
    args = parser.parse_args(argv)

    df = read_input(args.input)
    if not args.model.is_file():
        raise SystemExit(f"error: model file not found: {args.model} (run `python train.py` to create it)")
    model = joblib.load(args.model)

    result = pd.DataFrame({ID_COL: df[ID_COL], LABEL_COL: predict_labels(model, df[TEXT_COL])})

    # Contract checks: fail loudly rather than write a file that silently breaks scoring.
    assert len(result) == len(df) and result[ID_COL].tolist() == df[ID_COL].tolist()
    assert set(result[LABEL_COL]) <= set(LABELS)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
