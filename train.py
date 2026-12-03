"""Train the selected model and save it to best_model/.

Usage:
    python train.py

Two things happen, in this order:
  1. Honest check - fit on the development part only and score on the hold-out part
     (addresses with no near-copy in training). These are the numbers quoted in the
     README, so anyone can reproduce them with this one command.
  2. Final model  - refit the same pipeline on ALL labelled rows and save it. More
     data is strictly better for the model that is actually shipped; its quality is
     estimated by step 1.

Why this model was selected is documented in reports/model_comparison.md.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib
import sklearn

from address_classifier import models
from address_classifier.config import DATA_PATH, LABEL_COL, LABELS, METADATA_PATH, MODEL_DIR, MODEL_PATH, SEED, TEXT_COL
from address_classifier.data import add_duplicate_groups, load_training_data, split_dev_holdout
from address_classifier.evaluate import confusion_frame, report_text, summary_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the address classifier and save it to best_model/.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="labelled .xlsx or .csv (default: data/train_dataset.xlsx)")
    args = parser.parse_args()

    df = add_duplicate_groups(load_training_data(args.data))
    dev, holdout = split_dev_holdout(df)
    print(f"Loaded {len(df)} labelled rows: {len(dev)} development, {len(holdout)} hold-out.")

    # 1. honest check on addresses the model has never seen (nor any near-copy of them)
    model = models.final_model().fit(dev[TEXT_COL], dev[LABEL_COL])
    holdout_pred = model.predict(holdout[TEXT_COL])
    holdout_metrics = summary_metrics(holdout[LABEL_COL], holdout_pred)
    print("\nHold-out performance (model fitted on the development part only):\n")
    print(report_text(holdout[LABEL_COL], holdout_pred))
    print(confusion_frame(holdout[LABEL_COL], holdout_pred).to_string(), "\n")

    # 2. final model on everything
    final = models.final_model().fit(df[TEXT_COL], df[LABEL_COL])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH, compress=3)
    metadata = {
        "description": models.FINAL_MODEL_DESCRIPTION,
        "labels": LABELS,
        "trained_rows": len(df),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "holdout_rows": len(holdout),
        "holdout_metrics_of_dev_fitted_model": holdout_metrics,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved final model (fitted on all {len(df)} rows) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
