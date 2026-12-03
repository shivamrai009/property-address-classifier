"""Step 2 - compare model families and feature choices, and justify the final model.

Everything here runs on the development set only, with 5-fold cross-validation in
which near-duplicate addresses are kept in the same fold (StratifiedGroupKFold).
The hold-out set is never touched by this script.

Four questions, one table each in reports/model_comparison.md:
  A. Which model family works best on the same features?
  B. What is each preprocessing / feature decision worth? (ablation)
  C. How sensitive is the chosen model to its regularisation strength?
  D. How much would a naive random split have over-estimated quality?

Run:  python experiments/02_compare_models.py        (about 15 minutes on a laptop)
"""

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from address_classifier import models
from address_classifier.config import CV_FOLDS, LABEL_COL, REPORTS_DIR, SEED, TEXT_COL
from address_classifier.data import GROUP_COL, add_duplicate_groups, load_training_data, split_dev_holdout
from address_classifier.evaluate import markdown_table

SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy"}


def cross_validated_scores(name: str, estimator, X, y, folds) -> dict:
    """Mean and spread of macro F1 / accuracy over the given folds."""
    started = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # LightGBM feature-name chatter
        scores = cross_validate(estimator, X, y, cv=folds, scoring=SCORING, n_jobs=CV_FOLDS)
    row = {
        "model": name,
        "macro_f1": float(np.mean(scores["test_macro_f1"])),
        "macro_f1_std": float(np.std(scores["test_macro_f1"])),
        "accuracy": float(np.mean(scores["test_accuracy"])),
        "seconds": round(time.time() - started),
    }
    print(f"{name:<58} macro F1 {row['macro_f1']:.4f} +/- {row['macro_f1_std']:.4f}   acc {row['accuracy']:.4f}   {row['seconds']}s", flush=True)
    return row


def main() -> None:
    dev, _holdout = split_dev_holdout(add_duplicate_groups(load_training_data()))
    X, y = dev[TEXT_COL], dev[LABEL_COL]
    group_folds = list(
        StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(X, y, dev[GROUP_COL])
    )
    random_folds = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(X, y))

    def run(name, estimator, folds=group_folds):
        return cross_validated_scores(name, estimator, X, y, folds)

    final = models.FINAL_FEATURES  # the feature set the shipped model uses

    # --- A. model families, identical features -----------------------------------------
    print("\nA. model families")
    families = [
        run("Keyword rules (no learning)", models.KeywordRuleBaseline()),
        run("Complement Naive Bayes", models.make_pipeline(models.complement_nb(), **final)),
        run("SGD (modified Huber)", models.make_pipeline(models.sgd_modified_huber(), **final)),
        run("Logistic Regression", models.make_pipeline(models.logistic_regression(), **final)),
        run("Linear SVM", models.make_pipeline(models.linear_svm(), **final)),
        run("LightGBM (gradient-boosted trees)", models.make_pipeline(models.lightgbm_classifier(), **{**final, "min_df": 5})),
    ]

    # --- B. ablation with the linear SVM ---------------------------------------------------
    print("\nB. preprocessing / feature ablation (Linear SVM)")
    svm = models.linear_svm
    off = dict(word=False, char=False, compact=False, prefix=False, keywords=False)
    ablation = [
        run("word n-grams only, NO Unicode cleaning", models.make_pipeline(svm(), **{**off, "word": True, "normalise": False})),
        run("word n-grams only", models.make_pipeline(svm(), **{**off, "word": True})),
        run("char n-grams only, NO Unicode cleaning", models.make_pipeline(svm(), **{**off, "char": True, "normalise": False})),
        run("char n-grams only", models.make_pipeline(svm(), **{**off, "char": True})),
        run("compact-view n-grams only", models.make_pipeline(svm(), **{**off, "compact": True})),
        run("word + char", models.make_pipeline(svm(), **{**off, "word": True, "char": True})),
        run("word + char + compact", models.make_pipeline(svm(), **{**off, "word": True, "char": True, "compact": True})),
        run("word + char + compact + keyword flags", models.make_pipeline(svm(), **{**off, "word": True, "char": True, "compact": True, "keywords": True})),
        run("word + char + compact + keyword flags + prefix (final)", models.make_pipeline(svm(), **final)),
        run("final, but digits masked in compact view", models.make_pipeline(svm(), **{**final, "mask_digits": True})),
        run("final, but NO Unicode cleaning (word + char only)", models.make_pipeline(svm(), **{**off, "word": True, "char": True, "normalise": False})),
    ]

    # --- C. regularisation sensitivity -------------------------------------------------------
    print("\nC. regularisation strength (Linear SVM, final features)")
    sensitivity = [
        run(f"Linear SVM, C={C}", models.make_pipeline(models.linear_svm(C=C), **final)) for C in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
    ]

    # --- D. group-aware vs random split --------------------------------------------------------
    print("\nD. effect of the validation scheme (final model)")
    leakage = [
        run("group-aware folds (near-copies kept together)", models.final_model()),
        run("random stratified folds (near-copies leak)", models.final_model(), random_folds),
    ]

    # --- report -----------------------------------------------------------------------------------
    def table(rows):
        return markdown_table(pd.DataFrame(rows))

    lines = [
        "# Model comparison",
        "",
        "Generated by `experiments/02_compare_models.py`. Development set only "
        f"({len(dev)} addresses); {CV_FOLDS}-fold cross-validation with near-duplicate addresses kept in the "
        "same fold; mean and standard deviation over folds. `seconds` is wall-clock time for all folds.",
        "",
        "## A. Model families (identical features)",
        "",
        table(families),
        "",
        "## B. What each preprocessing and feature decision is worth (Linear SVM)",
        "",
        table(ablation),
        "",
        "## C. Sensitivity to regularisation strength",
        "",
        table(sensitivity),
        "",
        "## D. Group-aware vs random validation",
        "",
        table(leakage),
        "",
        "The random-split figure is what a careless evaluation would have reported. It is higher only "
        "because near-copies of validation addresses are present in the training folds.",
        "",
    ]
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps({"families": families, "ablation": ablation, "sensitivity": sensitivity, "validation_scheme": leakage}, indent=2),
        encoding="utf-8",
    )
    print(f"\nWrote {REPORTS_DIR / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
