"""Candidate classifiers. Every candidate is an sklearn estimator that takes raw
address strings in `fit`/`predict`, so they are interchangeable in the experiments."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import SEED
from .features import build_features, keyword_hits


class KeywordRuleBaseline(BaseEstimator, ClassifierMixin):
    """Hand-written rules: the first property type whose vocabulary appears wins.

    This is the 'no machine learning' reference point. The priority order puts the
    most specific vocabularies first: "shop" or "flat" is decisive even when the
    address also mentions a plot or survey number, whereas the reverse is not true.
    """

    PRIORITY = ("commercial unit", "flat", "houseorplot", "landparcel")
    FALLBACK = "others"

    def fit(self, X, y=None):
        self.classes_ = np.asarray(sorted(set(y))) if y is not None else None
        return self

    def predict(self, X):
        predictions = []
        for raw in X:
            hits = keyword_hits(raw)
            predictions.append(next((label for label in self.PRIORITY if hits[label]), self.FALLBACK))
        return np.asarray(predictions)


def make_pipeline(classifier, **feature_options) -> Pipeline:
    """features (see features.build_features) -> classifier."""
    return Pipeline([("features", build_features(**feature_options)), ("classifier", classifier)])


# ---- the selected model ---------------------------------------------------------------
# Chosen in experiments/02_compare_models.py (see reports/model_comparison.md):
# every feature block switched on, digits left unmasked, linear SVM.
FINAL_FEATURES = dict(word=True, char=True, compact=True, prefix=True, keywords=True, mask_digits=False)
FINAL_MODEL_DESCRIPTION = (
    "Unicode normalisation -> TF-IDF (word 1-2-grams, char 2-5-grams, compact-view char 3-6-grams, "
    "prefix char 2-5-grams) + keyword flags -> Linear SVM (C=0.25, balanced class weights)"
)


def final_model() -> Pipeline:
    """The pipeline that train.py fits and predict.py serves."""
    return make_pipeline(linear_svm(), **FINAL_FEATURES)


def logistic_regression(C: float = 20.0) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED)


def linear_svm(C: float = 0.25) -> LinearSVC:
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)


def complement_nb(alpha: float = 0.1) -> ComplementNB:
    return ComplementNB(alpha=alpha)


def sgd_modified_huber(alpha: float = 1e-5) -> SGDClassifier:
    return SGDClassifier(
        loss="modified_huber", alpha=alpha, class_weight="balanced", max_iter=1000, tol=1e-4, random_state=SEED
    )


def lightgbm_classifier():
    """Gradient-boosted trees over the same sparse features (imported lazily)."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.08,
        num_leaves=31,
        colsample_bytree=0.3,
        subsample=0.8,
        subsample_freq=1,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
