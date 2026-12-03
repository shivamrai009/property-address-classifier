"""Project-wide constants: labels, column names, paths and the random seed."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "train_dataset.xlsx"
MODEL_DIR = PROJECT_ROOT / "best_model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Column names fixed by the assignment.
ID_COL = "id"
TEXT_COL = "property_address"
LABEL_COL = "categories"

# The five predefined categories, in the order used for every report and matrix.
LABELS = ["flat", "houseorplot", "landparcel", "commercial unit", "others"]

# One seed for the hold-out split, the CV folds and every stochastic model.
SEED = 42
# Number of cross-validation folds. The hold-out set is one such group-aware fold,
# i.e. 1 / CV_FOLDS = 20% of the data (see data.split_dev_holdout).
CV_FOLDS = 5
