"""Metrics, plots and small markdown helpers shared by the experiment scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files; never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import LABELS


def summary_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy plus macro-averaged precision, recall and F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def report_text(y_true, y_pred) -> str:
    """sklearn's per-class classification report, in the project's label order."""
    return classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0)


def confusion_frame(y_true, y_pred) -> pd.DataFrame:
    """Confusion matrix as a labelled frame (rows = true label, columns = predicted)."""
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return pd.DataFrame(matrix, index=LABELS, columns=LABELS).rename_axis(
        index="true", columns="predicted"
    )


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> None:
    """Save a confusion-matrix heatmap: counts in the cells, colour = row share (recall)."""
    counts = confusion_frame(y_true, y_pred).to_numpy()
    shares = counts / counts.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for row in range(len(LABELS)):
        for col in range(len(LABELS)):
            ax.text(
                col,
                row,
                f"{counts[row, col]}\n{shares[row, col]:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if shares[row, col] > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="Share of true class")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no extra dependency)."""
    frame = frame.reset_index() if frame.index.name or isinstance(frame.index, pd.MultiIndex) else frame

    def cell(value) -> str:
        if isinstance(value, (float, np.floating)):
            return float_format.format(value)
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])
