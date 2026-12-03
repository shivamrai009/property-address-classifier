"""Step 3 - fine-tune a small transformer (DistilBERT) as the neural candidate.

Question answered: does a pretrained language model beat the TF-IDF + linear model
on addresses it has not seen, by enough to justify a ~250 MB model and a PyTorch
dependency at inference time?

Protocol (same data discipline as the classical models):
  * the hold-out set is not touched;
  * the development set is split once, group-aware, into train (~80%) / validation;
  * the selected classical pipeline is fitted on the same train part and scored on
    the same validation part, so the two numbers are directly comparable.

Outputs: reports/transformer.md, reports/transformer_history.json,
         reports/figures/transformer_curves.png

Run:  python experiments/03_transformer.py        (CPU: roughly an hour)
Needs the extra packages in requirements-nn.txt.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from address_classifier import models
from address_classifier.config import CV_FOLDS, FIGURES_DIR, LABEL_COL, LABELS, REPORTS_DIR, SEED, TEXT_COL
from address_classifier.data import GROUP_COL, add_duplicate_groups, load_training_data, split_dev_holdout
from address_classifier.evaluate import markdown_table, report_text, summary_metrics
from address_classifier.normalize import clean_text

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=128, help="tokens; longer addresses are truncated")
    parser.add_argument("--patience", type=int, default=2, help="stop after this many epochs without a better validation macro F1")
    parser.add_argument("--limit", type=int, default=None, help="use only this many training/validation rows (quick smoke test)")
    return parser.parse_args()


def batches(texts: list[str], labels: np.ndarray, batch_size: int, order: np.ndarray):
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        yield [texts[i] for i in idx], torch.as_tensor(labels[idx])


@torch.no_grad()
def evaluate(model, tokenizer, texts, labels, args) -> tuple[float, np.ndarray]:
    """Mean cross-entropy loss and predicted class ids over a dataset."""
    model.eval()
    total_loss, predictions = 0.0, []
    # Sorting by length keeps padding (and therefore CPU time) to a minimum.
    order = np.argsort([len(t) for t in texts])
    for batch_texts, batch_labels in batches(texts, labels, args.batch_size * 4, order):
        encoded = tokenizer(batch_texts, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
        output = model(**encoded, labels=batch_labels)
        total_loss += output.loss.item() * len(batch_texts)
        predictions.append(output.logits.argmax(dim=-1).numpy())
    restored = np.empty(len(texts), dtype=int)
    restored[order] = np.concatenate(predictions)
    return total_loss / len(texts), restored


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    dev, _holdout = split_dev_holdout(add_duplicate_groups(load_training_data()))
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(splitter.split(dev[TEXT_COL], dev[LABEL_COL], dev[GROUP_COL]))
    train, val = dev.iloc[train_idx], dev.iloc[val_idx]
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)
    print(f"train={len(train)}  validation={len(val)}  (hold-out untouched)", flush=True)

    # The transformer gets the same Unicode cleaning as the classical models. Without
    # it the word-piece tokenizer would shatter every homoglyph-carrying word.
    train_texts = [clean_text(t) for t in train[TEXT_COL]]
    val_texts = [clean_text(t) for t in val[TEXT_COL]]
    train_labels = train[LABEL_COL].map(LABEL_TO_ID).to_numpy()
    val_labels = val[LABEL_COL].map(LABEL_TO_ID).to_numpy()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(train_texts) / args.batch_size))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs
    )

    truncated = float(np.mean([len(tokenizer(t)["input_ids"]) > args.max_length for t in val_texts]))
    history, best_f1, best_predictions, epochs_without_gain = [], -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, running_loss, correct = time.time(), 0.0, 0
        order = rng.permutation(len(train_texts))
        for step, (batch_texts, batch_labels) in enumerate(batches(train_texts, train_labels, args.batch_size, order), 1):
            encoded = tokenizer(batch_texts, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
            output = model(**encoded, labels=batch_labels)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_loss += output.loss.item() * len(batch_texts)
            correct += int((output.logits.argmax(dim=-1) == batch_labels).sum())
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {running_loss / (step * args.batch_size):.4f}", flush=True)

        val_loss, val_pred = evaluate(model, tokenizer, val_texts, val_labels, args)
        val_metrics = summary_metrics(val[LABEL_COL], [LABELS[i] for i in val_pred])
        history.append(
            {
                "epoch": epoch,
                # Training loss/accuracy are running averages over the epoch (dropout on).
                "train_loss": running_loss / len(train_texts),
                "train_accuracy": correct / len(train_texts),
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "minutes": (time.time() - started) / 60,
            }
        )
        print(json.dumps(history[-1]), flush=True)

        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_predictions, epochs_without_gain = val_metrics["macro_f1"], val_pred, 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= args.patience:
                print(f"Early stopping after epoch {epoch}.", flush=True)
                break

    # --- classical reference on exactly the same split -------------------------------
    classical = models.final_model().fit(train[TEXT_COL], train[LABEL_COL])
    classical_metrics = summary_metrics(val[LABEL_COL], classical.predict(val[TEXT_COL]))
    best_epoch = max(history, key=lambda h: h["val_macro_f1"])
    transformer_pred = [LABELS[i] for i in best_predictions]
    transformer_metrics = summary_metrics(val[LABEL_COL], transformer_pred)

    # --- curves ------------------------------------------------------------------------
    frame = pd.DataFrame(history)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(frame["epoch"], frame["train_loss"], marker="o", label="training loss")
    ax_loss.plot(frame["epoch"], frame["val_loss"], marker="o", label="validation loss")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax_acc.plot(frame["epoch"], frame["train_accuracy"], marker="o", label="training accuracy")
    ax_acc.plot(frame["epoch"], frame["val_accuracy"], marker="o", label="validation accuracy")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    for ax in (ax_loss, ax_acc):
        ax.set_xticks(frame["epoch"])
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"{args.model_name} fine-tuning")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "transformer_curves.png", dpi=150)
    plt.close(fig)

    # --- report ------------------------------------------------------------------------
    comparison = pd.DataFrame(
        [
            {"model": f"{args.model_name} (best epoch {best_epoch['epoch']})", **transformer_metrics},
            {"model": "selected classical pipeline (TF-IDF + linear)", **classical_metrics},
        ]
    )
    lines = [
        "# Transformer experiment",
        "",
        f"Generated by `experiments/03_transformer.py`. Model: `{args.model_name}`, "
        f"max {args.max_length} tokens ({truncated:.1%} of validation addresses truncated), "
        f"batch {args.batch_size}, AdamW lr {args.learning_rate}, linear warm-up/decay, "
        f"up to {args.epochs} epochs with early stopping (patience {args.patience}) on validation macro F1. CPU only.",
        "",
        f"Split: {len(train)} training / {len(val)} validation addresses, group-aware (no address has a "
        "near-copy on the other side). The hold-out set was not used.",
        "",
        "## Training history",
        "",
        markdown_table(frame),
        "",
        "![training curves](figures/transformer_curves.png)",
        "",
        "## Same-split comparison with the classical model",
        "",
        markdown_table(comparison),
        "",
        "## Per-class report (transformer, best epoch, validation split)",
        "",
        "```",
        report_text(val[LABEL_COL], transformer_pred),
        "```",
        "",
    ]
    (REPORTS_DIR / "transformer.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORTS_DIR / "transformer_history.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "history": history,
                "transformer": transformer_metrics,
                "classical_same_split": classical_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {REPORTS_DIR / 'transformer.md'}")


if __name__ == "__main__":
    main()
