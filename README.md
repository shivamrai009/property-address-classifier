# Property Address Classifier

Classifies raw, noisy property-address strings into one of five categories:
`flat`, `houseorplot`, `landparcel`, `commercial unit`, `others`.

**Final model:** Unicode normalisation, then TF-IDF features over several views of the text plus
keyword flags, then a linear SVM. It is a ~16 MB scikit-learn pipeline that classifies the whole
10,000-row training file in about 13 seconds on a laptop CPU.

| Evaluation (addresses never seen in training, near-copies excluded) | Macro F1 | Accuracy | Macro precision | Macro recall |
| --- | --- | --- | --- | --- |
| Hold-out set, 2,026 addresses | **0.837** | **0.867** | 0.843 | 0.832 |
| 5-fold group-aware cross-validation, 8,006 addresses | 0.812 ± 0.024 | 0.842 | | |

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Predict (the I/O contract): CSV with id, property_address  ->  CSV with id, categories
python predict.py --input unseen_addresses.csv --output predictions.csv
```

`best_model/model.joblib` is committed, so prediction works straight after the install.
The model is a complete pipeline: raw, noisy text goes in; no separate cleaning step is needed.
`predict.py` keeps every input row and `id` in the original order, including duplicate,
blank or non-numeric ids. It ignores extra columns, tolerates a byte-order mark and quoted
newlines, and labels an empty address `others`.

To reproduce everything else:

```bash
python train.py                               # hold-out report + refit on all data -> best_model/
pip install -r requirements-dev.txt           # only for the steps below
python experiments/01_inspect_data.py         # -> reports/data_audit.md
python experiments/02_compare_models.py       # -> reports/model_comparison.md   (~25 min)
python experiments/03_transformer.py          # -> reports/transformer.md        (~75 min on CPU)
python experiments/04_error_analysis.py       # -> reports/error_analysis.md
python -m pytest                              # 35 tests: normaliser + predict.py contract
```

Every number in this README is copied from a generated file in `reports/`. All randomness uses
seed 42.

## Approach

### 1. Inspect the data before modelling it ([reports/data_audit.md](reports/data_audit.md), [notebook](notebooks/01_data_inspection.ipynb))

The file looks like ordinary English text when opened in a spreadsheet. A character census
shows otherwise: **10,028 of 10,032 rows contain characters that are not printable ASCII.**

| Irregularity | Rows affected | Example |
| --- | --- | --- |
| Cyrillic/Greek letters that look identical to Latin (homoglyphs) | 99.9% | `Flаt` (Cyrillic `а`) |
| Zero-width characters inside words | 97.6% | `Fla​t` |
| Fullwidth digits | 93.1% | `１０４` for `104` |
| Embedded newlines | 14.2% | |
| Curly quotes and dashes; U+FFFD (bytes already lost upstream) | 1.1%, 0.5% | |
| Spaces randomly inserted into and deleted between words | most rows | `hy derabad`, `flatno` |

Three more findings shaped the evaluation:

- **Near-duplicates.** About half the rows have a near-copy elsewhere in the file: the same
  address with different injected noise and often a different flat or house number. The
  10,032 rows collapse into 6,705 groups.
- **Label noise.** 184 addresses appear with two different labels, mostly
  `houseorplot`/`landparcel`.
- **Placeholders.** Null-filled source fields show up as tokens such as `na`, `nana`, `nanana`.

### 2. Preprocessing ([normalize.py](src/address_classifier/normalize.py), [confusables.py](src/address_classifier/confusables.py))

1. **NFKD normalisation.** Turns fullwidth and other compatibility forms into ASCII, and splits
   accents off their base letters.
2. **Remove by Unicode category.** Deletes every invisible format character. This is a
   category rule, not a list of the three characters seen, so unseen invisibles in the test set
   are also removed. Control characters and exotic spaces become plain spaces.
3. **Homoglyph table.** Maps 71 Cyrillic, Greek and other look-alike letters to Latin, including
   many that never occur in the training file. The mapping is visual on purpose: transliteration
   libraries turn Cyrillic `р` into `r`, but here it stands for `p`.
4. **Final tidy-up.** Lower-cases and collapses whitespace.

Result: **zero non-ASCII characters remain** in the cleaned dataset. The damaged spacing cannot be
reversed reliably, so it is handled in the features instead.

The normaliser runs *inside* the model pipeline (as the vectorisers' `preprocessor`), so training
and inference cannot drift apart.

### 3. Features ([features.py](src/address_classifier/features.py))

| Block | What it captures | Why |
| --- | --- | --- |
| Word 1–2-grams | `flat no`, `survey no` | precise when spacing is intact |
| Character 2–5-grams (within words) | sub-word fragments | robust to typos and partially to spacing damage |
| Compact-view character 3–6-grams | n-grams over the text with all separators removed (`flatno204sai...`) | completely immune to where the spaces fell |
| Prefix character 2–5-grams | the first 25 compact characters | addresses usually *start* with the unit type (`flat no`, `shop no`, `sy no`), and this signal gets diluted in long addresses |
| Keyword flags | 0/1 for 4 property-type vocabularies and 78 domain terms | presence features that do not shrink with address length |

### 4. Validation protocol

- **Group-aware splitting.** Near-duplicates are grouped by character-trigram cosine similarity
  ≥ 0.7 on a digit-masked skeleton. Every split keeps a group on one side, so the model is always
  scored on genuinely unseen addresses. A random split over-estimates quality: macro F1 **0.880**
  against **0.812** for the same model (table D in the comparison report).
- **Fixed hold-out.** A stratified, group-aware 20% hold-out is set aside and used only for the
  final report.
- **Model selection.** All choices are made by 5-fold StratifiedGroupKFold cross-validation on the
  remaining 80%.
- **Metric.** Classes are imbalanced (34.5% `flat` down to 10.6% `landparcel`), so **macro F1** is
  the selection metric. Linear models use `class_weight="balanced"`.

### 5. Models compared ([reports/model_comparison.md](reports/model_comparison.md), [reports/transformer.md](reports/transformer.md))

Same features, group-aware 5-fold CV on the development set:

| Model | Macro F1 | Accuracy | Time for 5 folds |
| --- | --- | --- | --- |
| Keyword rules, no learning (baseline) | 0.647 | 0.722 | 2 s |
| Complement Naive Bayes | 0.687 | 0.761 | 15 s |
| SGD, modified Huber loss | 0.799 | 0.829 | 21 s |
| Logistic Regression | 0.811 | 0.840 | 133 s |
| LightGBM, gradient-boosted trees | 0.808 | 0.842 | 1242 s |
| **Linear SVM (selected)** | **0.812** | **0.842** | 23 s |

DistilBERT, fine-tuned on CPU, was compared against the selected pipeline on one identical
group-aware train/validation split:

| Model | Macro F1 | Accuracy |
| --- | --- | --- |
| DistilBERT (`distilbert-base-uncased`, best of 4 epochs) | 0.837 | 0.862 |
| Selected TF-IDF + linear SVM | **0.841** | 0.860 |

What each preprocessing and feature decision is worth (Linear SVM, macro F1):

| Configuration | Macro F1 |
| --- | --- |
| word n-grams, **no Unicode cleaning** | 0.704 |
| word n-grams, cleaned | 0.755 (+0.051) |
| word + char n-grams, **no Unicode cleaning** | 0.746 |
| word + char, cleaned | 0.779 (+0.033) |
| + compact view | 0.776 |
| + keyword flags | 0.804 (+0.028) |
| + prefix view (final) | **0.812** (+0.008) |

**Why the linear SVM:**

- **Top score.** It ties for the best CV macro F1 among the classical models.
- **Speed.** It is about 6× faster to train than logistic regression and about 50× faster than LightGBM,
  and the spread across folds (±0.024) is larger than any of those gaps.
- **Simple to ship.** It is a single small pipeline with no deep-learning dependency.

**Why not the transformer:**

- **Accuracy.** On the identical split it does not beat the SVM (0.837 vs 0.841).
- **Cost.** It needs ~75 minutes of CPU training against seconds, a ~250 MB model and PyTorch at
  inference time.
- **Selection rule.** The rule set in advance was to ship a neural model only if it won by more
  than one F1 point.

**Hyperparameters:**

- **Regularisation.** C was swept from 0.05 to 2. Every value from 0.05 to 0.5 lands within 0.005
  of the others, which is a fifth of the fold-to-fold spread. C=0.25 was kept, so every report
  describes exactly the shipped model; C=0.1 scored 0.003 higher, which is noise.
- **Digit masking.** Masking digits in the compact view (+0.0015) is noise in the same way.

#### Neural network: training behaviour

![DistilBERT training curves](reports/figures/transformer_curves.png)

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy | Validation macro F1 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.798 | 0.695 | 0.517 | 0.830 | 0.796 |
| 2 | 0.350 | 0.883 | **0.466** | 0.854 | 0.826 |
| 3 | 0.222 | 0.933 | 0.504 | 0.854 | 0.829 |
| 4 | 0.145 | 0.954 | 0.514 | 0.862 | 0.837 |

**Overfitting from epoch 2 onward.** Validation loss reaches its minimum at epoch 2 and then
rises, while training loss keeps falling and the train/validation accuracy gap widens to about
9 points. The model is becoming over-confident on the examples it gets wrong. Validation
accuracy and F1 still creep up slightly, because ranking improves even as calibration worsens.

**Why it stalls.** About 3.7% of rows carry contradictory labels, and the model memorises them
rather than learning anything general. More epochs would not help. Stronger regularisation,
label smoothing, or stopping on validation loss would give a better-calibrated model, but the
experiment gave no sign that any of these would close the gap to a decisive win.

**The SVM shows the same gap.** It fits its training data almost perfectly (macro F1 0.987)
against 0.837 on the hold-out. Stronger regularisation lowers the training fit but not the
hold-out error (C=0.05 scores *lower* in CV). So the gap is irreducible noise plus genuinely
ambiguous addresses, not variance that tuning can remove.

### 6. Results on the hold-out set ([reports/error_analysis.md](reports/error_analysis.md))

```
                 precision    recall  f1-score   support

           flat     0.9125    0.9151    0.9138       695
    houseorplot     0.8726    0.9094    0.8906       640
     landparcel     0.7952    0.7952    0.7952       166
commercial unit     0.9317    0.8498    0.8889       273
         others     0.7045    0.6905    0.6974       252

       accuracy                         0.8667      2026
      macro avg     0.8433    0.8320    0.8372      2026
```

![Hold-out confusion matrix](reports/figures/confusion_matrix_holdout.png)

### 7. Error analysis

These results come from out-of-fold predictions on the development set: 8,006 addresses and
1,262 errors.

- **`others` is the hardest class (recall 0.68).** It is a catch-all with no vocabulary of its
  own: village or locality descriptions, `property no ...`, bare door numbers. Its errors spread
  across all four other classes. The largest single confusion is `others` predicted as
  `houseorplot` (11% of all errors).
- **`landparcel` vs `houseorplot` is confused in both directions** (17% of errors). Addresses
  built from revenue-record identifiers (`khasra no`, `survey no`, `khewat`, `mauza`) are
  labelled either way in the data, sometimes for the *same* address.
- **Label noise is a measurable share.** In 9.9% of the errors, the predicted label is exactly the
  label that another copy of the same address carries in the dataset. These are not model
  mistakes in any meaningful sense.
- **Missing type vocabulary is the strongest predictor of failure.**
  - No property-type keyword at all: accuracy **0.68**.
  - Keywords of one type: **0.85**.
  - Keywords of several types: **0.88**.
- **Unicode noise no longer matters.** Accuracy on the noisiest quarter of rows (0.837) is close
  to the least noisy quarter (0.859), so the normaliser neutralised the injected characters.
- **Confidence is useful.** The 20% of predictions with the largest decision margin are 99.5%
  correct; the lowest 20% are 52% correct. A production system could route low-margin cases to
  manual review.

**Potential improvements:**

- **Fix the labels.** Resolve or relabel the 184 conflicting addresses and agree a written
  definition of `others` vs `houseorplot` vs `landparcel`. This is the largest available gain,
  and it is in the data, not the model.
- **Add a reject option.** Route low-margin predictions to manual review.
- **Calibrate.** Add calibrated probabilities (for example, `CalibratedClassifierCV`) so the
  review threshold means something.
- **Ensemble.** Try averaging the SVM and DistilBERT. Their scores are close and they see the text
  very differently (n-gram counts vs contextual sub-words), so their errors may only partly
  overlap. This is untested, and it brings back the heavier runtime.
- **Better segmentation.** Learn word segmentation (for example, a character-level language
  model) to repair spacing instead of working around it.

## Assumptions

- **Script.** Addresses are Latin-script, mostly Indian. Genuine Cyrillic or Greek text would be
  garbled by the homoglyph mapping. That is acceptable here, since no such text exists in the data.
- **Distribution.** The hidden test set follows the same distribution and noise process as the
  training file, possibly with other invisible or look-alike characters, which the
  category-based rules and the extended homoglyph table are designed to absorb.
- **Labels.** Labels are taken as given. Conflicting duplicates were *kept* in training rather than
  dropped, because deciding which annotator was right is not possible from the data.
- **Missing rows.** The two completely empty rows at the end of the spreadsheet are ignored.
- **Empty addresses.** An empty or whitespace-only address at prediction time is labelled `others`,
  the catch-all, since it carries no evidence.

## Project layout

```
predict.py                     inference entry point (I/O contract)
train.py                       hold-out check + final fit -> best_model/
best_model/                    model.joblib (full pipeline), metadata.json
src/address_classifier/
  config.py                    labels, paths, seed
  normalize.py, confusables.py text cleaning
  features.py                  feature blocks
  models.py                    candidate models + the selected pipeline
  data.py                      loading, near-duplicate grouping, splits
  evaluate.py                  metrics, confusion-matrix plot, report helpers
experiments/01-04_*.py         data audit, model comparison, transformer, error analysis
notebooks/                     executed data-inspection notebook
reports/                       generated reports, figures and run logs
tests/                         normaliser and predict.py contract tests
data/train_dataset.xlsx        provided training data
```

Environment notes:

- **Versions.** Tested with Python 3.12 on Windows 11, CPU only. Versions are pinned because the
  model is a pickled scikit-learn 1.5.2 pipeline.
- **Python command.** On Linux or macOS use `python3` in place of `python` if that is how
  Python 3 is invoked.

---

Author: **Shivam Rai**
