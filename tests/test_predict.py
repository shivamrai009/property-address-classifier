"""End-to-end tests of the inference contract, run against the shipped model.

Contract: input CSV (id, property_address) -> output CSV (id, categories), every id
preserved, same order, labels restricted to the predefined categories.
"""

import csv
import subprocess
import sys

import pandas as pd
import pytest

from conftest import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT))

import predict  # noqa: E402
from address_classifier.config import LABELS, MODEL_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.is_file(), reason="run `python train.py` first")


def run_predict(tmp_path, rows, header=("id", "property_address"), encoding="utf-8"):
    """Write `rows` to a CSV, run predict.main on it and return the output as strings."""
    input_path, output_path = tmp_path / "in.csv", tmp_path / "out.csv"
    with open(input_path, "w", newline="", encoding=encoding) as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    predict.main(["--input", str(input_path), "--output", str(output_path)])
    return pd.read_csv(output_path, dtype=str, keep_default_na=False)


def test_output_schema_and_obvious_cases(tmp_path):
    rows = [
        ("1", "Flat No. 204, 2nd Floor, B Wing, Sai Apartments, Andheri West, Mumbai 400058"),
        ("2", "Shop No. 12, Ground Floor, City Centre Mall, M G Road, Pune"),
        ("3", "Survey No. 315/18A, Khasra No. 44, Mauza Rampur, Tehsil Sadar, Gorakhpur"),
        ("4", "Plot No. 122, House No. 5-70/12, Alwal, Hyderabad"),
    ]
    out = run_predict(tmp_path, rows)
    assert list(out.columns) == ["id", "categories"]
    assert out["id"].tolist() == ["1", "2", "3", "4"]
    assert out["categories"].tolist() == ["flat", "commercial unit", "landparcel", "houseorplot"]


def test_noisy_unicode_gives_same_answer_as_clean_text(tmp_path):
    clean = "Flat No. 101, 1st Floor, E Wing, Juhu Abhishek Apartments, Versova, Mumbai"
    noisy = (
        "Fla​t Νo. 1０１, １ѕt Flооr, Е Win‍g, Juhu "
        "Abhі‍shek Аpartments,\nVersоvа,  Mumbаi"
    )
    out = run_predict(tmp_path, [("a", clean), ("b", noisy)])
    assert out["categories"].tolist() == ["flat", "flat"]


def test_ids_are_preserved_verbatim(tmp_path):
    # Leading zeros, duplicates, non-numeric and "NA"-like ids must come back untouched.
    ids = ["007", "007", "abc-1", "NA", "1e5", " 12 ", ""]
    out = run_predict(tmp_path, [(i, "Plot No. 5, Gandhi Nagar, Jaipur") for i in ids])
    assert out["id"].tolist() == ids


def test_blank_and_placeholder_addresses_are_handled(tmp_path):
    rows = [("1", ""), ("2", "   "), ("3", "​‌"), ("4", "NA"), ("5", "Shop 4, Main Market, Surat")]
    out = run_predict(tmp_path, rows)
    assert len(out) == 5
    assert out["categories"].tolist()[:3] == ["others", "others", "others"]
    assert set(out["categories"]) <= set(LABELS)


def test_extra_columns_bom_and_quoted_newlines(tmp_path):
    rows = [("x1", "ignored", "Flat 3,\nTower B,\nGreen Residency, Thane"), ("x2", "ignored", "Khasra No. 15, Village Rampur")]
    out = run_predict(tmp_path, rows, header=("id", "extra", "property_address"), encoding="utf-8-sig")
    assert out["id"].tolist() == ["x1", "x2"]
    assert set(out["categories"]) <= set(LABELS)


def test_header_only_file_gives_header_only_output(tmp_path):
    out = run_predict(tmp_path, [])
    assert list(out.columns) == ["id", "categories"] and len(out) == 0


def test_missing_column_is_a_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="must contain columns"):
        run_predict(tmp_path, [("1", "Flat 2")], header=("id", "address"))


def test_command_line_entry_point(tmp_path):
    input_path, output_path = tmp_path / "in.csv", tmp_path / "out.csv"
    input_path.write_text("id,property_address\n1,\"Flat 2, Rose Apartments, Pune\"\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "predict.py"), "--input", str(input_path), "--output", str(output_path)],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert output_path.read_text(encoding="utf-8").splitlines() == ["id,categories", "1,flat"]
