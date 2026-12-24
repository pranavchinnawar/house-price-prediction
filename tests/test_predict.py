"""Tests for the cleaning, encoding, and prediction pipeline.

Run from the project folder with:
    python -m pytest tests
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import NONE_COLS, QUALITY_COLS, clean, encode, fit_stats  # noqa: E402

BUNDLE_PATH = ROOT / "models" / "house_price_model.joblib"
TEMPLATE_PATH = ROOT / "models" / "template_row.csv"
RAW_PATH = ROOT / "data" / "raw" / "train.csv"


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(BUNDLE_PATH)


@pytest.fixture(scope="module")
def template():
    return pd.read_csv(TEMPLATE_PATH, keep_default_na=False, na_values=[""])


def predict_from_inputs(bundle, template, inputs):
    """Same steps as predict_price() in app.py, without importing the Streamlit UI."""
    row = template.copy()
    for col, value in inputs.items():
        row[col] = value
    cleaned = clean(row, bundle["stats"])
    encoded = encode(cleaned, columns=bundle["columns"])
    scaled = bundle["scaler"].transform(encoded)
    return float(bundle["model"].predict(scaled)[0])


def make_row(**overrides):
    """A one-row frame with every column clean() reads, filled with safe defaults."""
    row = {col: "NA" for col in NONE_COLS + QUALITY_COLS}
    row.update({
        "LotFrontage": "65", "MasVnrArea": "196", "MasVnrType": "BrkFace",
        "Electrical": "SBrkr", "Id": 1,
    })
    row.update(overrides)
    return pd.DataFrame({k: [v] for k, v in row.items()})


DEFAULT_INPUTS = {
    "Neighborhood": "NAmes",
    "GrLivArea": 1500,
    "LotArea": 9000,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "HalfBath": 0,
    "OverallQual": 6,
    "OverallCond": 5,
    "YearBuilt": 1990,
    "TotalBsmtSF": 900,
    "GarageCars": 2,
}


# ---------- Cleaning ----------

STATS = {"lot_median": 70.0, "area_median": 100.0, "elec_mode": "SBrkr"}


def test_clean_turns_na_into_none_for_basement_and_garage():
    df = make_row(PoolQC="NA", Alley="NA", BsmtQual="NA", GarageType="NA")
    out = clean(df, STATS)
    assert out.loc[0, "PoolQC"] == 0       # quality column: NA -> None -> 0
    assert out.loc[0, "BsmtQual"] == 0
    assert out.loc[0, "Alley"] == "None"   # text column: NA -> None
    assert out.loc[0, "GarageType"] == "None"


def test_clean_fills_unknown_masonry_type_and_missing_frontage():
    df = make_row(LotFrontage="NA", MasVnrArea="NA", MasVnrType="NA", Electrical="NA")
    out = clean(df, STATS)
    assert out.loc[0, "LotFrontage"] == 70.0
    assert out.loc[0, "MasVnrArea"] == 100.0
    assert out.loc[0, "MasVnrType"] == "Unknown"
    assert out.loc[0, "Electrical"] == "SBrkr"


def test_clean_drops_id_and_target_columns():
    df = make_row(SalePrice=200000, GarageYrBlt="2003", GrLivArea=1500)
    out = clean(df, STATS)
    assert "Id" not in out.columns
    assert "SalePrice" not in out.columns
    assert "GarageYrBlt" not in out.columns
    assert "GrLivArea" in out.columns


def test_clean_does_not_change_the_input_dataframe():
    df = make_row(LotFrontage="NA", Electrical="NA")
    before = df.copy()
    clean(df, STATS)
    pd.testing.assert_frame_equal(df, before)


# ---------- Quality mapping ----------

def test_quality_codes_are_ordered():
    grades = ["Po", "Fa", "TA", "Gd", "Ex"]
    df = pd.concat([make_row(ExterQual=g, Id=i) for i, g in enumerate(grades)], ignore_index=True)
    out = clean(df, STATS)
    assert list(out["ExterQual"]) == [1, 2, 3, 4, 5]


# ---------- Encoding ----------

def test_encode_training_drops_one_baseline_column_per_feature():
    df = pd.DataFrame({"Neighborhood": ["A", "B", "C"], "GrLivArea": [1, 2, 3]})
    out = encode(df)
    dummy_cols = [c for c in out.columns if c.startswith("Neighborhood_")]
    assert len(dummy_cols) == 2


def test_encode_with_columns_aligns_to_training_layout():
    train = pd.DataFrame({"Neighborhood": ["A", "B", "C"], "GrLivArea": [1, 2, 3]})
    train_cols = encode(train).columns.tolist()
    test = pd.DataFrame({"Neighborhood": ["C"], "GrLivArea": [5]})
    aligned = encode(test, columns=train_cols)
    assert aligned.columns.tolist() == train_cols


def test_encode_with_columns_sets_the_right_dummy_to_one():
    """Regression test for the bug where test rows had all dummies at zero."""
    train = pd.DataFrame({"Neighborhood": ["A", "B", "C"], "GrLivArea": [1, 2, 3]})
    train_cols = encode(train).columns.tolist()
    test = pd.DataFrame({"Neighborhood": ["C"], "GrLivArea": [5]})
    aligned = encode(test, columns=train_cols)
    assert aligned.loc[0, "Neighborhood_C"] == 1
    assert aligned.loc[0, "Neighborhood_B"] == 0


# ---------- Fill statistics ----------

def test_fit_stats_ignores_na_for_electrical_mode():
    X = pd.DataFrame({
        "LotFrontage": ["60", "70", "NA"],
        "MasVnrArea": ["0", "100", "NA"],
        "Electrical": ["SBrkr", "SBrkr", "NA"],
    })
    stats = fit_stats(X)
    assert stats["elec_mode"] == "SBrkr"
    assert stats["lot_median"] == 65.0


# ---------- Saved model and prediction ----------

def test_saved_bundle_has_expected_keys(bundle):
    assert set(bundle.keys()) >= {"model", "scaler", "stats", "columns"}


def test_prediction_is_a_plausible_price(bundle, template):
    price = predict_from_inputs(bundle, template, DEFAULT_INPUTS)
    assert 30_000 < price < 1_000_000


def test_better_quality_gives_higher_price(bundle, template):
    low = predict_from_inputs(bundle, template, {**DEFAULT_INPUTS, "OverallQual": 3})
    high = predict_from_inputs(bundle, template, {**DEFAULT_INPUTS, "OverallQual": 9})
    assert high > low


def test_bigger_living_area_gives_higher_price(bundle, template):
    small = predict_from_inputs(bundle, template, {**DEFAULT_INPUTS, "GrLivArea": 1000})
    large = predict_from_inputs(bundle, template, {**DEFAULT_INPUTS, "GrLivArea": 2500})
    assert large > small


def test_prediction_works_for_every_neighborhood(bundle, template):
    neighborhoods = [
        "NAmes", "BrkSide", "Sawyer", "NridgHt", "NoRidge", "StoneBr", "Timber", "Somerst",
        "Veenker", "Crawfor", "ClearCr", "CollgCr", "Blmngtn", "NWAmes", "Gilbert", "SawyerW",
        "Mitchel", "NPkVill", "SWISU", "Blueste", "Edwards", "OldTown", "BrDale", "IDOTRR", "MeadowV",
    ]
    for hood in neighborhoods:
        price = predict_from_inputs(bundle, template, {**DEFAULT_INPUTS, "Neighborhood": hood})
        assert price > 0, hood


@pytest.mark.skipif(not RAW_PATH.exists(), reason="data/raw/train.csv is not in the repo")
def test_training_rows_are_encoded_to_the_saved_layout(bundle):
    raw = pd.read_csv(RAW_PATH, keep_default_na=False, na_values=[""])
    sample = raw.head(5).drop(columns=["SalePrice"])
    encoded = encode(clean(sample, bundle["stats"]), columns=bundle["columns"])
    assert encoded.shape[1] == len(bundle["columns"])
