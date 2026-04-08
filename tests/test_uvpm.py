"""
tests/test_uvpm.py
~~~~~~~~~~~~~~~~~~
Unit tests for UVPM pipeline — no network or file I/O required.
Uses synthetic DataFrames that mimic cleaned ABS data.
"""

import numpy as np
import pandas as pd
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.cleaner  import RENAME_MAP
from data.features import build_uvpm_features, UVPM_FEATURES, get_feature_descriptions
from models.base   import EvalMetrics
from models.candidates import (
    LinearRegressionModel, RidgeModel, XGBoostModel, ALL_CANDIDATES
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_df():
    """Minimal cleaned DataFrame mimicking Return termination rows."""
    n = 200
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "assetNumber":                        [f"A{i:04d}" for i in range(n)],
        "vehicleValueAmount":                 rng.uniform(25_000, 80_000, n),
        "vehicleModelYear":                   rng.integers(2018, 2024, n).astype(float),
        "vehicleAge":                         rng.uniform(1, 5, n),
        "vehicleTypeSUV":                     rng.integers(0, 2, n).astype(float),
        "vehicleTypeTruck":                   rng.integers(0, 2, n).astype(float),
        "vehicleTypeEV":                      rng.integers(0, 2, n).astype(float),
        "vehicleTypeVan":                     rng.integers(0, 2, n).astype(float),
        "originalLoanTerm":                   rng.choice([24, 36, 39, 48], n).astype(float),
        "seasoningFrac":                      rng.uniform(0.5, 1.0, n),
        "monthOnBooks":                       rng.uniform(12, 48, n),
        "remainingTermToMaturityNumber":      rng.uniform(0, 6, n),
        "baseResidualAmount":                 rng.uniform(10_000, 40_000, n),
        "baseResidualPct":                    rng.uniform(0.40, 0.65, n),
        "sponsorEncoded":                     rng.integers(0, 5, n).astype(float),
        "avgLiquidationAmount":               rng.uniform(12_000, 55_000, n),
        "zeroBalanceCode":                    np.full(n, 3.0),
        "originatorName":                     rng.choice(["BMW", "Hyundai", "GM"], n),
        "sponsor":                            rng.choice(["bmw", "hyundai", "gm financial"], n),
    })


@pytest.fixture
def X_y(synthetic_df):
    X = build_uvpm_features(synthetic_df)
    y = synthetic_df["avgLiquidationAmount"]
    return X, y


# ── Feature engineering tests ─────────────────────────────────────────────────

def test_build_uvpm_features_returns_correct_cols(synthetic_df):
    X = build_uvpm_features(synthetic_df)
    assert list(X.columns) == UVPM_FEATURES


def test_build_uvpm_features_no_nans(synthetic_df):
    X = build_uvpm_features(synthetic_df)
    assert X.isna().sum().sum() == 0


def test_build_uvpm_features_fills_missing_col(synthetic_df):
    df = synthetic_df.drop(columns=["vehicleAge"])
    X  = build_uvpm_features(df)
    assert "vehicleAge" in X.columns
    assert X["vehicleAge"].isna().sum() == 0


def test_feature_descriptions_covers_all_features():
    desc = get_feature_descriptions()
    for col in UVPM_FEATURES:
        assert col in desc, f"Missing description for: {col}"


# ── EvalMetrics tests ─────────────────────────────────────────────────────────

def test_eval_metrics_str():
    m = EvalMetrics(mae=1000, rmse=1500, mape=0.05, r2=0.92)
    s = str(m)
    assert "MAE" in s and "RMSE" in s and "MAPE" in s and "R²" in s


# ── Model interface tests ─────────────────────────────────────────────────────

@pytest.mark.parametrize("ModelCls", [LinearRegressionModel, RidgeModel])
def test_model_fit_predict(ModelCls, X_y):
    X, y = X_y
    n    = len(X)
    split = int(n * 0.7)
    model = ModelCls()
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])
    preds = model.predict(X.iloc[split:])
    assert len(preds) == n - split
    assert (preds >= 0).all()


def test_model_evaluate_returns_metrics(X_y):
    X, y  = X_y
    model = LinearRegressionModel()
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])
    metrics = model.evaluate(X.iloc[split:], y.iloc[split:])
    assert metrics.mae  > 0
    assert metrics.rmse > 0
    assert metrics.mape > 0
    assert isinstance(metrics.r2, float)


def test_model_save_load(tmp_path, X_y):
    X, y  = X_y
    model = LinearRegressionModel()
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])
    path = str(tmp_path / "test_model.pkl")
    model.save(path)
    loaded = LinearRegressionModel.load(path)
    np.testing.assert_allclose(
        model.predict(X.iloc[split:]),
        loaded.predict(X.iloc[split:]),
    )


# ── UVPM wrapper tests ────────────────────────────────────────────────────────

def test_uvpm_score_panel_adds_columns(synthetic_df, X_y, tmp_path):
    from models.uvpm import UVPM
    X, y  = X_y
    model = LinearRegressionModel()
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])

    path = str(tmp_path / "model.pkl")
    model.save(path)

    sponsor_map = {"bmw": 0, "hyundai": 1, "gm financial": 2}
    uvpm = UVPM.from_champion(path, sponsor_map)
    scored = uvpm.score_panel(synthetic_df)

    assert "spotPrice" in scored.columns
    assert "spotPriceSource" in scored.columns
    assert scored["spotPrice"].notna().all()
    assert scored["spotPriceSource"].isin(["observed", "predicted"]).all()


def test_uvpm_observed_rows_use_liquidation(synthetic_df, X_y, tmp_path):
    """Return rows (zeroBalanceCode==3) must use avgLiquidationAmount as spotPrice."""
    from models.uvpm import UVPM
    X, y  = X_y
    model = LinearRegressionModel()
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])
    path = str(tmp_path / "model.pkl")
    model.save(path)
    uvpm   = UVPM.from_champion(path, {"bmw": 0, "hyundai": 1, "gm financial": 2})
    scored = uvpm.score_panel(synthetic_df)

    observed = scored[scored["spotPriceSource"] == "observed"]
    np.testing.assert_allclose(
        observed["spotPrice"].values,
        observed["avgLiquidationAmount"].values,
    )


def test_uvpm_save_load_roundtrip(synthetic_df, X_y, tmp_path):
    from models.uvpm import UVPM
    X, y  = X_y
    model = LinearRegressionModel()
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split],
              X.iloc[split:], y.iloc[split:])
    model_path = str(tmp_path / "model.pkl")
    model.save(model_path)

    sponsor_map = {"bmw": 0, "hyundai": 1}
    uvpm = UVPM.from_champion(model_path, sponsor_map)
    uvpm_path = str(tmp_path / "uvpm.pkl")
    uvpm.save(uvpm_path)

    loaded = UVPM.load(uvpm_path)
    np.testing.assert_allclose(
        uvpm.predict_spot(synthetic_df),
        loaded.predict_spot(synthetic_df),
    )
