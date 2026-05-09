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

from data.features import build_uvpm_features, derive_features, UVPM_FEATURES, get_feature_descriptions
from models.base   import EvalMetrics
from models.candidates import (
    LinearRegressionModel, RidgeModel, XGBoostModel, ALL_CANDIDATES
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_df():
    """
    Minimal master_dataset-style DataFrame mimicking returned accounts.
    Includes the raw source fields so derive_features() can compute
    vehicleAge, seasoningFrac, etc. during scoring.
    """
    n = 200
    rng = np.random.default_rng(42)
    base_date = pd.Timestamp("2022-06-01")
    return pd.DataFrame({
        "cik":                                ["0001234567"] * n,
        "assetNumber":                        [f"A{i:04d}" for i in range(n)],
        "vehicleManufacturerName":            rng.choice(["BMW", "Hyundai", "GM"], n),
        "vehicleModelName":                   rng.choice(["X5", "Tucson", "Equinox"], n),
        "vehicleValueAmount":                 rng.uniform(25_000, 80_000, n),
        "vehicleModelYear":                   rng.integers(2018, 2024, n).astype(float),
        "vehicleTypeCode":                    rng.choice(["1", "2", "3", "4", "5"], n),
        "originalLoanTerm":                   rng.choice([24, 36, 39, 48], n).astype(float),
        "baseResidualAmount":                 rng.uniform(10_000, 40_000, n),
        "remainingTermToMaturityNumber":      rng.uniform(0, 6, n),
        "reportingPeriodBeginningDate":       [base_date + pd.DateOffset(months=i % 36) for i in range(n)],
        "originationDate":                    [base_date - pd.DateOffset(months=24 + i % 12) for i in range(n)],
        "totalLiquidationProceeds":               rng.uniform(12_000, 55_000, n),
        "zeroBalanceCode":                    np.full(n, 3.0),
        "status":                             ["returned"] * n,
        "originatorName":                     rng.choice(["BMW Financial Services", "Hyundai Motor Finance", "GM Financial"], n),
    })


@pytest.fixture
def X_y(synthetic_df):
    df = derive_features(synthetic_df)
    df["sponsorEncoded"] = df["originatorName"].str.strip().str.lower().map(
        {"bmw financial services": 0, "hyundai motor finance": 1, "gm financial": 2}
    ).fillna(-1).astype(int)
    X = build_uvpm_features(df)
    y = synthetic_df["totalLiquidationProceeds"]
    return X, y


# ── Feature engineering tests ─────────────────────────────────────────────────

def test_build_uvpm_features_returns_correct_cols(synthetic_df):
    X = build_uvpm_features(synthetic_df)
    assert list(X.columns) == UVPM_FEATURES


def test_build_uvpm_features_no_nans(synthetic_df):
    X = build_uvpm_features(synthetic_df)
    assert X.isna().sum().sum() == 0


def test_derive_features_computes_vehicle_age(synthetic_df):
    df = derive_features(synthetic_df)
    assert "vehicleAge" in df.columns
    assert df["vehicleAge"].notna().all()
    assert (df["vehicleAge"] >= 0).all()


def test_derive_features_computes_seasoning(synthetic_df):
    df = derive_features(synthetic_df)
    assert "seasoningFrac" in df.columns
    assert "monthOnBooks" in df.columns
    assert df["seasoningFrac"].notna().all()


def test_build_uvpm_features_fills_missing_col(synthetic_df):
    df = derive_features(synthetic_df)
    df = df.drop(columns=["vehicleAge"])
    df["sponsorEncoded"] = 0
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
    """Return rows (zeroBalanceCode==3) must use totalLiquidationProceeds as spotPrice."""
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
        observed["totalLiquidationProceeds"].values,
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


# ── GAMLayer tests ────────────────────────────────────────────────────────────

def test_gam_layer_fit_predict(X_y):
    from models.gam_layer import GAMLayer
    X, y  = X_y
    split = int(len(X) * 0.7)
    gam   = GAMLayer(lam=10.0, max_samples=None)
    gam.fit(X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:])
    preds = gam.predict(X.iloc[split:])
    assert preds.shape == (len(X) - split,)
    assert (preds >= 0).all()


def test_gam_layer_predict_with_meta(X_y):
    from models.gam_layer import GAMLayer
    X, y  = X_y
    split = int(len(X) * 0.7)
    gam   = GAMLayer(lam=10.0, max_samples=None)
    gam.fit(X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:])
    meta  = gam.predict_with_meta(X.iloc[split:])
    expected_cols = [
        "gam_predicted_price", "gam_confidence_lower", "gam_confidence_upper",
        "gam_confidence_width", "gam_age_effect", "gam_seasoning_effect",
    ]
    for col in expected_cols:
        assert col in meta.columns, f"Missing column: {col}"
    assert len(meta) == len(X) - split
    # CI width should be positive
    assert (meta["gam_confidence_width"] > 0).all()


def test_gam_layer_save_load(tmp_path, X_y):
    from models.gam_layer import GAMLayer
    X, y  = X_y
    split = int(len(X) * 0.8)
    gam   = GAMLayer(lam=10.0, max_samples=None)
    gam.fit(X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:])
    path  = str(tmp_path / "gam.pkl")
    gam.save(path)
    loaded = GAMLayer.load(path)
    np.testing.assert_allclose(
        gam.predict(X.iloc[split:]),
        loaded.predict(X.iloc[split:]),
    )


# ── GAMXGBStack tests ─────────────────────────────────────────────────────────

def test_gam_xgb_stack_fit_predict(X_y):
    from models.gam_xgb_stack import GAMXGBStack
    X, y  = X_y
    split = int(len(X) * 0.7)
    stack = GAMXGBStack(gam_lam=10.0, gam_max_samples=None, n_oof_folds=2)
    stack.fit(X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:])
    preds = stack.predict(X.iloc[split:])
    assert preds.shape == (len(X) - split,)
    assert (preds >= 0).all()


def test_gam_xgb_stack_save_load(tmp_path, X_y):
    from models.gam_xgb_stack import GAMXGBStack
    X, y  = X_y
    split = int(len(X) * 0.8)
    stack = GAMXGBStack(gam_lam=10.0, gam_max_samples=None, n_oof_folds=2)
    stack.fit(X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:])
    path  = str(tmp_path / "stack.pkl")
    stack.save(path)
    loaded = GAMXGBStack.load(path)
    np.testing.assert_allclose(
        stack.predict(X.iloc[split:]),
        loaded.predict(X.iloc[split:]),
    )


# ── Backtest framework tests ──────────────────────────────────────────────────

def test_backtest_random_cv(synthetic_df, X_y):
    from training.backtest import run_random_cv
    from models.candidates import LinearRegressionModel
    X, y = X_y
    rows = run_random_cv(
        synthetic_df, X, y,
        model_factory=LinearRegressionModel,
        model_name="Linear",
        n_folds=2,
    )
    assert len(rows) == 2
    for row in rows:
        assert row["mae"] > 0
        assert row["model"] == "Linear"
        assert row["cv_type"] == "random_cv"


def test_backtest_walkforward_no_date(synthetic_df, X_y):
    """Walk-forward falls back gracefully when no date column is present."""
    from training.backtest import run_walkforward_cv
    from models.candidates import LinearRegressionModel
    X, y = X_y
    df_no_date = synthetic_df.drop(
        columns=["reportingPeriodBeginningDate"], errors="ignore"
    )
    rows = run_walkforward_cv(
        df_no_date, X, y,
        model_factory=LinearRegressionModel,
        model_name="Linear",
        n_folds=2,
    )
    assert len(rows) >= 1


def test_run_backtest_returns_dataframe(synthetic_df, X_y):
    from training.backtest import run_backtest
    from models.candidates import LinearRegressionModel
    X, y = X_y
    result = run_backtest(
        synthetic_df, X, y,
        model_factories={"Linear": LinearRegressionModel},
        n_wf_folds=2,
        n_cv_folds=2,
    )
    assert isinstance(result, pd.DataFrame)
    assert "mae" in result.columns
    assert set(result["model"].unique()) == {"Linear"}
