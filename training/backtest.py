"""
training/backtest.py
~~~~~~~~~~~~~~~~~~~~
Time-aware cross-validation and backtesting framework for UVPM models.

Two CV strategies
-----------------
1. Walk-forward expanding window (temporal)
     Uses reportingPeriodBeginningDate (or latestReportingDate) as the
     time axis.  Training window expands; test window is the next N months
     of returned accounts.

2. Standard K-fold random cross-validation (baseline comparison).

Usage
-----
    from training.backtest import run_backtest
    from models.candidates import XGBoostModel
    from models.gam_layer import GAMLayer
    from models.gam_xgb_stack import GAMXGBStack

    results_df = run_backtest(
        df_clean, X, y,
        model_factories={
            "XGBoost":     XGBoostModel,
            "GAM":         GAMLayer,
            "GAM+XGBoost": GAMXGBStack,
        },
    )
"""

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from config import RANDOM_STATE
from models.base import BaseVehiclePriceModel

log = logging.getLogger(__name__)

# vehicleAge bucket edges (years) for segmented MAE reporting
_AGE_BINS   = [0, 1, 2, 3, 4, 5, np.inf]
_AGE_LABELS = ["0-1yr", "1-2yr", "2-3yr", "3-4yr", "4-5yr", "5+yr"]


# ── Metric helpers ────────────────────────────────────────────────────────────

def _compute_segmented_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    df_fold: pd.DataFrame,
) -> dict:
    """
    MAE broken down by vehicleAge bucket and top-10 manufacturer.
    Returns a flat dict of {metric_name: value}.
    """
    result = {}
    abs_err = np.abs(y_true - y_pred)

    if "vehicleAge" in df_fold.columns:
        ages   = df_fold["vehicleAge"].values
        labels = pd.cut(ages, bins=_AGE_BINS, labels=_AGE_LABELS, right=False)
        for lbl in _AGE_LABELS:
            mask = labels == lbl
            result[f"mae_age_{lbl}"] = float(abs_err[mask].mean()) if mask.sum() > 0 else np.nan

    if "vehicleManufacturerName" in df_fold.columns:
        mfr     = df_fold["vehicleManufacturerName"].astype(str).str.strip().str.lower()
        top_mfr = mfr.value_counts().head(10).index.tolist()
        for m in top_mfr:
            mask = (mfr == m).values
            key  = f"mae_mfr_{m.replace(' ', '_')}"
            result[key] = float(abs_err[mask].mean()) if mask.sum() > 0 else np.nan

    return result


def _gam_ci_coverage(
    model: BaseVehiclePriceModel,
    X_test: pd.DataFrame,
    y_true: np.ndarray,
) -> float:
    """Fraction of test observations inside the model's 95% prediction interval."""
    gam = None
    if hasattr(model, "predict_with_meta"):
        gam = model
    elif hasattr(model, "_gam") and model._gam is not None:
        gam = model._gam

    if gam is None:
        return np.nan

    try:
        meta  = gam.predict_with_meta(X_test)
        in_ci = (
            (y_true >= meta["gam_confidence_lower"].values) &
            (y_true <= meta["gam_confidence_upper"].values)
        )
        return float(in_ci.mean())
    except Exception:
        return np.nan


def _fold_metrics(
    model: BaseVehiclePriceModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df_test: pd.DataFrame,
    model_name: str,
    cv_type: str,
    fold_idx: int,
) -> dict:
    """Evaluate a fitted model on one test fold; return a flat metrics dict."""
    preds  = model.predict(X_test)
    y_arr  = y_test.values
    resid  = y_arr - preds
    abs_r  = np.abs(resid)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_arr - y_arr.mean()) ** 2))

    row = {
        "model":         model_name,
        "cv_type":       cv_type,
        "fold":          fold_idx,
        "n_test":        int(len(y_arr)),
        "mae":           float(abs_r.mean()),
        "rmse":          float(np.sqrt((resid ** 2).mean())),
        "mape":          float(np.mean(abs_r / np.clip(y_arr, 1, None))),
        "r2":            float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "residual_mean": float(resid.mean()),
        "residual_std":  float(resid.std()),
        "gam_ci_coverage": _gam_ci_coverage(model, X_test, y_arr),
    }

    seg = _compute_segmented_mae(y_arr, preds, df_test)
    row.update(seg)
    return row


# ── Walk-forward CV ───────────────────────────────────────────────────────────

def run_walkforward_cv(
    df_clean: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    model_factory,
    model_name: str,
    n_folds: int = 5,
    val_frac: float = 0.15,
) -> list[dict]:
    """
    Walk-forward expanding-window CV using the date column as time axis.

    The total date range is divided into (n_folds + 1) equal windows.
    Fold k trains on [t_min, cutoff_k] and tests on (cutoff_k, cutoff_k+1].

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned DataFrame; must contain reportingPeriodBeginningDate or
        latestReportingDate, vehicleAge, vehicleManufacturerName.
    X : pd.DataFrame  — UVPM feature matrix aligned with df_clean.
    y : pd.Series     — Target aligned with df_clean.
    model_factory     — Zero-arg callable returning a fresh model instance.
    model_name : str  — Label for results table.
    n_folds : int     — Walk-forward folds (>= 5 recommended).
    val_frac : float  — Fraction of training window reserved for validation.

    Returns
    -------
    list[dict] — one dict per completed fold
    """
    date_col = next(
        (c for c in ("reportingPeriodBeginningDate", "latestReportingDate")
         if c in df_clean.columns),
        None,
    )

    if date_col:
        dates  = pd.to_datetime(df_clean[date_col])
        t_min  = dates.min()
        t_max  = dates.max()
        step   = (t_max - t_min) / (n_folds + 1)
        cutoffs = [t_min + step * (k + 1) for k in range(n_folds)]
    else:
        log.warning("No date column found; falling back to index-based walk-forward splits")
        n    = len(df_clean)
        step = n // (n_folds + 1)
        cutoffs = [step * (k + 1) for k in range(n_folds)]

    rows = []
    for fold_i, cutoff in enumerate(cutoffs):
        if date_col:
            next_cutoff = cutoff + step
            train_mask  = dates <= cutoff
            test_mask   = (dates > cutoff) & (dates <= next_cutoff)
        else:
            order       = np.arange(len(df_clean))
            next_cutoff = cutoff + step
            train_mask  = order <= cutoff
            test_mask   = (order > cutoff) & (order <= next_cutoff)

        if train_mask.sum() < 100 or test_mask.sum() < 10:
            log.warning(f"Walk-forward fold {fold_i}: insufficient data, skipping")
            continue

        X_tr  = X[train_mask].reset_index(drop=True)
        y_tr  = y[train_mask].reset_index(drop=True)
        X_te  = X[test_mask].reset_index(drop=True)
        y_te  = y[test_mask].reset_index(drop=True)
        df_te = df_clean[test_mask].reset_index(drop=True)

        # Carve val from trailing end of training window
        val_n   = max(int(len(X_tr) * val_frac), 10)
        cut     = len(X_tr) - val_n
        X_val_f = X_tr.iloc[cut:]
        y_val_f = y_tr.iloc[cut:]
        X_tr_f  = X_tr.iloc[:cut]
        y_tr_f  = y_tr.iloc[:cut]

        log.info(
            f"Walk-forward fold {fold_i + 1}/{n_folds}: "
            f"train={len(X_tr_f):,}  val={len(X_val_f):,}  test={len(X_te):,}"
        )

        model = model_factory()
        try:
            model.fit(X_tr_f, y_tr_f, X_val_f, y_val_f)
            row = _fold_metrics(model, X_te, y_te, df_te, model_name, "walkforward", fold_i)
            rows.append(row)
        except Exception as exc:
            log.error(f"Walk-forward fold {fold_i} failed for {model_name}: {exc}")

    return rows


# ── Random K-fold CV ──────────────────────────────────────────────────────────

def run_random_cv(
    df_clean: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    model_factory,
    model_name: str,
    n_folds: int = 5,
    val_frac: float = 0.15,
) -> list[dict]:
    """
    Standard K-fold random cross-validation.

    Parameters / Returns — same shape as run_walkforward_cv.
    """
    kf   = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold_i, (tr_idx, te_idx) in enumerate(kf.split(X)):
        X_tr  = X.iloc[tr_idx].reset_index(drop=True)
        y_tr  = y.iloc[tr_idx].reset_index(drop=True)
        X_te  = X.iloc[te_idx].reset_index(drop=True)
        y_te  = y.iloc[te_idx].reset_index(drop=True)
        df_te = df_clean.iloc[te_idx].reset_index(drop=True)

        val_n   = max(int(len(X_tr) * val_frac), 10)
        cut     = len(X_tr) - val_n
        X_val_f = X_tr.iloc[cut:]
        y_val_f = y_tr.iloc[cut:]
        X_tr_f  = X_tr.iloc[:cut]
        y_tr_f  = y_tr.iloc[:cut]

        log.info(
            f"Random CV fold {fold_i + 1}/{n_folds}: "
            f"train={len(X_tr_f):,}  test={len(X_te):,}"
        )

        model = model_factory()
        try:
            model.fit(X_tr_f, y_tr_f, X_val_f, y_val_f)
            row = _fold_metrics(model, X_te, y_te, df_te, model_name, "random_cv", fold_i)
            rows.append(row)
        except Exception as exc:
            log.error(f"Random CV fold {fold_i} failed for {model_name}: {exc}")

    return rows


# ── Main entry point ──────────────────────────────────────────────────────────

def run_backtest(
    df_clean: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    model_factories: dict,
    n_wf_folds: int = 5,
    n_cv_folds: int = 5,
) -> pd.DataFrame:
    """
    Run both walk-forward and random CV for every model in model_factories.

    Parameters
    ----------
    df_clean : pd.DataFrame
        Cleaned DataFrame aligned with X and y.  Must include date column
        and vehicleManufacturerName / vehicleAge for segmented metrics.
    X : pd.DataFrame
        UVPM feature matrix (output of build_uvpm_features).
    y : pd.Series
        Target: totalLiquidationProceeds.
    model_factories : dict[str, callable]
        Maps model display name → zero-arg factory returning a fresh instance.
        Example: {"XGBoost": XGBoostModel, "GAM+XGB": GAMXGBStack}
    n_wf_folds : int  — Walk-forward folds (>= 5).
    n_cv_folds : int  — Random CV folds.

    Returns
    -------
    pd.DataFrame
        One row per (model, cv_type, fold) with all metric columns.
        Saved to outputs/model_artifacts/gam_xgb_backtest_results.csv
        when called from the comparison notebook.
    """
    all_rows: list[dict] = []

    for model_name, factory in model_factories.items():
        log.info(f"=== Backtesting: {model_name} ===")

        wf_rows = run_walkforward_cv(
            df_clean, X, y, factory, model_name, n_folds=n_wf_folds
        )
        all_rows.extend(wf_rows)

        cv_rows = run_random_cv(
            df_clean, X, y, factory, model_name, n_folds=n_cv_folds
        )
        all_rows.extend(cv_rows)

    return pd.DataFrame(all_rows)
