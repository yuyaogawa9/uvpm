"""
models/gam_xgb_stack.py
~~~~~~~~~~~~~~~~~~~~~~~~
Two-layer GAM → XGBoost stacking pipeline.

Layer 1  —  GAMLayer
    Regularised LinearGAM on the 18 UVPM features.
    Captures smooth structural trends; deliberately underfits.

Layer 2  —  XGBoost
    Trained on: 18 UVPM features + 6 GAM meta features (24 total).
    Target: gam_residual = y − gam_predicted_price (NOT raw price).
    Final prediction: gam_pred + xgb_residual_correction

No-leakage guarantee
--------------------
5-fold cross-fitting generates out-of-fold (OOF) GAM predictions for the
full training set before XGBoost is fitted.  XGBoost never sees GAM
predictions produced by a GAM that was trained on the same rows.
"""

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from data.features import UVPM_FEATURES
from models.base import BaseVehiclePriceModel
from models.gam_layer import GAMLayer, GAM_META_COLS  # re-exported for callers

log = logging.getLogger(__name__)


def _augment(X: pd.DataFrame, gam_meta: pd.DataFrame) -> pd.DataFrame:
    """Concatenate UVPM feature matrix with GAM meta features, resetting indices."""
    return pd.concat(
        [X.reset_index(drop=True), gam_meta.reset_index(drop=True)],
        axis=1,
    )


class GAMXGBStack(BaseVehiclePriceModel):
    """
    Two-layer GAM → XGBoost stacking model.

    Parameters
    ----------
    gam_lam : float
        Smoothing penalty passed to GAMLayer.
    gam_max_samples : int or None
        Max rows used to fit each fold's GAM (passed to GAMLayer).
    n_oof_folds : int
        Cross-fitting folds for OOF GAM predictions. Must be >= 2.
    **xgb_kwargs
        Extra keyword arguments forwarded to XGBoostModel.
    """

    name = "GAM + XGBoost Stack"

    def __init__(
        self,
        gam_lam: float = 10.0,
        gam_max_samples: int | None = 200_000,
        n_oof_folds: int = 5,
        **xgb_kwargs,
    ):
        self.gam_lam         = gam_lam
        self.gam_max_samples = gam_max_samples
        self.n_oof_folds     = n_oof_folds
        self.xgb_kwargs      = xgb_kwargs

        self._gam: GAMLayer | None = None
        self._xgb = None  # XGBoostModel, imported lazily

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame,
        y_val:   pd.Series,
    ) -> None:
        from models.candidates import XGBoostModel

        X_tr = X_train.reset_index(drop=True)
        y_tr = y_train.reset_index(drop=True)

        # ── Step 1: OOF GAM predictions for training set ─────────────────────
        # Each row's GAM prediction comes from a GAM that was NOT trained on
        # that row — no leakage into the XGBoost training signal.
        log.info(
            f"Generating OOF GAM predictions "
            f"({self.n_oof_folds} folds, {len(X_tr):,} rows)..."
        )
        oof_meta = pd.DataFrame(
            np.nan, index=range(len(X_tr)), columns=GAM_META_COLS
        )

        kf = KFold(n_splits=self.n_oof_folds, shuffle=True, random_state=42)
        for fold_i, (tr_idx, oof_idx) in enumerate(kf.split(X_tr)):
            log.info(f"  OOF fold {fold_i + 1}/{self.n_oof_folds}...")
            gam_fold = GAMLayer(lam=self.gam_lam, max_samples=self.gam_max_samples)
            gam_fold.fit(
                X_tr.iloc[tr_idx],  y_tr.iloc[tr_idx],
                X_tr.iloc[oof_idx], y_tr.iloc[oof_idx],
            )
            fold_meta = gam_fold.predict_with_meta(X_tr.iloc[oof_idx])
            oof_meta.iloc[oof_idx] = fold_meta.values

        # ── Step 2: Final GAM on full training set ────────────────────────────
        log.info("Fitting final GAM on full training set...")
        self._gam = GAMLayer(lam=self.gam_lam, max_samples=self.gam_max_samples)
        self._gam.fit(X_tr, y_tr, X_val, y_val)

        # ── Step 3: Augment training matrix; target = GAM residual ───────────
        X_tr_aug      = _augment(X_tr, oof_meta)
        y_tr_residual = pd.Series(y_tr.values - oof_meta["gam_predicted_price"].values)

        # Val set uses the final GAM (val was never part of any OOF fold)
        X_val_r        = X_val.reset_index(drop=True)
        val_meta        = self._gam.predict_with_meta(X_val_r)
        X_val_aug       = _augment(X_val_r, val_meta)
        y_val_residual  = pd.Series(
            y_val.values - val_meta["gam_predicted_price"].values
        )

        # ── Step 4: XGBoost on residuals with early stopping ─────────────────
        log.info("Fitting XGBoost on GAM residuals...")
        self._xgb = XGBoostModel(**self.xgb_kwargs)
        self._xgb.fit(X_tr_aug, y_tr_residual, X_val_aug, y_val_residual)
        log.info("GAMXGBStack fit complete")

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_r      = X.reset_index(drop=True)
        meta     = self._gam.predict_with_meta(X_r)
        X_aug    = _augment(X_r, meta)
        residual = self._xgb.predict(X_aug)
        return (meta["gam_predicted_price"].values + residual).clip(min=0)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "gam":             self._gam,
                "xgb":             self._xgb,
                "gam_lam":         self.gam_lam,
                "gam_max_samples": self.gam_max_samples,
                "n_oof_folds":     self.n_oof_folds,
                "xgb_kwargs":      self.xgb_kwargs,
            },
            path,
        )
        log.info(f"GAMXGBStack saved → {path}")

    @classmethod
    def load(cls, path: str) -> "GAMXGBStack":
        data = joblib.load(path)
        obj  = cls(
            gam_lam=data.get("gam_lam", 10.0),
            gam_max_samples=data.get("gam_max_samples"),
            n_oof_folds=data.get("n_oof_folds", 5),
            **data.get("xgb_kwargs", {}),
        )
        obj._gam = data["gam"]
        obj._xgb = data["xgb"]
        log.info(f"GAMXGBStack loaded from {path}")
        return obj
