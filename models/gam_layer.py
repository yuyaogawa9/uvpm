"""
models/gam_layer.py
~~~~~~~~~~~~~~~~~~~
Layer 1 of the GAM → XGBoost stacking pipeline.

Fits a regularised pygam LinearGAM on the UVPM feature set.
Smooth spline terms capture non-linear trends in continuous features;
linear terms handle categoricals and flags.

The model is deliberately over-regularised (high lam) so XGBoost
Layer 2 corrects the residuals rather than the GAM overfitting.

GAM outputs available via predict_with_meta()
---------------------------------------------
  gam_predicted_price    point forecast (clipped >= 0)
  gam_confidence_lower   95% prediction interval lower bound
  gam_confidence_upper   95% prediction interval upper bound
  gam_confidence_width   PI width — uncertainty signal for Layer 2
  gam_age_effect         smooth partial effect of vehicleAge at each obs
  gam_seasoning_effect   smooth partial effect of seasoningFrac at each obs
"""

import logging

import joblib
import numpy as np
import pandas as pd
from pygam import LinearGAM, l, s
from sklearn.utils import check_random_state

from data.features import UVPM_FEATURES
from models.base import BaseVehiclePriceModel

log = logging.getLogger(__name__)

# Columns produced by predict_with_meta() — used as extra features in Layer 2
GAM_META_COLS = [
    "gam_predicted_price",
    "gam_confidence_lower",
    "gam_confidence_upper",
    "gam_confidence_width",
    "gam_age_effect",
    "gam_seasoning_effect",
]

# ── Term specification ────────────────────────────────────────────────────────

# Continuous features that get smooth spline terms; all others get linear l()
_SPLINE_FEATURES = frozenset({
    "vehicleValueAmount",
    "vehicleAge",
    "seasoningFrac",
    "monthOnBooks",
    "remainingTermToMaturityNumber",
    "baseResidualPct",
    "contractResidualPct",
})

# Term indices equal UVPM_FEATURES positions since we iterate in list order
_AGE_TERM_IDX       = UVPM_FEATURES.index("vehicleAge")
_SEASONING_TERM_IDX = UVPM_FEATURES.index("seasoningFrac")


def _build_gam_terms():
    """Build pygam term sum matching the UVPM_FEATURES column layout."""
    terms = None
    for i, name in enumerate(UVPM_FEATURES):
        term = s(i, n_splines=10, spline_order=3) if name in _SPLINE_FEATURES else l(i)
        terms = term if terms is None else terms + term
    return terms


class GAMLayer(BaseVehiclePriceModel):
    """
    Regularised LinearGAM — Layer 1 of the GAM → XGBoost stacking pipeline.

    Parameters
    ----------
    lam : float
        Global smoothing penalty. Higher values → smoother curves → intentional
        underfit. Default 10.0 is ~17× the pygam default, ensuring the GAM
        captures structural trends while XGBoost corrects the residuals.
    max_samples : int or None
        Subsample this many rows before fitting. pygam is O(n·p) per PIRLS
        iteration; 200k rows is sufficient to learn the smooth structure on
        the 1.4M-row UVPM training set.
    random_state : int
        Seed for subsampling reproducibility.
    """

    name = "GAM"

    def __init__(
        self,
        lam: float = 10.0,
        max_samples: int | None = 200_000,
        random_state: int = 42,
    ):
        self.lam          = lam
        self.max_samples  = max_samples
        self.random_state = random_state
        self._model: LinearGAM | None = None

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame,
        y_val:   pd.Series,
    ) -> None:
        X_np = X_train.values.astype(float)
        y_np = y_train.values.astype(float)

        if self.max_samples and len(X_np) > self.max_samples:
            rng = check_random_state(self.random_state)
            idx = rng.choice(len(X_np), self.max_samples, replace=False)
            X_np, y_np = X_np[idx], y_np[idx]
            log.info(f"GAM: subsampled to {self.max_samples:,} rows for fitting")

        log.info(f"Fitting GAM on {len(X_np):,} rows (lam={self.lam})...")
        self._model = LinearGAM(_build_gam_terms(), lam=self.lam).fit(X_np, y_np)
        log.info("GAM fit complete")

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.values.astype(float)).clip(min=0)

    def predict_with_meta(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with the GAM point forecast plus auxiliary signals
        used as additional features for XGBoost Layer 2.

        Columns
        -------
        gam_predicted_price    point forecast (>= 0)
        gam_confidence_lower   95% prediction interval lower
        gam_confidence_upper   95% prediction interval upper
        gam_confidence_width   PI width
        gam_age_effect         smooth vehicleAge partial effect per observation
        gam_seasoning_effect   smooth seasoningFrac partial effect per observation
        """
        X_np = X.values.astype(float)
        preds     = self._model.predict(X_np).clip(min=0)
        intervals = self._model.prediction_intervals(X_np, width=0.95)

        age_eff      = self._model.partial_dependence(term=_AGE_TERM_IDX,       X=X_np).ravel()
        seasoning_eff = self._model.partial_dependence(term=_SEASONING_TERM_IDX, X=X_np).ravel()

        return pd.DataFrame(
            {
                "gam_predicted_price":  preds,
                "gam_confidence_lower": intervals[:, 0],
                "gam_confidence_upper": intervals[:, 1],
                "gam_confidence_width": intervals[:, 1] - intervals[:, 0],
                "gam_age_effect":       age_eff,
                "gam_seasoning_effect": seasoning_eff,
            },
            index=X.index,
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "model":        self._model,
                "lam":          self.lam,
                "max_samples":  self.max_samples,
                "random_state": self.random_state,
            },
            path,
        )
        log.info(f"GAMLayer saved → {path}")

    @classmethod
    def load(cls, path: str) -> "GAMLayer":
        data = joblib.load(path)
        obj  = cls(
            lam=data.get("lam", 10.0),
            max_samples=data.get("max_samples"),
            random_state=data.get("random_state", 42),
        )
        obj._model = data["model"]
        log.info(f"GAMLayer loaded from {path}")
        return obj
