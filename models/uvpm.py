"""
models/uvpm.py
~~~~~~~~~~~~~~
Production Used Vehicle Price Model (UVPM).

Wraps the champion model chosen in the notebook and exposes a clean
predict_spot() interface used by abs-analysis to score active leases.

Usage
-----
    # After champion is identified in notebook:
    from models.uvpm import UVPM
    uvpm = UVPM.from_champion("outputs/model_artifacts/champion_xgboost.pkl")

    # Score active leases
    spot_prices = uvpm.predict_spot(df_active)

    # Score a full panel (active + terminated)
    df_scored = uvpm.score_panel(df)
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd

from config import MODEL_ARTIFACTS_DIR
from data.features import UVPM_FEATURES, build_uvpm_features, derive_features

log = logging.getLogger(__name__)


class UVPM:
    """
    Production wrapper around the champion pricing model.

    Handles:
      - Feature preparation via build_uvpm_features()
      - Sponsor encoding using the training-time sponsor map
      - Spot price assignment strategy:
          Return terminations  → observed totalLiquidationProceeds
          All other rows       → model prediction
    """

    ARTIFACT_NAME = "uvpm.pkl"

    def __init__(self, model, sponsor_map: dict, feature_cols: list):
        self._model       = model
        self._sponsor_map = sponsor_map
        self._feature_cols = feature_cols

    # ── Sponsor encoding ──────────────────────────────────────────────────────

    def _encode_sponsor(self, df: pd.DataFrame) -> pd.Series:
        sponsor_col = (
            df["originatorName"].str.strip().str.lower()
            if "originatorName" in df.columns
            else df.get("sponsor", pd.Series("unknown", index=df.index))
        )
        return sponsor_col.map(self._sponsor_map).fillna(-1).astype(int)

    # ── Core prediction ───────────────────────────────────────────────────────

    def predict_spot(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict current market spot price for every row in df.

        Parameters
        ----------
        df : pd.DataFrame
            Master dataset rows (canonical field names, typed).
            Engineered features (vehicleAge, seasoningFrac, etc.) are derived
            here so callers can pass master_dataset directly.

        Returns
        -------
        np.ndarray
            Predicted wholesale auction prices (same length as df).
        """
        work = derive_features(df)
        work["sponsorEncoded"] = self._encode_sponsor(work)
        X    = build_uvpm_features(work)
        return np.array(self._model.predict(X)).clip(min=0)

    # ── Panel scoring ─────────────────────────────────────────────────────────

    def score_panel(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign spotPrice to every row using the correct source:

          Return terminations (zeroBalanceCode == 3, totalLiquidationProceeds observed)
              → observed auction price (ground truth, not model)

          All other rows (active leases + other termination types)
              → UVPM model prediction

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Input df with 'spotPrice' and 'spotPriceSource' columns added.
        """
        df   = df.copy()
        n    = len(df)
        spot = np.full(n, np.nan)

        # ── Observed: Return dispositions ────────────────────────────────────
        zbc = pd.to_numeric(df.get("zeroBalanceCode", pd.Series(np.nan)), errors="coerce")
        liq = pd.to_numeric(df.get("totalLiquidationProceeds", pd.Series(np.nan)), errors="coerce")

        observed_mask = (zbc == 3) & liq.notna() & (liq > 0)
        spot[observed_mask.values] = liq[observed_mask].values

        # ── Predicted: everything else ────────────────────────────────────────
        predict_mask = ~observed_mask
        if predict_mask.any():
            spot[predict_mask.values] = self.predict_spot(df[predict_mask])

        df["spotPrice"]       = spot
        df["spotPriceSource"] = np.where(observed_mask, "observed", "predicted")

        observed_n  = int(observed_mask.sum())
        predicted_n = int(predict_mask.sum())
        log.info(
            f"Scored {n:,} rows — "
            f"observed: {observed_n:,} | predicted: {predicted_n:,}"
        )
        return df

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | None = None) -> str:
        path = path or os.path.join(MODEL_ARTIFACTS_DIR, self.ARTIFACT_NAME)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "model":        self._model,
            "sponsor_map":  self._sponsor_map,
            "feature_cols": self._feature_cols,
        }, path)
        log.info(f"UVPM saved → {path}")
        return path

    @classmethod
    def load(cls, path: str | None = None) -> "UVPM":
        path = path or os.path.join(MODEL_ARTIFACTS_DIR, cls.ARTIFACT_NAME)
        data = joblib.load(path)
        log.info(f"UVPM loaded from {path}")
        return cls(
            model       = data["model"],
            sponsor_map = data["sponsor_map"],
            feature_cols= data["feature_cols"],
        )

    @classmethod
    def from_champion(cls, champion_path: str, sponsor_map: dict) -> "UVPM":
        """
        Wrap a champion model artifact saved by the notebook.

        Parameters
        ----------
        champion_path : str
            Path to a joblib-saved model object (any BaseVehiclePriceModel).
        sponsor_map : dict
            Sponsor → integer mapping from training time.
        """
        model = joblib.load(champion_path)
        return cls(
            model        = model,
            sponsor_map  = sponsor_map,
            feature_cols = UVPM_FEATURES,
        )
