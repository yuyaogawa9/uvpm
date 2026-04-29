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
    uvpm = UVPM.from_champion("outputs/model_artifacts/champion_xgboost.pkl", encoding_maps)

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
from data.cleaner import normalize_mercedes_model
from data.features import UVPM_FEATURES, build_uvpm_features, derive_features

log = logging.getLogger(__name__)


class UVPM:
    """
    Production wrapper around the champion pricing model.

    Handles:
      - Feature preparation via build_uvpm_features()
      - Label encoding for sponsor, vehicle model/manufacturer, geo using training-time maps
      - Spot price assignment strategy:
          Return terminations  → observed totalLiquidationProceeds
          All other rows       → model prediction
    """

    ARTIFACT_NAME = "uvpm.pkl"

    def __init__(self, model, encoding_maps: dict, feature_cols: list):
        self._model        = model
        self._enc          = encoding_maps   # keys: sponsor, vehicle_model, vehicle_manufacturer, obligor_geo
        self._feature_cols = feature_cols

    # ── Label encoding helpers ────────────────────────────────────────────────

    def _encode(self, series: pd.Series, map_key: str) -> pd.Series:
        """Apply a training-time label map to a string series; unknowns → -1."""
        label_map = self._enc.get(map_key, {})
        return (
            series.astype(str).str.strip().str.lower()
            .map(label_map)
            .fillna(-1)
            .astype(int)
        )

    def _apply_encodings(self, df: pd.DataFrame) -> pd.DataFrame:
        sponsor_col = (
            df["originatorName"].str.strip().str.lower()
            if "originatorName" in df.columns
            else df.get("sponsor", pd.Series("unknown", index=df.index))
        )
        df = df.copy()
        mfr_col   = df.get("vehicleManufacturerName", pd.Series("", index=df.index))
        model_col = normalize_mercedes_model(
            df.get("vehicleModelName", pd.Series("", index=df.index)),
            mfr_col,
        )
        df["sponsorEncoded"]             = self._encode(sponsor_col,  "sponsor")
        df["vehicleModelEncoded"]        = self._encode(model_col,    "vehicle_model")
        df["vehicleManufacturerEncoded"] = self._encode(mfr_col,      "vehicle_manufacturer")
        df["obligorGeoEncoded"]          = self._encode(
            df.get("obligorGeographicLocation", pd.Series("", index=df.index)),
            "obligor_geo",
        )
        return df

    # ── Core prediction ───────────────────────────────────────────────────────

    def predict_spot(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict current market spot price for every row in df.

        Parameters
        ----------
        df : pd.DataFrame
            Master dataset rows (canonical field names, typed).
            Engineered features are derived here so callers can pass master_dataset directly.

        Returns
        -------
        np.ndarray
            Predicted wholesale auction prices (same length as df).
        """
        work = derive_features(df)
        work = self._apply_encodings(work)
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
            "model":         self._model,
            "encoding_maps": self._enc,
            "feature_cols":  self._feature_cols,
        }, path)
        log.info(f"UVPM saved → {path}")
        return path

    @classmethod
    def load(cls, path: str | None = None) -> "UVPM":
        path = path or os.path.join(MODEL_ARTIFACTS_DIR, cls.ARTIFACT_NAME)
        data = joblib.load(path)
        # backward compat: artifacts saved before encoding_maps was introduced
        if "encoding_maps" not in data:
            data["encoding_maps"] = {"sponsor": data.get("sponsor_map", {})}
        log.info(f"UVPM loaded from {path}")
        return cls(
            model         = data["model"],
            encoding_maps = data["encoding_maps"],
            feature_cols  = data["feature_cols"],
        )

    @classmethod
    def from_champion(cls, champion_path: str, encoding_maps: dict) -> "UVPM":
        """
        Wrap a champion model artifact saved by the notebook.

        Parameters
        ----------
        champion_path : str
            Path to a joblib-saved model object (any BaseVehiclePriceModel).
        encoding_maps : dict
            Label maps from training time, keyed by:
            "sponsor", "vehicle_model", "vehicle_manufacturer", "obligor_geo".
        """
        model = joblib.load(champion_path)
        return cls(
            model         = model,
            encoding_maps = encoding_maps,
            feature_cols  = UVPM_FEATURES,
        )
