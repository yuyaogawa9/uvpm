"""
data/cleaner.py
~~~~~~~~~~~~~~~
Prepares master_dataset rows for UVPM training:
  - Drops accounts with missing vehicle make/model (can't anchor price)
  - Drops outlier retention rates outside [MIN_RETENTION_RATE, MAX_RETENTION_RATE]
  - Derives engineered features (vehicleAge, seasoningFrac, etc.)
  - Builds and applies label encodings for sponsor, vehicle model/manufacturer, geo

Field renaming and type casting are done upstream by auto_abs_lease.
"""

import logging
import re

import numpy as np
import pandas as pd

from config import MIN_RETENTION_RATE, MAX_RETENTION_RATE
from data.features import derive_features

log = logging.getLogger(__name__)

# Mercedes-Benz drivetrain/body suffixes appended after the engine displacement number.
# w = rear-wheel-drive, w4 = 4Matic AWD, c = Coupe, c4 = Coupe 4Matic.
# Lookbehind ensures we only strip these when they follow a digit (e.g. c300w4 → c300,
# but slc300 is left untouched because "c" there is part of the model letter code).
_MB_TRIM_RE = re.compile(r"(?<=\d)(w4|c4|w|c)$")


def normalize_mercedes_model(
    model_series: pd.Series,
    mfr_series: pd.Series,
) -> pd.Series:
    """
    Strip drivetrain/body suffixes from Mercedes-Benz model names so that
    trim variants map to the same base model used during training.

    Only rows where vehicleManufacturerName contains 'mercedes' are modified.
    """
    normalized = model_series.astype(str).str.strip().str.lower()
    is_mb = mfr_series.astype(str).str.strip().str.lower().str.contains(
        "mercedes", na=False
    )
    normalized = normalized.copy()
    normalized[is_mb] = normalized[is_mb].str.replace(_MB_TRIM_RE, "", regex=True)
    return normalized


def _build_label_map(series: pd.Series) -> dict:
    """Build a sorted str → int label map from a string series, ignoring nulls."""
    values = sorted(series.dropna().astype(str).str.strip().str.lower().unique())
    return {v: i for i, v in enumerate(values)}


def _apply_label_map(series: pd.Series, label_map: dict) -> pd.Series:
    """Map a string series to integers using label_map; unknowns → -1."""
    return (
        series.astype(str).str.strip().str.lower()
        .map(label_map)
        .fillna(-1)
        .astype(int)
    )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Prepare a returned-accounts DataFrame (from load_training_data) for UVPM training.

    Parameters
    ----------
    df : pd.DataFrame
        Output of loader.load_training_data() — typed, canonical field names,
        one row per returned account.

    Returns
    -------
    (df_clean, encoding_maps) : tuple
        df_clean      — filtered, feature-engineered DataFrame ready for training
        encoding_maps — dict of label maps keyed by:
                          "sponsor", "vehicle_model", "vehicle_manufacturer", "obligor_geo"
    """
    df = df.copy()
    log.info(f"Preparing {len(df):,} rows for training")

    # ── 1. Drop missing vehicle make / model ──────────────────────────────────
    name_cols = [c for c in ["vehicleManufacturerName", "vehicleModelName"] if c in df.columns]
    if name_cols:
        before = len(df)
        df = df.dropna(subset=name_cols)
        dropped = before - len(df)
        if dropped:
            log.info(f"Dropped {dropped:,} rows with missing vehicle make/model")

    # ── 2. Retention rate filter ──────────────────────────────────────────────
    if "totalLiquidationProceeds" in df.columns and "vehicleValueAmount" in df.columns:
        retention = df["totalLiquidationProceeds"] / df["vehicleValueAmount"].clip(lower=1)
        before = len(df)
        mask = retention.between(MIN_RETENTION_RATE, MAX_RETENTION_RATE, inclusive="both")
        df = df[mask]
        dropped = before - len(df)
        if dropped:
            log.info(
                f"Dropped {dropped:,} rows with retention rate outside "
                f"[{MIN_RETENTION_RATE:.0%}, {MAX_RETENTION_RATE:.0%}]"
            )

    # ── 3. Derive engineered features ─────────────────────────────────────────
    df = derive_features(df)

    # ── 4. Build and apply label encodings ────────────────────────────────────

    # Sponsor
    if "originatorName" in df.columns:
        df["sponsor"] = df["originatorName"].str.strip().str.lower().fillna("unknown")
    elif "cik" in df.columns:
        df["sponsor"] = df["cik"].astype(str)
    else:
        df["sponsor"] = "unknown"

    sponsor_map = _build_label_map(df["sponsor"])
    df["sponsorEncoded"] = df["sponsor"].map(sponsor_map).fillna(-1).astype(int)

    # Vehicle model — normalise Mercedes drivetrain/body suffixes before encoding
    vehicle_model_map: dict = {}
    if "vehicleModelName" in df.columns:
        mfr_col = df.get("vehicleManufacturerName", pd.Series("", index=df.index))
        df["vehicleModelName"] = normalize_mercedes_model(df["vehicleModelName"], mfr_col)
        vehicle_model_map = _build_label_map(df["vehicleModelName"])
        df["vehicleModelEncoded"] = _apply_label_map(df["vehicleModelName"], vehicle_model_map)
    else:
        df["vehicleModelEncoded"] = -1

    # Vehicle manufacturer
    vehicle_manufacturer_map: dict = {}
    if "vehicleManufacturerName" in df.columns:
        vehicle_manufacturer_map = _build_label_map(df["vehicleManufacturerName"])
        df["vehicleManufacturerEncoded"] = _apply_label_map(df["vehicleManufacturerName"], vehicle_manufacturer_map)
    else:
        df["vehicleManufacturerEncoded"] = -1

    # Obligor geography
    obligor_geo_map: dict = {}
    if "obligorGeographicLocation" in df.columns:
        obligor_geo_map = _build_label_map(df["obligorGeographicLocation"])
        df["obligorGeoEncoded"] = _apply_label_map(df["obligorGeographicLocation"], obligor_geo_map)
    else:
        df["obligorGeoEncoded"] = -1

    # ── 5. Safety: drop rows where training target is missing or zero ─────────
    before = len(df)
    df = df[df["totalLiquidationProceeds"].notna() & (df["totalLiquidationProceeds"] > 0)]
    dropped = before - len(df)
    if dropped:
        log.info(f"Dropped {dropped:,} rows with missing/zero target")

    encoding_maps = {
        "sponsor":              sponsor_map,
        "vehicle_model":        vehicle_model_map,
        "vehicle_manufacturer": vehicle_manufacturer_map,
        "obligor_geo":          obligor_geo_map,
    }

    log.info(
        f"Training set ready — {len(df):,} rows | "
        f"sponsors: {len(sponsor_map)} | "
        f"models: {len(vehicle_model_map)} | "
        f"manufacturers: {len(vehicle_manufacturer_map)} | "
        f"geos: {len(obligor_geo_map)}"
    )
    return df, encoding_maps
