"""
data/cleaner.py
~~~~~~~~~~~~~~~
Prepares master_dataset rows for UVPM training:
  - Drops accounts with missing vehicle make/model (can't anchor price)
  - Drops outlier retention rates outside [MIN_RETENTION_RATE, MAX_RETENTION_RATE]
  - Derives engineered features (vehicleAge, seasoningFrac, etc.)
  - Builds and applies sponsor integer encoding

Field renaming and type casting are done upstream by auto_abs_lease.
"""

import logging
import numpy as np
import pandas as pd

from config import MIN_RETENTION_RATE, MAX_RETENTION_RATE
from data.features import derive_features

log = logging.getLogger(__name__)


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
    (df_clean, sponsor_map) : tuple
        df_clean  — filtered, feature-engineered DataFrame ready for training
        sponsor_map — str → int encoding built from training data
    """
    df = df.copy()
    log.info(f"Preparing {len(df):,} rows for training")

    # ── 1. Drop missing vehicle make / model ──────────────────────────────────
    # Vehicles without manufacturer or model name can't be reliably priced.
    name_cols = [c for c in ["vehicleManufacturerName", "vehicleModelName"] if c in df.columns]
    if name_cols:
        before = len(df)
        df = df.dropna(subset=name_cols)
        dropped = before - len(df)
        if dropped:
            log.info(f"Dropped {dropped:,} rows with missing vehicle make/model")

    # ── 2. Retention rate filter ──────────────────────────────────────────────
    # retention = auction price / MSRP; extreme values signal data errors.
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

    # ── 4. Sponsor encoding ───────────────────────────────────────────────────
    if "originatorName" in df.columns:
        df["sponsor"] = df["originatorName"].str.strip().str.lower().fillna("unknown")
    elif "cik" in df.columns:
        df["sponsor"] = df["cik"].astype(str)
    else:
        df["sponsor"] = "unknown"

    sponsors = sorted(df["sponsor"].unique())
    sponsor_map = {s: i for i, s in enumerate(sponsors)}
    df["sponsorEncoded"] = df["sponsor"].map(sponsor_map).fillna(-1).astype(int)

    # ── 5. Safety: drop rows where training target is missing or zero ─────────
    before = len(df)
    df = df[df["totalLiquidationProceeds"].notna() & (df["totalLiquidationProceeds"] > 0)]
    dropped = before - len(df)
    if dropped:
        log.info(f"Dropped {dropped:,} rows with missing/zero target")

    log.info(f"Training set ready — {len(df):,} rows, {len(df.columns)} columns")
    return df, sponsor_map
