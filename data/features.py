"""
data/features.py
~~~~~~~~~~~~~~~~
Feature engineering for the UVPM.

All features must be observable BEFORE termination — no post-disposition
data leakage. The target (totalLiquidationProceeds) is excluded from features.
"""

import logging
import numpy as np
import pandas as pd

from config import VEHICLE_TYPE_MAP

log = logging.getLogger(__name__)

# ── Canonical UVPM feature set ────────────────────────────────────────────────
UVPM_FEATURES = [
    # Vehicle identity & value
    "vehicleValueAmount",       # MSRP — depreciation base
    # "vehicleModelYear",         # vintage
    "vehicleAge",               # years since model year at reporting date
    "vehicleTypeSUV",           # segment dummies
    "vehicleTypeTruck",
    "vehicleTypeEV",
    "vehicleTypeVan",

    # Lease structure
    "originalLoanTerm",         # proxy for trim / price tier
    "seasoningFrac",            # months elapsed / original term
    "monthOnBooks",
    "remainingTermToMaturityNumber",

    # Residual anchors (lessor's own price forecasts at origination)
    "baseResidualAmount",       # pre-incentive residual
    "baseResidualPct",          # baseResidualAmount / MSRP

    # Sponsor fixed effect
    "sponsorEncoded",           # integer label per originator
]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive all engineered features from typed master_dataset fields.

    Called both during training (clean()) and at score time (predict_spot()).
    Does not touch sponsorEncoded — that requires the training-time sponsor map
    and is handled separately by clean() / UVPM._encode_sponsor().

    Parameters
    ----------
    df : pd.DataFrame
        Must contain canonical field names with correct dtypes (as produced
        by auto_abs_lease.build_master / build_dataset).

    Returns
    -------
    pd.DataFrame
        Copy of df with vehicleAge, monthOnBooks, seasoningFrac,
        baseResidualPct, vehicleType* dummies, and vehicleTypeLabel added.
    """
    df = df.copy()

    # vehicleAge: years from model year to reporting date
    if "reportingPeriodBeginningDate" in df.columns and "vehicleModelYear" in df.columns:
        df["vehicleAge"] = (
            df["reportingPeriodBeginningDate"].dt.year - df["vehicleModelYear"]
            + df["reportingPeriodBeginningDate"].dt.month / 12
        ).clip(lower=0)
    else:
        df["vehicleAge"] = np.nan

    # monthOnBooks and seasoningFrac
    if "originationDate" in df.columns and "reportingPeriodBeginningDate" in df.columns:
        df["monthOnBooks"] = (
            (df["reportingPeriodBeginningDate"].dt.to_period("M")
             - df["originationDate"].dt.to_period("M"))
            .apply(lambda x: x.n if pd.notna(x) else np.nan)
            .clip(lower=0)
        )
        df["seasoningFrac"] = df["monthOnBooks"] / df["originalLoanTerm"].clip(lower=1)
    else:
        df["monthOnBooks"] = np.nan
        df["seasoningFrac"] = np.nan

    # baseResidualPct
    if "baseResidualAmount" in df.columns and "vehicleValueAmount" in df.columns:
        df["baseResidualPct"] = (
            df["baseResidualAmount"] / df["vehicleValueAmount"].clip(lower=1)
        ).clip(0, 1)
    else:
        df["baseResidualPct"] = np.nan

    # Vehicle segment dummies from vehicleTypeCode
    vtype = (
        df["vehicleTypeCode"].astype(str)
        if "vehicleTypeCode" in df.columns
        else pd.Series("", index=df.index)
    )
    df["vehicleTypeSUV"]   = (vtype == "3").astype(int)
    df["vehicleTypeTruck"] = (vtype == "2").astype(int)
    df["vehicleTypeEV"]    = (vtype == "5").astype(int)
    df["vehicleTypeVan"]   = (vtype == "4").astype(int)
    df["vehicleTypeLabel"] = vtype.map(VEHICLE_TYPE_MAP).fillna("Other")

    return df


def build_uvpm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and NaN-fill UVPM_FEATURES from a DataFrame that already has
    derived features (vehicleAge, seasoningFrac, etc.) and sponsorEncoded.

    Parameters
    ----------
    df : pd.DataFrame
        Output of derive_features() with sponsorEncoded added.

    Returns
    -------
    pd.DataFrame
        Exactly UVPM_FEATURES columns, no NaNs.
    """
    out = df.copy()
    for col in UVPM_FEATURES:
        if col not in out.columns:
            log.warning(f"Feature '{col}' missing — filling with 0")
            out[col] = 0
        median = out[col].median()
        out[col] = out[col].fillna(median if pd.notna(median) else 0)
    return out[UVPM_FEATURES]


def get_feature_descriptions() -> dict:
    """Human-readable descriptions for each UVPM feature."""
    return {
        "vehicleValueAmount":           "MSRP at origination ($)",
        "vehicleModelYear":             "Model year of vehicle",
        "vehicleAge":                   "Vehicle age at reporting date (years)",
        "vehicleTypeSUV":               "1 if vehicle is SUV",
        "vehicleTypeTruck":             "1 if vehicle is Truck",
        "vehicleTypeEV":                "1 if vehicle is EV",
        "vehicleTypeVan":               "1 if vehicle is Van",
        "originalLoanTerm":             "Original lease term (months)",
        "seasoningFrac":                "Months elapsed / original term (0-1)",
        "monthOnBooks":                 "Months since origination",
        "remainingTermToMaturityNumber":"Months remaining until scheduled end",
        "baseResidualAmount":           "Pre-incentive residual value ($)",
        "baseResidualPct":              "Base residual / MSRP (0-1)",
        "sponsorEncoded":               "Integer label for originator/sponsor",
    }
