"""
data/features.py
~~~~~~~~~~~~~~~~
Feature engineering for the UVPM.

All features must be observable BEFORE termination — no post-disposition
data leakage. The target (liquidationProceedsAmount) is excluded from features.
"""

import logging
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ── Canonical UVPM feature set ────────────────────────────────────────────────
# These are the features passed to every model in the champion comparison
# and used by the final production UVPM.
UVPM_FEATURES = [
    # Vehicle identity & value
    "vehicleValueAmount",       # MSRP — depreciation base
    "vehicleModelYear",         # vintage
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


def build_uvpm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure all UVPM_FEATURES are present and finite.
    Fills missing values with column medians (fit on training set).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from data/cleaner.py

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly UVPM_FEATURES columns, no NaNs.
    """
    out = df.copy()

    # Fill any remaining NaNs with column medians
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
