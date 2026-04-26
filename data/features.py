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
    "vehicleValueAmount",               # MSRP — depreciation base
    "vehicleAge",                       # years since model year at reporting date
    "vehicleTypeSUV",                   # segment dummies (sedan/other = all zeros, baseline)
    "vehicleTypeTruck",

    # Vehicle identity (label-encoded)
    "vehicleModelEncoded",              # model-specific demand & depreciation curve
    "vehicleManufacturerEncoded",       # brand premium beyond sponsor

    # Lease structure
    "originalLoanTerm",                 # proxy for trim / price tier
    "seasoningFrac",                    # months elapsed / original term
    "monthOnBooks",
    "remainingTermToMaturityNumber",

    # Residual anchors (lessor's own price forecasts at origination)
    "baseResidualAmount",               # pre-incentive residual
    "baseResidualPct",                  # baseResidualAmount / MSRP
    "contractResidualAmount",           # lessee buyout price — direct price anchor
    "contractResidualPct",              # contractResidualAmount / MSRP
    "residualEnhancement",              # (contractResidual − baseResidual) / MSRP

    # Obligor / lessee
    "obligorCreditScore",               # credit quality at origination (median-filled)
    "obligorGeoEncoded",                # regional used-car market (label-encoded)

    # Sponsor fixed effect
    "sponsorEncoded",                   # integer label per originator
]


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive all engineered features from typed master_dataset fields.

    Called both during training (clean()) and at score time (predict_spot()).
    Does not touch sponsorEncoded, vehicleModelEncoded, vehicleManufacturerEncoded,
    or obligorGeoEncoded — those require training-time label maps and are applied
    separately by clean() / UVPM._apply_encodings().

    Parameters
    ----------
    df : pd.DataFrame
        Must contain canonical field names with correct dtypes (as produced
        by auto_abs_lease.build_master / build_dataset).

    Returns
    -------
    pd.DataFrame
        Copy of df with all derived numeric/binary features added.
    """
    df = df.copy()

    # Resolve the reference date: panel data has reportingPeriodBeginningDate per row;
    # master_dataset uses latestReportingDate (last period observed for the account).
    ref_date = None
    for _col in ("reportingPeriodBeginningDate", "latestReportingDate"):
        if _col in df.columns:
            ref_date = df[_col]
            break

    # vehicleAge: years from model year to reference date
    if ref_date is not None and "vehicleModelYear" in df.columns:
        df["vehicleAge"] = (
            ref_date.dt.year - df["vehicleModelYear"]
            + ref_date.dt.month / 12
        ).clip(lower=0)
    else:
        df["vehicleAge"] = np.nan

    # monthOnBooks and seasoningFrac
    if ref_date is not None and "originationDate" in df.columns:
        df["monthOnBooks"] = (
            (ref_date.dt.to_period("M")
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

    # contractResidualPct
    if "contractResidualAmount" in df.columns and "vehicleValueAmount" in df.columns:
        df["contractResidualPct"] = (
            df["contractResidualAmount"] / df["vehicleValueAmount"].clip(lower=1)
        ).clip(0, 1)
    else:
        df["contractResidualPct"] = np.nan

    # residualEnhancement = (contract − base) / MSRP; positive = manufacturer subsidy
    if all(c in df.columns for c in ["contractResidualAmount", "baseResidualAmount", "vehicleValueAmount"]):
        df["residualEnhancement"] = (
            (df["contractResidualAmount"] - df["baseResidualAmount"])
            / df["vehicleValueAmount"].clip(lower=1)
        ).clip(-0.5, 0.5)
    else:
        df["residualEnhancement"] = np.nan

    # subventedFlag
    if "subvented" in df.columns:
        df["subventedFlag"] = (df["subvented"].astype(str).str.upper() == "Y").astype(int)
    else:
        df["subventedFlag"] = 0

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
    derived features and all encoding columns applied.

    Parameters
    ----------
    df : pd.DataFrame
        Output of derive_features() with all encoded columns added.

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
        "vehicleValueAmount":             "MSRP at origination ($)",
        "vehicleAge":                     "Vehicle age at reporting date (years)",
        "vehicleTypeSUV":                 "1 if vehicle is SUV (sedan/other = baseline with all zeros)",
        "vehicleTypeTruck":               "1 if vehicle is Truck",
        "vehicleModelEncoded":            "Label-encoded vehicle model name",
        "vehicleManufacturerEncoded":     "Label-encoded vehicle manufacturer",
        "originalLoanTerm":               "Original lease term (months)",
        "seasoningFrac":                  "Months elapsed / original term (0-1)",
        "monthOnBooks":                   "Months since origination",
        "remainingTermToMaturityNumber":  "Months remaining until scheduled end",
        "baseResidualAmount":             "Pre-incentive residual value ($)",
        "baseResidualPct":                "Base residual / MSRP (0-1)",
        "contractResidualAmount":         "Lessee buyout price at maturity ($)",
        "contractResidualPct":            "Contract residual / MSRP (0-1)",
        "residualEnhancement":            "(Contract residual − base residual) / MSRP",
        "obligorCreditScore":             "Lessee credit score at origination",
        "obligorGeoEncoded":              "Label-encoded lessee state/region",
        "sponsorEncoded":                 "Integer label for originator/sponsor",
    }
