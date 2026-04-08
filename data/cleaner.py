"""
data/cleaner.py
~~~~~~~~~~~~~~~
Cleans raw ABS parquet data for UVPM training:
  - Renames field variants across sponsors to canonical names
  - Casts to correct dtypes
  - Derives vehicle age and segment dummies
  - Drops rows with missing target or key features
  - Encodes sponsor as an integer label
"""

import logging
import numpy as np
import pandas as pd

from config import TARGET_COL, VEHICLE_TYPE_MAP

log = logging.getLogger(__name__)

# ── Field rename map ──────────────────────────────────────────────────────────
# Different sponsors use slightly different XML field names.
# Map all variants to a single canonical name.
RENAME_MAP = {
    # Origination
    "acquisitionCost":               "originalLoanAmount",
    "originalLeaseTermNumber":       "originalLoanTerm",
    "scheduledTerminationDate":      "loanMaturityDate",
    # Residual
    "baseResidualValue":             "baseResidualAmount",
    "contractResidualValue":         "contractResidualAmount",
    # Lessee
    "lesseeCreditScore":             "obligorCreditScore",
    "lesseeGeographicLocation":      "obligorGeographicLocation",
    # Termination
    "liquidationProceedsAmount":     "avgLiquidationAmount",
    # Note: Do NOT rename terminationIndicator -> zeroBalanceCode as zeroBalanceCode already exists
    # Dates
    "reportingPeriodBeginDate":      "reportingPeriodBeginningDate",
    "reportingPeriodEndDate":        "reportingPeriodEndingDate",
}

NUMERIC_COLS = [
    "originalLoanAmount",
    "originalLoanTerm",
    "vehicleModelYear",
    "vehicleValueAmount",
    "baseResidualAmount",
    "contractResidualAmount",
    "obligorCreditScore",
    "paymentToIncomePercentage",
    "remainingTermToMaturityNumber",
    "reportingPeriodBeginningLoanBalanceAmount",
    "scheduledPrincipalAmount",
    "scheduledInterestAmount",
    "totalActualAmountPaid",
    "avgLiquidationAmount",
    "zeroBalanceCode",
    "currentDelinquencyStatus",
]

DATE_COLS = [
    "reportingPeriodBeginningDate",
    "reportingPeriodEndingDate",
    "originationDate",
    "loanMaturityDate",
    "zeroBalanceEffectiveDate",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for UVPM training data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from data/loader.py

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for feature engineering.
    """
    df = df.copy()
    log.info(f"Cleaning {len(df):,} rows, {len(df.columns)} columns")
    
    # Check for duplicate or problematic column names
    if df.columns.duplicated().any():
        log.warning(f"Duplicate columns detected: {df.columns[df.columns.duplicated()].tolist()}")
        df.columns = df.columns.map(lambda x: x if not isinstance(x, tuple) else x[0])

    # ── 1. Rename field variants ───────────────────────────────────────────────
    df = df.rename(columns={k: v for k, v in RENAME_MAP.items() if k in df.columns})
    
    # Drop columns that are not needed (variants we chose not to use)
    if "terminationIndicator" in df.columns:
        df = df.drop(columns=["terminationIndicator"])

    # ── 2. Replace empty strings with NaN ────────────────────────────────────
    df = df.replace("", np.nan)

    # ── 3. Cast numeric columns ───────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if col in df.columns:
            try:
                # Ensure we're actually working with a Series, not something else
                series_val = df[col]
                if not isinstance(series_val, pd.Series):
                    log.error(f"Column {col} is not a Series: {type(series_val)}")
                    df[col] = np.nan
                    continue
                # Check if ndim is correct
                if series_val.ndim != 1:
                    log.error(f"Column {col} has ndim={series_val.ndim}, expected 1")
                    df[col] = np.nan
                    continue
                df[col] = pd.to_numeric(series_val, errors="coerce")
            except Exception as e:
                log.warning(f"Failed to convert {col} to numeric: {type(e).__name__}: {e}")
                df[col] = np.nan

    # ── 4. Cast date columns ──────────────────────────────────────────────────
    for col in DATE_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")

    # ── 5. Derive vehicle age ─────────────────────────────────────────────────
    if "reportingPeriodBeginningDate" in df.columns and "vehicleModelYear" in df.columns:
        df["vehicleAge"] = (
            df["reportingPeriodBeginningDate"].dt.year - df["vehicleModelYear"]
            + df["reportingPeriodBeginningDate"].dt.month / 12
        ).clip(lower=0)
    else:
        df["vehicleAge"] = np.nan

    # ── 6. Derive month on books ──────────────────────────────────────────────
    if "originationDate" in df.columns and "reportingPeriodBeginningDate" in df.columns:
        df["monthOnBooks"] = (
            (df["reportingPeriodBeginningDate"].dt.to_period("M") -
             df["originationDate"].dt.to_period("M"))
            .apply(lambda x: x.n if pd.notna(x) else np.nan)
            .clip(lower=0)
        )
        df["seasoningFrac"] = df["monthOnBooks"] / df["originalLoanTerm"].clip(lower=1)
    else:
        df["monthOnBooks"]  = np.nan
        df["seasoningFrac"] = np.nan

    # ── 7. Derived residual fields ────────────────────────────────────────────
    df["baseResidualPct"] = (
        df["baseResidualAmount"] / df["vehicleValueAmount"].clip(lower=1)
    ).clip(0, 1)

    # ── 8. Vehicle segment dummies ────────────────────────────────────────────
    vtype = df["vehicleTypeCode"].astype(str) if "vehicleTypeCode" in df.columns else pd.Series("", index=df.index)
    df["vehicleTypeSUV"]   = (vtype == "3").astype(int)
    df["vehicleTypeTruck"] = (vtype == "2").astype(int)
    df["vehicleTypeEV"]    = (vtype == "5").astype(int)
    df["vehicleTypeVan"]   = (vtype == "4").astype(int)
    df["vehicleTypeLabel"] = vtype.map(VEHICLE_TYPE_MAP).fillna("Other")

    # ── 9. Sponsor label encoding ─────────────────────────────────────────────
    if "originatorName" in df.columns:
        df["sponsor"] = df["originatorName"].str.strip().str.lower().fillna("unknown")
    elif "cik" in df.columns:
        df["sponsor"] = df["cik"].astype(str)
    else:
        df["sponsor"] = "unknown"

    sponsors = sorted(df["sponsor"].unique())
    sponsor_map = {s: i for i, s in enumerate(sponsors)}
    df["sponsorEncoded"] = df["sponsor"].map(sponsor_map).fillna(-1).astype(int)

    # ── 10. Deduplicate ───────────────────────────────────────────────────────
    # Keep first occurrence of each unique (assetNumber, reportingPeriodBeginningDate) pair
    if "assetNumber" in df.columns and "reportingPeriodBeginningDate" in df.columns:
        before = len(df)
        df = df.drop_duplicates(
            subset=["assetNumber", "reportingPeriodBeginningDate"],
            keep="first"
        )
        log.info(f"Dropped {before - len(df):,} duplicate rows")
    else:
        log.warning("Cannot deduplicate: assetNumber or reportingPeriodBeginningDate not found")



    # ── 11. Drop rows missing target ──────────────────────────────────────────
    # Note: liquidationProceedsAmount gets renamed to avgLiquidationAmount
    target_col = "avgLiquidationAmount" if "avgLiquidationAmount" in df.columns else TARGET_COL
    if target_col not in df.columns:
        log.error(f"Target column {target_col} not found in dataframe!")
        return df, sponsor_map
    
    before = len(df)
    df = df[df[target_col].notna() & (df[target_col] > 0)]
    log.info(f"Dropped {before - len(df):,} rows with missing/zero target")

    log.info(f"Clean complete — {len(df):,} rows, {len(df.columns)} columns")
    return df, sponsor_map
