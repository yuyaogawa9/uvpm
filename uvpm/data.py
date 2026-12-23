"""
Prepares master_dataset.parquet for the model.

  load_vehicles()  one row per vehicle, with model features
  auction_sales()  the subset with a genuine, fully posted auction price
"""

import duckdb
import numpy as np
import pandas as pd

from uvpm.config import MASTER_DATASET_PATH, MAX_AGE, MIN_AGE

# Makers with observed auction sales, grouped by who sets the incentives
MAKER_GROUPS = {
    "CHEVROLET": "GM", "GMC": "GM", "BUICK": "GM", "CADILLAC": "GM",
    "NISSAN": "NISSAN", "INFINITI": "NISSAN",
    "FORD": "FORD", "LINC": "FORD", "LINCOLN": "FORD",
    "TOYOTA": "TOYOTA", "SCION": "TOYOTA",
    "VOLKSWAGEN": "VW", "AUDI": "VW",
}
EV_NAMES = r"\bEV\b|EUV|LYRIQ|MACH|TRON|ID\.4|LEAF|ARIYA|LIGHTNING|BZ4X"
RETENTION_RANGE = (0.15, 1.5)    # outside this a price is a partial posting or an error
NISSAN_PRICES_START = pd.Timestamp("2018-09-01")

# The same vehicle is often filed under two trusts, hence GROUP BY. The two can disagree on
# status (one stops reporting before the sale), so the most informative one is used.
STATUS_PRIORITY = ["returned", "payoff", "repossessed", "other_termination", "prepaid_matured",
                   "repurchased", "active", "terminated_no_code", "pool_artifact"]
VEHICLE_SQL = f"""
SELECT assetNumber, vehicleManufacturerName, vehicleModelName, vehicleModelYear,
       vehicleValueAmount, originalLoanTerm,
       date_trunc('month', originationDate) AS originationDate,
       arg_min(status, list_position({STATUS_PRIORITY}, status)) AS status,
       min(terminationDate) AS terminationDate,
       max(baseResidualAmount) AS baseResidualAmount,
       max(contractResidualAmount) AS contractResidualAmount,
       max(originalLoanAmount) AS originalLoanAmount,
       max(totalLiquidationProceeds) AS totalLiquidationProceeds
FROM read_parquet(?)
WHERE vehicleValueAmount BETWEEN 10000 AND 200000
  AND originationDate IS NOT NULL AND originalLoanTerm > 0
GROUP BY ALL
ORDER BY ALL
"""


def month_number(dates: pd.Series) -> pd.Series:
    """Months since January 2000."""
    return (dates.dt.year - 2000) * 12 + dates.dt.month - 1


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features. All are known when the lease is written."""
    df = df.copy()
    msrp = df["vehicleValueAmount"]
    contract = (df["contractResidualAmount"] / msrp).where(lambda x: x.between(0.1, 1))
    base = (df["baseResidualAmount"] / msrp).where(lambda x: x.between(0.1, 1))
    base = base.fillna(contract - (contract - base).median())
    start = df["originationDate"]

    df["make"] = df["vehicleManufacturerName"].fillna("").str.strip().str.upper()
    model = df["vehicleModelName"].fillna("").str.strip().str.upper()
    df["make_model"] = df["make"] + " " + model
    df["group"] = df["make"].map(MAKER_GROUPS).mask(model.str.contains(EV_NAMES), "EV")
    df["start_month"] = month_number(start)
    df["log_msrp"] = np.log(msrp)
    df["base_residual"] = base
    # Incentives: residual support, and price paid relative to MSRP
    df["residual_support"] = (contract - base).clip(-0.1, 0.4)
    df["price_to_msrp"] = (df["originalLoanAmount"] / msrp).clip(0.4, 1.3)
    df["model_year_lag"] = (start.dt.year + (start.dt.month - 1) / 12
                            - df["vehicleModelYear"]).clip(-1, 2)
    return df


def load_vehicles(path: str = MASTER_DATASET_PATH) -> pd.DataFrame:
    """One row per vehicle, with model features."""
    return add_features(duckdb.execute(VEHICLE_SQL, [path]).df())


def auction_sales(vehicles: pd.DataFrame) -> pd.DataFrame:
    """Returned vehicles with a genuine auction price, plus age, sale_month and retention."""
    df = vehicles[(vehicles["status"] == "returned") & vehicles["group"].notna()].copy()
    df["sale_month"] = month_number(df["terminationDate"])
    df["age"] = df["sale_month"] - df["start_month"]
    df["retention"] = df["totalLiquidationProceeds"] / df["vehicleValueAmount"]
    # VW/Audi code some buyouts as returns: the "sale price" is exactly the contract residual
    is_buyout = (df["totalLiquidationProceeds"] - df["contractResidualAmount"]).abs() < 1
    # Proceeds are still being posted in the latest filing month
    is_posted = df["sale_month"] < df["sale_month"].max()
    # Nissan's proceeds in the first filings are about a third of a normal price
    is_wrong = (df["group"] == "NISSAN") & (df["terminationDate"] < NISSAN_PRICES_START)
    keep = (~is_buyout & is_posted & ~is_wrong & df["age"].between(MIN_AGE, MAX_AGE)
            & df["retention"].between(*RETENTION_RANGE))
    return df[keep].reset_index(drop=True)
