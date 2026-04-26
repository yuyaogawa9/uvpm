"""
data/loader.py
~~~~~~~~~~~~~~
Loads data from the intermediate master_dataset.parquet produced by
auto_abs_lease.build_master.  All cleaning and type-casting is already
done upstream; this module only selects the right rows.
"""

import logging
import pandas as pd

from config import MASTER_DATASET_PATH, RETURN_CODE

log = logging.getLogger(__name__)


def load_training_data(
    master_dataset_path: str = MASTER_DATASET_PATH,
) -> pd.DataFrame:
    """
    Load returned accounts from master_dataset.parquet for UVPM training.

    Filters to:
      - status == 'returned'  (zeroBalanceCode == 3, vehicle sent to auction)
      - totalLiquidationProceeds is present and positive

    Returns
    -------
    pd.DataFrame
        One row per returned account.  Fields are already typed and canonical.
    """
    df = pd.read_parquet(master_dataset_path)

    mask = (
        (df["status"] == "returned")
        & df["totalLiquidationProceeds"].notna()
        & (df["totalLiquidationProceeds"] > 0)
    )
    out = df[mask].copy()
    log.info(
        f"Loaded {len(out):,} returned accounts from {master_dataset_path} "
        f"(of {len(df):,} total)"
    )
    return out


def load_scoring_data(
    master_dataset_path: str = MASTER_DATASET_PATH,
) -> pd.DataFrame:
    """
    Load all accounts from master_dataset.parquet for UVPM scoring.

    Returns
    -------
    pd.DataFrame
        All accounts — active, returned, and other terminations.
    """
    df = pd.read_parquet(master_dataset_path)
    log.info(f"Loaded {len(df):,} accounts for scoring from {master_dataset_path}")
    return df
