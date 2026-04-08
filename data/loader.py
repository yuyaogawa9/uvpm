"""
data/loader.py
~~~~~~~~~~~~~~
Loads raw ABS parquet files produced by auto_abs_lease and returns
the Return-termination subset used to train the UVPM.

All heavy I/O runs inside DuckDB — pandas is only used for the
final in-memory result so memory stays bounded regardless of
how many files exist on disk.
"""

import logging
import duckdb
import pandas as pd

from config import ABS_DATA_PATH, RETURN_CODE

log = logging.getLogger(__name__)


def load_return_terminations(
    abs_data_path: str = ABS_DATA_PATH,
) -> pd.DataFrame:
    """
    Load all Return termination rows (zeroBalanceCode == 3) from every
    parquet file under abs_data_path.

    These are the only rows where liquidationProceedsAmount is observed —
    the actual wholesale auction sale price after vehicle disposition.

    Handles multiple periods with liquidation proceeds (revisions) by:
    - Summing all liquidationProceedsAmount across periods for each asset
    - Using the minimum (earliest) reporting date where proceeds exist as sale date
    - Keeping all other asset attributes from the first occurrence

    Parameters
    ----------
    abs_data_path : str
        Root folder containing {cik}/*.parquet files.

    Returns
    -------
    pd.DataFrame
        One row per returned asset with aggregated liquidation proceeds.
    """
    log.info(f"Loading Return terminations from {abs_data_path}")

    con = duckdb.connect()
    
    # First, get all return terminations with non-zero liquidation amounts
    df = con.execute(f"""
        SELECT *
        FROM read_parquet('{abs_data_path}/**/*.parquet', union_by_name=True)
        WHERE TRY_CAST(zeroBalanceCode AS INTEGER) = {RETURN_CODE}
          AND TRY_CAST(liquidationProceedsAmount AS DOUBLE) != 0
    """).df()
    
    con.close()

    log.info(f"Loaded {len(df):,} Return termination rows (before aggregation)")

    # Convert to proper types for aggregation
    df['liquidationProceedsAmount'] = pd.to_numeric(df['liquidationProceedsAmount'], errors='coerce')
    df['reportingPeriodBeginDate'] = pd.to_datetime(df['reportingPeriodBeginDate'], errors='coerce')

    # Aggregate: sum liquidation proceeds and use earliest reporting date per asset
    # Keep first row's attributes for all other columns
    agg_dict = {'liquidationProceedsAmount': 'sum'}
    agg_dict['reportingPeriodBeginDate'] = 'min'
    
    # For all other columns, keep the first value
    for col in df.columns:
        if col not in agg_dict and col != 'assetNumber':
            agg_dict[col] = 'first'

    df = df.groupby('assetNumber', as_index=False).agg(agg_dict)

    log.info(f"After aggregation: {len(df):,} unique assets with total liquidation proceeds")
    
    return df


def load_all_active(
    abs_data_path: str = ABS_DATA_PATH,
) -> pd.DataFrame:
    """
    Load all active (non-terminated) account-months.
    Used for scoring after the UVPM is trained.

    Parameters
    ----------
    abs_data_path : str

    Returns
    -------
    pd.DataFrame
    """
    log.info(f"Loading active accounts from {abs_data_path}")

    con = duckdb.connect()
    df  = con.execute(f"""
        SELECT *
        FROM read_parquet('{abs_data_path}/**/*.parquet', union_by_name=True)
        WHERE (zeroBalanceCode IS NULL
               OR TRIM(CAST(zeroBalanceCode AS VARCHAR)) = ''
               OR TRY_CAST(zeroBalanceCode AS INTEGER) = 0)
    """).df()
    con.close()

    log.info(f"Loaded {len(df):,} active account-month rows")
    return df


def load_full_panel(
    abs_data_path: str = ABS_DATA_PATH,
) -> pd.DataFrame:
    """
    Load every row — active and terminated.
    Useful for exploratory analysis and champion model notebook.
    """
    log.info(f"Loading full panel from {abs_data_path}")

    con = duckdb.connect()
    df  = con.execute(f"""
        SELECT *
        FROM read_parquet('{abs_data_path}/**/*.parquet', union_by_name=True)
    """).df()
    con.close()

    log.info(f"Loaded {len(df):,} total rows")
    return df
