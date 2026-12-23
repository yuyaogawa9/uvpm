"""Paths and settings. Override the paths with environment variables."""

import os

# Built by the auto_abs_lease pipeline
MASTER_DATASET_PATH = os.environ.get(
    "MASTER_DATASET_PATH",
    os.path.expanduser("~/lease-abs-data/processed/master_dataset.parquet"),
)
# Shipped with the package
MODEL_PATH = os.environ.get("UVPM_MODEL_PATH",
                            os.path.join(os.path.dirname(__file__), "model.pkl"))

MIN_AGE, MAX_AGE = 12, 65        # vehicle age in months since the lease started
MARKET_REVERSION = 0.95          # monthly persistence of the market index gap to its average
RANDOM_STATE = 42
