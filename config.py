"""
config.py
~~~~~~~~~
Central configuration for the UVPM project.
All paths and tunable parameters live here.
Override via environment variables where noted.
"""

import os

# ── Data source ───────────────────────────────────────────────────────────────
# Master dataset produced by auto_abs_lease build_master.py
MASTER_DATASET_PATH = os.environ.get(
    "MASTER_DATASET_PATH",
    os.path.expanduser("~/lease-abs-data/processed/master_dataset.parquet"),
)

# Kept for backward-compatibility; no longer used in training
ABS_DATA_PATH = os.environ.get(
    "ABS_DATA_PATH",
    "/Users/yuyaogawa/lease-abs-data/raw",
)

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUTS_DIR         = os.path.join(os.path.dirname(__file__), "outputs")
MODEL_ARTIFACTS_DIR = os.path.join(OUTPUTS_DIR, "model_artifacts")

# ── Target field ──────────────────────────────────────────────────────────────
TARGET_COL = "liquidationProceedsAmount"

# ── Training filter ───────────────────────────────────────────────────────────
# Only Return terminations (zeroBalanceCode == 3) have observed auction prices
RETURN_CODE = 3

# Retention rate = totalLiquidationProceeds / vehicleValueAmount.
# Rows outside [MIN_RETENTION_RATE, MAX_RETENTION_RATE] are extreme outliers
# (data errors or unusual dispositions) and are dropped from training.
MIN_RETENTION_RATE = float(os.environ.get("MIN_RETENTION_RATE", "0.15"))
MAX_RETENTION_RATE = float(os.environ.get("MAX_RETENTION_RATE", "1.00"))

# ── Train / val / test split ──────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
VAL_SIZE     = 0.15

# ── Vehicle type code → label mapping ─────────────────────────────────────────
VEHICLE_TYPE_MAP = {
    "1": "Sedan",
    "2": "Truck",
    "3": "SUV",
    "4": "Van",
    "5": "EV",
    "6": "Coupe",
    "7": "Convertible",
    "8": "Wagon",
}

# ── Retention forecast model (models/retention.py) ────────────────────────────
MIN_AGE, MAX_AGE = 12, 65        # vehicle age in months since origination
MARKET_REVERSION = 0.95          # monthly persistence of the market index gap to its average
