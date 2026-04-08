"""
config.py
~~~~~~~~~
Central configuration for the UVPM project.
All paths and tunable parameters live here.
Override via environment variables where noted.
"""

import os

# ── Data source ───────────────────────────────────────────────────────────────
# Root folder containing {cik}/*.parquet written by auto_abs_lease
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
