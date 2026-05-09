"""
training/train.py
~~~~~~~~~~~~~~~~~
Standalone script to train the production UVPM from master_dataset.parquet.

Usage
-----
    python -m training.train
    python -m training.train --model xgboost
    python -m training.train --model lightgbm --master-dataset-path /path/to/master_dataset.parquet
"""

import argparse
import importlib
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import joblib
from sklearn.model_selection import GroupShuffleSplit

from config import (
    MASTER_DATASET_PATH, MODEL_ARTIFACTS_DIR,
    RANDOM_STATE, TEST_SIZE, VAL_SIZE,
)
from data.loader   import load_training_data
from data.cleaner  import clean
from data.features import build_uvpm_features
from models.uvpm   import UVPM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "linear":        "models.candidates.LinearRegressionModel",
    "ridge":         "models.candidates.RidgeModel",
    "elasticnet":    "models.candidates.ElasticNetModel",
    "rf":            "models.candidates.RandomForestModel",
    "xgboost":       "models.candidates.XGBoostModel",
    "lightgbm":      "models.candidates.LightGBMModel",
    "gam_xgb_stack": "models.gam_xgb_stack.GAMXGBStack",
}


def import_model_cls(name: str):
    module_path, cls_name = MODEL_REGISTRY[name].rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def split_by_account(df, X, y, test_size):
    # Use (cik, assetNumber) as the group key — assetNumber is unique within a
    # CIK but may collide across CIKs (different trusts).
    groups = df["cik"].astype(str) + "|" + df["assetNumber"].astype(str)
    spl = GroupShuffleSplit(1, test_size=test_size, random_state=RANDOM_STATE)
    tr, te = next(spl.split(df, groups=groups))
    return (X.iloc[tr], y.iloc[tr], df.iloc[tr],
            X.iloc[te], y.iloc[te], df.iloc[te])


def run(model_name: str = "rf", master_dataset_path: str = MASTER_DATASET_PATH):
    log.info(f"Training UVPM with model={model_name}")

    # ── Load & prepare ────────────────────────────────────────────────────────
    raw                  = load_training_data(master_dataset_path)
    df, encoding_maps    = clean(raw)

    # ── Features & target ─────────────────────────────────────────────────────
    X_all = build_uvpm_features(df)
    y_all = df["totalLiquidationProceeds"]

    # ── Split ─────────────────────────────────────────────────────────────────
    X_tv, y_tv, df_tv, X_test, y_test, _ = split_by_account(df, X_all, y_all, TEST_SIZE)
    X_train, y_train, _, X_val, y_val, _ = split_by_account(df_tv, X_tv, y_tv, VAL_SIZE)
    log.info(f"Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,}")

    # ── Train ─────────────────────────────────────────────────────────────────
    ModelCls = import_model_cls(model_name)
    model    = ModelCls()
    log.info(f"Fitting {model.name}...")
    model.fit(X_train, y_train, X_val, y_val)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics = model.evaluate(X_test, y_test)
    log.info(f"Test metrics: {metrics}")

    # ── Retrain on full dataset for production artifact ───────────────────────
    # The split run gave us honest test metrics; now use all data so the
    # production model sees every example.  For gradient-boosting models we
    # pin n_estimators to the best round found during the split run and
    # disable early stopping (val is now inside the training fold).
    log.info("Retraining champion on full dataset for production artifact...")
    prod_model = ModelCls()

    # For stacking models that wrap sub-models (e.g. GAMXGBStack), fall back
    # to the inner XGBoost model when _model is not a direct attribute.
    inner = getattr(model, "_model", None)
    if inner is None and hasattr(model, "_xgb"):
        inner = getattr(model._xgb, "_model", None)
    best_n = getattr(inner, "best_iteration", None) or getattr(inner, "best_iteration_", None)
    if best_n is not None and hasattr(prod_model, "_params"):
        prod_model._params["n_estimators"]        = int(best_n) + 1
        prod_model._params["early_stopping_rounds"] = 0  # disables for both XGBoost and LightGBM

    prod_model.fit(X_all, y_all, X_val, y_val)

    # ── Save artifacts ────────────────────────────────────────────────────────
    os.makedirs(MODEL_ARTIFACTS_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_ARTIFACTS_DIR, f"uvpm_{model_name}.pkl")
    prod_model.save(model_path)
    log.info(f"Model saved → {model_path}")

    encoding_maps_path = os.path.join(MODEL_ARTIFACTS_DIR, "encoding_maps.pkl")
    joblib.dump(encoding_maps, encoding_maps_path)
    log.info(f"Encoding maps saved → {encoding_maps_path}")

    uvpm = UVPM.from_champion(model_path, encoding_maps)
    uvpm_path = uvpm.save()
    log.info(f"Production UVPM saved → {uvpm_path}")

    log.info("─" * 50)
    log.info(f"Done. Champion: {model.name}")
    log.info(f"  MAE  = ${metrics.mae:,.0f}")
    log.info(f"  RMSE = ${metrics.rmse:,.0f}")
    log.info(f"  MAPE = {metrics.mape:.2%}")
    log.info(f"  R²   = {metrics.r2:.4f}")
    log.info("─" * 50)

    return uvpm, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train UVPM from master_dataset.parquet")
    parser.add_argument("--model", default="xgboost", choices=sorted(MODEL_REGISTRY.keys()))
    parser.add_argument("--master-dataset-path", default=MASTER_DATASET_PATH)
    args = parser.parse_args()
    run(args.model, args.master_dataset_path)
