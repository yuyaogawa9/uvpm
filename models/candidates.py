"""
models/candidates.py
~~~~~~~~~~~~~~~~~~~~
All UVPM candidate models for the champion comparison.

Each class wraps a sklearn-compatible estimator and implements the
BaseVehiclePriceModel interface so the notebook can compare them uniformly.

Candidates
----------
- LinearRegressionModel      : baseline / interpretability benchmark
- RidgeModel                 : regularised linear, handles multicollinearity
- RandomForestModel          : non-parametric ensemble
- XGBoostModel               : gradient boosting (primary candidate)
- LightGBMModel              : gradient boosting, faster on large datasets
- ElasticNetModel            : sparse linear model
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

from models.base import BaseVehiclePriceModel


# ── Linear Regression ─────────────────────────────────────────────────────────

class LinearRegressionModel(BaseVehiclePriceModel):
    name = "Linear Regression"

    def __init__(self):
        self._model = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    LinearRegression()),
        ])

    def fit(self, X_train, y_train, X_val, y_val):
        self._model.fit(X_train, y_train)

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── Ridge ─────────────────────────────────────────────────────────────────────

class RidgeModel(BaseVehiclePriceModel):
    name = "Ridge Regression"

    def __init__(self, alpha=10.0):
        self._model = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    Ridge(alpha=alpha)),
        ])

    def fit(self, X_train, y_train, X_val, y_val):
        self._model.fit(X_train, y_train)

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── ElasticNet ────────────────────────────────────────────────────────────────

class ElasticNetModel(BaseVehiclePriceModel):
    name = "ElasticNet"

    def __init__(self, alpha=1.0, l1_ratio=0.5):
        self._model = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)),
        ])

    def fit(self, X_train, y_train, X_val, y_val):
        self._model.fit(X_train, y_train)

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── Random Forest ─────────────────────────────────────────────────────────────

class RandomForestModel(BaseVehiclePriceModel):
    name = "Random Forest"

    def __init__(self, n_estimators=300, max_depth=10, random_state=42):
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=random_state,
        )

    def fit(self, X_train, y_train, X_val, y_val):
        self._model.fit(X_train, y_train)

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── XGBoost ───────────────────────────────────────────────────────────────────

class XGBoostModel(BaseVehiclePriceModel):
    name = "XGBoost"

    def __init__(self, **kwargs):
        params = dict(
            objective="reg:squarederror",
            eval_metric="mae",
            n_estimators=600,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.80,
            colsample_bytree=0.75,
            min_child_weight=10,
            reg_lambda=2.0,
            n_jobs=-1,
            early_stopping_rounds=40,
            random_state=42,
        )
        params.update(kwargs)
        self._params = params
        self._model  = None

    def fit(self, X_train, y_train, X_val, y_val):
        es = self._params.get("early_stopping_rounds")
        xgb_params = {k: v for k, v in self._params.items() if k != "early_stopping_rounds"}
        self._model = xgb.XGBRegressor(**xgb_params)
        fit_kwargs = dict(eval_set=[(X_val, y_val)], verbose=False)
        if es:
            fit_kwargs["early_stopping_rounds"] = es
        self._model.fit(X_train, y_train, **fit_kwargs)

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── LightGBM ──────────────────────────────────────────────────────────────────

class LightGBMModel(BaseVehiclePriceModel):
    name = "LightGBM"

    def __init__(self, **kwargs):
        params = dict(
            objective="regression",
            metric="mae",
            n_estimators=600,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.80,
            colsample_bytree=0.75,
            min_child_samples=20,
            reg_lambda=2.0,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            early_stopping_rounds=40,
        )
        params.update(kwargs)
        self._params = params
        self._model  = None

    def fit(self, X_train, y_train, X_val, y_val):
        es = self._params.get("early_stopping_rounds", 40)
        lgb_params = {k: v for k, v in self._params.items() if k != "early_stopping_rounds"}
        callbacks = [lgb.log_evaluation(period=-1)]
        if es:
            callbacks.insert(0, lgb.early_stopping(es, verbose=False))
        self._model = lgb.LGBMRegressor(**lgb_params)
        self._model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )

    def predict(self, X):
        return self._model.predict(X).clip(min=0)

    def save(self, path):
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path):
        obj = cls(); obj._model = joblib.load(path); return obj


# ── Registry ──────────────────────────────────────────────────────────────────
# All candidates available to the champion notebook
ALL_CANDIDATES = [
    LinearRegressionModel,
    RidgeModel,
    ElasticNetModel,
    RandomForestModel,
    XGBoostModel,
    LightGBMModel,
]
