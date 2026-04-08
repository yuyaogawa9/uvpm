"""
models/base.py
~~~~~~~~~~~~~~
Abstract base class every UVPM candidate must implement.
Enforces a consistent fit / predict / evaluate / save / load interface
so the champion notebook can compare models without knowing their internals.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EvalMetrics:
    mae:  float
    rmse: float
    mape: float
    r2:   float

    def __str__(self):
        return (
            f"MAE=${self.mae:,.0f}  "
            f"RMSE=${self.rmse:,.0f}  "
            f"MAPE={self.mape:.2%}  "
            f"R²={self.r2:.4f}"
        )


class BaseVehiclePriceModel(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name shown in champion comparison."""
        ...

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame, y_train: pd.Series,
        X_val:   pd.DataFrame, y_val:   pd.Series,
    ) -> None: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Returns 1-D array of predicted prices (same length as X)."""
        ...

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> EvalMetrics:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        preds = self.predict(X)
        y_arr = y.values
        mae   = mean_absolute_error(y_arr, preds)
        rmse  = np.sqrt(mean_squared_error(y_arr, preds))
        mape  = np.mean(np.abs((y_arr - preds) / np.clip(y_arr, 1, None)))
        r2    = r2_score(y_arr, preds)
        return EvalMetrics(mae=mae, rmse=rmse, mape=mape, r2=r2)

    @abstractmethod
    def save(self, path: str) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "BaseVehiclePriceModel": ...
