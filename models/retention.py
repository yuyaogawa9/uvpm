"""
models/retention.py
~~~~~~~~~~~~~~~~~~~
Forecasts retention (auction price / MSRP) for a vehicle aged 12 to 65 months.

    logit(retention / 1.5) = vehicle curve + market index + boosted correction

  Vehicle curve       ridge: make-model, age, price, residuals, incentives, calendar month.
                      Linear in age beyond the data, so it keeps falling where sales are thin.
  Market index        one effect per maker group and month, estimated with the vehicle curve.
                      In the forecast it closes 5% of the gap to its own average each month.
  Boosted correction  LightGBM on what the vehicle curve misses.

Usage
-----
    model = RetentionModel.load()
    curve = model.forecast_curve(vehicles)        # ages 12-65, from data.retention.load_vehicles()
"""

import os

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MARKET_REVERSION, MAX_AGE, MIN_AGE, MODEL_ARTIFACTS_DIR, RANDOM_STATE

UPPER = 1.5                      # retention can exceed 1 (0.1% of sales, mostly 2021-22)
AGE_BENDS = [24, 36]             # no bend later: old sales are nearly all Nissan, which flattens other makers
THIN_AGE = 54                    # few sales from here on
START_MONTHS = 3                 # months averaged to set the latest market level
NUMERIC = ["base_residual", "residual_support", "price_to_msrp", "model_year_lag", "log_msrp"]
TREE_NUMERIC = ["age", "originalLoanTerm"] + NUMERIC
NORMAL_POINTS = np.array([-1.282, -0.524, 0.0, 0.524, 1.282])


def to_logit(retention):
    return np.log(retention / (UPPER - retention))


def from_logit(z):
    return UPPER / (1 + np.exp(-z))


class RetentionModel:
    ARTIFACT_NAME = "retention.pkl"

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, sales: pd.DataFrame) -> "RetentionModel":
        """sales: output of data.retention.auction_sales()."""
        self.last_month = int(sales["sale_month"].max())
        self.medians = sales[NUMERIC].median()
        self.known_models = pd.CategoricalDtype(sorted(sales["make_model"].unique()))
        self.known_makes = set(sales["make"])

        one_hot = lambda: OneHotEncoder(handle_unknown="ignore")
        self._vehicle = one_hot().fit(sales[["make", "make_model"]])
        self._make = one_hot().fit(sales[["make"]])
        self._season = one_hot().fit((sales["sale_month"] % 12).to_frame("season"))
        self._scale = StandardScaler().fit(sales[NUMERIC].fillna(self.medians))

        market_key = (sales["group"] + sales["sale_month"].astype(str)).to_frame("group_month")
        market = one_hot().fit(market_key)
        y = to_logit(sales["retention"].to_numpy())
        X = sp.hstack([self._design(sales), market.transform(market_key)]).tocsr()
        self._ridge = Ridge(alpha=5, solver="lsqr", tol=1e-4, max_iter=300).fit(X, y)
        residual = y - self._ridge.predict(X)

        n_vehicle = X.shape[1] - len(market.categories_[0])
        self._coef = self._ridge.coef_[:n_vehicle]
        self._set_market(sales, X[:, n_vehicle:] @ self._ridge.coef_[n_vehicle:])

        self._trees = lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.06, num_leaves=31, min_child_samples=300,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
            random_state=RANDOM_STATE, verbose=-1,
        ).fit(self._tree_features(sales), residual)
        self.noise = float(np.std(residual - self._trees.predict(self._tree_features(sales))))
        self.bands = None        # set by training.retention.calibrate_bands
        return self

    def _design(self, df: pd.DataFrame) -> sp.csr_matrix:
        """Vehicle-curve features, without the market index."""
        make = self._make.transform(df[["make"]])
        years = df["age"].to_numpy()[:, None] / 12
        return sp.hstack([
            self._vehicle.transform(df[["make", "make_model"]]),
            sp.csr_matrix(np.hstack([years] + [(years - b / 12).clip(min=0) for b in AGE_BENDS])),
            make.multiply(0.5 * (years - 3)),
            make.multiply(df["log_msrp"].to_numpy()[:, None] - 10.5),
            sp.csr_matrix(self._scale.transform(df[NUMERIC].fillna(self.medians))),
            self._season.transform((df["sale_month"] % 12).to_frame("season")),
        ]).tocsr()

    def _tree_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[TREE_NUMERIC].fillna(self.medians)
        X["age"] = X["age"].clip(upper=THIN_AGE)
        X["make_model"] = pd.Categorical(
            df["make_model"].where(df["make_model"].isin(self.known_models.categories)),
            dtype=self.known_models,
        )
        return X

    def _set_market(self, sales: pd.DataFrame, effect: np.ndarray) -> None:
        """Store the index history, latest level and long-run average of each maker group."""
        effects = sales[["group", "sale_month"]].assign(effect=effect)
        self.market_history = effects.groupby(["sale_month", "group"])["effect"].first().unstack()
        recent = effects[effects["sale_month"] > self.last_month - START_MONTHS]
        self.market_level = recent.groupby("group")["effect"].mean()
        self.market_average = effects.groupby("group")["effect"].mean()
        # EVs have no full market cycle yet, so there is no average to return to
        if "EV" in self.market_level:
            self.market_average["EV"] = self.market_level["EV"]

    # ── Predict ───────────────────────────────────────────────────────────────

    def market_path(self, months: np.ndarray) -> pd.DataFrame:
        """Market index by month (rows) and maker group (columns)."""
        ahead = pd.Series(months - self.last_month, index=months)
        level = self.market_level.reindex(self.market_average.index).fillna(self.market_average)
        gap = level - self.market_average
        path = pd.DataFrame(
            np.outer(MARKET_REVERSION ** ahead.clip(lower=0), gap) + self.market_average.to_numpy(),
            index=months, columns=gap.index,
        )
        history = self.market_history.interpolate(limit_area="inside").reindex(months)
        return history.where(ahead <= 0).combine_first(path)

    def predict(self, df: pd.DataFrame, price_shock: pd.Series | None = None) -> pd.DataFrame:
        """
        Forecast retention for rows with vehicle features plus `age` and `sale_month`.

        price_shock : log change in used-car prices against the baseline, indexed by
                      sale_month. Months not listed keep the baseline.
        """
        vehicle = (self._design(df) @ self._coef + self._ridge.intercept_
                   + self._trees.predict(self._tree_features(df)))
        path = self.market_path(np.sort(df["sale_month"].unique()))
        # Makers without auction data follow the average of the other groups
        path["OTHER"] = path.drop(columns="EV", errors="ignore").mean(axis=1)
        group = df["group"].where(df["group"].isin(path.columns), "OTHER")
        z = vehicle + path.to_numpy()[path.index.get_indexer(df["sale_month"]),
                                      path.columns.get_indexer(group)]

        # Average over the car-to-car spread: the mean price is not the price at the mean logit
        out = pd.DataFrame(
            {"retention": np.mean([from_logit(z + self.noise * p) for p in NORMAL_POINTS], axis=0)},
            index=df.index,
        )
        if self.bands is not None:
            ahead = (df["sale_month"] - self.last_month).clip(lower=1)
            for name in ["low", "high"]:
                shift = np.interp(ahead, self.bands.index, self.bands[name])
                out[f"retention_{name}"] = from_logit(z + shift)
        if price_shock is not None:
            out = out.mul(np.exp(df["sale_month"].map(price_shock).fillna(0)), axis=0)
        return out

    def forecast_curve(
        self, vehicles: pd.DataFrame, price_shock: pd.Series | None = None,
    ) -> pd.DataFrame:
        """One row per vehicle and age, 12 to 65 months, with retention and price."""
        ages = np.arange(MIN_AGE, MAX_AGE + 1)
        rows = vehicles.loc[vehicles.index.repeat(len(ages))].reset_index(drop=True)
        rows["age"] = np.tile(ages, len(vehicles))
        rows["sale_month"] = rows["start_month"] + rows["age"]
        out = pd.concat([
            rows[["assetNumber", "make_model", "vehicleValueAmount", "age"]],
            self.predict(rows, price_shock),
        ], axis=1)
        out["month"] = (pd.PeriodIndex(np.full(len(rows), "2000-01"), freq="M")
                        + rows["sale_month"].to_numpy()).to_timestamp()
        for column in [c for c in out if c.startswith("retention")]:
            out[column.replace("retention", "price")] = out[column] * out["vehicleValueAmount"]
        out["support"] = np.select(
            [~rows["make"].isin(self.known_makes),
             ~rows["make_model"].isin(self.known_models.categories),
             rows["group"] == "EV",
             rows["age"] >= THIN_AGE],
            ["no_sales_for_make", "no_sales_for_model", "ev", "few_sales_at_age"], "ok",
        )
        return out

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str | None = None) -> str:
        path = path or os.path.join(MODEL_ARTIFACTS_DIR, self.ARTIFACT_NAME)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: str | None = None) -> "RetentionModel":
        return joblib.load(path or os.path.join(MODEL_ARTIFACTS_DIR, cls.ARTIFACT_NAME))
