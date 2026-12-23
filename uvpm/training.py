"""
Backtest, train and score the model.

    python -m uvpm.training train    # backtest, fit on all sales, save the artifact
    python -m uvpm.training score --out curves.parquet    # ages 12-65, active leases

The backtest repeats what production does: stand at a past month, train only on earlier
sales, and forecast the sales of the next 48 months.
"""

import argparse
import logging

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb

from uvpm.config import MASTER_DATASET_PATH, RANDOM_STATE
from uvpm.data import auction_sales, load_vehicles
from uvpm.model import NUMERIC, RetentionModel, from_logit, to_logit

log = logging.getLogger(__name__)

FIRST_ORIGIN = 240               # January 2020, in months since January 2000
ORIGIN_STEP = 6
HORIZON = 48
TRAIN_SAMPLE, TEST_SAMPLE = 200_000, 40_000    # per origin; more rows barely change the errors
HORIZON_EDGES = [0, 3, 6, 12, 18, 24, 36, 48]
BAND = (0.05, 0.95)
SCORE_CHUNK = 20_000             # vehicles
MAX_WORSE_THAN_XGB = 1.0         # release gate: ratio of errors, every horizon up to 24 months
MAX_BIAS = 0.03                  # release gate: average error over origins since 2022
RECENT_ORIGIN = 264              # January 2022


def _sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.sample(min(len(df), n), random_state=RANDOM_STATE)


def _xgboost_benchmark(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The approach this model replaced: XGBoost on dollars, no market input."""
    codes = {name: i for i, name in enumerate(sorted(train["make_model"].unique()))}
    def features(df):
        X = df[["age", "originalLoanTerm", "vehicleValueAmount"] + NUMERIC].copy()
        return X.assign(make_model=df["make_model"].map(codes).fillna(-1))
    model = xgb.XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.75,
        min_child_weight=10, reg_lambda=2, random_state=RANDOM_STATE,
    ).fit(features(train), train["totalLiquidationProceeds"])
    return model.predict(features(test)).clip(min=0) / test["vehicleValueAmount"].to_numpy()


def _forecast_from(origin: int, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    model = RetentionModel().fit(train)
    return test[["sale_month", "age", "make", "group", "retention",
                 "vehicleValueAmount", "base_residual"]].assign(
        origin=origin,
        ahead=test["sale_month"] - origin,
        forecast=model.predict(test)["retention"],
        xgboost=_xgboost_benchmark(train, test),
    )


def backtest(sales: pd.DataFrame) -> pd.DataFrame:
    """Forecast against actual retention, one row per sampled sale and origin."""
    origins = range(FIRST_ORIGIN, int(sales["sale_month"].max()) - 2, ORIGIN_STEP)
    results = []
    for origin in origins:
        train = _sample(sales[sales["sale_month"] <= origin], TRAIN_SAMPLE)
        ahead = sales["sale_month"] - origin
        test = _sample(sales[ahead.between(1, HORIZON)], TEST_SAMPLE)
        results.append(_forecast_from(origin, train, test))
        log.info(f"Forecast {len(test):,} sales from month {origin}")
    out = pd.concat(results, ignore_index=True)
    out["horizon"] = pd.cut(out["ahead"], HORIZON_EDGES)
    return out


def summarize(results: pd.DataFrame, by: str = "horizon") -> pd.DataFrame:
    """Errors in points of MSRP, averaged over origins so each counts once."""
    error = results["forecast"] - results["retention"]
    rows = results.assign(
        mae=error.abs(), bias=error,
        mae_dollars=error.abs() * results["vehicleValueAmount"],
        mae_xgboost=(results["xgboost"] - results["retention"]).abs(),
        mae_base_residual=(results["base_residual"] - results["retention"]).abs(),
    )
    measures = ["mae", "bias", "mae_dollars", "mae_xgboost", "mae_base_residual"]
    per_origin = rows.groupby(["origin", by], observed=True)[measures].mean()
    return per_origin.groupby(by, observed=True).mean()


def calibrate_bands(results: pd.DataFrame) -> pd.DataFrame:
    """5th and 95th percentile of the logit error by horizon, each origin weighted equally."""
    error = to_logit(results["retention"]) - to_logit(results["forecast"].clip(0.01, 1.49))
    weight = 1 / results.groupby(["origin", "horizon"], observed=True)["ahead"].transform("size")
    rows = pd.DataFrame({"error": error, "weight": weight, "horizon": results["horizon"],
                         "ahead": results["ahead"]}).sort_values("error")
    bands = {}
    for _, part in rows.groupby("horizon", observed=True):
        share = part["weight"].cumsum() / part["weight"].sum()
        bands[part["ahead"].mean()] = [part["error"].iloc[share.searchsorted(q)] for q in BAND]
    return pd.DataFrame(bands, index=["low", "high"]).T.sort_index()


def band_coverage(results: pd.DataFrame) -> pd.Series:
    """Share of sales inside the band, using only errors already observed at each origin.

    Horizons longer than any error observed by then are left out.
    """
    covered = []
    for origin, part in results[results["origin"] >= RECENT_ORIGIN].groupby("origin"):
        observed = results[results["sale_month"] <= origin]
        bands = calibrate_bands(observed)
        part = part[part["ahead"] <= observed["ahead"].max()]
        z = to_logit(part["forecast"])
        low, high = (from_logit(z + np.interp(part["ahead"], bands.index, bands[c]))
                     for c in ["low", "high"])
        covered.append(part.assign(inside=part["retention"].between(low, high)))
    return pd.concat(covered).groupby("horizon", observed=True)["inside"].mean()


def check_release(results: pd.DataFrame) -> list[str]:
    """Reasons not to release the model; empty if it passes."""
    summary = summarize(results)
    near = summary[[h.right <= 24 for h in summary.index]]
    problems = [f"Worse than XGBoost at {h} months"
                for h in near.index[near["mae"] > MAX_WORSE_THAN_XGB * near["mae_xgboost"]]]
    recent = summarize(results[results["origin"] >= RECENT_ORIGIN])["bias"].mean()
    if abs(recent) > MAX_BIAS:
        problems.append(f"Average error since 2022 is {recent:+.1%} of MSRP")
    return problems


def train(path: str) -> None:
    sales = auction_sales(load_vehicles(path))
    log.info(f"{len(sales):,} auction sales")
    results = backtest(sales)
    print(summarize(results).round(4).to_string())
    print("\nSince 2022\n", summarize(results[results["origin"] >= RECENT_ORIGIN]).round(4).to_string())
    print("\nBand coverage, target 90%\n", band_coverage(results).round(3).to_string())
    problems = check_release(results)
    if problems:
        raise SystemExit("Not saved. " + "; ".join(problems))
    model = RetentionModel().fit(sales)
    model.bands = calibrate_bands(results)
    print(f"\nSaved {model.save()}")


def score(path: str, out: str) -> None:
    model = RetentionModel.load()
    vehicles = load_vehicles(path)
    active = vehicles[vehicles["status"] == "active"]
    writer = None
    for start in range(0, len(active), SCORE_CHUNK):
        curve = model.forecast_curve(active.iloc[start:start + SCORE_CHUNK])
        table = pa.Table.from_pandas(curve, preserve_index=False)
        writer = writer or pq.ParquetWriter(out, table.schema)
        writer.write_table(table)
    writer.close()
    log.info(f"Scored {len(active):,} active leases to {out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["train", "score"])
    parser.add_argument("--master-dataset-path", default=MASTER_DATASET_PATH)
    parser.add_argument("--out", default="curves.parquet")
    args = parser.parse_args()
    if args.command == "train":
        train(args.master_dataset_path)
    else:
        score(args.master_dataset_path, args.out)
