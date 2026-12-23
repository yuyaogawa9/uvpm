"""Tests for the model. Synthetic data, no network."""

import warnings

import numpy as np
import pandas as pd
import pytest

from uvpm.data import auction_sales, load_vehicles
from uvpm.model import RetentionModel, from_logit, to_logit
from uvpm.training import backtest, calibrate_bands, check_release


@pytest.fixture(scope="module")
def raw():
    """Vehicles that lose 1.2 points of MSRP a month, in a market that rises after 2021."""
    n = 12_000
    rng = np.random.default_rng(0)
    make = rng.choice(["NISSAN", "FORD", "VOLKSWAGEN"], n)
    start = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 2600, n), "D")
    start = pd.Series(start).dt.to_period("M")
    age = rng.integers(14, 50, n)
    end = start + age
    msrp = rng.uniform(25_000, 60_000, n)
    retention = (0.95 - 0.012 * age + 0.05 * (end.dt.year >= 2021)
                 + 0.04 * (make == "FORD") + rng.normal(0, 0.03, n))
    return pd.DataFrame({
        "cik": "1", "assetNumber": [f"A{i}" for i in range(n)], "status": "returned",
        "vehicleManufacturerName": make, "vehicleModelName": rng.choice(["ONE", "TWO"], n),
        "vehicleModelYear": start.dt.year.astype(float), "vehicleValueAmount": msrp,
        "originalLoanTerm": 36.0, "originationDate": start.dt.to_timestamp(),
        "terminationDate": end.dt.to_timestamp(),
        "baseResidualAmount": 0.5 * msrp, "contractResidualAmount": 0.6 * msrp,
        "originalLoanAmount": 0.9 * msrp, "totalLiquidationProceeds": retention * msrp,
    })


def load(raw, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("data") / "master.parquet")
    raw.to_parquet(path)
    return load_vehicles(path)


@pytest.fixture(scope="module")
def vehicles(raw, tmp_path_factory):
    return load(raw, tmp_path_factory)


@pytest.fixture(scope="module")
def model(vehicles):
    return RetentionModel().fit(auction_sales(vehicles))


def test_vehicle_filed_under_two_trusts_counts_once(raw, tmp_path_factory):
    """The trust that stopped reporting early must not hide the sale."""
    early = raw.assign(cik="2", status="pool_artifact", totalLiquidationProceeds=np.nan,
                       terminationDate=pd.NaT)
    vehicles = load(pd.concat([early, raw]), tmp_path_factory)
    assert len(vehicles) == len(raw)
    assert (vehicles["status"] == "returned").all()


def test_buyouts_and_latest_month_are_not_sales(vehicles):
    df = vehicles.copy()
    df.loc[df.index[:50], "totalLiquidationProceeds"] = df["contractResidualAmount"]
    sales = auction_sales(df)
    assert not sales["assetNumber"].isin(df["assetNumber"].iloc[:50]).any()
    assert sales["terminationDate"].max() < df["terminationDate"].max()


def test_wrong_early_nissan_prices_are_dropped(vehicles):
    first_sale = auction_sales(vehicles).groupby("make")["terminationDate"].min()
    assert first_sale["NISSAN"] == pd.Timestamp("2018-09-01")
    assert first_sale["FORD"] < pd.Timestamp("2017-12-01")


def test_shipped_model_prices_a_new_lease(vehicles):
    """Loads the released model.pkl, and fails if scikit-learn does not match it."""
    lease = vehicles.head(1).assign(make="NISSAN", make_model="NISSAN ROGUE AWD", group="NISSAN")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curve = RetentionModel.load().forecast_curve(lease)
    assert (curve["retention_low"] < curve["retention_high"]).all()
    assert curve["retention"].between(0.1, 1.2).all()


def test_logit_round_trip():
    np.testing.assert_allclose(from_logit(to_logit(np.array([0.2, 0.6, 1.1]))), [0.2, 0.6, 1.1])


def test_predictions_match_actual_sales(model, vehicles):
    sales = auction_sales(vehicles)
    error = model.predict(sales)["retention"] - sales["retention"]
    assert abs(error.mean()) < 0.005
    assert error.abs().mean() < 0.035    # the noise alone gives 0.024


def test_maker_groups_have_their_own_market(vehicles):
    """A fall at one maker must not move the others' index."""
    sales = auction_sales(vehicles)
    late = sales["sale_month"] > sales["sale_month"].max() - 6
    sales.loc[late & (sales["group"] == "NISSAN"), "retention"] -= 0.15
    change = RetentionModel().fit(sales).market_level - RetentionModel().fit(
        auction_sales(vehicles)).market_level
    assert change["NISSAN"] < -0.15
    assert abs(change["FORD"]) < 0.05


def test_market_starts_at_latest_level_and_reverts(model):
    months = np.arange(model.last_month, model.last_month + 121)
    path = model.market_path(months)["FORD"]
    gap = (path - model.market_average["FORD"]).abs()
    assert gap.iloc[-1] < 0.01 < gap.iloc[1]


def test_curve_covers_ages_and_keeps_falling(model, vehicles):
    curve = model.forecast_curve(vehicles.head(20))
    assert len(curve) == 20 * 54
    assert (curve["age"].min(), curve["age"].max()) == (12, 65)
    average = curve.groupby("age")["retention"].mean()
    assert average[65] < average[54] < average[36] < average[12]
    np.testing.assert_allclose(curve["price"], curve["retention"] * curve["vehicleValueAmount"])


def test_thin_old_sales_of_one_maker_do_not_lift_the_others(vehicles):
    """Old sales come from one steeply depreciating maker, as Nissan's do in the real data."""
    sales = auction_sales(vehicles)
    sales = sales[(sales["group"] == "NISSAN") | (sales["age"] < 45)].copy()
    sales.loc[sales["group"] == "NISSAN", "retention"] -= 0.006 * (sales["age"] - 14)
    sales = sales[sales["retention"] > 0.1]
    fords = vehicles[vehicles["make"] == "FORD"].head(20)
    average = RetentionModel().fit(sales).forecast_curve(fords).groupby("age")["retention"].mean()
    assert average[65] < average[54] < average[45]


def test_support_flags(model, vehicles):
    odd = vehicles.head(3).copy()
    odd["make"] = ["NISSAN", "FORD", "KIA"]
    odd["make_model"] = ["NISSAN ONE", "FORD NEW", "KIA NEW"]
    odd["group"] = ["NISSAN", "FORD", None]
    curve = model.forecast_curve(odd)
    assert curve["retention"].notna().all()
    at_40 = curve[curve["age"] == 40]["support"].tolist()
    assert at_40 == ["ok", "no_sales_for_model", "no_sales_for_make"]
    assert curve[curve["age"] == 60]["support"].iloc[0] == "few_sales_at_age"


def test_price_shock_moves_only_listed_months(model, vehicles):
    base = model.forecast_curve(vehicles.head(5))
    month = base["month"].iloc[30]
    number = (month.year - 2000) * 12 + month.month - 1
    shocked = model.forecast_curve(vehicles.head(5), pd.Series({number: np.log(0.9)}))
    ratio = shocked["retention"] / base["retention"]
    np.testing.assert_allclose(ratio, np.where(base["month"] == month, 0.9, 1.0))


def test_backtest_uses_only_the_past(vehicles, monkeypatch):
    """Changing prices after an origin must not change the forecast made at it."""
    monkeypatch.setattr("uvpm.training.FIRST_ORIGIN", 252)
    monkeypatch.setattr("uvpm.training.ORIGIN_STEP", 24)
    sales = auction_sales(vehicles)
    changed = sales.copy()
    changed.loc[changed["sale_month"] > 252, "retention"] *= 0.8
    before, after = (r[r["origin"] == 252]["forecast"] for r in map(backtest, [sales, changed]))
    np.testing.assert_allclose(before, after)


def test_bands_and_release_gate(vehicles, model, tmp_path, monkeypatch):
    monkeypatch.setattr("uvpm.training.ORIGIN_STEP", 24)
    results = backtest(auction_sales(vehicles))
    bands = calibrate_bands(results)
    assert (bands["low"] < 0).all() and (bands["high"] > 0).all()
    assert check_release(results.assign(forecast=results["retention"])) == []
    assert check_release(results.assign(forecast=results["retention"] + 0.2))

    model.bands = bands
    loaded = RetentionModel.load(model.save(str(tmp_path / "m.pkl")))
    curve = loaded.forecast_curve(vehicles.head(5))
    assert (curve["retention_low"] < curve["retention"]).all()
    assert (curve["retention"] < curve["retention_high"]).all()
