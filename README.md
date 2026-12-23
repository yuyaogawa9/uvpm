# UVPM: Used Vehicle Price Model

Forecasts the auction value of leased vehicles, as a share of MSRP and in dollars, at every age
from 12 to 65 months. It is trained on returned vehicles in auto lease ABS filings.

## Use it in another project

The trained model comes with the package. No data or credentials are needed.

```
uvpm @ git+https://github.com/yuyaogawa9/uvpm@9c7d546d35761493444c3cb4851b6e98eb37e98a
```

```python
import pandas as pd
from uvpm.data import add_features
from uvpm.model import RetentionModel

lease = pd.DataFrame([{
    "assetNumber": "example", "vehicleManufacturerName": "NISSAN", "vehicleModelName": "ROGUE AWD",
    "vehicleModelYear": 2026, "vehicleValueAmount": 40_000, "originalLoanTerm": 36,
    "originationDate": pd.Timestamp("2026-11-01"), "originalLoanAmount": 37_000,
    "baseResidualAmount": 21_500, "contractResidualAmount": 24_500,
}])
curve = RetentionModel.load().forecast_curve(add_features(lease))
```

## Retrain and score

```bash
pip install -e ".[dev]"
export MASTER_DATASET_PATH=/path/to/master_dataset.parquet   # built by auto_abs_lease

python -m uvpm.training train                        # backtest, release check, save (3 min)
python -m uvpm.training score --out curves.parquet   # every active lease, ages 12-65
pytest
```

`train` replaces `uvpm/model.pkl`; set `UVPM_MODEL_PATH` to change that. To release a new model:
raise `version` in `pyproject.toml`, commit it with the new `model.pkl`, and update the commit hash
above. Other projects keep the old model until they change the hash they install.

| Module | Contents |
|---|---|
| `uvpm/config.py` | Paths and settings |
| `uvpm/data.py` | One row per vehicle, model features, valid auction sales |
| `uvpm/model.py` | `RetentionModel`: fit, predict, forecast_curve, save, load |
| `uvpm/training.py` | Backtest, release check, train and score commands |
| `uvpm/macro.py` | Economic data from FRED, for scenarios |

## Model

```
logit(retention / 1.5) = vehicle curve + market index + boosted correction
```

| Part | What it holds |
|---|---|
| Vehicle curve | Make-model, age, MSRP, residuals, incentives (residual support, price paid / MSRP), calendar month |
| Market index | One level per maker group and month, from auction prices. In the forecast it closes 5% of the gap to its average each month |
| Boosted correction | LightGBM on what the vehicle curve misses |

## Accuracy

1.12 million auction sales, February 2017 to October 2026. The backtest stands at 14 past dates
(every 6 months from January 2020), trains only on earlier sales, and forecasts the next 48 months.
Average error in points of MSRP, for the 10 dates since January 2022:

| Months ahead | This model | In dollars | XGBoost | Average over- or under-forecast | Sales inside the 90% range |
|---|---|---|---|---|---|
| 1-3 | 4.3 | $1,904 | 5.4 | -0.1 | 91% |
| 4-6 | 4.5 | $2,012 | 5.4 | +0.4 | 90% |
| 7-12 | 4.7 | $2,116 | 5.6 | +0.8 | 88% |
| 13-18 | 5.0 | $2,278 | 5.8 | +0.8 | 82% |
| 19-24 | 5.2 | $2,378 | 5.7 | +1.5 | 77% |
| 25-36 | 5.4 | $2,530 | 6.1 | +1.4 | 74% |
| 37-48 | 6.0 | $2,913 | 6.5 | +2.1 | 52% |

Including the 2020-21 dates, errors are 5.0 to 7.0 points: no model here foresaw the 2021 boom.

"XGBoost" is the approach this model replaced (dollar price, no market input), on the same sales and
vehicle features. The model settings were chosen on these same dates, so expect slightly larger
errors.

`train` saves nothing if the model is worse than XGBoost at any horizon up to 24 months, or if its
average error since 2022 exceeds 3 points of MSRP.

## Choices

- **Logit or raw retention?** Equally accurate. Logit is used because it cannot go below zero.
- **Economic data is not in the baseline.** Thirteen measures from FRED (used and new car
  prices, inflation, unemployment, rates, gas, sentiment, vehicle sales, inventories, income) were
  added one at a time to the market forecast. None reduced errors in both 2020-21 and 2022-26.
  Knowing their actual future values did not help consistently either. The same holds for
  market-wide incentives and off-lease supply.
  These tests used an earlier extract with 925,000 of the sales.
- **Incentives on the vehicle itself are in the model.** Removing them raised the error by 0.1 to
  0.5 points of MSRP at every origin tested.
- **Fleet sales are not in the model.** No public monthly series was found. If you obtain one, test
  it the same way before adding it.

## Scenarios

`price_shock` moves used prices against the baseline, by month. Use it for a direct view, such as
more fleet supply, or derive it from economic drivers. Inventory is relative to sales:

```python
import numpy as np
import pandas as pd
from uvpm.data import load_vehicles
from uvpm.macro import driver_sensitivities, load_macro
from uvpm.model import RetentionModel

model, vehicles = RetentionModel.load(), load_vehicles().head(1000)

effect = driver_sensitivities(load_macro())     # new_car_price about 1.1, inventory about -0.1
shock = effect["new_car_price"] * np.log(0.98)  # incentives cut new-car prices by 2%
model.forecast_curve(vehicles, price_shock=pd.Series(shock, index=range(323, 360)))
```

Months are counted from January 2000 (`uvpm.data.month_number`). The sensitivities are
averages since 1993: use them for what-if questions, not to improve the forecast.

## Limits

- **`support` says when not to rely on a row.** `no_sales_for_make`: BMW, Mercedes-Benz, Hyundai
  and others never report auction sales. `no_sales_for_model`: priced as an average model of its
  make. `ev`: EV prices kept falling, so past forecasts were too high. `few_sales_at_age`: 54+.
- **Ages 54 to 65 are mostly extrapolation.** Of 1.12 million sales, 330 are 54+ months and 98 are
  60+; 92 of those 98 are Nissan or Infiniti, sold in 2018-20.
- **The 90% range is too narrow beyond a year.** See the coverage column. It is for one car, not a
  portfolio.
- **Prices come from returned cars.** Customers tend to buy the cars worth more than their
  residual, so values are probably understated when the market is strong.

## Data handling

- **One row per vehicle.** Many vehicles are filed under two trusts. Nissan, Toyota and VW/Audi
  sales are nearly all doubled in `master_dataset.parquet`; for Ford and GM the second record often
  has no sale.
- **Buyouts coded as returns are dropped:** price within $1 of the contract residual, up to a fifth
  of VW/Audi returns in a year.
- **Nissan and Infiniti sales before September 2018 are dropped** (2,310 of them). Nearly all of
  the prices before August 2018 are about a third of a normal price.
- **The latest filing month is dropped,** because proceeds are still being posted.
