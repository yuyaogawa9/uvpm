"""
data/macro.py
~~~~~~~~~~~~~
Economic series from FRED, used for what-if scenarios on the retention forecast.

They are not in the baseline forecast: no series improved it out of sample.
See "Retention forecast model" in README.md.
"""

import numpy as np
import pandas as pd

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
USED_CAR_CPI = "CUSR0000SETA02"
DRIVERS = {
    "new_car_price": "CUSR0000SETA01",
    "inventory_to_sales": "AISRSA",
}


def load_macro() -> pd.DataFrame:
    """Log of the drivers and used_car_price by month since 1993, from FRED."""
    ids = DRIVERS | {"used_car_price": USED_CAR_CPI}
    df = pd.DataFrame({
        name: pd.read_csv(FRED_URL + series, index_col=0, parse_dates=True).iloc[:, 0]
        for name, series in ids.items()
    }).loc["1993":]
    return np.log(df)


def driver_sensitivities(macro: pd.DataFrame) -> pd.Series:
    """Change in log used-car prices per unit change in each log driver, over 12-month spans."""
    changes = macro.diff(12).dropna()
    x = changes[list(DRIVERS)]
    coefs, *_ = np.linalg.lstsq(np.c_[np.ones(len(x)), x], changes["used_car_price"], rcond=None)
    return pd.Series(coefs[1:], index=x.columns)
