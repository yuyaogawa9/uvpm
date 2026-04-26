# UVPM — Used Vehicle Price Model

Predicts current wholesale auction prices for auto lease vehicles using
observed liquidation amounts from Return terminations in ABS filings.

---

## Problem

Equity (market price vs remaining obligation) is a key predictor of lease
termination behaviour. The observed auction price (`totalLiquidationProceeds`)
only exists after a vehicle is disposed — it is not available for active leases.

**Solution**: train a regression model on Return terminations where auction
prices are observed, then use it to predict spot prices for all active leases.

---

## Data dependency

UVPM reads from `master_dataset.parquet` produced by the upstream
**auto_abs_lease** pipeline:

```
auto_abs_lease (scraper)
  └── build_dataset.py       raw parquet → panel.parquet
  └── build_master.py        panel.parquet → master_dataset.parquet
                                    ↓
                             uvpm/ (this package)
```

`master_dataset.parquet` contains one row per account with canonical field
names, typed columns, quality flags, and a `status` column derived from
`zeroBalanceCode`.  UVPM's own loader and cleaner no longer do any
type-casting or field renaming — that is handled upstream.

Set the path via environment variable (see Configuration below) or accept
the default `~/lease-abs-data/processed/master_dataset.parquet`.

---

## Project Structure

```
uvpm/
├── config.py                        # paths, constants, training filter thresholds
├── data/
│   ├── loader.py                    # reads master_dataset.parquet; no raw scan
│   ├── cleaner.py                   # training filters + feature derivation
│   └── features.py                  # derive_features() + UVPM feature set
├── models/
│   ├── base.py                      # abstract interface + EvalMetrics
│   ├── candidates.py                # all model candidates (Linear, Ridge, RF, XGB, LGBM)
│   └── uvpm.py                      # production UVPM wrapper with score_panel()
├── notebooks/
│   └── champion_selection.ipynb     # trains all candidates, picks champion, saves artifact
├── training/
│   └── train.py                     # standalone training script
├── outputs/
│   └── model_artifacts/             # saved models + plots
└── tests/
    └── test_uvpm.py                 # unit tests (no I/O required)
```

---

## Quickstart

```bash
pip install -e ".[dev]"
```

**Step 1 — Build master_dataset (run once upstream)**
```bash
cd ../auto_abs_lease
python -m auto_abs_lease.build_dataset   # → panel.parquet
python build_master.py                   # → master_dataset.parquet
```

**Step 2 — Find the champion model (run notebook)**
```bash
jupyter notebook notebooks/champion_selection.ipynb
```

The notebook trains all candidates, compares them on test MAE, saves the
champion artifact and wraps it in the production UVPM.

**Step 3 — Or train directly from CLI**
```bash
python -m training.train --model xgboost
# custom data path:
python -m training.train --model xgboost --master-dataset-path /path/to/master_dataset.parquet
```

**Step 4 — Score a dataset**
```python
from models.uvpm import UVPM
from data.loader import load_scoring_data

uvpm   = UVPM.load()                  # loads outputs/model_artifacts/uvpm.pkl
df     = load_scoring_data()          # all accounts from master_dataset.parquet
scored = uvpm.score_panel(df)
# df now has spotPrice and spotPriceSource columns
```

**Run tests**
```bash
pytest tests/
```

---

## Training Filters

Before fitting, `data/cleaner.py` applies two filters on top of the
`status == 'returned'` selection from the loader:

| Filter | Rule | Rationale |
|---|---|---|
| Missing vehicle name | Drop if `vehicleManufacturerName` or `vehicleModelName` is null | Cannot anchor price without vehicle identity |
| Retention rate bounds | Drop if `totalLiquidationProceeds / vehicleValueAmount` < 15 % or > 100 % | Extreme ratios signal data errors or unusual disposal events |

Thresholds are configurable via environment variables (see Configuration).

---

## Spot Price Assignment

`score_panel()` assigns a spot price to every row using the appropriate source:

| Account type | Source |
|---|---|
| Return termination (`status == 'returned'`, liquidation observed) | `totalLiquidationProceeds` — actual auction fact |
| Active lease or other termination type | UVPM model prediction |

`predict_spot()` calls `derive_features()` internally, so callers can pass
`master_dataset` rows directly without pre-computing engineered features.

---

## Feature Set

| Feature | Description |
|---|---|
| `vehicleValueAmount` | MSRP at origination ($) |
| `vehicleModelYear` | Model year of vehicle |
| `vehicleAge` | Years since model year at reporting date |
| `vehicleTypeSUV` / `Truck` / `EV` / `Van` | Segment dummies from `vehicleTypeCode` |
| `originalLoanTerm` | Original lease term (months) — proxy for trim/price tier |
| `seasoningFrac` | Months elapsed / original term (0–1) |
| `monthOnBooks` | Months since origination |
| `remainingTermToMaturityNumber` | Months remaining until scheduled end |
| `baseResidualAmount` | Pre-incentive residual value ($) |
| `baseResidualPct` | Base residual / MSRP (0–1) |
| `sponsorEncoded` | Integer label per originator, built from training data |

---

## Saved Artifacts

After training, `outputs/model_artifacts/` contains:

| File | Description |
|---|---|
| `uvpm.pkl` | Production UVPM (load with `UVPM.load()`) |
| `uvpm_<model>.pkl` | Raw champion model |
| `sponsor_map.pkl` | Sponsor → integer encoding from training data |
| `model_comparison.csv` | All candidate metrics |
| `model_comparison.png` | Bar chart of test metrics |
| `champion_residuals.png` | Residual analysis plots |
| `champion_shap.png` | SHAP feature importance |
| `target_distribution.png` | Auction price distribution |
| `feature_correlation.png` | Feature correlation heatmap |

---

## Configuration

Edit `config.py` or set environment variables:

```bash
export MASTER_DATASET_PATH=/path/to/master_dataset.parquet
export MIN_RETENTION_RATE=0.15   # drop auction/MSRP below this (default 0.15)
export MAX_RETENTION_RATE=1.00   # drop auction/MSRP above this (default 1.00)
```
