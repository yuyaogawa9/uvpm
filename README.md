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
├── ISSUE.md                         # known model limitations and open action items
├── data/
│   ├── loader.py                    # reads master_dataset.parquet; no raw scan
│   ├── cleaner.py                   # training filters, label encoding, Mercedes normalisation
│   └── features.py                  # derive_features() + UVPM feature set
├── models/
│   ├── base.py                      # abstract interface + EvalMetrics
│   ├── candidates.py                # all model candidates (Linear, Ridge, RF, XGB, LGBM)
│   └── uvpm.py                      # production UVPM wrapper with score_panel()
├── notebooks/
│   ├── champion_selection.ipynb     # trains all candidates, picks champion, saves artifact
│   └── active_portfolio_validation.ipynb  # OOD analysis and scoring of active leases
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

The notebook trains all candidates, compares them on test MAE, selects the
champion, then retrains it on the full dataset before saving the production
artifact.

**Step 3 — Or train directly from CLI**
```bash
python -m training.train --model xgboost
# custom data path:
python -m training.train --model xgboost --master-dataset-path /path/to/master_dataset.parquet
```

The CLI follows the same two-phase process: split run for evaluation, then
full-dataset retrain for the saved artifact.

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

## Training Process

Training follows a two-phase approach to maximise data usage while preserving
honest evaluation:

1. **Split run** — data is split by account into train / val / test sets.
   The model is fit on train with the val set used for early stopping
   (gradient-boosting models). Test-set metrics are reported and never
   influence training decisions.

2. **Full-dataset retrain** — after evaluation, the champion is retrained on
   all available data. For gradient-boosting models, `n_estimators` is pinned
   to the best round found in the split run and early stopping is disabled,
   so the full-data fit converges in the same number of steps. The production
   artifact saved to disk is always the full-retrain model.

---

## Spot Price Assignment

`score_panel()` assigns a spot price to every row using the appropriate source:

| Account type | Source |
|---|---|
| Return termination (`status == 'returned'`, liquidation observed) | `totalLiquidationProceeds` — actual auction fact |
| Active lease or other termination type | UVPM model prediction |

`predict_spot()` calls `derive_features()` and applies all label encodings
internally, so callers can pass `master_dataset` rows directly without
pre-computing engineered features.

---

## Feature Set

All features are observable before lease termination (no post-disposition
leakage). Date-dependent features (`vehicleAge`, `seasoningFrac`,
`monthOnBooks`) use `reportingPeriodBeginningDate` when available (panel data)
and fall back to `latestReportingDate` for master dataset rows.

Categorical fields (`vehicleModelName`, `vehicleManufacturerName`,
`obligorGeographicLocation`, originator name) are label-encoded at training
time using sorted string → integer maps. Unseen values at inference time map
to -1.

**Mercedes-Benz model name normalisation** — before encoding, `cleaner.py`
strips drivetrain and body-style suffixes from Mercedes-Benz model names
(`w` = rear-wheel, `w4` = 4Matic AWD, `c` = Coupe, `c4` = Coupe 4Matic) so
that trim variants map to the same base model: `c300w4` → `c300`,
`glc300w4` → `glc300`. The same normalisation is applied at inference time
inside `UVPM._apply_encodings()`, preventing these variants from falling back
to the unknown-label encoding of -1. Only rows whose `vehicleManufacturerName`
contains `"mercedes"` are affected.

| Feature | Source field(s) | Description |
|---|---|---|
| `vehicleValueAmount` | direct | MSRP at origination ($) |
| `vehicleAge` | derived | Years since model year at reporting/scoring date |
| `vehicleTypeSUV` | `vehicleTypeCode` | 1 if SUV; sedan/other = all zeros (baseline) |
| `vehicleTypeTruck` | `vehicleTypeCode` | 1 if Truck |
| `vehicleModelEncoded` | `vehicleModelName` | Label-encoded vehicle model; Mercedes trim suffixes stripped before encoding |
| `vehicleManufacturerEncoded` | `vehicleManufacturerName` | Label-encoded manufacturer |
| `originalLoanTerm` | direct | Original lease term (months) — proxy for trim/price tier |
| `seasoningFrac` | derived | Months elapsed / original term (0–1) |
| `monthOnBooks` | derived | Months since origination |
| `remainingTermToMaturityNumber` | direct | Months remaining until scheduled end |
| `baseResidualAmount` | direct | Lender's pre-incentive residual estimate ($) |
| `baseResidualPct` | derived | Base residual / MSRP (0–1) |
| `contractResidualAmount` | direct | Lessee buyout price stated in the contract ($) |
| `contractResidualPct` | derived | Contract residual / MSRP (0–1) |
| `residualEnhancement` | derived | (Contract residual − base residual) / MSRP — manufacturer subsidy signal |
| `obligorCreditScore` | direct | Lessee credit score at origination (median-filled; null for World Omni) |
| `obligorGeoEncoded` | `obligorGeographicLocation` | Label-encoded lessee state/region (57 distinct values) |
| `sponsorEncoded` | `originatorName` | Label-encoded originator/sponsor |

---

## Saved Artifacts

After training, `outputs/model_artifacts/` contains:

| File | Description |
|---|---|
| `uvpm.pkl` | Production UVPM (load with `UVPM.load()`) — full-dataset retrain |
| `uvpm_<model>.pkl` | Raw champion model (full-dataset retrain) |
| `encoding_maps.pkl` | All label encoding maps from training (sponsor, vehicle model, manufacturer, geo) |
| `model_comparison.csv` | All candidate metrics from the split run |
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
