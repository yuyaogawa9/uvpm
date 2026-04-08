# UVPM — Used Vehicle Price Model

Predicts current wholesale auction prices for auto lease vehicles using
observed liquidation amounts from Return terminations in ABS filings.

---

## Problem

Equity (market price vs remaining obligation) is a key predictor of lease
termination behaviour. The observed auction price (`avgLiquidationAmount`)
only exists after a vehicle is disposed — it is not available for active leases.

**Solution**: train a regression model on Return terminations where auction
prices are observed, then use it to predict spot prices for all active leases.

---

## Project Structure

```
uvpm/
├── config.py                        # paths, constants
├── data/
│   ├── loader.py                    # DuckDB-based parquet loader
│   ├── cleaner.py                   # dtype casting, field renaming, feature derivation
│   └── features.py                  # UVPM feature set definition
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

**Step 1 — Find the champion model (run notebook)**
```bash
jupyter notebook notebooks/champion_selection.ipynb
```

The notebook trains all candidates, compares them on test MAE, saves the
champion artifact and wraps it in the production UVPM.

**Step 2 — Or train directly from CLI**
```bash
python -m training.train --model xgboost
```

**Step 3 — Score a dataset**
```python
from models.uvpm import UVPM

uvpm   = UVPM.load()   # loads outputs/model_artifacts/uvpm.pkl
scored = uvpm.score_panel(df)
# df now has spotPrice and spotPriceSource columns
```

**Run tests**
```bash
pytest tests/
```

---

## Spot Price Assignment

| Row type | Source |
|---|---|
| Return termination (`zeroBalanceCode == 3`, liquidation observed) | `avgLiquidationAmount` — actual auction fact |
| Active lease or other termination type | UVPM model prediction |

---

## Saved Artifacts

After training, `outputs/model_artifacts/` contains:

| File | Description |
|---|---|
| `uvpm.pkl` | Production UVPM (load with `UVPM.load()`) |
| `champion_*.pkl` | Raw champion model |
| `sponsor_map.pkl` | Sponsor → integer encoding |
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
export ABS_DATA_PATH=/path/to/lease-abs-data/raw
```
