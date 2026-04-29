# Active Portfolio Validation — Findings & Issues

**Notebook:** `notebooks/active_portfolio_validation.ipynb`
**Active portfolio size:** 8,966,262 accounts (all non-returned)
**Model:** XGBoost champion (`outputs/model_artifacts/uvpm.pkl`)

---

## Background

The XGBoost champion was trained exclusively on *returned* (end-of-lease) accounts. Because XGBoost
is tree-based and cannot extrapolate, any feature value outside the training range silently clamps to
the nearest boundary leaf. The notebook validates how much of the active portfolio falls outside those
boundaries.

---

## Risk Summary

| Risk area | # records | % of active | Severity |
|---|---|---|---|
| Unseen vehicle model (encoded → -1) | 1,205,059 | 13.44% | **HIGH** |
| `monthOnBooks < 5` (very new leases) | 793,570 | 8.85% | MEDIUM |
| Numeric OOD: `originalLoanTerm` | 302,342 | 3.37% | MEDIUM |
| Prediction sanity failures (retention outside 20–120% MSRP) | 121,847 | 1.36% | MEDIUM |
| Numeric OOD: `remainingTermToMaturityNumber` | 133,879 | 1.49% | MEDIUM |
| Numeric OOD: `monthOnBooks` | 95,020 | 1.06% | MEDIUM |
| `vehicleAge` below training minimum | 39,691 | 0.44% | LOW |

Overall OOD exposure exceeds 10%, triggering the HIGH caution threshold.

---

## Issue 1 — Unseen Vehicle Models Are Overwhelmingly Mercedes (HIGH)

13.44% of active accounts (1.2 M rows) contain a `vehicleModelName` not present in training.
The top 15 unseen models account for the vast majority of those rows, and are **all Mercedes-Benz
variants** — they appear to share a naming convention (suffix `w`, `w4`, `c`, `c4`) not present
in the training corpus:

| Model | Count |
|---|---|
| c300w | 81,628 |
| glc300w4 | 79,592 |
| c300w4 | 78,921 |
| gle350w4 | 71,153 |
| glc300w | 53,656 |
| gls450w4 | 49,471 |
| gla250w4 | 37,509 |
| gle350w | 35,080 |
| cla250c | 32,728 |
| e300w | 29,792 |
| … (5 more) | ~100k |

These records are encoded as `-1`, and XGBoost routes them to a generic leaf. Their predicted
spot prices may be materially incorrect.

**Root cause hypothesis:** The training data used a different naming convention for
Mercedes-Benz models (e.g. `c300` without a drive-train suffix), while the active portfolio
uses a more granular trim/drivetrain encoding (`c300w` = rear-wheel, `c300w4` = 4Matic).

**Actions needed:**
1. Audit the `vehicleModelName` cleaning/normalisation step in `data/cleaner.py`. If the
   suffixes can be stripped, existing training label encodings may cover these models.
2. If normalisation is not sufficient, retrain with the active-period naming convention
   included, or add a fuzzy-match fallback that maps `c300w` → `c300`.
3. Until resolved, tag all unseen-model records with `scoring_confidence = low` and use
   `contractResidualAmount` as a conservative fallback for portfolio valuation.

---

## Issue 2 — Very New Leases Are OOD on Multiple Features (MEDIUM)

Active leases originated recently push several features outside the training range simultaneously:

| Feature | Training min | Active min | % below training min |
|---|---|---|---|
| `vehicleAge` | 0.083 yrs | 0.000 | 0.44% |
| `monthOnBooks` | 2.0 | 0.0 | 1.06% (also 0.22% above max) |
| `seasoningFrac` | 0.042 | 0.000 | 0.90% |

Additionally, 8.85% of active records have `monthOnBooks < 5`, a regime almost entirely
unseen in training (only 0.01% of training rows). Predicted spot prices for these leases
average ~$33k vs. ~$29k for seasoned leases — the model likely overstates residual values
for very new vehicles because it has no training signal for that regime.

**Actions needed:**
1. Apply a rule-based floor/cap for `vehicleAge < 0.5` and `monthOnBooks < 5`: use
   `contractResidualAmount` as a proxy spot price.
2. Consider adding `seasoningFrac` and `monthOnBooks` clipping in the feature pipeline to
   match training bounds before scoring.

---

## Issue 3 — `originalLoanTerm` OOD (MEDIUM)

302,342 records (3.37%) have `originalLoanTerm` above the training maximum of 60 months
(active max: 77 months), indicating 72- and 77-month lease products not present at training
time. XGBoost will apply the leaf learned for 60-month leases to all of these.

**Actions needed:**
1. Investigate whether 72-month leases behave materially differently at auction (likely
   lower residuals due to higher depreciation).
2. If so, cap `originalLoanTerm` at 60 in the scoring pipeline as a temporary guard, and
   retrain when sufficient 72-month return data is available.

---

## Issue 4 — Prediction Sanity Failures (MEDIUM)

121,847 records (1.36%) produce a predicted retention rate (spot price / MSRP) outside the
expected 20%–120% band. These extreme predictions should be replaced by a fallback before
any portfolio-level aggregation.

---

## Overall Recommendation

> **Do NOT use raw XGBoost predictions for the OOD segment without a fallback rule.**

Priority order:
1. Fix Mercedes model name normalisation (Issue 1) — highest volume, likely fixable without retraining.
2. Add a rule-based fallback for `monthOnBooks < 5` (Issue 2).
3. Cap `originalLoanTerm` at training max in the scoring pipeline (Issue 3).
4. Apply a retention-rate sanity clamp and flag extremes (Issue 4).
5. Once fallbacks are in place, retrain the model with active-period originations included to
   close the distributional gap permanently.
