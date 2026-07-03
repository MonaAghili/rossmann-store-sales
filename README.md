# Rossmann Store Sales — Learning ML Engineering Step by Step

An end-to-end, step-by-step walkthrough of forecasting daily retail sales — from raw CSVs to a submittable prediction file — built entirely with **pandas**, **scikit-learn**, and **matplotlib**. Every step in the notebook documents *what* we're doing, *why* it matters, and *what could go wrong*, so it doubles as a teaching resource as well as a working pipeline.

## Competition Goal

Forecast daily sales for 1,115 Rossmann drug stores across Germany for a 48-day window (Aug–Sep 2015), using ~2.5 years of historical daily sales plus static store metadata.

**Evaluation metric:** RMSPE (Root Mean Squared Percentage Error) — see [below](#the-metric-rmspe).

---

## Tech Stack

- **pandas / numpy** — data loading, cleaning, feature engineering
- **matplotlib** — all exploratory and diagnostic charts
- **scikit-learn** — `LinearRegression`, `StandardScaler`, and `HistGradientBoostingRegressor`

No external boosting libraries (LightGBM, XGBoost, CatBoost) are used — `HistGradientBoostingRegressor` gives comparable histogram-based gradient boosting performance while keeping the entire pipeline inside one ecosystem.

## Requirements

```text
pandas
numpy
matplotlib
scikit-learn
jupyter
```

## How to Run

1. Place `train.csv`, `test.csv`, `store.csv`, and `sample_submission.csv` in the project root (already present here).
2. Open `rossmann.ipynb` and run all cells top to bottom.
3. The final cell writes `submission.csv` in the same format as `sample_submission.csv` (`Id, Sales`).

---

## Datasets

### `train.csv` — 1,017,209 rows | 9 columns
Historical daily sales per store from **2013-01-01 to 2015-07-31**.

| Column | Type | Description |
|---|---|---|
| `Store` | int | Unique store ID (1–1115) |
| `DayOfWeek` | int | 1=Monday … 7=Sunday |
| `Date` | str | Date of the record |
| `Sales` | int | **Target variable** — daily turnover in € |
| `Customers` | int | Number of customers that day (NOT available in test) |
| `Open` | int | 1=open, 0=closed |
| `Promo` | int | 1=running a promo that day |
| `StateHoliday` | str | 0=none, a=public, b=Easter, c=Christmas |
| `SchoolHoliday` | int | 1=public schools closed that day |

**Key observation:** When `Open=0`, `Sales=0` always (confirmed on all 172,817 closed-store rows). These rows are dropped before training — keeping them would teach the model that 0 is a normal sales value, which it is not.

---

### `test.csv` — 41,088 rows | 8 columns
Same columns as train **minus `Sales` and `Customers`**. Period: **2015-08-01 to 2015-09-17** — starts the day immediately after train ends, so there is no time gap between train and test.

| Column | Notes |
|---|---|
| `Id` | Row identifier used for submission |
| `Open` | 11 missing values — filled with 1 (assume open) |

---

### `store.csv` — 1,115 rows | 10 columns
Static metadata about each store. Joined to train/test on `Store`.

| Column | Type | Description |
|---|---|---|
| `Store` | int | Store ID |
| `StoreType` | str | Store model: a, b, c, d |
| `Assortment` | str | Product range: a=basic, b=extra, c=extended |
| `CompetitionDistance` | float | Distance (m) to nearest competitor (3 missing) |
| `CompetitionOpenSinceMonth` | float | Month competitor opened (354 missing) |
| `CompetitionOpenSinceYear` | float | Year competitor opened (354 missing) |
| `Promo2` | int | 1=store participates in a recurring promo |
| `Promo2SinceWeek` | float | Week Promo2 started (544 missing = no Promo2) |
| `Promo2SinceYear` | float | Year Promo2 started (544 missing) |
| `PromoInterval` | str | Months Promo2 is active e.g. "Jan,Apr,Jul,Oct" (544 missing) |

### `sample_submission.csv`

Kaggle's submission format template (`Id, Sales`). It is never loaded by the notebook — it exists purely as a reference for the expected output shape, which `submission.csv` already matches.

---

## The Metric: RMSPE

$$\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i - \hat{y}_i}{y_i}\right)^2}$$

- It is a **percentage** error, so it penalises mistakes on small-sales days proportionally harder.
- A store that sells €100 and you predict €200 is penalised the same as a store that sells €10,000 and you predict €20,000.
- Common pitfall: including days when `Sales=0` causes division by zero → always filter them out (implemented as a mask inside the `rmspe()` helper).
- Because RMSPE cares about *proportional* error, the whole pipeline trains on `log1p(Sales)` rather than raw `Sales` — optimising squared error on the log scale is a close proxy for optimising percentage error on the original scale.

---

## Notebook Walkthrough

Everything lives in a single notebook, **`rossmann.ipynb`**, structured as 18 numbered steps grouped into versions. Each step is preceded by a markdown cell answering: *What are we trying to learn? Why does it matter? What could go wrong?*

### Steps 1–5 — First look and a naive baseline

- Load all three CSVs, inspect dtypes and sample rows.
- Confirm date ranges (train ends exactly where test begins — no gap) and locate every missing value.
- Confirm closed stores (`Open=0`, 172,817 rows) always have `Sales=0`, so they're safe to exclude.
- Plot the raw vs. log(Sales) distribution — raw sales is heavily right-skewed; log-sales is close to normal, justifying the log-target choice used for every model afterward.
- Build the simplest possible baseline: **median sales per store** (computed on open days only), submit it, and score it against training data as a benchmark: **RMSPE = 0.3733**. Every subsequent model must beat this.

### Version 1 — Data Cleaning (Step 6)

- Parse `Date` to datetime; normalise `StateHoliday` to a consistent string type (raw file mixes `0` as int and str).
- Fill `test['Open']` NaNs with 1 (assume open).
- Fill `store.csv` gaps with explicit, documented assumptions:
  - `CompetitionDistance` → max observed distance (no nearby competitor)
  - `CompetitionOpenSinceMonth/Year` → 0 (unknown / treated as always-open)
  - `Promo2SinceWeek/Year`, `PromoInterval` → 0 / empty (store never joined Promo2)
- Merge `store.csv` into both `train` and `test` on `Store`.

### Version 2 — Exploratory Data Analysis (Steps 7–12)

| Step | Finding |
|---|---|
| 7. Day of week | Monday (mean €8,216) and Sunday (€8,225) are highest; Saturday is lowest (€5,875) — most stores are closed Sundays, so the few that stay open see unusually high demand. |
| 8. Sales trend | Weekly totals and monthly medians reveal clear year-over-year seasonality with holiday spikes — motivates calendar features. |
| 9. Promo effect | Running a promo lifts median sales from €5,459 → €7,649 (**+40.1%**), consistent across all store types (`a`–`d`). |
| 10. Holiday effects | State holidays *increase* median sales when the store is open (None €6,368 → Easter €8,423, Christmas €8,397); school holidays have a smaller positive effect (€6,326 → €6,562). |
| 11. Store type / assortment | Store type `b` clearly outsells all others (median €8,516 with no promo vs ~€5,300–5,550 for `a`, `c`, `d`) — but only 17 stores are type `b`, and it is the only type stocking assortment `b` ("extra"). |
| 12. Competition distance | Correlation with store-median sales is weak and slightly *negative* (raw: −0.050, log-distance: −0.100) — counter-intuitively, being close to a competitor doesn't hurt sales much, likely because competitors cluster in high-traffic areas. Log-distance is used as a feature since it's the stronger of the two signals. |

### Version 3 — Feature Engineering (Steps 13–15)

**Calendar features** (`add_calendar_features`): `Year`, `Month`, `Day`, `WeekOfYear`, `IsWeekend`, and `DaysToChristmas` (days until Dec 25 of that year, clipped at 0 once Christmas has passed).

**Competition & Promo2 features** (`add_competition_features`, `add_promo2_features`):

- `LogCompetitionDistance` — log1p of distance, per the EDA finding above.
- `CompetitionOpenMonths` — months elapsed since the competitor opened (clipped at 0 if not yet open).
- `IsPromo2Active` — whether the store's *recurring* promo (`Promo2`) is active on this specific date, computed by combining `PromoInterval` (which months it runs), `Promo2SinceYear`, and `Promo2SinceWeek`. This is a genuinely non-trivial feature: `Promo2` in the raw data only says a store *ever* participates, not whether it's active *today*.
- `Promo2Months` — how many months Promo2 has been running as of this date (0 for stores that never joined).

**Modelling dataset prep** (Step 15):

- Categorical columns (`StoreType`, `Assortment`, `StateHoliday`) encoded as integer category codes.
- Closed-store rows dropped from train (844,392 rows remain).
- Target: `LogSales = log1p(Sales)`.
- **Chronological train/validation split** — the last 6 weeks of train data become the validation set (2015-06-20 → 2015-07-31, 40,282 rows), matching the ~48-day length of the actual test period. Everything before that is training data (804,110 rows). A random split would leak future information into training; this simulates the real forecasting scenario.
- Final feature set (20 columns): `Store, DayOfWeek, Open, Promo, StateHoliday, SchoolHoliday, StoreType, Assortment, CompetitionDistance, Promo2, Year, Month, Day, WeekOfYear, IsWeekend, DaysToChristmas, LogCompetitionDistance, CompetitionOpenMonths, IsPromo2Active, Promo2Months`.

### Version 4 — Linear Regression (Step 16)

A `StandardScaler` + `LinearRegression` baseline, trained on `log(Sales)` and evaluated back on the original scale via `expm1()`. This establishes the full train → predict → inverse-transform → score loop that every later model reuses.

### Version 5 — Gradient Boosting (Step 17)

`sklearn.ensemble.HistGradientBoostingRegressor`, scikit-learn's native histogram-based gradient boosting implementation (closest in-ecosystem analog to LightGBM):

```python
HistGradientBoostingRegressor(
    loss='squared_error',
    learning_rate=0.05,
    max_leaf_nodes=127,
    min_samples_leaf=20,
    max_iter=2000,
    early_stopping=True,
    n_iter_no_change=50,
    validation_fraction=0.1,
    random_state=42,
)
```

Early stopping halts training once validation loss (computed on an internal 10% holdout of the training data) stops improving for 50 rounds, removing the need to hand-tune the number of boosting iterations.

### Version 6 — Final Predictions (Step 18)

The final model is **refit on all available training data** (not just the pre-validation split) using the iteration count discovered via early stopping — the validation set's only job was to measure performance honestly, so the final model gets to see every row of history. Predictions are generated on `test`, converted back from log-space, and closed stores (`Open=0`) are force-set to `Sales=0` since the model never trained on closed-store rows and shouldn't be trusted to predict them. Output: `submission.csv`.

---

## Results (validation set, RMSPE)

| Model | RMSPE | vs. Baseline |
|---|---|---|
| Baseline (median sales per store) | 0.3733 | — |
| Linear Regression | 0.4470 | worse than baseline |
| **HistGradientBoostingRegressor** | **0.1406** | **−62.3%** |

Linear Regression actually underperforms the naive median baseline — it can't capture the non-linear, interaction-heavy structure in the data (store-specific seasonality, promo effects that vary by store type, etc.). Gradient boosting closes that gap decisively, cutting error by 62% versus the baseline and 68.5% versus linear regression.

## Output

`submission.csv` — 41,088 rows, columns `Id, Sales`, matching `sample_submission.csv`'s format exactly.

---

## Key Facts to Keep in Mind

- Train: 2.5 years of data across 1,115 stores; test: only 856 distinct stores (259 stores have no test rows).
- The gap between train end (2015-07-31) and test start (2015-08-01) is **zero days** — no time-gap leakage concern.
- `Customers` is a powerful predictor but is **not available at prediction time** — it must never be used as a feature.
- Stores are closed on Sundays in Germany in most cases — confirmed by the data (Sunday sales, when present, come from a small subset of stores that stay open).
- Store type `b` is rare (17 stores) but sells substantially more than other types and is the only type offering the "extra" assortment — worth watching for in error analysis, since a small, unusual group like this can be under- or over-fit easily.

## How to Make This Model Better

Roughly in order of expected impact for the effort involved:

1. **Lag and rolling-window features.** The current feature set has no memory of recent sales at all — no "sales last week," "sales same day last year," or rolling averages. These are historically the single biggest lever in this exact competition (top Kaggle solutions lean heavily on them). Candidates: `Sales` lagged 1/7/14/364 days, rolling 7/30/90-day mean and std per store, days since the store's last promo. Care is needed to compute these **only from past data relative to each row** — otherwise validation/test will leak information from the future.

2. **Per-store and per-store-type target statistics.** Beyond the raw `Store` ID (which the model can only memorize, not generalize from), engineered aggregates like each store's historical mean/median sales, sales volatility, or promo sensitivity would let the model reason about *why* a store sells more, not just *that* it does.

3. **Hyperparameter tuning.** `learning_rate`, `max_leaf_nodes`, and `min_samples_leaf` were set once by hand and never tuned. A `RandomizedSearchCV` (or manual grid) using a time-series-aware split — `sklearn.model_selection.TimeSeriesSplit`, or repeating the existing chronological holdout across a few different cut dates — would likely give a modest but easy improvement.

4. **Feature importance and pruning.** `HistGradientBoostingRegressor` doesn't expose `.feature_importances_` directly, so use `sklearn.inspection.permutation_importance` on the validation set. Some current features (e.g. raw `CompetitionDistance` alongside its log transform, or `Promo2` alongside the more informative `IsPromo2Active`/`Promo2Months`) may be redundant or actively unhelpful — pruning them can reduce noise and overfitting risk.

5. **Residual/error analysis.** Break down validation error by store type, `Promo`, `StateHoliday`, and day of week to find where the model is systematically off. Store type `b` (only 17 stores, but the highest sales — see [Key Facts](#key-facts-to-keep-in-mind)) is a natural place to check for under/overfitting given how few examples it has.

6. **Model ensembling.** Averaging (or stacking) the `HistGradientBoostingRegressor` with a second, differently-biased model — e.g. `RandomForestRegressor`, or the same gradient booster trained with a different `random_state`/subsample — often shaves a bit more error off by cancelling out uncorrelated mistakes.

7. **Per-store or per-store-type models.** Instead of one global model, training separate models per `StoreType` (or even per store, if data volume allows) can capture store-specific dynamics the shared model has to average away. This trades simplicity and training time for potential accuracy — worth trying only after the cheaper improvements above are exhausted.

8. **Better validation.** A single 6-week holdout gives one noisy estimate of generalization performance. Repeating the chronological split at multiple points in history (a rolling-origin / walk-forward validation) and averaging RMSPE across them would give a more trustworthy signal for comparing model changes.
