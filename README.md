# Retail Demand Forecasting — Walmart Store Sales

**NeuzenAI IT Solutions Pvt Ltd — Technical Assignment (AI Engineer Role)**

A weekly sales demand forecasting pipeline for Walmart stores, built following the
**CRISP-ML(Q)** methodology (Business & Data Understanding → Data Preparation →
Modeling → Evaluation → Deployment/Monitoring).

## Overview

The goal is to forecast `Weekly_Sales` per store/department using historical
Walmart sales data, store metadata, and external features (temperature, fuel
price, CPI, unemployment, and promotional markdowns).

## Data

Source: Kaggle "Walmart Recruiting — Store Sales Forecasting" dataset.

| Dataset | Description |
|---|---|
| `train.csv` | Historical weekly sales by Store/Dept |
| `test.csv` | Held-out period to forecast |
| `stores.csv` | Store metadata (Type, Size) |
| `features.csv` | Temperature, Fuel_Price, MarkDown1-5, CPI, Unemployment, IsHoliday |

Datasets are merged with `pandas.merge()` on `Store`, `Dept`, and `Date`.

- Train shape: **(421,570, 16)**
- Test shape: **(115,064, 15)**
- No duplicate rows
- Missing values in MarkDown1–5 (~64–74% missing)

## Data Cleaning

- **Weekly_Sales**: negative values (returns/refunds exceeding sales) are set to
  `0` rather than dropped, to preserve a continuous weekly time index.
- **MarkDown1–5**: missing values filled with `0` (assumes no promotion ran).

## Exploratory Data Analysis

- `Weekly_Sales` is strongly right-skewed (skewness 3.26, kurtosis 21.49);
  `log1p` transform considered for stabilization.
- Clear seasonal pattern — sales spike sharply in the holiday season and drop
  in January.
- Sales concentrated in a few stores (20, 4) and departments (92, 95, 38, 72).
- External economic factors (temperature, fuel price, CPI, unemployment) show
  very weak linear correlation with sales (|r| ≤ 0.05) — seasonality, holidays,
  and store/department effects dominate instead.

## Feature Engineering

- Calendar features: year, week number, quarter
- Lag features and rolling mean/std of sales (recent sales history)
- Interaction features: promotions × holidays × weather × store size
- Store-level average/variability of sales
- One-hot encoding of `Type` and `IsHoliday`

## Modeling

**Split:** chronological (time-ordered) train/test split — no random shuffling,
to avoid look-ahead bias.

**Models compared:**
1. Linear Regression (baseline)
2. XGBoost
3. LightGBM
4. SARIMAX

**Validation:** `TimeSeriesSplit` (forward-chaining CV).
Mean CV RMSE (tuned XGBoost): **4,139.14**

**Hyperparameter tuning** (XGBoost): `n_estimators=812`, `max_depth=10`,
`learning_rate≈0.0102`, `subsample≈0.869`, `colsample_bytree≈0.696`,
`min_child_weight=2`, `gamma≈4.52`, `reg_alpha≈0.844`, `reg_lambda≈2.52`.

### Results

| Model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| **Tuned XGBoost (selected features)** | **1,258.89** | **2,700.30** | **2,141.10** | **0.98** |
| XGBoost | 1,370.18 | 2,816.52 | 12,042.64 | 0.98 |
| LightGBM | 1,394.78 | 2,869.92 | 3,692.28 | 0.98 |
| Linear Regression | 2,216.15 | 3,529.20 | 9,789.84 | 0.97 |
| SARIMAX | 1,703,759.28 | 2,129,933.60 | 3.68 | -0.51 |

**Selected model:** Tuned XGBoost with selected features — best accuracy/speed
trade-off for batch and near-real-time retail forecasting.

## Explainability

- **Feature importance / SHAP:** `Sales_Lag_1` dominates, followed by
  `Sales_Lag_2`, `Sales_Lag_4`, department/store averages, calendar features,
  and markdowns.
- **Local interpretability:** SHAP waterfall/force plots (or LIME) used to
  explain individual forecasts (normal week, holiday week, discounted week).
- **Business takeaway:** recent sales history is the strongest driver — stores
  should monitor short-term demand trends and build inventory ahead of
  holidays. Markdowns boost sales but are secondary to underlying demand.

## Evaluation & Robustness

- Residual analysis (residuals vs. observation, distribution, residuals vs.
  fitted) shows residuals centered near zero with heavier variance at higher
  predicted sales.
- Robustness checked separately across holiday vs. non-holiday weeks, store
  types, and markdown levels.
- Fairness: performance compared across store types/sizes to catch systematic
  error disparities.

## Limitations & Future Work

- XGBoost is less interpretable than linear/statistical baselines and needs
  ongoing tuning.
- Add external variables (extended promotions calendar, local weather/events).
- Explore model ensembling (XGBoost + LightGBM).
- Periodic retraining/monitoring to handle sales-pattern drift.

## Repository Contents

| File | Description |
|---|---|
| `NEUZENAI_Technical_Assignment.docx` | Full write-up with all charts/tables, regenerated as a Word document |
| `README.md` | This file — project summary |

## Metrics Glossary

- **RMSE** — Root Mean Squared Error; penalizes large errors heavily.
- **MAE** — Mean Absolute Error; average absolute prediction error.
- **MAPE** — Mean Absolute Percentage Error; error as a % of actuals.
- **R²** — Proportion of variance in sales explained by the model.
- **WMAE** — Weighted MAE, giving extra weight to holiday-week errors.
