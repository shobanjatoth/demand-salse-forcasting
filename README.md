# Retail Demand Forecasting — Walmart Store Sales

**Project:** Retail Demand Forecasting
**Dataset:** Walmart Store Sales (train.csv, test.csv, features.csv, stores.csv)
**Role:** AI Engineer
**Organization:** NeuzenAI IT Solutions Pvt Ltd

## Problem Statement

Walmart needs to predict weekly sales demand across stores and departments in the
face of changing customer behavior, seasonality, holidays, promotions, weather and
economic conditions. This project builds a machine-learning forecasting pipeline
that uses historical sales together with external variables (temperature, fuel
price, CPI, unemployment, markdowns) to improve inventory planning, operational
efficiency and business decision-making.

## Repository Contents

| File | Description |
|---|---|
| `final_project.ipynb` | Full analysis notebook: EDA, hypothesis tests, feature engineering, model training, evaluation |
| `Retail_Demand_Forecasting_Process_Flow_Document.pdf` | Technical blueprint of the pipeline (ingestion → cleaning → feature engineering → training/validation → prediction), with a visual process-flow diagram |
| `README.md` | This file |

## Data

Four raw files are combined into a single modeling table:

- **train.csv** — Store, Dept, Date, Weekly_Sales, IsHoliday
- **test.csv** — Store, Dept, Date, IsHoliday (target withheld)
- **features.csv** — Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday (Store × Week grain)
- **stores.csv** — Type (A/B/C), Size (Store grain)

`train`/`test` are each left-joined to `features` on `[Store, Date, IsHoliday]` and
to `stores` on `Store`, producing:

- Train: 421,570 rows × 16 columns
- Test: 115,064 rows × 15 columns

No duplicate rows were found. MarkDown1–5 are 64–74% missing (structural — most
promotions simply weren't running), which is handled with missing-indicator flags
plus zero-imputation rather than mean/median imputation.

## Pipeline Overview

1. **Data Ingestion** — load, type-cast, validate, and merge the four sources into one table.
2. **Data Cleaning & Transformation** — missing-value handling (indicator + zero-fill for markdowns), outlier
   quantification (IQR + Z-score, not blanket removal), categorical encoding (`get_dummies`), and
   collinearity pruning (drop |corr| > 0.95 and zero-variance features).
3. **Exploratory Data Analysis** — univariate/bivariate analysis, correlation heatmaps, seasonality and
   holiday-impact visualizations, ANOVA (store type) and t-test (holiday vs non-holiday) hypothesis tests
   (both significant at p < 0.05).
4. **Feature Engineering** — calendar features, per Store-Dept sales lags (1/2/4 weeks) and rolling
   mean/std, holiday-proximity, store/department sales aggregates, and a holiday × markdown interaction
   term. Feature set trimmed using LightGBM feature importances.
5. **Model Training & Validation** — chronological (time-respecting) 80/20 split; XGBoost, LightGBM, and a
   2-layer LSTM are trained and compared.
6. **Prediction & Post-Processing** — predictions clipped to be non-negative; scored with MAE, RMSE, MAPE,
   R², and a holiday-weighted MAE (WMAE, matching the Kaggle competition metric) across train and test sets.

See **`Process_Flow_Document.pdf`** for the full technical walkthrough of every stage, including the
rationale behind each engineered feature and each modeling choice.

## Models Compared

| Model | Notes |
|---|---|
| XGBoost Regressor | `n_estimators=150`, `max_depth=7`, `learning_rate=0.1` |
| LightGBM Regressor | `n_estimators=200`, `learning_rate=0.1`; also used to drive feature-importance-based selection |
| LSTM (2-layer) | `LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1)`, MinMax-scaled 4-week input sequences per Store-Dept |

Final model selection and the comparative performance table are produced by the notebook's
`generate_experiment_matrix()` function, which reports MAE, WMAE, RMSE, MAPE and R² for every model on
both the train and test partitions.

## How to Reproduce

```bash
# 1. Install dependencies
pip install numpy pandas matplotlib seaborn scipy scikit-learn missingno \
            xgboost lightgbm tensorflow optuna

# 2. Place train.csv, test.csv, features.csv, stores.csv in /content (or update paths)

# 3. Run the notebook top to bottom
jupyter nbconvert --to notebook --execute final_project.ipynb
```

The notebook is organized in the same order as the pipeline above (Data Ingestion → Cleaning → EDA →
Feature Engineering → Encoding → Feature Selection → Train/Test Split → Model Building), so running it
sequentially reproduces every result.

## Key EDA Findings

- Sales are strongly seasonal, with sharp holiday-season spikes (Nov–Dec) followed by a January slowdown.
- Sales are highly concentrated: a handful of stores (notably Store 20, Store 4) and departments (notably
  Dept 92, 95, 38, 72) account for a disproportionate share of revenue.
- Continuous macro/environmental variables (temperature, fuel price, CPI, unemployment) show very weak
  linear correlation with Weekly_Sales — internal factors (store, department, seasonality, holidays) matter
  far more than external economic conditions.
- Store Type and holiday status both have a statistically significant effect on weekly sales (ANOVA
  F = 7764.43, p ≈ 0; t-test t = 8.29, p ≈ 0).

## Status / Next Steps

This README and the accompanying Process Flow Document cover the pipeline architecture (data ingestion
through prediction/post-processing). Best-model selection with quantified trade-offs, deep-dive evaluation
(residual analysis, robustness by holiday/store-type/markdown condition, time-series cross-validation), and
model explainability (SHAP global/local, LIME, business translation, fairness across store types) are the
next deliverables to be documented once the notebook's final model comparison output is finalized — happy
to produce those as a follow-up.
