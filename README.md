# House Price Regression — End-to-End Machine Learning System

Predict the **median house value** of California districts from census features, with a reproducible
training pipeline, a documented evaluation protocol, explainability, robustness checks and a Flask web
application + REST API that serve the saved models **without retraining**.

> **Scope.** This is a **supervised regression** project. Classification and clustering are
> intentionally **not** part of the system (per the project decision); every step below serves the
> regression task only.

| | |
|---|---|
| **Task** | Regression — predict `median_house_value` (USD) |
| **Dataset** | California housing districts (`data/housing.csv`): 20,640 rows × 10 columns |
| **Selected model** | `xgboost_tuned` (XGBoost Regressor, tuned) |
| **Cross-validation (5-fold, training split)** | RMSE **$44,809** ± $1,247 · MAE $28,952 · R² 0.8495 |
| **Held-out test set (15%)** | RMSE **$43,885** · MAE $28,572 · R² **0.8530** · MAPE 16.2% |
| **Stack** | Python 3.13, Flask 3.1, scikit-learn 1.10, XGBoost 3.5, pandas 3.1, SHAP 0.54, Plotly, pytest |
| **Artifacts** | Pretrained models, figures and metadata are committed in `artifacts/` so the app runs immediately |

---

## 1. Quick start

### 1.1 Environment

```powershell
# Windows (PowerShell)
cd Regression_Project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
cd Regression_Project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 1.2 Run the application

Trained artifacts already exist in `artifacts/`, so you can start the app straight away:

```powershell
python run.py                  # Flask dev server  -> http://127.0.0.1:5000
python run.py --production     # waitress server   -> http://127.0.0.1:5000 (Windows & Linux)
python run.py --port 8000      # custom port
```

The app **never retrains** at startup: it loads `artifacts/metadata.json` and lazily loads the chosen
`artifacts/models/<name>.joblib` (preprocessing pipeline + fitted model in one file).

### 1.3 Reproduce everything from scratch (optional)

The shipped artifacts were produced by the following commands (run from the project root, with the
virtual environment active):

| Order | Command | What it does | Typical runtime |
|---|---|---|---|
| 1 | `python -m src.train` | Data audit → train 6 models + 2 tuned models → 5-fold CV → test evaluation → save pipelines, metadata, diagnostics | ~2 min |
| 2 | `python -m src.eda` | 12 EDA questions, 12 figures, 6 insights → `reports/eda_report.json` | ~15 s |
| 3 | `python -m src.experiments` | Controlled experiments E01–E07 → `reports/experiments.json`, `reports/experiments_summary.md` | ~1–2 min |
| 4 | `python -m src.explain` | Global SHAP explanation of the selected model → `artifacts/shap_global.json` | ~15 s |
| 5 | `python -m src.robustness` | Robustness stress suite → `reports/robustness.json` | ~5 s |
| 6 | `python -m pytest` | Test suite (validation, pipeline, API, pages, robustness) | ~10 s |

Helpers: `python -m src.train --quick` (smaller tuning budget/subsample for smoke runs) and
`python -m src.train --skip-tuning` (base models only). Steps 2–5 depend on step 1 and should be run
in that order. The full walkthrough notebook is `notebooks/01_eda_and_modeling.ipynb`.

---

## 2. Dataset

`data/housing.csv` contains one row per California district (1990 US census):

| Column | Type | Meaning |
|---|---|---|
| `longitude`, `latitude` | numeric | District location |
| `housing_median_age` | numeric | Median house age (years, capped at 52) |
| `total_rooms`, `total_bedrooms` | numeric | Rooms / bedrooms in the district |
| `population`, `households` | numeric | District population and household count |
| `median_income` | numeric | Median income (tens of thousands of USD) |
| `ocean_proximity` | categorical | `1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN` |
| `median_house_value` | numeric | **Target** — median house value (USD, capped at $500,001) |

### Data audit and cleaning decisions

The audit is implemented in `src/data.py` and stored in `artifacts/metadata.json["audit"]`.

| Finding | Decision |
|---|---|
| **207 missing values** in `total_bedrooms` (1.0% of rows), no other missing cells | Keep all rows; impute with the **training median** learned inside the saved pipeline. Note: with the split seed used, all 207 naturally missing rows fall into the test split, so the imputer is genuinely exercised at evaluation time. |
| Category spelling variants `<1H OCEAN` vs `1H OCEAN` | Normalised to `1H OCEAN` (`<1H OCEAN` covers 9,136 rows, 44.3%) so the encoder does not split one category into two. |
| 0 duplicate rows, 0 non-positive rooms/households, 0 rows with bedrooms > rooms | No rows removed. |
| 3 rows with more households than population | Plausible small district records; kept, flagged as a soft warning at prediction time. |
| Heavy right-skew in count features (skewness 3.4–4.9) | Real large districts, not errors — **kept** (E02 confirms winsorising hurts). |
| 965 rows (4.68%) at the artificial target cap of $500,001 | Documented limitation; cannot be corrected from the provided data. |
| `ISLAND` category has only 5 districts | Kept; rare-category uncertainty documented, encoder tolerates rare/unseen categories. |

**Engineered features** (created inside the pipeline): `rooms_per_household`,
`bedrooms_per_rooms`, `population_per_household`. 8 numeric raw inputs + 3 engineered ratios + 5
one-hot ocean columns = **16 features** seen by each estimator (the 9 raw inputs include the string
`ocean_proximity` column, which becomes 5 numeric columns).

---

## 3. Project structure

```
Regression_Project/
├── config.py                    Central paths, feature lists, valid ranges, seeds, split settings
├── run.py                       Local launcher (Flask dev server or waitress)
├── wsgi.py                      WSGI entry point (`gunicorn ... wsgi:application`)
├── Procfile                     Deployment process definition
├── Dockerfile / .dockerignore   Container build
├── requirements.txt             Pinned dependencies
├── data/housing.csv             Raw dataset (20,640 × 10)
├── artifacts/
│   ├── models/*.joblib          8 fitted end-to-end pipelines (preprocessing + model)
│   ├── metadata.json            Leaderboard, metrics, audit, drift reference, limitations
│   ├── shap_global.json         Global SHAP values of the selected model
│   ├── figures/*.png            EDA, diagnostics, experiment and SHAP figures
│   └── batch/                   Saved batch-prediction outputs (runtime, cleaned by limit)
├── reports/
│   ├── eda_report.json          Questions, answers, chart types, insights
│   ├── experiments.json         Raw E01–E07 results
│   ├── experiments_summary.md   Human-readable E01–E07 report
│   ├── model_comparison.csv     Flat leaderboard
│   └── robustness.json          Robustness stress-test results
├── sample_inputs/               Example CSVs (clean, reordered/aliased, messy, missing columns)
├── notebooks/
│   ├── 01_eda_and_modeling.ipynb   Executed end-to-end walkthrough (reproducible)
│   └── legacy_Regression_Project_baseline.ipynb   Original notebook kept for reference
├── src/
│   ├── data.py                  Loading, cleaning, audit, dataset summary, train/test split
│   ├── features.py              Picklable transformers + feature-engineering/preprocessing pipelines
│   ├── models.py                Model zoo, tuned-model factory, search spaces
│   ├── train.py                 CV evaluation, tuning, final fit, artifact + diagnostic saving
│   ├── evaluate.py              Regression metrics, CV helper, diagnostic plots
│   ├── experiments.py           Controlled experiments E01–E07
│   ├── eda.py                   12 EDA questions, 8 chart types, figures, insights
│   ├── explain.py               SHAP global + per-prediction explanations (all models)
│   ├── inference.py             Shared validation, prediction, CSV parsing, drift detection
│   ├── registry.py              Metadata loading + model cache
│   └── robustness.py            Stress tests on the saved pipeline
├── app/
│   ├── __init__.py              Flask factory, AppState, error handlers
│   ├── routes.py                HTML pages + JSON REST API
│   ├── charts.py                Plotly dataset charts
│   ├── templates/               base, index, dataset, predict, batch, models, experiments, about, error
│   └── static/                  CSS + hero image
├── tests/                       pytest suite (76 tests)
├── requirements.txt
└── README.md
```

All paths in `config.py` are derived from the project location, so scripts work from any working
directory as long as they are invoked as modules (`python -m src.train`).

---

## 4. Workflow and methodology

### Step 1 — Data loading, audit, cleaning (`src/data.py`)

1. `load_raw()` reads `data/housing.csv`.
2. `audit()` reports missing cells, duplicate rows and duplicate feature rows, invalid consistency
   checks, rare categories, target-cap rows and category counts before/after cleaning.
3. `clean()` normalises `ocean_proximity` (`<1H OCEAN` → `1H OCEAN`), coerces numeric columns and
   keeps every row. Cleaning is deterministic and shared with inference, so training and serving see
   the same representation.
4. `split_xy()` returns the 9 raw inputs and `median_house_value`.

### Step 2 — Exploratory data analysis (`src/eda.py`)

12 analytical questions answered with clear titles, labelled axes and the **8 required chart types**:

| # | Question | Chart type | Key finding |
|---|---|---|---|
| 1 | How is the median house value distributed, and is it capped? | histogram | Right-skewed; mean $206,856, median $179,700; 965 districts (4.7%) at the $500,001 cap |
| 2 | How strongly does median income drive house value? | scatter | Pearson r = 0.688, strongest numeric signal; flat at the cap |
| 3 | Which ocean-proximity category has the highest median value? | bar | `ISLAND` $414,700 → `INLAND` $108,500; `NEAR BAY` is 2.2× `INLAND` |
| 4 | How are districts distributed across ocean-proximity categories? | pie | `1H OCEAN` 44.3%, `INLAND` 31.7%; `ISLAND` only 5 districts |
| 5 | Where are the expensive districts located? | bubble | High values cluster on the coast; only 5.4% of >$300k districts are `INLAND` |
| 6 | How does value change with latitude? | line | Non-linear spatial pattern peaking in the Bay Area band (37–38°N, $238,600) |
| 7 | How does value grow across income deciles? | area | $90,600 (lowest decile) → $389,200 (highest), monotonic and slightly concave |
| 8 | Does housing median age affect house value? | box | Weak effect: group medians only $166,100–$197,500 |
| 9 | Which numeric features are skewed with extreme districts? | box | Skewness 3.4–4.9 in count features; valid large districts, retained |
| 10 | Which numeric features correlate most with the target? | bar | `median_income` r = 0.69; location negatively correlated |
| 11 | How do numeric features relate to each other? | bar | Counts are strongly inter-correlated (e.g. rooms~bedrooms r = 0.93), no perfect collinearity |
| 12 | Does crowding matter, and how does preprocessing change data? | scatter + histogram | Rooms per household r = 0.15 adds signal; scaling changes units, not shape; 207 values imputed |

Outputs: `artifacts/figures/01_*.png … 12_*.png` and `reports/eda_report.json` (questions, answers,
insight bullets, figure list). The `/dataset` page renders the report and interactive Plotly charts.

**Insights that shaped modelling:** income is the primary driver (so it must never be dropped);
coastal premium is categorical and strong; location effects are non-linear (trees beat linear
models); count ratios add signal beyond raw counts; missingness is small and isolated.

### Step 3 — Leak-free preprocessing pipeline (`src/features.py`)

Each model is saved as **one scikit-learn `Pipeline`** containing its own preprocessing:

```
features:    DataFrameNormalizer -> DistrictFeatureAdder
preprocess:  ColumnTransformer(
                 num: SimpleImputer(median) -> StandardScaler
                 cat: SimpleImputer(constant='missing') -> OneHotEncoder(handle_unknown='ignore')
             )
model:       estimator
```

* `DataFrameNormalizer` fixes column order, coerces numeric values (garbage → `NaN`) and normalises
  ocean labels, so reordered/extra/misspelled input columns behave identically in training and serving.
* `DistrictFeatureAdder` derives the three ratio features; division by zero becomes `NaN` and is
  imputed by the learned imputer.
* All learned statistics (medians, scaler means/stds, encoder categories) are fitted **only on the
  training split** and pickled with the model. `tests/test_preprocessing.py` verifies that the saved
  imputer uses the training median, not the full-dataset median.
* Unknown categories are encoded as an all-zero one-hot vector (`handle_unknown="ignore"`).
* Custom transformers are picklable, cloneable scikit-learn estimators (no `sklearn_features` or
  notebook-defined classes in the serving path).

### Step 4 — Models and evaluation protocol (`src/models.py`, `src/train.py`, `src/evaluate.py`)

* **Split:** single stratified-by-nothing random 85/15 split with seed 42 → 17,544 train / 3,096 test
  rows. The test set is never used for selection.
* **Selection:** 5-fold shuffled CV RMSE **on the training split only**; the model with the lowest
  CV RMSE is selected. The held-out test set is scored once for reporting.
* **Tuning:** `RandomizedSearchCV` (8 candidates, 3-fold CV on a 9,000-row training-split subsample)
  for Random Forest and XGBoost. The tuned estimators are added to the leaderboard as
  `random_forest_tuned` and `xgboost_tuned`.
* **Reported metrics:** RMSE, MAE, MSE, R², MAPE; CV mean ± std (RMSE, MAE, R²); training time;
  inference time per 1,000 rows; serialized model size.

**Leaderboard** (sorted by CV RMSE; reproduced by `python -m src.train`):

| Model | Family | CV RMSE (5-fold) | CV MAE | Test RMSE | Test MAE | Test R² | Test MAPE | Train time | Size |
|---|---|---|---|---|---|---|---|---|---|
| **XGBoost Regressor (tuned)** ★ | Gradient boosting | **$44,809 ± 1,247** | $28,952 | **$43,885** | $28,572 | **0.8530** | 16.2% | 30.6 s | 1.17 MB |
| XGBoost Regressor | Gradient boosting | $44,952 ± 1,234 | $29,046 | $43,676 | $28,516 | 0.8544 | 16.2% | 6.1 s | 1.13 MB |
| Random Forest Regressor | Bagging ensemble | $48,954 ± 1,192 | $32,089 | $48,398 | $31,457 | 0.8213 | 17.9% | 6.8 s | 34.30 MB |
| Random Forest Regressor (tuned) | Bagging ensemble | $49,767 ± 1,079 | $33,316 | $49,358 | $32,881 | 0.8141 | 18.8% | 10.4 s | 11.70 MB |
| Decision Tree Regressor | Tree | $58,466 ± 1,776 | $39,346 | $58,340 | $38,643 | 0.7403 | 21.9% | 1.8 s | 0.03 MB |
| Ridge Regression | Linear (regularised) | $67,871 ± 1,253 | $48,844 | $69,605 | $50,121 | 0.6303 | 29.4% |2.0 s | <0.01 MB |
| Linear Regression (OLS) | Linear | $67,873 ± 1,249 | $48,842 | $69,604 | $50,119 | 0.6303 | 29.4% | 2.9 s | <0.01 MB |
| AdaBoost Regressor | Boosting ensemble | $70,567 ± 1,121 | $55,299 | $71,070 | $55,522 | 0.6146 | 35.5% | 10.4 s | 0.06 MB |

★ Selected by lowest CV RMSE. The base XGBoost is marginally better on the test set ($43,676 vs
$43,885), which is within noise; selection was deliberately made on validation (CV) only.

**Interpretation.** Boosted trees capture the non-linear income × location interactions that linear
models miss (~$23k RMSE improvement). Random Forest is stable but worse; AdaBoost with shallow trees
under-fits. The spread between CV and test RMSE is small, so there is no sign of major over-fitting.

Diagnostics saved for the selected model: predicted-vs-actual (`pred_vs_actual.png`), residual
analysis (`residuals.png`), learning curve (`learning_curve.png`), permutation importance
(`feature_importance.png`).

*Residuals:* errors are larger for expensive districts and compressed near the $500k cap.

*Permutation importance caveat:* shuffling any one of the strongly correlated count columns
(`total_rooms`, `longitude`, `latitude`, ...) causes a large RMSE increase; it measures "is this
column used", not a clean driver ranking. SHAP (below) gives a clearer picture.

### Step 5 — Controlled experiments E01–E07 (`src/experiments.py`)

**Protocol:** identical development sample (n = 8,000 random rows from the training split), identical
`KFold(shuffle=True, seed=42)`, metric = CV RMSE (USD), **one factor changed per experiment**, held-out
test set never touched. E01 injects 10% MCAR missingness into `total_bedrooms` because in this split
all naturally missing rows land in the test set. Full tables: `reports/experiments_summary.md`.

| Exp. | Question | Variants (3-fold CV RMSE unless noted) | Takeaway |
|---|---|---|---|
| **E01** | Missing-value treatment | Untreated native NaN $48,062 · Median $48,119 · Mean $48,007 · Zero $48,129 · Drop rows (7,161 left) $48,997 | Imputation strategies and native handling are tied; dropping rows is worse and wastes data |
| **E02** | Outlier treatment | Retain $47,888 · IQR cap $48,172 · Z-score cap $48,293 | Keep valid extreme districts; winsorising slightly hurts |
| **E03** | Feature scaling (5-fold) | OLS: none/std/minmax all $79,146 ± 24,808 · Ridge: none $79,092 · std $79,178 · minmax $79,890 | OLS is scale-invariant; Ridge mildly sensitive; huge fold variance reflects a few hard folds |
| **E04** | Feature engineering / selection | Raw 9 features $48,421 · + 3 ratio features $47,888 · selected 8 $48,570 | Engineered ratios help; pruning to 8 features hurts |
| **E05** | PCA | Linear: none $77,408 → PCA $101,442 · XGBoost: none $47,888 → PCA $58,560 | PCA hurts both families; not used |
| **E06** | Hyper-parameter tuning | RF default $48,954 → tuned $49,767 · XGBoost default $44,952 → tuned **$44,809** (5-fold CV; test shown in leaderboard) | Tuning helps XGBoost slightly (selects final model) but is not guaranteed to help RF on a small budget |
| **E07** | Ensemble: single tree vs AdaBoost | Single depth-3 tree $76,184 · AdaBoost n=10/50/100/200: $72,099 / $70,247 / **$69,601** / $70,332 · lr=0.01/0.1/0.5: $71,484 / $70,436 / $80,613 | Boosting clearly beats one tree; ~100 estimators at lr = 0.05 is best; lr = 0.5 degrades |

Figures: `artifacts/figures/experiment_e01_missing.png`, `experiment_e02_outliers.png`,
`experiment_e03_scaling_LinearRegression.png`, `experiment_e03_scaling_Ridge.png`,
`experiment_e04_features.png`, `experiment_e05_pca.png`, `experiment_e07_ensemble.png`; E06 is table-only.

### Step 6 — Explainability with SHAP (`src/explain.py`)

TreeSHAP on 400 rows of the test set for the selected model (`xgboost_tuned`):

* base value (expected prediction): **$206,775**
* global mean |SHAP| per feature (USD), top 10:

| Rank | Feature | Mean \|SHAP\| (USD) |
|---|---|---|
| 1 | `median_income` | 37,010 |
| 2 | `ocean_proximity_INLAND` | 26,146 |
| 3 | `latitude` | 26,113 |
| 4 | `longitude` | 25,197 |
| 5 | `population_per_household` | 18,974 |
| 6 | `rooms_per_household` | 10,893 |
| 7 | `bedrooms_per_rooms` | 6,275 |
| 8 | `housing_median_age` | 5,022 |
| 9 | `ocean_proximity_NEAR OCEAN` | 2,422 |
| 10 | `total_bedrooms` | 1,925 |

`python -m src.explain` writes `artifacts/shap_global.json` and `shap_global_importance.png`. For a
single record, `explain_instance()` returns additive contributions in USD
(`prediction = base_value + sum(contributions)`), shown under "Why this prediction?" in the UI and
available from `POST /api/predict` with `"explain": true` for **every model** in `artifacts/models/`:

| Model family | Explainer | Notes |
|---|---|---|
| XGBoost, Random Forest, Decision Tree (+ tuned variants) | `shap.TreeExplainer` (XGBoost native `pred_contribs` fallback) | Exact TreeSHAP |
| Linear Regression, Ridge | `shap.LinearExplainer` | Exact linear SHAP; background = 100-row sample of the training split |
| AdaBoost | `shap.KernelExplainer` | Model-agnostic KernelSHAP (`nsamples=256`, 16-row training background); approximate but fast (~0.2 s) and additive |

If an estimator were ever unsupported, the UI falls back to a clear "explanation could not be
computed" note while still returning the prediction.

### Step 7 — Robustness (`src/robustness.py`)

Nine deterministic stress checks on 500 rows with the saved production pipeline
(`reports/robustness.json`, **9/9 passed**):

| Check | Result |
|---|---|
| Row-order invariance | identical predictions |
| Column reordering + extra columns | identical predictions |
| Category spelling variants (`<1h ocean`, case/whitespace) | identical predictions |
| Unknown category (`ATLANTIS`) | finite predictions; mean shift $15,411 |
| 5% missing values in every numeric column | finite predictions; mean abs change $4,656 |
| Non-numeric garbage (`"many"` in `total_rooms`) | finite predictions; mean abs change $1,346 |
| Single-row vs batch predictions | identical |
| +25% `median_income` | prediction rises/stays for 92.6% of rows, mean +$22,221 (piecewise-constant trees can move slightly down via interactions) |
| Extreme but valid records | finite non-negative predictions |

### Step 8 — Drift monitoring (`src/inference.py: drift_report`)

Training statistics (`mean`, `std`, 5th/50th/95th percentiles per numeric feature and the ocean
category distribution) are stored in `metadata.json["drift_reference"]`. Every batch prediction
compares the uploaded batch against this reference and flags drift when: standardised mean shift
> 0.5 std, share outside the training 5–95% interval > 20%, or ocean category total-variation
distance > 0.15. Results appear on the `/batch` page, in the batch JSON and in `POST /api/predict/batch`.
Statistics are computed for every batch, but **alerts require at least 100 rows** (`MIN_DRIFT_ROWS`):
below that size the UI shows a "Sample too small for alerts" notice and `sample_sufficient: false`,
because means and category shares of tiny batches are dominated by sampling noise.

---

## 5. Web application

Start with `python run.py` and open <http://127.0.0.1:5000>.

| Page | Route | Contents |
|---|---|---|
| **Home** | `/` (`/home`) | Project overview, dataset headline stats, selected model KPIs, leaderboard preview, quick links, limitations |
| **Dataset & EDA** | `/dataset` | Data-quality audit, cleaning decisions, descriptive statistics, 12 EDA questions with answers, interactive Plotly charts, generated figure gallery, insights |
| **Predict** | `/predict` | Manual record form (model selector, 9 fields, example-median record prefilled), field-level validation, prediction card, SHAP "why this prediction" breakdown, warning banners |
| **Batch** | `/batch` | CSV upload (+ download links to the 4 sample CSVs), model selector, prediction summary, preview table, warnings, drift report, **Download results CSV** |
| **Models** | `/models` | Leaderboard, selected-model test metrics, diagnostics figures (predicted vs actual, residuals, learning curve, permutation importance, SHAP), per-model cards with parameters and metrics |
| **Experiments** | `/experiments` | E01–E07 questions, tables, best variant per experiment and experiment figures |
| **About** | `/about` | Project description, technology, limitations, setup commands, REST API reference and layout |

Error handling: custom HTML error pages (404/413/500) for pages and JSON errors for `/api/*`;
upload size limit 16 MB; batch row limit 25,000; batch predictions are stored under
`artifacts/batch/<id>.csv` (latest 30 kept) and downloadable from `/batch/download/<id>` or the URL
returned by the API.

### Sample inputs (`sample_inputs/`)

| File | Purpose | Expected behaviour |
|---|---|---|
| `batch_input.csv` | 25 clean records with `district_id` | Predictions + download link; `district_id` ignored with an informational warning; drift statistics shown but alerts muted (< 100 rows) |
| `batch_reordered.csv` | 15 rows, reordered columns, aliases (`lon`, `lat`, `income`, `ocean`), extra `notes` column | Aliases mapped, extra column ignored with warning, predictions produced |
| `batch_messy.csv` | 12 rows with missing `total_bedrooms`, `"many"` in `total_rooms`, income 99, households 0, longitude −200, ocean `MOON BASE`/blank | Per-column warnings; rows still scored; unknown/missing categories treated as `missing` |
| `batch_missing_columns.csv` | 5 rows missing `median_income`, `latitude`, `ocean_proximity` | Rejected with a clear "Missing required column(s)" error |

Also downloadable from `/sample/<filename>` and referenced in the `/batch` page.

---

## 6. REST API

Base URL: `http://127.0.0.1:5000`. Errors are JSON: `{"error": "...", "details": {...}}` with HTTP
400 (validation), 404 (unknown model/path/resource), 413 (file too large), 415 (wrong content type),
503 (artifacts not trained). `GET /api` lists every endpoint; `/about` renders the same reference.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api` | API index: endpoints, base URL, quick-start examples |
| GET | `/api/health` | Service status, ready flag, best/available models, environment versions (503 if artifacts missing) |
| GET | `/api/models` | Leaderboard sorted by CV RMSE (name, label, CV/test metrics, timings, file size) |
| GET | `/api/models/<name>` | Full metrics, hyper-parameters, feature names and file info of one model |
| POST | `/api/predict` | Single-record prediction; optional `"explain": true` for a SHAP breakdown |
| POST | `/api/predict/batch` | CSV upload (`multipart/form-data`, field `file`, optional `model`); returns summary, warnings, drift, preview and `download_url` |
| GET | `/api/dataset/summary` | Dataset statistics and the data-quality audit |
| GET | `/api/experiments` | E01–E07 results |
| GET | `/api/shap` | Global SHAP explanation of the selected model |
| GET | `/api/eda` | EDA questions, answers, insights and figure names |

### Examples

```bash
# Single prediction (default model = selected best model)
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "longitude": -122.25, "latitude": 37.85, "housing_median_age": 29,
      "total_rooms": 2127, "total_bedrooms": 435, "population": 1166,
      "households": 409, "median_income": 3.53, "ocean_proximity": "NEAR BAY"
    }
  }'
```

```json
{
  "prediction": 197479.83,
  "currency": "USD",
  "target": "median_house_value",
  "model": "xgboost_tuned",
  "model_label": "XGBoost Regressor (tuned)",
  "warnings": []
}
```

(Actual value depends on the saved model; add `"explain": true` to any model request to receive
`explanation.base_value` and the top 8 `contributions` in USD — available for every model.)

```bash
# Batch prediction
curl -X POST http://127.0.0.1:5000/api/predict/batch \
  -F "file=@sample_inputs/batch_input.csv" -F "model=xgboost"

# Download the returned file (path is relative to the base URL)
curl -OJ http://127.0.0.1:5000/batch/download/<result_id>

# Leaderboard / health
curl http://127.0.0.1:5000/api/models
curl http://127.0.0.1:5000/api/health
```

**Validation error example** (HTTP 400):

```json
{
  "error": "Validation failed.",
  "details": {
    "messages": [
      "'median_income' must be between 0 and 20 (received 150).",
      "Unknown ocean_proximity 'ATLANTIS'. Valid categories: 1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN."
    ],
    "warnings": []
  }
}
```

**Validation rules** (shared by the UI and API in `src/inference.py`):

* Manual/API records: all 9 fields required; numeric fields must be finite numbers inside plausible
  ranges (`lon` −125…−113, `lat` 32…43, age 1…60, rooms/bedrooms/population/households in
  `[1, 100000]`/`[1, 20000]`, income 0…20); `ocean_proximity` must be one of the 5 known categories
  (`<1H OCEAN` accepted via normalisation). Soft warnings for `bedrooms > rooms` or
  `households > population`.
* CSV batches: column names are case/whitespace tolerant and accept aliases (`lon`, `lat`, `age`,
  `rooms`, `bedrooms`, `pop`, `household`, `income`, `ocean`, ...); extra columns are ignored with a
  warning; missing required columns reject the upload; non-numeric or missing cells become warnings
  (imputed/coerced by the saved pipeline, never crash); out-of-range values and unknown categories
  are warned about and handled gracefully. Empty uploads, empty CSV bodies, unparseable CSVs and
  batches over 25,000 rows are rejected with 400.

---

## 7. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q        # 76 passed
```

| File | Focus |
|---|---|
| `tests/test_preprocessing.py` | Cleaning/normalisation, audit counts, engineered ratios, handling of missing/unknown/reordered inputs, **no target leakage** (imputer statistic equals training median), strict JSON metadata, artifact completeness, selection-by-CV consistency, cloneable custom transformers |
| `tests/test_validation.py` | Manual validation (missing fields, non-numeric, out-of-range, unknown category, aliases, soft warnings), CSV validation (reordered/extra/aliases, missing columns, messy values), CSV parsing, drift detection (same, shifted and small muted batches), metadata drift reference |
| `tests/test_api.py` | All API endpoints: index, health, leaderboard ordering, model detail + 404 (strict JSON, no `NaN` token), single prediction (nested/flat body, multiple models, explanation), explanations for non-XGBoost models, validation errors, 415, unknown model, batch upload + download, messy file warnings, missing-column rejection, no-file rejection, dataset summary, report endpoints, JSON 404 |
| `tests/test_pages.py` | Every HTML page renders, home content, dataset page audit/EDA, predict form success/validation errors/missing field, SHAP panel for tree, linear and AdaBoost models, batch flow + download link + actual CSV content, messy warnings, missing columns error, no-file error, expired download 404, media/static/sample serving, HTML 404, models page |
| `tests/test_robustness.py` | Runs the robustness suite and checks all checks pass and the report is persisted |
| `tests/test_explain.py` | Per-record explanation for **all 8 saved models**: additive (`base + sum(contributions) = prediction`), finite, 16 features, sorted by impact; linear SHAP matches coefficients directly |

Tests requiring saved artifacts assume the committed `artifacts/` (or that `python -m src.train` has
been run first).

---

## 8. Docker and production serving

```bash
docker build -t house-price-regression .
docker run --rm -p 5000:5000 house-price-regression
# open http://127.0.0.1:5000  (healthcheck: GET /api/health)
```

* The image is based on `python:3.13-slim`, installs `libgomp1` (needed by XGBoost), installs
  `requirements.txt`, copies the pre-trained artifacts and runs **gunicorn** (`2 workers × 2 threads`)
  from `wsgi:application`. `gunicorn` is only installed on non-Windows platforms; on Linux containers
  it comes from `requirements.txt`.
* `Procfile`: `web: gunicorn --bind 0.0.0.0:${PORT:-5000} wsgi:application` for platforms like Render,
  Railway or Heroku-style buildpacks.
* Local production server on Windows (no gunicorn needed): `python run.py --production` (waitress) or
  `waitress-serve --port=5000 wsgi:application`.
* Uploaded batch results are stored on local disk (`artifacts/batch`); in a multi-instance deployment
  mount a shared volume or move this to object storage.

---

## 9. Notebook

`notebooks/01_eda_and_modeling.ipynb` is an **executed**, reproducible walkthrough covering: data
audit and cleaning, the 12 EDA questions with figures, preprocessing pipeline and leakage check, a
live `LinearRegression` fit, the final model leaderboard with diagnostics, E01–E07 results, SHAP
examples, and the serving/validation path. It reuses the same `src` modules as the scripts (no
duplicated logic). Open it with Jupyter from the project root, or re-run it with
`python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb`
using the project virtual environment as the notebook kernel.

`notebooks/legacy_Regression_Project_baseline.ipynb` is the original exploratory notebook kept for
provenance; the production system does not depend on it (notably, its `sklearn_features`
transformers were replaced with self-contained picklable transformers).

---

## 10. Reproducibility

* Single seed (`RANDOM_STATE = 42`) controls the split, CV shuffling and estimators.
* Exact dependency versions used to train and verify the shipped artifacts (`requirements.txt`):
  Python 3.13.5, Flask 3.1.3, joblib 1.6.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0,
  XGBoost 3.5.0, SHAP 0.54.1, Matplotlib 3.11.2, Plotly 7.2.0, waitress 3.0.2, pytest 9.2.0
  (plus `nbformat` 5.11.1, `nbclient` 0.11.0, `ipykernel` 7.4.0 and `nbconvert` 7.18.0 for notebooks).
* `artifacts/metadata.json["environment"]` records the versions active at training time.
* Joblib artifacts include the custom transformer classes from `src.features`, so reload the models
  with the same project code and compatible scikit-learn version (as pinned).
* Run training once before EDA/experiments/explain/tests when rebuilding from source.

---

## 11. Design decisions and limitations

**Decisions**

* **Regression only** (classification/clustering excluded by choice).
* **One pipeline per model** (preprocessing + estimator) instead of separate preprocessor files:
  eliminates training/serving skew and guarantees each model uses the exact preprocessing it was
  trained with.
* **Model selection on CV, not test**: the test set is reserved for final reporting.
* **Rows kept, imputation learned in-pipeline**: 1% missing values does not justify dropping rows;
  learning the statistic only on training folds prevents leakage.
* **Compact tuning spaces**: kept the Random Forest search small so artifacts stay small (the first
  untuned wide search produced an 80 MB tuned forest; the shipped tuned forest is 11.7 MB).
* **Validation and cleaning in one shared module** (`src/inference.py`) used by both the form and the
  API so rules never diverge.

**Limitations** (also listed in `metadata.json`)

* Target is capped at $500,001 in the source data; the model cannot reliably predict above the cap,
  and residuals are compressed near it.
* Prices are 1990 census district medians, not current market prices.
* `median_income` is the dominant signal; without it accuracy drops substantially (SHAP shows
  income, ocean proximity and location dominate).
* `ISLAND` has only 5 districts, so its effect is poorly estimated.
* 7.4% of rows can move slightly against a +25% income change due to piecewise-constant tree
  interactions (documented in the robustness report).
* Batch results are stored on local disk; the Flask dev server is not intended for public production
  (use waitress/gunicorn/Docker).
