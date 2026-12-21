# Controlled experiments (E01-E07)

Generated: 2026-12-21T21:31:24+00:00  
Protocol: Same random development sample (n=8,000) from the training split; KFold(shuffle=True, seed=42); metric = RMSE (USD); one factor changed per experiment; test set untouched. E01 injects 10% MCAR missingness into total_bedrooms because the project split places all naturally missing rows in the held-out test set.

## E01 - Missing-value treatment
**Question:** With 10% of total_bedrooms values missing, do imputation strategies beat XGBoost's native NaN handling and dropping rows?  
**Model:** XGBoostRegressor | **Factor changed:** Missing-value strategy (10% MCAR in total_bedrooms)
| strategy | rows | missing_cells | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Untreated (native NaN handling) | 8000 | 839 | 3 | 48061.54 | 909.88 | 0.8253 | 2.768 | 5.0 |
| Median imputation | 8000 | 839 | 3 | 48119.41 | 845.18 | 0.8249 | 1.174 | 2.8 |
| Mean imputation | 8000 | 839 | 3 | 48006.65 | 623.06 | 0.8258 | 1.216 | 2.8 |
| Constant (0) imputation | 8000 | 839 | 3 | 48128.67 | 771.75 | 0.8249 | 1.184 | 2.9 |
| Drop rows with missing values | 7161 | 0 | 3 | 48996.79 | 1053.83 | 0.8187 | 0.904 | 0.9 |

## E02 - Outlier treatment
**Question:** Is winsorising extreme districts better than keeping them?  
**Model:** XGBoostRegressor | **Factor changed:** Outlier handling
| strategy | rows | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Retain valid extreme districts | 8000 | 3 | 47888.2 | 858.85 | 0.8266 | 0.971 | 1.0 |
| IQR capping (1.5 x IQR) | 8000 | 3 | 48172.45 | 815.16 | 0.8245 | 0.963 | 1.0 |
| Z-score capping (|z| > 3) | 8000 | 3 | 48293.35 | 769.45 | 0.8237 | 1.089 | 1.2 |

## E03 - Feature scaling
**Question:** How much does scaling matter for ordinary and regularised least squares?  
**Model:** LinearRegression / Ridge | **Factor changed:** Scaler choice
| model | scaling | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LinearRegression | No scaling | 5 | 79145.61 | 24807.58 | 0.4882 | 0.024 | 0.1 |
| LinearRegression | StandardScaler | 5 | 79145.61 | 24807.58 | 0.4882 | 0.027 | 0.1 |
| LinearRegression | MinMaxScaler | 5 | 79145.61 | 24807.58 | 0.4882 | 0.023 | 0.1 |
| Ridge(alpha=1) | No scaling | 5 | 79091.87 | 24719.37 | 0.4892 | 0.026 | 0.1 |
| Ridge(alpha=1) | StandardScaler | 5 | 79178.25 | 24914.31 | 0.4875 | 0.024 | 0.1 |
| Ridge(alpha=1) | MinMaxScaler | 5 | 79890.15 | 25466.39 | 0.4772 | 0.025 | 0.1 |

## E04 - Feature engineering / selection
**Question:** Do the engineered ratio features and selected subset improve on raw features?  
**Model:** XGBoostRegressor | **Factor changed:** Feature representation
| feature_set | n_features | rows | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 9 raw features | 9 | 8000 | 3 | 48420.78 | 852.5 | 0.8227 | 0.801 | 0.9 |
| + engineered ratios | 12 | 8000 | 3 | 47888.2 | 858.85 | 0.8266 | 1.042 | 1.1 |
| Selected subset (8 features) | 8 | 8000 | 3 | 48569.73 | 945.11 | 0.8217 | 0.675 | 0.7 |

## E05 - Dimensionality reduction (PCA)
**Question:** Does PCA help or hurt accuracy and training time?  
**Model:** LinearRegression / XGBoostRegressor | **Factor changed:** PCA setting
| model | pca | n_components | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearRegression | No PCA | None | 3 | 77408.24 | 15730.59 | 0.5286 | 0.017 | 0.0 |
| LinearRegression | PCA (95% variance) | 0.95 | 3 | 101441.65 | 44835.79 | 0.0709 | 0.018 | 0.0 |
| LinearRegression | PCA (8 components) | 8 | 3 | 101441.65 | 44835.79 | 0.0709 | 0.023 | 0.1 |
| XGBoostRegressor | No PCA | None | 3 | 47888.2 | 858.85 | 0.8266 | 1.013 | 1.1 |
| XGBoostRegressor | PCA (95% variance) | 0.95 | 3 | 58559.65 | 1053.56 | 0.7408 | 0.764 | 0.8 |
| XGBoostRegressor | PCA (8 components) | 8 | 3 | 58559.65 | 1053.56 | 0.7408 | 0.743 | 0.8 |

## E06 - Hyper-parameter tuning
**Question:** What does RandomizedSearchCV tuning buy over sensible defaults?  
**Model:** Random Forest / XGBoost | **Factor changed:** Hyper-parameters
CV RMSE is 5-fold CV on the training split; test RMSE is the held-out test set.
| model | setting | cv_rmse_mean | cv_rmse_std | test_rmse | test_r2 | train_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest Regressor | Default | 48954.21 | 1191.72 | 48397.73 | 0.8213 | 6.85 |
| Random Forest Regressor (tuned) | Tuned | 49766.57 | 1079.25 | 49358.01 | 0.8141 | 10.36 |
| XGBoost Regressor | Default | 44952.06 | 1233.75 | 43675.6 | 0.8544 | 6.12 |
| XGBoost Regressor (tuned) | Tuned | 44808.88 | 1246.73 | 43885.01 | 0.853 | 30.61 |

## E07 - Ensemble comparison (Decision Tree vs AdaBoost)
**Question:** Does boosting a shallow tree beat a single tree, and how do its knobs behave?  
**Model:** DecisionTreeRegressor / AdaBoostRegressor | **Factor changed:** Ensemble size and learning rate
| config | n_estimators | learning_rate | cv_folds | rmse_mean | rmse_std | r2_mean | fit_seconds_mean | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Single DecisionTree (max_depth=3) | 1 | None | 3 | 76183.91 | 1334.17 | 0.5613 | 0.026 | 0.1 |
| AdaBoost n_estimators=10 | 10 | 0.05 | 3 | 72098.51 | 3333.34 | 0.6065 | 0.139 | 0.2 |
| AdaBoost n_estimators=50 | 50 | 0.05 | 3 | 70246.5 | 1714.96 | 0.6269 | 0.583 | 0.7 |
| AdaBoost n_estimators=100 | 100 | 0.05 | 3 | 69601.24 | 885.71 | 0.6339 | 1.121 | 1.2 |
| AdaBoost n_estimators=200 | 200 | 0.05 | 3 | 70332.08 | 347.89 | 0.6262 | 2.234 | 2.3 |
| AdaBoost learning_rate=0.01 | 100 | 0.01 | 3 | 71484.1 | 2907.89 | 0.6133 | 1.119 | 1.2 |
| AdaBoost learning_rate=0.1 | 100 | 0.1 | 3 | 70436.48 | 267.36 | 0.6251 | 1.077 | 1.1 |
| AdaBoost learning_rate=0.5 | 100 | 0.5 | 3 | 80613.0 | 6170.57 | 0.506 | 0.662 | 0.9 |
