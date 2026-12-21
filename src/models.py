"""Model zoo and factory functions for the regression task."""
from __future__ import annotations

from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import config

# Display metadata + default estimators.  Each entry is intentionally small so
# that a full retrain stays within a couple of minutes on a laptop.
MODEL_SPECS = {
    "linear_regression": {
        "label": "Linear Regression (OLS)",
        "family": "Linear",
        "description": (
            "Ordinary least squares baseline. Fits a global linear relationship; "
            "interpretable coefficients but unable to capture non-linearity."
        ),
        "factory": lambda: LinearRegression(),
        "params": {},
    },
    "ridge": {
        "label": "Ridge Regression",
        "family": "Linear (regularised)",
        "description": "L2-regularised linear model that stabilises coefficients on correlated features.",
        "factory": lambda: Ridge(alpha=1.0, random_state=config.RANDOM_STATE),
        "params": {"alpha": 1.0},
    },
    "decision_tree": {
        "label": "Decision Tree Regressor",
        "family": "Tree",
        "description": (
            "Single CART regression tree. Captures non-linearity and interactions "
            "but over-fits without depth control."
        ),
        "factory": lambda: DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=20, random_state=config.RANDOM_STATE
        ),
        "params": {"max_depth": 12, "min_samples_leaf": 20},
    },
    "adaboost": {
        "label": "AdaBoost Regressor",
        "family": "Boosting ensemble",
        "description": (
            "Sequentially re-weights residuals using shallow trees. More stable "
            "than a single tree, sensitive to noisy outliers."
        ),
        "factory": lambda: AdaBoostRegressor(
            n_estimators=150,
            learning_rate=0.05,
            random_state=config.RANDOM_STATE,
        ),
        "params": {"n_estimators": 150, "learning_rate": 0.05},
    },
    "random_forest": {
        "label": "Random Forest Regressor",
        "family": "Bagging ensemble",
        "description": (
            "Bagged de-correlated trees. Strong, low-variance baseline that is "
            "robust to outliers and needs little preprocessing."
        ),
        "factory": lambda: RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.6,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "params": {
            "n_estimators": 200,
            "max_depth": 20,
            "min_samples_leaf": 2,
            "max_features": 0.6,
        },
    },
    "xgboost": {
        "label": "XGBoost Regressor",
        "family": "Gradient boosting",
        "description": (
            "Regularised gradient-boosted trees; the strongest model in the "
            "original notebook and the default model of the application."
        ),
        "factory": lambda: XGBRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            min_child_weight=2,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "params": {
            "n_estimators": 400,
            "max_depth": 7,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.8,
        },
    },
}

# Models exposed in the web UI (order = leaderboard fallback order)
DEFAULT_MODEL = "xgboost"


def available_models() -> list[str]:
    return list(MODEL_SPECS.keys())


def build_model(name: str):
    """Instantiate a fresh estimator for ``name``."""
    if name not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{name}'. Available: {', '.join(MODEL_SPECS)}")
    return MODEL_SPECS[name]["factory"]()


def build_tuned_model(name: str, params: dict | None = None):
    """Instantiate a model and override its hyper-parameters."""
    model = build_model(name)
    if params:
        valid = {k: v for k, v in params.items() if k in model.get_params()}
        model.set_params(**valid)
    return model


# Search spaces used for the tuning experiment (E06).
PARAM_GRIDS = {
    "random_forest": {
        # Kept deliberately compact: deep 250-tree forests produce ~80 MB artifacts.
        "model__n_estimators": [120, 160, 200],
        "model__max_depth": [10, 13, 16],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [0.4, 0.6, 0.8],
    },
    "xgboost": {
        "model__n_estimators": [250, 400, 550],
        "model__max_depth": [5, 7, 9],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 2, 4],
    },
    "decision_tree": {
        "model__max_depth": [6, 10, 14, 18, None],
        "model__min_samples_leaf": [1, 5, 20, 50],
    },
    "adaboost": {
        "model__n_estimators": [50, 100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.5],
    },
    "ridge": {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
}
