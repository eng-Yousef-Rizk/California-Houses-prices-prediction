"""Controlled experiments E01-E07 (one factor changed at a time).

Every experiment uses the *same* development data, the same KFold seeds and the
same metric (RMSE in USD) so that differences can be attributed to the changed
factor.  The held-out test set is only used by the final selected model in
``src.train``; here we work on the training split with cross-validation.

Run:  python -m src.experiments            (about 2-3 minutes)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor

import config
from src import data, evaluate, features
from src.models import build_model


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dev_data(n_rows: int = 8000):
    df = data.load_clean()
    X, y = data.split_xy(df)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )
    X_dev = X_train.sample(n=min(n_rows, len(X_train)), random_state=config.RANDOM_STATE)
    y_dev = y_train.loc[X_dev.index]
    return X_dev, y_dev


def _pipeline(model, preprocess_kwargs: dict | None = None, capper: dict | None = None,
              use_features: bool = True, feature_subset=None) -> Pipeline:
    preprocess_kwargs = dict(preprocess_kwargs or {})
    steps = [
        ("features", features.build_feature_adder(use_features=use_features)),
    ]
    if capper:
        steps.append(("outliers", features.OutlierCapper(**capper)))
    pre = features.build_preprocessor(
        use_features=use_features,
        feature_subset=feature_subset,
        **preprocess_kwargs,
    )
    steps.append(("preprocess", pre))
    steps.append(("model", model))
    return Pipeline(steps)


def _cv(pipeline: Pipeline, X, y, cv: int = 3) -> dict:
    start = time.perf_counter()
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=KFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_STATE),
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=-1,
    )
    return {
        "cv_folds": cv,
        "rmse_mean": round(float(-scores["test_rmse"].mean()), 2),
        "rmse_std": round(float(scores["test_rmse"].std()), 2),
        "r2_mean": round(float(scores["test_r2"].mean()), 4),
        "fit_seconds_mean": round(float(scores["fit_time"].mean()), 3),
        "elapsed_seconds": round(time.perf_counter() - start, 1),
    }


def _xgb():
    return build_model("xgboost")


def _bar_plot(labels, values, title, ylabel, path, color="#2b6cb0"):
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(labels, values, color=color)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def experiment_e01(X, y) -> dict:
    """Missing values: native (XGBoost), median, mean, constant, drop rows.

    With the project split seed the 207 naturally missing rows all land in the
    held-out test split, so the development sample would contain no missing
    values.  To exercise the strategies under controlled conditions we inject
    10 % MCAR missingness into ``total_bedrooms`` (the only column with real
    missingness in the dataset).
    """
    X_miss = X.copy()
    rng = np.random.RandomState(config.RANDOM_STATE)
    injected = rng.rand(len(X_miss)) < 0.10
    X_miss.loc[injected, "total_bedrooms"] = np.nan

    # scaler=None everywhere: only the missing-value strategy changes between runs
    variants = [
        ("Untreated (native NaN handling)", _pipeline(_xgb(), {"missing_strategy": "keep", "scaler": None})),
        ("Median imputation", _pipeline(_xgb(), {"missing_strategy": "median", "scaler": None})),
        ("Mean imputation", _pipeline(_xgb(), {"missing_strategy": "mean", "scaler": None})),
        ("Constant (0) imputation", _pipeline(_xgb(), {"missing_strategy": "constant", "scaler": None})),
    ]
    rows = []
    for label, pipe in variants:
        res = _cv(pipe, X_miss, y)
        rows.append({"strategy": label, "rows": len(X_miss), "missing_cells": int(injected.sum()), **res})
    # Drop rows with a missing value
    mask = ~X_miss.isna().any(axis=1)
    res = _cv(_pipeline(_xgb(), {"missing_strategy": "median", "scaler": None}), X_miss[mask], y[mask])
    rows.append({"strategy": "Drop rows with missing values", "rows": int(mask.sum()),
                 "missing_cells": 0, **res})

    _bar_plot(
        [r["strategy"].replace(" ", "\n", 1) for r in rows],
        [r["rmse_mean"] for r in rows],
        "E01 - Missing-value treatment vs 3-fold CV RMSE (XGBoost)",
        "CV RMSE (USD)", config.FIGURES_DIR / "experiment_e01_missing.png",
    )
    return {
        "id": "E01",
        "title": "Missing-value treatment",
        "question": (
            "With 10% of total_bedrooms values missing, do imputation strategies beat XGBoost's "
            "native NaN handling and dropping rows?"
        ),
        "model": "XGBoostRegressor",
        "factor": "Missing-value strategy (10% MCAR in total_bedrooms)",
        "results": rows,
    }


def experiment_e02(X, y) -> dict:
    """Outliers: retain vs IQR capping vs Z-score capping."""
    variants = [
        ("Retain valid extreme districts", _pipeline(_xgb())),
        ("IQR capping (1.5 x IQR)", _pipeline(_xgb(), capper={"method": "iqr", "factor": 1.5})),
        ("Z-score capping (|z| > 3)", _pipeline(_xgb(), capper={"method": "zscore", "z_threshold": 3.0})),
    ]
    rows = []
    for label, pipe in variants:
        rows.append({"strategy": label, "rows": len(X), **_cv(pipe, X, y)})

    _bar_plot(
        [r["strategy"] for r in rows],
        [r["rmse_mean"] for r in rows],
        "E02 - Outlier treatment vs 3-fold CV RMSE (XGBoost)",
        "CV RMSE (USD)", config.FIGURES_DIR / "experiment_e02_outliers.png",
    )
    return {
        "id": "E02",
        "title": "Outlier treatment",
        "question": "Is winsorising extreme districts better than keeping them?",
        "model": "XGBoostRegressor",
        "factor": "Outlier handling",
        "results": rows,
    }


def experiment_e03(X, y) -> dict:
    """Scaling: none vs standardization vs min-max for linear models."""
    rows = []
    for model_label, factory in (
        ("LinearRegression", lambda: LinearRegression()),
        ("Ridge(alpha=1)", lambda: Ridge(alpha=1.0, random_state=config.RANDOM_STATE)),
    ):
        for scaler_label, scaler in (
            ("No scaling", None),
            ("StandardScaler", "standard"),
            ("MinMaxScaler", "minmax"),
        ):
            pipe = _pipeline(factory(), {"scaler": scaler})
            res = _cv(pipe, X, y, cv=5)
            rows.append({"model": model_label, "scaling": scaler_label, **res})

    for model_label in ("LinearRegression", "Ridge(alpha=1)"):
        subset = [r for r in rows if r["model"] == model_label]
        _bar_plot(
            [r["scaling"] for r in subset],
            [r["rmse_mean"] for r in subset],
            f"E03 - Scaling effect on {model_label} (5-fold CV RMSE)",
            "CV RMSE (USD)", config.FIGURES_DIR / f"experiment_e03_scaling_{model_label.split('(')[0]}.png",
            color="#805ad5",
        )
    return {
        "id": "E03",
        "title": "Feature scaling",
        "question": "How much does scaling matter for ordinary and regularised least squares?",
        "model": "LinearRegression / Ridge",
        "factor": "Scaler choice",
        "results": rows,
    }


def experiment_e04(X, y, selected_features: list[str] | None) -> dict:
    """Features: original vs engineered ratios vs selected subset."""
    variants = [
        ("Original 9 raw features", False, None),
        ("+ engineered ratios", True, None),
    ]
    if selected_features:
        variants.append((f"Selected subset ({len(selected_features)} features)", True, selected_features))

    rows = []
    for label, use_feat, subset in variants:
        pipe = _pipeline(_xgb(), use_features=use_feat, feature_subset=subset)
        rows.append({"feature_set": label, "n_features": len(subset) if subset else
                     (len(config.RAW_FEATURES) + (len(config.ENGINEERED_FEATURES) if use_feat else 0)),
                     **{"rows": len(X)}, **_cv(pipe, X, y)})

    _bar_plot(
        [r["feature_set"] for r in rows],
        [r["rmse_mean"] for r in rows],
        "E04 - Feature set vs 3-fold CV RMSE (XGBoost)",
        "CV RMSE (USD)", config.FIGURES_DIR / "experiment_e04_features.png",
        color="#dd6b20",
    )
    return {
        "id": "E04",
        "title": "Feature engineering / selection",
        "question": "Do the engineered ratio features and selected subset improve on raw features?",
        "model": "XGBoostRegressor",
        "factor": "Feature representation",
        "results": rows,
    }


def experiment_e05(X, y) -> dict:
    """PCA: with vs without dimensionality reduction."""
    rows = []
    for model_label, factory in (
        ("LinearRegression", lambda: LinearRegression()),
        ("XGBoostRegressor", _xgb),
    ):
        for pca_label, n_components in (
            ("No PCA", None),
            ("PCA (95% variance)", 0.95),
            ("PCA (8 components)", 8),
        ):
            pipe = _pipeline(factory(), {"use_pca": n_components})
            res = _cv(pipe, X, y)
            rows.append({"model": model_label, "pca": pca_label, "n_components": n_components, **res})

    _bar_plot(
        [f"{r['model']}\n{r['pca']}" for r in rows],
        [r["rmse_mean"] for r in rows],
        "E05 - PCA vs no PCA (3-fold CV RMSE)",
        "CV RMSE (USD)", config.FIGURES_DIR / "experiment_e05_pca.png",
        color="#319795",
    )
    return {
        "id": "E05",
        "title": "Dimensionality reduction (PCA)",
        "question": "Does PCA help or hurt accuracy and training time?",
        "model": "LinearRegression / XGBoostRegressor",
        "factor": "PCA setting",
        "results": rows,
    }


def experiment_e06(metadata: dict) -> dict:
    """Tuning: default vs tuned hyper-parameters (re-uses trained artefacts)."""
    rows = []
    models = metadata.get("models", {})
    for base in ("random_forest", "xgboost"):
        tuned = f"{base}_tuned"
        if base not in models or tuned not in models:
            continue
        for name, key in ((base, "Default"), (tuned, "Tuned")):
            m = models[name]
            rows.append({
                "model": m["label"],
                "setting": key,
                "cv_rmse_mean": round(m["cv"]["cv_rmse_mean"], 2),
                "cv_rmse_std": round(m["cv"]["cv_rmse_std"], 2),
                "test_rmse": round(m["test"]["rmse"], 2),
                "test_r2": round(m["test"]["r2"], 4),
                "train_seconds": m["train_seconds"],
            })
    return {
        "id": "E06",
        "title": "Hyper-parameter tuning",
        "question": "What does RandomizedSearchCV tuning buy over sensible defaults?",
        "model": "Random Forest / XGBoost",
        "factor": "Hyper-parameters",
        "results": rows,
        "note": "CV RMSE is 5-fold CV on the training split; test RMSE is the held-out test set.",
    }


def experiment_e07(X, y) -> dict:
    """Ensemble: single decision tree vs AdaBoost (n_estimators and learning-rate sweeps)."""
    rows = []
    # Single shallow tree = the weak learner used by AdaBoost
    rows.append({"config": "Single DecisionTree (max_depth=3)",
                 "n_estimators": 1, "learning_rate": None,
                 **_cv(_pipeline(DecisionTreeRegressor(max_depth=3, random_state=config.RANDOM_STATE)), X, y)})
    for n in (10, 50, 100, 200):
        pipe = _pipeline(AdaBoostRegressor(
            n_estimators=n, learning_rate=0.05, random_state=config.RANDOM_STATE))
        rows.append({"config": f"AdaBoost n_estimators={n}", "n_estimators": n,
                     "learning_rate": 0.05, **_cv(pipe, X, y)})
    for lr in (0.01, 0.1, 0.5):
        pipe = _pipeline(AdaBoostRegressor(
            n_estimators=100, learning_rate=lr, random_state=config.RANDOM_STATE))
        rows.append({"config": f"AdaBoost learning_rate={lr}", "n_estimators": 100,
                     "learning_rate": lr, **_cv(pipe, X, y)})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    n_rows = [r for r in rows if r["config"].startswith("AdaBoost n_estimators")]
    lr_rows = [r for r in rows if r["config"].startswith("AdaBoost learning_rate")]
    tree_rmse = rows[0]["rmse_mean"]

    axes[0].plot([r["n_estimators"] for r in n_rows], [r["rmse_mean"] for r in n_rows],
                 "o-", color="#2b6cb0", label="AdaBoost")
    axes[0].axhline(tree_rmse, ls="--", color="#e53e3e", label="Single tree")
    axes[0].set_xlabel("n_estimators (learning_rate=0.05)")
    axes[0].set_ylabel("3-fold CV RMSE (USD)")
    axes[0].set_title("Effect of number of estimators")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot([r["learning_rate"] for r in lr_rows], [r["rmse_mean"] for r in lr_rows],
                 "o-", color="#805ad5", label="AdaBoost")
    axes[1].axhline(tree_rmse, ls="--", color="#e53e3e", label="Single tree")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("learning_rate (n_estimators=100, log scale)")
    axes[1].set_ylabel("3-fold CV RMSE (USD)")
    axes[1].set_title("Effect of learning rate")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.suptitle("E07 - Single decision tree vs AdaBoost", fontsize=13)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "experiment_e07_ensemble.png", dpi=140)
    plt.close(fig)

    return {
        "id": "E07",
        "title": "Ensemble comparison (Decision Tree vs AdaBoost)",
        "question": "Does boosting a shallow tree beat a single tree, and how do its knobs behave?",
        "model": "DecisionTreeRegressor / AdaBoostRegressor",
        "factor": "Ensemble size and learning rate",
        "results": rows,
    }


def _md_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_No results_"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def summerise_markdown(results: dict) -> str:
    parts = ["# Controlled experiments (E01-E07)", ""]
    parts.append(
        f"Generated: {results['generated_at']}  \n"
        f"Protocol: {results['protocol']}"
    )
    parts.append("")
    for key in ("E01", "E02", "E03", "E04", "E05", "E06", "E07"):
        exp = results.get(key)
        if not exp:
            continue
        parts.append(f"## {exp['id']} - {exp['title']}")
        parts.append(f"**Question:** {exp['question']}  ")
        parts.append(f"**Model:** {exp['model']} | **Factor changed:** {exp['factor']}")
        if exp.get("note"):
            parts.append(exp["note"])
        rows = exp["results"]
        cols = list(rows[0].keys()) if rows else []
        parts.append(_md_table(rows, cols))
        parts.append("")
    return "\n".join(parts)


def run_all() -> dict:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {}
    if config.METADATA_FILE.exists():
        metadata = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))

    X, y = _dev_data()
    print(f"Development sample: {len(X):,} rows (training split, 3-fold CV, seed {config.RANDOM_STATE})")

    selected = None
    if metadata.get("feature_importance"):
        selected = [r["feature"] for r in metadata["feature_importance"][:8]]
    else:
        numeric = [c for c in config.RAW_FEATURES if c in X.columns]
        selected = X[numeric].assign(
            rooms_per_household=X["total_rooms"] / X["households"],
            bedrooms_per_rooms=X["total_bedrooms"] / X["total_rooms"],
            population_per_household=X["population"] / X["households"],
        ).corr()[config.TARGET].abs().sort_values(ascending=False).index[:8].tolist()

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": (
            "Same random development sample (n=8,000) from the training split; "
            "KFold(shuffle=True, seed=42); metric = RMSE (USD); one factor changed per experiment; "
            "test set untouched. E01 injects 10% MCAR missingness into total_bedrooms because the "
            "project split places all naturally missing rows in the held-out test set."
        ),
        "E01": experiment_e01(X, y),
        "E02": experiment_e02(X, y),
        "E03": experiment_e03(X, y),
        "E04": experiment_e04(X, y, selected),
        "E05": experiment_e05(X, y),
        "E06": experiment_e06(metadata),
        "E07": experiment_e07(X, y),
    }

    config.EXPERIMENTS_FILE.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    config.EXPERIMENTS_SUMMARY_FILE.write_text(summerise_markdown(results), encoding="utf-8")

    for key, exp in results.items():
        if isinstance(exp, dict) and "results" in exp:
            best = min(exp["results"], key=lambda r: r.get("rmse_mean", 1e18))
            print(f"{key}: {exp['title']} -> best: {best.get('strategy') or best.get('config') or best.get('model')}"
                  f" (RMSE={best.get('rmse_mean', 'n/a')})")
    print(f"Saved -> {config.EXPERIMENTS_FILE}")
    print(f"Saved -> {config.EXPERIMENTS_SUMMARY_FILE}")
    return results


if __name__ == "__main__":
    run_all()
