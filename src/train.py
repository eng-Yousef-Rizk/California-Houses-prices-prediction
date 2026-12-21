"""Train, tune, evaluate and persist every regression model.

Usage
-----
    python -m src.train              # full run (default)
    python -m src.train --quick      # smaller search budget for smoke tests

Outputs
-------
artifacts/models/*.joblib        fitted end-to-end pipelines (preprocessing + model)
artifacts/metadata.json          leaderboard, metrics, feature names, drift reference
artifacts/figures/*.png          predicted-vs-actual and residual diagnostics
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

import config
from src import data, evaluate, features
from src.models import MODEL_SPECS, PARAM_GRIDS, build_model, build_tuned_model

TUNED_MODELS = ("random_forest", "xgboost")


def _json_safe(obj):
    """Recursively convert numpy types so json.dump works."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None  # strict JSON: NaN/Inf -> null
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


def build_full_pipeline(model_name: str, preprocess_kwargs: dict | None = None) -> Pipeline:
    """Preprocessing + estimator as one serialisable object."""
    preprocess_kwargs = preprocess_kwargs or {}
    kwargs = {k: preprocess_kwargs[k] for k in ("use_features", "feature_subset") if k in preprocess_kwargs}
    return Pipeline(
        [
            ("features", features.build_feature_adder(**kwargs)),
            ("preprocess", features.build_preprocessor(**preprocess_kwargs)),
            ("model", build_model(model_name)),
        ]
    )


def make_split(quick: bool = False):
    df = data.load_clean()
    X, y = data.split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )
    if quick:
        X_train, y_train = X_train.iloc[:6000], y_train.iloc[:6000]
        X_test, y_test = X_test.iloc[:2000], y_test.iloc[:2000]
        return df, X_train, X_test, y_train, y_test
    return df, X_train, X_test, y_train, y_test


def tune_model(name: str, X_train, y_train, quick: bool = False) -> tuple[dict, float]:
    """RandomizedSearchCV on a development subsample (keeps runtime sane)."""
    grid = PARAM_GRIDS[name]
    n_iter = 4 if quick else 8
    n_rows = 6000 if quick else 9000
    X_dev = X_train.iloc[: min(n_rows, len(X_train))]
    y_dev = y_train.iloc[: min(n_rows, len(y_train))]

    pipe = build_full_pipeline(name)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=grid,
        n_iter=n_iter,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    start = time.perf_counter()
    search.fit(X_dev, y_dev)
    elapsed = time.perf_counter() - start
    return search.best_params_, elapsed


def train_all(quick: bool = False, skip_tuning: bool = False) -> dict:
    for directory in (config.MODELS_DIR, config.FIGURES_DIR, config.REPORTS_DIR, config.BATCH_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    df, X_train, X_test, y_train, y_test = make_split(quick)
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")

    audit = data.audit(data.load_raw())
    rows: list[dict] = []
    model_entries: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    candidates = list(MODEL_SPECS.keys()) + [f"{m}_tuned" for m in TUNED_MODELS]

    for name in candidates:
        base_name = name.replace("_tuned", "")
        t0 = time.perf_counter()
        pipe = build_full_pipeline(base_name)

        tuning_info = None
        if name.endswith("_tuned"):
            if skip_tuning:
                print(f"skip {name}")
                continue
            best_params, tune_seconds = tune_model(base_name, X_train, y_train, quick=quick)
            model_params = {k.replace("model__", ""): v for k, v in best_params.items()}
            pipe.set_params(**{f"model__{k}": v for k, v in model_params.items()})
            tuning_info = {"best_params": model_params, "search_seconds": round(tune_seconds, 1)}
            print(f"[{name}] best params: {model_params}")

        # 5-fold CV on development (training) data -> used for model selection
        cv = evaluate.cv_regression_metrics(pipe, X_train, y_train)
        pipe.fit(X_train, y_train)
        train_seconds = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        test_metrics = evaluate.regression_metrics(y_test, y_pred)
        infer_ms = evaluate.measure_inference_time(pipe, X_test)

        path = config.MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipe, path, compress=3)
        size_mb = round(path.stat().st_size / 1_048_576, 2)

        entry = {
            "name": name,
            "label": MODEL_SPECS[base_name]["label"] + (" (tuned)" if name.endswith("_tuned") else ""),
            "family": MODEL_SPECS[base_name]["family"],
            "description": MODEL_SPECS[base_name]["description"],
            "params": pipe.named_steps["model"].get_params(),
            "tuned": name.endswith("_tuned"),
            "tuning": tuning_info,
            "cv": cv,
            "test": test_metrics,
            "train_seconds": round(train_seconds, 2),
            "inference_ms_per_1k": infer_ms,
            "model_size_mb": size_mb,
            "file": f"models/{name}.joblib",
        }
        rows.append({**{k: entry[k] for k in ("name", "label", "family")}, **cv, **test_metrics,
                     "train_seconds": entry["train_seconds"], "model_size_mb": size_mb})
        model_entries[name] = entry
        fitted[name] = pipe
        print(
            f"[{name:22s}] CV RMSE={cv['cv_rmse_mean']:,.0f} | "
            f"Test RMSE={test_metrics['rmse']:,.0f} | R2={test_metrics['r2']:.4f} | "
            f"{train_seconds:5.1f}s | {size_mb:.2f} MB"
        )

    # ------------------------------------------------------------------ #
    # Select by validation (CV) RMSE, report the held-out test score
    # ------------------------------------------------------------------ #
    best_name = min(model_entries, key=lambda n: model_entries[n]["cv"]["cv_rmse_mean"])
    best_pipe = fitted[best_name]
    print(f"\nSelected model (by CV RMSE): {best_name}")

    # Diagnostics for the selected model
    y_pred_best = best_pipe.predict(X_test)
    evaluate.plot_predicted_vs_actual(
        y_test, y_pred_best, f"Predicted vs actual - {best_name}", config.FIGURES_DIR / "pred_vs_actual.png"
    )
    evaluate.plot_residuals(
        y_test, y_pred_best, f"Residual analysis - {best_name}", config.FIGURES_DIR / "residuals.png"
    )
    curve = evaluate.plot_learning_curve(
        best_pipe,
        X_train.iloc[:6000],
        y_train.iloc[:6000],
        f"Learning curve - {best_name}",
        config.FIGURES_DIR / "learning_curve.png",
    )

    # Permutation importance (model agnostic, computed on held-out data)
    importance_rows: list[dict] = []
    try:
        X_imp = X_test.iloc[: min(3000, len(X_test))]
        y_imp = y_test.iloc[: min(3000, len(y_test))]
        result = permutation_importance(
            best_pipe, X_imp, y_imp, n_repeats=3, random_state=config.RANDOM_STATE,
            scoring="neg_root_mean_squared_error", n_jobs=-1,
        )
        names = list(X_imp.columns)
        importance_rows = sorted(
            [{"feature": n, "importance": float(m), "std": float(s)}
             for n, m, s in zip(names, result.importances_mean, result.importances_std)],
            key=lambda r: r["importance"], reverse=True,
        )
        _plot_importance(importance_rows, config.FIGURES_DIR / "feature_importance.png")
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"permutation importance skipped: {exc}")

    # Drift reference distribution (used by the monitoring bonus feature)
    drift_reference = {
        "numeric": {
            col: {
                "mean": float(X_train[col].mean()),
                "std": float(X_train[col].std()),
                "q05": float(X_train[col].quantile(0.05)),
                "q50": float(X_train[col].median()),
                "q95": float(X_train[col].quantile(0.95)),
            }
            for col in config.NUMERIC_FEATURES
        },
        "categorical": {
            "ocean_proximity": {str(k): int(v) for k, v in X_train["ocean_proximity"].value_counts().items()}
        },
    }

    metadata = {
        "project": "House Price Regression - End-to-End ML System",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": config.TARGET,
        "target_unit": config.TARGET_UNIT,
        "n_rows_raw": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "cv_folds": config.CV_FOLDS,
        "best_model": best_name,
        "selection_metric": "cv_rmse_mean (5-fold CV on the training split)",
        "feature_columns": list(X_train.columns),
        "engineered_features": config.ENGINEERED_FEATURES,
        "models": model_entries,
        "leaderboard": sorted(rows, key=lambda r: r["cv_rmse_mean"]),
        "feature_importance": importance_rows,
        "learning_curve": curve,
        "audit": audit,
        "drift_reference": drift_reference,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "limitations": [
            "Target values are capped at 500,001 USD in the source data; the model cannot exceed the cap reliably.",
            "Prices are district medians from the 1990 US census, not current market prices.",
            "Median income is the dominant signal; without it predictions are much weaker.",
            "Rare category 'ISLAND' has only 5 training districts, so its effect is poorly estimated.",
        ],
    }
    config.METADATA_FILE.write_text(
        json.dumps(_json_safe(metadata), indent=2, allow_nan=False), encoding="utf-8"
    )
    evaluate.save_metrics_csv(rows, config.REPORTS_DIR / "model_comparison.csv")

    print(f"\nSaved metadata -> {config.METADATA_FILE}")
    print(f"Saved {len(model_entries)} models -> {config.MODELS_DIR}")
    return metadata


def _plot_importance(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = rows[:15][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.barh([r["feature"] for r in top], [r["importance"] for r in top], color="#2f855a")
    ax.set_xlabel("Increase in RMSE when shuffled (USD)")
    ax.set_title("Permutation importance on the held-out test set")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all house-price regression models")
    parser.add_argument("--quick", action="store_true", help="use a small subsample and search budget")
    parser.add_argument("--skip-tuning", action="store_true", help="train base models only")
    args = parser.parse_args()
    train_all(quick=args.quick, skip_tuning=args.skip_tuning)


if __name__ == "__main__":
    main()
