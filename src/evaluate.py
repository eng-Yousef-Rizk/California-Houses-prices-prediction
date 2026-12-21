"""Evaluation helpers: metrics, cross-validation and diagnostic plots."""
from __future__ import annotations

import time
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE / MSE / RMSE / R2 / MAPE for regression."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mape,
    }


def cv_regression_metrics(estimator, X, y, cv: int = config.CV_FOLDS) -> dict[str, Any]:
    """5-fold cross-validation returning mean/std for RMSE, MAE and R2."""
    from sklearn.model_selection import KFold, cross_validate

    scores = cross_validate(
        estimator,
        X,
        y,
        cv=KFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_STATE),
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
        return_train_score=True,
    )
    out: dict[str, Any] = {"folds": cv}
    for key in ("rmse", "mae"):
        out[f"cv_{key}_mean"] = float(-scores[f"test_{key}"].mean())
        out[f"cv_{key}_std"] = float(scores[f"test_{key}"].std())
    out["cv_r2_mean"] = float(scores["test_r2"].mean())
    out["cv_r2_std"] = float(scores["test_r2"].std())
    out["cv_train_rmse_mean"] = float(-scores["train_rmse"].mean())
    out["fit_time_mean"] = float(scores["fit_time"].mean())
    out["score_time_mean"] = float(scores["score_time"].mean())
    return out


def measure_inference_time(model, X, repeats: int = 3) -> float:
    """Average inference time per 1 000 rows (milliseconds)."""
    X_small = X.iloc[: min(2000, len(X))]
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X_small)
        best = min(best, time.perf_counter() - start)
    return round(best / len(X_small) * 1000 * 1000, 3)  # ms per 1k rows


def plot_predicted_vs_actual(y_true, y_pred, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.scatter(y_true, y_pred, s=8, alpha=0.25, color="#2b6cb0", edgecolors="none")
    low = min(np.min(y_true), np.min(y_pred))
    high = max(np.max(y_true), np.max(y_pred))
    ax.plot([low, high], [low, high], "--", color="#e53e3e", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual median house value (USD)")
    ax.set_ylabel("Predicted median house value (USD)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_residuals(y_true, y_pred, title: str, path) -> None:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(y_pred, residuals, s=8, alpha=0.25, color="#38a169", edgecolors="none")
    axes[0].axhline(0, color="#e53e3e", lw=1.4)
    axes[0].set_xlabel("Predicted value (USD)")
    axes[0].set_ylabel("Residual (actual - predicted, USD)")
    axes[0].set_title("Residuals vs predictions")
    axes[0].grid(alpha=0.25)

    axes[1].hist(residuals, bins=60, color="#4c51bf", alpha=0.85)
    axes[1].axvline(0, color="#e53e3e", lw=1.4)
    axes[1].set_xlabel("Residual (USD)")
    axes[1].set_ylabel("Number of districts")
    axes[1].set_title("Residual distribution")
    axes[1].grid(alpha=0.25)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_learning_curve(estimator, X, y, title: str, path) -> dict[str, list[float]]:
    """Learning curve to expose over/under-fitting behaviour."""
    from sklearn.model_selection import learning_curve

    sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=3,
        scoring="neg_root_mean_squared_error",
        train_sizes=np.linspace(0.15, 1.0, 5),
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    train_rmse = -train_scores.mean(axis=1)
    val_rmse = -val_scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot(sizes, train_rmse, "o-", label="Training RMSE", color="#2b6cb0")
    ax.plot(sizes, val_rmse, "o-", label="Validation RMSE", color="#dd6b20")
    ax.set_xlabel("Training examples")
    ax.set_ylabel("RMSE (USD)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {
        "train_sizes": [int(s) for s in sizes],
        "train_rmse": [round(float(v), 2) for v in train_rmse],
        "val_rmse": [round(float(v), 2) for v in val_rmse],
    }


def save_metrics_csv(rows: list[dict], path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)
