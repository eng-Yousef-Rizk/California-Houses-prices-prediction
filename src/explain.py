"""Explainable AI (bonus): global and per-prediction SHAP explanations.

Explains the transformed feature space (after the saved preprocessing
pipeline) and maps names back to the original/engineered feature names:

* **Tree models** (XGBoost, Random Forest, Decision Tree): ``shap.TreeExplainer``
  with XGBoost's native ``pred_contribs`` (exact TreeSHAP) as a fallback.
* **Linear models** (Linear Regression, Ridge): ``shap.LinearExplainer``
  (exact, background = sample of the training split).
* **AdaBoost** (and any other estimator): ``shap.KernelExplainer``
  (model-agnostic KernelSHAP on a small background sample).

Run:  python -m src.explain
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src import data, features
from src.registry import load_metadata, load_model

# Background sample sizes for the model-agnostic explainers
_BACKGROUND_SIZE = 100
_KERNEL_BACKGROUND_SIZE = 16
_KERNEL_NSAMPLES = 256


def _training_background(pipeline, n_rows: int = _BACKGROUND_SIZE) -> np.ndarray:
    """Transformed sample of the *training* split, cached on the pipeline object."""
    cached = getattr(pipeline, "_shap_background", None)
    if cached is not None:
        return cached
    from sklearn.model_selection import train_test_split

    df = data.load_clean()
    X, _ = data.split_xy(df)
    X_train, _ = train_test_split(
        X, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )
    sample = X_train.sample(n=min(n_rows, len(X_train)), random_state=config.RANDOM_STATE)
    background = _to_matrix(pipeline, sample)
    pipeline._shap_background = background  # runtime cache only (not serialized)
    return background


def _to_matrix(pipeline, X):
    """Apply every pipeline step except the final estimator."""
    transformed = X
    for name, step in pipeline.named_steps.items():
        if name == "model":
            continue
        transformed = step.transform(transformed)
    return np.asarray(transformed, dtype=float)


def _base_scalar(base) -> float:
    if isinstance(base, (list, tuple, np.ndarray)):
        base = np.ravel(base)[0]
    return float(base)


def _linear_shap(model, matrix: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact linear SHAP: base = E[f(background)], contributions = coef * (x - E[background])."""
    import shap

    explainer = shap.LinearExplainer(model, shap.maskers.Independent(background))
    values = np.asarray(explainer.shap_values(matrix), dtype=float)
    if values.ndim == 3:
        values = values[:, :, 0]
    return values, _base_scalar(explainer.expected_value)


def _kernel_shap(model, matrix: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, float]:
    """Model-agnostic KernelSHAP (used for AdaBoost and unknown estimators)."""
    import shap

    if background.shape[0] > _KERNEL_BACKGROUND_SIZE:
        background = background[:_KERNEL_BACKGROUND_SIZE]
    explainer = shap.KernelExplainer(model.predict, background)
    values = np.asarray(
        explainer.shap_values(matrix, nsamples=_KERNEL_NSAMPLES, silent=True), dtype=float
    )
    if values.ndim == 3:
        values = values[:, :, 0]
    return values, _base_scalar(explainer.expected_value)


def _explain_matrix(pipeline, X):
    """Return (shap_values [n, f], base_value scalar) for rows in X.

    Model-family routing:
      * LinearRegression / Ridge      -> shap.LinearExplainer (exact)
      * AdaBoostRegressor             -> shap.KernelExplainer (model-agnostic)
      * XGBoost / RandomForest / Tree -> shap.TreeExplainer (+ XGBoost fallback)
      * any other estimator           -> shap.KernelExplainer fallback
    """
    from sklearn.ensemble import AdaBoostRegressor
    from sklearn.linear_model import LinearRegression, Ridge

    model = pipeline.named_steps["model"]
    matrix = _to_matrix(pipeline, X)

    if isinstance(model, (LinearRegression, Ridge)):
        return _linear_shap(model, matrix, _training_background(pipeline))

    if isinstance(model, AdaBoostRegressor):
        return _kernel_shap(model, matrix, _training_background(pipeline))

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix)
        base = _base_scalar(explainer.expected_value)
        values = np.asarray(values, dtype=float)
        if values.ndim == 3:
            values = values[:, :, 0]
        return values, base
    except Exception:
        # XGBoost fallback: exact TreeSHAP through the booster
        try:
            import xgboost as xgb

            booster = model.get_booster() if hasattr(model, "get_booster") else None
            if booster is None:
                raise RuntimeError("model does not expose a booster")
            contribs = booster.predict(xgb.DMatrix(matrix), pred_contribs=True)
            contribs = np.asarray(contribs, dtype=float)
            return contribs[:, :-1], float(contribs[0, -1])
        except Exception:
            # Generic last resort for any other estimator
            return _kernel_shap(model, matrix, _training_background(pipeline))


def explain_instance(pipeline, X_row) -> dict:
    """Explain one prediction (a single-row DataFrame)."""
    values, base = _explain_matrix(pipeline, X_row)
    names = features.feature_names(pipeline) or [f"feature_{i}" for i in range(values.shape[1])]
    contributions = [
        {"feature": n, "value": float(X_row.iloc[0][n]) if n in X_row.columns else None,
         "contribution": float(v)}
        for n, v in zip(names, values[0])
    ]
    contributions.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    prediction = float(pipeline.predict(X_row)[0])
    return {
        "prediction": prediction,
        "base_value": base,
        "contributions": contributions,
    }


def run_global(model_name: str | None = None, n_rows: int = 400) -> dict:
    """Global SHAP analysis for the selected model on a sample of the test set."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    name = model_name or metadata.get("best_model", "xgboost")
    name, pipeline = load_model(name)

    df = data.load_clean()
    X, y = data.split_xy(df)
    sample = X.sample(n=min(n_rows, len(X)), random_state=config.RANDOM_STATE)
    values, base = _explain_matrix(pipeline, sample)
    names = features.feature_names(pipeline) or [f"feature_{i}" for i in range(values.shape[1])]

    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)
    rows = [
        {"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 2)}
        for i in reversed(order)
    ]

    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.barh([names[i] for i in order], mean_abs[order], color="#6b46c1")
    ax.set_xlabel("Mean |SHAP value| (impact on predicted USD)")
    ax.set_title(f"Global feature effects (TreeSHAP) - {name}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "shap_global_importance.png", dpi=140)
    plt.close(fig)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": name,
        "sample_rows": int(len(sample)),
        "base_value": round(base, 2),
        "global_importance": rows,
        "figure": "figures/shap_global_importance.png",
        "note": (
            "SHAP values are additive: prediction = base_value + sum(contributions). "
            "Computed on the transformed feature space; values are in USD."
        ),
    }
    (config.ARTIFACTS_DIR / "shap_global.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Global SHAP explanation saved for {name} -> artifacts/shap_global.json")
    return out


if __name__ == "__main__":
    run_global()
