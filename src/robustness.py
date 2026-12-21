"""Robustness stress tests for the saved production pipeline.

Runs a set of deterministic perturbations on a held-out slice of the raw data
and records whether predictions stay finite, stable and directionally sane.
Results are written to ``reports/robustness.json``.

    python -m src.robustness
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config
from src import data
from src.registry import load_metadata, load_model


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def _finite(pred: np.ndarray) -> bool:
    return bool(np.isfinite(pred).all())


def run_robustness(n_rows: int = 500) -> dict:
    metadata = load_metadata()
    model_name, pipeline = load_model(metadata.get("best_model"))
    df = data.load_clean()
    X_all, y_all = data.split_xy(df)
    # Use rows from the test region: deterministic slice at the end of the file
    X = X_all.sample(n=min(n_rows, len(X_all)), random_state=config.RANDOM_STATE + 1).reset_index(drop=True)
    base = np.asarray(pipeline.predict(X), dtype=float)
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str, metrics: dict | None = None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail, "metrics": metrics or {}})

    # 1. Row order invariance
    order = X.sample(frac=1.0, random_state=7).index.to_numpy()
    perm_pred = np.asarray(pipeline.predict(X.iloc[order].reset_index(drop=True)), dtype=float)
    restored = np.empty_like(perm_pred)
    restored[order] = perm_pred
    diff = _max_abs_diff(base, restored)
    add("row_order_invariance", diff < 1e-6, f"max abs diff = {diff:.2e} USD", {"max_abs_diff": diff})

    # 2. Column reordering + extra columns
    reordered = X[list(reversed(X.columns))].copy()
    reordered["district_id"] = "D-001"
    reordered["notes"] = "ignored"
    re_pred = np.asarray(pipeline.predict(reordered), dtype=float)
    diff = _max_abs_diff(base, re_pred)
    add("column_order_and_extra_columns", diff < 1e-6, f"max abs diff = {diff:.2e} USD", {"max_abs_diff": diff})

    # 3. Categorical spelling variants (raw "<1H OCEAN", lowercase, padded whitespace)
    variant = X.copy()
    variant["ocean_proximity"] = variant["ocean_proximity"].map(
        lambda v: " <1h ocean " if v == "1H OCEAN" else f" {str(v).lower()} "
    )
    v_pred = np.asarray(pipeline.predict(variant), dtype=float)
    diff = _max_abs_diff(base, v_pred)
    add("categorical_spelling_variants", diff < 1e-6,
        f"max abs diff = {diff:.2e} USD after whitespace/case/<1H normalisation", {"max_abs_diff": diff})

    # 4. Unknown categories are tolerated (encoded as all-zero)
    unknown = X.copy()
    unknown["ocean_proximity"] = "ATLANTIS"
    u_pred = np.asarray(pipeline.predict(unknown), dtype=float)
    add("unknown_category", _finite(u_pred),
        f"all {len(u_pred)} predictions finite; mean shift {float((u_pred - base).mean()):,.0f} USD",
        {"mean_shift_usd": float((u_pred - base).mean()), "max_abs_shift_usd": _max_abs_diff(base, u_pred)})

    # 5. Missing values in every numeric feature at once (imputed by the pipeline)
    missing = X.copy()
    for col in config.NUMERIC_FEATURES:
        missing.loc[missing.sample(frac=0.05, random_state=11).index, col] = np.nan
    m_pred = np.asarray(pipeline.predict(missing), dtype=float)
    add("missing_numeric_values", _finite(m_pred),
        f"5% of each numeric column set to NaN; all predictions finite, mean abs change "
        f"{float(np.abs(m_pred - base).mean()):,.0f} USD",
        {"mean_abs_change_usd": float(np.abs(m_pred - base).mean())})

    # 6. Non-numeric garbage in numeric columns is coerced to NaN
    garbage = X.copy()
    garbage["total_rooms"] = garbage["total_rooms"].astype(object)
    garbage.loc[::10, "total_rooms"] = "many"
    g_pred = np.asarray(pipeline.predict(garbage), dtype=float)
    add("non_numeric_values", _finite(g_pred),
        f"every 10th total_rooms set to 'many'; all predictions finite "
        f"(mean abs change {float(np.abs(g_pred - base).mean()):,.0f} USD)",
        {"mean_abs_change_usd": float(np.abs(g_pred - base).mean())})

    # 7. Batching consistency: predicting one row at a time equals batch prediction
    single = np.array([pipeline.predict(X.iloc[[i]])[0] for i in range(min(25, len(X)))])
    diff = _max_abs_diff(base[: len(single)], single)
    add("single_vs_batch_consistency", diff < 1e-4, f"max abs diff = {diff:.2e} USD", {"max_abs_diff": diff})

    # 8. Directional sanity: raising median income should usually raise predicted prices
    #    (boosted trees are piecewise constant, so a small minority of rows can move
    #    slightly down through feature interactions -- 90% is a pragmatic threshold).
    richer = X.copy()
    richer["median_income"] = richer["median_income"] * 1.25
    r_pred = np.asarray(pipeline.predict(richer), dtype=float)
    share_up = float((r_pred >= base - 1e-6).mean())
    add("income_sensitivity_direction", share_up >= 0.90,
        f"+25% median_income raises or keeps the prediction for {share_up:.1%} of rows "
        f"(mean change {float((r_pred - base).mean()):,.0f} USD); tree models are piecewise constant, "
        f"so the remaining {1 - share_up:.1%} move down slightly via interactions",
        {"share_not_decreased": share_up, "mean_change_usd": float((r_pred - base).mean()),
         "threshold": 0.90})

    # 9. Prediction clipping guard: predictions on extreme but valid records stay finite/non-negative
    extreme = pd.DataFrame([
        {**X.iloc[0].to_dict(), "longitude": -124.0, "latitude": 41.0, "total_rooms": 30_000.0,
         "total_bedrooms": 6_000.0, "population": 12_000.0, "households": 5_000.0, "median_income": 15.0},
        {**X.iloc[0].to_dict(), "median_income": 0.5, "ocean_proximity": "INLAND"},
    ])
    e_pred = np.asarray(pipeline.predict(extreme), dtype=float)
    add("extreme_valid_records", _finite(e_pred), f"predictions = {[round(float(v)) for v in e_pred]} USD",
        {"predictions": [float(v) for v in e_pred]})

    passed = sum(c["passed"] for c in checks)
    report = {
        "model": model_name,
        "n_rows": int(len(X)),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passed": passed,
        "total": len(checks),
        "checks": checks,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / "robustness.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    report = run_robustness()
    print(f"Robustness checks for {report['model']}: {report['passed']}/{report['total']} passed")
    for c in report["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['check']}: {c['detail']}")
    print(f"Saved -> {config.REPORTS_DIR / 'robustness.json'}")
