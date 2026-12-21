"""Input validation, prediction helpers and data-drift detection.

Shared by the web UI and the JSON REST API so both enforce the same rules.
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd

import config
from src.data import normalize_ocean

MAX_BATCH_ROWS = 25_000
# Below this batch size drift statistics are still shown, but alerts are muted
# to avoid false positives from small-sample noise.
MIN_DRIFT_ROWS = 100

REQUIRED_COLUMNS = list(config.RAW_FEATURES)
NUMERIC_COLUMNS = list(config.NUMERIC_FEATURES)

COLUMN_ALIASES = {
    "lon": "longitude", "lng": "longitude", "long": "longitude",
    "lat": "latitude",
    "age": "housing_median_age", "housing_age": "housing_median_age",
    "rooms": "total_rooms",
    "bedrooms": "total_bedrooms",
    "pop": "population",
    "household": "households", "households_count": "households",
    "income": "median_income",
    "ocean": "ocean_proximity", "ocean_proximity_category": "ocean_proximity",
}


class ValidationError(Exception):
    """Raised when a request cannot be turned into valid model input."""

    def __init__(self, errors: list[str], warnings: list[str] | None = None):
        super().__init__("; ".join(errors))
        self.errors = errors
        self.warnings = warnings or []


def _normalise_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Map user column names to canonical names (case/punctuation tolerant)."""
    warnings: list[str] = []
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        target = key if key in REQUIRED_COLUMNS else COLUMN_ALIASES.get(key)
        if target and target not in used:
            mapping[col] = target
            used.add(target)
        elif target:
            warnings.append(f"Duplicate column '{col}' ignored (column '{target}' already present).")
    out = df.rename(columns=mapping)
    extras = [c for c in out.columns if c not in REQUIRED_COLUMNS]
    if extras:
        warnings.append(
            "Ignored extra column(s): " + ", ".join(str(c) for c in extras)
            + ". Engineered features are always computed by the saved pipeline."
        )
        out = out.drop(columns=extras)
    return out, list(mapping.values()), warnings


def _check_ranges(df: pd.DataFrame) -> list[str]:
    """Out-of-range warnings for numeric columns (values stay as given)."""
    messages: list[str] = []
    for col, (low, high) in config.VALID_RANGES.items():
        if col not in df.columns:
            continue
        bad = df[col].dropna()
        bad = bad[(bad < low) | (bad > high)]
        if len(bad):
            messages.append(
                f"'{col}' has {len(bad)} value(s) outside the expected range [{low:g}, {high:g}] "
                f"(e.g. {bad.iloc[0]:g}); predictions for those rows may be unreliable."
            )
    return messages


def validate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate a batch dataframe; returns cleaned frame + non-fatal warnings."""
    if df is None or len(df) == 0:
        raise ValidationError(["The input contains no rows. Provide at least one record."])
    if len(df) > MAX_BATCH_ROWS:
        raise ValidationError([
            f"The input has {len(df):,} rows, above the limit of {MAX_BATCH_ROWS:,} rows per request."
        ])

    df, mapped, warnings = _normalise_columns(df)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValidationError([
            "Missing required column(s): " + ", ".join(missing_cols)
            + ". Required columns are: " + ", ".join(REQUIRED_COLUMNS) + "."
        ])

    out = pd.DataFrame(index=df.index)

    # Numeric columns: coerce, count unparseable values
    for col in NUMERIC_COLUMNS:
        raw = df[col]
        numeric = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & numeric.isna()
        if bad.any():
            sample = str(raw[bad].iloc[0])[:30]
            warnings.append(
                f"'{col}': {int(bad.sum())} non-numeric value(s) treated as missing and imputed "
                f"(e.g. '{sample}')."
            )
        out[col] = numeric.astype(float)
        n_missing = int(numeric.isna().sum())
        if n_missing:
            warnings.append(
                f"'{col}': {n_missing} missing value(s) will be imputed by the saved preprocessing pipeline."
            )

    # Categorical column
    ocean_raw = df["ocean_proximity"]
    ocean = ocean_raw.map(normalize_ocean)
    unknown_mask = ~ocean.isin(config.OCEAN_CATEGORIES + ["missing"])
    if unknown_mask.any():
        examples = ", ".join(sorted({str(v)[:30] for v in ocean_raw[unknown_mask]})[:4])
        warnings.append(
            f"Unknown ocean_proximity value(s) in {int(unknown_mask.sum())} row(s) (e.g. {examples}); "
            f"they are encoded as all-zero (treated as 'missing'). Valid categories: "
            + ", ".join(config.OCEAN_CATEGORIES) + "."
        )
    out["ocean_proximity"] = ocean.where(~unknown_mask, "missing")

    warnings.extend(_check_ranges(out))

    # Soft consistency checks
    mask = out["total_bedrooms"].notna() & out["total_rooms"].notna()
    if (out.loc[mask, "total_bedrooms"] > out.loc[mask, "total_rooms"]).any():
        warnings.append("Some rows have total_bedrooms greater than total_rooms; please verify the input.")
    mask = out["households"].notna() & out["population"].notna()
    if (out.loc[mask, "households"] > out.loc[mask, "population"]).any():
        warnings.append("Some rows have more households than people; please verify the input.")
    if (out["households"].fillna(0) <= 0).any() or (out["total_rooms"].fillna(0) <= 0).any():
        warnings.append("Rows with households <= 0 or total_rooms <= 0 will rely on imputation for ratio features.")

    return out[REQUIRED_COLUMNS], warnings


def validate_manual(payload: dict[str, Any], allow_blanks: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Strict validation for the manual-entry form / single-record API.

    Raises ``ValidationError`` with field-level, user-readable messages.
    """
    errors: list[str] = []
    warnings: list[str] = []
    row: dict[str, float] = {}

    # Resolve alias keys (e.g. 'income' -> 'median_income')
    normalised: dict[str, Any] = {}
    for key, value in (payload or {}).items():
        clean_key = str(key).strip().lower().replace(" ", "_")
        target = clean_key if clean_key in REQUIRED_COLUMNS else COLUMN_ALIASES.get(clean_key)
        if target:
            normalised[target] = value

    for col in NUMERIC_COLUMNS:
        value = normalised.get(col)
        if value is None or (isinstance(value, str) and value.strip() == ""):
            errors.append(f"'{col}' is required.")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a number (received '{str(value)[:30]}').")
            continue
        if not math.isfinite(number):
            errors.append(f"'{col}' must be a finite number.")
            continue
        low, high = config.VALID_RANGES[col]
        if number < low or number > high:
            errors.append(f"'{col}' must be between {low:g} and {high:g} (received {number:g}).")
            continue
        row[col] = number

    ocean_value = normalised.get("ocean_proximity")
    if ocean_value is None or (isinstance(ocean_value, str) and ocean_value.strip() == ""):
        errors.append(
            "'ocean_proximity' is required. Choose one of: " + ", ".join(config.OCEAN_CATEGORIES) + "."
        )
    else:
        ocean = normalize_ocean(ocean_value)
        if ocean not in config.OCEAN_CATEGORIES:
            errors.append(
                f"Unknown ocean_proximity '{str(ocean_value)[:40]}'. "
                f"Valid categories: {', '.join(config.OCEAN_CATEGORIES)}."
            )
        else:
            row["ocean_proximity"] = ocean

    if errors:
        raise ValidationError(errors)

    df = pd.DataFrame([row])[REQUIRED_COLUMNS]

    if df["total_bedrooms"].iloc[0] > df["total_rooms"].iloc[0]:
        warnings.append("total_bedrooms is greater than total_rooms; please verify this record.")
    if df["households"].iloc[0] > df["population"].iloc[0]:
        warnings.append("households is greater than population; please verify this record.")

    return df, warnings


def predict_records(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Predict on validated raw records using the saved pipeline."""
    preds = np.asarray(pipeline.predict(X), dtype=float)
    # The training target is non-negative; clip pathological extrapolations.
    preds = np.clip(preds, 0.0, None)
    return preds


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read an uploaded CSV robustly (utf-8 / latin-1, BOM tolerated)."""
    if not content:
        raise ValidationError(["The uploaded file is empty."])
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise ValidationError([f"Could not parse the CSV file: {last_error}"])


def drift_report(df: pd.DataFrame, metadata: dict) -> dict:
    """Compare a batch of new records with the training reference distribution.

    Metrics per numeric feature:
      * standardised mean shift  = |mean_batch - mean_train| / std_train
      * share outside [q05, q95] of the training data
    Categorical: total-variation distance between category shares.
    Alert threshold: |shift| > 0.5, outside share > 20 %, or TV distance > 0.15.
    """
    reference = metadata.get("drift_reference", {})
    numeric_ref = reference.get("numeric", {})
    alerts: list[str] = []
    features: list[dict] = []
    # Small batches have noisy means and category shares; alerts only fire once
    # there are enough rows to make a false positive unlikely.  Statistics are
    # still reported for every batch.
    sufficient = len(df) >= MIN_DRIFT_ROWS

    for col, ref in numeric_ref.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(values) == 0:
            continue
        std = ref.get("std") or 1.0
        shift = abs(float(values.mean()) - ref["mean"]) / std
        outside = float(((values < ref["q05"]) | (values > ref["q95"])).mean())
        drift = sufficient and (shift > 0.5 or outside > 0.20)
        features.append({
            "feature": col,
            "batch_mean": round(float(values.mean()), 2),
            "train_mean": round(float(ref["mean"]), 2),
            "mean_shift_std": round(shift, 2),
            "share_outside_train_q05_q95": round(outside, 3),
            "drift": bool(drift),
        })
        if drift:
            alerts.append(
                f"Distribution shift detected in '{col}' (mean shift {shift:.2f} std, "
                f"{outside * 100:.1f}% of rows outside the training 5-95% interval)."
            )

    cat_ref = reference.get("categorical", {}).get("ocean_proximity", {})
    if cat_ref and "ocean_proximity" in df.columns:
        total = sum(cat_ref.values()) or 1
        batch_share = df["ocean_proximity"].value_counts(normalize=True)
        tv = 0.5 * sum(
            abs(float(batch_share.get(k, 0.0)) - v / total) for k, v in cat_ref.items()
        )
        drift = sufficient and tv > 0.15
        features.append({
            "feature": "ocean_proximity",
            "tv_distance": round(float(tv), 3),
            "drift": bool(drift),
        })
        if drift:
            alerts.append(
                f"Category mix of 'ocean_proximity' differs from training (total-variation distance {tv:.2f})."
            )

    return {
        "checked": bool(features),
        "n_rows_compared": int(len(df)),
        "sample_sufficient": bool(sufficient),
        "min_rows_for_alerts": MIN_DRIFT_ROWS,
        "note": (
            None if sufficient
            else f"Only {len(df)} row(s) compared; drift alerts require at least {MIN_DRIFT_ROWS} rows "
                 "to avoid small-sample noise."
        ),
        "features": features,
        "alerts": alerts,
        "thresholds": {"mean_shift_std": 0.5, "outside_share": 0.20, "tv_distance": 0.15},
        "status": "drift" if alerts else "ok",
    }
