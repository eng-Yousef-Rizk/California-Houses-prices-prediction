"""Data loading, cleaning and auditing.

The raw dataset is the California housing dataset (20 640 districts x 10 columns).
All cleaning decisions made here are also encoded in the inference pipeline so
that training and serving see identical inputs.
"""
from __future__ import annotations

import pandas as pd

import config

# Canonical spelling for the ocean proximity categories.
OCEAN_ALIASES = {
    "<1H OCEAN": "1H OCEAN",
    "1H OCEAN": "1H OCEAN",
    "NEAR BAY": "NEAR BAY",
    "NEAR OCEAN": "NEAR OCEAN",
    "INLAND": "INLAND",
    "ISLAND": "ISLAND",
}


def normalize_ocean(value) -> str:
    """Return the canonical label for an ocean_proximity value.

    Known variants such as ``"<1H OCEAN"`` are mapped to the canonical label.
    Values that are missing are returned as ``"missing"``; anything else is
    stripped/upper-cased and returned unchanged so the encoder can handle it.
    """
    if value is None:
        return "missing"
    if isinstance(value, float) and pd.isna(value):
        return "missing"
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "missing", "<na>"}:
        return "missing"
    key = " ".join(text.upper().split())
    return OCEAN_ALIASES.get(key, key)


def load_raw() -> pd.DataFrame:
    """Read the raw CSV from disk."""
    return pd.read_csv(config.RAW_DATA_FILE)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the deterministic, row-preserving cleaning steps.

    * strip / normalise the categorical ``ocean_proximity`` values
      (``<1H OCEAN`` -> ``1H OCEAN``)
    * coerce the numerical columns to ``float64``

    Rows are never dropped: the only missing column (``total_bedrooms``) is
    handled by the learned imputer inside the pipeline, and valid extreme
    districts are kept on purpose.
    """
    out = df.copy()
    for col in config.NUMERIC_FEATURES + [config.TARGET]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in config.CATEGORICAL_FEATURES:
        if col in out.columns:
            out[col] = out[col].map(normalize_ocean)
    return out


def load_clean() -> pd.DataFrame:
    """Convenience helper: raw data + cleaning."""
    return clean(load_raw())


def split_xy(df: pd.DataFrame):
    """Split a cleaned frame into features and regression target."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return X, y


def audit(df_raw: pd.DataFrame) -> dict:
    """Return a JSON-serialisable data-quality audit of the raw dataset."""
    df = df_raw.copy()
    n_rows, n_cols = df.shape

    missing = {
        col: {"count": int(df[col].isna().sum()), "pct": round(float(df[col].isna().mean() * 100), 3)}
        for col in df.columns
        if df[col].isna().any()
    }
    duplicates = int(df.duplicated().sum())

    ocean_raw = {str(k): int(v) for k, v in df["ocean_proximity"].value_counts().items()}
    ocean_cleaned = {str(k): int(v) for k, v in clean(df)["ocean_proximity"].value_counts().items()}
    rare_categories = [k for k, v in ocean_cleaned.items() if v < 30]

    # Business-rule violations (soft checks, reported not removed)
    invalid_total_rooms = int((df["total_rooms"] <= 0).sum())
    invalid_households = int((df["households"] <= 0).sum())
    bedrooms_gt_rooms = int((df["total_bedrooms"] > df["total_rooms"]).sum())
    households_gt_pop = int((df["households"] > df["population"]).sum())

    # Target anomalies
    capped_target = int((df[config.TARGET] >= config.TARGET_CAP).sum())
    income_max = float(df["median_income"].max())

    # Exact duplicate feature rows on the raw (numeric) columns
    feature_dupes = int(df.duplicated(subset=config.RAW_FEATURES).sum())

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": missing,
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_rows": duplicates,
        "duplicate_feature_rows": feature_dupes,
        "ocean_proximity_raw": ocean_raw,
        "ocean_proximity_cleaned": ocean_cleaned,
        "rare_categories": rare_categories,
        "invalid_records": {
            "total_rooms_non_positive": invalid_total_rooms,
            "households_non_positive": invalid_households,
            "total_bedrooms_gt_total_rooms": bedrooms_gt_rooms,
            "households_gt_population": households_gt_pop,
        },
        "target_capped_rows": capped_target,
        "target_capped_pct": round(capped_target / n_rows * 100, 2),
        "median_income_max": round(income_max, 4),
        "target": {
            "name": config.TARGET,
            "min": float(df[config.TARGET].min()),
            "max": float(df[config.TARGET].max()),
            "mean": round(float(df[config.TARGET].mean()), 2),
            "median": float(df[config.TARGET].median()),
        },
        "describe": df.describe().round(3).to_dict(),
    }


def dataset_summary(df: pd.DataFrame) -> dict:
    """Compact statistics used by the web UI."""
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_missing": int(df.isna().sum().sum()),
        "missing": {c: int(v) for c, v in df.isna().sum().items() if v},
        "target": {
            "name": config.TARGET,
            "mean": round(float(df[config.TARGET].mean()), 2),
            "median": round(float(df[config.TARGET].median()), 2),
            "min": float(df[config.TARGET].min()),
            "max": float(df[config.TARGET].max()),
            "std": round(float(df[config.TARGET].std()), 2),
        },
        "ocean_proximity": {str(k): int(v) for k, v in df["ocean_proximity"].value_counts().items()},
        "correlations": {
            c: round(float(df[c].corr(df[config.TARGET])), 4)
            for c in config.NUMERIC_FEATURES
        },
    }
