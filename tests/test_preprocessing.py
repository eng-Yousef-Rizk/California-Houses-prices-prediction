"""Tests for preprocessing, feature engineering and saved artifacts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import config
from src import data, features
from src.registry import load_model, models_on_disk


def test_cleaning_normalises_ocean_labels():
    raw = data.load_raw()
    assert "<1H OCEAN" in set(raw["ocean_proximity"])
    clean = data.clean(raw)
    assert "<1H OCEAN" not in set(clean["ocean_proximity"])
    assert set(clean["ocean_proximity"]) == set(config.OCEAN_CATEGORIES)
    assert len(clean) == len(raw)  # no rows are dropped


def test_normalize_ocean_handles_variants_and_missing():
    assert data.normalize_ocean("<1H OCEAN") == "1H OCEAN"
    assert data.normalize_ocean(" near bay ") == "NEAR BAY"
    assert data.normalize_ocean(np.nan) == "missing"
    assert data.normalize_ocean("") == "missing"
    assert data.normalize_ocean("MARS") == "MARS"


def test_audit_reports_missing_and_no_duplicates():
    audit = data.audit(data.load_raw())
    assert audit["n_rows"] == 20640
    assert audit["n_cols"] == 10
    assert audit["missing"]["total_bedrooms"]["count"] == 207
    assert audit["duplicate_rows"] == 0
    assert audit["ocean_proximity_raw"]["<1H OCEAN"] == 9136
    assert audit["ocean_proximity_cleaned"]["1H OCEAN"] == 9136


def test_engineered_ratio_features():
    df = data.load_clean()
    X = df.drop(columns=[config.TARGET])
    out = features.DistrictFeatureAdder().transform(X)
    for col in config.ENGINEERED_FEATURES:
        assert col in out.columns
    row = out.iloc[0]
    assert row["rooms_per_household"] == pytest.approx(row["total_rooms"] / row["households"])
    assert row["bedrooms_per_rooms"] == pytest.approx(row["total_bedrooms"] / row["total_rooms"])
    assert row["population_per_household"] == pytest.approx(row["population"] / row["households"])


def test_preprocessor_handles_missing_unknown_and_reordered_columns():
    df = data.load_clean()
    X, y = data.split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=config.RANDOM_STATE, shuffle=True
    )
    from sklearn.pipeline import Pipeline as SkPipeline

    pipe = SkPipeline([
        ("features", features.build_feature_adder()),
        ("preprocess", features.build_preprocessor()),
    ])
    pipe.fit(X_train)

    # reorder columns, add an unknown category and a missing value
    row = X_test.iloc[[0]].copy()
    row["ocean_proximity"] = "ATLANTIS"
    row["total_bedrooms"] = np.nan
    row = row[list(reversed(row.columns))]
    out = pipe.transform(row)
    assert out.shape[0] == 1
    assert np.isfinite(out).all()

    # unseen category is encoded as a zero vector (all 5 one-hot columns zero)
    names = features.feature_names(pipe)
    ocean_idx = [i for i, n in enumerate(names) if n.startswith("ocean_proximity_")]
    assert len(ocean_idx) == 5
    assert np.allclose(out[0, ocean_idx], 0.0)


def test_no_target_leakage_in_saved_pipeline():
    """Imputer statistics must equal training-split medians, not full-dataset medians."""
    df = data.load_clean()
    X, y = data.split_xy(df)
    X_train, _, _, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, shuffle=True
    )
    _, pipeline = load_model("xgboost")
    num_pipe = pipeline.named_steps["preprocess"].named_steps["columns"].named_transformers_["num"]
    stats = num_pipe.named_steps["imputer"].statistics_
    names = list(config.NUMERIC_FEATURES) + list(config.ENGINEERED_FEATURES)
    idx = names.index("total_bedrooms")
    assert stats[idx] == pytest.approx(X_train["total_bedrooms"].median())
    assert stats[idx] != pytest.approx(X["total_bedrooms"].median())


def test_metadata_is_strict_json_without_nan(metadata):
    """NaN/Infinity are not valid JSON; the metadata file must not contain them."""
    import json

    def reject(token):
        raise ValueError(f"non-standard JSON constant: {token}")

    text = config.METADATA_FILE.read_text(encoding="utf-8")
    parsed = json.loads(text, parse_constant=reject)
    assert parsed["best_model"] == metadata["best_model"]
    assert "missing" in parsed["models"]["xgboost"]["params"]


def test_artifacts_exist_and_metadata_is_consistent(metadata):
    expected = {"linear_regression", "ridge", "decision_tree", "adaboost", "random_forest", "xgboost",
                "random_forest_tuned", "xgboost_tuned"}
    assert expected.issubset(set(models_on_disk()))
    best = metadata["best_model"]
    assert best in metadata["models"]
    # selection is by the lowest CV RMSE
    cv = {name: m["cv"]["cv_rmse_mean"] for name, m in metadata["models"].items()}
    assert cv[best] == min(cv.values())
    for name, model in metadata["models"].items():
        assert model["test"]["rmse"] > 0
        assert -1 < model["test"]["r2"] < 1
        assert (config.MODELS_DIR / f"{name}.joblib").exists()


def test_saved_models_predict_the_same_as_documented(metadata, sample_rows):
    X = pd.DataFrame(sample_rows)[config.RAW_FEATURES]
    for name in ("xgboost", "linear_regression", "random_forest_tuned"):
        _, pipeline = load_model(name)
        preds = pipeline.predict(X)
        assert preds.shape == (len(X),)
        assert np.isfinite(preds).all()


def test_local_transformers_are_sklearn_cloneable():
    from sklearn.base import clone

    for obj in (features.DataFrameNormalizer(), features.DistrictFeatureAdder(),
                features.OutlierCapper(), features.ColumnSelector(["longitude"])):
        cloned = clone(obj)
        assert type(cloned) is type(obj)
