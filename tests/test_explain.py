"""Tests for SHAP explainability across all saved model families."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from src import data, features
from src.explain import explain_instance
from src.registry import load_model, models_on_disk


@pytest.fixture(scope="module")
def one_record():
    df = data.load_clean()
    X, _ = data.split_xy(df)
    return X.iloc[[0]]


@pytest.mark.parametrize("model_name", sorted(models_on_disk()))
def test_explanation_is_additive_for_every_saved_model(model_name, one_record):
    """prediction = base_value + sum(contributions), with finite values and 16 features."""
    _, pipeline = load_model(model_name)
    prediction = float(pipeline.predict(one_record)[0])
    exp = explain_instance(pipeline, one_record)
    contributions = [c["contribution"] for c in exp["contributions"]]
    assert len(contributions) == 16
    assert all(np.isfinite(contributions))
    assert np.isfinite(exp["base_value"])
    reconstructed = exp["base_value"] + sum(contributions)
    # TreeSHAP and linear SHAP are exact; KernelSHAP (AdaBoost) is approximate.
    tolerance = 50.0 if model_name == "adaboost" else 1.0
    assert abs(reconstructed - prediction) <= tolerance, (
        f"{model_name}: base+sum={reconstructed:.2f} vs prediction={prediction:.2f}"
    )
    assert abs(exp["prediction"] - prediction) <= 1e-6
    # Contributions are sorted by absolute impact (largest first)
    abs_values = [abs(v) for v in contributions]
    assert abs_values == sorted(abs_values, reverse=True)


def test_linear_explanation_matches_coefficients(one_record):
    """For OLS the SHAP value of feature j equals coef_j * (x_j - mean_background_j)."""
    _, pipeline = load_model("linear_regression")
    exp = explain_instance(pipeline, one_record)
    model = pipeline.named_steps["model"]
    bg = pipeline._shap_background  # cached training background created by the explainer
    matrix = pipeline[:-1].transform(one_record)
    matrix = np.asarray(matrix, dtype=float)
    expected_diff = model.coef_ * (matrix[0] - bg.mean(axis=0))
    got = {c["feature"]: c["contribution"] for c in exp["contributions"]}
    names = features.feature_names(pipeline)
    for i, name in enumerate(names):
        assert got[name] == pytest.approx(expected_diff[i], abs=0.01)
