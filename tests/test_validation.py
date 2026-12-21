"""Tests for input validation, CSV parsing and drift detection."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

import config
from src import data, inference
from src.inference import ValidationError


def test_validate_manual_accepts_valid_record(valid_payload):
    X, warnings = inference.validate_manual(valid_payload)
    assert list(X.columns) == config.RAW_FEATURES
    assert X.iloc[0]["ocean_proximity"] == "NEAR BAY"
    assert warnings == []


def test_validate_manual_accepts_aliases_and_normalises_ocean(valid_payload):
    alias_payload = {
        "lon": -122.25, "lat": 37.85, "age": 29, "rooms": 2127, "bedrooms": 435,
        "pop": 1166, "household": 409, "income": 3.53, "ocean": "<1H OCEAN",
    }
    X, _ = inference.validate_manual(alias_payload)
    assert X.iloc[0]["longitude"] == -122.25
    assert X.iloc[0]["ocean_proximity"] == "1H OCEAN"


@pytest.mark.parametrize("missing_field", ["longitude", "median_income", "ocean_proximity"])
def test_validate_manual_reports_missing_fields(valid_payload, missing_field):
    payload = dict(valid_payload)
    payload.pop(missing_field)
    with pytest.raises(ValidationError) as exc:
        inference.validate_manual(payload)
    assert any(missing_field in e for e in exc.value.errors)


def test_validate_manual_rejects_non_numeric(valid_payload):
    payload = dict(valid_payload, total_rooms="many")
    with pytest.raises(ValidationError) as exc:
        inference.validate_manual(payload)
    assert any("must be a number" in e for e in exc.value.errors)


def test_validate_manual_rejects_out_of_range(valid_payload):
    payload = dict(valid_payload, median_income=150)
    with pytest.raises(ValidationError) as exc:
        inference.validate_manual(payload)
    assert any("between 0 and 20" in e for e in exc.value.errors)


def test_validate_manual_rejects_unknown_category(valid_payload):
    payload = dict(valid_payload, ocean_proximity="MOON BASE")
    with pytest.raises(ValidationError) as exc:
        inference.validate_manual(payload)
    message = " ".join(exc.value.errors)
    assert "Unknown ocean_proximity" in message
    assert "NEAR BAY" in message  # lists valid categories


def test_validate_manual_warns_on_inconsistent_values(valid_payload):
    payload = dict(valid_payload, total_bedrooms=5000)  # within range but > total_rooms
    X, warnings = inference.validate_manual(payload)
    assert len(X) == 1
    assert any("total_bedrooms" in w for w in warnings)


def test_validate_dataframe_handles_reordered_extra_and_aliases(sample_rows):
    df = pd.DataFrame(sample_rows).rename(
        columns={"longitude": "lon", "latitude": "lat", "median_income": "income"}
    )
    df["extra_column"] = "ignored"
    df = df[list(reversed(df.columns))]
    X, warnings = inference.validate_dataframe(df)
    assert list(X.columns) == config.RAW_FEATURES
    assert len(X) == len(sample_rows)
    assert any("Ignored extra column" in w for w in warnings)


def test_validate_dataframe_missing_columns_is_fatal(sample_rows):
    df = pd.DataFrame(sample_rows).drop(columns=["median_income", "latitude"])
    with pytest.raises(ValidationError) as exc:
        inference.validate_dataframe(df)
    message = " ".join(exc.value.errors)
    assert "median_income" in message and "latitude" in message


def test_validate_dataframe_empty_input_is_fatal():
    with pytest.raises(ValidationError):
        inference.validate_dataframe(pd.DataFrame())


def test_validate_dataframe_messy_values_become_warnings():
    df = pd.DataFrame({
        "longitude": [-122.0, -200.0], "latitude": [37.0, 34.0], "housing_median_age": [20.0, 20.0],
        "total_rooms": ["many", 1000.0], "total_bedrooms": [np.nan, 200.0],
        "population": [900.0, 800.0], "households": [300.0, 300.0],
        "median_income": [99.0, 3.5], "ocean_proximity": ["MOON BASE", "<1H OCEAN"],
    })
    X, warnings = inference.validate_dataframe(df)
    text = " ".join(warnings)
    assert "non-numeric" in text
    assert "Unknown ocean_proximity" in text
    assert "outside the expected range" in text
    assert "missing value" in text
    assert X.loc[0, "ocean_proximity"] == "missing"
    assert X.loc[1, "ocean_proximity"] == "1H OCEAN"
    assert np.isnan(X.loc[0, "total_rooms"])
    assert np.isnan(X.loc[0, "total_bedrooms"])


def test_read_csv_bytes_rejects_empty_and_reports_garbage():
    with pytest.raises(ValidationError):
        inference.read_csv_bytes(b"")
    df = inference.read_csv_bytes(b"a,b\n1,2\n")
    assert list(df.columns) == ["a", "b"]


def test_drift_report_flags_shifted_batch(metadata):
    df = data.load_clean()
    reference = metadata["drift_reference"]
    same = df.sample(n=200, random_state=config.RANDOM_STATE)
    report = inference.drift_report(same, metadata)
    assert report["status"] == "ok"

    shifted = same.copy()
    shifted["median_income"] = shifted["median_income"] * 3
    shifted["ocean_proximity"] = "INLAND"
    report = inference.drift_report(shifted, metadata)
    assert report["status"] == "drift"
    flagged = {f["feature"] for f in report["features"] if f["drift"]}
    assert "median_income" in flagged
    assert "ocean_proximity" in flagged
    assert reference["numeric"]["median_income"]["std"] > 0


def test_drift_report_mutes_alerts_for_small_batches(metadata):
    df = data.load_clean().sample(n=25, random_state=42)
    report = inference.drift_report(df, metadata)
    assert report["status"] == "ok"
    assert report["sample_sufficient"] is False
    assert report["alerts"] == []
    assert report["min_rows_for_alerts"] == 100
    assert "at least 100 rows" in report["note"]


def test_metadata_contains_drift_reference(metadata):
    ref = metadata["drift_reference"]
    for col in config.NUMERIC_FEATURES:
        assert {"mean", "std", "q05", "q50", "q95"} <= set(ref["numeric"][col])
    assert "ocean_proximity" in ref["categorical"]
