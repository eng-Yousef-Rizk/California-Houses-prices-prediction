"""Integration tests for the JSON REST API."""
from __future__ import annotations

import io

import pandas as pd
import pytest

import config


def test_api_index_lists_endpoints(client):
    resp = client.get("/api")
    assert resp.status_code == 200
    data = resp.get_json()
    paths = {e["path"] for e in data["endpoints"]}
    assert "/api/predict" in paths and "/api/health" in paths


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok" and body["ready"] is True
    assert body["best_model"]
    assert len(body["available_models"]) >= 8


def test_models_leaderboard(client, metadata):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["best_model"] == metadata["best_model"]
    assert body["count"] == len(metadata["models"])
    names = [m["name"] for m in body["models"]]
    assert body["best_model"] == names[0]  # sorted by CV RMSE
    cv_values = [m["cv_rmse"] for m in body["models"]]
    assert cv_values == sorted(cv_values)


def test_model_detail_and_unknown(client):
    import json

    ok = client.get("/api/models/xgboost")
    assert ok.status_code == 200
    # Strict JSON: no NaN / Infinity tokens (requests/JS clients cannot parse them)
    def reject(token):
        raise ValueError(f"non-standard JSON constant: {token}")

    body = json.loads(ok.data.decode("utf-8"), parse_constant=reject)
    assert body["name"] == "xgboost"
    assert body["params"]["missing"] is None
    missing = client.get("/api/models/does_not_exist")
    assert missing.status_code == 404
    assert "error" in missing.get_json()


def test_predict_single_record(client, valid_payload):
    resp = client.post("/api/predict", json={"model": "xgboost", "features": valid_payload})
    assert resp.status_code == 200
    body = resp.get_json()
    assert isinstance(body["prediction"], float)
    assert 0 < body["prediction"] < 1_000_000
    assert body["currency"] == "USD"
    assert body["model"] == "xgboost"


def test_predict_accepts_flat_body_and_other_models(client, valid_payload):
    predictions = {}
    for model in ("linear_regression", "random_forest_tuned", "xgboost"):
        resp = client.post("/api/predict", json={**valid_payload, "model": model})
        assert resp.status_code == 200
        predictions[model] = resp.get_json()["prediction"]
    # different models should not all produce identical numbers
    assert len(set(round(v, 2) for v in predictions.values())) >= 2


def test_predict_with_explanation(client, valid_payload):
    resp = client.post("/api/predict", json={"features": valid_payload, "explain": True})
    assert resp.status_code == 200
    body = resp.get_json()
    assert "explanation" in body
    exp = body["explanation"]
    assert isinstance(exp["base_value"], float)
    assert len(exp["contributions"]) >= 1
    assert {"feature", "contribution"} <= set(exp["contributions"][0])


@pytest.mark.parametrize("model", ["linear_regression", "ridge", "adaboost", "decision_tree", "random_forest"])
def test_predict_explanation_available_for_non_xgboost_models(client, valid_payload, model):
    resp = client.post("/api/predict", json={"model": model, "features": valid_payload, "explain": True})
    assert resp.status_code == 200
    body = resp.get_json()
    assert "explanation_error" not in body
    exp = body["explanation"]
    assert isinstance(exp["base_value"], float)
    assert len(exp["contributions"]) == 8
    assert {"feature", "contribution"} <= set(exp["contributions"][0])


def test_predict_validation_errors(client, valid_payload):
    bad = dict(valid_payload, median_income=999, ocean_proximity="MOON")
    resp = client.post("/api/predict", json={"features": bad})
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["error"] == "Validation failed."
    msgs = " ".join(body["details"]["messages"])
    assert "median_income" in msgs and "MOON" in msgs

    missing = client.post("/api/predict", json={"features": {"longitude": -122}})
    assert missing.status_code == 400
    assert len(missing.get_json()["details"]["messages"]) >= 2


def test_predict_requires_json(client):
    resp = client.post("/api/predict", data="not json", content_type="text/plain")
    assert resp.status_code == 415


def test_predict_unknown_model(client, valid_payload):
    resp = client.post("/api/predict", json={"model": "nope", "features": valid_payload})
    assert resp.status_code == 400
    assert "Unknown model" in resp.get_json()["error"]


def test_batch_predict_and_download(client, sample_rows):
    df = pd.DataFrame(sample_rows)[config.RAW_FEATURES]
    payload = {"file": (io.BytesIO(df.to_csv(index=False).encode()), "batch.csv"), "model": "xgboost"}
    resp = client.post("/api/predict/batch", data=payload, content_type="multipart/form-data")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["rows"] == len(sample_rows)
    assert body["model"] == "xgboost"
    assert body["summary"]["count"] == len(sample_rows)
    assert "drift" in body
    assert len(body["preview"]) == len(sample_rows)
    assert "predicted_median_house_value" in body["preview"][0]

    download = client.get(body["download_url"])
    assert download.status_code == 200
    got = pd.read_csv(io.BytesIO(download.data))
    assert len(got) == len(sample_rows)
    assert "predicted_median_house_value" in got.columns
    assert got["predicted_median_house_value"].notna().all()


def test_batch_upload_with_messy_values_gives_warnings(client):
    with open(config.SAMPLE_DIR / "batch_messy.csv", "rb") as fh:
        payload = {"file": (io.BytesIO(fh.read()), "batch_messy.csv")}
    resp = client.post("/api/predict/batch", data=payload, content_type="multipart/form-data")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["rows"] == 12
    text = " ".join(body["warnings"])
    assert "non-numeric" in text
    assert "Unknown ocean_proximity" in text
    assert len(body["preview"]) > 0
    assert all("predicted_median_house_value" in row for row in body["preview"])


def test_batch_missing_columns_returns_clear_error(client):
    with open(config.SAMPLE_DIR / "batch_missing_columns.csv", "rb") as fh:
        payload = {"file": (io.BytesIO(fh.read()), "batch_missing_columns.csv")}
    resp = client.post("/api/predict/batch", data=payload, content_type="multipart/form-data")
    assert resp.status_code == 400
    body = resp.get_json()
    msgs = " ".join(body["details"]["messages"])
    assert "Missing required column" in msgs
    assert "median_income" in msgs


def test_batch_without_file_is_rejected(client):
    resp = client.post("/api/predict/batch", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "No file uploaded" in resp.get_json()["error"]


def test_batch_unknown_model_is_rejected(client, sample_rows):
    df = pd.DataFrame(sample_rows)[config.RAW_FEATURES]
    payload = {"file": (io.BytesIO(df.to_csv(index=False).encode()), "batch.csv"), "model": "nope"}
    resp = client.post("/api/predict/batch", data=payload, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "Unknown model" in resp.get_json()["error"]


def test_dataset_summary_endpoint(client):
    resp = client.get("/api/dataset/summary")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["rows"] == 20640
    assert "audit" in body and body["audit"]["missing"]["total_bedrooms"]["count"] == 207


def test_reports_endpoints(client):
    for path in ("/api/experiments", "/api/shap", "/api/eda"):
        resp = client.get(path)
        assert resp.status_code in (200, 404)
        if resp.status_code == 404:
            pytest.skip(f"{path} report not generated yet")


def test_api_404_returns_json(client):
    resp = client.get("/api/unknown-endpoint")
    assert resp.status_code == 404
    assert resp.is_json
