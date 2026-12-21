"""Tests for the HTML pages and form workflows."""
from __future__ import annotations

import io

import pandas as pd

import config


def test_all_pages_render(client):
    for path in ("/", "/home", "/dataset", "/predict", "/batch", "/models", "/experiments", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}"
        assert b"<html" in resp.data.lower()


def test_home_shows_best_model_and_leaderboard(client, metadata):
    resp = client.get("/")
    html = resp.get_data(as_text=True)
    assert "Predicting California District House Prices" in html
    assert "Model leaderboard" in html
    assert "20,640" in html


def test_dataset_page_has_audit_and_eda(client):
    html = client.get("/dataset").get_data(as_text=True)
    assert "Data-quality audit" in html
    assert "total_bedrooms" in html
    assert "Analytical questions" in html
    assert "plotly" in html.lower()


def test_predict_form_submission(client):
    form = {
        "model": "xgboost",
        "longitude": "-122.25", "latitude": "37.85", "housing_median_age": "29",
        "total_rooms": "2127", "total_bedrooms": "435", "population": "1166",
        "households": "409", "median_income": "3.53", "ocean_proximity": "NEAR BAY",
    }
    resp = client.post("/predict", data=form)
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Estimated median house value" in html
    assert "Why this prediction?" in html
    assert "$" in html


def test_predict_form_validation_errors_are_shown(client, valid_payload):
    form = {**{k: str(v) for k, v in valid_payload.items()}, "model": "xgboost"}
    form["median_income"] = "150"
    form["ocean_proximity"] = "ATLANTIS"
    resp = client.post("/predict", data=form)
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Please fix the following" in html
    assert "median_income" in html
    assert "Unknown ocean_proximity" in html


def test_predict_form_missing_field(client, valid_payload):
    form = {**{k: str(v) for k, v in valid_payload.items()}, "model": "xgboost"}
    form["longitude"] = ""
    resp = client.post("/predict", data=form)
    assert resp.status_code == 200
    assert "&#39;longitude&#39; is required" in resp.get_data(as_text=True) or "'longitude' is required" in resp.get_data(as_text=True)


def test_predict_with_linear_model_shows_shap_breakdown(client, valid_payload):
    form = {**{k: str(v) for k, v in valid_payload.items()}, "model": "linear_regression"}
    html = client.post("/predict", data=form).get_data(as_text=True)
    assert "Estimated median house value" in html
    assert "Why this prediction?" in html
    assert "Base value $" in html
    assert "could not be computed" not in html


def test_predict_with_adaboost_shows_shap_breakdown(client, valid_payload):
    form = {**{k: str(v) for k, v in valid_payload.items()}, "model": "adaboost"}
    html = client.post("/predict", data=form).get_data(as_text=True)
    assert "Estimated median house value" in html
    assert "Why this prediction?" in html
    assert "Base value $" in html
    assert "could not be computed" not in html


def test_batch_upload_flow_and_download(client):
    with open(config.SAMPLE_DIR / "batch_input.csv", "rb") as fh:
        payload = {"file": (io.BytesIO(fh.read()), "batch_input.csv"), "model": "xgboost"}
    resp = client.post("/batch", data=payload, content_type="multipart/form-data")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Download results CSV" in html
    assert "Distribution drift check" in html
    assert "Preview" in html

    import re

    match = re.search(r'href="(/batch/download/[a-f0-9]+)"', html)
    assert match, "download link not found"
    download = client.get(match.group(1))
    assert download.status_code == 200
    df = pd.read_csv(io.BytesIO(download.data))
    assert len(df) == 25
    assert "predicted_median_house_value" in df.columns


def test_batch_messy_file_shows_warnings(client):
    with open(config.SAMPLE_DIR / "batch_messy.csv", "rb") as fh:
        payload = {"file": (io.BytesIO(fh.read()), "batch_messy.csv")}
    html = client.post("/batch", data=payload, content_type="multipart/form-data").get_data(as_text=True)
    assert "Data-quality warnings" in html
    assert "Unknown ocean_proximity" in html


def test_batch_missing_columns_shows_error(client):
    with open(config.SAMPLE_DIR / "batch_missing_columns.csv", "rb") as fh:
        payload = {"file": (io.BytesIO(fh.read()), "batch_missing_columns.csv")}
    resp = client.post("/batch", data=payload, content_type="multipart/form-data")
    html = resp.get_data(as_text=True)
    assert "could not be processed" in html
    assert "Missing required column" in html


def test_batch_without_file_shows_error(client):
    html = client.post("/batch", data={"model": "xgboost"}).get_data(as_text=True)
    assert "Please choose a CSV file" in html


def test_batch_expired_download_404(client):
    assert client.get("/batch/download/doesnotexist").status_code == 404
    assert client.get("/batch/download/abc123").status_code == 404


def test_media_and_static_served(client):
    assert client.get("/media/pred_vs_actual.png").status_code == 200
    assert client.get("/static/css/main.css").status_code == 200
    assert client.get("/sample/batch_input.csv").status_code == 200


def test_unknown_page_returns_html_404(client):
    resp = client.get("/no-such-page")
    assert resp.status_code == 404
    assert b"Page not found" in resp.data


def test_models_page_lists_all_models(client, metadata):
    html = client.get("/models").get_data(as_text=True)
    for label in ("Linear Regression", "XGBoost Regressor", "Random Forest", "AdaBoost"):
        assert label in html
    assert "Selected" in html
