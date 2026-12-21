"""Web pages and JSON REST API for the house-price regression system."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)

import config
from src import data, explain, inference
from src.inference import ValidationError

bp = Blueprint("main", __name__)

RESULT_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")

FORM_FIELDS = [
    ("longitude", "Longitude", -122.25, "Degrees, e.g. -122.25"),
    ("latitude", "Latitude", 37.85, "Degrees, e.g. 37.85"),
    ("housing_median_age", "Housing median age (years)", 29, "e.g. 29"),
    ("total_rooms", "Total rooms in district", 2127, "e.g. 2127"),
    ("total_bedrooms", "Total bedrooms in district", 435, "e.g. 435"),
    ("population", "Population of district", 1166, "e.g. 1166"),
    ("households", "Households in district", 409, "e.g. 409"),
    ("median_income", "Median income (tens of thousands USD)", 3.53, "e.g. 3.53"),
]

MAX_BATCH_STORED = 30


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _state():
    return current_app.extensions["state"]


def _not_ready_response():
    state = _state()
    message = state.error or "Trained artifacts are not available."
    return message


def _model_label(state, name: str | None) -> str:
    if not name:
        return "—"
    return state.metadata.get("models", {}).get(name, {}).get("label", name)


def _model_choices(state):
    choices = []
    for name in state.store.available if state.store else []:
        info = state.metadata.get("models", {}).get(name, {})
        choices.append({
            "name": name,
            "label": info.get("label", name),
            "family": info.get("family", ""),
            "test_rmse": info.get("test", {}).get("rmse"),
            "cv_rmse": info.get("cv", {}).get("cv_rmse_mean"),
            "is_best": name == state.metadata.get("best_model"),
        })
    choices.sort(key=lambda c: c["cv_rmse"] if c["cv_rmse"] is not None else 1e18)
    return choices


def _leaderboard(state):
    models = state.metadata.get("models", {})
    rows = []
    for name, m in models.items():
        rows.append({
            "name": name,
            "label": m.get("label", name),
            "family": m.get("family", ""),
            "tuned": m.get("tuned", False),
            "cv_rmse": m.get("cv", {}).get("cv_rmse_mean"),
            "cv_rmse_std": m.get("cv", {}).get("cv_rmse_std"),
            "cv_mae": m.get("cv", {}).get("cv_mae_mean"),
            "cv_r2": m.get("cv", {}).get("cv_r2_mean"),
            "test_rmse": m.get("test", {}).get("rmse"),
            "test_mae": m.get("test", {}).get("mae"),
            "test_r2": m.get("test", {}).get("r2"),
            "test_mape": m.get("test", {}).get("mape"),
            "train_seconds": m.get("train_seconds"),
            "inference_ms": m.get("inference_ms_per_1k"),
            "size_mb": m.get("model_size_mb"),
            "is_best": name == state.metadata.get("best_model"),
        })
    rows.sort(key=lambda r: r["cv_rmse"] if r["cv_rmse"] is not None else 1e18)
    return rows


def _format_metrics(metadata: dict) -> dict:
    """Add display strings for the prediction page."""
    models = metadata.get("models", {})
    best = metadata.get("best_model")
    best_metrics = models.get(best, {}).get("test", {})
    return {
        "best_model": best,
        "best_label": _model_label(_state(), best),
        "best_rmse": best_metrics.get("rmse"),
        "best_mae": best_metrics.get("mae"),
        "best_r2": best_metrics.get("r2"),
    }


def _dataset_charts(state) -> dict:
    charts = getattr(state, "charts", None)
    if charts is None:
        from app.charts import build_dataset_charts

        df = data.load_clean()
        charts = build_dataset_charts(df)
        state.charts = charts
    return charts


def _save_batch_result(results: pd.DataFrame, meta: dict) -> str:
    """Persist a batch result CSV and return its id."""
    config.BATCH_DIR.mkdir(parents=True, exist_ok=True)
    result_id = uuid.uuid4().hex[:12]
    path = config.BATCH_DIR / f"{result_id}.csv"
    results.to_csv(path, index=False)
    meta = {**meta, "id": result_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "file": path.name}
    (config.BATCH_DIR / f"{result_id}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    # keep the directory small: remove oldest result pairs beyond the limit
    files = sorted(config.BATCH_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[MAX_BATCH_STORED:]:
        for suffix in (".csv", ".json"):
            candidate = old.with_suffix(suffix)
            if candidate.exists():
                candidate.unlink()
    return result_id


def _prediction_summary(values: np.ndarray) -> dict:
    return {
        "count": int(len(values)),
        "mean": round(float(np.mean(values)), 2),
        "median": round(float(np.median(values)), 2),
        "min": round(float(np.min(values)), 2),
        "max": round(float(np.max(values)), 2),
        "total": round(float(np.sum(values)), 2),
    }


def _run_batch(pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    preds = inference.predict_records(pipeline, X)
    results = X.copy()
    results["predicted_median_house_value"] = np.round(preds, 2)
    return results, _prediction_summary(preds)


def _preview_html(df: pd.DataFrame, n: int = 15) -> str:
    return df.head(n).to_html(
        classes="table table-sm table-striped table-bordered align-middle mb-0",
        index=False, border=0, na_rep="—", float_format=lambda v: f"{v:,.2f}",
    )


# --------------------------------------------------------------------------- #
# HTML pages
# --------------------------------------------------------------------------- #
@bp.route("/")
@bp.route("/home")
def index():
    state = _state()
    return render_template(
        "index.html",
        state=state,
        summary=state.dataset_summary or {},
        eda=state.eda_report or {},
        leaderboard=_leaderboard(state)[:5] if state.ready else [],
        metrics=_format_metrics(state.metadata) if state.ready else {},
        audit=state.metadata.get("audit", {}) if state.ready else {},
    )


@bp.route("/dataset")
def dataset_page():
    state = _state()
    if not state.ready:
        return render_template("error.html", code=503, title="System not ready",
                               message=_not_ready_response()), 503
    return render_template(
        "dataset.html",
        state=state,
        summary=state.dataset_summary or {},
        audit=state.metadata.get("audit", {}),
        eda=state.eda_report or {},
        charts=_dataset_charts(state),
        metadata=state.metadata,
    )


@bp.route("/predict", methods=["GET", "POST"])
def predict_page():
    state = _state()
    if not state.ready:
        return render_template("error.html", code=503, title="System not ready",
                               message=_not_ready_response()), 503

    model_choices = _model_choices(state)
    available_names = {m["name"] for m in model_choices}
    best = state.metadata.get("best_model")
    context = {
        "state": state,
        "model_choices": model_choices,
        "fields": FORM_FIELDS,
        "ocean_categories": config.OCEAN_CATEGORIES,
        "selected_model": best,
        "form": {},
        "example": state.example_record,
        "errors": [],
        "warnings": [],
        "result": None,
        "explanation": None,
        "explain_error": None,
    }

    if request.method == "POST":
        form = request.form.to_dict()
        model_name = form.pop("model", best)
        context["form"] = form
        context["selected_model"] = model_name
        try:
            if model_name not in available_names:
                raise ValidationError([f"Unknown model '{model_name}'. Choose one of the available models."])
            X, warnings = inference.validate_manual(form)
            pipeline = state.store.get(model_name)
            pred = float(inference.predict_records(pipeline, X)[0])
            context["warnings"] = warnings
            context["result"] = {
                "prediction": pred,
                "prediction_fmt": f"${pred:,.0f}",
                "model": model_name,
                "model_label": _model_label(state, model_name),
                "record": X.iloc[0].to_dict(),
                "rmse": state.metadata["models"][model_name]["test"]["rmse"],
                "mae": state.metadata["models"][model_name]["test"]["mae"],
                "r2": state.metadata["models"][model_name]["test"]["r2"],
            }
            try:
                exp = explain.explain_instance(pipeline, X)
                exp["top"] = exp["contributions"][:8]
                max_abs = max(abs(c["contribution"]) for c in exp["top"]) or 1.0
                for c in exp["top"]:
                    c["pct"] = round(abs(c["contribution"]) / max_abs * 100, 1)
                context["explanation"] = exp
            except Exception as exc:  # noqa: BLE001
                context["explain_error"] = f"Per-prediction explanation could not be computed ({exc})."
        except ValidationError as exc:
            context["errors"] = exc.errors
            context["warnings"] = exc.warnings
        except Exception as exc:  # noqa: BLE001
            context["errors"] = [str(exc)]

    return render_template("predict.html", **context)


@bp.route("/batch", methods=["GET", "POST"])
def batch_page():
    state = _state()
    if not state.ready:
        return render_template("error.html", code=503, title="System not ready",
                               message=_not_ready_response()), 503

    model_choices = _model_choices(state)
    available_names = {m["name"] for m in model_choices}
    context = {
        "state": state,
        "model_choices": model_choices,
        "selected_model": state.metadata.get("best_model"),
        "errors": [],
        "warnings": [],
        "result": None,
        "drift": None,
        "preview_html": None,
        "download_url": None,
        "summary": None,
    }

    if request.method == "POST":
        model_name = request.form.get("model", state.metadata.get("best_model"))
        context["selected_model"] = model_name
        upload = request.files.get("file")
        try:
            if model_name not in available_names:
                raise ValidationError([f"Unknown model '{model_name}'. Choose one of the available models."])
            if upload is None or upload.filename == "":
                raise ValidationError(["Please choose a CSV file to upload."])
            if not upload.filename.lower().endswith(".csv"):
                raise ValidationError(["Only .csv files are supported. Export your data as CSV and try again."])
            raw = upload.read()
            df_in = inference.read_csv_bytes(raw)
            X, warnings = inference.validate_dataframe(df_in)
            pipeline = state.store.get(model_name)
            results, summary = _run_batch(pipeline, X)
            drift = inference.drift_report(X, state.metadata)
            meta = {
                "model": model_name,
                "model_label": _model_label(state, model_name),
                "filename": upload.filename,
                "summary": summary,
                "warnings": warnings,
                "drift": drift,
            }
            result_id = _save_batch_result(results, meta)
            context.update({
                "warnings": warnings,
                "result": results,
                "drift": drift,
                "summary": summary,
                "model_label": meta["model_label"],
                "preview_html": _preview_html(results),
                "download_url": url_for("main.batch_download", result_id=result_id),
                "row_count": len(results),
                "filename": upload.filename,
            })
        except ValidationError as exc:
            context["errors"] = exc.errors
            context["warnings"] = exc.warnings
        except Exception as exc:  # noqa: BLE001
            context["errors"] = [f"Could not process the file: {exc}"]

    return render_template("batch.html", **context)


@bp.route("/batch/download/<result_id>")
def batch_download(result_id: str):
    if not RESULT_ID_RE.match(result_id):
        return render_template("error.html", code=404, title="Not found",
                               message="Invalid result id."), 404
    path = config.BATCH_DIR / f"{result_id}.csv"
    if not path.exists():
        return render_template("error.html", code=404, title="Result expired",
                               message="This batch result is no longer available. Please upload the file again."), 404
    return send_file(path, mimetype="text/csv", as_attachment=True,
                     download_name=f"house_price_predictions_{result_id}.csv")


@bp.route("/models")
def models_page():
    state = _state()
    if not state.ready:
        return render_template("error.html", code=503, title="System not ready",
                               message=_not_ready_response()), 503
    return render_template(
        "models.html",
        state=state,
        leaderboard=_leaderboard(state),
        metadata=state.metadata,
        metrics=_format_metrics(state.metadata),
    )


@bp.route("/experiments")
def experiments_page():
    state = _state()
    figure_map = {
        "E01": ["experiment_e01_missing.png"],
        "E02": ["experiment_e02_outliers.png"],
        "E03": ["experiment_e03_scaling_LinearRegression.png", "experiment_e03_scaling_Ridge.png"],
        "E04": ["experiment_e04_features.png"],
        "E05": ["experiment_e05_pca.png"],
        "E06": [],
        "E07": ["experiment_e07_ensemble.png"],
    }
    return render_template("experiments.html", state=state, experiments=state.experiments or {},
                           figure_map=figure_map)


@bp.route("/about")
def about_page():
    state = _state()
    return render_template("about.html", state=state, metadata=state.metadata)


@bp.route("/media/<path:filename>")
def media(filename: str):
    return send_from_directory(config.FIGURES_DIR, filename)


@bp.route("/sample/<path:filename>")
def sample(filename: str):
    return send_from_directory(config.SAMPLE_DIR, filename, as_attachment=True)


# --------------------------------------------------------------------------- #
# JSON REST API
# --------------------------------------------------------------------------- #
def _api_error(message, status: int = 400, details=None):
    payload = {"error": message}
    if details:
        payload["details"] = details
    return jsonify(payload), status


def _api_not_ready():
    return _api_error(_not_ready_response(), 503)


@bp.route("/api")
def api_index():
    endpoints = [
        {"method": "GET", "path": "/api/health", "description": "Service status, loaded models and versions."},
        {"method": "GET", "path": "/api/models", "description": "Leaderboard of trained models with CV and test metrics."},
        {"method": "GET", "path": "/api/models/<name>", "description": "Full metrics, parameters and timing for one model."},
        {"method": "POST", "path": "/api/predict",
         "description": "Predict one record. JSON body: {model?, features:{longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income, ocean_proximity}}. Flat fields are also accepted."},
        {"method": "POST", "path": "/api/predict/batch",
         "description": "Batch prediction. multipart/form-data with 'file' (CSV) and optional 'model'. Returns summary, warnings, drift report and a download URL."},
        {"method": "GET", "path": "/api/dataset/summary", "description": "Dataset statistics, missingness and audit findings."},
        {"method": "GET", "path": "/api/experiments", "description": "Controlled experiment results E01-E07."},
        {"method": "GET", "path": "/api/shap", "description": "Global SHAP feature effects for the selected model."},
    ]
    return jsonify({"project": "House Price Regression API", "version": "1.0.0", "endpoints": endpoints})


@bp.route("/api/health")
def api_health():
    state = _state()
    return jsonify({
        "status": "ok" if state.ready else "not_ready",
        "ready": bool(state.ready),
        "error": state.error,
        "best_model": state.metadata.get("best_model") if state.ready else None,
        "available_models": state.store.available if state.store else [],
        "environment": state.metadata.get("environment", {}) if state.ready else {},
    }), (200 if state.ready else 503)


@bp.route("/api/models")
def api_models():
    state = _state()
    if not state.ready:
        return _api_not_ready()
    return jsonify({
        "best_model": state.metadata.get("best_model"),
        "selection_metric": state.metadata.get("selection_metric"),
        "count": len(state.metadata.get("models", {})),
        "models": _leaderboard(state),
    })


@bp.route("/api/models/<name>")
def api_model_detail(name: str):
    state = _state()
    if not state.ready:
        return _api_not_ready()
    try:
        return jsonify(state.store.info(name))
    except KeyError as exc:
        return _api_error(str(exc.args[0]), 404)


@bp.route("/api/predict", methods=["POST"])
def api_predict():
    state = _state()
    if not state.ready:
        return _api_not_ready()
    if not request.is_json:
        return _api_error("Content-Type must be application/json.", 415)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return _api_error("Request body must be a JSON object.")

    model_name = body.get("model") or state.metadata.get("best_model")
    features = body.get("features") if isinstance(body.get("features"), dict) else body
    want_explanation = bool(body.get("explain", False))

    if model_name not in state.store.available:
        return _api_error(
            f"Unknown model '{model_name}'. Available models: {', '.join(state.store.available)}."
        )
    try:
        X, warnings = inference.validate_manual(features)
        pipeline = state.store.get(model_name)
        pred = float(inference.predict_records(pipeline, X)[0])
        response = {
            "prediction": round(pred, 2),
            "currency": config.TARGET_UNIT,
            "target": config.TARGET,
            "model": model_name,
            "model_label": _model_label(state, model_name),
            "warnings": warnings,
        }
        if want_explanation:
            try:
                exp = explain.explain_instance(pipeline, X)
                response["explanation"] = {
                    "base_value": round(exp["base_value"], 2),
                    "contributions": [
                        {"feature": c["feature"], "contribution": round(c["contribution"], 2)}
                        for c in exp["contributions"][:8]
                    ],
                    "note": "SHAP values in USD; prediction = base_value + sum of all contributions (top 8 shown).",
                }
            except Exception as exc:  # noqa: BLE001
                response["explanation_error"] = str(exc)
        return jsonify(response)
    except ValidationError as exc:
        return _api_error("Validation failed.", 400, {"messages": exc.errors, "warnings": exc.warnings})
    except Exception as exc:  # noqa: BLE001
        return _api_error(f"Prediction failed: {exc}", 400)


@bp.route("/api/predict/batch", methods=["POST"])
def api_predict_batch():
    state = _state()
    if not state.ready:
        return _api_not_ready()
    upload = request.files.get("file")
    model_name = request.form.get("model") or request.args.get("model") or state.metadata.get("best_model")
    if model_name not in state.store.available:
        return _api_error(
            f"Unknown model '{model_name}'. Available models: {', '.join(state.store.available)}."
        )
    if upload is None or upload.filename == "":
        return _api_error("No file uploaded. Send the CSV as multipart/form-data field 'file'.")
    try:
        df_in = inference.read_csv_bytes(upload.read())
        X, warnings = inference.validate_dataframe(df_in)
        pipeline = state.store.get(model_name)
        results, summary = _run_batch(pipeline, X)
        drift = inference.drift_report(X, state.metadata)
        meta = {"model": model_name, "filename": upload.filename, "summary": summary,
                "warnings": warnings, "drift": drift}
        result_id = _save_batch_result(results, meta)
        return jsonify({
            "model": model_name,
            "rows": summary["count"],
            "summary": summary,
            "warnings": warnings,
            "drift": drift,
            "download_url": url_for("main.batch_download", result_id=result_id),
            "preview": json.loads(results.head(10).to_json(orient="records")),
        })
    except ValidationError as exc:
        return _api_error("Validation failed.", 400, {"messages": exc.errors, "warnings": exc.warnings})
    except Exception as exc:  # noqa: BLE001
        return _api_error(f"Batch prediction failed: {exc}", 400)


@bp.route("/api/dataset/summary")
def api_dataset_summary():
    state = _state()
    if not state.ready:
        return _api_not_ready()
    return jsonify({
        "rows": state.metadata.get("n_rows_raw"),
        "train_rows": state.metadata.get("n_train"),
        "test_rows": state.metadata.get("n_test"),
        "target": state.metadata.get("target"),
        "summary": state.dataset_summary or {},
        "audit": state.metadata.get("audit", {}),
    })


@bp.route("/api/experiments")
def api_experiments():
    state = _state()
    return jsonify(state.experiments or {"error": "Experiments have not been run yet."}), (
        200 if state.experiments else 404
    )


@bp.route("/api/shap")
def api_shap():
    state = _state()
    if state.shap_global:
        return jsonify(state.shap_global)
    return _api_error("Global SHAP explanation has not been generated. Run 'python -m src.explain'.", 404)


@bp.route("/api/eda")
def api_eda():
    state = _state()
    if state.eda_report:
        return jsonify(state.eda_report)
    return _api_error("EDA report has not been generated. Run 'python -m src.eda'.", 404)
