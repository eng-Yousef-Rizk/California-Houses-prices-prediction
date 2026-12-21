"""Flask application factory for the House Price Regression web app."""
from __future__ import annotations

import logging

from flask import Flask

import config
from src.registry import ModelStore, load_metadata


class AppState:
    """Holds the loaded metadata, model cache and derived UI data."""

    def __init__(self):
        self.ready = False
        self.error: str | None = None
        self.metadata: dict = {}
        self.store: ModelStore | None = None
        self.dataset_summary: dict | None = None
        self.example_record: dict = {}
        self.eda_report: dict = {}
        self.experiments: dict = {}
        self.shap_global: dict = {}
        self.figures: list[str] = []

        try:
            self.metadata = load_metadata()
            self.store = ModelStore(self.metadata)
            self.ready = True
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            logging.getLogger(__name__).warning("Application started without trained artifacts: %s", exc)
            return

        import json

        from src import data

        try:
            df = data.load_clean()
            self.dataset_summary = data.dataset_summary(df)
            example = df[config.NUMERIC_FEATURES].median().round(2).to_dict()
            example["ocean_proximity"] = str(df["ocean_proximity"].mode().iloc[0])
            self.example_record = example
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("Could not load dataset summary: %s", exc)

        for attr, path in (
            ("eda_report", config.EDA_REPORT_FILE),
            ("experiments", config.EXPERIMENTS_FILE),
            ("shap_global", config.ARTIFACTS_DIR / "shap_global.json"),
        ):
            try:
                if path.exists():
                    setattr(self, attr, json.loads(path.read_text(encoding="utf-8")))
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).warning("Could not read %s: %s", path, exc)

        if config.FIGURES_DIR.exists():
            self.figures = sorted(
                p.name for p in config.FIGURES_DIR.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".html"}
            )

    def add_figure(self, name: str) -> None:
        if self.ready and name not in self.figures:
            self.figures.append(name)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_mapping(
        SECRET_KEY="house-price-regression-dev-key",
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16 MB upload limit
        JSON_SORT_KEYS=False,
    )
    if test_config:
        app.config.update(test_config)

    app.config["PROJECT_CONFIG"] = config
    app.extensions["state"] = AppState()

    from app.routes import bp

    app.register_blueprint(bp)

    # ---------------------------------------------------------------- errors
    from flask import jsonify, render_template, request
    from werkzeug.exceptions import HTTPException

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found", "path": request.path}), 404
        return render_template("error.html", code=404, title="Page not found",
                               message="The page you requested does not exist."), 404

    @app.errorhandler(413)
    def too_large(error):
        message = f"Uploaded file is too large. The maximum allowed size is {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB."
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        return render_template("error.html", code=413, title="File too large", message=message), 413

    @app.errorhandler(500)
    def server_error(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error"}), 500
        return render_template("error.html", code=500, title="Server error",
                               message="Something went wrong while processing the request."), 500

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": error.description}), error.code
        return render_template("error.html", code=error.code, title=error.name,
                               message=error.description), error.code

    return app
