"""Persistence helpers: metadata and trained pipeline registry."""
from __future__ import annotations

import json
import threading

import joblib

import config


def load_metadata() -> dict:
    """Read ``artifacts/metadata.json`` (raises a helpful error if missing)."""
    if not config.METADATA_FILE.exists():
        raise FileNotFoundError(
            "Trained artifacts are missing. Run 'python -m src.train' first to create artifacts/metadata.json."
        )
    return json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))


def model_path(name: str):
    return config.MODELS_DIR / f"{name}.joblib"


def load_model(name: str | None = None):
    """Load a saved end-to-end pipeline (preprocessing + estimator)."""
    if name is None:
        name = load_metadata().get("best_model", "xgboost")
    path = model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Model '{name}' was not found at {path}. Run 'python -m src.train'.")
    return name, joblib.load(path)


def models_on_disk() -> list[str]:
    if not config.MODELS_DIR.exists():
        return []
    return sorted(p.stem for p in config.MODELS_DIR.glob("*.joblib"))


class ModelStore:
    """Thread-safe cache that loads saved pipelines on demand (no retraining)."""

    def __init__(self, metadata: dict | None = None):
        self.metadata = metadata if metadata is not None else load_metadata()
        self._cache: dict[str, object] = {}
        self._lock = threading.Lock()
        # Warm the default model so the first prediction is fast.
        default = self.metadata.get("best_model", "xgboost")
        if model_path(default).exists():
            self.get(default)

    @property
    def available(self) -> list[str]:
        known = set(self.metadata.get("models", {}).keys())
        return [n for n in models_on_disk() if n in known] or models_on_disk()

    def get(self, name: str | None):
        if name is None:
            name = self.metadata.get("best_model", "xgboost")
        if name not in self.available:
            raise KeyError(
                f"Unknown model '{name}'. Available models: {', '.join(self.available) or 'none'}."
            )
        with self._lock:
            if name not in self._cache:
                self._cache[name] = joblib.load(model_path(name))
            return self._cache[name]

    def info(self, name: str | None = None) -> dict:
        if name is None:
            name = self.metadata.get("best_model")
        models = self.metadata.get("models", {})
        if name not in models:
            raise KeyError(f"Unknown model '{name}'.")
        return {"name": name, **models[name]}
