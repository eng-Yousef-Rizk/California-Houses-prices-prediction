"""Shared pytest fixtures."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


@pytest.fixture(scope="session")
def app():
    from app import create_app

    application = create_app({"TESTING": True})
    assert application.extensions["state"].ready, "Run `python -m src.train` first to create artifacts."
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def metadata():
    return json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def sample_rows():
    """A few valid records taken from the raw dataset."""
    import pandas as pd

    df = pd.read_csv(config.RAW_DATA_FILE).head(8)
    cols = list(config.RAW_FEATURES)
    return df[cols].to_dict(orient="records")


@pytest.fixture()
def valid_payload():
    return {
        "longitude": -122.25,
        "latitude": 37.85,
        "housing_median_age": 29,
        "total_rooms": 2127,
        "total_bedrooms": 435,
        "population": 1166,
        "households": 409,
        "median_income": 3.53,
        "ocean_proximity": "NEAR BAY",
    }


@pytest.fixture()
def csv_bytes(sample_rows):
    import pandas as pd

    buffer = io.StringIO()
    pd.DataFrame(sample_rows).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")
