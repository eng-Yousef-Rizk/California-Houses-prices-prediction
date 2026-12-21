"""Central configuration for the House Price Regression project.

Every path is derived from this file's location so the project can be cloned
and executed from any working directory.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
DATA_DIR = BASE_DIR / "data"
RAW_DATA_FILE = DATA_DIR / "housing.csv"

# --------------------------------------------------------------------------- #
# Generated artefacts (models, figures, metrics, batch results)
# --------------------------------------------------------------------------- #
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
BATCH_DIR = ARTIFACTS_DIR / "batch"
REPORTS_DIR = BASE_DIR / "reports"
SAMPLE_DIR = BASE_DIR / "sample_inputs"

METADATA_FILE = ARTIFACTS_DIR / "metadata.json"
EDA_REPORT_FILE = REPORTS_DIR / "eda_report.json"
EXPERIMENTS_FILE = REPORTS_DIR / "experiments.json"
EXPERIMENTS_SUMMARY_FILE = REPORTS_DIR / "experiments_summary.md"

# --------------------------------------------------------------------------- #
# Problem definition
# --------------------------------------------------------------------------- #
TARGET = "median_house_value"
TARGET_UNIT = "USD"

NUMERIC_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

CATEGORICAL_FEATURES = ["ocean_proximity"]

ENGINEERED_FEATURES = [
    "rooms_per_household",
    "bedrooms_per_rooms",
    "population_per_household",
]

# Raw columns accepted from a user (engineered ones are derived automatically)
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Plausible ranges used by the input validator. They are wide on purpose:
# the goal is to catch typos, not to reject valid extreme districts.
VALID_RANGES = {
    "longitude": (-125.0, -113.0),
    "latitude": (32.0, 43.0),
    "housing_median_age": (1.0, 60.0),
    "total_rooms": (1.0, 100_000.0),
    "total_bedrooms": (1.0, 20_000.0),
    "population": (1.0, 100_000.0),
    "households": (1.0, 20_000.0),
    "median_income": (0.0, 20.0),
}

# The dataset uses "<1H OCEAN"; users often type "1H OCEAN".
OCEAN_CATEGORIES = ["1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

# --------------------------------------------------------------------------- #
# Reproducibility / evaluation protocol
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.15
CV_FOLDS = 5

# The value cap present in the original dataset (a documented limitation).
TARGET_CAP = 500_001.0
