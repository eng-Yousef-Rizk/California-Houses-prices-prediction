"""Feature engineering and the reproducible preprocessing pipeline.

Everything learned from data (imputation values, scaler statistics, encoder
categories, PCA loadings) lives inside a scikit-learn ``Pipeline`` so that it
is fitted **only** on training data and can be pickled and reloaded at
inference time together with the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

import config
from src.data import normalize_ocean


class DataFrameNormalizer(BaseEstimator, TransformerMixin):
    """Clean raw records exactly like the training data.

    * coerces numerical columns to float (bad strings become ``NaN``)
    * normalises categorical labels (``"<1H OCEAN"`` -> ``"1H OCEAN"``)
    * keeps only the known feature columns, in a fixed order, so that reordered
      or extra input columns are handled consistently
    """

    def __init__(self, columns=None):
        self.columns = columns

    def _cols(self):
        return list(self.columns) if self.columns is not None else list(config.RAW_FEATURES)

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self._cols())
        out = pd.DataFrame(index=X.index)
        for col in self._cols():
            if col not in X.columns:
                out[col] = np.nan
            elif col in config.CATEGORICAL_FEATURES:
                out[col] = X[col].map(normalize_ocean)
            else:
                out[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self._cols())


class DistrictFeatureAdder(BaseEstimator, TransformerMixin):
    """Add three domain ratio features describing district housing stock.

    * ``rooms_per_household``       = total_rooms / households
    * ``bedrooms_per_rooms``        = total_bedrooms / total_rooms
    * ``population_per_household``  = population / households

    Divisions by zero become ``NaN`` and are handled by the learned imputer.
    """

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        out = X.copy()
        households = out["households"].replace(0, np.nan)
        total_rooms = out["total_rooms"].replace(0, np.nan)
        out["rooms_per_household"] = out["total_rooms"] / households
        out["bedrooms_per_rooms"] = out["total_bedrooms"] / total_rooms
        out["population_per_household"] = out["population"] / households
        return out.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(config.RAW_FEATURES)
        return np.array(base + [f for f in config.ENGINEERED_FEATURES if f not in base])


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Select a fixed list of columns (used to emulate feature selection)."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        return X[self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Winsorise numerical columns with a fitted IQR or Z-score rule.

    Used only by the outlier experiment (E02); the production pipeline keeps
    valid extreme districts untouched.
    """

    def __init__(self, method: str = "iqr", factor: float = 1.5, z_threshold: float = 3.0,
                 columns=None):
        self.method = method
        self.factor = factor
        self.z_threshold = z_threshold
        self.columns = columns

    def fit(self, X, y=None):
        cols = self.columns or [c for c in config.NUMERIC_FEATURES if c in X.columns]
        self.columns_ = list(cols)
        self.lower_, self.upper_ = {}, {}
        for col in self.columns_:
            series = pd.to_numeric(X[col], errors="coerce")
            if self.method == "zscore":
                mean, std = float(series.mean()), float(series.std())
                self.lower_[col] = mean - self.z_threshold * std
                self.upper_[col] = mean + self.z_threshold * std
            else:
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = float(q3 - q1)
                self.lower_[col] = float(q1 - self.factor * iqr)
                self.upper_[col] = float(q3 + self.factor * iqr)
        return self

    def transform(self, X):
        out = X.copy()
        for col in self.columns_:
            out[col] = out[col].clip(lower=self.lower_[col], upper=self.upper_[col])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features) if input_features is not None else self.columns_)


def build_feature_adder(use_features: bool = True, feature_subset: list[str] | None = None) -> Pipeline:
    """Normalisation -> optional ratio features -> optional column selection."""
    steps = [("normalise", DataFrameNormalizer())]
    if use_features:
        steps.append(("engineer", DistrictFeatureAdder()))
    if feature_subset is not None:
        steps.append(("select", ColumnSelector(feature_subset)))
    return Pipeline(steps)


def build_preprocessor(
    scaler: str | None = "standard",
    missing_strategy: str = "median",
    use_features: bool = True,
    feature_subset: list[str] | None = None,
    use_pca=None,
) -> Pipeline:
    """Build the learned preprocessing pipeline.

    Parameters
    ----------
    scaler:
        ``"standard"`` (StandardScaler), ``"minmax"`` (MinMaxScaler) or
        ``None``. Tree models do not need scaling, linear models do.
    missing_strategy:
        Numerical imputation: ``"median"``, ``"mean"``, ``"constant"`` (fill 0)
        or ``"keep"`` (no imputation - lets XGBoost handle NaN natively).
    use_features:
        Whether the engineered ratio features are part of the input columns.
    feature_subset:
        Restrict to these columns (feature-selection experiment E04).
    use_pca:
        If an int is given, reduce to that many components after scaling; if a
        float in (0, 1) is given, keep that fraction of variance.
    """
    numeric = list(config.NUMERIC_FEATURES)
    if use_features:
        numeric += list(config.ENGINEERED_FEATURES)
    categorical = list(config.CATEGORICAL_FEATURES)

    if feature_subset is not None:
        chosen = set(feature_subset)
        numeric = [c for c in numeric if c in chosen]
        categorical = [c for c in categorical if c in chosen]

    num_steps = []
    if missing_strategy in ("median", "mean"):
        num_steps.append(("imputer", SimpleImputer(strategy=missing_strategy)))
    elif missing_strategy == "constant":
        num_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0.0)))
    elif missing_strategy != "keep":
        raise ValueError(f"Unknown missing_strategy '{missing_strategy}'")
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        num_steps.append(("scaler", MinMaxScaler()))
    elif scaler is not None:
        raise ValueError(f"Unknown scaler '{scaler}'")

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps) if num_steps else "passthrough", numeric))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))

    columns = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    steps = [("columns", columns)]
    if use_pca is not None:
        steps.append(("pca", PCA(n_components=use_pca, random_state=config.RANDOM_STATE)))
    return Pipeline(steps)


def feature_names(pipeline) -> list[str]:
    """Return the output feature names of a fitted end-to-end pipeline."""
    for step in ("preprocess", "model"):
        if step in pipeline.named_steps and hasattr(pipeline.named_steps[step], "feature_names_in_"):
            break
    pre = pipeline.named_steps.get("preprocess")
    if pre is None:
        return []
    try:
        raw = list(pre.get_feature_names_out())
    except Exception:
        return []
    names = []
    for name in raw:
        clean = str(name)
        while "__" in clean:
            clean = clean.split("__", 1)[1]
        names.append(clean)
    return names
