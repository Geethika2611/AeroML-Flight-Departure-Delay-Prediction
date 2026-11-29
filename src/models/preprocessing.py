"""Preprocessing pipelines - always fitted inside a training fold.

Three variants, chosen per model family:

* ``ohe``      median imputation (+ missing indicators) for numeric columns,
               most-frequent imputation + one-hot encoding (rare levels pooled into an
               "infrequent" bucket, unseen levels -> infrequent) for categoricals.
               Used by sklearn trees/ensembles that cannot consume NaN/categories.
* ``ohe_scaled`` as ``ohe`` + standardisation; for linear models and PCA (PCA is
               variance-based, so unscaled features would dominate by unit).
* ``native``   numeric columns untouched (NaN handled natively), categoricals mapped
               to pandas ``category`` with the category set learned on the training
               fold only (unseen -> NaN). Used by XGBoost, LightGBM and CatBoost.

Because all three are sklearn transformers inside a :class:`~sklearn.pipeline.Pipeline`,
``fit`` only ever sees training rows; validation/test rows are only ``transform``-ed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.engineering import CATEGORICAL


class CategoryAligner(BaseEstimator, TransformerMixin):
    """Cast categorical columns to a ``category`` dtype whose levels come from the training fold."""

    def __init__(self, cat_cols: list[str] | None = None, min_count: int = 1, as_string: bool = False):
        self.cat_cols = cat_cols
        self.min_count = min_count
        self.as_string = as_string

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.cat_cols if self.cat_cols is not None else CATEGORICAL
        self.cat_cols_ = [c for c in cols if c in X.columns]
        self.levels_ = {}
        for c in self.cat_cols_:
            vc = X[c].astype(str).value_counts()
            self.levels_[c] = sorted(vc[vc >= self.min_count].index.tolist())
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_cols_:
            s = X[c].astype(str)
            if self.as_string:      # CatBoost wants strings; unseen levels kept as "__UNSEEN__"
                X[c] = s.where(s.isin(self.levels_[c]), "__UNSEEN__").astype(object)
            else:
                X[c] = pd.Categorical(s, categories=self.levels_[c])
        num = [c for c in X.columns if c not in self.cat_cols_]
        X[num] = X[num].astype("float32")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def make_preprocessor(kind: str, columns: list[str]):
    """Return an unfitted preprocessing transformer of the requested kind."""
    cats = [c for c in columns if c in CATEGORICAL]
    nums = [c for c in columns if c not in CATEGORICAL]
    if kind == "native":
        return CategoryAligner(min_count=20)
    if kind == "catboost":
        return CategoryAligner(min_count=20, as_string=True)
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if kind == "ohe_scaled":
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500,
                                 sparse_output=False, dtype=np.float32)),
    ])
    if kind not in ("ohe", "ohe_scaled"):
        raise ValueError(kind)
    return ColumnTransformer([("num", Pipeline(num_steps), nums), ("cat", cat_pipe, cats)],
                             remainder="drop", verbose_feature_names_out=False)
