"""Feature engineering shared by training, evaluation and the Streamlit app."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

from rentpred import config

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CURRENCY = re.compile(r"€|\beur(?:o)?\b", re.IGNORECASE)
_SPACE = re.compile(r"\s+")


def clean_text(text: pd.Series) -> pd.Series:
    """Lower-case and strip every number and currency token.

    2.3% of ads contain their own rent as a number and 38% mention prices, so without this the
    text model could read the target straight off the ad.
    """
    text = text.fillna("").astype(str).str.lower()
    text = text.str.replace(_NUMBER, " ", regex=True).str.replace(_CURRENCY, " ", regex=True)
    return text.str.replace(_SPACE, " ", regex=True).str.strip()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns and normalise types. Works on the cleaned listings or app input."""
    out = df.copy()
    out["district_key"] = (
        out["city"].astype(str) + " | " + out["district"].fillna("unknown").astype(str)
    )
    out["postcode"] = out["postcode"].astype(str)
    out["log_living_space"] = np.log(out["living_space"])
    out["sqm_per_room"] = out["living_space"] / out["rooms"]
    for col in config.NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    floor, floors = out["floor"], out["building_floors"]
    top = (floor >= floors).astype(float)
    out["is_top_floor"] = top.where(floor.notna() & floors.notna())
    out["is_ground_floor"] = (floor <= 0).astype(float).where(floor.notna())
    y0, m0 = config.FIRST_SCRAPE
    if "scraped_at" in out:
        when = pd.to_datetime(out["scraped_at"])
        out["months_since_start"] = ((when.dt.year - y0) * 12 + when.dt.month - m0).astype(float)
    else:
        y1, m1 = config.LATEST_SCRAPE
        out["months_since_start"] = float((y1 - y0) * 12 + m1 - m0)
    for col in config.BOOLEAN:
        out[col] = out[col].astype(float)
    for col in config.LOW_CARD:
        out[col] = out[col].astype(object).where(out[col].notna(), "missing").astype(str)
    description = out.get("description", pd.Series("", index=out.index))
    facilities = out.get("facilities", pd.Series("", index=out.index))
    out["text"] = clean_text(description.fillna("") + " " + facilities.fillna(""))
    if "flat_key" not in out:
        out["flat_key"] = np.arange(len(out)).astype(str)
    return out


class TextRidge(TransformerMixin, BaseEstimator):
    """One stacked feature: a ridge prediction of log(EUR/m2) from the listing text.

    On training data the feature is computed out-of-fold, grouped by flat, so the tree model
    never sees a text score that was fitted on the same row (or the same flat re-listed).
    Hashing keeps the saved model small: no vocabulary to store.
    """

    def __init__(self, alpha: float = 3.0, n_splits: int = 5, n_features: int = 2**20):
        self.alpha = alpha
        self.n_splits = n_splits
        self.n_features = n_features

    def _vectorize(self, text, fit: bool = False):
        counts = HashingVectorizer(
            ngram_range=(1, 2),
            n_features=self.n_features,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        ).transform(text)
        if fit:
            self.tfidf_ = TfidfTransformer(sublinear_tf=True).fit(counts)
        return self.tfidf_.transform(counts)

    def fit_transform(self, X, y=None, **_):
        y = np.asarray(y, dtype=float)
        M = self._vectorize(X["text"], fit=True)
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(self.n_splits).split(M, y, X["flat_key"]):
            oof[va] = Ridge(alpha=self.alpha).fit(M[tr], y[tr]).predict(M[va])
        self.ridge_ = Ridge(alpha=self.alpha).fit(M, y)
        return oof.reshape(-1, 1)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        return self.ridge_.predict(self._vectorize(X["text"])).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["text_score"])


def _target_encoder() -> TargetEncoder:
    """Cross-fitted: each training row is encoded with means from the other folds."""
    cv = KFold(n_splits=5, shuffle=True, random_state=config.SEED)
    return TargetEncoder(target_type="continuous", cv=cv)


def tree_preprocessor(text: bool) -> ColumnTransformer:
    """Inputs for LightGBM: target-encoded locations, ordinal categories, raw numbers (NaN kept)."""
    transformers = [
        ("te", _target_encoder(), config.HIGH_CARD),
        (
            "cat",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=float),
            config.LOW_CARD,
        ),
        ("num", "passthrough", config.NUMERIC + config.BOOLEAN + config.DERIVED),
    ]
    if text:
        transformers.append(("txt", TextRidge(), ["text", "flat_key"]))
    return ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(
        transform="pandas"
    )


def linear_preprocessor() -> ColumnTransformer:
    """Inputs for ridge regression: one-hot categories, splines for size and age, scaled numbers."""
    spline_cols = ["log_living_space", "year_built"]
    other_numeric = [
        c for c in config.NUMERIC + config.DERIVED if c not in spline_cols + ["living_space"]
    ]
    return ColumnTransformer(
        [
            ("te", _target_encoder(), config.HIGH_CARD),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False
                ),
                config.LOW_CARD,
            ),
            (
                "spline",
                make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=8)),
                spline_cols,
            ),
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                other_numeric,
            ),
            ("bool", "passthrough", config.BOOLEAN),
        ]
    )
