"""The deployable model: point prediction plus a conformalised 80% prediction interval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from rentpred import config
from rentpred.features import prepare, tree_preprocessor

POINT_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=127,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_estimators=5000,
    random_state=config.SEED,
    n_jobs=-1,
    verbose=-1,
)
QUANTILE_PARAMS = {**POINT_PARAMS, "objective": "quantile", "num_leaves": 63, "n_estimators": 3000}


@dataclass
class RentModel:
    preprocessor: ColumnTransformer
    point: lgb.LGBMRegressor
    lower: lgb.LGBMRegressor
    upper: lgb.LGBMRegressor
    conformal_offset: float
    coverage_target: float
    uses_text: bool
    info: dict = field(default_factory=dict)

    def features(self, df: pd.DataFrame, prepared: bool = False) -> pd.DataFrame:
        return self.preprocessor.transform(df if prepared else prepare(df))

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        """log(EUR/m2) from already transformed features."""
        return self.point.predict(X)

    def predict(self, df: pd.DataFrame, prepared: bool = False) -> pd.DataFrame:
        """Monthly base rent (Kaltmiete) with its prediction interval, in EUR."""
        X = self.features(df, prepared=prepared)
        space = df["living_space"].to_numpy(dtype=float)
        mid = np.exp(self.point.predict(X))
        lo = np.exp(self.lower.predict(X) - self.conformal_offset)
        hi = np.exp(self.upper.predict(X) + self.conformal_offset)
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)  # keep the point inside its interval
        return pd.DataFrame(
            {
                "rent": mid * space,
                "rent_low": lo * space,
                "rent_high": hi * space,
                "rent_per_sqm": mid,
            },
            index=df.index,
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: Path) -> RentModel:
        return joblib.load(path)


def _fit_lgbm(params, X, y, X_val, y_val, alpha=None):
    params = dict(params)
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X,
        y,
        eval_X=(X_val,),
        eval_y=(y_val,),
        categorical_feature=config.LOW_CARD,
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    return model


def fit_rent_model(
    fit_df: pd.DataFrame,
    es_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    text: bool,
    coverage: float = 0.8,
    point_params: dict | None = None,
    quantile_params: dict | None = None,
) -> RentModel:
    """Train on `fit_df`, early-stop on `es_df`, calibrate the interval on `cal_df`.

    All three frames must already be `prepare`d. The interval is conformalised quantile
    regression (Romano et al., 2019): quantile models give a raw band, and the calibration
    set tells us how much to widen it to reach the target coverage on unseen flats.
    """
    point_params = point_params or POINT_PARAMS
    quantile_params = quantile_params or QUANTILE_PARAMS
    y = np.log(fit_df[config.TARGET]).to_numpy()
    y_es = np.log(es_df[config.TARGET]).to_numpy()
    y_cal = np.log(cal_df[config.TARGET]).to_numpy()

    pre = tree_preprocessor(text=text)
    X = pre.fit_transform(fit_df, y)
    X_es = pre.transform(es_df)
    X_cal = pre.transform(cal_df)

    point = _fit_lgbm(point_params, X, y, X_es, y_es)
    tail = (1 - coverage) / 2
    lower = _fit_lgbm(quantile_params, X, y, X_es, y_es, alpha=tail)
    upper = _fit_lgbm(quantile_params, X, y, X_es, y_es, alpha=1 - tail)

    scores = np.maximum(lower.predict(X_cal) - y_cal, y_cal - upper.predict(X_cal))
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    offset = float(np.quantile(scores, level, method="higher"))

    return RentModel(
        preprocessor=pre,
        point=point,
        lower=lower,
        upper=upper,
        conformal_offset=offset,
        coverage_target=coverage,
        uses_text=text,
        info={
            "n_fit": len(fit_df),
            "n_early_stop": len(es_df),
            "n_calibration": n,
            "best_iteration": int(point.best_iteration_ or point.n_estimators),
            "feature_names": list(X.columns),
        },
    )
