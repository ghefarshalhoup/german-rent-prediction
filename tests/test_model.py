import numpy as np
import pytest

from rentpred import evaluate
from rentpred.features import prepare
from rentpred.model import POINT_PARAMS, QUANTILE_PARAMS, RentModel, fit_rent_model
from rentpred.train import city_median_baseline, inner_split, temporal_split

FAST = {
    "point_params": {**POINT_PARAMS, "n_estimators": 150, "n_jobs": 2},
    "quantile_params": {**QUANTILE_PARAMS, "n_estimators": 100, "n_jobs": 2},
}


@pytest.fixture(scope="module")
def splits(listings):
    df = prepare(listings)
    train, test, unseen = temporal_split(df)
    return df, train, test, unseen


@pytest.fixture(scope="module", params=[False, True], ids=["tabular", "text"])
def fitted(request, splits):
    _, train, _, _ = splits
    return fit_rent_model(*inner_split(train), text=request.param, **FAST)


def test_temporal_split_has_no_shared_flats(splits):
    _, train, test, unseen = splits
    assert set(test["scrape_label"]) == {"Feb20"}
    assert "Feb20" not in set(train["scrape_label"])
    assert not set(unseen["flat_key"]) & set(train["flat_key"])


def test_inner_split_is_grouped_and_calibrates_on_latest(splits):
    _, train, _, _ = splits
    fit_df, es_df, cal_df = inner_split(train)
    assert len(fit_df) + len(es_df) + len(cal_df) == len(train)
    assert not set(fit_df["flat_key"]) & set(cal_df["flat_key"])
    assert not set(fit_df["flat_key"]) & set(es_df["flat_key"])
    assert set(cal_df["scrape_label"]) == {"Oct19"}


def test_predictions_and_intervals(fitted, splits):
    _, _, _, unseen = splits
    pred = fitted.predict(unseen, prepared=True)
    assert (pred["rent"] > 0).all()
    assert (pred["rent_low"] <= pred["rent"]).all()
    assert (pred["rent"] <= pred["rent_high"]).all()
    cov = evaluate.coverage(unseen["base_rent"], pred["rent_low"], pred["rent_high"])
    assert 65 <= cov <= 95, cov


def test_model_beats_city_median(fitted, splits):
    _, train, _, unseen = splits
    model_mae = evaluate.metrics(unseen["base_rent"], fitted.predict(unseen, prepared=True)["rent"])
    base_mae = evaluate.metrics(unseen["base_rent"], city_median_baseline(train, unseen))
    assert model_mae["mae_eur"] < base_mae["mae_eur"]


def test_save_load_roundtrip(fitted, splits, tmp_path):
    _, _, _, unseen = splits
    path = fitted.save(tmp_path / "model.joblib")
    loaded = RentModel.load(path)
    np.testing.assert_allclose(
        loaded.predict(unseen.head(50), prepared=True)["rent"],
        fitted.predict(unseen.head(50), prepared=True)["rent"],
    )


def test_predict_from_raw_listing_columns(fitted, listings):
    """The app passes un-prepared rows without scrape dates."""
    raw_rows = listings.drop(columns=["scraped_at", "flat_key"]).head(3)
    pred = fitted.predict(raw_rows)
    assert len(pred) == 3 and pred["rent"].notna().all()
