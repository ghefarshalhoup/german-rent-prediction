import numpy as np
import pandas as pd

from rentpred import config
from rentpred.features import TextRidge, clean_text, prepare


def test_clean_text_removes_prices_and_numbers():
    text = pd.Series(["Kaltmiete 1.200,50 € inkl. 2 Zimmer, EUR 300 Nebenkosten (Euro)", None])
    out = clean_text(text)
    assert not out.str.contains(r"\d").any()
    assert not out.str.contains("€").any()
    assert not out.str.contains(r"\beur(?:o)?\b", regex=True).any()
    assert out.iat[0].startswith("kaltmiete")
    assert out.iat[1] == ""


def test_prepare_derived_columns(listings):
    df = prepare(listings)
    for col in (
        config.NUMERIC + config.BOOLEAN + config.DERIVED + config.LOW_CARD + config.HIGH_CARD
    ):
        assert col in df, col
    unknown = df["floor"].isna()
    assert df.loc[unknown, "is_top_floor"].isna().all()
    assert set(df["months_since_start"].unique()) <= {0.0, 8.0, 13.0, 17.0}
    assert not df[config.LOW_CARD].isna().any().any()


def test_prepare_without_scrape_date_uses_latest(listings):
    df = prepare(listings.drop(columns=["scraped_at"]).head(3))
    y0, m0 = config.FIRST_SCRAPE
    y1, m1 = config.LATEST_SCRAPE
    assert (df["months_since_start"] == (y1 - y0) * 12 + m1 - m0).all()


def test_text_ridge_is_out_of_fold(listings):
    df = prepare(listings)
    y = np.log(df["rent_per_sqm"]).to_numpy()
    tr = TextRidge(n_splits=3)
    oof = tr.fit_transform(df[["text", "flat_key"]], y).ravel()
    in_sample = tr.transform(df[["text", "flat_key"]]).ravel()
    assert oof.shape == in_sample.shape == y.shape
    assert not np.allclose(oof, in_sample)
    assert tr.get_feature_names_out().tolist() == ["text_score"]
