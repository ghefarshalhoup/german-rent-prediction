# Data

The raw data is **not included** in this repository. Its Kaggle licence is "Data files © Original Authors",
so it may be used but not redistributed.

1. Download [Apartment rental offers in Germany](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany)
   (free Kaggle account needed, ~97 MB zip).
2. Unzip `immo_data.csv` into `data/raw/`.
3. Run `uv run python -m rentpred.data`, which writes `data/processed/listings.parquet`.

| | |
|---|---|
| Source | ImmoScout24, scraped by Kaggle user *corrieaar* |
| Scrapes | Sep 2018, May 2019, Oct 2019, Feb 2020 |
| Rows | 268,850 listings, 49 columns (253,832 after cleaning) |
| Target | `baseRent`: monthly base rent (*Kaltmiete*) in EUR |

Tests and CI use a generated stand-in with the same columns (`tests/conftest.py`).
