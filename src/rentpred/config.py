"""Paths, feature lists and constants shared by every step of the pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_CSV = ROOT / "data" / "raw" / "immo_data.csv"
LISTINGS = ROOT / "data" / "processed" / "listings.parquet"
CLEAN_SQL = ROOT / "sql" / "clean.sql"

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
MODEL_TEXT = MODELS / "rent_model_text.joblib"  # used when the listing text is known
MODEL_TABULAR = MODELS / "rent_model_tabular.joblib"  # used when it is not

SEED = 42

# The newest scrape is held out as the test set: train on the past, predict the future.
TEST_SCRAPE = "Feb20"

# The model predicts log(EUR per m2); rents are recovered as exp(prediction) * living_space.
TARGET = "rent_per_sqm"

NUMERIC = [
    "living_space",
    "rooms",
    "year_built",
    "floor",
    "building_floors",
    "last_refurbished",
    "energy_kwh_sqm",
    "parking_spaces",
]
BOOLEAN = ["newly_built", "balcony", "fitted_kitchen", "cellar", "lift", "garden"]
DERIVED = [
    "log_living_space",
    "sqm_per_room",
    "is_top_floor",
    "is_ground_floor",
    "months_since_start",
]

# Rents drift upwards over time. The model sees when an ad was scraped; new predictions (the app)
# are made as of the latest scrape.
FIRST_SCRAPE = (2018, 9)
LATEST_SCRAPE = (2020, 2)

# Few levels: one-hot (linear model) or native categorical splits (LightGBM).
LOW_CARD = [
    "state",
    "condition",
    "interior_quality",
    "flat_type",
    "heating_type",
    "energy_class",
    "pets_allowed",
]
# Hundreds to thousands of levels: cross-fitted target encoding.
HIGH_CARD = ["city", "district_key", "postcode"]

TEXT_COLUMNS = ["description", "facilities"]

EAST_STATES = ["Brandenburg", "Mecklenburg-Vorpommern", "Sachsen", "Sachsen-Anhalt", "Thüringen"]
