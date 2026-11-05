import numpy as np
import pandas as pd

from rentpred.data import clean
from tests.conftest import make_raw


def _with_bad_rows() -> pd.DataFrame:
    raw = make_raw(n=10, seed=1)
    raw["date"] = "Oct19"
    raw["floor"] = 1.0
    base = raw.iloc[[0]]
    rows = {
        "zero_rent": {"baseRent": 0.0},
        "tiny_flat": {"livingSpace": 5.0},
        "absurd_per_sqm": {"baseRent": 60.0 * base["livingSpace"].iat[0]},
        "no_rooms": {"noRooms": 0.0},
        "floor_99": {"floor": 99.0},
        "repost_newer": {"date": "Feb20"},  # same flat, same rent as row 0, newer scrape
    }
    extra = []
    for i, (_, changes) in enumerate(rows.items()):
        r = base.copy()
        r["scoutId"] = 900_000 + i
        for k, v in changes.items():
            r[k] = v
        extra.append(r)
    return pd.concat([raw, *extra], ignore_index=True)


def test_cleaning_rules_and_log():
    raw = _with_bad_rows()
    listings, log = clean(raw)
    steps = dict(zip(log["step"], log["n_rows"], strict=True))
    assert steps["2_implausible_living_space"] == 1
    assert steps["3_implausible_rent"] == 1
    assert steps["4_implausible_rent_per_sqm"] == 1
    assert steps["5_implausible_rooms"] == 1
    # row 0 and the floor-99 copy are different flats only by floor (99 -> NULL), so only the
    # exact repost of row 0 is a duplicate
    assert steps["6_duplicate_repost"] == 1
    assert steps["7_kept"] == len(listings)
    assert sum(steps.values()) == len(raw)


def test_duplicate_keeps_latest_scrape():
    listings, _ = clean(_with_bad_rows())
    first_id = 100_000  # scoutId of row 0
    assert first_id not in set(listings["listing_id"])
    assert 900_005 in set(listings["listing_id"])  # the Feb20 repost survives


def test_implausible_optional_values_become_null():
    listings, _ = clean(_with_bad_rows())
    row = listings.loc[listings["listing_id"] == 900_004].iloc[0]
    assert np.isnan(row["floor"])


def test_renames_and_mappings(listings):
    assert {"Nordrhein-Westfalen", "Berlin", "Sachsen", "Bayern"} == set(listings["state"])
    assert "NO_INFORMATION" not in set(listings["energy_class"].dropna())
    assert "A+" in set(listings["energy_class"].dropna())
    assert listings.loc[listings["state"] == "Sachsen", "east_germany"].all()
    assert not listings.loc[listings["state"] == "Bayern", "east_germany"].any()
    np.testing.assert_allclose(
        listings["rent_per_sqm"], listings["base_rent"] / listings["living_space"]
    )
