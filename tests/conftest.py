"""Synthetic stand-in for immo_data.csv.

The real dataset cannot be redistributed, so tests and CI run on a generated frame with the
same columns and *known* effects (e.g. a balcony adds 5% rent per m2), which lets the tests
check that the statistics recover the truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

CITIES = {
    "Berlin": ("Berlin", 11.0, ["10115", "10245", "12043", "13353"]),
    "Leipzig": ("Sachsen", 6.0, ["04103", "04177", "04277"]),
    "München": ("Bayern", 17.0, ["80331", "80469", "81369"]),
    "Köln": ("Nordrhein_Westfalen", 10.0, ["50667", "50823", "51063"]),
}
TREND = {"Sep18": 0.0, "May19": 0.013, "Oct19": 0.027, "Feb20": 0.039}
TRUE_EFFECTS = {"balcony": 0.05, "hasKitchen": 0.06, "lift": 0.04}


def make_raw(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    city = rng.choice(list(CITIES), n)
    state = np.array([CITIES[c][0] for c in city])
    plz = np.array([rng.choice(CITIES[c][2]) for c in city])
    levels = sorted(set(plz))
    plz_effect = dict(zip(levels, rng.normal(0, 0.06, len(levels)), strict=True))
    space = rng.uniform(25, 140, n).round(1)
    rooms = np.clip(np.round(space / 25 * 2) / 2, 1, 6)
    flags = {
        k: rng.random(n) < p for k, p in [("balcony", 0.6), ("hasKitchen", 0.4), ("lift", 0.3)]
    }
    date = rng.choice(list(TREND), n)
    log_sqm = (
        np.log([CITIES[c][1] for c in city])
        + np.array([plz_effect[p] for p in plz])
        + sum(TRUE_EFFECTS[k] * flags[k] for k in TRUE_EFFECTS)
        - 0.15 * np.log(space / 60)
        + np.array([TREND[d] for d in date])
        + rng.normal(0, 0.12, n)
    )
    year = rng.integers(1890, 2020, n).astype(float)
    year[rng.random(n) < 0.2] = np.nan
    floor = rng.integers(0, 6, n).astype(float)
    floor[rng.random(n) < 0.15] = np.nan
    texts = np.array(
        ["Schöne helle Wohnung", "Altbau mit Dielenboden", "Neubau mit Einbauküche", None],
        dtype=object,
    )
    return pd.DataFrame(
        {
            "scoutId": np.arange(100_000, 100_000 + n),
            "date": date,
            "regio1": state,
            "regio2": city,
            "regio3": np.array([f"Bezirk_{p[-2:]}" for p in plz]),
            "geo_plz": plz,
            "baseRent": (np.exp(log_sqm) * space).round(2),
            "livingSpace": space,
            "noRooms": rooms,
            "yearConstructed": year,
            "floor": floor,
            "numberOfFloors": np.where(np.isnan(floor), np.nan, 5.0),
            "lastRefurbish": np.nan,
            "thermalChar": rng.uniform(50, 200, n).round(0),
            "noParkSpaces": np.nan,
            "newlyConst": rng.random(n) < 0.1,
            "balcony": flags["balcony"],
            "hasKitchen": flags["hasKitchen"],
            "cellar": rng.random(n) < 0.7,
            "lift": flags["lift"],
            "garden": rng.random(n) < 0.2,
            "condition": rng.choice(["well_kept", "refurbished", "first_time_use", None], n),
            "interiorQual": rng.choice(["normal", "sophisticated", None], n),
            "typeOfFlat": rng.choice(["apartment", "roof_storey", "ground_floor"], n),
            "heatingType": rng.choice(["central_heating", "district_heating", None], n),
            "energyEfficiencyClass": rng.choice(["A_PLUS", "C", "NO_INFORMATION", None], n),
            "petsAllowed": rng.choice(["yes", "no", "negotiable", None], n),
            "description": rng.choice(texts, n),
            "facilities": None,
        }
    )


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def listings(raw) -> pd.DataFrame:
    from rentpred.data import clean

    out, _ = clean(raw)
    return out
