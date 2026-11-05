"""Export the small lookup file the Streamlit app needs (no raw listings are shipped).

Contents: state -> city -> postcode tree with listing counts, the most common district per
postcode, and each city's median EUR/m2. Aggregates only.

Run: uv run python -m rentpred.appdata
"""

from __future__ import annotations

import json

import pandas as pd

from rentpred import config
from rentpred.data import load_listings


def build(df: pd.DataFrame, min_city_listings: int = 20) -> dict:
    df = df.assign(district=df["district"].fillna("unknown"))
    tree: dict = {}
    for (state, city), g in df.groupby(["state", "city"], sort=True):
        if len(g) < min_city_listings:
            continue
        postcodes = {}
        for plz, gp in g.groupby("postcode", sort=True):
            postcodes[str(plz)] = {
                "district": gp["district"].mode().iat[0],
                "n": int(len(gp)),
            }
        tree.setdefault(state, {})[city] = {
            "n": int(len(g)),
            "median_rent_per_sqm": round(float(g["rent_per_sqm"].median()), 2),
            "postcodes": postcodes,
        }
    return {"source": "ImmoScout24 listings Sep 2018 - Feb 2020 (Kaggle)", "states": tree}


def main() -> None:
    meta = build(load_listings())
    path = config.MODELS / "app_data.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    n_cities = sum(len(c) for c in meta["states"].values())
    print(f"{n_cities} cities -> {path} ({path.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
