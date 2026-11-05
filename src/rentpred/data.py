"""Load the raw CSV into DuckDB, run sql/clean.sql and write the cleaned listings to Parquet.

Run: uv run python -m rentpred.data
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from rentpred import config


def clean(raw: str | Path | pd.DataFrame, sql_path: Path = config.CLEAN_SQL):
    """Return (listings, cleaning_log) as DataFrames.

    `raw` is either the path to immo_data.csv or a DataFrame with the same columns
    (the tests use a small synthetic frame).
    """
    con = duckdb.connect()
    if isinstance(raw, pd.DataFrame):
        con.register("raw_df", raw)
        con.execute("CREATE VIEW raw AS SELECT * FROM raw_df")
    else:
        path = str(raw).replace("'", "''")
        con.execute(
            f"CREATE VIEW raw AS SELECT * FROM read_csv('{path}', nullstr='NA', sample_size=-1)"
        )
    con.execute(Path(sql_path).read_text(encoding="utf-8"))
    listings = con.execute("SELECT * FROM listings").df()
    log = con.execute("SELECT * FROM cleaning_log").df()
    con.close()
    return listings, log


def load_listings(path: Path = config.LISTINGS) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run python -m rentpred.data` first.")
    return pd.read_parquet(path)


def main() -> None:
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(
            f"{config.RAW_CSV} not found. Download the dataset from Kaggle (see data/README.md)."
        )
    listings, log = clean(config.RAW_CSV)
    config.LISTINGS.parent.mkdir(parents=True, exist_ok=True)
    listings.to_parquet(config.LISTINGS, index=False)

    total = int(log["n_rows"].sum())
    summary = {
        "raw_rows": total,
        "kept_rows": int(listings.shape[0]),
        "steps": {row.step: int(row.n_rows) for row in log.itertuples()},
        "rows_per_scrape": listings["scrape_label"].value_counts().sort_index().to_dict(),
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "data_quality.json").write_text(json.dumps(summary, indent=2))
    print(log.to_string(index=False))
    print(f"\nKept {listings.shape[0]:,} of {total:,} listings -> {config.LISTINGS}")


if __name__ == "__main__":
    main()
