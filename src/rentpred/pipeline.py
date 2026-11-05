"""Run every step end to end: clean -> statistics -> train -> explain -> app data.

Run: uv run python -m rentpred.pipeline
"""

from __future__ import annotations

import time

from rentpred import appdata, data, explain, stats, train

STEPS = [
    ("Clean data (DuckDB SQL)", data.main),
    ("Hedonic regression and tests", stats.main),
    ("Train and evaluate models", train.main),
    ("SHAP explanations", explain.main),
    ("Export app data", appdata.main),
]


def main() -> None:
    t0 = time.time()
    for name, step in STEPS:
        print(f"\n=== {name} ===", flush=True)
        step()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
