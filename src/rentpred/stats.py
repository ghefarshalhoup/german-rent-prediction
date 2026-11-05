"""Hedonic regression and hypothesis tests.

Questions answered:
  1. What is a balcony, a fitted kitchen or a lift "worth" in rent, comparing flats in the
     same postcode? (OLS on log rent per m2 with postcode fixed effects, cluster-robust SEs)
  2. How did quality-adjusted rents move between Sep 2018 and Feb 2020? (hedonic time dummies)
  3. How large is the East-West rent gap, and how much of it is explained by the flats
     themselves and by market size?

All effects are associations, not causal effects: unobserved quality (view, noise, exact
street) can still differ between flats with and without a feature.

Run: uv run python -m rentpred.stats
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

from rentpred import config, plotting
from rentpred.data import load_listings

ERA_BINS = [1799, 1918, 1948, 1978, 1990, 2009, 2100]
ERA_LABELS = ["before 1919", "1919-1948", "1949-1978", "1979-1990", "1991-2009", "2010 or later"]

REFERENCE = {
    "condition": "well_kept",
    "interior_quality": "normal",
    "era": "1949-1978",
    "scrape_label": "Sep18",
}

AMENITIES = ["balcony", "fitted_kitchen", "lift", "garden", "cellar", "newly_built"]

PRETTY = {
    "balcony": "Balcony",
    "fitted_kitchen": "Fitted kitchen",
    "lift": "Lift",
    "garden": "Garden",
    "cellar": "Cellar",
    "newly_built": "Newly built",
    "log_living_space": "Living space (+10%)",
    "condition[first_time_use]": "Condition: first occupancy",
    "condition[first_time_use_after_refurbishment]": "Condition: first use after refurb",
    "condition[mint_condition]": "Condition: mint",
    "condition[fully_renovated]": "Condition: fully renovated",
    "condition[refurbished]": "Condition: refurbished",
    "condition[modernized]": "Condition: modernised",
    "condition[need_of_renovation]": "Condition: needs renovation",
    "interior_quality[luxury]": "Interior: luxury",
    "interior_quality[sophisticated]": "Interior: upscale",
    "interior_quality[simple]": "Interior: simple",
    "era[before 1919]": "Built before 1919 (Altbau)",
    "era[2010 or later]": "Built 2010 or later",
}


def add_era(df: pd.DataFrame) -> pd.DataFrame:
    era = pd.cut(df["year_built"], bins=ERA_BINS, labels=ERA_LABELS)
    return df.assign(era=era.astype("object").fillna("unknown"))


def design_matrix(df: pd.DataFrame, with_time: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """y = log(EUR/m2); X = apartment characteristics as dummies against reference levels."""
    df = add_era(df)
    df = df.assign(
        condition=df["condition"].replace({"ripe_for_demolition": "need_of_renovation"}),
    )
    y = np.log(df["rent_per_sqm"]).rename("log_rent_per_sqm")
    X = pd.DataFrame(index=df.index)
    X["log_living_space"] = np.log(df["living_space"])
    for col in AMENITIES:
        X[col] = df[col].astype(float)
    cats = ["condition", "interior_quality", "era"] + (["scrape_label"] if with_time else [])
    for col in cats:
        values = df[col].fillna("unknown").astype(str)
        for level in sorted(values.unique()):
            if level != REFERENCE[col]:
                X[f"{col}[{level}]"] = (values == level).astype(float)
    return y, X


def absorb(frame: pd.DataFrame | pd.Series, groups: pd.Series):
    """Within-transformation: subtract group means (Frisch-Waugh-Lovell) to absorb fixed effects."""
    return frame - frame.groupby(groups).transform("mean")


def fit_ols(y, X, clusters: pd.Series, add_constant: bool):
    if add_constant:
        X = sm.add_constant(X)
    codes = pd.factorize(clusters)[0]
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": codes})


def effects_table(res, terms=None) -> pd.DataFrame:
    ci = res.conf_int()
    out = pd.DataFrame(
        {
            "coef": res.params,
            "se": res.bse,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": res.pvalues,
        }
    )
    out = out.drop(index="const", errors="ignore")
    if terms is not None:
        out = out.loc[[t for t in terms if t in out.index]]
    # Coefficients on a log outcome -> percentage effects. log_living_space is an elasticity,
    # reported as the effect of 10% more space on rent per m2.
    scale = np.where(out.index == "log_living_space", np.log(1.1), 1.0)
    for src, dst in [("coef", "pct"), ("ci_low", "pct_low"), ("ci_high", "pct_high")]:
        out[dst] = 100 * (np.exp(out[src] * scale) - 1)
    return out


def hedonic(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Postcode fixed effects, SEs clustered by city (postcodes are nested in cities)."""
    y, X = design_matrix(df)
    X = X.loc[:, X.std() > 0]
    groups = df["postcode"]
    res = fit_ols(absorb(y, groups), absorb(X, groups), df["city"], add_constant=False)
    table = effects_table(res)

    time_terms = [t for t in table.index if t.startswith("scrape_label[")]
    order = ["Sep18", "May19", "Oct19", "Feb20"]
    idx = [{"scrape": "Sep18", "index": 100.0, "ci_low": 100.0, "ci_high": 100.0}]
    for label in order[1:]:
        row = table.loc[f"scrape_label[{label}]"]
        idx.append(
            {
                "scrape": label,
                "index": 100 + row["pct"],
                "ci_low": 100 + row["pct_low"],
                "ci_high": 100 + row["pct_high"],
            }
        )
    index = pd.DataFrame(idx)
    meta = {
        "n_obs": int(res.nobs),
        "n_postcodes": int(groups.nunique()),
        "n_clusters": int(df["city"].nunique()),
        "within_r2": float(res.rsquared),
    }
    return table.drop(index=time_terms), index, meta


def east_west(df: pd.DataFrame, n_boot: int = 1000, seed: int = config.SEED) -> dict:
    """Raw gap with a bootstrap CI and Mann-Whitney test, then gaps after adding controls."""
    d = df[df["state"] != "Berlin"].reset_index(drop=True)  # Berlin is both East and West
    east = d.loc[d["east_germany"], "rent_per_sqm"].to_numpy()
    west = d.loc[~d["east_germany"], "rent_per_sqm"].to_numpy()

    rng = np.random.default_rng(seed)
    ratios = np.array(
        [
            np.median(rng.choice(east, east.size)) / np.median(rng.choice(west, west.size))
            for _ in range(n_boot)
        ]
    )
    u = st.mannwhitneyu(east, west, alternative="two-sided")
    # Probability that a random East flat is cheaper per m2 than a random West flat.
    p_cheaper = 1 - u.statistic / (east.size * west.size)

    # Note: listings per city is NOT a usable market-size control here. High-vacancy East German
    # cities (Chemnitz, Leipzig) have more listings, so it measures vacancy rather than size.
    y, X = design_matrix(d)
    east_dummy = d["east_germany"].astype(float).rename("east")
    time_cols = [c for c in X.columns if c.startswith("scrape_label[")]
    specs = {
        "raw (time only)": pd.concat([east_dummy, X[time_cols]], axis=1),
        "+ apartment characteristics": pd.concat([east_dummy, X], axis=1),
    }
    adjusted = {}
    for name, Xs in specs.items():
        res = fit_ols(y, Xs.loc[:, Xs.std() > 0], d["city"], add_constant=True)
        row = effects_table(res, ["east"]).iloc[0]
        adjusted[name] = {k: float(row[k]) for k in ("pct", "pct_low", "pct_high", "p_value")}

    return {
        "n_east": int(east.size),
        "n_west": int(west.size),
        "median_east": float(np.median(east)),
        "median_west": float(np.median(west)),
        "median_ratio": float(np.median(east) / np.median(west)),
        "median_ratio_ci95": [float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))],
        "mann_whitney_p": float(u.pvalue),
        "p_east_cheaper": float(p_cheaper),
        "regression_gap_pct": adjusted,
    }


# ----------------------------------------------------------------------------- figures


def plot_effects(table: pd.DataFrame, path) -> None:
    plotting.apply_style()
    keep = [t for t in PRETTY if t in table.index]
    t = table.loc[keep].sort_values("pct")
    labels = [PRETTY[i] for i in t.index]
    fig, ax = plotting.plt.subplots(figsize=(7.5, 0.34 * len(t) + 1.4))
    ypos = np.arange(len(t))
    ax.axvline(0, color=plotting.AXIS, lw=1, zorder=1)
    ax.hlines(ypos, t["pct_low"], t["pct_high"], color=plotting.BLUE_LIGHT, lw=3, zorder=2)
    ax.scatter(
        t["pct"],
        ypos,
        s=46,
        color=plotting.BLUE,
        edgecolor=plotting.SURFACE,
        linewidth=1.5,
        zorder=3,
    )
    for y_, (_, row) in zip(ypos, t.iterrows(), strict=True):
        positive = row["pct"] >= 0
        ax.text(
            row["pct_high"] + 0.8 if positive else row["pct_low"] - 0.8,
            y_,
            f"{row['pct']:+.1f}%",
            va="center",
            ha="left" if positive else "right",
            color=plotting.INK_2,
            fontsize=8.5,
        )
    ax.set_yticks(ypos, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in rent per m² vs. otherwise similar flat in the same postcode (%)")
    ax.set_xlim(min(t["pct_low"].min(), 0) - 6, t["pct_high"].max() + 6)
    ax.set_title("Rent premium by apartment feature")
    plotting.subtitle(ax, "OLS with postcode fixed effects, 95% CIs clustered by city")
    plotting.save(fig, path)


def plot_index(index: pd.DataFrame, path) -> None:
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(index))
    ax.fill_between(x, index["ci_low"], index["ci_high"], color=plotting.BLUE, alpha=0.10, lw=0)
    ax.plot(x, index["index"], color=plotting.BLUE)
    ax.scatter(
        x, index["index"], s=46, color=plotting.BLUE, edgecolor=plotting.SURFACE, lw=2, zorder=3
    )
    last = index.iloc[-1]
    ax.annotate(
        f"{last['index']:.1f}",
        (x[-1], last["index"]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        color=plotting.INK,
        fontweight="semibold",
    )
    ax.set_xticks(x, ["Sep 2018", "May 2019", "Oct 2019", "Feb 2020"])
    ax.set_xlim(-0.3, len(index) - 0.6)
    ax.set_ylabel("Index (Sep 2018 = 100)")
    ax.set_title("Quality-adjusted rent index")
    plotting.subtitle(ax, "Same postcode, same apartment characteristics; band = 95% CI")
    plotting.save(fig, path)


def main() -> None:
    df = load_listings()
    table, index, meta = hedonic(df)
    gap = east_west(df)

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(config.REPORTS / "hedonic_effects.csv")
    index.round(3).to_csv(config.REPORTS / "rent_index.csv", index=False)
    (config.REPORTS / "stats.json").write_text(
        json.dumps({"hedonic": meta, "east_west": gap}, indent=2)
    )
    plot_effects(table, config.FIGURES / "hedonic_effects.png")
    plot_index(index, config.FIGURES / "rent_index.png")

    cols = ["pct", "pct_low", "pct_high", "p_value"]
    print(table[cols].round(3).to_string())
    print("\nRent index\n", index.round(2).to_string(index=False))
    print("\nModel", json.dumps(meta, indent=2))
    print("East-West", json.dumps(gap, indent=2))


if __name__ == "__main__":
    main()
