"""Metrics with bootstrap confidence intervals, and the evaluation figures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rentpred import config, plotting


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Errors on monthly rent in EUR."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = np.abs(y_pred - y_true)
    ape = err / y_true
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "mae_eur": float(err.mean()),
        "median_ae_eur": float(np.median(err)),
        "mape_pct": float(100 * ape.mean()),
        "median_ape_pct": float(100 * np.median(ape)),
        "within_10pct": float(100 * np.mean(ape <= 0.10)),
        "r2": float(1 - ss_res / ss_tot),
        "rmsle": float(np.sqrt(np.mean((np.log(y_pred) - np.log(y_true)) ** 2))),
    }


def bootstrap_ci(
    y_true, y_pred, stat="mae", n_boot: int = 1000, seed: int = config.SEED
) -> tuple[float, float]:
    """95% percentile-bootstrap CI for MAE (EUR) or median APE (%)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = np.abs(y_pred - y_true)
    values = err if stat == "mae" else 100 * err / y_true
    agg = np.mean if stat == "mae" else np.median
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = [agg(values[rng.integers(0, n, n)]) for _ in range(n_boot)]
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def paired_difference_ci(
    y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = config.SEED
) -> dict:
    """MAE(a) - MAE(b) with a paired bootstrap: same resampled flats for both models."""
    y_true = np.asarray(y_true, float)
    diff = np.abs(np.asarray(pred_a) - y_true) - np.abs(np.asarray(pred_b) - y_true)
    rng = np.random.default_rng(seed)
    n = len(diff)
    draws = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return {
        "mae_difference_eur": float(diff.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "share_of_resamples_b_better": float(np.mean(draws > 0)),
    }


def coverage(y_true, low, high) -> float:
    y_true = np.asarray(y_true, float)
    return float(100 * np.mean((y_true >= low) & (y_true <= high)))


# ----------------------------------------------------------------------------- figures


def plot_model_comparison(rows: list[dict], best: str, path) -> None:
    """MAE on unseen Feb 2020 flats, one bar per model, the chosen model highlighted."""
    plotting.apply_style()
    rows = sorted(rows, key=lambda r: r["mae_eur"], reverse=True)
    labels = [r["model"] for r in rows]
    values = [r["mae_eur"] for r in rows]
    colors = [plotting.BLUE if r["model"] == best else plotting.BLUE_LIGHT for r in rows]
    fig, ax = plotting.plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.3))
    plotting.rounded_hbars(ax, labels, values, colors=colors)
    for i, r in enumerate(rows):
        lo, hi = r["mae_ci95"]
        ax.text(
            r["mae_eur"] + max(values) * 0.015,
            i,
            f"€{r['mae_eur']:.0f}  (95% CI {lo:.0f}–{hi:.0f})",
            va="center",
            color=plotting.INK_2,
            fontsize=8.5,
        )
    ax.set_xlim(0, max(values) * 1.45)
    ax.set_xlabel("Mean absolute error, monthly base rent (EUR)")
    ax.set_title("Model comparison on unseen flats")
    plotting.subtitle(
        ax, "Trained on Sep 2018–Oct 2019, tested on Feb 2020 flats never seen in training"
    )
    plotting.save(fig, path)


def plot_split_effect(honest: float, leaky: float, path) -> None:
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(7.5, 2.2))
    labels = ["Random row split", "Temporal split, unseen flats"]
    plotting.rounded_hbars(ax, labels, [leaky, honest], colors=[plotting.BLUE_LIGHT, plotting.BLUE])
    for i, v in enumerate([leaky, honest]):
        ax.text(v + honest * 0.015, i, f"€{v:.0f}", va="center", color=plotting.INK_2, fontsize=9)
    ax.set_xlim(0, max(honest, leaky) * 1.2)
    ax.set_xlabel("Mean absolute error, monthly base rent (EUR)")
    ax.set_title("How the split changes the score")
    flattery = 100 * (1 - leaky / honest)
    plotting.subtitle(
        ax, f"Same LightGBM model; the random split looks {flattery:.0f}% better than it is"
    )
    plotting.save(fig, path)


def plot_error_by_state(df: pd.DataFrame, path) -> None:
    """Median absolute percentage error per state, on the test set."""
    plotting.apply_style()
    g = (
        df.assign(ape=100 * (df["pred"] - df["base_rent"]).abs() / df["base_rent"])
        .groupby("state")
        .agg(median_ape=("ape", "median"), n=("ape", "size"))
        .sort_values("median_ape", ascending=False)
    )
    fig, ax = plotting.plt.subplots(figsize=(7.5, 0.36 * len(g) + 1.3))
    plotting.rounded_hbars(ax, list(g.index), list(g["median_ape"]))
    for i, (v, n) in enumerate(zip(g["median_ape"], g["n"], strict=True)):
        ax.text(
            v + g["median_ape"].max() * 0.015,
            i,
            f"{v:.1f}%  (n={n:,})",
            va="center",
            color=plotting.INK_2,
            fontsize=8.5,
        )
    ax.set_xlim(0, g["median_ape"].max() * 1.35)
    ax.set_xlabel("Median absolute error (% of rent)")
    ax.set_title("Typical error by state")
    plotting.subtitle(ax, "Unseen Feb 2020 flats")
    plotting.save(fig, path)


def plot_predicted_vs_actual(y_true, y_pred, path) -> None:
    plotting.apply_style()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq", plotting.SEQUENTIAL)
    fig, ax = plotting.plt.subplots(figsize=(5.6, 5.0))
    lim = (150, 4000)
    hb = ax.hexbin(
        y_true,
        y_pred,
        gridsize=70,
        xscale="log",
        yscale="log",
        extent=(np.log10(lim[0]), np.log10(lim[1]), np.log10(lim[0]), np.log10(lim[1])),
        bins="log",
        mincnt=1,
        cmap=cmap,
        linewidths=0,
    )
    ax.plot(lim, lim, color=plotting.INK_2, lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ticks = [200, 500, 1000, 2000]
    ax.set_xticks(ticks, [f"€{t:,}" for t in ticks])
    ax.set_yticks(ticks, [f"€{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Actual base rent")
    ax.set_ylabel("Predicted base rent")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Flats per cell", color=plotting.INK_2)
    ax.set_title("Predicted vs actual rent")
    plotting.subtitle(ax, "Unseen Feb 2020 flats, log scales; line = perfect prediction")
    plotting.save(fig, path)
