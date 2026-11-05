"""SHAP explanations for the saved model: which features move the predicted rent, and how.

SHAP values are in log(EUR/m2) units, so 100 * (exp(value) - 1) is the % change in rent that
a feature contributes relative to the average prediction.

Run: uv run python -m rentpred.explain
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from rentpred import config, plotting
from rentpred.model import RentModel

LABELS = {
    "postcode": "Postcode (location)",
    "district_key": "District (location)",
    "city": "City (location)",
    "state": "State",
    "text_score": "Listing text",
    "living_space": "Living space",
    "log_living_space": "Living space (log)",
    "sqm_per_room": "m² per room",
    "rooms": "Rooms",
    "year_built": "Year built",
    "last_refurbished": "Last refurbished",
    "condition": "Condition",
    "interior_quality": "Interior quality",
    "flat_type": "Flat type",
    "heating_type": "Heating type",
    "energy_class": "Energy class",
    "energy_kwh_sqm": "Energy use (kWh/m²)",
    "pets_allowed": "Pets allowed",
    "floor": "Floor",
    "building_floors": "Floors in building",
    "is_top_floor": "Top floor",
    "is_ground_floor": "Ground floor",
    "parking_spaces": "Parking spaces",
    "newly_built": "Newly built",
    "balcony": "Balcony",
    "fitted_kitchen": "Fitted kitchen",
    "cellar": "Cellar",
    "lift": "Lift",
    "garden": "Garden",
}


def label(name: str) -> str:
    return LABELS.get(name, name)


def to_pct(values) -> np.ndarray:
    return 100 * (np.exp(np.asarray(values)) - 1)


def shap_values(model: RentModel, prepared: pd.DataFrame) -> shap.Explanation:
    X = model.features(prepared, prepared=True)
    explainer = shap.TreeExplainer(model.point)
    return explainer(X)


def importance(sv: shap.Explanation) -> pd.Series:
    """Mean absolute SHAP value per feature, in % of rent."""
    mean_abs = np.abs(sv.values).mean(axis=0)
    return pd.Series(to_pct(mean_abs), index=sv.feature_names).sort_values(ascending=False)


def plot_importance(imp: pd.Series, path, top: int = 15) -> None:
    plotting.apply_style()
    s = imp.head(top)
    fig, ax = plotting.plt.subplots(figsize=(7.5, 0.34 * len(s) + 1.3))
    plotting.rounded_hbars(ax, [label(i) for i in s.index], list(s.values))
    for i, v in enumerate(s.values):
        ax.text(
            v + s.max() * 0.015, i, f"{v:.1f}%", va="center", color=plotting.INK_2, fontsize=8.5
        )
    ax.set_xlim(0, s.max() * 1.15)
    ax.set_xlabel("Average impact on predicted rent (%)")
    ax.set_title("What drives the prediction")
    plotting.subtitle(ax, "Mean |SHAP value| over 5,000 Feb 2020 flats, shipped model")
    plotting.save(fig, path)


def plot_beeswarm(sv: shap.Explanation, path, top: int = 12) -> None:
    plotting.apply_style()
    cmap = LinearSegmentedColormap.from_list("bluered", [plotting.BLUE, "#b7a6c9", plotting.RED])
    sv = shap.Explanation(
        values=to_pct(sv.values),
        base_values=sv.base_values,
        data=sv.data,
        feature_names=[label(f) for f in sv.feature_names],
    )
    shap.plots.beeswarm(sv, max_display=top, color=cmap, show=False, plot_size=(7.5, 5.6), s=6)
    fig = plotting.plt.gcf()
    ax = plotting.plt.gca()
    ax.set_facecolor(plotting.SURFACE)
    fig.set_facecolor(plotting.SURFACE)
    ax.set_xlabel("Effect on predicted rent (%)", color=plotting.INK_2)
    ax.set_title("How each feature pushes the rent up or down", loc="left")
    ax.tick_params(colors=plotting.INK_2)
    plotting.save(fig, path)


def plot_dependence(sv: shap.Explanation, feature: str, xlabel: str, path, xlim=None) -> None:
    plotting.apply_style()
    i = sv.feature_names.index(feature)
    x = sv.data[:, i].astype(float)
    y = to_pct(sv.values[:, i])
    ok = ~np.isnan(x)  # missing values have their own SHAP value but no x position
    x, y = x[ok], y[ok]
    fig, ax = plotting.plt.subplots(figsize=(6.5, 3.6))
    ax.axhline(0, color=plotting.AXIS, lw=1)
    ax.scatter(x, y, s=6, color=plotting.BLUE, alpha=0.25, linewidths=0)
    # binned median as the readable trend
    bins = np.unique(np.quantile(x, np.linspace(0, 1, 25)))
    idx = np.digitize(x, bins[1:-1])
    groups = [k for k in range(len(bins) - 1) if np.any(idx == k)]
    centers = [np.median(x[idx == k]) for k in groups]
    medians = [np.median(y[idx == k]) for k in groups]
    ax.plot(centers, medians, color=plotting.INK, lw=2)
    if xlim:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Effect on rent (%)")
    ax.set_title(f"{label(feature)}: effect on predicted rent")
    plotting.subtitle(ax, "Each dot is a flat (SHAP value); line = binned median")
    plotting.save(fig, path)


def main() -> None:
    model = RentModel.load(config.MODEL_TEXT)
    sample = pd.read_parquet(config.MODELS / "shap_sample.parquet")
    sv = shap_values(model, sample)
    imp = importance(sv)
    (config.REPORTS / "shap_importance.json").write_text(
        json.dumps(
            {label(k): round(float(v), 2) for k, v in imp.items()}, indent=2, ensure_ascii=False
        )
    )
    plot_importance(imp, config.FIGURES / "shap_importance.png")
    plot_beeswarm(sv, config.FIGURES / "shap_beeswarm.png")
    plot_dependence(
        sv, "year_built", "Year built", config.FIGURES / "shap_year_built.png", (1850, 2021)
    )
    plot_dependence(
        sv, "living_space", "Living space (m²)", config.FIGURES / "shap_living_space.png", (15, 200)
    )
    print(imp.round(2).head(20).to_string())


if __name__ == "__main__":
    main()
