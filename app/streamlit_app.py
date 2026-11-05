"""German rent estimator: predict the base rent of a flat and explain the estimate.

Run: uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
import streamlit as st

from rentpred import config, plotting
from rentpred.explain import label, to_pct
from rentpred.model import RentModel

st.set_page_config(page_title="German Rent Estimator", page_icon="🏠", layout="wide")

CONDITION = {
    "well_kept": "Well kept",
    "mint_condition": "Mint",
    "refurbished": "Refurbished",
    "modernized": "Modernised",
    "fully_renovated": "Fully renovated",
    "first_time_use": "First occupancy (new build)",
    "first_time_use_after_refurbishment": "First use after refurbishment",
    "need_of_renovation": "Needs renovation",
    "missing": "Not stated",
}
INTERIOR = {
    "normal": "Normal",
    "simple": "Simple",
    "sophisticated": "Upscale",
    "luxury": "Luxury",
    "missing": "Not stated",
}
FLAT_TYPE = {
    "apartment": "Apartment",
    "roof_storey": "Top floor / attic",
    "ground_floor": "Ground floor",
    "raised_ground_floor": "Raised ground floor",
    "maisonette": "Maisonette",
    "penthouse": "Penthouse",
    "terraced_flat": "Terraced flat",
    "loft": "Loft",
    "half_basement": "Half basement",
    "other": "Other",
    "missing": "Not stated",
}
HEATING = {
    "central_heating": "Central heating",
    "district_heating": "District heating",
    "gas_heating": "Gas",
    "self_contained_central_heating": "Self-contained central heating",
    "floor_heating": "Underfloor heating",
    "oil_heating": "Oil",
    "heat_pump": "Heat pump",
    "combined_heat_and_power_plant": "Combined heat and power",
    "night_storage_heater": "Night storage heater",
    "wood_pellet_heating": "Wood pellets",
    "electric_heating": "Electric",
    "stove_heating": "Stove",
    "solar_heating": "Solar",
    "missing": "Not stated",
}
ENERGY = {k: k for k in ["A+", "A", "B", "C", "D", "E", "F", "G", "H"]} | {"missing": "Not stated"}
PETS = {"negotiable": "Negotiable", "yes": "Yes", "no": "No", "missing": "Not stated"}


@st.cache_resource
def load_models() -> dict[str, RentModel]:
    """Two models: an empty text box is not the same as an ad without a description.

    In the training data, ads without a description are mostly cheap flats, so feeding the text
    model an empty string would pull every estimate down. Without text, use the tabular model.
    """
    return {
        "text": RentModel.load(config.MODEL_TEXT),
        "tabular": RentModel.load(config.MODEL_TABULAR),
    }


@st.cache_resource
def load_explainer(name: str, _model: RentModel) -> shap.TreeExplainer:
    return shap.TreeExplainer(_model.point)


@st.cache_data
def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def choice(label_text: str, options: dict, default: str, key: str) -> str:
    keys = list(options)
    return st.selectbox(
        label_text, keys, index=keys.index(default), format_func=options.get, key=key
    )


def contribution_chart(names, values_pct, final_text: str):
    """Diverging bars: red raises the estimate, blue lowers it."""
    plotting.apply_style()
    fig, ax = plotting.plt.subplots(figsize=(6.4, 0.42 * len(names) + 1.2))
    colors = [plotting.RED if v > 0 else plotting.BLUE for v in values_pct]
    lim = max(abs(v) for v in values_pct) * 1.45
    plotting.rounded_hbars(ax, names, values_pct, colors=colors, xlim=(-lim, lim))
    ax.axvline(0, color=plotting.AXIS, lw=1)
    for i, v in enumerate(values_pct):
        ax.text(
            v + (lim * 0.02 if v >= 0 else -lim * 0.02),
            i,
            f"{v:+.1f}%",
            va="center",
            ha="left" if v >= 0 else "right",
            color=plotting.INK_2,
            fontsize=8.5,
        )
    ax.set_xlabel("Effect on rent per m² vs. the average flat (%)")
    ax.set_title("Why this estimate")
    plotting.subtitle(ax, final_text)
    return fig


def estimate_tab(models: dict[str, RentModel], app_data: dict) -> None:
    states = app_data["states"]
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        st.subheader("Location")
        state_names = sorted(states)
        state = st.selectbox("State", state_names, index=state_names.index("Berlin"))
        cities = states[state]
        city_names = sorted(cities, key=lambda c: -cities[c]["n"])
        city = st.selectbox("City / district", city_names)
        postcodes = cities[city]["postcodes"]
        plz_options = sorted(postcodes, key=lambda p: -postcodes[p]["n"])
        plz = st.selectbox(
            "Postcode",
            plz_options,
            format_func=lambda p: f"{p} · {postcodes[p]['district']}",
        )

        st.subheader("The flat")
        c1, c2 = st.columns(2)
        living_space = c1.number_input("Living space (m²)", 10.0, 400.0, 65.0, step=1.0)
        rooms = c2.number_input("Rooms", 1.0, 12.0, 2.0, step=0.5)
        year_built = c1.number_input("Year built", 1800, 2021, 1965, step=1)
        refurbished = c2.number_input("Last refurbished (0 = never/unknown)", 0, 2020, 0, step=1)
        floor = c1.number_input("Floor (0 = ground)", -1, 40, 2, step=1)
        building_floors = c2.number_input("Floors in building", 1, 40, 4, step=1)

        c1, c2 = st.columns(2)
        with c1:
            condition = choice("Condition", CONDITION, "well_kept", "condition")
            flat_type = choice("Type", FLAT_TYPE, "apartment", "flat_type")
            energy = choice("Energy class", ENERGY, "missing", "energy")
        with c2:
            interior = choice("Interior quality", INTERIOR, "normal", "interior")
            heating = choice("Heating", HEATING, "central_heating", "heating")
            pets = choice("Pets allowed", PETS, "missing", "pets")

        c1, c2, c3 = st.columns(3)
        balcony = c1.checkbox("Balcony", True)
        kitchen = c2.checkbox("Fitted kitchen", False)
        lift = c3.checkbox("Lift", False)
        garden = c1.checkbox("Garden", False)
        cellar = c2.checkbox("Cellar", True)
        newly_built = c3.checkbox("Newly built", False)

        with st.expander("Listing text (optional, German)"):
            description = st.text_area(
                "Paste the ad's description",
                placeholder="z. B. Helle Altbauwohnung mit Dielenboden, frisch saniert …",
                height=120,
            )

    row = pd.DataFrame(
        [
            {
                "state": state,
                "city": city,
                "district": postcodes[plz]["district"],
                "postcode": plz,
                "living_space": living_space,
                "rooms": rooms,
                "year_built": year_built,
                "floor": floor,
                "building_floors": building_floors,
                "last_refurbished": refurbished or np.nan,
                "energy_kwh_sqm": np.nan,
                "parking_spaces": np.nan,
                "newly_built": newly_built,
                "balcony": balcony,
                "fitted_kitchen": kitchen,
                "cellar": cellar,
                "lift": lift,
                "garden": garden,
                "condition": None if condition == "missing" else condition,
                "interior_quality": None if interior == "missing" else interior,
                "flat_type": None if flat_type == "missing" else flat_type,
                "heating_type": None if heating == "missing" else heating,
                "energy_class": None if energy == "missing" else energy,
                "pets_allowed": None if pets == "missing" else pets,
                "description": description,
                "facilities": "",
            }
        ]
    )
    model_name = "text" if description.strip() else "tabular"
    model = models[model_name]
    pred = model.predict(row).iloc[0]
    X = model.features(row)
    sv = load_explainer(model_name, model)(X)

    with right:
        city_median = cities[city]["median_rent_per_sqm"]
        st.metric("Estimated base rent (Kaltmiete)", f"€{pred['rent']:,.0f} / month")
        st.markdown(
            f"**80% range:** €{pred['rent_low']:,.0f} – €{pred['rent_high']:,.0f}  \n"
            f"**Per m²:** €{pred['rent_per_sqm']:.2f} "
            f"(median in {city}: €{city_median:.2f}, "
            f"{100 * (pred['rent_per_sqm'] / city_median - 1):+.0f}%)"
        )

        values = sv.values[0]
        names = np.array(sv.feature_names)
        order = np.argsort(-np.abs(values))
        top = order[:8]
        rest = values[order[8:]].sum()
        shown_names = [label(n) for n in names[top]] + ["All other features"]
        shown_values = list(to_pct(values[top])) + [float(to_pct(rest))]
        base = float(np.exp(sv.base_values[0]))
        fig = contribution_chart(
            shown_names,
            shown_values,
            f"Average flat €{base:.2f}/m² → this flat €{pred['rent_per_sqm']:.2f}/m²",
        )
        st.pyplot(fig, clear_figure=True)
        which = (
            "LightGBM with the listing text"
            if model_name == "text"
            else "LightGBM without text (paste the ad's description to use the text model)"
        )
        st.caption(
            f"Model: {which}. Bars are SHAP values; effects combine multiplicatively, and "
            "location features (postcode, district, city) are encoded as their average price "
            "level. Prices are at February 2020 levels."
        )


def figure(name: str, caption: str | None = None) -> None:
    path = config.FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def market_tab(app_data: dict) -> None:
    st.markdown(
        "Statistics on 253,832 cleaned listings. Feature premiums compare flats **in the same "
        "postcode** (hedonic regression with postcode fixed effects); they are associations, "
        "not causal effects."
    )
    c1, c2 = st.columns(2)
    with c1:
        figure("hedonic_effects.png")
    with c2:
        figure("rent_index.png")
        rows = [
            {"State": s, "City": c, "Listings": v["n"], "Median €/m²": v["median_rent_per_sqm"]}
            for s, cities in app_data["states"].items()
            for c, v in cities.items()
            if v["n"] >= 500
        ]
        table = pd.DataFrame(rows).sort_values("Median €/m²", ascending=False)
        st.markdown("**Cities with at least 500 listings**")
        st.dataframe(table, hide_index=True, height=320)


def model_tab() -> None:
    metrics_path = config.REPORTS / "metrics.json"
    if not metrics_path.exists():
        st.info("Run the training pipeline to see model metrics.")
        return
    m = load_json(str(metrics_path))
    p = m["protocol"]
    months = {"Sep18": "Sep 2018", "May19": "May 2019", "Oct19": "Oct 2019", "Feb20": "Feb 2020"}
    trained = ", ".join(months.get(s, s) for s in p["train_scrapes"])
    st.markdown(
        f"Trained on **{trained}**, tested on **{months.get(p['test_scrape'])}** flats "
        f"never seen in training (n = {p['n_test_unseen_flats']:,}). The app uses both LightGBM "
        "variants refit on all four scrapes: the text model when you paste a description, "
        "the tabular model otherwise."
    )
    table = pd.DataFrame(m["models"])[
        ["model", "mae_eur", "median_ape_pct", "within_10pct", "r2"]
    ].rename(
        columns={
            "model": "Model",
            "mae_eur": "MAE (€)",
            "median_ape_pct": "Median error (%)",
            "within_10pct": "Within 10% (%)",
            "r2": "R²",
        }
    )
    st.dataframe(table.round(2), hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        figure("model_comparison.png")
        figure("split_effect.png")
    with c2:
        figure("shap_importance.png")
        figure("error_by_state.png")


def main() -> None:
    st.title("German rent estimator")
    st.caption(
        "Estimates the monthly base rent (Kaltmiete) of a flat in Germany from 250,000 "
        "ImmoScout24 listings, 2018–2020. A portfolio project, not financial advice."
    )
    models = load_models()
    app_data = load_json(str(config.MODELS / "app_data.json"))
    tab1, tab2, tab3 = st.tabs(["Estimate", "Market insights", "Model"])
    with tab1:
        estimate_tab(models, app_data)
    with tab2:
        market_tab(app_data)
    with tab3:
        model_tab()


main()
