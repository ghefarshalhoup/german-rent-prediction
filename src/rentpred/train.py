"""Train and compare rent models on a temporal hold-out, then save the best one.

Evaluation protocol
  * Train on the Sep 2018, May 2019 and Oct 2019 scrapes; test on Feb 2020 (the future).
  * Primary test set: Feb 2020 flats whose flat_key never appears in training, so a
    re-listed flat cannot be "remembered".
  * Inside training, early stopping and interval calibration use held-out flats
    (GroupShuffleSplit on flat_key), never the test scrape.
  * Model choice uses the early-stopping split only; the test set is touched once.

Run: uv run python -m rentpred.train
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from rentpred import config, evaluate
from rentpred.data import load_listings
from rentpred.features import linear_preprocessor, prepare
from rentpred.model import RentModel, fit_rent_model


def temporal_split(df: pd.DataFrame):
    train = df[df["scrape_label"] != config.TEST_SCRAPE]
    test = df[df["scrape_label"] == config.TEST_SCRAPE]
    unseen = test[~test["flat_key"].isin(set(train["flat_key"]))]
    return train, test, unseen


def inner_split(train: pd.DataFrame, holdout: float = 0.1, seed: int = config.SEED):
    """Split training data by flat into fit / early-stopping / calibration parts.

    Calibration uses the held-out flats from the most recent scrape: rents drift upwards, and
    conformal intervals are only as good as the calibration set is similar to future data.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=seed)
    fit_idx, hold_idx = next(gss.split(train, groups=train["flat_key"]))
    fit_df, hold = train.iloc[fit_idx], train.iloc[hold_idx]
    latest = hold["scraped_at"] == hold["scraped_at"].max()
    if latest.all() or not latest.any():  # a single scrape: split it in half instead
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
        es_idx, cal_idx = next(gss2.split(hold, groups=hold["flat_key"]))
        return fit_df, hold.iloc[es_idx], hold.iloc[cal_idx]
    return fit_df, hold[~latest], hold[latest]


def city_median_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a 'Mietspiegel lookup' would do: the city's median EUR/m2 times living space."""
    city = train.groupby("city")[config.TARGET].median()
    state = train.groupby("state")[config.TARGET].median()
    per_sqm = (
        test["city"]
        .map(city)
        .fillna(test["state"].map(state))
        .fillna(train[config.TARGET].median())
    )
    return (per_sqm * test["living_space"]).to_numpy()


def ridge_model(fit_df: pd.DataFrame):
    pipe = make_pipeline(linear_preprocessor(), Ridge(alpha=1.0))
    return pipe.fit(fit_df, np.log(fit_df[config.TARGET]))


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    df = prepare(load_listings())
    train, test, unseen = temporal_split(df)
    fit_df, es_df, cal_df = inner_split(train)
    _log(
        f"train {len(train):,} (fit {len(fit_df):,} / early-stop {len(es_df):,} / calibration "
        f"{len(cal_df):,}); test {len(test):,}, of which unseen flats {len(unseen):,}",
        t0,
    )
    y_unseen = unseen["base_rent"].to_numpy()
    y_test = test["base_rent"].to_numpy()
    preds: dict[str, np.ndarray] = {}
    preds_all_test: dict[str, np.ndarray] = {}

    preds["City median × m²"] = city_median_baseline(fit_df, unseen)
    preds_all_test["City median × m²"] = city_median_baseline(fit_df, test)
    _log("baseline done", t0)

    ridge = ridge_model(fit_df)
    preds["Ridge regression"] = np.exp(ridge.predict(unseen)) * unseen["living_space"].to_numpy()
    preds_all_test["Ridge regression"] = (
        np.exp(ridge.predict(test)) * test["living_space"].to_numpy()
    )
    _log("ridge done", t0)

    models: dict[str, RentModel] = {}
    val_mae: dict[str, float] = {}
    for name, text in [("LightGBM", False), ("LightGBM + listing text", True)]:
        m = fit_rent_model(fit_df, es_df, cal_df, text=text)
        models[name] = m
        preds[name] = m.predict(unseen, prepared=True)["rent"].to_numpy()
        preds_all_test[name] = m.predict(test, prepared=True)["rent"].to_numpy()
        es_pred = m.predict(es_df, prepared=True)["rent"].to_numpy()
        val_mae[name] = float(np.mean(np.abs(es_pred - es_df["base_rent"].to_numpy())))
        _log(
            f"{name} done (best iteration {m.info['best_iteration']}, val MAE {val_mae[name]:.1f})",
            t0,
        )

    best = min(val_mae, key=val_mae.get)
    final = models[best]

    rows = []
    for name, p in preds.items():
        rows.append(
            {
                "model": name,
                **evaluate.metrics(y_unseen, p),
                "mae_ci95": list(evaluate.bootstrap_ci(y_unseen, p)),
                "median_ape_ci95": list(evaluate.bootstrap_ci(y_unseen, p, stat="median_ape")),
                "all_feb20_mae_eur": evaluate.metrics(y_test, preds_all_test[name])["mae_eur"],
            }
        )
    text_gain = evaluate.paired_difference_ci(
        y_unseen, preds["LightGBM"], preds["LightGBM + listing text"]
    )

    intervals = final.predict(unseen, prepared=True)
    unseen_eval = unseen.assign(
        pred=intervals["rent"].to_numpy(),
        low=intervals["rent_low"].to_numpy(),
        high=intervals["rent_high"].to_numpy(),
    )
    cov_by_state = (
        unseen_eval.groupby("state")
        .apply(
            lambda g: evaluate.coverage(g["base_rent"], g["low"], g["high"]), include_groups=False
        )
        .round(1)
        .to_dict()
    )
    interval_report = {
        "target_pct": 100 * final.coverage_target,
        "coverage_unseen_pct": evaluate.coverage(y_unseen, unseen_eval["low"], unseen_eval["high"]),
        "median_width_pct_of_rent": float(
            100 * np.median((unseen_eval["high"] - unseen_eval["low"]) / unseen_eval["pred"])
        ),
        "coverage_by_state_pct": cov_by_state,
        "conformal_offset_log": final.conformal_offset,
    }
    _log("evaluation done", t0)

    # How much would a naive random split flatter the same model?
    shuffled = df.sample(frac=1.0, random_state=config.SEED)
    cut = int(0.8 * len(shuffled))
    r_train, r_test = shuffled.iloc[:cut], shuffled.iloc[cut:]
    r_fit, r_es, r_cal = inner_split(r_train)
    leaky = fit_rent_model(r_fit, r_es, r_cal, text=False)
    leaky_mae = evaluate.metrics(
        r_test["base_rent"].to_numpy(), leaky.predict(r_test, prepared=True)["rent"].to_numpy()
    )["mae_eur"]
    honest_mae = next(r["mae_eur"] for r in rows if r["model"] == "LightGBM")
    _log("random-split comparison done", t0)

    report = {
        "protocol": {
            "train_scrapes": train.sort_values("scraped_at")["scrape_label"].unique().tolist(),
            "test_scrape": config.TEST_SCRAPE,
            "n_train": len(train),
            "n_test_all": len(test),
            "n_test_unseen_flats": len(unseen),
        },
        "models": rows,
        "chosen_model": best,
        "chosen_by": "lowest MAE on the early-stopping split (held-out flats, training scrapes)",
        "validation_mae_eur": val_mae,
        "text_feature_gain": text_gain,
        "prediction_interval": interval_report,
        "random_split": {"lightgbm_mae_random_split": leaky_mae, "lightgbm_mae_honest": honest_mae},
        "final_model": final.info | {"uses_text": final.uses_text},
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    evaluate.plot_model_comparison(rows, best, config.FIGURES / "model_comparison.png")
    evaluate.plot_split_effect(honest_mae, leaky_mae, config.FIGURES / "split_effect.png")
    evaluate.plot_error_by_state(unseen_eval, config.FIGURES / "error_by_state.png")
    evaluate.plot_predicted_vs_actual(
        y_unseen, unseen_eval["pred"], config.FIGURES / "predicted_vs_actual.png"
    )

    # The evaluated models never saw Feb 2020. Both variants are refit on all four scrapes with the
    # same settings, so the app predicts at the latest rent level. The app uses the text model only
    # when the user supplies a description: an empty text box is not the same as an ad without a
    # description (those are mostly cheap flats, so "no text" would pull every estimate down).
    full_split = inner_split(df)
    for text, path in [(True, config.MODEL_TEXT), (False, config.MODEL_TABULAR)]:
        shipped = fit_rent_model(*full_split, text=text)
        shipped.info |= {"refit_on": "all scrapes"}
        shipped.save(path)
        _log(f"refit (text={text}) on all data -> {path}", t0)
    unseen.sample(5000, random_state=config.SEED).to_parquet(
        config.MODELS / "shap_sample.parquet", index=False
    )
    print(pd.DataFrame(rows).drop(columns=["mae_ci95", "median_ape_ci95"]).round(3).to_string())
    print(
        json.dumps(
            {k: report[k] for k in ("text_feature_gain", "prediction_interval", "random_split")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
