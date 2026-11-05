import numpy as np

from rentpred import evaluate, stats
from tests.conftest import TRUE_EFFECTS


def test_hedonic_recovers_known_effects(listings):
    table, index, meta = stats.hedonic(listings)
    for raw_name, term in [
        ("balcony", "balcony"),
        ("hasKitchen", "fitted_kitchen"),
        ("lift", "lift"),
    ]:
        true_pct = 100 * (np.exp(TRUE_EFFECTS[raw_name]) - 1)
        est = table.loc[term, "pct"]
        assert abs(est - true_pct) < 1.5, (term, est, true_pct)
    assert meta["n_obs"] == len(listings)


def test_rent_index_follows_trend(listings):
    _, index, _ = stats.hedonic(listings)
    assert index["index"].iloc[0] == 100
    # synthetic trend: +3.9% from Sep18 to Feb20
    assert 102 < index["index"].iloc[-1] < 106
    assert (index["ci_low"] <= index["index"]).all() and (index["index"] <= index["ci_high"]).all()


def test_east_west_gap_direction(listings):
    gap = stats.east_west(listings, n_boot=100)
    assert gap["median_ratio"] < 1  # Leipzig is cheaper than the western cities
    lo, hi = gap["median_ratio_ci95"]
    assert lo <= gap["median_ratio"] <= hi
    assert gap["p_east_cheaper"] > 0.5


def test_metrics_and_bootstrap():
    y = np.array([500.0, 800.0, 1200.0, 650.0])
    perfect = evaluate.metrics(y, y)
    assert perfect["mae_eur"] == 0 and perfect["r2"] == 1
    pred = y * 1.1
    m = evaluate.metrics(y, pred)
    assert np.isclose(m["median_ape_pct"], 10)
    lo, hi = evaluate.bootstrap_ci(y, pred, n_boot=200)
    assert lo <= m["mae_eur"] <= hi
    assert evaluate.coverage(y, y * 0.9, y * 1.1) == 100
