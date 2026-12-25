"""Checks of the theorems by direct computation, and of the saved results against the shipped panels."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import days  # noqa: E402
import forecast as ev  # noqa: E402
from graphs import correlation_spectrum, ring_spectrum  # noqa: E402
from heat_trace import local_slope  # noqa: E402
from theory import (crossover, evidence_ceiling, evidence_per_day, increment_variance, kappa, law_exponent, law_value,  # noqa: E402
                    local_exponent, mode_variance, theta)


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def random_graph(n, seed, density=0.6):
    """Normalized Laplacian spectrum (nonzero part) of a connected weighted graph without self-loops."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.1, 3.0, (n, n)) * (rng.uniform(size=(n, n)) < density)
    w = np.triu(w, 1)
    w += w.T
    w[np.arange(n - 1), np.arange(1, n)] += 0.1        # a path keeps the graph connected
    w[np.arange(1, n), np.arange(n - 1)] += 0.1
    return correlation_spectrum(w)[1:]


def test_nonzero_eigenvalues_average_more_than_one():
    for seed in range(20):
        lam = random_graph(4 + seed, seed)
        assert lam.mean() == pytest.approx((len(lam) + 1) / len(lam), rel=1e-10)
        assert lam.max() > 1


def test_variance_of_the_increment_of_a_squared_mode():
    rng = np.random.default_rng(0)
    v, rho = 1.7, 0.4
    a = math.sqrt(v) * rng.standard_normal(10**6)
    b = rho * a + math.sqrt(v * (1 - rho**2)) * rng.standard_normal(10**6)
    assert np.var(b * b - a * a) == pytest.approx(4 * v**2 * (1 - rho**2), rel=0.01)


def test_evidence_grows_by_the_same_amount_every_day():
    """The exact divergence of the joint law of n + 1 days equals n times the sum of kappa."""
    lam, s, delta, b0, b1 = random_graph(7, 3), -0.8, 0.7, 1.4, 2.3

    def covariance(beta, n):
        lags = np.abs(np.subtract.outer(np.arange(n + 1), np.arange(n + 1))) * delta
        return [mode_variance(l, s) * np.exp(-l**beta * lags) for l in lam]

    for n in (1, 2, 5):
        total = 0.0
        for c0, c1 in zip(covariance(b0, n), covariance(b1, n)):
            m = np.linalg.solve(c1, c0)
            total += 0.5 * (np.trace(m) - (n + 1) - np.linalg.slogdet(m)[1])
        assert total == pytest.approx(n * evidence_per_day(lam, b0, b1, delta), rel=1e-9)


@pytest.mark.parametrize("beta0,beta1", [(1.5, 1.55), (2.0, 0.7), (0.4, 3.0)])
def test_evidence_per_change_falls_with_the_spacing_and_stays_under_its_ceiling(beta0, beta1):
    lam = random_graph(30, 4, density=0.3)
    spacings = np.logspace(-4, 2, 40)
    values = np.array([evidence_per_day(lam, beta0, beta1, d) for d in spacings])
    top = evidence_ceiling(lam, beta0, beta1)
    assert np.all(np.diff(values) <= 1e-12) and np.all(values <= top * (1 + 1e-9))
    assert values[0] == pytest.approx(top, rel=1e-3)


def test_kappa_is_positive_unless_the_lag_correlations_agree():
    r = np.linspace(0.0, 0.999, 60)
    k = kappa(r[:, None], r[None, :])
    assert np.all(k >= -1e-12)
    assert np.all(np.abs(np.diag(k)) < 1e-12)
    assert np.all(k[~np.eye(60, dtype=bool)] > 0)


def test_exact_power_matches_a_simulation():
    lam = ring_spectrum(64)
    mu, const = days.quadratic_form(lam, 1.5, 1.5, 1.55, 4)
    null = days.log_ratio_paths(lam, 1.5, 1.5, 1.55, 4, np.random.default_rng(1), 20000)[:, -1]
    alt = days.log_ratio_paths(lam, 1.55, 1.5, 1.55, 4, np.random.default_rng(2), 20000)[:, -1]
    tail = days.tail_function(mu, const)
    cut = np.quantile(null, 0.95)
    assert tail(cut) == pytest.approx(0.05, abs=0.006)
    assert days.exact_power(lam, 1.5, 1.55, 4) == pytest.approx(np.mean(alt > cut), abs=0.015)


def test_one_day_has_one_law_and_two_days_do_not():
    lam = ring_spectrum(64)
    for beta in (0.7, 1.5, 3.0):
        assert np.allclose(mode_variance(lam, -0.8), (lam ** ((beta - 0.8) / 2)) ** 2 / (2 * lam**beta), rtol=1e-12)
        assert evidence_per_day(lam, 1.5, beta) > 0 or beta == 1.5


def test_with_jumps_one_day_does_tell_members_apart():
    """A mode driven by compound Poisson jumps of size +-1 has excess kurtosis rate / jump intensity."""
    rng = np.random.default_rng(5)
    intensity, horizon, paths = 2.0, 30.0, 200_000
    for rate in (0.5, 2.0):
        counts = rng.poisson(intensity * horizon, paths)
        owner = np.repeat(np.arange(paths), counts)
        ages = rng.uniform(0, horizon, owner.size)
        y = np.bincount(owner, rng.choice([-1.0, 1.0], owner.size) * np.exp(-rate * ages), paths)
        excess = np.mean(y**4) / np.mean(y**2) ** 2 - 3
        assert excess == pytest.approx(rate / intensity, rel=0.08)


@pytest.mark.parametrize("seed", range(10))
def test_crossover_bounds_on_finite_graphs(seed):
    lam, beta, gamma = random_graph(12, seed), 1.3, 0.2
    taus = np.logspace(-3, 4, 40)
    h = local_exponent(lam, beta, gamma, taus)
    assert np.all(h >= 0.5 * crossover(2 * lam.max() ** beta * taus) - 1e-12)
    assert np.all(h <= 0.5 * crossover(2 * lam.min() ** beta * taus) + 1e-12)


def test_crossover_bounds_are_equalities_on_the_complete_graph():
    lam = correlation_spectrum(np.ones((9, 9)))[1:]
    taus = np.logspace(-2, 2, 9)
    assert np.allclose(local_exponent(lam, 1.6, 0.1, taus), 0.5 * crossover(2 * lam[0] ** 1.6 * taus), rtol=1e-10)


@pytest.mark.parametrize("seed", range(10))
def test_heat_trace_slope_is_confined_and_passes_through_two(seed):
    lam = random_graph(20, seed, density=0.3)
    t, slope = local_slope(lam, 2000)
    ratio = lam.max() / lam.min()
    assert np.all(slope >= 2 / ratio - 1e-9) and np.all(slope <= 2 * ratio + 1e-9)
    assert slope[0] <= 2 + 1e-9 and slope[-1] >= 2 - 1e-9


def test_lower_bound_is_approached_by_complete_bipartite_graphs():
    lows = []
    for m in (10, 100, 600):
        w = np.zeros((2 * m, 2 * m))
        w[:m, m:] = w[m:, :m] = 1
        lam = correlation_spectrum(w)[1:]
        assert lam.max() / lam.min() == pytest.approx(2)
        lows.append(local_slope(lam)[1].min())
    assert lows[0] > lows[1] > lows[2] > 1 and lows[2] < 1.001


def test_upper_bound_is_approached_by_two_weakly_linked_cliques():
    ratios = []
    for m in (10, 100, 600):
        w = np.full((2 * m, 2 * m), 0.3)
        w[:m, :m] = w[m:, m:] = 1
        lam = correlation_spectrum(w)[1:]
        ratios.append(local_slope(lam)[1][-1] / (2 * lam.max() / lam.min()))
    assert ratios[0] < ratios[1] < ratios[2] < 1 and ratios[2] > 0.99


@pytest.mark.parametrize("beta,gamma", [(1.4, 0.3), (1.0, 0.25), (1.2, 0.2)])
def test_plateau_matches_the_law_on_a_large_ring(beta, gamma):
    p = law_exponent(1, beta, gamma)
    assert 0 < p < 0.5
    h = local_exponent(ring_spectrum(10**6), beta, gamma, np.logspace(2.5, 4, 6))
    assert np.all(np.abs(h - p) < 0.012)


def test_outside_the_window_there_is_no_plateau():
    lam = ring_spectrum(10**6)
    assert local_exponent(lam, 1.0, 0.10, np.array([1e2]))[0] > 0.48
    assert local_exponent(lam, 1.0, 0.45, np.array([1e4]))[0] < 0.02


def test_the_constant_of_the_law():
    """N Var(increment) against the formula of the theorem on a ring, whose density near 0 is lam^(-1/2)/(pi sqrt 2)."""
    beta, gamma, tau, lam = 1.4, 0.3, 1e4, ring_spectrum(10**6)
    exact = 10**6 * increment_variance(lam, beta, 2 * gamma - beta, np.array([tau]))[0]
    assert theta(1, beta, gamma) > 0
    assert exact / law_value(1, beta, gamma, tau, 1 / (math.pi * math.sqrt(2))) == pytest.approx(1, abs=0.01)


def test_the_negative_control_has_the_wrong_sign():
    ring = load("negative_control.json")["full_40_sectors"]["geometric"]
    assert ring["ic_impliedH_vs_Hobs"] < -0.5


def test_dimension_estimates_obey_the_bound_and_sit_near_two():
    rows = load("dimension_estimator.json")["rows"]
    assert len(rows) == 5
    for r in rows:
        ratio = r["kappa"]["max"]
        assert 2 / ratio <= r["from_returns"]["min"] and r["from_returns"]["max"] <= 2 * ratio
        assert abs(r["from_returns"]["median"] - 2) < 0.1


@pytest.mark.parametrize("name,rows,sectors", [("us", 865, 11), ("us_new", 823, 11), ("europe", 592, 7)])
def test_panels_hold_derived_statistics_only(name, rows, sectors):
    p = pd.read_csv(ROOT / f"data/panel_{name}.csv")
    assert len(p) == rows and p.sec.nunique() == sectors
    assert not any("ticker" in c.lower() or "price" in c.lower() for c in p)


@pytest.mark.parametrize("name", ["us", "us_new", "europe"])
def test_training_targets_have_ended(name):
    p = pd.read_csv(ROOT / f"data/panel_{name}.csv", parse_dates=["train_end", "target_end"])
    info = p.groupby("fold_id")[["train_end", "target_end"]].first()
    for f in info.index:
        used, every = ev.usable_folds(p, f), ev.usable_folds(p, f, "overlapping")
        recent = ev.usable_folds(p, f, "recent")
        assert (info.target_end[sorted(used)] <= info.train_end[f]).all()
        assert (info.target_end[sorted(every - used)] > info.train_end[f]).all()
        assert len(recent) == len(used) and recent <= every


@pytest.mark.parametrize("labels,gain", [("overlapping", 5.4), ("recent", 5.6), ("known", -0.2)])
def test_main_result_reproduces_from_the_panel(labels, gain):
    """Refit the two models for the main target on the shipped U.S. panel, under each training rule."""
    p = pd.read_csv(ROOT / "data/panel_us.csv")
    sets = {k: v for k, v in ev.build_feature_sets(p.columns).items() if k in ("hybrid", "hybrid_no_grt")}
    alphas = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
    now = ev.evaluate(ev.walk_forward(p, sets, ["next_disp_vol"], 8, "ridge", alphas, labels))
    now = now.set_index("feature_set").fold_mae_mean
    assert 100 * (1 - now["hybrid"] / now["hybrid_no_grt"]) == pytest.approx(gain, abs=0.06)


def test_no_sample_shows_a_gain_with_known_targets():
    for sample in load("timing_correction.json").values():
        assert sample["known"]["next_disp_vol"]["gain_pct_fold_mean"] < 0
        assert sample["declared_rule"]["known"] == "refutes"
