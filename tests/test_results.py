"""Checks of the theory by direct computation, and of the saved results against the shipped panel."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import evaluate_panel as ev  # noqa: E402
from exact_law import local_exponent, predicted, ring_eigenvalues  # noqa: E402


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("beta,gamma", [(1.4, 0.3), (1.0, 0.25), (1.2, 0.2)])
def test_plateau_matches_the_law_on_a_large_ring(beta, gamma):
    p = predicted(beta, gamma)
    assert 0 < p < 0.5
    h = local_exponent(ring_eigenvalues(10**6), beta, gamma, np.logspace(2.5, 4, 10))
    assert np.all(np.abs(h - p) < 0.012)


def test_outside_the_window_there_is_no_plateau():
    lam = ring_eigenvalues(10**6)
    assert local_exponent(lam, 1.0, 0.10, np.array([1e2]))[0] > 0.48
    assert local_exponent(lam, 1.0, 0.45, np.array([1e4]))[0] < 0.02


def test_same_covariance_different_roughness():
    """Two members of the family share every modal variance but forget at different rates."""
    lam, tau = ring_eigenvalues(10**5), np.array([1e3])
    variance_exponent = 2 * 0.3 - 1.4
    h = []
    for beta in (1.4, 1.1):
        gamma = (variance_exponent + beta) / 2
        assert np.allclose(lam ** (2 * gamma - beta), lam**variance_exponent, rtol=1e-12)
        h.append(local_exponent(lam, beta, gamma, tau)[0])
    assert abs(h[0] - h[1]) > 0.05


def test_the_negative_control_has_the_wrong_sign():
    ring = load("negative_control.json")["full_40_sectors"]["geometric"]
    assert ring["ic_impliedH_vs_Hobs"] < -0.5


def test_the_constant_of_the_law():
    """V(tau) = N Var(increment) against the formula in Theorem 1, for a ring (density of eigenvalues 1/(pi sqrt(lam(2 - lam))))."""
    beta, gamma, tau, lam = 1.4, 0.3, 1e4, ring_eigenvalues(10**6)
    theta = 1 - (1 + 8 * gamma) / (4 * beta)
    exact = np.mean(lam ** (4 * gamma - 2 * beta) * (1 - np.exp(-2 * lam**beta * tau)))
    ell = 1 / (math.pi * math.sqrt(2))
    formula = 2 ** (2 * theta) * math.gamma(1 - 2 * theta) / (2 * theta * beta) * tau ** (2 * theta) * ell
    assert exact / formula == pytest.approx(1, abs=0.01)


def test_dimension_estimates_obey_the_bound_and_sit_near_two():
    rows = load("dimension_estimator.json")["rows"]
    assert len(rows) == 5
    for r in rows:
        kappa = r["kappa"]["max"]
        assert 2 / kappa <= r["from_returns"]["min"] and r["from_returns"]["max"] <= 2 * kappa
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
    now = ev.evaluate(ev.walk_forward(p, sets, ["next_disp_vol"], 8, "ridge", alphas, labels)).set_index("feature_set").fold_mae_mean
    saved = load("timing_correction.json")["us"][labels]["next_disp_vol"]
    assert now["hybrid"] == pytest.approx(saved["mae_full"], rel=1e-4)
    assert 100 * (1 - now["hybrid"] / now["hybrid_no_grt"]) == pytest.approx(gain, abs=0.06)


def test_no_sample_shows_a_gain_with_known_targets():
    for sample in load("timing_correction.json").values():
        assert sample["known"]["next_disp_vol"]["gain_pct_fold_mean"] < 0
        assert sample["declared_rule"]["known"] == "refutes"
