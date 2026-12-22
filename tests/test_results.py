"""Checks of the theory by direct computation, and of the saved results against the shipped panel."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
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


def test_saved_replication_verdicts():
    us, eu = load("replication_result.json"), load("replication_result_europe.json")
    assert us["verdict"] == "MIXED" and us["primary"]["p_twoway"] > 0.10
    assert eu["verdict"] == "CORROBORATES" and eu["primary"]["p_twoway"] < 0.01


def test_panel_holds_derived_statistics_only():
    with open(ROOT / "data" / "panel_us.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 865
    assert not any("ticker" in c.lower() or "price" in c.lower() for c in rows[0])


def test_primary_gain_reproduces_from_the_panel():
    """Refit the two models for the primary target on the shipped panel."""
    import pandas as pd
    import evaluate_panel as ev

    panel = pd.read_csv(ROOT / "data" / "panel_us.csv")
    sets = {k: v for k, v in ev.build_feature_sets(panel.columns).items() if k in ("hybrid", "hybrid_no_grt")}
    alphas = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
    now = ev.evaluate(ev.walk_forward(panel, sets, ["next_disp_vol"], 8, "ridge", alphas)).set_index("feature_set")
    saved = pd.read_csv(ROOT / "results/repro/summary.csv")
    saved = saved[saved.target == "next_disp_vol"].set_index("feature_set")
    for k in sets:
        assert now.fold_mae_mean[k] == pytest.approx(saved.fold_mae_mean[k], rel=1e-6)
    gain = 1 - now.fold_mae_mean["hybrid"] / now.fold_mae_mean["hybrid_no_grt"]
    assert gain == pytest.approx(0.054, abs=0.001)
