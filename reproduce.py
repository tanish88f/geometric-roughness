#!/usr/bin/env python3
"""Rerun every computation behind the paper and check the numbers it prints.

    python reproduce.py          a few minutes: theory, simulations, forecasts, table and figures
    python reproduce.py --slow   also the negative control (about 7 minutes) and the size study (hours)

Each line compares a number of the paper with the value computed now. The exit code is 1 if any line fails.
Prices are not redistributed, so two things cannot be rerun from these files alone: the test of the modes on
equity residuals, whose saved output is checked here, and the building of the sector panels, which are inputs.
replication/ downloads prices, rebuilds the second and third panels and reruns the test of the modes. The ticker
list of the main sample is not part of the repository.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import days  # noqa: E402
import dimension  # noqa: E402
import figures  # noqa: E402
import forecast  # noqa: E402
import timing  # noqa: E402
import two_routes  # noqa: E402
from graphs import ring_spectrum  # noqa: E402
from theory import fisher_ceiling, law_value, local_exponent, theta  # noqa: E402

FAILED = []


def check(name, value, paper, tol):
    ok = bool(np.all(np.abs(np.asarray(value, float) - np.asarray(paper, float)) <= tol))
    if not ok:
        FAILED.append(name)
    shown = ", ".join(f"{v:.4g}" for v in np.atleast_1d(np.asarray(value, float)))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {shown}")


def saved(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def step(text):
    print(f"\n[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def law():
    step("The roughness law on large rings")
    lam = ring_spectrum(10**6)
    check("theta at beta=1.4, gamma=0.3", theta(1, 1.4, 0.3), 0.393, 5e-4)
    check("local exponent at lag 0.01", local_exponent(lam, 1.4, 0.3, np.array([1e-2])), 0.496, 5e-4)
    check("local exponent at lags 100 and 10000", local_exponent(lam, 1.4, 0.3, np.array([1e2, 1e4])), [0.3915, 0.3915], 1e-3)
    for (b, g), paper in (((1.4, 0.3), 0.997), ((1.0, 0.25), 1.000)):
        exact = np.sum(lam ** (4 * g - 2 * b) * -np.expm1(-2 * lam**b * 1e4)) / 10**6
        check(f"exact sum over formula, beta={b}, gamma={g}, lag 10000",
              exact / law_value(1, b, g, 1e4, 1 / (math.pi * math.sqrt(2))), paper, 5e-4)


def days_law():
    step("Evidence per day and the likelihood-ratio test")
    out = days.main(verbose=False)
    k = {(r["beta0"], r["beta1"]): r for r in out["pairs"]}
    check("K for beta 1.5 against 1.6, 1.55, 1.52, 1.51",
          [k[(1.5, b)]["K01"] for b in (1.6, 1.55, 1.52, 1.51)], [2.317, 0.530, 0.0805, 0.0198], [5e-4, 5e-4, 5e-5, 5e-5])
    check("changes needed for 95% power at 5% size: 1.5 against 1.6, 1.55, 1.52, 1.51",
          [math.ceil(k[(1.5, b)]["changes_needed_at_least"]) for b in (1.6, 1.55, 1.52, 1.51)], [2, 6, 36, 139], 0)
    power = {r["n"]: r["power"] for r in out["power_curve"]}
    check("exact power of the likelihood-ratio test after 6, 11 and 12 changes",
          [power[6], power[11], power[12]], [0.7676, 0.9477, 0.9620], 5e-4)
    top = out["ceiling"]
    check("most evidence per change at any spacing, 1.5 against 1.55", top["K01"], 0.5574, 5e-5)
    check("fewest changes at any spacing", math.ceil(top["changes_needed_at_least"]), 6, 0)
    check("power never above the Kullback-Leibler bound",
          all(r["power"] <= r["bound"] for r in out["power_curve"]), 1, 0)


def information():
    lam = ring_spectrum(256)
    values = []
    for b in (1.2, 1.5, 2.0, 3.0):
        r = np.exp(-lam**b)
        values.append(np.sum((1 + r * r) * (r * lam**b * np.log(lam)) ** 2 / (1 - r * r) ** 2))
    check("Fisher information per day, beta 1.2, 1.5, 2, 3", values, [386, 390, 392, 394], 0.6)
    top = fisher_ceiling(lam)
    check("Fisher information: ceiling, and the share reached at daily spacing (lowest, highest)",
          [top, min(values) / top, max(values) / top], [412, 0.94, 0.96], [0.6, 5e-3, 5e-3])


def routes():
    step("Two routes to beta (200 panels per case)")
    out = two_routes.main(verbose=False)
    c = {(x["beta"], x["days"]): x for x in out["cases"]}
    betas = (1.2, 1.5, 2.0, 3.0)
    check("sd of modes estimate, covariance known, 504 days",
          [c[b, 504]["modes_known_covariance"]["sd"] for b in betas], [0.0022, 0.0024, 0.0023, 0.0022], 3e-4)
    check("RMSE of modes estimate, graph only, 504 days",
          [c[b, 504]["modes"]["rmse"] for b in betas], [0.013, 0.015, 0.020, 0.033], 2e-3)
    check("median dispersion estimate, 504 days",
          [c[b, 504]["dispersion"]["median"] for b in betas], [1.38, 1.63, 2.21, 3.17], 2e-2)
    check("median dispersion estimate, 5040 days",
          [c[b, 5040]["dispersion"]["median"] for b in betas], [1.34, 1.58, 2.12, 3.23], 2e-2)
    check("RMSE of dispersion estimate, 504 days",
          [c[b, 504]["dispersion"]["rmse"] for b in betas], [0.27, 0.30, 0.47, 0.83], 1e-2)
    check("dispersion estimate with infinite data, same lags",
          [c[b, 504]["population"]["beta"] for b in betas], [1.33, 1.56, 2.10, 3.20], 5e-3)
    check("population exponent over lags 1 to 40",
          [c[b, 504]["population"]["H"] for b in betas], [0.415, 0.352, 0.262, 0.172], 5e-4)
    cov = [c[b, d]["dispersion"]["interval_coverage"] for d in (504, 5040) for b in betas]
    check("coverage of 95% bootstrap intervals for H (lowest, highest)", [min(cov), max(cov)],
          [0.155, 0.770], 2e-2)


def heat_trace():
    step("The heat-trace estimate of the dimension")
    out = dimension.main(verbose=False)["rows"]
    check("medians from returns, lattices of dimension 1, 2, 3",
          [r["from_returns"]["median"] for r in out[:3]], [2.05, 2.01, 1.96], 5e-3)
    check("medians from returns, one and three factors", [r["from_returns"]["median"] for r in out[3:]], [2.00, 2.08], 5e-3)
    check("same estimator on the true lattices", [r["from_true_graph"] for r in out[:3]], [1.10, 2.51, 1.65], 5e-3)
    check("median kappa (lowest, highest) and largest kappa",
          [min(r["kappa"]["median"] for r in out), max(r["kappa"]["median"] for r in out), max(r["kappa"]["max"] for r in out)],
          [1.15, 1.47, 1.52], 5e-3)
    p = pd.read_csv(ROOT / "data/panel_us.csv")
    check("sector windows of the main sample", len(p), 865, 0)
    check("share of dimension estimates in [1.95, 2.02]", p.dr.between(1.95, 2.02).mean(), 0.91, 5e-3)
    check("stocks per sector (smallest, largest)", [p.n_stocks.min(), p.n_stocks.max()], [15, 42], 0)
    check("share of windows with 1/2 - d/4 below zero", (p.dr > 2).mean(), 0.19, 5e-3)
    check("median fitted correction and median measured roughness",
          [((p.c + p.a / np.sqrt(p.N)) / 4).median(), p.H_obs.median()], [0.047, 0.050], 5e-4)


def forecasts():
    step("Forecasts with and without unfinished targets")
    out = timing.main(verbose=False)
    target = "next_disp_vol"
    samples = ("us", "us_new", "europe")
    check("gain, old rule", [out[s]["overlapping"][target]["gain_pct_fold_mean"] for s in samples], [5.4, 0.0, 6.7], 5e-2)
    check("gain, latest dates (control)", [out[s]["recent"][target]["gain_pct_fold_mean"] for s in samples],
          [5.6, -0.1, 5.9], 5e-2)
    check("gain, known targets only", [out[s]["known"][target]["gain_pct_fold_mean"] for s in samples],
          [-0.2, -3.4, -3.7], 5e-2)
    check("one-sided p-values, known targets", [out[s]["known"][target]["geometry"]["p_by_date_and_sector"] for s in samples],
          [0.53, 0.80, 0.80], 5e-3)
    worse = sum(r["gain_pct_fold_mean"] < 0 for s in samples for r in out[s]["known"].values())
    check("cases (of 21) in which the geometry block makes the forecast worse", worse, 20, 0)
    check("full model against last value, known targets", [out[s]["known"][target]["full_vs_last_value"]["gain_pct"]
                                                         for s in samples], [-9.1, -21.5, -40.3], 5e-2)
    check("full model against last value, main sample, old rule",
          out["us"]["overlapping"][target]["full_vs_last_value"]["gain_pct"], 24, 0.5)
    sizes = []
    for s, name in zip(samples, ("panel_us", "panel_us_new", "panel_europe")):
        p = pd.read_csv(ROOT / f"data/{name}.csv")
        sets = forecast.build_feature_sets(p.columns)
        sizes.append((len(sets["hybrid_no_grt"]), len(sets["grt"])))
    check("baseline features and geometry features, three samples", np.array(sizes).ravel(), [27, 15, 27, 13, 27, 13], 0)
    p = pd.read_csv(ROOT / "data/panel_us.csv")
    per_date = p.groupby("fold_id").n_stocks.sum()
    check("forecast dates, stocks per date (fewest, most)", [p.fold_id.nunique(), per_date.min(), per_date.max()], [83, 262, 320], 0)


def saved_results(slow):
    step("Negative control and size study" + ("" if slow else " (saved results; rerun with --slow)"))
    if slow:
        import negative_control
        import statistic_size
        negative_control.main(verbose=False)
        statistic_size.main(verbose=False)
    nc = saved("negative_control.json")["full_40_sectors"]["geometric"]
    check("rank correlation of 1/2 - d/4 with measured roughness, ring sectors", nc["ic_impliedH_vs_Hobs"], -0.71, 5e-3)
    t = pd.read_csv(ROOT / "results/zcons_calibration_table.csv")
    check("rejection at nominal 5%, normal reference (lowest, highest)",
          [t.raw_gaussian_size.min(), t.raw_gaussian_size.max()], [0.22, 0.88], 5e-3)
    check("rejection with simulated critical values (lowest, highest)",
          [t.calibrated_size.min(), t.calibrated_size.max()], [0.0, 0.18], 5e-3)
    step("The modes in equity residuals (saved results; prices are needed to rerun)")
    g = saved("generative_diagnostics.json")
    check("windows, median R^2 of rate and noise laws", [g["n_windows"], g["AR_OU_fit_r2_median"], g["gamma_fit_r2_median"]],
          [132, 0.07, 0.06], 5e-3)
    check("share of dependent mode pairs, low and high frequencies",
          [g["crossmode_dep_lowfreq_median"], g["crossmode_dep_highfreq_median"]], [0.86, 0.89], 5e-3)
    s = saved("slice_vs_map.json")
    check("windows inverted and median beta", [s["n_folds"], s["beta_map_median"]], [4, -4.4], 5e-2)


def main():
    slow = "--slow" in sys.argv[1:]
    law()
    days_law()
    information()
    routes()
    heat_trace()
    forecasts()
    saved_results(slow)
    step("Table and figures")
    figures.main()
    print(f"\n{'ALL CHECKS PASS' if not FAILED else f'{len(FAILED)} CHECK(S) FAILED: ' + '; '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
