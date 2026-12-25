"""Size of the consistency statistic, against a normal reference and against simulated critical values.

The statistic is (measured roughness - predicted roughness) / block-bootstrap standard error. For each of eight
designs (number of stocks, spectral dimension) this module simulates panels in which the model is true, runs the
full estimation, takes critical values from half of the panels and measures the rejection rate on the other half.
It also records power against two misspecified models. Long run. Writes results/zcons_calibration.json and
results/zcons_calibration_table.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from consistency import factor_returns, window_statistics
from graphs import lattice_basis, ring_basis
from simulate import modal_field
from theory import theta

ROOT = Path(__file__).resolve().parents[1]
WINDOW, N_NULL, N_ALT, N_BOOT = 504, 100, 50, 12
DAYS = 2 * WINDOW + 60


def gamma_for(ds, h, beta=1.0):
    return (4.0 * beta * (1.0 - h) - ds) / 8.0


def cells():
    out = []
    for graph, ds in (("ring", 1.0), ("torus2d", 2.0)):
        for n in (25, 49):
            for h in (0.05, 0.15):
                gamma = gamma_for(ds, h)
                if 0 < theta(ds, 1.0, gamma) < 0.5:
                    out.append(dict(graph=graph, d_s=ds, N=n, beta=1.0, gamma=gamma, H_true=h))
    return out


def basis(graph, n):
    """Normalized Laplacian eigenvalues (with the zero) and the eigenvectors of the nonzero ones."""
    if graph == "ring":
        eig, vec = ring_basis(n)
        lam = np.sort(np.maximum(eig / 2.0, 0.0))
    else:
        lam, vec = lattice_basis(2, int(round(np.sqrt(n))))
        lam = np.sort(np.maximum(lam, 0.0))
    return lam, vec[:, 1:]


def statistic(x):
    rec = window_statistics(x, WINDOW, n_boot=N_BOOT)
    if rec is None or not np.isfinite(rec.get("resid", np.nan)) or not (rec.get("sig_null", 0) or 0) > 1e-9:
        return None
    return rec["resid"] / rec["sig_null"], rec["d_hat"]


def main(verbose=True):
    rows = []
    for ci, c in enumerate(cells()):
        lam, vec = basis(c["graph"], c["N"])
        z_null, d_hat = [], []
        for s in range(N_NULL):
            rng = np.random.default_rng(100000 + 1000 * ci + s)
            y = modal_field(lam, c["beta"], c["gamma"], 1.0, DAYS, rng, 3000)
            z = statistic(y[: 2 * WINDOW] @ vec.T)
            if z is not None:
                z_null.append(z[0])
                d_hat.append(z[1])
        z_null = np.array(z_null)
        if len(z_null) < 20:
            continue
        half = len(z_null) // 2
        build, hold = z_null[:half], z_null[half:]
        qs = {q: float(np.percentile(build, q)) for q in [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]}
        low, high = qs[2.5], qs[97.5]
        g_alt = gamma_for(c["d_s"], min(0.45, c["H_true"] + 0.20))
        off, fac = [], []
        for s in range(N_ALT):
            rng = np.random.default_rng(300000 + 1000 * ci + s)
            y = modal_field(lam, c["beta"], g_alt, 1.0, DAYS, rng, 3000)
            z = statistic(y[: 2 * WINDOW] @ vec.T)
            if z is not None:
                off.append(z[0] < low or z[0] > high)
        for s in range(N_ALT):
            rng = np.random.default_rng(500000 + 1000 * ci + s)
            x = factor_returns(c["N"], 2 * WINDOW, int(rng.integers(1, 4)), rng, float(rng.uniform(0.6, 1.6)))
            z = statistic(x)
            if z is not None:
                fac.append(z[0] < low or z[0] > high)
        rows.append(dict(graph=c["graph"], d_s=c["d_s"], N=c["N"], H_true=c["H_true"],
                         d_s_hat_med=float(np.median(d_hat)), n_null=len(z_null), z_sd=float(np.std(z_null)),
                         **{f"p{q}": qs[q] for q in qs},
                         raw_gaussian_size=float(np.mean(np.abs(hold) > 1.96)),
                         calibrated_size=float(np.mean((hold < low) | (hold > high))),
                         calibrated_cov95=float(np.mean((hold >= low) & (hold <= high))),
                         power_offslice=float(np.mean(off)) if off else float("nan"),
                         power_factor=float(np.mean(fac)) if fac else float("nan")))
        if verbose:
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/zcons_calibration_table.csv", index=False)
    summary = dict(n_cells=len(table),
                   raw_gaussian_size_mean=float(table["raw_gaussian_size"].mean()),
                   calibrated_size_mean=float(table["calibrated_size"].mean()),
                   calibrated_cov95_mean=float(table["calibrated_cov95"].mean()),
                   power_offslice_mean=float(table["power_offslice"].mean()),
                   power_factor_mean=float(table["power_factor"].mean()),
                   z_sd_range=[float(table["z_sd"].min()), float(table["z_sd"].max())])
    with open(ROOT / "results/zcons_calibration.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"summary": summary, "cells": rows}, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
