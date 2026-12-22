#!/usr/bin/env python3
"""Fix 1 — simulation-based calibration of Z_cons.

The studentized consistency statistic is badly over-dispersed as a Gaussian test (empirical size 0.62
at nominal 5%, SD 9.7). We replace the Gaussian reference with a Monte-Carlo reference: for each regime
cell (N, d_s) that brackets the empirical panel we simulate many CORRECTLY-SPECIFIED modal-OU panels,
run the EXACT v27 pipeline (Ledoit-Wolf correlation -> heat_ds d_s -> est_H_3m roughness -> circular
block-bootstrap sigma_null -> Z = resid/sigma_null), and tabulate the empirical null percentiles. The
table is the deliverable: a lookup indexed by (N, d_s) giving the calibrated two-sided critical values.

We report, on held-out simulations: (i) the raw Gaussian size (reproducing the 0.62 problem), (ii) the
MC-calibrated size (-> 5% by construction), (iii) the calibrated 95% CI coverage (-> 95%), and (iv) the
calibrated POWER against misspecified panels (off-canonical-slice modal-OU and a structureless factor
model). All estimators are imported verbatim from grt_spde_validation.py, so the calibration applies to
the actual empirical pipeline, not a re-implementation."""
import os, sys, json, time
import numpy as np, pandas as pd

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
sys.path.insert(0, os.path.join(_ROOT, "pipeline"))
from grt_spde_validation import (ring_eig_full, ring_laplacian_eigs, normalized_from_combinatorial,
                                 simulate_modal_field, heat_ds, _sector_consistency_and_target,
                                 factor_model_returns, H_pred, validity_window)

# ---- exact 2D-torus eigenbasis as Kronecker of 1D ring eigenpairs (d_s = 2) ----
def torus2d_eig_full(L):
    ev1, U1 = ring_eig_full(L)                      # combinatorial 1D eigenpairs
    # 2D combinatorial eigenvalues = ev_i + ev_j ; eigenvectors = U1[:,i] kron U1[:,j]
    evs, vecs = [], []
    for i in range(L):
        for j in range(L):
            evs.append(ev1[i] + ev1[j])
            vecs.append(np.kron(U1[:, i], U1[:, j]))
    evs = np.array(evs); U = np.array(vecs).T
    order = np.argsort(evs)
    return evs[order], U[:, order]

def gamma_for_H(d_s, H, beta=1.0):
    # H = 1-(d_s+8g)/(4b) -> g = (4b(1-H)-d_s)/8
    return (4.0 * beta * (1.0 - H) - d_s) / 8.0

# ---- regime cells bracketing the empirical panel: d_s in {1,2}, N in {25,49}, H in {0.05,0.15,0.25} ----
CELLS = []
for (gname, d_s, sizes) in [("ring", 1.0, [25, 49]), ("torus2d", 2.0, [25, 49])]:
    for N in sizes:
        for H in [0.05, 0.15]:
            g = gamma_for_H(d_s, H, 1.0)
            lo, hi = validity_window(d_s, g)
            if lo < 1.0 < hi:                       # beta=1 must be in the convergence window
                CELLS.append(dict(graph=gname, d_s=d_s, N=N, beta=1.0, gamma=g, H_true=H))

W = 504           # estimation window = v27 train window
N_NULL = 100      # correctly-specified panels per cell
N_ALT = 50        # misspecified panels per cell (power)
N_BOOT = 12
T_SIM = 2 * W + 60

def graph_basis(gname, N):
    if gname == "ring":
        eigc, U = ring_eig_full(N); lam = np.sort(np.maximum(eigc / 2.0, 0.0)); return lam, U[:, 1:]
    L = int(round(np.sqrt(N))); eigc, U = torus2d_eig_full(L)
    lam = np.sort(np.maximum(eigc / 4.0, 0.0)); return lam, U[:, 1:]

def z_from_panel(X_full, lam, beta):
    rec = _sector_consistency_and_target(X_full, lam, beta, W, n_boot=N_BOOT)
    if rec is None or not np.isfinite(rec.get("resid", np.nan)) or not (rec.get("sig_null", 0) or 0) > 1e-9:
        return None
    return rec["resid"] / rec["sig_null"], rec["d_hat"]

t0 = time.time(); rows, summary = [], []
print(f"[calib] {len(CELLS)} cells, N_NULL={N_NULL}, N_ALT={N_ALT}, W={W}", flush=True)
for ci, c in enumerate(CELLS):
    lam, U_nz = graph_basis(c["graph"], c["N"])
    # ---- correctly-specified null: Z and d_hat ----
    Zn, dhat = [], []
    for s in range(N_NULL):
        rng = np.random.default_rng(100000 + 1000 * ci + s)
        _, Y = simulate_modal_field(lam, c["beta"], c["gamma"], 1.0, T_SIM, 1.0, rng, 3000,
                                    return_modes_only=False)
        X = Y[:2 * W] @ U_nz.T
        zz = z_from_panel(X, lam, c["beta"])
        if zz is not None: Zn.append(zz[0]); dhat.append(zz[1])
    Zn = np.array(Zn)
    if len(Zn) < 20:
        print(f"[calib] cell {ci} ({c['graph']} N={c['N']} H={c['H_true']}) too few sims ({len(Zn)})", flush=True)
        continue
    # split-sample: build table on first half, validate size/coverage on second half
    half = len(Zn) // 2; build, hold = Zn[:half], Zn[half:]
    qs = {q: float(np.percentile(build, q)) for q in [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]}
    lo_cv, hi_cv = qs[2.5], qs[97.5]                # calibrated two-sided 5% critical values
    raw_size = float(np.mean(np.abs(hold) > 1.96))                  # Gaussian reference (the problem)
    cal_size = float(np.mean((hold < lo_cv) | (hold > hi_cv)))      # MC reference (held-out)
    cal_cov = float(np.mean((hold >= lo_cv) & (hold <= hi_cv)))
    # ---- power: off-slice modal-OU (H shifted by +0.20 off canonical) and factor model ----
    g_alt = gamma_for_H(c["d_s"], min(0.45, c["H_true"] + 0.20), 1.0)
    rej_offslice, n_off = 0, 0
    for s in range(N_ALT):
        rng = np.random.default_rng(300000 + 1000 * ci + s)
        _, Y = simulate_modal_field(lam, c["beta"], g_alt, 1.0, T_SIM, 1.0, rng, 3000,
                                    return_modes_only=False)
        X = Y[:2 * W] @ U_nz.T
        zz = z_from_panel(X, lam, c["beta"])
        if zz is not None:
            n_off += 1; rej_offslice += int((zz[0] < lo_cv) or (zz[0] > hi_cv))
    rej_factor, n_fac = 0, 0
    for s in range(N_ALT):
        rng = np.random.default_rng(500000 + 1000 * ci + s)
        X = factor_model_returns(c["N"], 2 * W, int(rng.integers(1, 4)), rng, float(rng.uniform(0.6, 1.6)))
        zz = z_from_panel(X, None, None)
        if zz is not None:
            n_fac += 1; rej_factor += int((zz[0] < lo_cv) or (zz[0] > hi_cv))
    rows.append(dict(graph=c["graph"], d_s=c["d_s"], N=c["N"], H_true=c["H_true"],
                     d_s_hat_med=float(np.median(dhat)), n_null=len(Zn), z_sd=float(np.std(Zn)),
                     **{f"p{q}": qs[q] for q in qs},
                     raw_gaussian_size=raw_size, calibrated_size=cal_size, calibrated_cov95=cal_cov,
                     power_offslice=(rej_offslice / n_off if n_off else np.nan),
                     power_factor=(rej_factor / n_fac if n_fac else np.nan)))
    print(f"[calib] {c['graph']:7s} N={c['N']:3d} H={c['H_true']:.2f}  Zsd={np.std(Zn):5.1f}  "
          f"rawsize={raw_size:.2f} calsize={cal_size:.2f} cov={cal_cov:.2f}  "
          f"pow_off={rows[-1]['power_offslice']:.2f} pow_fac={rows[-1]['power_factor']:.2f}  "
          f"[{ci+1}/{len(CELLS)} {time.time()-t0:.0f}s]", flush=True)

tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(_RES, "zcons_calibration_table.csv"), index=False)
agg = dict(
    n_cells=len(tab),
    raw_gaussian_size_mean=float(tab["raw_gaussian_size"].mean()),
    calibrated_size_mean=float(tab["calibrated_size"].mean()),
    calibrated_cov95_mean=float(tab["calibrated_cov95"].mean()),
    power_offslice_mean=float(tab["power_offslice"].mean()),
    power_factor_mean=float(tab["power_factor"].mean()),
    z_sd_range=[float(tab["z_sd"].min()), float(tab["z_sd"].max())],
)
json.dump({"summary": agg, "cells": rows}, open(os.path.join(_RES, "zcons_calibration.json"), "w", encoding="utf-8", newline="\n"), indent=2)
print("\n[calib] SUMMARY:", json.dumps(agg, indent=2), flush=True)
print(f"[calib] table -> results/zcons_calibration_table.csv ({len(tab)} cells), elapsed {time.time()-t0:.0f}s", flush=True)
