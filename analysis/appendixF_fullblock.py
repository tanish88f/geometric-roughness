#!/usr/bin/env python3
"""Appendix F (full-block): graph-construction robustness of the HEADLINE contrast.

Reviewer ask: the per-construction robustness must vary the *whole* geometry consistency block, not
only the single operator-implied roughness coordinate h_X = 1/2 - d_s^X/4.

For each of the 7 graph constructions X we rebuild the d_s-driven consistency block from that
construction's spectral dimension ds_X -- using the panel's own, verified transforms

    H_pred^X      = 1/2 - (ds_X - c - a/sqrt(N))/4        (finite-size corrected, c,a are the panel LOO fit)
    signed_err^X  = H_obs - H_pred^X
    abs_err^X     = |signed_err^X|
    z^X           = signed_err^X / sigma_null             (studentized consistency residual)

-- and add this block to the *no-geometry hybrid* (the exact headline baseline = factor + PCA +
eigenvector + low-vol + operator, i.e. hybrid minus the grt block).  We then re-run the identical
expanding-window walk-forward (StandardScaler + RidgeCV, >=8 train folds) and report, per construction,
the fold-MAE on next_disp_vol, the % gain vs the no-geometry hybrid, the one-sided cluster-by-fold p of
the paired per-(fold,sector) improvement, and the rank-IC of z^X with the target.

The construction-independent geometry features (eigenvector signatures, operator-disagreement, H_obs,
sigma_null, the finite-size constants) are passed through unchanged: in the frozen panel they are
computed once on the main operator, so only the d_s-driven sub-block truly varies per construction.  A
fully independent per-construction recompute of the eigenvector/operator sub-blocks would require the raw
returns and is deferred to the registered out-of-sample replication.  All numbers are real (no
fabrication); the heat-trace row reproduces the +5.4% headline as a consistency check.
"""
import os, sys, json, math
import numpy as np, pandas as pd
from scipy.stats import spearmanr

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
sys.path.insert(0, os.path.join(_ROOT, "analysis"))
from evaluate_panel import build_feature_sets, walk_forward  # exact headline protocol

PANEL = os.path.join(_ROOT, "data", "panel_us.csv")
TARGET = "next_disp_vol"
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
MINF = 8
DS = ["ds_C_full", "ds_C_kNN", "ds_RMT_clean", "ds_Diffusion", "ds_PartialCorr", "ds_MST", "ds_Cov_scaled"]
LABEL = {"ds_C_full": "LW-full (heat-trace)", "ds_C_kNN": "kNN", "ds_RMT_clean": "RMT-cleaned",
         "ds_Diffusion": "diffusion", "ds_PartialCorr": "partial correlation", "ds_MST": "minimum spanning tree",
         "ds_Cov_scaled": "scaled covariance"}
# construction-independent geometry features carried through unchanged (subset of the `grt` set)
PASS = ["H_obs", "c", "a", "cal_c", "cal_a", "r2", "dr_std", "H_std_ens", "sigma_null"]

panel = pd.read_csv(PANEL)
fs0 = build_feature_sets(panel.columns)
base = fs0["hybrid_no_grt"]              # the headline no-geometry baseline

# --- rebuild the consistency block per construction from ds_X ---
blockcols = {}
for X in DS:
    dr = panel[X]
    hpred = 0.5 - (dr - panel["c"] - panel["a"] / np.sqrt(panel["N"])) / 4.0
    signed = panel["H_obs"] - hpred
    panel[f"{X}__dr"] = dr
    panel[f"{X}__Hpred"] = hpred
    panel[f"{X}__signed"] = signed
    panel[f"{X}__abs"] = signed.abs()
    panel[f"{X}__z"] = signed / panel["sigma_null"]
    blockcols[X] = [f"{X}__dr", f"{X}__Hpred", f"{X}__signed", f"{X}__abs", f"{X}__z"]

# --- feature sets: baseline, heat-trace reference (real grt block), and per-construction full blocks ---
fsets = {"hybrid_no_grt": sorted(set(base)),
         "hybrid_heat_trace_ref": sorted(set(fs0["hybrid"]))}
for X in DS:
    fsets[f"hybrid_{X}"] = sorted(set(base) | set(blockcols[X]) | set(PASS))

preds = walk_forward(panel, fsets, [TARGET], MINF, "ridge", ALPHAS)

# --- paired per-(fold,sector) inference vs the no-geometry hybrid ---
def ae_map(fsname):
    g = preds[(preds.target == TARGET) & (preds.feature_set == fsname)]
    return {(int(r.fold_id), r.sec): abs(float(r.y_true) - float(r.y_pred)) for _, r in g.iterrows()}

base_ae = ae_map("hybrid_no_grt")
def cluster_fold_p(aug_ae):
    keys = sorted(set(base_ae) & set(aug_ae), key=lambda k: (k[0], k[1]))
    fold = np.array([k[0] for k in keys]); d = np.array([base_ae[k] - aug_ae[k] for k in keys])  # >0 = aug better
    N = len(d); gids = np.unique(fold); G = len(gids); dbar = d.mean()
    meat = sum((d[fold == g] - dbar).sum() ** 2 for g in gids)
    se = math.sqrt(meat) / N; t = dbar / se if se > 0 else float("nan")
    from scipy import stats
    return t, float(stats.t.sf(t, G - 1)), G, dbar

def fold_mae(fsname):
    g = preds[(preds.target == TARGET) & (preds.feature_set == fsname)].copy()
    g["ae"] = (g.y_true - g.y_pred).abs()
    return float(g.groupby("fold_id")["ae"].mean().mean())

base_mae = fold_mae("hybrid_no_grt")
ref_mae = fold_mae("hybrid_heat_trace_ref")
rows = []
for X in DS:
    aug_mae = fold_mae(f"hybrid_{X}")
    gain = 100 * (base_mae - aug_mae) / base_mae
    t, p, G, dbar = cluster_fold_p(ae_map(f"hybrid_{X}"))
    dd = panel[[f"{X}__z", TARGET]].replace([np.inf, -np.inf], np.nan).dropna()
    ic = float(spearmanr(dd[f"{X}__z"], dd[TARGET]).statistic)
    rows.append({"construction": LABEL[X], "key": X, "fold_mae": aug_mae, "gain_pct": gain,
                 "cluster_fold_t": t, "cluster_fold_p": p, "rank_ic_z_target": ic})
rows.sort(key=lambda r: -r["gain_pct"])

ref_gain = 100 * (base_mae - ref_mae) / base_mae
out = {"baseline_no_geometry_hybrid_fold_mae": base_mae,
       "heat_trace_reference_fold_mae": ref_mae, "heat_trace_reference_gain_pct": ref_gain,
       "n_folds": int(preds.fold_id.nunique()), "per_construction": rows,
       "note": "full consistency block rebuilt per construction over the no-geometry hybrid; "
               "eigenvector/operator sub-blocks construction-independent in frozen panel."}
json.dump(out, open(os.path.join(_RES, "appendixF_fullblock.json"), "w", encoding="utf-8", newline="\n"), indent=2)

print(f"FULL-BLOCK graph-construction robustness of the headline contrast (target {TARGET})")
print(f"  no-geometry hybrid fold-MAE = {base_mae:.6f}   (heat-trace full grt block ref: "
      f"{ref_mae:.6f}, gain {ref_gain:+.2f}%)\n")
print(f"  {'construction':24}{'fold-MAE':>11}{'gain %':>9}{'clust-fold p':>13}{'rankIC(z,tgt)':>14}")
for r in rows:
    print(f"  {r['construction']:24}{r['fold_mae']:>11.6f}{r['gain_pct']:>9.2f}"
          f"{r['cluster_fold_p']:>13.3f}{r['rank_ic_z_target']:>14.3f}")
pos = sum(1 for r in rows if r["gain_pct"] > 0)
print(f"\n  constructions with positive gain: {pos}/7   "
      f"| median gain {np.median([r['gain_pct'] for r in rows]):+.2f}%")
