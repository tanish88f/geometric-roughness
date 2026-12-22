#!/usr/bin/env python3
"""Ordinal-stability audit of Z_cons.

The paper demotes the studentized consistency statistic Z_cons to an *ordinal flag* (it is badly
over-dispersed as a Gaussian test, size 0.62 at nominal 5%), and uses it only to ORDER fold-sectors by
how inconsistent the measured dispersion roughness is with the residual geometry.  An ordinal flag is
only meaningful if that ordering -- especially at the inconsistent extreme that a risk manager would act
on -- is stable to the modelling choices that do not change the question being asked.  We test three:

 (a) graph construction:  rebuild z^X = (H_obs - H_pred^X)/sigma_null from each of the 7 spectral-
     dimension constructions and compare the |z| rankings (pairwise Kendall tau / Spearman, and the
     overlap of the top-decile most-inconsistent fold-sectors);
 (b) finite-size correction:  the a/sqrt(N) heat-trace de-biasing term -- ranking with vs without it;
 (c) studentization:  ranking by the raw |residual| vs by the |studentized| residual (does dividing by
     the block-bootstrap spread sigma_null, which ranges ~8x across folds, reorder the flag?).

All numbers are real, computed from the frozen panel.  A high *full-ranking* agreement is not expected
(and is not needed): the constructions disagree in the cross-section (median d_s rank agreement 0.17),
which is exactly why cross-estimator disagreement is the abstention trigger.  The load-bearing quantity
is whether the *extreme* (top-decile) flag is robust where it is read."""
import os, json, itertools
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
PANEL = os.path.join(_ROOT, "data", "panel_us.csv")
DS = ["ds_C_full", "ds_C_kNN", "ds_RMT_clean", "ds_Diffusion", "ds_PartialCorr", "ds_MST", "ds_Cov_scaled"]

p = pd.read_csv(PANEL)
# per-construction studentized consistency residual z^X (panel-verified transforms)
Z = {}
for X in DS:
    hpred = 0.5 - (p[X] - p["c"] - p["a"] / np.sqrt(p["N"])) / 4.0
    Z[X] = ((p["H_obs"] - hpred) / p["sigma_null"]).to_numpy()
mask = np.all([np.isfinite(Z[X]) for X in DS], axis=0) & np.isfinite(p["sigma_null"].to_numpy())
n = int(mask.sum())
absZ = {X: np.abs(Z[X][mask]) for X in DS}
sgnZ = {X: Z[X][mask] for X in DS}

def top_decile_overlap(a, b):
    k = max(1, int(round(0.10 * len(a))))
    sa = set(np.argsort(a)[::-1][:k]); sb = set(np.argsort(b)[::-1][:k])
    return len(sa & sb) / len(sa | sb)               # Jaccard

# (a) across-construction
ktau, spr, jac = [], [], []
for i, j in itertools.combinations(range(len(DS)), 2):
    ktau.append(kendalltau(absZ[DS[i]], absZ[DS[j]]).statistic)
    spr.append(spearmanr(absZ[DS[i]], absZ[DS[j]]).statistic)
    jac.append(top_decile_overlap(absZ[DS[i]], absZ[DS[j]]))
ktau_signed = [kendalltau(sgnZ[DS[i]], sgnZ[DS[j]]).statistic for i, j in itertools.combinations(range(len(DS)), 2)]

# (b) finite-size correction on/off (main heat-trace operator dr)
z_fs   = ((p["H_obs"] - (0.5 - (p["dr"] - p["c"] - p["a"] / np.sqrt(p["N"])) / 4.0)) / p["sigma_null"]).to_numpy()
z_nofs = ((p["H_obs"] - (0.5 -  p["dr"] / 4.0)) / p["sigma_null"]).to_numpy()
mfs = np.isfinite(z_fs) & np.isfinite(z_nofs)
spr_fs  = float(spearmanr(np.abs(z_fs[mfs]), np.abs(z_nofs[mfs])).statistic)
ktau_fs = float(kendalltau(np.abs(z_fs[mfs]), np.abs(z_nofs[mfs])).statistic)
jac_fs  = float(top_decile_overlap(np.abs(z_fs[mfs]), np.abs(z_nofs[mfs])))

# (c) studentization on/off : raw |residual| vs |studentized|
resid = (p["H_obs"] - (0.5 - (p["dr"] - p["c"] - p["a"] / np.sqrt(p["N"])) / 4.0)).to_numpy()
mst = np.isfinite(resid) & np.isfinite(z_fs)
spr_stud  = float(spearmanr(np.abs(resid[mst]), np.abs(z_fs[mst])).statistic)
jac_stud  = float(top_decile_overlap(np.abs(resid[mst]), np.abs(z_fs[mst])))

out = {
    "n_fold_sectors": n,
    "across_construction": {
        "median_kendall_tau_absZ": float(np.median(ktau)), "min_kendall_tau_absZ": float(np.min(ktau)),
        "median_spearman_absZ": float(np.median(spr)),
        "median_kendall_tau_signedZ": float(np.median(ktau_signed)),
        "median_top_decile_overlap_jaccard": float(np.median(jac)), "min_top_decile_overlap_jaccard": float(np.min(jac)),
    },
    "finite_size_correction": {"spearman_absZ": spr_fs, "kendall_tau_absZ": ktau_fs, "top_decile_overlap": jac_fs},
    "studentization": {"spearman_rawresid_vs_studentized": spr_stud, "top_decile_overlap": jac_stud},
}
json.dump(out, open(os.path.join(_RES, "zcons_ordinal_stability.json"), "w", encoding="utf-8", newline="\n"), indent=2)

a = out["across_construction"]
print(f"Z_cons ORDINAL-STABILITY audit   (n={n} fold-sectors, 7 graph constructions)\n")
print("(a) across graph constructions  -- |z| ranking agreement:")
print(f"    median pairwise Kendall tau   = {a['median_kendall_tau_absZ']:.2f}  (min {a['min_kendall_tau_absZ']:.2f})")
print(f"    median pairwise Spearman      = {a['median_spearman_absZ']:.2f}")
print(f"    top-decile (most-inconsistent) overlap, median Jaccard = {a['median_top_decile_overlap_jaccard']:.2f}"
      f"  (min {a['min_top_decile_overlap_jaccard']:.2f})")
print(f"    median pairwise Kendall tau (signed z) = {a['median_kendall_tau_signedZ']:.2f}")
print(f"\n(b) finite-size de-biasing on vs off:  Spearman |z| = {spr_fs:.2f}, Kendall = {ktau_fs:.2f}, "
      f"top-decile overlap = {jac_fs:.2f}")
print(f"(c) raw residual vs studentized:       Spearman = {spr_stud:.2f}, top-decile overlap = {jac_stud:.2f}")
