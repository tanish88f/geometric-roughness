#!/usr/bin/env python3
"""Fix 4 — consensus spectral-dimension estimate and uncertainty band.

Across the 7 graph constructions the per-fold d_s estimates disagree (median pairwise Spearman 0.17).
Instead of a point estimate we report, per sector-fold, the median d_s and the inter-quartile range (IQR)
across the 7 constructions as an uncertainty band, and split folds into HIGH-confidence (IQR<0.3, all
constructions agree) and LOW-confidence (IQR>=0.3, where Corollary 1's disagreement abstention fires).

We then report the primary geometry gain (hybrid vs no-geometry hybrid, next_disp_vol) separately on the
two subsets. Theory predicts the diagnostic should be informative only where d_s is well-estimated, so the
gain should concentrate in high-confidence folds -- within-sample evidence that estimator agreement
mediates the signal and that the abstention gate does real work. Real numbers from the frozen panel."""
import os, sys, json, math
import numpy as np, pandas as pd
from scipy import stats

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
PANEL = os.path.join(_ROOT, "data", "panel_us.csv")
PREDS = os.path.join(_RES, "repro", "predictions.csv")
DS = ["ds_C_full", "ds_C_kNN", "ds_RMT_clean", "ds_Diffusion", "ds_PartialCorr", "ds_MST", "ds_Cov_scaled"]
TARGET = "next_disp_vol"; IQR_THRESH = 0.30

p = pd.read_csv(PANEL)
M = p[DS].to_numpy()
p["ds_median"] = np.nanmedian(M, axis=1)
p["ds_iqr"] = np.nanpercentile(M, 75, axis=1) - np.nanpercentile(M, 25, axis=1)
# The d_s LEVELS agree tightly (median IQR ~0.14), so an absolute IQR<0.3 cutoff labels essentially every
# fold "high-confidence". To test whether tighter cross-construction agreement mediates the gain we split
# data-drivenly: by the median IQR and by terciles (T1=tightest agreement, T3=loosest).
med_iqr = float(np.nanmedian(p["ds_iqr"]))
p["high_conf"] = p["ds_iqr"] <= med_iqr
qt = np.nanpercentile(p["ds_iqr"], [100/3, 200/3])
p["iqr_tercile"] = np.where(p["ds_iqr"] <= qt[0], "T1_tight", np.where(p["ds_iqr"] <= qt[1], "T2_mid", "T3_loose"))
conf = p[["fold_id", "sec", "ds_median", "ds_iqr", "high_conf", "iqr_tercile"]].copy()

pr = pd.read_csv(PREDS)
pr = pr[pr.target == TARGET]
def ae(fs):
    g = pr[pr.feature_set == fs].copy(); g["ae"] = (g.y_true - g.y_pred).abs()
    return g[["fold_id", "sec", "ae"]].rename(columns={"ae": fs})
H = ae("hybrid"); NG = ae("hybrid_no_grt")
d = H.merge(NG, on=["fold_id", "sec"]).merge(conf, on=["fold_id", "sec"])
d["imp"] = d["hybrid_no_grt"] - d["hybrid"]            # >0 = geometry helps

def cluster_fold_p(sub):
    fold = sub["fold_id"].to_numpy(); x = sub["imp"].to_numpy(); N = len(x)
    if N < 10: return float("nan"), float("nan"), 0
    G = np.unique(fold); meat = sum((x[fold == g] - x.mean()).sum() ** 2 for g in G)
    se = math.sqrt(meat) / N; t = x.mean() / se if se > 0 else float("nan")
    return float(stats.t.sf(t, len(G) - 1)), t, len(G)

def block(sub, label):
    mae_h = sub.groupby("fold_id")["hybrid"].mean().mean()
    mae_n = sub.groupby("fold_id")["hybrid_no_grt"].mean().mean()
    gain = 100 * (mae_n - mae_h) / mae_n
    pf, t, G = cluster_fold_p(sub)
    return dict(subset=label, n_obs=int(len(sub)), n_folds=int(sub.fold_id.nunique()),
                hybrid_fold_mae=float(mae_h), no_grt_fold_mae=float(mae_n),
                gain_pct=float(gain), cluster_fold_t=t, cluster_fold_p=pf, n_clusters=G)

res = {"ds_iqr_median": float(p["ds_iqr"].median()), "ds_iqr_p90": float(np.nanpercentile(p["ds_iqr"], 90)),
       "frac_iqr_below_0.3": float((p["ds_iqr"] < 0.30).mean()),
       "all": block(d, "all"),
       "tight_half": block(d[d.high_conf], "tight half (IQR<=med)"),
       "loose_half": block(d[~d.high_conf], "loose half (IQR>med)"),
       "T1_tight": block(d[d.iqr_tercile == "T1_tight"], "T1 tightest"),
       "T2_mid": block(d[d.iqr_tercile == "T2_mid"], "T2 mid"),
       "T3_loose": block(d[d.iqr_tercile == "T3_loose"], "T3 loosest")}
json.dump(res, open(os.path.join(_RES, "consensus_ds.json"), "w", encoding="utf-8", newline="\n"), indent=2)

print(f"Consensus d_s: median cross-construction IQR = {res['ds_iqr_median']:.2f} (p90 {res['ds_iqr_p90']:.2f}); "
      f"{100*res['frac_iqr_below_0.3']:.0f}% of folds have IQR<0.3 -> d_s LEVELS agree tightly.\n")
print(f"  {'subset':24}{'n':>5}{'gain %':>9}{'clust-fold p':>14}{'(folds)':>9}")
for k in ["all", "tight_half", "loose_half", "T1_tight", "T2_mid", "T3_loose"]:
    r = res[k]; print(f"  {r['subset']:24}{r['n_obs']:>5}{r['gain_pct']:>9.2f}{r['cluster_fold_p']:>14.3f}{r['n_folds']:>9}")
