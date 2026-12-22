#!/usr/bin/env python3
"""Phase-7 robustness: is the geometry signal an artifact of one graph construction?
Uses the 7 spectral-dimension estimators already in the panel. Two real checks:
 (1) cross-estimator agreement of d_s (do the graph constructions measure the same thing?);
 (2) operator-implied roughness H_pred = 1/2 - d_s/4 vs realized roughness, per estimator
     (does the negative-control association survive every graph choice?)."""
import csv, json, os, numpy as np
from scipy import stats
_AD = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_AD, "..")); _RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)

rows=list(csv.DictReader(open(os.path.join(_ROOT, "data", "panel_us.csv"))))
EST=["ds_C_full","ds_C_kNN","ds_RMT_clean","ds_Diffusion","ds_PartialCorr","ds_MST","ds_Cov_scaled"]
def col(c): return np.array([float(r[c]) if r[c] not in("","nan") else np.nan for r in rows])
realized=col("train_H"); nxt=col("next_H")
D={e:col(e) for e in EST}; R2={e:np.nanmean(col("ds_r2_"+e.split("ds_")[1])) if ("ds_r2_"+e.split("ds_")[1]) in rows[0] else np.nan for e in EST}

# (1) pairwise Spearman agreement among estimators
mask=np.all([np.isfinite(D[e]) for e in EST],axis=0)
agree=[]
for i in range(len(EST)):
    for j in range(i+1,len(EST)):
        rho=stats.spearmanr(D[EST[i]][mask],D[EST[j]][mask]).statistic; agree.append(rho)
# (2) operator-implied roughness vs realized, per estimator
out={"n_rows":int(mask.sum()),"estimator_agreement_median_spearman":float(np.median(agree)),
     "estimator_agreement_min":float(np.min(agree)),"per_estimator":{}}
for e in EST:
    m=mask & np.isfinite(realized)
    Hpred=0.5 - D[e][m]/4.0
    ic_train=stats.spearmanr(Hpred, realized[m]).statistic
    mn=m & np.isfinite(nxt)
    ic_next=stats.spearmanr(0.5-D[e][mn]/4.0, nxt[mn]).statistic
    out["per_estimator"][e]={"mean_ds":float(np.nanmean(D[e])),"mean_r2":float(R2[e]) if np.isfinite(R2[e]) else None,
                             "rankIC_vs_train_H":float(ic_train),"rankIC_vs_next_H":float(ic_next)}
json.dump(out,open(os.path.join(_RES, "robustness_estimators.json"), "w", encoding="utf-8", newline="\n"),indent=2)

print(f"Spectral-dimension estimator robustness  (n={out['n_rows']} sector-folds)")
print(f"  cross-estimator agreement: median Spearman={out['estimator_agreement_median_spearman']:.2f}, min={out['estimator_agreement_min']:.2f}")
print(f"  {'estimator':16} {'mean d_s':>8} {'mean R2':>8} {'IC vs train_H':>13} {'IC vs next_H':>12}")
for e in EST:
    x=out['per_estimator'][e]; r2=f"{x['mean_r2']:.2f}" if x['mean_r2'] is not None else "  -"
    print(f"  {e:16} {x['mean_ds']:8.2f} {r2:>8} {x['rankIC_vs_train_H']:13.2f} {x['rankIC_vs_next_H']:12.2f}")
