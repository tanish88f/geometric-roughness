#!/usr/bin/env python3
"""Phase-6 inference on the PRIMARY comparison: hybrid vs hybrid_no_grt, target next_disp_vol.
Reads predictions.csv (per fold x sector y_true/y_pred), forms paired absolute-error differences,
and computes cluster-aware and block-bootstrap inference. All numbers are real (no fabrication)."""
import csv, json, math, os, numpy as np
from collections import defaultdict
from scipy import stats
_AD = os.path.dirname(os.path.abspath(__file__)); _RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)

TARGET, A, B = "next_disp_vol", "hybrid", "hybrid_no_grt"   # d = err_B - err_A  (>0: A=hybrid better)
rows = list(csv.DictReader(open(os.path.join(_RES, "repro", "predictions.csv"))))
def ae(r): return abs(float(r["y_true"]) - float(r["y_pred"]))
ga = {(r["fold_id"], r["sec"]): ae(r) for r in rows if r["target"]==TARGET and r["feature_set"]==A}
gb = {(r["fold_id"], r["sec"]): ae(r) for r in rows if r["target"]==TARGET and r["feature_set"]==B}
keys = sorted(set(ga) & set(gb), key=lambda k:(int(k[0]), k[1]))
fold = np.array([int(k[0]) for k in keys]); sec = np.array([k[1] for k in keys])
d = np.array([gb[k]-ga[k] for k in keys])                    # paired improvement per (fold,sector)
N = len(d)

def cluster_t(d, gid):
    gids = np.unique(gid); G=len(gids); dbar=d.mean()
    meat=sum((d[gid==g]-dbar).sum()**2 for g in gids)
    se=math.sqrt(meat)/N; t=dbar/se
    p=stats.t.sf(t, G-1)                                       # one-sided H1: improvement>0
    return dbar, se, t, p, G

# (1) observation-level naive, (2) cluster by fold, (3) cluster by sector, (4) two-way cluster
res={"N_obs":N, "mean_improvement_AE":float(d.mean())}
for name,gid in [("cluster_fold",fold),("cluster_sector",sec)]:
    db,se,t,p,G=cluster_t(d,gid); res[name]={"se":se,"t":t,"p_one_sided":p,"n_clusters":int(G)}
# two-way (Cameron-Gelbach-Miller): V = V_fold + V_sector - V_(fold,sector)
def meat(gid):
    return sum((d[gid==g]-d.mean()).sum()**2 for g in np.unique(gid))
sec_fold = np.array([f"{f}|{s}" for f,s in zip(fold,sec)])
V = (meat(fold)+meat(sec)-meat(sec_fold))/N**2
se2=math.sqrt(max(V,0)); t2=d.mean()/se2
res["cluster_twoway"]={"se":se2,"t":t2,"p_one_sided":stats.norm.sf(t2)}

# (5) fold-level series for block bootstrap (mean improvement per fold, in fold order)
folds=sorted(set(fold)); series=np.array([d[fold==f].mean() for f in folds]); T=len(series)
def block_boot(x, L, B=5000, circular=True, seed=0):
    rng=np.random.default_rng(seed); T=len(x); nb=math.ceil(T/L); means=np.empty(B)
    for b in range(B):
        if circular:
            starts=rng.integers(0,T,nb); idx=np.concatenate([[(s+j)%T for j in range(L)] for s in starts])[:T]
        else:  # stationary bootstrap, mean block len L
            idx=[]; i=rng.integers(0,T)
            while len(idx)<T:
                idx.append(i)
                if rng.random()<1/L: i=rng.integers(0,T)
                else: i=(i+1)%T
            idx=np.array(idx[:T])
        means[b]=x[idx].mean()
    lo,hi=np.percentile(means,[2.5,97.5]); return float(lo),float(hi),float((means<=0).mean())
res["fold_mean_improvement"]=float(series.mean()); res["n_folds"]=T
res["block_bootstrap"]={}
for L in [1,2,4,6,8]:
    loc,hic,pc=block_boot(series,L,circular=True,seed=L)
    los,his,ps=block_boot(series,L,circular=False,seed=100+L)
    res["block_bootstrap"][f"L{L}"]={"circular_CI95":[loc,hic],"circular_p":pc,
                                     "stationary_CI95":[los,his],"stationary_p":ps}
json.dump(res, open(os.path.join(_RES, "inference_primary.json"), "w", encoding="utf-8", newline="\n"), indent=2)

print(f"PRIMARY: hybrid vs no-GRT on {TARGET}   N={N} obs, {T} folds, {len(set(sec))} sectors")
print(f"  mean per-obs AE improvement = {d.mean():.3e}  (fold-mean = {series.mean():.3e})")
print(f"  cluster-by-fold     : t={res['cluster_fold']['t']:.2f}  p={res['cluster_fold']['p_one_sided']:.4f}  (G={res['cluster_fold']['n_clusters']})")
print(f"  cluster-by-sector   : t={res['cluster_sector']['t']:.2f}  p={res['cluster_sector']['p_one_sided']:.4f}  (G={res['cluster_sector']['n_clusters']})")
print(f"  two-way cluster     : t={res['cluster_twoway']['t']:.2f}  p={res['cluster_twoway']['p_one_sided']:.4f}")
print("  block-bootstrap 95% CI of fold-mean MAE improvement (circular):")
for L in [1,2,4,6,8]:
    c=res['block_bootstrap'][f'L{L}']['circular_CI95']; p=res['block_bootstrap'][f'L{L}']['circular_p']
    print(f"    L={L:2d}fold: [{c[0]:+.3e}, {c[1]:+.3e}]  boot-p={p:.4f}")
