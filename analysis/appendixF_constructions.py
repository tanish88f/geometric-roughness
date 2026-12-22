#!/usr/bin/env python3
"""Appendix F: incremental primary-target (next_disp_vol) MAE gain of the operator-implied roughness
coordinate h_X = 1/2 - d_s^X/4 built from each of the 7 graph constructions, over a geometry-free
low-volatility baseline. Same walk-forward protocol as evaluate_panel.py (expanding window,
StandardScaler+RidgeCV, fold-mean MAE, min 8 train folds). Real numbers."""
import csv, os, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
_AD = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_AD, "..")); _RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)

P=os.path.join(_ROOT, "data", "panel_us.csv")
panel=pd.read_csv(P)
TARGET="next_disp_vol"; LOWVOL=["train_vol","train_sharpe","train_mdd","beta_mkt"]
DS=["ds_C_full","ds_C_kNN","ds_RMT_clean","ds_Diffusion","ds_PartialCorr","ds_MST","ds_Cov_scaled"]
ALPHAS=np.array([0.01,0.03,0.1,0.3,1.0,3.0,10.0,30.0,100.0]); MINF=8
for X in DS: panel["h_"+X]=0.5-panel[X]/4.0

def wf(feats):
    folds=sorted(panel["fold_id"].unique()); per=[]
    for fold in folds:
        tr=panel[panel.fold_id<fold]; 
        if tr.fold_id.nunique()<MINF: continue
        te=panel[panel.fold_id==fold]
        trd=tr[feats+[TARGET]].replace([np.inf,-np.inf],np.nan).dropna()
        ted=te[feats+[TARGET]].replace([np.inf,-np.inf],np.nan).dropna()
        if len(trd)<max(30,len(feats)+5) or len(ted)<2: continue
        m=Pipeline([("s",StandardScaler()),("m",RidgeCV(alphas=ALPHAS))])
        m.fit(trd[feats].values, trd[TARGET].values.ravel())
        yh=np.asarray(m.predict(ted[feats].values),dtype=float).ravel(); yt=ted[TARGET].values.ravel()
        per.append(np.mean(np.abs(yt-yh)))
    return float(np.mean(per))

base=wf(LOWVOL)
rows=[]
for X in DS:
    aug=wf(LOWVOL+["h_"+X])
    gain=100*(base-aug)/base
    d=panel[["h_"+X,TARGET]].replace([np.inf,-np.inf],np.nan).dropna()
    ic=spearmanr(d["h_"+X],d[TARGET]).statistic
    rows.append((X,aug,gain,ic))
print(f"Baseline (low-vol only) fold-MAE on {TARGET}: {base:.6f}\n")
print(f"{'construction':16}{'+h_X fold-MAE':>14}{'gain %':>9}{'rankIC(h,target)':>18}")
for X,aug,gain,ic in rows:
    print(f"{X:16}{aug:>14.6f}{gain:>9.2f}{ic:>18.3f}")
import json
json.dump({"baseline_fold_mae":base,"per_construction":[{"construction":X,"fold_mae":a,"gain_pct":g,"rank_ic":i} for X,a,g,i in rows]},
          open(os.path.join(_RES, "appendixF_constructions.json"), "w", encoding="utf-8", newline="\n"),indent=2)
print("\nmean gain across constructions:",round(float(np.mean([g for _,_,g,_ in rows])),2),
      "| all positive:",all(g>0 for _,_,g,_ in rows))
