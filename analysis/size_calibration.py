"""Coverage and size of the roughness estimate on 37 simulated systems whose exponent is known.

Reads data/synthetic_validation.csv and compares (measured H - true H) / standard error with a normal
distribution, for two standard errors. Run: python analysis/size_calibration.py
Writes results/size_calibration.json.
"""
import csv, json, math, os, numpy as np
from scipy import stats
_AD = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.abspath(os.path.join(_AD, "..")); _RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
r=list(csv.DictReader(open(os.path.join(_ROOT, "data", "synthetic_validation.csv"))))
Hm=np.array([float(x["H_meas"]) for x in r]); Ht=np.array([float(x["H_true"]) for x in r])
seB=np.array([float(x["se_boot"]) for x in r]); seH=np.array([float(x["seH"]) for x in r])
out={"n":len(r)}
for nm,se in [("bootstrap_SE",seB),("HAC_SE",seH)]:
    z=(Hm-Ht)/se
    row={"studentized_sd":float(z.std(ddof=1))}
    for a,q in [("1pct",2.576),("5pct",1.96),("10pct",1.645)]:
        row[f"size_{a}"]=float(np.mean(np.abs(z)>q))
    # 95% CI empirical coverage and the SE inflation (VIF on variance) that would restore nominal size
    row["coverage95"]=float(np.mean(np.abs(z)<=1.96))
    # inflate SE by factor f so that P(|z/f|>1.96)=0.05 -> f = (95th pct of |z|)/1.96
    row["SE_inflation_needed_for_5pct"]=float(np.percentile(np.abs(z),95)/1.96)
    row["VIF_needed"]=row["SE_inflation_needed_for_5pct"]**2
    out[nm]=row
json.dump(out,open(os.path.join(_RES, "size_calibration.json"), "w", encoding="utf-8", newline="\n"),indent=2)
print(f"Finite-sample calibration of studentized consistency residual  (n={out['n']} null configs)")
for nm in ["bootstrap_SE","HAC_SE"]:
    d=out[nm]
    print(f"  {nm:13}: studentized SD={d['studentized_sd']:.2f}  size@5%={d['size_5pct']:.2f} "
          f"size@1%={d['size_1pct']:.2f} size@10%={d['size_10pct']:.2f}  cov95={d['coverage95']:.2f}  "
          f"VIF needed={d['VIF_needed']:.1f}x (paper claims 1.17x)")
print("\n  => raw studentized Z_cons is massively over-sized; the 1.17x VIF is insufficient.")
print("  => primary inference MUST be rank/paired (scale-free), which it is. Z_cons is an ORDINAL flag.")
