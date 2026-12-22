#!/usr/bin/env python3
"""Evaluate the frozen out-of-sample replication and apply the paper's PRE-DECLARED falsification
criteria (main text, \\S external validity).  Runs the canonical evaluate_panel.py on the replication
panel (same evaluator as the headline result), then computes the two-way-cluster inference and the
specificity verdict.  Prints a mechanical CORROBORATE / MIXED / REFUTE verdict.  No fabrication --
whatever it reports is what the frozen pipeline produced on the new universe."""
import os, sys, json, math, subprocess
import numpy as np, pandas as pd
from scipy import stats

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_tag = sys.argv[1] if len(sys.argv) > 1 else "us"
_label = sys.argv[2] if len(sys.argv) > 2 else "fresh US large-cap cross-section, 11 SPDR-sector partition (replication rung a)"
_panel_dir = os.path.join(_AD, "v27_out") if _tag == "us" else os.path.join(_AD, _tag, "v27_out")
PANEL = os.path.join(_panel_dir, "panel_features.csv")
EVAL = os.path.join(_AD, f"eval_out_{_tag}")
EVALUATOR = os.path.join(_ROOT, "analysis", "evaluate_panel.py")
PRIMARY, SECONDARY = "next_disp_vol", "next_disp_mean"
CONTROLS = ["next_ret", "next_vol", "next_mdd", "next_sharpe", "next_H"]

if not os.path.exists(PANEL):
    sys.exit(f"replication panel not found: {PANEL}\n(run replication/run_pipeline.py first)")

# 1) canonical evaluation on the replication panel
os.makedirs(EVAL, exist_ok=True)
print(f"[eval] running canonical evaluator on {PANEL} ...", flush=True)
subprocess.run([sys.executable, EVALUATOR, "--panel", PANEL, "--outdir", EVAL],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

summary = pd.read_csv(os.path.join(EVAL, "summary.csv"))
preds = pd.read_csv(os.path.join(EVAL, "predictions.csv"))
alltg = pd.read_csv(os.path.join(EVAL, "all_targets_hybrid.csv"))

# 2) primary contrast: hybrid vs hybrid_no_grt on PRIMARY
def fold_mae(fs, tgt):
    g = preds[(preds.target == tgt) & (preds.feature_set == fs)].copy()
    if g.empty: return float("nan")
    g["ae"] = (g.y_true - g.y_pred).abs()
    return float(g.groupby("fold_id")["ae"].mean().mean())

mae_h = fold_mae("hybrid", PRIMARY); mae_n = fold_mae("hybrid_no_grt", PRIMARY)
gain_primary = 100 * (mae_n - mae_h) / mae_n if mae_n == mae_n else float("nan")

# paired per-(fold,sector) improvement + cluster inference
def ae_map(fs, tgt):
    g = preds[(preds.target == tgt) & (preds.feature_set == fs)]
    return {(int(r.fold_id), r.sec): abs(float(r.y_true) - float(r.y_pred)) for _, r in g.iterrows()}
A, B = ae_map("hybrid", PRIMARY), ae_map("hybrid_no_grt", PRIMARY)
keys = sorted(set(A) & set(B), key=lambda k: (k[0], k[1]))
fold = np.array([k[0] for k in keys]); sec = np.array([k[1] for k in keys])
d = np.array([B[k] - A[k] for k in keys])  # >0 = hybrid better
N = len(d)

def meat(gid):
    return sum((d[gid == g] - d.mean()).sum() ** 2 for g in np.unique(gid))
def cluster_p(gid):
    G = len(np.unique(gid)); se = math.sqrt(meat(gid)) / N; t = d.mean() / se if se > 0 else float("nan")
    return float(stats.t.sf(t, G - 1)), G
p_fold, Gf = cluster_p(fold)
p_sec, Gs = cluster_p(sec)
secfold = np.array([f"{f}|{s}" for f, s in zip(fold, sec)])
V = (meat(fold) + meat(sec) - meat(secfold)) / N ** 2
t2 = d.mean() / math.sqrt(max(V, 0)) if V > 0 else float("nan")
p_twoway = float(stats.norm.sf(t2))

# secondary gain
mae_h2 = fold_mae("hybrid", SECONDARY); mae_n2 = fold_mae("hybrid_no_grt", SECONDARY)
gain_secondary = 100 * (mae_n2 - mae_h2) / mae_n2 if mae_n2 == mae_n2 else float("nan")

# 3) specificity: rank all targets by pct_gain; are the two dispersion targets the top two?
gaincol = "pct_gain" if "pct_gain" in alltg.columns else alltg.columns[-1]
tcol = alltg.columns[0]
gains = {str(r[tcol]): float(r[gaincol]) for _, r in alltg.iterrows()}
order = sorted(gains, key=lambda k: -gains[k])
disp = [PRIMARY, SECONDARY]
top2 = set(order[:2])
top2_are_disp = top2 == set(disp)
from math import comb
perm_p = 1.0 / comb(len(gains), 2) if top2_are_disp else None
ctrl_gains = [gains[c] for c in CONTROLS if c in gains]
max_ctrl_gain = max(ctrl_gains) if ctrl_gains else float("nan")

# 4) mechanical verdict vs the pre-declared criteria
primary_sig = (p_twoway < 0.10) and (gain_primary > 0)
secondary_ok = gain_secondary > 0
specificity_ok = top2_are_disp and (perm_p is not None and perm_p < 0.10) and (max_ctrl_gain <= max(gains[PRIMARY], gains[SECONDARY]))
refutes = (gain_primary < 0) or (max_ctrl_gain >= max(gains.get(PRIMARY, -9), gains.get(SECONDARY, -9)) and not top2_are_disp)
if primary_sig and secondary_ok and specificity_ok:
    verdict = "CORROBORATES"
elif refutes:
    verdict = "REFUTES"
else:
    verdict = "MIXED"

out = {
    "universe": _label,
    "n_obs_pairs": N, "n_folds": int(np.unique(fold).size), "n_sectors": int(np.unique(sec).size),
    "primary": {"target": PRIMARY, "hybrid_fold_mae": mae_h, "no_grt_fold_mae": mae_n, "gain_pct": gain_primary,
                "p_cluster_fold": p_fold, "p_cluster_sector": p_sec, "p_twoway": p_twoway},
    "secondary": {"target": SECONDARY, "gain_pct": gain_secondary},
    "specificity": {"gain_ranking": order, "top2_are_dispersion": top2_are_disp, "permutation_p": perm_p,
                    "max_control_gain_pct": max_ctrl_gain, "per_target_gain_pct": gains},
    "verdict": verdict,
}
json.dump(out, open(os.path.join(_AD, f"replication_result_{_tag}.json"), "w", encoding="utf-8", newline="\n"), indent=2)

print("=" * 76)
print(f"FROZEN OUT-OF-SAMPLE REPLICATION  ({out['universe']})")
print(f"  panel: {N} fold-sector pairs, {out['n_folds']} folds, {out['n_sectors']} sectors")
print(f"  PRIMARY  {PRIMARY}:  hybrid {mae_h:.6f} vs no-geom {mae_n:.6f}  gain {gain_primary:+.2f}%")
print(f"           cluster-fold p={p_fold:.3f} (G={Gf}) | cluster-sector p={p_sec:.3f} (G={Gs}) | two-way p={p_twoway:.3f}")
print(f"  SECONDARY {SECONDARY}: gain {gain_secondary:+.2f}%")
print(f"  SPECIFICITY: gain ranking (high->low): {order}")
print(f"           top-2 are dispersion targets: {top2_are_disp}  perm-p={perm_p}  max-control-gain={max_ctrl_gain:+.2f}%")
print(f"  PER-TARGET gains: " + ", ".join(f"{k}={v:+.1f}%" for k, v in sorted(gains.items(), key=lambda kv: -kv[1])))
print("-" * 76)
print(f"  PRE-DECLARED VERDICT: {verdict}")
print("=" * 76)
