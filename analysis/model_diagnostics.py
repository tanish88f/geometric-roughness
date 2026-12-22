#!/usr/bin/env python3
"""Fix 2 (generative-model diagnostics) + Fix 5 (canonical slice vs general map), one pass.

Both project the (market-residualized) equity returns of each sector onto the eigenbasis of its residual
correlation Laplacian, Y_k(t)=u_k^T X(t), and interrogate the modal-OU-on-graph generative model the
theory assumes. Run on the fresh 208-name US replication panel (replication/returns_log.csv).

FIX 2 -- is the modal-OU model adequate?
  (a) AR(1)/OU: each Y_k should be AR(1) with phi_k=exp(-lam_k^beta); we estimate beta from
      log(-log phi_k) ~ log lam_k and report the fit.
  (b) innovation variance ~ lam_k^{2gamma}: regress log Var(innovation_k) on log lam_k -> gamma.
  (c) cross-mode independence: corr of squared modal coordinates corr(Y_k^2,Y_j^2); reported separately
      for low-frequency (small lam) and high-frequency (large lam) mode pairs. Expected: high-frequency
      modes ~ independent OU, low-frequency modes co-move (macro) -> a precise limitation.

FIX 5 -- does the full identification map beat the canonical (beta,gamma)=(1,1/4) slice?
  On the train window estimate (d_s, s, H); if H>0.10 (well-conditioned inversion) solve eq:identmap for
  (beta,gamma); use them to predict the TARGET window roughness, H_spec=1-(d_s_ta+8gamma)/(4beta), vs the
  canonical H_can=1/2-d_s_ta/4; compare out-of-sample MAE against the realized target roughness.
All numbers real, from the released returns."""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

_AD = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_AD, ".."))
_RES = os.path.join(_AD, "..", "results"); os.makedirs(_RES, exist_ok=True)
sys.path.insert(0, os.path.join(_ROOT, "pipeline"))
from grt_spde_validation import heat_ds, est_H_3m_pipeline, lw_corr_from_returns

RET = os.path.join(_AD, "..", "replication", "returns_log.csv")
SMAP = os.path.join(_AD, "..", "replication", "sector_map.csv")
W, STEP, MIN_N = 504, 252, 10

def norm_lap_eig(C):
    Wm = np.abs(C).copy(); np.fill_diagonal(Wm, 0.0)
    deg = np.maximum(Wm.sum(1), 1e-12); di = 1.0 / np.sqrt(deg)
    L = np.eye(len(C)) - Wm * np.outer(di, di); L = 0.5 * (L + L.T)
    w, V = np.linalg.eigh(L)
    o = np.argsort(w); return np.maximum(w[o], 0.0), V[:, o]

ret = pd.read_csv(RET, index_col=0, parse_dates=True)
smap = pd.read_csv(SMAP); sectors = {s: g.ticker.tolist() for s, g in smap.groupby("sector")}

ou_beta, ou_gamma, ar_r2_beta, gamma_r2 = [], [], [], []
xdep_lo, xdep_hi = [], []          # frac significant cross-mode dependence, low/high freq
map_rows = []                       # Fix 5
n_windows = 0

for sec, tks in sectors.items():
    cols = [t for t in tks if t in ret.columns]
    if len(cols) < MIN_N: continue
    R = ret[cols].dropna(how="all")
    A = R.to_numpy()
    starts = range(0, len(A) - 2 * W, STEP)
    for i in starts:
        Xtr = A[i:i+W]; Xta = A[i+W:i+2*W]
        m = np.all(np.isfinite(Xtr), axis=1)
        Xtr = Xtr[m]
        if len(Xtr) < W * 0.8 or Xtr.shape[1] < MIN_N: continue
        n_windows += 1
        Xc = Xtr - Xtr.mean(axis=1, keepdims=True)        # remove market (cross-sectional) mode
        C = lw_corr_from_returns(Xc)
        lam, U = norm_lap_eig(C)
        Y = Xc @ U                                        # modal coordinates (T x N)
        nz = lam > 1e-8
        lk = lam[nz]; Yk = Y[:, nz]
        vk = Yk.var(axis=0)
        # AR(1)
        phi = np.array([np.corrcoef(Yk[1:, j], Yk[:-1, j])[0, 1] for j in range(Yk.shape[1])])
        good = np.isfinite(phi) & (phi > 0.01) & (phi < 0.999) & (lk > 1e-6)
        # (a) beta from log(-log phi) = beta*log(lam) + const
        if good.sum() >= 8:
            yb = np.log(-np.log(phi[good])); xb = np.log(lk[good])
            sb, ib, rb, *_ = stats.linregress(xb, yb)
            ou_beta.append(sb); ar_r2_beta.append(rb*rb)
        # (b) innovation variance ~ lam^{2 gamma}
        innov = np.array([np.var(Yk[1:, j] - phi[j]*Yk[:-1, j]) if good[j] else np.nan for j in range(Yk.shape[1])])
        gg = good & np.isfinite(innov) & (innov > 0)
        if gg.sum() >= 8:
            sg, ig, rg, *_ = stats.linregress(np.log(lk[gg]), np.log(innov[gg]))
            ou_gamma.append(sg/2.0); gamma_r2.append(rg*rg)
        # (c) cross-mode dependence on squared coords, low vs high freq
        K = Yk.shape[1]; half = K // 2
        def frac_dep(idx):
            cnt = tot = 0
            sub = idx[:min(len(idx), 12)]                  # cap pairs for speed
            for a in range(len(sub)):
                for b in range(a+1, len(sub)):
                    s2a = Yk[:, sub[a]]**2; s2b = Yk[:, sub[b]]**2
                    r, pgg = stats.pearsonr(s2a, s2b); tot += 1; cnt += int(pgg < 0.05)
            return cnt/tot if tot else np.nan
        lo_idx = np.where(nz)[0][:half] - 0  # first half = low freq
        # indices into Yk columns: 0..K-1 ordered by lam ascending
        xdep_lo.append(frac_dep(list(range(0, half))))
        xdep_hi.append(frac_dep(list(range(half, K))))
        # ---- Fix 5: slice vs map ----
        d_tr, _, _ = heat_ds(lam, 25)
        H_tr = est_H_3m_pipeline(Xc)
        s_tr = stats.linregress(np.log(lk), np.log(np.maximum(vk, 1e-12)))[0]   # v_k ~ lam^s
        if np.isfinite(d_tr) and np.isfinite(H_tr) and H_tr > 0.10 and np.isfinite(s_tr):
            gamma_map = -(d_tr + 4*(1-H_tr)*s_tr) / (8*H_tr)
            beta_map = 2*gamma_map - s_tr
            Xtac = (Xta - Xta.mean(axis=1, keepdims=True))
            mta = np.all(np.isfinite(Xtac), axis=1); Xtac = Xtac[mta]
            if len(Xtac) > W*0.6:
                Cta = lw_corr_from_returns(Xtac); d_ta, _, _ = heat_ds(norm_lap_eig(Cta)[0], 25)
                H_ta = est_H_3m_pipeline(Xtac)
                if np.isfinite(d_ta) and np.isfinite(H_ta) and abs(beta_map) > 1e-3:
                    H_spec = 1 - (d_ta + 8*gamma_map)/(4*beta_map)
                    H_can = 0.5 - d_ta/4.0
                    map_rows.append(dict(sector=sec, H_tr=H_tr, beta_map=beta_map, gamma_map=gamma_map,
                                         err_specific=abs(H_ta-H_spec), err_canonical=abs(H_ta-H_can)))

def med(x): return float(np.nanmedian(x)) if len(x) else float("nan")
mr = pd.DataFrame(map_rows)
gen = {
    "n_windows": n_windows, "n_sectors": sum(1 for s, t in sectors.items() if len([x for x in t if x in ret.columns]) >= MIN_N),
    "beta_hat_median": med(ou_beta), "beta_hat_iqr": [float(np.nanpercentile(ou_beta,25)), float(np.nanpercentile(ou_beta,75))],
    "AR_OU_fit_r2_median": med(ar_r2_beta),
    "gamma_hat_median": med(ou_gamma), "gamma_hat_iqr": [float(np.nanpercentile(ou_gamma,25)), float(np.nanpercentile(ou_gamma,75))],
    "gamma_fit_r2_median": med(gamma_r2),
    "crossmode_dep_lowfreq_median": med(xdep_lo), "crossmode_dep_highfreq_median": med(xdep_hi),
}
json.dump(gen, open(os.path.join(_RES, "generative_diagnostics.json"), "w", encoding="utf-8", newline="\n"), indent=2)
slice_map = {
    "n_folds": int(len(mr)),
    "mae_specific_map": float(mr.err_specific.mean()) if len(mr) else None,
    "mae_canonical_slice": float(mr.err_canonical.mean()) if len(mr) else None,
    "specific_better_frac": float((mr.err_specific < mr.err_canonical).mean()) if len(mr) else None,
    "beta_map_median": float(mr.beta_map.median()) if len(mr) else None,
    "gamma_map_median": float(mr.gamma_map.median()) if len(mr) else None,
}
json.dump(slice_map, open(os.path.join(_RES, "slice_vs_map.json"), "w", encoding="utf-8", newline="\n"), indent=2)

print("FIX 2 - generative-model diagnostics (modal-OU on graph), %d windows, %d sectors" % (gen["n_windows"], gen["n_sectors"]))
print(f"  (a) OU AR(1): beta_hat median={gen['beta_hat_median']:.2f} IQR{[round(x,2) for x in gen['beta_hat_iqr']]}  (AR-OU fit R2 med={gen['AR_OU_fit_r2_median']:.2f})")
print(f"  (b) innovation var ~ lam^2gamma: gamma_hat median={gen['gamma_hat_median']:.2f} IQR{[round(x,2) for x in gen['gamma_hat_iqr']]}  (fit R2 med={gen['gamma_fit_r2_median']:.2f})")
print(f"  (c) cross-mode dependence (frac sig |corr(Y_k^2,Y_j^2)|): low-freq={gen['crossmode_dep_lowfreq_median']:.2f}  high-freq={gen['crossmode_dep_highfreq_median']:.2f}")
print("\nFIX 5 - canonical slice vs general map (%d well-conditioned folds, H_tr>0.10)" % slice_map["n_folds"])
if slice_map["n_folds"]:
    print(f"  out-of-sample target-roughness MAE: specific-map={slice_map['mae_specific_map']:.3f}  canonical={slice_map['mae_canonical_slice']:.3f}  "
          f"specific better in {100*slice_map['specific_better_frac']:.0f}% of folds")
    print(f"  per-fold map estimates: beta median={slice_map['beta_map_median']:.2f}, gamma median={slice_map['gamma_map_median']:.2f}")
