"""Build the panel of sector statistics from daily returns.

Every 42 trading days each sector is described by its previous 504 days: volatility, correlation, principal
components, eigenvectors, measured roughness of dispersion, and the heat-trace dimension under seven graph
constructions. The targets are measured over the following 252 days, after a gap of two days.

    python replication/build_panel.py --returns-csv returns_log.csv --sector-map-csv sector_map.csv --out panel.csv

returns: dates in the first column, one column of daily log returns per ticker. sector map: ticker, sector.
Forecasts are evaluated separately, by src/forecast.py and src/timing.py.
"""

from __future__ import annotations

import time
import math
import argparse
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Iterable, Any
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")

NON_EQUITY = {"Bond ETFs", "Commodity ETFs", "FX ETFs", "Sector ETFs"}
EPS = 1e-12


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class CFG:
    # Windowing
    train_window: int = 504
    rebal_days: int = 42
    target_window: int = 252
    embargo: int = 2

    # Dimension and roughness measurement
    ensemble_hls: List[int] = field(default_factory=lambda: [5, 10, 21])
    sub_win: int = 252
    cal_step: int = 63
    ds_percentiles: List[int] = field(default_factory=lambda: [15, 20, 25, 30])
    main_ds_percentile: int = 25

    # Universe filters
    min_sec_size: int = 10
    clip_quantile: float = 0.01
    min_train_folds_for_model: int = 8

    # Operator ensemble
    knn_k: int = 8
    max_operator_dim: int = 450  # protects eigendecompositions on huge universes

    verbose: int = 1


# =============================================================================
# Correlations, Laplacians and the heat-trace estimate
# =============================================================================

def _safe_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float)


def clean_returns(R: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Winsorize and fill daily return matrix."""
    R = R.copy()
    for c in R.columns:
        s = pd.to_numeric(R[c], errors="coerce")
        if cfg.clip_quantile > 0 and s.notna().sum() > 20:
            lo, hi = s.quantile([cfg.clip_quantile, 1 - cfg.clip_quantile])
            s = s.clip(lo, hi)
        R[c] = s
    good = R.columns[R.notna().mean() > 0.90]
    R = R[good].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return R


def lw_cov_corr(R: np.ndarray, hl: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """Exponentially weighted Ledoit-Wolf covariance and correlation."""
    R = _safe_array(R)
    T, N = R.shape
    if T < 3 or N < 2:
        C = np.eye(max(N, 1))
        return C, C.copy()
    w = np.exp(-np.log(2.0) / max(hl, 1) * np.arange(T - 1, -1, -1))
    w /= np.maximum(w.sum(), EPS)
    mu = np.average(R, weights=w, axis=0)
    X = (R - mu) * np.sqrt(w)[:, None]
    cov = LedoitWolf().fit(X).covariance_
    d = 1.0 / np.sqrt(np.maximum(np.diag(cov), EPS))
    C = cov * np.outer(d, d)
    C = np.clip(0.5 * (C + C.T), -1.0, 1.0)
    np.fill_diagonal(C, 1.0)
    return cov, C


def lw_corr(R: np.ndarray, hl: int = 21) -> np.ndarray:
    return lw_cov_corr(R, hl=hl)[1]


def normalized_laplacian_from_weight(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=float).copy()
    W[~np.isfinite(W)] = 0.0
    W = np.maximum(W, 0.0)
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    deg = np.maximum(W.sum(axis=1), EPS)
    di = 1.0 / np.sqrt(deg)
    L = np.eye(W.shape[0]) - W * np.outer(di, di)
    return 0.5 * (L + L.T)


def lap_eigs_full(corr: np.ndarray) -> np.ndarray:
    W = np.abs(np.asarray(corr, dtype=float))
    L = normalized_laplacian_from_weight(W)
    return np.sort(np.maximum(np.linalg.eigvalsh(L), 0.0))


def lap_eigh_full(corr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    W = np.abs(np.asarray(corr, dtype=float))
    L = normalized_laplacian_from_weight(W)
    vals, vecs = np.linalg.eigh(L)
    ix = np.argsort(vals)
    return np.maximum(vals[ix], 0.0), vecs[:, ix]


def heat_ds(eigs: np.ndarray, pctl: int = 25) -> Tuple[float, float, float]:
    """Heat-trace plateau spectral dimension estimator."""
    ep = np.sort(np.asarray(eigs, dtype=float))
    ep = ep[np.isfinite(ep) & (ep > 1e-10)]
    if len(ep) < 5:
        return np.nan, 99.0, 0.0
    lmn, lmx = ep[0], ep[-1]
    if lmn >= lmx:
        return np.nan, 99.0, 0.0
    ns = min(600, max(120, 5 * len(ep)))
    ls = np.linspace(np.log(1.0 / lmx), np.log(1.0 / lmn), ns)
    s = np.exp(ls)
    theta = np.array([np.sum(np.exp(-ep * si)) for si in s])
    # weights of one half at the two ends
    em = 0.5 * (np.exp(-lmx * s) + np.exp(-lmn * s))
    lt = np.log(np.maximum(theta - em, 1e-30))
    w = max(12, ns // 30)
    slopes = np.full(ns, np.nan)
    for i in range(w, ns - w):
        sl, *_ = stats.linregress(ls[i - w:i + w], lt[i - w:i + w])
        slopes[i] = -2.0 * sl
    v = np.isfinite(slopes)
    if v.sum() < 5:
        mid = slice(ns // 4, 3 * ns // 4)
        sl, _, r, *_ = stats.linregress(ls[mid], lt[mid])
        return float(-2.0 * sl), 99.0, float(r * r)
    med = np.median(slopes[v])
    mad = np.median(np.abs(slopes[v] - med))
    plat = v & (np.abs(slopes - med) < max(2.0 * mad, 0.05))
    if plat.sum() >= 5:
        dr = float(np.percentile(slopes[plat], pctl))
        ix = np.where(plat)[0]
        _, _, r, *_ = stats.linregress(ls[ix[0]:ix[-1] + 1], lt[ix[0]:ix[-1] + 1])
        return dr, float(np.std(slopes[plat]) / max(abs(dr), 0.01)), float(r * r)
    return float(med), 99.0, 0.0


def _cnt_sig(eigs: np.ndarray) -> int:
    eigs = np.sort(np.asarray(eigs, dtype=float))
    if len(eigs) < 10:
        return 0
    nc = max(2, len(eigs) // 5)
    gaps = np.diff(eigs[:nc])
    if len(gaps) == 0:
        return 0
    mid = np.maximum(0.5 * (eigs[:nc - 1] + eigs[1:nc]), 1e-10)
    rg = gaps / mid
    b = int(np.argmax(rg))
    return b + 1 if rg[b] > 2.0 * np.median(rg) else 0


def est_ds_raw(evals: np.ndarray, pctl: int = 25) -> Tuple[float, float, int]:
    eigs = np.sort(np.asarray(evals, dtype=float))
    eigs = eigs[np.isfinite(eigs) & (eigs > 1e-10)]
    N = len(eigs)
    if N < 5:
        return np.nan, np.nan, N
    ne = _cnt_sig(eigs)
    e = eigs[ne:] if 0 < ne < N - 5 else eigs
    if len(e) < 5:
        return np.nan, np.nan, N
    dr, _, R2 = heat_ds(e, pctl=pctl)
    return float(dr), float(R2), int(N)


def _vH(x: np.ndarray, ml: int = 40) -> float:
    """Variogram Hurst estimator."""
    x = np.asarray(x, dtype=float)
    g = np.isfinite(x)
    if g.sum() < 100:
        return np.nan
    x = x[g]
    T = len(x)
    ml = min(ml, T // 4)
    if ml < 4:
        return np.nan
    lags = np.arange(1, ml + 1)
    var = np.array([np.mean((x[l:] - x[:-l]) ** 2) for l in lags])
    ok = var > 1e-30
    if ok.sum() < 5:
        return np.nan
    sl, _, r, *_ = stats.linregress(np.log(lags[ok].astype(float)), np.log(var[ok]))
    return float(sl / 2.0) if r * r > 0.5 else np.nan


def est_H_3m(R2d: np.ndarray) -> Tuple[float, float, float, float]:
    R2d = np.asarray(R2d, dtype=float)
    if R2d.ndim != 2 or min(R2d.shape) < 2:
        return np.nan, np.nan, np.nan, np.nan
    H1 = _vH(np.log(np.maximum(np.std(R2d, axis=1), 1e-10)))
    med = np.median(R2d, axis=1, keepdims=True)
    H2 = _vH(np.log(np.maximum(np.median(np.abs(R2d - med), axis=1), 1e-10)))
    H3 = _vH(np.log(np.maximum(np.percentile(R2d, 75, axis=1) - np.percentile(R2d, 25, axis=1), 1e-10)))
    hs = [h for h in (H1, H2, H3) if np.isfinite(h)]
    if not hs:
        return np.nan, np.nan, np.nan, np.nan
    return float(np.median(hs)), float(H1) if np.isfinite(H1) else np.nan, float(H2) if np.isfinite(H2) else np.nan, float(H3) if np.isfinite(H3) else np.nan


# =============================================================================
# Eigenvector and graph-construction features
# =============================================================================

def eigenvector_signature_from_corr(C: np.ndarray) -> Dict[str, float]:
    """Four eigenvector features and helpers from principal components."""
    C = np.asarray(C, dtype=float)
    C = 0.5 * (C + C.T)
    vals, vecs = np.linalg.eigh(C)
    ix = np.argsort(vals)[::-1]
    vals = vals[ix]
    vecs = vecs[:, ix]
    vals_pos = np.maximum(vals, 0.0)
    N = C.shape[0]

    total = np.maximum(vals_pos.sum(), EPS)
    p = vals_pos / total
    eff_rank = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    eff_rank_norm = eff_rank / max(N, 1)

    k = min(10, N)
    P = vecs[:, :k] ** 2
    ipr = np.sum(P ** 2, axis=0)
    ent = np.array([-np.sum(pi[pi > 0] * np.log(pi[pi > 0])) / np.log(max(N, 2)) for pi in P.T])

    top_eig_ratio = float(vals_pos[0] / max(vals_pos[1], EPS)) if N > 1 else np.nan
    pca_top1_share = float(vals_pos[0] / total) if N > 0 else np.nan
    pca_top5_share = float(vals_pos[:min(5, N)].sum() / total) if N > 0 else np.nan
    eff_rank_10pct = float(np.sum(vals_pos > 0.10 * vals_pos[0]) / max(N, 1)) if N > 0 and vals_pos[0] > 0 else np.nan
    avg_corr = float((np.sum(C) - np.trace(C)) / max(N * (N - 1), 1)) if N > 1 else np.nan
    avg_abs_corr = float((np.sum(np.abs(C)) - np.trace(np.abs(C))) / max(N * (N - 1), 1)) if N > 1 else np.nan

    return dict(
        eff_rank=float(eff_rank),
        eff_rank_norm=float(eff_rank_norm),
        eff_rank_10pct=float(eff_rank_10pct),
        ipr_top10=float(np.mean(ipr)) if len(ipr) else np.nan,
        entropy_top10=float(np.mean(ent)) if len(ent) else np.nan,
        top_eig_ratio=top_eig_ratio,
        pca_top1_share=pca_top1_share,
        pca_top5_share=pca_top5_share,
        avg_corr=avg_corr,
        avg_abs_corr=avg_abs_corr,
    )


def _knn_weight_from_corr(C: np.ndarray, k: int) -> np.ndarray:
    A = np.abs(C).copy()
    np.fill_diagonal(A, 0.0)
    N = A.shape[0]
    W = np.zeros_like(A)
    kk = min(max(k, 1), max(N - 1, 1))
    for i in range(N):
        idx = np.argpartition(A[i], -kk)[-kk:]
        W[i, idx] = A[i, idx]
    W = np.maximum(W, W.T)
    return W


def _rmt_clean_corr(C: np.ndarray, T: int) -> np.ndarray:
    C = np.asarray(C, dtype=float)
    vals, vecs = np.linalg.eigh(C)
    ix = np.argsort(vals)[::-1]
    vals = vals[ix]
    vecs = vecs[:, ix]
    N = C.shape[0]
    q = max(T / max(N, 1), 1.0001)
    lam_plus = (1.0 + np.sqrt(1.0 / q)) ** 2
    bulk = vals < lam_plus
    vals_clean = vals.copy()
    if bulk.any():
        vals_clean[bulk] = np.mean(vals[bulk])
    Cc = (vecs * vals_clean[None, :]) @ vecs.T
    d = 1.0 / np.sqrt(np.maximum(np.diag(Cc), EPS))
    Cc = Cc * np.outer(d, d)
    Cc = np.clip(0.5 * (Cc + Cc.T), -1, 1)
    np.fill_diagonal(Cc, 1.0)
    return Cc


def _mst_weight_from_corr(C: np.ndarray) -> np.ndarray:
    C = np.clip(np.asarray(C, dtype=float), -1, 1)
    D = np.sqrt(np.maximum(2.0 * (1.0 - C), 0.0))
    np.fill_diagonal(D, 0.0)
    mst = minimum_spanning_tree(D).toarray()
    M = mst + mst.T
    W = np.zeros_like(C)
    mask = M > 0
    W[mask] = np.abs(C[mask])
    return W


def _precision_partial_corr(R: np.ndarray) -> np.ndarray:
    cov, _ = lw_cov_corr(R, hl=21)
    try:
        P = np.linalg.pinv(cov)
        d = np.sqrt(np.maximum(np.diag(P), EPS))
        PC = -P / np.outer(d, d)
        np.fill_diagonal(PC, 1.0)
        PC = np.clip(0.5 * (PC + PC.T), -1, 1)
        return PC
    except Exception:
        return np.eye(R.shape[1])


def operator_ds_ensemble(R: np.ndarray, C: np.ndarray, cfg: CFG) -> Dict[str, float]:
    """Seven-ish operator d_s ensemble. Used as disagreement signal, not truth."""
    R = np.asarray(R, dtype=float)
    C = np.asarray(C, dtype=float)
    N = C.shape[0]

    # Avoid huge eigendecomp blowups by deterministic sub-sampling if needed.
    if N > cfg.max_operator_dim:
        rng = np.random.default_rng(cfg.random_state)
        idx = np.sort(rng.choice(N, cfg.max_operator_dim, replace=False))
        R = R[:, idx]
        C = C[np.ix_(idx, idx)]
        N = cfg.max_operator_dim

    operators: Dict[str, np.ndarray] = {}
    operators["C_full"] = normalized_laplacian_from_weight(np.abs(C))
    operators["C_kNN"] = normalized_laplacian_from_weight(_knn_weight_from_corr(C, cfg.knn_k))
    operators["RMT_clean"] = normalized_laplacian_from_weight(np.abs(_rmt_clean_corr(C, R.shape[0])))
    operators["Diffusion"] = normalized_laplacian_from_weight(np.abs(C))  # sym normalized proxy
    try:
        PC = _precision_partial_corr(R)
        operators["PartialCorr"] = normalized_laplacian_from_weight(np.abs(PC))
    except Exception:
        pass
    try:
        operators["MST"] = normalized_laplacian_from_weight(_mst_weight_from_corr(C))
    except Exception:
        pass

    # Cov operator: absolute covariance graph, scaled to correlation-like range.
    try:
        cov, _ = lw_cov_corr(R, hl=21)
        sc = np.sqrt(np.maximum(np.outer(np.diag(cov), np.diag(cov)), EPS))
        cov_scaled = np.abs(cov) / sc
        np.fill_diagonal(cov_scaled, 1.0)
        operators["Cov_scaled"] = normalized_laplacian_from_weight(cov_scaled)
    except Exception:
        pass

    out: Dict[str, float] = {}
    ds_vals = []
    for name, L in operators.items():
        try:
            eigs = np.sort(np.maximum(np.linalg.eigvalsh(0.5 * (L + L.T)), 0.0))
            ds_p = []
            r2_p = []
            for pctl in cfg.ds_percentiles:
                ds, r2, _ = est_ds_raw(eigs, pctl=pctl)
                if np.isfinite(ds):
                    ds_p.append(ds)
                    r2_p.append(r2)
            ds_name = float(np.mean(ds_p)) if ds_p else np.nan
            out[f"ds_{name}"] = ds_name
            out[f"ds_r2_{name}"] = float(np.nanmean(r2_p)) if r2_p else np.nan
            if np.isfinite(ds_name):
                ds_vals.append(ds_name)
        except Exception:
            out[f"ds_{name}"] = np.nan
            out[f"ds_r2_{name}"] = np.nan

    ds_arr = np.array(ds_vals, dtype=float)
    out["op_valid_n"] = int(np.isfinite(ds_arr).sum())
    out["op_ds_mean"] = float(np.nanmean(ds_arr)) if len(ds_arr) else np.nan
    out["op_ds_std"] = float(np.nanstd(ds_arr)) if len(ds_arr) else np.nan
    out["op_ds_cv"] = float(out["op_ds_std"] / max(abs(out["op_ds_mean"]), 1e-6)) if len(ds_arr) else np.nan
    out["op_disagree_reject_040"] = float(out["op_ds_std"] > 0.40) if np.isfinite(out.get("op_ds_std", np.nan)) else np.nan
    return out


# =============================================================================
# Sector measurement: dimension, roughness, features and targets
# =============================================================================

def sec_meas_win(R: np.ndarray, hl: int, pctl: int) -> Optional[Dict[str, float]]:
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    if T < 200 or N < 5:
        return None
    C = lw_corr(R, hl=hl)
    ev = lap_eigs_full(C)
    dr, R2, _ = est_ds_raw(ev, pctl=pctl)
    if not np.isfinite(dr):
        return None
    H, Hs, Hm, Hi = est_H_3m(R)
    ne = int((ev > 1e-10).sum())
    return dict(dr=dr, R2=R2, H=H, H_std=Hs, H_mad=Hm, H_iqr=Hi, N=N, n_eigs=ne)


def sec_meas_ens(R: np.ndarray, hls: Iterable[int], pctl: int, sub_win: int = 252, step: int = 63) -> Optional[Dict[str, float]]:
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    if T < sub_win or N < 5:
        return sec_meas_win(R, list(hls)[0] if hls else 21, pctl)
    drs, Hs, nes, R2s = [], [], [], []
    Hss, Hms, His = [], [], []
    for hl in hls:
        for st in range(0, T - sub_win + 1, step):
            r = sec_meas_win(R[st:st + sub_win], hl, pctl)
            if r and np.isfinite(r.get("dr", np.nan)) and np.isfinite(r.get("H", np.nan)):
                drs.append(r["dr"]); Hs.append(r["H"])
                nes.append(r["n_eigs"]); R2s.append(r["R2"])
                if np.isfinite(r.get("H_std", np.nan)): Hss.append(r["H_std"])
                if np.isfinite(r.get("H_mad", np.nan)): Hms.append(r["H_mad"])
                if np.isfinite(r.get("H_iqr", np.nan)): His.append(r["H_iqr"])
    if not drs:
        return sec_meas_win(R[-sub_win:], list(hls)[0] if hls else 21, pctl)

    def tm(a, p=10):
        a = np.array(a, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) == 0:
            return np.nan
        lo, hi = np.percentile(a, p), np.percentile(a, 100 - p)
        m = (a >= lo) & (a <= hi)
        return float(np.mean(a[m])) if m.sum() > 0 else float(np.mean(a))

    return dict(
        dr=tm(drs), R2=tm(R2s), H=tm(Hs),
        H_std=tm(Hss) if Hss else np.nan,
        H_mad=tm(Hms) if Hms else np.nan,
        H_iqr=tm(His) if His else np.nan,
        N=N, n_eigs=int(np.mean(nes)), n_windows=len(drs),
        dr_std=float(np.nanstd(drs)), H_std_ens=float(np.nanstd(Hs)),
    )


def cal_ols_loo(sd: Dict[str, Dict[str, float]]) -> Optional[Dict[str, Any]]:
    """Finite-size correction fitted on the other sectors (leave one out)."""
    items = [(s, r) for s, r in sd.items() if r and np.isfinite(r.get("dr", np.nan)) and np.isfinite(r.get("H", np.nan))]
    K = len(items)
    if K < 5:
        return None
    names = [s for s, _ in items]
    dr_ = np.array([r["dr"] for _, r in items], dtype=float)
    H_ = np.array([r["H"] for _, r in items], dtype=float)
    N_ = np.array([r["n_eigs"] for _, r in items], dtype=float)
    y = H_ - 0.5 + dr_ / 4.0
    X = np.column_stack([np.ones(K), 1.0 / np.sqrt(np.maximum(N_, 1.0))])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    loo = []
    for i in range(K):
        m = np.ones(K, bool)
        m[i] = False
        b_i, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
        hp = float(X[i] @ b_i + 0.5 - dr_[i] / 4.0)
        err = float(H_[i] - hp)
        r = items[i][1]
        loo.append(dict(
            sec=names[i],
            c=float(4.0 * b_i[0]),
            a=float(4.0 * b_i[1]),
            H_pred=hp,
            H_obs=float(H_[i]),
            grt_signed_err=err,
            grt_abs_err=abs(err),
            grt_mae=abs(err),
            dr=float(dr_[i]),
            N=int(N_[i]),
            n_eigs=int(N_[i]),
            H_std=r.get("H_std", np.nan),
            H_mad=r.get("H_mad", np.nan),
            H_iqr=r.get("H_iqr", np.nan),
            r2=r.get("R2", np.nan),
            n_win=r.get("n_windows", 1),
            dr_std=r.get("dr_std", np.nan),
            H_std_ens=r.get("H_std_ens", np.nan),
        ))
    return dict(c=float(4.0 * beta[0]), a=float(4.0 * beta[1]), mae=float(np.mean([l["grt_abs_err"] for l in loo])), folds=loo)


def sector_realized_metrics(R: np.ndarray) -> Dict[str, float]:
    """Targets/baseline realized sector metrics from a window."""
    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] < 2 or R.shape[1] < 1:
        return {k: np.nan for k in ["ret", "vol", "sharpe", "mdd", "disp_mean", "disp_vol", "H"]}
    ew = np.nanmean(R, axis=1)
    ret = float(np.nansum(ew))
    vol = float(np.nanstd(ew) * np.sqrt(252.0))
    sharpe = float(np.nanmean(ew) / max(np.nanstd(ew), EPS) * np.sqrt(252.0)) if np.isfinite(vol) and vol > 0 else np.nan
    cum = np.nancumsum(ew)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.nanmin(cum - peak)) if len(cum) else np.nan
    disp = np.nanstd(R, axis=1)
    H, Hs, Hm, Hi = est_H_3m(R)
    return dict(
        ret=ret,
        vol=vol,
        sharpe=sharpe,
        mdd=mdd,
        disp_mean=float(np.nanmean(disp)),
        disp_vol=float(np.nanstd(disp) * np.sqrt(252.0)),
        H=H,
        H_std=Hs,
        H_mad=Hm,
        H_iqr=Hi,
    )


def beta_to_market(sector_ret: np.ndarray, market_ret: np.ndarray) -> float:
    sector_ret = np.asarray(sector_ret, dtype=float)
    market_ret = np.asarray(market_ret, dtype=float)
    n = min(len(sector_ret), len(market_ret))
    if n < 20:
        return np.nan
    x = market_ret[-n:]
    y = sector_ret[-n:]
    v = np.nanvar(x)
    if not np.isfinite(v) or v < EPS:
        return np.nan
    return float(np.nanmean((x - np.nanmean(x)) * (y - np.nanmean(y))) / v)


def build_folds(dates: pd.Index, cfg: CFG) -> List[Dict[str, Any]]:
    T = len(dates)
    folds = []
    fid = 0
    i = cfg.train_window
    while i + cfg.embargo + min(cfg.rebal_days, cfg.target_window) <= T:
        ts, te = i - cfg.train_window, i - 1
        xs = i + cfg.embargo
        xe = min(xs + cfg.target_window - 1, T - 1)
        if xe > xs:
            folds.append(dict(id=fid, ts=ts, te=te, xs=xs, xe=xe, train_end=dates[te], target_end=dates[xe]))
            fid += 1
        i += cfg.rebal_days
    return folds


def sector_feature_row(sec: str, cols: List[str], train: pd.DataFrame, target: pd.DataFrame,
                       market_train: np.ndarray, cfg: CFG) -> Optional[Dict[str, float]]:
    X = train[cols].values
    Y = target[cols].values
    if X.shape[1] < cfg.min_sec_size or X.shape[0] < 200:
        return None

    cov, C = lw_cov_corr(X, hl=21)
    sig = eigenvector_signature_from_corr(C)
    op = operator_ds_ensemble(X, C, cfg)
    train_metrics = sector_realized_metrics(X)
    target_metrics = sector_realized_metrics(Y)
    sec_ew = np.nanmean(X, axis=1)
    beta = beta_to_market(sec_ew, market_train)

    row = dict(sec=sec, n_stocks=len(cols), beta_mkt=beta)
    row.update({f"train_{k}": v for k, v in train_metrics.items()})
    row.update({f"next_{k}": v for k, v in target_metrics.items()})
    row.update(sig)
    row.update(op)
    return row


def build_panel(R: pd.DataFrame, ST: Dict[str, List[str]], cfg: CFG) -> pd.DataFrame:
    """Main panel: one row per sector per fold."""
    dates = R.index
    folds = build_folds(dates, cfg)
    eq = {s: t for s, t in ST.items() if s not in NON_EQUITY}
    rows = []

    if cfg.verbose:
        print(f"  folds={len(folds)} train={cfg.train_window} target={cfg.target_window} step={cfg.rebal_days} embargo={cfg.embargo}")
        print(f"  sectors={len(eq)} min_sec_size={cfg.min_sec_size}")

    for fold in folds:
        train = R.iloc[fold["ts"]:fold["te"] + 1]
        target = R.iloc[fold["xs"]:fold["xe"] + 1]
        good = train.columns[train.notna().mean() > 0.90]
        train = train[good].fillna(0.0)
        target = target.reindex(columns=good).fillna(0.0)
        tickers = set(good)
        market_train = train.mean(axis=1).values

        # Finite-size correction across sectors for this window.
        sd: Dict[str, Dict[str, float]] = {}
        sector_cols: Dict[str, List[str]] = {}
        for sec, tks in eq.items():
            cols = [t for t in tks if t in tickers]
            if len(cols) < cfg.min_sec_size:
                continue
            sector_cols[sec] = cols
            sd[sec] = sec_meas_ens(train[cols].values, cfg.ensemble_hls,
                                   cfg.main_ds_percentile, cfg.sub_win, cfg.cal_step)
        cal = cal_ols_loo(sd)
        if cal is None:
            continue
        fit_by_sec = {f["sec"]: f for f in cal["folds"]}

        for sec, cols in sector_cols.items():
            if sec not in fit_by_sec:
                continue
            base = sector_feature_row(sec, cols, train, target, market_train, cfg)
            if base is None:
                continue
            row = dict(
                fold_id=fold["id"],
                train_end=fold["train_end"],
                target_end=fold["target_end"],
                cal_c=cal["c"],
                cal_a=cal["a"],
                fold_grt_mae=cal["mae"],
            )
            row.update(base)
            row.update(fit_by_sec[sec])
            # Explicit hybrid aliases.
            row["grt_consistency"] = -row["grt_abs_err"]
            row["grt_instability"] = row["grt_abs_err"]
            rows.append(row)

        if cfg.verbose and fold["id"] % 10 == 0:
            mae = cal["mae"]
            print(f"    fold={fold['id']:4d} train_end={str(fold['train_end'])[:10]} sectors={len(fit_by_sec):2d} calibration_MAE={mae:.5f}")

    panel = pd.DataFrame(rows)
    if not panel.empty:
        panel = panel.sort_values(["fold_id", "sec"]).reset_index(drop=True)
    return panel


# =============================================================================
# Data loading
# =============================================================================

def load_from_csv(returns_csv: str, sector_map_csv: str) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    R = pd.read_csv(returns_csv, index_col=0, parse_dates=True)
    sm = pd.read_csv(sector_map_csv)
    if not {"ticker", "sector"}.issubset(set(sm.columns)):
        raise ValueError("sector_map_csv must contain columns: ticker, sector")
    ST: Dict[str, List[str]] = defaultdict(list)
    for _, row in sm.iterrows():
        ST[str(row["sector"])].append(str(row["ticker"]))
    return R, dict(ST)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Build the panel of sector statistics")
    ap.add_argument("--returns-csv", required=True)
    ap.add_argument("--sector-map-csv", required=True)
    ap.add_argument("--out", default="panel.csv")
    args = ap.parse_args()
    cfg = CFG()
    t0 = time.time()
    R, ST = load_from_csv(args.returns_csv, args.sector_map_csv)
    R = clean_returns(R, cfg)
    ST = {s: [t for t in tks if t in R.columns] for s, tks in ST.items()}
    ST = {s: tks for s, tks in ST.items() if len(tks) >= cfg.min_sec_size}
    print(f"{len(R.columns)} stocks, {len(R)} days, {len(ST)} sectors")
    panel = build_panel(R, ST, cfg)
    panel.to_csv(args.out, index=False)
    print(f"{len(panel)} rows on {panel.fold_id.nunique()} dates, written to {args.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
