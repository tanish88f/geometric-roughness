#!/usr/bin/env python3
"""
grt_v27_hybrid_breakthrough.py
================================

GRT v27: Spectral-Roughness Consistency Hybrid Harness

Purpose
-------
This script upgrades the v19 GRT walk-forward MAE idea into a v26-style,
falsifiable predictive research engine.

It treats the v19 LOO error as a *geometry-consistency feature*, not as proof
that the raw |C|-Laplacian is the true latent graph. It then combines:

    1. GRT finite-size corrected roughness features
       (LOO MAE, signed residual, d_s, c, a, H_pred, H_obs)
    2. v26 eigenvector signatures
       (eff_rank_norm, ipr_top10, entropy_top10, top_eig_ratio)
    3. operator-disagreement features
       (multi-operator d_s mean/std/CV + operator-specific d_s estimates)
    4. PCA/factor/low-vol baseline features
       (top eigenvalue share, avg corr, beta, vol, Sharpe, drawdown)

Then it asks the only question that matters:

    Do GRT+eigenvector+operator features predict next-window H/vol/drawdown/
    sector Sharpe better than PCA/factor/low-vol baselines, walk-forward?

Expected local usage
--------------------
Place this file next to your fetch_v10.py or provide CSVs manually.

    python grt_v27_hybrid_breakthrough.py --refresh --target-window 252 --rebal 42

Manual CSV mode:

    python grt_v27_hybrid_breakthrough.py \
        --returns-csv returns.csv \
        --sector-map-csv sector_map.csv

CSV requirements:
    returns.csv: date index in first column, ticker columns containing log returns.
    sector_map.csv: columns ticker, sector.

Outputs
-------
    output/v27_hybrid/
        panel_features.csv
        predictions.csv
        benchmark_summary.csv
        paired_tests.csv
        selection_backtest.csv
        v27_results.pkl
        plots/*.png

This is research code, not investment advice.
"""

from __future__ import annotations

import os
import sys
import time
import math
import pickle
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
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV, HuberRegressor, Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "output", "v27_hybrid")
PLOT_DIR = os.path.join(OUT, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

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

    # v19 GRT measurement
    ensemble_hls: List[int] = field(default_factory=lambda: [5, 10, 21])
    sub_win: int = 252
    cal_step: int = 63
    ds_percentiles: List[int] = field(default_factory=lambda: [15, 20, 25, 30])
    v19_ds_percentile: int = 25

    # Universe filters
    min_sec_size: int = 10
    clip_quantile: float = 0.01
    min_train_folds_for_model: int = 8

    # Operator ensemble
    knn_k: int = 8
    max_operator_dim: int = 450  # protects eigendecompositions on huge universes

    # Prediction engines
    model: str = "ridge"  # ridge | huber | extratrees
    alphas: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

    # Selection diagnostic
    top_k_sectors: int = 3
    cost_bps: float = 2.0
    slippage_bps: float = 2.0

    # Validation
    boot_block: int = 10
    n_boots: int = 2000
    random_state: int = 42
    verbose: int = 1

    @property
    def tc(self) -> float:
        return (self.cost_bps + self.slippage_bps) * 1e-4


# =============================================================================
# Core math from v19, generalized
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
    # endpoint correction from v19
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
# v26 eigenvector and operator features
# =============================================================================

def eigenvector_signature_from_corr(C: np.ndarray) -> Dict[str, float]:
    """Four-feature v26 signature plus PCA helper features."""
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
# Sector measurement: GRT + signatures + targets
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
    """v19 finite-size correction, LOO across sectors."""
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

        # v19 GRT calibration across sectors for this fold.
        sd: Dict[str, Dict[str, float]] = {}
        sector_cols: Dict[str, List[str]] = {}
        for sec, tks in eq.items():
            cols = [t for t in tks if t in tickers]
            if len(cols) < cfg.min_sec_size:
                continue
            sector_cols[sec] = cols
            sd[sec] = sec_meas_ens(train[cols].values, cfg.ensemble_hls,
                                   cfg.v19_ds_percentile, cfg.sub_win, cfg.cal_step)
        cal = cal_ols_loo(sd)
        if cal is None:
            continue
        grt_by_sec = {f["sec"]: f for f in cal["folds"]}

        for sec, cols in sector_cols.items():
            if sec not in grt_by_sec:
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
            row.update(grt_by_sec[sec])
            # Explicit hybrid aliases.
            row["grt_consistency"] = -row["grt_abs_err"]
            row["grt_instability"] = row["grt_abs_err"]
            rows.append(row)

        if cfg.verbose and fold["id"] % 10 == 0:
            mae = cal["mae"]
            print(f"    fold={fold['id']:4d} train_end={str(fold['train_end'])[:10]} sectors={len(grt_by_sec):2d} GRT_MAE={mae:.5f}")

    panel = pd.DataFrame(rows)
    if not panel.empty:
        panel = panel.sort_values(["fold_id", "sec"]).reset_index(drop=True)
    return panel


# =============================================================================
# Feature sets, models, walk-forward predictions
# =============================================================================

BASE_FEATURES = {
    "naive_H": ["H_obs"],
    "lowvol": ["train_vol", "train_sharpe", "train_mdd", "beta_mkt"],
    "factor": ["beta_mkt", "avg_corr", "avg_abs_corr", "train_vol", "train_ret", "train_sharpe", "pca_top1_share"],
    "pca": ["pca_top1_share", "pca_top5_share", "eff_rank", "eff_rank_norm", "top_eig_ratio", "avg_corr", "avg_abs_corr"],
    "grt": ["grt_abs_err", "grt_signed_err", "grt_consistency", "dr", "cal_c", "cal_a", "c", "a", "H_pred", "H_obs", "r2", "dr_std", "H_std_ens"],
    "eigen": ["eff_rank_norm", "eff_rank_10pct", "ipr_top10", "entropy_top10", "top_eig_ratio"],
    "operator": ["op_valid_n", "op_ds_mean", "op_ds_std", "op_ds_cv", "op_disagree_reject_040",
                 "ds_C_full", "ds_C_kNN", "ds_RMT_clean", "ds_Diffusion", "ds_PartialCorr", "ds_MST", "ds_Cov_scaled"],
}

HYBRID_FEATURES = sorted(set(BASE_FEATURES["lowvol"] + BASE_FEATURES["factor"] + BASE_FEATURES["pca"] +
                             BASE_FEATURES["grt"] + BASE_FEATURES["eigen"] + BASE_FEATURES["operator"]))

FEATURE_SETS = dict(BASE_FEATURES)
FEATURE_SETS["hybrid"] = HYBRID_FEATURES
FEATURE_SETS["hybrid_no_grt"] = sorted(set(HYBRID_FEATURES) - set(BASE_FEATURES["grt"]))
FEATURE_SETS["grt_plus_eigen"] = sorted(set(BASE_FEATURES["grt"] + BASE_FEATURES["eigen"]))

TARGETS = ["next_H", "next_vol", "next_disp_mean", "next_disp_vol", "next_mdd", "next_sharpe", "next_ret"]


def make_model(cfg: CFG):
    if cfg.model == "huber":
        return Pipeline([
            ("scale", StandardScaler()),
            ("model", HuberRegressor(alpha=0.01, epsilon=1.35, max_iter=500)),
        ])
    if cfg.model == "extratrees":
        return ExtraTreesRegressor(n_estimators=300, max_depth=4, min_samples_leaf=8,
                                   random_state=cfg.random_state, n_jobs=-1)
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", RidgeCV(alphas=np.array(cfg.alphas))),
    ])


def _unique_preserve(seq: Iterable[str]) -> List[str]:
    """Return unique column names while preserving order.

    This is critical in the prediction loop because when target == "next_ret"
    we also need next_ret as metadata for the selection backtest. If a dataframe
    is sliced with duplicate "next_ret" columns, pandas returns a 2D array for
    te[target], which later breaks scalar conversion.
    """
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def _finite_cols(df: pd.DataFrame, cols: List[str]) -> List[str]:
    clean = []
    for c in _unique_preserve(cols):
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            # If duplicate columns somehow slipped into the panel itself, df[c]
            # can be a DataFrame. Treat it as invalid rather than crashing.
            if isinstance(v, pd.DataFrame):
                continue
            if np.isfinite(v).sum() >= 10:
                clean.append(c)
    return clean


def walk_forward_predictions(panel: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Expanding-window model training by fold; predicts every target for every feature set."""
    if panel.empty:
        return pd.DataFrame()
    preds = []
    folds = sorted(panel["fold_id"].unique())

    for target in TARGETS:
        if target not in panel.columns:
            continue
        for fs_name, features in FEATURE_SETS.items():
            feats = _finite_cols(panel, features)
            if not feats:
                continue
            for fold in folds:
                train_idx = panel["fold_id"] < fold
                test_idx = panel["fold_id"] == fold
                n_prior_folds = panel.loc[train_idx, "fold_id"].nunique()
                if n_prior_folds < cfg.min_train_folds_for_model:
                    continue

                train_cols = _unique_preserve(feats + [target])
                meta_cols = _unique_preserve(feats + [target, "sec", "fold_id", "train_end", "target_end", "next_ret"])
                tr = panel.loc[train_idx, train_cols].replace([np.inf, -np.inf], np.nan).dropna()
                te = panel.loc[test_idx, meta_cols].replace([np.inf, -np.inf], np.nan).dropna(subset=feats + [target])
                if len(tr) < max(30, len(feats) + 5) or len(te) < 2:
                    continue
                Xtr = tr[feats].to_numpy(dtype=float)
                ytr = tr[target].to_numpy(dtype=float).reshape(-1)
                Xte = te[feats].to_numpy(dtype=float)
                yte = te[target].to_numpy(dtype=float).reshape(-1)
                try:
                    model = make_model(cfg)
                    model.fit(Xtr, ytr)
                    yhat = np.asarray(model.predict(Xte), dtype=float).reshape(-1)
                except Exception:
                    continue
                if len(yhat) != len(yte):
                    continue
                for j, (_, row) in enumerate(te.iterrows()):
                    preds.append(dict(
                        fold_id=int(row["fold_id"]),
                        sec=row["sec"],
                        train_end=row["train_end"],
                        target_end=row["target_end"],
                        target=target,
                        feature_set=fs_name,
                        y_true=float(yte[j]),
                        y_pred=float(yhat[j]),
                        next_ret=float(row.get("next_ret", np.nan)),
                        n_train=int(len(tr)),
                        n_features=int(len(feats)),
                    ))
    return pd.DataFrame(preds)


def add_rule_baselines(panel: pd.DataFrame, preds: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    """Add nonparametric baselines: previous/train value, low-vol ranking proxy."""
    rows = []
    for target in TARGETS:
        if target not in panel.columns:
            continue
        for _, row in panel.iterrows():
            if row["fold_id"] < cfg.min_train_folds_for_model:
                continue
            y = row.get(target, np.nan)
            if not np.isfinite(y):
                continue
            if target == "next_H":
                yh = row.get("H_obs", np.nan)
            elif target == "next_vol":
                yh = row.get("train_vol", np.nan)
            elif target == "next_disp_mean":
                yh = row.get("train_disp_mean", np.nan)
            elif target == "next_disp_vol":
                yh = row.get("train_disp_vol", np.nan)
            elif target == "next_mdd":
                yh = row.get("train_mdd", np.nan)
            elif target == "next_sharpe":
                yh = row.get("train_sharpe", np.nan)
            elif target == "next_ret":
                yh = row.get("train_ret", np.nan)
            else:
                yh = np.nan
            if np.isfinite(yh):
                rows.append(dict(
                    fold_id=int(row["fold_id"]), sec=row["sec"], train_end=row["train_end"], target_end=row["target_end"],
                    target=target, feature_set="previous_window", y_true=float(y), y_pred=float(yh),
                    next_ret=float(row.get("next_ret", np.nan)), n_train=np.nan, n_features=1,
                ))
            # Low-vol ranking baseline transformed into prediction for stress targets.
            lv = row.get("train_vol", np.nan)
            if np.isfinite(lv):
                if target in {"next_vol", "next_disp_vol"}:
                    pred = lv
                elif target in {"next_sharpe", "next_ret", "next_mdd"}:
                    pred = -lv
                else:
                    pred = row.get("H_obs", np.nan)
                if np.isfinite(pred):
                    rows.append(dict(
                        fold_id=int(row["fold_id"]), sec=row["sec"], train_end=row["train_end"], target_end=row["target_end"],
                        target=target, feature_set="rule_lowvol", y_true=float(y), y_pred=float(pred),
                        next_ret=float(row.get("next_ret", np.nan)), n_train=np.nan, n_features=1,
                    ))
    if rows:
        preds = pd.concat([preds, pd.DataFrame(rows)], ignore_index=True)
    return preds


# =============================================================================
# Evaluation, statistical tests, selection diagnostic
# =============================================================================

def rank_ic(g: pd.DataFrame) -> float:
    if len(g) < 3:
        return np.nan
    try:
        return float(stats.spearmanr(g["y_pred"], g["y_true"], nan_policy="omit").correlation)
    except Exception:
        return np.nan


def evaluate_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    if preds.empty:
        return pd.DataFrame()
    rows = []
    for (target, fs), g in preds.groupby(["target", "feature_set"]):
        g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["y_true", "y_pred"])
        if g.empty:
            continue
        fold_mae = g.assign(abs_err=np.abs(g.y_true - g.y_pred)).groupby("fold_id")["abs_err"].mean()
        fold_ic = g.groupby("fold_id").apply(rank_ic)
        rows.append(dict(
            target=target,
            feature_set=fs,
            n_obs=int(len(g)),
            n_folds=int(g["fold_id"].nunique()),
            mae=float(mean_absolute_error(g["y_true"], g["y_pred"])),
            rmse=float(math.sqrt(mean_squared_error(g["y_true"], g["y_pred"]))),
            fold_mae_mean=float(fold_mae.mean()),
            fold_mae_median=float(fold_mae.median()),
            rank_ic_mean=float(fold_ic.mean(skipna=True)),
            rank_ic_median=float(fold_ic.median(skipna=True)),
            rank_ic_t=float(fold_ic.mean(skipna=True) / max(fold_ic.std(skipna=True) / math.sqrt(max(fold_ic.notna().sum(), 1)), EPS)) if fold_ic.notna().sum() > 2 else np.nan,
            hit_dir=float(np.mean(np.sign(g["y_pred"] - g["y_pred"].median()) == np.sign(g["y_true"] - g["y_true"].median()))),
        ))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["target", "mae", "feature_set"]).reset_index(drop=True)
    return out


def paired_tests(preds: pd.DataFrame, challenger: str = "hybrid") -> pd.DataFrame:
    """Paired fold-level MAE tests: challenger vs every baseline."""
    rows = []
    if preds.empty:
        return pd.DataFrame()
    for target, gt in preds.groupby("target"):
        pivot = gt.assign(abs_err=np.abs(gt.y_true - gt.y_pred)).groupby(["fold_id", "feature_set"])["abs_err"].mean().unstack()
        if challenger not in pivot.columns:
            continue
        for base in pivot.columns:
            if base == challenger:
                continue
            x = pivot[[challenger, base]].dropna()
            if len(x) < 5:
                continue
            diff = x[challenger] - x[base]  # negative = challenger better
            try:
                t, p_t = stats.ttest_1samp(diff, 0.0, alternative="less")
            except Exception:
                t, p_t = np.nan, np.nan
            try:
                w_p = stats.wilcoxon(diff, alternative="less").pvalue if np.any(np.abs(diff) > EPS) else np.nan
            except Exception:
                w_p = np.nan
            rows.append(dict(
                target=target,
                challenger=challenger,
                baseline=base,
                n_folds=int(len(x)),
                challenger_mae=float(x[challenger].mean()),
                baseline_mae=float(x[base].mean()),
                mae_improvement=float(x[base].mean() - x[challenger].mean()),
                pct_improvement=float((x[base].mean() - x[challenger].mean()) / max(abs(x[base].mean()), EPS)),
                paired_t=float(t) if np.isfinite(t) else np.nan,
                p_t_less=float(p_t) if np.isfinite(p_t) else np.nan,
                p_wilcoxon_less=float(w_p) if np.isfinite(w_p) else np.nan,
            ))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["target", "p_t_less", "baseline"]).reset_index(drop=True)
    return out


def _sharpe(x: np.ndarray, periods_per_year: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return float(np.mean(x) / max(np.std(x), EPS) * np.sqrt(periods_per_year))


def _max_dd(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(cum)
    return float(np.min(cum - peak)) if len(x) else np.nan


def selection_backtest(preds: pd.DataFrame, target_for_selection: str, cfg: CFG) -> pd.DataFrame:
    """Sector-selection diagnostic using predicted target. Uses next_ret as realized return."""
    g = preds[(preds["target"] == target_for_selection)].copy()
    if g.empty or "next_ret" not in g.columns:
        return pd.DataFrame()
    rows = []
    ppy = 252.0 / max(cfg.rebal_days, 1)
    for fs, gf in g.groupby("feature_set"):
        rets = []
        bench = []
        dates = []
        for fold, h in gf.groupby("fold_id"):
            h = h.dropna(subset=["y_pred", "next_ret"])
            if len(h) < cfg.top_k_sectors:
                continue
            # If selecting vol/dispersion, lower prediction is better. Otherwise higher is better.
            ascending = target_for_selection in {"next_vol", "next_disp_vol", "next_disp_mean"}
            pick = h.sort_values("y_pred", ascending=ascending).head(cfg.top_k_sectors)
            turnover_cost = cfg.tc  # approximate one rebalance; intentionally conservative simplification
            rets.append(float(pick["next_ret"].mean() - turnover_cost))
            bench.append(float(h["next_ret"].mean()))
            dates.append(h["target_end"].iloc[0])
        if len(rets) < 5:
            continue
        rets_arr = np.array(rets)
        bench_arr = np.array(bench)
        rows.append(dict(
            feature_set=fs,
            selection_target=target_for_selection,
            n_folds=int(len(rets_arr)),
            mean_ret=float(np.mean(rets_arr)),
            ann_ret=float(np.mean(rets_arr) * ppy),
            ann_vol=float(np.std(rets_arr) * np.sqrt(ppy)),
            sharpe=_sharpe(rets_arr, ppy),
            bench_sharpe=_sharpe(bench_arr, ppy),
            excess_sharpe=_sharpe(rets_arr - bench_arr, ppy),
            max_dd=_max_dd(rets_arr),
            hit=float(np.mean(rets_arr > 0)),
            mean_excess=float(np.mean(rets_arr - bench_arr)),
        ))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["selection_target", "sharpe"], ascending=[True, False]).reset_index(drop=True)
    return out


# =============================================================================
# Plots and reporting
# =============================================================================

def gen_plots(panel: pd.DataFrame, preds: pd.DataFrame, summary: pd.DataFrame, tests: pd.DataFrame, cfg: CFG) -> None:
    if not HAS_MPL:
        return
    os.makedirs(PLOT_DIR, exist_ok=True)

    # 1. GRT fold MAE timeline.
    if not panel.empty:
        fold_mae = panel.groupby("fold_id").agg(train_end=("train_end", "first"), fold_grt_mae=("fold_grt_mae", "mean"))
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(pd.to_datetime(fold_mae["train_end"]), fold_mae["fold_grt_mae"], lw=1.0)
        ax.axhline(fold_mae["fold_grt_mae"].mean(), ls="--", label=f"mean={fold_mae['fold_grt_mae'].mean():.4f}")
        ax.axhline(0.005, ls=":", label="v19 target 0.005")
        ax.set_title("GRT consistency error timeline")
        ax.set_ylabel("fold GRT LOO-MAE")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "1_grt_consistency_timeline.png"), dpi=150)
        plt.close(fig)

    # 2. Benchmark MAE by target.
    if not summary.empty:
        for target in summary["target"].unique():
            sub = summary[summary["target"] == target].sort_values("mae").head(12)
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.bar(sub["feature_set"], sub["mae"])
            ax.set_title(f"Walk-forward MAE benchmark — {target}")
            ax.set_ylabel("MAE")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(PLOT_DIR, f"2_mae_benchmark_{target}.png"), dpi=150)
            plt.close(fig)

    # 3. Hybrid improvement table plot.
    if not tests.empty:
        sub = tests[tests["challenger"] == "hybrid"].copy()
        sub = sub[sub["baseline"].isin(["pca", "factor", "lowvol", "rule_lowvol", "previous_window", "grt", "eigen", "operator"])]
        if not sub.empty:
            for target in sub["target"].unique():
                h = sub[sub["target"] == target].sort_values("pct_improvement", ascending=False)
                fig, ax = plt.subplots(figsize=(11, 4))
                ax.bar(h["baseline"], h["pct_improvement"] * 100)
                ax.axhline(0, lw=0.8)
                ax.set_title(f"Hybrid MAE improvement vs baselines — {target}")
                ax.set_ylabel("MAE improvement (%)")
                ax.tick_params(axis="x", rotation=35)
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(PLOT_DIR, f"3_hybrid_improvement_{target}.png"), dpi=150)
                plt.close(fig)

    # 4. GRT error vs future stress.
    if not panel.empty:
        pairs = [("grt_abs_err", "next_vol"), ("grt_abs_err", "next_mdd"), ("grt_abs_err", "next_sharpe"), ("op_ds_std", "next_vol")]
        for x, y in pairs:
            if x in panel.columns and y in panel.columns:
                h = panel[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(h) > 20:
                    fig, ax = plt.subplots(figsize=(6, 5))
                    ax.scatter(h[x], h[y], s=16, alpha=0.6)
                    try:
                        sl, it, r, p, _ = stats.linregress(h[x], h[y])
                        xx = np.linspace(h[x].min(), h[x].max(), 100)
                        ax.plot(xx, it + sl * xx, lw=1.2, label=f"r={r:.2f}, p={p:.3g}")
                        ax.legend()
                    except Exception:
                        pass
                    ax.set_title(f"{x} vs {y}")
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    ax.grid(alpha=0.3)
                    fig.tight_layout()
                    fig.savefig(os.path.join(PLOT_DIR, f"4_{x}_vs_{y}.png"), dpi=150)
                    plt.close(fig)

    # 5. Rolling rank IC for hybrid.
    if not preds.empty:
        for target in ["next_sharpe", "next_vol", "next_mdd", "next_H"]:
            h = preds[(preds["target"] == target) & (preds["feature_set"] == "hybrid")].copy()
            if h.empty:
                continue
            ic = h.groupby("fold_id").apply(rank_ic).dropna()
            if len(ic) > 5:
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(ic.index, ic.rolling(10, min_periods=3).mean(), lw=1.2, label="rolling 10-fold IC")
                ax.axhline(0, lw=0.8)
                ax.set_title(f"Hybrid rolling rank IC — {target}")
                ax.set_xlabel("fold")
                ax.set_ylabel("Spearman IC")
                ax.grid(alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(PLOT_DIR, f"5_hybrid_rankic_{target}.png"), dpi=150)
                plt.close(fig)


def save_outputs(panel: pd.DataFrame, preds: pd.DataFrame, summary: pd.DataFrame,
                 tests: pd.DataFrame, bt: pd.DataFrame, cfg: CFG) -> None:
    os.makedirs(OUT, exist_ok=True)
    panel.to_csv(os.path.join(OUT, "panel_features.csv"), index=False)
    preds.to_csv(os.path.join(OUT, "predictions.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "benchmark_summary.csv"), index=False)
    tests.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
    bt.to_csv(os.path.join(OUT, "selection_backtest.csv"), index=False)
    with open(os.path.join(OUT, "v27_results.pkl"), "wb") as f:
        pickle.dump(dict(panel=panel, preds=preds, summary=summary, tests=tests, selection_backtest=bt, cfg=cfg.__dict__), f)


def print_report(summary: pd.DataFrame, tests: pd.DataFrame, bt: pd.DataFrame) -> None:
    print("\n" + "═" * 88)
    print("GRT v27 HYBRID — RESULTS")
    print("═" * 88)
    if summary.empty:
        print("No prediction summary generated.")
        return
    targets = [t for t in TARGETS if t in set(summary["target"])]
    for target in targets:
        print(f"\nTarget: {target}")
        sub = summary[summary["target"] == target].sort_values("mae")
        cols = ["feature_set", "n_folds", "mae", "rmse", "rank_ic_mean", "rank_ic_t"]
        print(sub[cols].head(10).to_string(index=False, justify="left", float_format=lambda x: f"{x: .5f}"))
        ht = tests[(tests["target"] == target) & (tests["challenger"] == "hybrid")].copy()
        ht = ht[ht["baseline"].isin(["pca", "factor", "lowvol", "rule_lowvol", "previous_window", "grt", "eigen", "operator"])]
        if not ht.empty:
            print("  Hybrid paired MAE tests:")
            print(ht[["baseline", "n_folds", "mae_improvement", "pct_improvement", "p_t_less", "p_wilcoxon_less"]]
                  .sort_values("p_t_less").to_string(index=False, justify="left", float_format=lambda x: f"{x: .5f}"))
    if not bt.empty:
        print("\nSelection diagnostic:")
        print(bt[["feature_set", "selection_target", "n_folds", "ann_ret", "sharpe", "bench_sharpe", "excess_sharpe", "max_dd", "hit"]]
              .sort_values(["selection_target", "sharpe"], ascending=[True, False])
              .head(20).to_string(index=False, justify="left", float_format=lambda x: f"{x: .5f}"))
    print(f"\nSaved outputs -> {OUT}")


# =============================================================================
# Data loading
# =============================================================================

def load_from_v10(refresh: bool) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    sys.path.insert(0, SCRIPT_DIR)
    from fetch_v10 import build_v10_dataset  # type: ignore
    ds = build_v10_dataset(refresh=refresh)
    return ds["log_ret"], ds["sector_tickers"]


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

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GRT v27 hybrid spectral-roughness predictive harness")
    ap.add_argument("--refresh", action="store_true", help="Refresh fetch_v10 dataset if using v10 mode")
    ap.add_argument("--returns-csv", type=str, default=None, help="Manual returns CSV path")
    ap.add_argument("--sector-map-csv", type=str, default=None, help="Manual sector map CSV path with ticker,sector columns")
    ap.add_argument("--train-window", type=int, default=504)
    ap.add_argument("--rebal", type=int, default=42)
    ap.add_argument("--target-window", type=int, default=252)
    ap.add_argument("--sub-win", type=int, default=252)
    ap.add_argument("--cal-step", type=int, default=63)
    ap.add_argument("--min-sec-size", type=int, default=10)
    ap.add_argument("--model", type=str, default="ridge", choices=["ridge", "huber", "extratrees"])
    ap.add_argument("--top-k-sectors", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CFG(
        train_window=args.train_window,
        rebal_days=args.rebal,
        target_window=args.target_window,
        sub_win=args.sub_win,
        cal_step=args.cal_step,
        min_sec_size=args.min_sec_size,
        model=args.model,
        top_k_sectors=args.top_k_sectors,
        verbose=0 if args.quiet else 1,
    )
    t0 = time.time()
    print("█" * 88)
    print("GRT v27 — HYBRID SPECTRAL-ROUGHNESS CONSISTENCY HARNESS")
    print("GRT MAE + d_s + c/a + eigenvector signatures + operator disagreement")
    print("█" * 88)

    if args.returns_csv and args.sector_map_csv:
        R, ST = load_from_csv(args.returns_csv, args.sector_map_csv)
    else:
        R, ST = load_from_v10(args.refresh)

    R = clean_returns(R, cfg)
    avail = set(R.columns)
    ST = {s: [t for t in tks if t in avail] for s, tks in ST.items()}
    ST = {s: tks for s, tks in ST.items() if len(tks) >= cfg.min_sec_size}

    print(f"Data: instruments={len(R.columns)} days={len(R)} sectors={len(ST)}")
    print(f"Range: {R.index[0]} -> {R.index[-1]}")
    print(f"Config: train={cfg.train_window} target={cfg.target_window} step={cfg.rebal_days} model={cfg.model}")

    print("\n[1] Building GRT/v26 hybrid panel...")
    panel = build_panel(R, ST, cfg)
    if panel.empty:
        print("ERROR: panel is empty. Check data and sector map.")
        return
    print(f"Panel rows: {len(panel)} | folds: {panel.fold_id.nunique()} | sectors/fold≈{len(panel)/max(panel.fold_id.nunique(),1):.1f}")

    print("\n[2] Walk-forward prediction benchmarks...")
    preds = walk_forward_predictions(panel, cfg)
    preds = add_rule_baselines(panel, preds, cfg)
    summary = evaluate_predictions(preds)
    tests = paired_tests(preds, challenger="hybrid")

    print("\n[3] Selection diagnostics...")
    bt_parts = []
    for sel_target in ["next_sharpe", "next_mdd", "next_vol"]:
        bt = selection_backtest(preds, sel_target, cfg)
        if not bt.empty:
            bt_parts.append(bt)
    bt_all = pd.concat(bt_parts, ignore_index=True) if bt_parts else pd.DataFrame()

    print("\n[4] Plots and files...")
    gen_plots(panel, preds, summary, tests, cfg)
    save_outputs(panel, preds, summary, tests, bt_all, cfg)
    print_report(summary, tests, bt_all)
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
