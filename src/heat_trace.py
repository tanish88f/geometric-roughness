"""The heat-trace estimate of the spectral dimension."""
import numpy as np
from scipy import stats


def heat_ds(eigs, pctl=25):
    """Estimate of d_s: the pctl-th percentile of -2 dlog P / dlog t on its plateau, for t between 1/lambda_max
    and 1/lambda_min, with P(t) = sum_k w_k exp(-lambda_k t) and weights one half at the two ends.
    Returns (estimate, relative spread on the plateau, R^2 of the plateau fit)."""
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
    ends = 0.5 * (np.exp(-lmx * s) + np.exp(-lmn * s))
    lt = np.log(np.maximum(theta - ends, 1e-30))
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
    plateau = v & (np.abs(slopes - med) < max(2.0 * mad, 0.05))
    if plateau.sum() >= 5:
        dr = float(np.percentile(slopes[plateau], pctl))
        ix = np.where(plateau)[0]
        _, _, r, *_ = stats.linregress(ls[ix[0]:ix[-1] + 1], lt[ix[0]:ix[-1] + 1])
        return dr, float(np.std(slopes[plateau]) / max(abs(dr), 0.01)), float(r * r)
    return float(med), 99.0, 0.0


def local_slope(lam, points=200):
    """-2 dlog P / dlog t at points of the range [1/lambda_max, 1/lambda_min], weights one half at both ends."""
    lam = np.sort(np.asarray(lam, float))
    lam = lam[lam > 1e-10]
    w = np.ones(len(lam))
    w[0] = w[-1] = 0.5
    t = np.logspace(np.log10(1 / lam[-1]), np.log10(1 / lam[0]), points)
    e = np.exp(-np.outer(t, lam))
    return t, 2 * t * (e @ (w * lam)) / (e @ w)
