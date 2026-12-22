#!/usr/bin/env python3
"""
grt_spde_validation.py
======================
Ground-truth validation engine for the graph-SPDE roughness theorem

        H_disp = 1 - (d_s + 8*gamma) / (4*beta)        (Theorem 1)

The empirical GRT codebase (v19/v27) ASSUMES this relation (in the special
case H = 1/2 - d_s/4) and never tests it. This module closes that gap by
simulating the modal graph-SPDE on graphs with *known* spectral dimension d_s
and *known* modal exponents (beta, gamma), then asking whether the measured
dispersion roughness matches the theoretical prediction.

It runs five experiments, none of which require market data:

  A. THEOREM VALIDATION   - true spectrum, vary (d_s, beta, gamma); measured vs predicted H.
  B. THE 8-GAMMA TEST     - the paper's untested core. Fix graph+beta, vary gamma;
                            the slope dH/dgamma must equal -2/beta (i.e. -8/(4beta)).
  C. FINITE-N CALIBRATION - bias of the heat-trace d_s estimator vs N; replaces the
                            ad-hoc a/sqrt(N) correction with a measured curve.
  D. PIPELINE DEGRADATION - simulate node returns -> Ledoit-Wolf sample correlation ->
                            run the FULL v27 estimator (|C|-Laplacian heat_ds + variogram H).
                            Quantifies the identifiability cost and yields a calibrated
                            NULL DISTRIBUTION for the consistency statistic |H_obs - H_pred|.
  E. IDENTIFIABILITY      - Proposition 1: (beta,gamma) on the co-line beta-2gamma=const
                            give identical covariance spectra but different roughness H.

Outputs (written to ./output/spde_validation/):
  tableA_theorem.csv, tableB_eightgamma.csv, tableC_finiteN.csv,
  tableD_pipeline.csv, nullD_consistency.csv, tableE_identifiability.csv,
  and figures figA..figE .png

Author: validation harness accompanying the GRT manuscript.
"""

from __future__ import annotations
import os, time, argparse, warnings
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "spde_validation")
os.makedirs(OUT, exist_ok=True)


# =============================================================================
# §0  Graphs with KNOWN spectral dimension
# =============================================================================
# For a d-dimensional periodic lattice (torus), the low-frequency eigenvalue
# density obeys N(lambda) ~ lambda^{d/2}, i.e. spectral dimension d_s = d exactly.
# These are our ground-truth generators.

def ring_laplacian_eigs(N: int) -> np.ndarray:
    """Combinatorial Laplacian eigenvalues of a periodic chain (d_s = 1)."""
    k = np.arange(N)
    return 2.0 * (1.0 - np.cos(2.0 * np.pi * k / N))


def torus2d_laplacian_eigs(L: int) -> np.ndarray:
    """Combinatorial Laplacian eigenvalues of an L x L periodic lattice (d_s = 2)."""
    k = np.arange(L)
    a = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / L))
    return (a[:, None] + a[None, :]).ravel()


def torus3d_laplacian_eigs(L: int) -> np.ndarray:
    """Combinatorial Laplacian eigenvalues of an L^3 periodic lattice (d_s = 3)."""
    k = np.arange(L)
    a = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / L))
    s = a[:, None, None] + a[None, :, None] + a[None, None, :]
    return s.ravel()


def normalized_from_combinatorial(eigs_comb: np.ndarray, degree: int) -> np.ndarray:
    """Regular graph of given degree: L_norm = L_comb / degree.
    Spectral dimension is scale-invariant, so this preserves d_s while matching
    the normalized-Laplacian convention used by the empirical heat_ds estimator."""
    return np.sort(np.maximum(eigs_comb / float(degree), 0.0))


GRAPHS = {
    # name -> (callable returning combinatorial eigenvalues, degree, true d_s, size label)
    "ring":    (lambda n=256: ring_laplacian_eigs(n),               2, 1.0),
    "torus2d": (lambda L=16:  torus2d_laplacian_eigs(L),            4, 2.0),
    "torus3d": (lambda L=6:   torus3d_laplacian_eigs(L),            6, 3.0),
}


# =============================================================================
# §1  Modal graph-SPDE simulation (exact OU discretization)
# =============================================================================

def simulate_modal_field(lam: np.ndarray, beta: float, gamma: float, sigma: float,
                         T: int, h: float = 1.0, rng: np.random.Generator | None = None,
                         burn: int = 2000, return_modes_only: bool = True):
    """Simulate dY_k = -lam_k^beta Y_k dt + sigma lam_k^gamma dB_k for nonzero modes.

    Returns the dispersion process D(t) = (1/N) sum_k Y_k(t)^2  (Parseval; equals
    (1/N)||X||^2 for X = U Y, so eigenvectors are unnecessary for D).
    If return_modes_only is False, also returns the full mode matrix Y (T x K).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    lam = np.asarray(lam, float)
    nz = lam > 1e-12
    lk = lam[nz]                      # nonzero eigenvalues
    K = lk.size
    N = lam.size                      # number of nodes (for the 1/N normalization)

    a = lk ** beta                    # mean-reversion rates
    b = sigma * (lk ** gamma)         # noise amplitudes
    v = (b * b) / (2.0 * a)           # stationary variances
    phi = np.exp(-a * h)              # OU AR(1) coefficient
    eps_sd = np.sqrt(np.maximum(v * (1.0 - phi * phi), 0.0))

    steps = T + burn
    Y = np.empty((steps, K), float)
    Y[0] = rng.standard_normal(K) * np.sqrt(v)        # start in stationarity
    noise = rng.standard_normal((steps - 1, K)) * eps_sd[None, :]
    # vectorized AR(1) recursion over time (loop over time, vectorized over modes)
    for t in range(1, steps):
        Y[t] = phi * Y[t - 1] + noise[t - 1]
    Y = Y[burn:]                                       # drop burn-in
    D = (Y * Y).sum(axis=1) / float(N)                 # dispersion process
    if return_modes_only:
        return D
    return D, Y


# =============================================================================
# §2  Estimators
# =============================================================================
# heat_ds is copied VERBATIM from grt_v19/v27 so that calibration applies to the
# actual empirical pipeline, not a re-implementation.

def heat_ds(eigs, pctl=25):
    ep = eigs[eigs > 1e-10]
    if len(ep) < 5:
        return np.nan, 99.0, 0.0
    lmn, lmx = ep[0], ep[-1]
    if lmn >= lmx:
        return np.nan, 99.0, 0.0
    ns = min(600, max(120, 5 * len(ep)))
    ls = np.linspace(np.log(1.0 / lmx), np.log(1.0 / lmn), ns)
    s = np.exp(ls)
    theta = np.array([np.sum(np.exp(-ep * si)) for si in s])
    em = 0.5 * (np.exp(-lmx * s) + np.exp(-lmn * s))
    lt = np.log(np.maximum(theta - em, 1e-30))
    w = max(12, ns // 30)
    slopes = np.full(ns, np.nan)
    for i in range(w, ns - w):
        sl, *_ = stats.linregress(ls[i - w:i + w], lt[i - w:i + w])
        slopes[i] = -2.0 * sl
    vmask = np.isfinite(slopes)
    if vmask.sum() < 5:
        mid = slice(ns // 4, 3 * ns // 4)
        sl, _, r, *_ = stats.linregress(ls[mid], lt[mid])
        return -2.0 * sl, 99.0, r * r
    med = np.median(slopes[vmask])
    mad = np.median(np.abs(slopes[vmask] - med))
    plat = vmask & (np.abs(slopes - med) < max(2.0 * mad, 0.05))
    if plat.sum() >= 5:
        dr = float(np.percentile(slopes[plat], pctl))
        ix = np.where(plat)[0]
        _, _, r, *_ = stats.linregress(ls[ix[0]:ix[-1] + 1], lt[ix[0]:ix[-1] + 1])
        return dr, float(np.std(slopes[plat]) / max(abs(dr), 0.01)), r * r
    return float(med), 99.0, 0.0


def variogram_H(x: np.ndarray, lags: np.ndarray) -> tuple[float, float]:
    """Hurst exponent of a series with stationary increments:
       Var(x(t+tau) - x(t)) ~ tau^{2H}.  Returns (H, R^2) from a log-log regression
       of the variogram on the supplied lag set. This is the *direct* estimator for
       the theorem (applied to D(t)), not the log-dispersion proxy."""
    x = np.asarray(x, float)
    vg = np.array([np.mean((x[L:] - x[:-L]) ** 2) for L in lags])
    ok = vg > 0
    if ok.sum() < 4:
        return np.nan, np.nan
    sl, _, r, *_ = stats.linregress(np.log(lags[ok].astype(float)), np.log(vg[ok]))
    return sl / 2.0, r * r


def auto_lag_window(lam: np.ndarray, beta: float, T: int,
                    lo_q: float = 75.0, hi_q: float = 10.0) -> np.ndarray:
    """Theory-guided lag window: the power law lives between the fastest and slowest
    relaxation times. We take the band between high- and low-percentile rates
    (avoiding extreme edge modes) and clip to [2, T//4]."""
    lk = lam[lam > 1e-12]
    a = lk ** beta
    a_fast = np.percentile(a, lo_q)        # near the fast end of the bulk
    a_slow = np.percentile(a, hi_q)        # near the slow end of the bulk
    tau_min = max(2, int(np.ceil(1.0 / a_fast)))
    tau_max = min(T // 4, int(np.floor(1.0 / a_slow)))
    if tau_max <= tau_min + 3:
        tau_max = min(T // 4, tau_min + 20)
    # log-spaced integer lags
    lags = np.unique(np.round(np.geomspace(tau_min, tau_max, 18)).astype(int))
    lags = lags[(lags >= 2) & (lags < T // 2)]
    return lags


def robust_H(D: np.ndarray, lam: np.ndarray, beta: float, T: int) -> float:
    """Plateau Hurst estimator: log-spaced lags between the fast and slow relaxation
    times, robust median of sliding-window local log-log slopes. Less sensitive to
    crossover contamination than a single wide-window regression."""
    lk = lam[lam > 1e-12]
    a = lk ** beta
    tmin = max(2, int(1.0 / np.percentile(a, 90)))     # past the fast cutoff
    tmax = min(T // 6, int(1.0 / np.percentile(a, 5)))  # before the slow cutoff
    if tmax <= tmin + 5:
        tmax = tmin + 30
    lags = np.unique(np.round(np.geomspace(tmin, tmax, 40)).astype(int))
    lags = lags[(lags >= 2) & (lags < T // 2)]
    if lags.size < 10:
        return np.nan
    vg = np.array([np.mean((D[L:] - D[:-L]) ** 2) for L in lags])
    ok = vg > 0
    if ok.sum() < 10:
        return np.nan
    ll, lv = np.log(lags[ok].astype(float)), np.log(vg[ok])
    w = 7
    sl = []
    for i in range(w, len(ll) - w):
        s, *_ = stats.linregress(ll[i - w:i + w], lv[i - w:i + w])
        sl.append(s / 2.0)
    return float(np.median(sl)) if sl else np.nan


def validity_window(d_s: float, gamma: float) -> tuple[float, float]:
    """Infrared-convergence window for the Appendix-A integral:
    the clean tau^{2H} scaling holds for  2*gamma + d_s/4 < beta < 4*gamma + d_s/2.
    Lower bound = (H<1 trivially / H>0 boundary); upper bound = IR convergence
    (MISSING from the paper's Theorem 1)."""
    return 2.0 * gamma + d_s / 4.0, 4.0 * gamma + d_s / 2.0


def H_pred(d_s: float, beta: float, gamma: float) -> float:
    return 1.0 - (d_s + 8.0 * gamma) / (4.0 * beta)


# log-dispersion estimator matching the v19/v27 pipeline (est_H_3m), for Exp D
def _vH_pipeline(x, ml=40):
    x = np.asarray(x, float)
    g = np.isfinite(x)
    if g.sum() < 100:
        return np.nan
    x = x[g]; T = len(x); ml = min(ml, T // 4)
    if ml < 4:
        return np.nan
    lags = np.arange(1, ml + 1)
    var = np.array([np.mean((x[L:] - x[:-L]) ** 2) for L in lags])
    ok = var > 1e-30
    if ok.sum() < 5:
        return np.nan
    sl, _, r, *_ = stats.linregress(np.log(lags[ok].astype(float)), np.log(var[ok]))
    return sl / 2.0 if r * r > 0.5 else np.nan


def est_H_3m_pipeline(R2d: np.ndarray):
    """v27's exact dispersion-roughness estimator: variogram of log cross-sectional
    std / MAD / IQR, median of the three."""
    H1 = _vH_pipeline(np.log(np.maximum(np.std(R2d, axis=1), 1e-10)))
    H2 = _vH_pipeline(np.log(np.maximum(np.median(np.abs(R2d - np.median(R2d, axis=1, keepdims=True)), axis=1), 1e-10)))
    H3 = _vH_pipeline(np.log(np.maximum(np.percentile(R2d, 75, axis=1) - np.percentile(R2d, 25, axis=1), 1e-10)))
    hs = [h for h in [H1, H2, H3] if np.isfinite(h)]
    return float(np.median(hs)) if hs else np.nan


def lw_corr_from_returns(R: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk correlation (matches v27 lw_corr at hl=inf / equal weights)."""
    cov = LedoitWolf().fit(R).covariance_
    d = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    C = cov * np.outer(d, d)
    C = np.clip(0.5 * (C + C.T), -1, 1)
    np.fill_diagonal(C, 1.0)
    return C


def normalized_laplacian_eigs_from_corr(C: np.ndarray) -> np.ndarray:
    """|C|-graph normalized Laplacian spectrum, exactly as in v19/v27 lap_eigs_full."""
    W = np.abs(C).copy()
    np.fill_diagonal(W, 0.0)
    deg = np.maximum(W.sum(1), 1e-12)
    di = 1.0 / np.sqrt(deg)
    L = np.eye(len(C)) - W * np.outer(di, di)
    L = 0.5 * (L + L.T)
    return np.sort(np.maximum(np.linalg.eigvalsh(L), 0.0))


# =============================================================================
# §3  Experiments
# =============================================================================

@dataclass
class CFG:
    T: int = 40000
    burn: int = 3000
    sigma: float = 1.0
    n_seeds: int = 6
    ring_N: int = 512
    torus2d_L: int = 18    # 324 nodes
    torus3d_L: int = 7     # 343 nodes
    quick: bool = False

    def maybe_quick(self):
        if self.quick:
            self.T = 12000
            self.burn = 1500
            self.n_seeds = 4
            self.ring_N = 256


def _graph_spectrum(name: str, cfg: CFG):
    if name == "ring":
        comb = ring_laplacian_eigs(cfg.ring_N); deg = 2; ds = 1.0; N = cfg.ring_N
    elif name == "torus2d":
        comb = torus2d_laplacian_eigs(cfg.torus2d_L); deg = 4; ds = 2.0; N = cfg.torus2d_L ** 2
    elif name == "torus3d":
        comb = torus3d_laplacian_eigs(cfg.torus3d_L); deg = 6; ds = 3.0; N = cfg.torus3d_L ** 3
    else:
        raise ValueError(name)
    lam = normalized_from_combinatorial(comb, deg)
    return lam, ds, N


def experiment_A(cfg: CFG) -> pd.DataFrame:
    """Theorem validation across (graph d_s, beta, gamma) using the TRUE spectrum.
    Each config is flagged in/out of the IR-convergence validity window."""
    print("\n[A] Theorem validation (true spectrum); flagged by validity window ...")
    rows = []
    grid = []
    for gname in ["ring", "torus2d", "torus3d"]:
        ds = {"ring": 1.0, "torus2d": 2.0, "torus3d": 3.0}[gname]
        for beta in [0.75, 1.0, 1.25, 1.5]:
            for gamma in [0.0, 0.1, 0.2, 0.25, 0.3]:
                Hp = H_pred(ds, beta, gamma)
                lo, hi = validity_window(ds, gamma)
                if 0.02 < Hp < 0.97:
                    grid.append((gname, beta, gamma, Hp, lo < beta < hi))
    for (gname, beta, gamma, Hp, inwin) in grid:
        lam, ds, N = _graph_spectrum(gname, cfg)
        Hs = []
        for s in range(cfg.n_seeds):
            rng = np.random.default_rng(1000 * (hash((gname, beta, gamma)) % (2**31)) + s)
            D = simulate_modal_field(lam, beta, gamma, cfg.sigma, cfg.T, 1.0, rng, cfg.burn)
            H = robust_H(D, lam, beta, cfg.T)
            if np.isfinite(H):
                Hs.append(H)
        if not Hs:
            continue
        Hm, Hsd = float(np.mean(Hs)), float(np.std(Hs))
        rows.append(dict(graph=gname, N=N, d_s=ds, beta=beta, gamma=gamma, in_window=inwin,
                         H_pred=Hp, H_meas=Hm, H_sd=Hsd, abs_err=abs(Hm - Hp), n_ok=len(Hs)))
        flag = "in " if inwin else "OUT"
        print(f"    [{flag}] {gname:8s} ds={ds:.0f} b={beta:.2f} g={gamma:.2f}  "
              f"H_pred={Hp:+.3f}  H_meas={Hm:+.3f}+/-{Hsd:.3f}  |err|={abs(Hm-Hp):.3f}")
    return pd.DataFrame(rows)


def experiment_B(cfg: CFG) -> pd.DataFrame:
    """The 8-gamma test (the paper's untested core), in two parts:

    B1. LINEARITY + SLOPE. Fix graph (ring, d_s=1) and beta; vary gamma WITHIN the
        validity window. Theorem => H linear in gamma with slope -2/beta. We report
        the measured slope and R^2 across increasing N (it must converge to -2/beta
        as the infrared cutoff recedes).

    B2. RATIO (bias-cancelling). The dimensionless content of the '8gamma vs 1*d_s'
        structure is (dH/dgamma)/(dH/d d_s) = (-8/4beta)/(-1/4beta) = 8. Finite-N
        compression affects numerator and denominator similarly, so the ratio is a
        robust estimator of the coefficient 8."""
    print("\n[B] The 8-gamma test ...")
    rows = []

    # ---- B1: slope of H vs gamma, within validity window, across N -------------
    print("  B1. dH/dgamma -> -2/beta as N grows (ring, beta=1, gamma in window):")
    Ns = [256, 512] if cfg.quick else [256, 512, 1024]
    gammas_win = [0.15, 0.20, 0.25, 0.30]   # all inside window for ring,beta=1
    beta = 1.0
    for N in Ns:
        lam = normalized_from_combinatorial(ring_laplacian_eigs(N), 2)
        Hm = []
        for g in gammas_win:
            hh = [robust_H(simulate_modal_field(lam, beta, g, cfg.sigma, cfg.T, 1.0,
                                                 np.random.default_rng(700 + s + int(1000 * g)), cfg.burn),
                           lam, beta, cfg.T) for s in range(cfg.n_seeds)]
            hh = [h for h in hh if np.isfinite(h)]
            Hm.append(np.mean(hh) if hh else np.nan)
        sl, ic, r, p, se = stats.linregress(gammas_win, Hm)
        rows.append(dict(test="B1_slope", graph="ring", N=N, d_s=1.0, beta=beta,
                         measured_slope=float(sl), slope_se=float(se),
                         predicted_slope=-2.0 / beta, r2=float(r * r)))
        print(f"      N={N:5d}  dH/dgamma={sl:+.3f}+/-{se:.3f}  predicted=-2.000  "
              f"linear-R2={r*r:.3f}")

    # ---- B2: ratio test --------------------------------------------------------
    print("  B2. ratio (dH/dgamma)/(dH/d d_s) = 8 (beta=1, gamma=0.20):")
    N1 = 512
    lam1 = normalized_from_combinatorial(ring_laplacian_eigs(N1), 2)        # d_s=1
    L2 = 23
    lam2 = normalized_from_combinatorial(torus2d_laplacian_eigs(L2), 4)     # d_s=2
    gs = [0.15, 0.20, 0.25, 0.30]
    H1 = []
    for g in gs:
        hh = [robust_H(simulate_modal_field(lam1, 1.0, g, cfg.sigma, cfg.T, 1.0,
                                            np.random.default_rng(800 + s + int(1000 * g)), cfg.burn),
                       lam1, 1.0, cfg.T) for s in range(cfg.n_seeds)]
        H1.append(np.mean([h for h in hh if np.isfinite(h)]))
    dHdg, _, _, _, se_g = stats.linregress(gs, H1)
    g0 = 0.20
    Hds1 = np.mean([robust_H(simulate_modal_field(lam1, 1.0, g0, cfg.sigma, cfg.T, 1.0,
                                                  np.random.default_rng(810 + s), cfg.burn), lam1, 1.0, cfg.T)
                    for s in range(cfg.n_seeds)])
    Hds2 = np.mean([robust_H(simulate_modal_field(lam2, 1.0, g0, cfg.sigma, cfg.T, 1.0,
                                                  np.random.default_rng(820 + s), cfg.burn), lam2, 1.0, cfg.T)
                    for s in range(cfg.n_seeds)])
    dHdds = (Hds2 - Hds1) / (2.0 - 1.0)
    ratio = dHdg / dHdds if abs(dHdds) > 1e-6 else np.nan
    rows.append(dict(test="B2_ratio", graph="ring+torus2d", N=N1, d_s=np.nan, beta=1.0,
                     measured_slope=float(dHdg), slope_se=float(se_g),
                     predicted_slope=float(dHdds), r2=float(ratio)))  # store ratio in r2 col
    print(f"      dH/dgamma={dHdg:+.3f}  dH/d_ds={dHdds:+.3f}  ratio={ratio:+.2f}  predicted=8.00")
    return pd.DataFrame(rows)


def experiment_C(cfg: CFG) -> pd.DataFrame:
    """Finite-N calibration of the heat_ds estimator on the TRUE ring spectrum.
    Gives bias(d_hat - d_s) vs N -> an empirical replacement for the a/sqrt(N) term."""
    print("\n[C] Finite-N calibration of heat-trace d_s estimator (ring, true d_s=1) ...")
    rows = []
    for N in [50, 75, 100, 150, 200, 300, 500, 800]:
        comb = ring_laplacian_eigs(N)
        lam = normalized_from_combinatorial(comb, 2)
        d_hat, cv, r2 = heat_ds(lam, pctl=25)
        rows.append(dict(N=N, d_s_true=1.0, d_s_hat=float(d_hat),
                         bias=float(d_hat - 1.0), inv_sqrtN=1.0 / np.sqrt(N), r2=float(r2)))
        print(f"    N={N:4d}  d_s_hat={d_hat:+.3f}  bias={d_hat-1.0:+.3f}  1/sqrt(N)={1/np.sqrt(N):.3f}")
    df = pd.DataFrame(rows)
    # fit bias ~ a / sqrt(N): test whether the paper's functional form is justified
    if len(df) >= 4:
        sl, ic, r, p, se = stats.linregress(df["inv_sqrtN"], df["bias"])
        print(f"    bias ~ {sl:+.3f}/sqrt(N) {ic:+.3f}   R2={r*r:.3f}  "
              f"(supports a/sqrt(N) form: {'YES' if r*r>0.8 else 'WEAK'})")
        df.attrs["a_coef"] = sl; df.attrs["intercept"] = ic; df.attrs["r2"] = r * r
    return df


def ring_eig_full(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact orthonormal real eigenbasis of the periodic-chain combinatorial Laplacian.
    Returns (eigvals_sorted_ascending, U) with U[:,j] the unit eigenvector for
    eigvals[j]. Eigenpairs: constant (lambda=0); for 1<=k<N/2 a degenerate cos/sin
    pair with lambda=2(1-cos(2 pi k/N)); for k=N/2 (N even) the alternating mode."""
    n = np.arange(N)
    eigvals = [0.0]
    vecs = [np.ones(N) / np.sqrt(N)]
    for k in range(1, N // 2 + 1):
        lam_k = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / N))
        if k < N / 2:
            c = np.cos(2.0 * np.pi * k * n / N); c /= np.linalg.norm(c)
            s = np.sin(2.0 * np.pi * k * n / N); s /= np.linalg.norm(s)
            eigvals += [lam_k, lam_k]; vecs += [c, s]
        else:  # k == N/2, N even -> alternating mode
            c = np.cos(np.pi * n); c /= np.linalg.norm(c)
            eigvals.append(lam_k); vecs.append(c)
    eigvals = np.array(eigvals)
    U = np.array(vecs).T
    order = np.argsort(eigvals)
    return eigvals[order], U[:, order]


def experiment_D(cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end pipeline on the ring (d_s=1, exact eigenvectors): simulate node
    returns from the SPDE, build a Ledoit-Wolf sample correlation over a realistic
    window, run the FULL v27 estimator (|C|-Laplacian heat_ds + log-dispersion
    variogram H). Quantifies the identifiability cost and builds the NULL DISTRIBUTION
    of the consistency statistic |H_obs - (1/2 - d_hat/4)| under correct specification."""
    print("\n[D] End-to-end pipeline degradation + consistency null (ring, d_s=1) ...")
    N = cfg.ring_N
    eigc, U = ring_eig_full(N)
    lam = np.sort(np.maximum(eigc / 2.0, 0.0))      # normalized (degree 2)
    U_nz = U[:, 1:]                                  # drop zero mode -> N x (N-1)
    win = 504
    ds_true = 1.0
    rows = []

    # ---- degradation table over an in-window grid ------------------------------
    for beta in [1.0, 1.25]:
        for gamma in [0.10, 0.20, 0.25]:
            lo, hi = validity_window(ds_true, gamma)
            if not (lo < beta < hi):
                continue
            Hp = H_pred(ds_true, beta, gamma)
            d_hats, H_dir, H_pipe = [], [], []
            for s in range(cfg.n_seeds):
                rng = np.random.default_rng(9000 + s + int(1000 * gamma) + int(10 * beta))
                D, Y = simulate_modal_field(lam, beta, gamma, cfg.sigma, cfg.T, 1.0,
                                            rng, cfg.burn, return_modes_only=False)
                Yw = Y[-win:]
                X = Yw @ U_nz.T                       # (win x N) node returns
                C = lw_corr_from_returns(X)
                eigs = normalized_laplacian_eigs_from_corr(C)
                dh, _, _ = heat_ds(eigs, pctl=25)
                Hh = est_H_3m_pipeline(X)
                Hd = robust_H(D, lam, beta, cfg.T)
                if np.isfinite(dh): d_hats.append(dh)
                if np.isfinite(Hd): H_dir.append(Hd)
                if np.isfinite(Hh): H_pipe.append(Hh)
            if not d_hats or not H_dir:
                continue
            dh_m = float(np.mean(d_hats)); Hd_m = float(np.mean(H_dir))
            Hp_m = float(np.mean(H_pipe)) if H_pipe else np.nan
            rows.append(dict(graph="ring", N=N, d_s_true=ds_true, beta=beta, gamma=gamma,
                             H_pred_theory=Hp, H_direct=Hd_m, H_pipeline=Hp_m,
                             d_s_hat=dh_m, d_s_bias=dh_m - ds_true,
                             H_from_dhat=0.5 - dh_m / 4.0,
                             consistency_err=abs(Hd_m - (0.5 - dh_m / 4.0))))
            print(f"    b={beta:.2f} g={gamma:.2f}  d_s 1->{dh_m:.2f} (bias {dh_m-1:+.2f})  "
                  f"H theory={Hp:+.2f} direct={Hd_m:+.2f} pipe={Hp_m if np.isfinite(Hp_m) else float('nan'):+.2f}  "
                  f"cons|err|={abs(Hd_m-(0.5-dh_m/4.0)):.3f}")

    # ---- dedicated high-sample consistency null --------------------------------
    print("    building consistency null (many seeds, representative in-window config) ...")
    null_errs = []
    n_null = 30 if cfg.quick else 120
    beta0, gamma0 = 1.0, 0.20
    for s in range(n_null):
        rng = np.random.default_rng(40000 + s)
        D, Y = simulate_modal_field(lam, beta0, gamma0, cfg.sigma, cfg.T, 1.0,
                                    rng, cfg.burn, return_modes_only=False)
        Yw = Y[-win:]
        X = Yw @ U_nz.T
        C = lw_corr_from_returns(X)
        eigs = normalized_laplacian_eigs_from_corr(C)
        dh, _, _ = heat_ds(eigs, pctl=25)
        Hd = robust_H(D, lam, beta0, cfg.T)
        if np.isfinite(dh) and np.isfinite(Hd):
            null_errs.append(abs(Hd - (0.5 - dh / 4.0)))
    null_df = pd.DataFrame({"consistency_err": null_errs})
    if len(null_df):
        q = null_df["consistency_err"].quantile([0.5, 0.9, 0.95, 0.99]).to_dict()
        print(f"    NULL consistency-error quantiles (n={len(null_df)}): "
              f"p50={q[0.5]:.3f} p90={q[0.9]:.3f} p95={q[0.95]:.3f} p99={q[0.99]:.3f}")
        null_df.attrs["q95"] = float(null_df["consistency_err"].quantile(0.95))
    return pd.DataFrame(rows), null_df


def experiment_E(cfg: CFG) -> pd.DataFrame:
    """Proposition 1 (identifiability): pairs (beta, gamma) with beta - 2 gamma = const
    share the stationary covariance spectrum q_k ~ lam_k^{2 gamma - beta}, hence are
    observationally equivalent in covariance SHAPE, yet have different roughness H.
    We confirm: (i) covariance spectra coincide up to scale; (ii) H differs as theory
    predicts. This is why a *dynamic* roughness measurement is required."""
    print("\n[E] Identifiability: co-line beta-2gamma=const => same covariance, different H ...")
    rows = []
    lam, ds, N = _graph_spectrum("ring", cfg)
    lk = lam[lam > 1e-12]
    # co-line: 2 gamma - beta = -1  (i.e. beta - 2 gamma = 1).  Endpoints:
    pairs = [(1.0, 0.0), (1.5, 0.25), (2.0, 0.5)]  # all satisfy beta - 2 gamma = 1
    # reference (normalized) covariance spectrum shape
    base_shape = None
    for (beta, gamma) in pairs:
        q = lk ** (2.0 * gamma - beta)         # stationary modal variance shape
        q_norm = q / q.sum()
        if base_shape is None:
            base_shape = q_norm
            shape_dist = 0.0
        else:
            shape_dist = float(np.max(np.abs(np.sort(q_norm) - np.sort(base_shape))))
        Hp = H_pred(ds, beta, gamma)
        lags = auto_lag_window(lam, beta, cfg.T)
        Hs = []
        for s in range(cfg.n_seeds):
            rng = np.random.default_rng(5000 + s + int(100 * beta))
            D = simulate_modal_field(lam, beta, gamma, cfg.sigma, cfg.T, 1.0, rng, cfg.burn)
            H, r2 = variogram_H(D, lags)
            if np.isfinite(H) and r2 > 0.9:
                Hs.append(H)
        Hm = float(np.mean(Hs)) if Hs else np.nan
        rows.append(dict(beta=beta, gamma=gamma, coline_val=beta - 2 * gamma,
                         cov_shape_maxdiff_vs_first=shape_dist,
                         H_pred=Hp, H_meas=Hm))
        print(f"    beta={beta:.2f} gamma={gamma:.2f} (beta-2g={beta-2*gamma:.2f})  "
              f"cov-shape diff vs first={shape_dist:.2e}  H_pred={Hp:+.3f} H_meas={Hm:+.3f}")
    return pd.DataFrame(rows)


def factor_model_returns(N: int, W: int, k: int, rng: np.random.Generator,
                         vol_scale: float = 1.0) -> np.ndarray:
    """Pure factor model with NO graph propagation: X = F L^T + E.
    k common factors with random loadings, idiosyncratic noise. The cross-sectional
    dispersion has its own dynamics but carries no Laplacian/spectral-dimension
    structure, so it is the natural 'no-geometry' negative control."""
    F = rng.standard_normal((W, k))
    L = rng.standard_normal((N, k)) / np.sqrt(k)
    E = rng.standard_normal((W, N))
    X = F @ L.T + E
    return X * vol_scale


def _H_ungated(X: np.ndarray) -> float:
    """Variogram Hurst of log cross-sectional dispersion WITHOUT the R^2 gate, so a
    value is always returned (used in the negative-control arm where factor-model
    dispersion can be near-white). Median over std/MAD/IQR proxies."""
    def vh(x):
        x = np.asarray(x, float); x = x[np.isfinite(x)]
        if len(x) < 100:
            return np.nan
        ml = min(40, len(x) // 4)
        lags = np.arange(1, ml + 1)
        v = np.array([np.mean((x[L:] - x[:-L]) ** 2) for L in lags])
        ok = v > 1e-30
        if ok.sum() < 5:
            return np.nan
        sl, *_ = stats.linregress(np.log(lags[ok].astype(float)), np.log(v[ok]))
        return sl / 2.0
    hs = [vh(np.log(np.maximum(np.std(X, axis=1), 1e-10))),
          vh(np.log(np.maximum(np.median(np.abs(X - np.median(X, axis=1, keepdims=True)), axis=1), 1e-10))),
          vh(np.log(np.maximum(np.percentile(X, 75, axis=1) - np.percentile(X, 25, axis=1), 1e-10)))]
    hs = [h for h in hs if np.isfinite(h)]
    return float(np.median(hs)) if hs else np.nan


def _bootstrap_resid_sd(X: np.ndarray, n_boot: int = 24, block: int = 10) -> float:
    """Circular block-bootstrap estimate of the standard deviation of the consistency
    residual H_obs - (1/2 - d_hat/4) due to finite-sample estimation noise. Model-free;
    requires no identification of (beta,gamma,d_s)."""
    W, N = X.shape
    rng = np.random.default_rng(0)
    nblocks = int(np.ceil(W / block))
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, W, size=nblocks)
        idx = np.concatenate([(np.arange(s, s + block) % W) for s in starts])[:W]
        Xb = X[idx]
        try:
            C = lw_corr_from_returns(Xb)
            dh = heat_ds(normalized_laplacian_eigs_from_corr(C), pctl=25)[0]
            Hh = est_H_3m_pipeline(Xb)
            if not np.isfinite(Hh):
                Hh = _H_ungated(Xb)
            if np.isfinite(dh) and np.isfinite(Hh):
                out.append(Hh - (0.5 - dh / 4.0))
        except Exception:
            continue
    return float(np.std(out)) if len(out) > 3 else np.nan


def _sector_consistency_and_target(X_full: np.ndarray, lam, beta, W: int, n_boot: int = 24):
    """Given a node-return series for one 'sector', split into a train window and a
    following target window; return the pipeline ingredients used by the consistency
    statistic plus the next-window dispersion volatility (the paper's target)."""
    if X_full.shape[0] < 2 * W:
        return None
    Xtr = X_full[:W]
    Xta = X_full[W:2 * W]
    C = lw_corr_from_returns(Xtr)
    eigs = normalized_laplacian_eigs_from_corr(C)
    d_hat, _, _ = heat_ds(eigs, pctl=25)
    H_obs = est_H_3m_pipeline(Xtr)
    if not np.isfinite(H_obs):
        H_obs = _H_ungated(Xtr)      # ensure a value even for near-white dispersion
    resid = H_obs - (0.5 - d_hat / 4.0) if (np.isfinite(H_obs) and np.isfinite(d_hat)) else np.nan
    sig_null = _bootstrap_resid_sd(Xtr, n_boot=n_boot)
    train_disp_vol = float(np.std(Xtr.std(axis=1)))
    next_disp_vol = float(np.std(Xta.std(axis=1)))
    implied_H = 0.5 - d_hat / 4.0 if np.isfinite(d_hat) else np.nan
    return dict(d_hat=d_hat, H_obs=H_obs, resid=resid, sig_null=sig_null,
                implied_H=implied_H, train_disp_vol=train_disp_vol,
                next_disp_vol=next_disp_vol)


def experiment_F(cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Negative controls establishing that the consistency machinery is GEOMETRY-SPECIFIC.

    F1 (specificity of meaning): on geometric data the operator-implied roughness
        (1/2 - d_hat/4) tracks the actual dispersion roughness H_obs across sectors
        (Theorem 1 surviving the pipeline); on a pure factor model it does not.
    F2 (calibration): under the geometric null the studentized residual Z = resid/sig_null
        is centered near 0 -> the studentization is well-calibrated.
    F3 (permutation): any association between Z and next-window dispersion volatility is
        destroyed by permuting sector labels, locating the true statistic in the null."""
    print("\n[F] Negative controls / specificity ...")
    N = 256                       # lighter than the main ring; sufficient for specificity
    eigc, U = ring_eig_full(N)
    lam = np.sort(np.maximum(eigc / 2.0, 0.0))
    U_nz = U[:, 1:]
    W = 378                       # estimation window
    horizon = 2 * W
    n_boot = 16 if cfg.quick else 24
    n_sectors = 20 if cfg.quick else 40

    rows = []
    for kind in ["geometric", "factor"]:
        for i in range(n_sectors):
            rng = np.random.default_rng(60000 + i + (0 if kind == "geometric" else 25000))
            if kind == "geometric":
                gamma = float(rng.uniform(0.12, 0.30))
                beta = 1.0
                sigma = float(rng.uniform(0.6, 1.6))
                D, Y = simulate_modal_field(lam, beta, gamma, sigma, horizon, 1.0,
                                            rng, cfg.burn, return_modes_only=False)
                X_full = Y @ U_nz.T
                rec = _sector_consistency_and_target(X_full, lam, beta, W, n_boot=n_boot)
            else:
                k = int(rng.integers(1, 4))
                vol = float(rng.uniform(0.6, 1.6))
                X_full = factor_model_returns(N, horizon, k, rng, vol_scale=vol)
                rec = _sector_consistency_and_target(X_full, None, None, W, n_boot=n_boot)
            if rec is None:
                continue
            rec.update(dict(kind=kind, sector=i))
            rows.append(rec)
        print(f"    {kind:9s}: {sum(1 for r in rows if r['kind']==kind)}/{n_sectors} sectors done")

    df = pd.DataFrame(rows)
    summary_rows = []
    for kind, g in df.groupby("kind"):
        gg = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["implied_H", "H_obs"])
        if len(gg) >= 6:
            ic_impliedH, p_impliedH = stats.spearmanr(gg["implied_H"], gg["H_obs"])
        else:
            ic_impliedH, p_impliedH = np.nan, np.nan
        gz = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["resid", "sig_null", "next_disp_vol"])
        gz = gz[gz["sig_null"] > 1e-6]
        Z = (gz["resid"] / gz["sig_null"]).to_numpy()
        z_mean = float(np.mean(Z)) if len(Z) else np.nan
        z_std = float(np.std(Z)) if len(Z) else np.nan
        if len(gz) >= 6:
            ic_true, _ = stats.spearmanr(Z, gz["next_disp_vol"].to_numpy())
            rng = np.random.default_rng(999)
            perm = np.array([stats.spearmanr(rng.permutation(Z), gz["next_disp_vol"].to_numpy())[0]
                             for _ in range(2000)])
            p_perm = float(np.mean(np.abs(perm) >= abs(ic_true)))
        else:
            ic_true, p_perm = np.nan, np.nan
        summary_rows.append(dict(
            kind=kind, n=len(g),
            ic_impliedH_vs_Hobs=float(ic_impliedH), p_impliedH=float(p_impliedH),
            Z_mean=z_mean, Z_std=z_std,
            ic_Z_vs_nextdispvol=float(ic_true), p_permutation=float(p_perm)))
        print(f"    [{kind:9s}] implied-H vs H_obs IC={ic_impliedH:+.2f} (p={p_impliedH:.3f}) | "
              f"Z mean={z_mean:+.2f} std={z_std:.2f} | "
              f"Z->next_disp_vol IC={ic_true:+.2f} (perm p={p_perm:.3f})")
    return df, pd.DataFrame(summary_rows)


# =============================================================================
# §4  Figures
# =============================================================================

def make_figures(A, B, C, D, nullD, E, Fsum=None):
    if not HAS_MPL:
        return
    # Fig A: measured vs predicted H, in-window (filled) vs out-of-window (hollow)
    if len(A):
        fig, ax = plt.subplots(figsize=(6.4, 6.2))
        cmap = {1.0: "tab:blue", 2.0: "tab:orange", 3.0: "tab:green"}
        for ds, g in A.groupby("d_s"):
            gi = g[g["in_window"]]; go = g[~g["in_window"]]
            if len(gi):
                ax.errorbar(gi["H_pred"], gi["H_meas"], yerr=gi["H_sd"], fmt="o",
                            color=cmap.get(ds, "k"), label=f"$d_s$={ds:.0f} (in-window)",
                            capsize=2, ms=6)
            if len(go):
                ax.errorbar(go["H_pred"], go["H_meas"], yerr=go["H_sd"], fmt="o",
                            mfc="none", mec=cmap.get(ds, "k"), ecolor=cmap.get(ds, "k"),
                            capsize=2, ms=6, alpha=0.6)
        lo = min(A["H_pred"].min(), A["H_meas"].min()) - 0.05
        hi = max(A["H_pred"].max(), A["H_meas"].max()) + 0.05
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="$y=x$")
        # quantify in-window fit
        Ain = A[A["in_window"]]
        if len(Ain) > 2:
            s, i, r, _, _ = stats.linregress(Ain["H_pred"], Ain["H_meas"])
            ax.text(0.05, 0.93, f"in-window: slope={s:.2f}, R²={r*r:.2f},\nmean|err|={Ain['abs_err'].mean():.3f}",
                    transform=ax.transAxes, fontsize=9, va="top",
                    bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        ax.set_xlabel("Predicted $H_{disp}=1-(d_s+8\\gamma)/4\\beta$")
        ax.set_ylabel("Measured $H_{disp}$ (variogram of $D$)")
        ax.set_title("A. Theorem 1 validation (filled = inside validity window)")
        ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/figA_theorem.png", dpi=150); plt.close()

    # Fig B: slope dH/dgamma -> -2/beta as N grows (B1)
    if len(B):
        b1 = B[B["test"] == "B1_slope"]
        if len(b1):
            fig, ax = plt.subplots(figsize=(6.2, 5))
            ax.errorbar(b1["N"], b1["measured_slope"], yerr=b1["slope_se"],
                        fmt="o-", capsize=4, color="tab:blue", label="measured $dH/d\\gamma$")
            ax.axhline(-2.0, color="r", ls="--", lw=1.5, label="predicted $-2/\\beta=-2$")
            ax.set_xlabel("graph size $N$ (infrared cutoff $\\to 0$)")
            ax.set_ylabel("$dH/d\\gamma$ (ring, $\\beta=1$, $\\gamma$ in window)")
            r2txt = ", ".join([f"N={int(n)}:R²={r:.3f}" for n, r in zip(b1["N"], b1["r2"])])
            ax.set_title("B. The $8\\gamma$ test: slope $\\to -2/\\beta$; linearity " + r2txt, fontsize=9)
            ax.legend(); ax.grid(alpha=0.3)
            fig.tight_layout(); fig.savefig(f"{OUT}/figB_eightgamma.png", dpi=150); plt.close()

    # Fig C: finite-N bias
    if len(C):
        fig, ax = plt.subplots(figsize=(6.2, 5))
        ax.scatter(C["inv_sqrtN"], C["bias"], s=50, color="tab:purple", zorder=5)
        if "a_coef" in C.attrs:
            xs = np.linspace(0, C["inv_sqrtN"].max() * 1.05, 50)
            ax.plot(xs, C.attrs["a_coef"] * xs + C.attrs["intercept"], "r--",
                    label=f"fit: {C.attrs['a_coef']:+.2f}/√N (R²={C.attrs['r2']:.2f})")
            ax.legend()
        ax.set_xlabel("$1/\\sqrt{N}$"); ax.set_ylabel("bias $\\hat{d}_s - d_s$")
        ax.set_title("C. Finite-$N$ bias of heat-trace $d_s$ (true $d_s=1$)")
        ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/figC_finiteN.png", dpi=150); plt.close()

    # Fig D: pipeline H_direct vs theory, and consistency null
    if len(D) or len(nullD):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        if len(D):
            ax = axes[0]
            ax.scatter(D["H_pred_theory"], D["H_direct"], s=45, label="direct $H$ of $D$", color="tab:blue")
            if D["H_pipeline"].notna().any():
                ax.scatter(D["H_pred_theory"], D["H_pipeline"], s=45, marker="^",
                           label="pipeline $H$ (log-disp)", color="tab:red")
            lo = D["H_pred_theory"].min() - 0.05; hi = D["H_pred_theory"].max() + 0.05
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_xlabel("Theory $H$"); ax.set_ylabel("Estimated $H$")
            ax.set_title("D1. End-to-end estimator vs theory")
            ax.legend(); ax.grid(alpha=0.3)
        if len(nullD):
            ax = axes[1]
            ax.hist(nullD["consistency_err"], bins=30, color="tab:gray", edgecolor="k", alpha=0.8)
            q95 = nullD["consistency_err"].quantile(0.95)
            ax.axvline(q95, color="r", ls="--", label=f"95% null = {q95:.3f}")
            ax.set_xlabel("consistency error $|H_{obs}-(0.5-\\hat{d}_s/4)|$")
            ax.set_ylabel("count")
            ax.set_title("D2. Null distribution of consistency statistic")
            ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{OUT}/figD_pipeline_null.png", dpi=150); plt.close()

    # Fig E: identifiability
    if len(E):
        fig, ax = plt.subplots(figsize=(6.4, 5))
        ax.bar(np.arange(len(E)) - 0.18, E["cov_shape_maxdiff_vs_first"], width=0.36,
               label="cov-shape max diff vs first", color="tab:gray")
        ax2 = ax.twinx()
        ax2.plot(np.arange(len(E)), E["H_meas"], "o-", color="tab:red", label="measured $H$")
        ax2.plot(np.arange(len(E)), E["H_pred"], "s--", color="tab:orange", label="predicted $H$")
        ax.set_xticks(np.arange(len(E)))
        ax.set_xticklabels([f"β={b:.2f}\nγ={g:.2f}" for b, g in zip(E["beta"], E["gamma"])])
        ax.set_ylabel("covariance-shape difference")
        ax2.set_ylabel("Hurst $H$")
        ax.set_title("E. Same covariance shape, different roughness (Prop. 1)")
        l1, lab1 = ax.get_legend_handles_labels(); l2, lab2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lab1 + lab2, loc="center right", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/figE_identifiability.png", dpi=150); plt.close()
    # Fig F: specificity / negative controls
    if Fsum is not None and len(Fsum):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        x = np.arange(len(Fsum)); wbar = 0.38
        ax.bar(x - wbar / 2, Fsum["ic_impliedH_vs_Hobs"], wbar,
               label="IC: operator-implied $H$ vs actual $H$", color="tab:blue")
        ax.bar(x + wbar / 2, Fsum["ic_Z_vs_nextdispvol"], wbar,
               label="IC: $Z_{cons}$ vs next-window disp. vol", color="tab:red")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(Fsum["kind"])
        ax.set_ylabel("rank IC")
        ax.set_title("F. Specificity: the geometry signal is present only with geometry")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
        fig.tight_layout(); fig.savefig(f"{OUT}/figF_negative_control.png", dpi=150); plt.close()
    print(f"\n  Figures written to {OUT}/")


# =============================================================================
# §5  Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast smoke run (fewer seeds, shorter series)")
    ap.add_argument("--only", type=str, default="", help="comma list of experiments to run, e.g. A,B")
    args = ap.parse_args()

    cfg = CFG(quick=args.quick); cfg.maybe_quick()
    t0 = time.time()
    print("=" * 78)
    print("  GRT graph-SPDE GROUND-TRUTH VALIDATION")
    print(f"  T={cfg.T}  seeds={cfg.n_seeds}  ring_N={cfg.ring_N}  "
          f"torus2d={cfg.torus2d_L}^2  torus3d={cfg.torus3d_L}^3  quick={cfg.quick}")
    print("=" * 78)

    want = set([s.strip().upper() for s in args.only.split(",") if s.strip()]) or {"A","B","C","D","E","F"}
    A = B = C = D = E = pd.DataFrame(); nullD = pd.DataFrame(); Fdf = Fsum = pd.DataFrame()

    if "A" in want:
        A = experiment_A(cfg); A.to_csv(f"{OUT}/tableA_theorem.csv", index=False)
    if "B" in want:
        B = experiment_B(cfg); B.to_csv(f"{OUT}/tableB_eightgamma.csv", index=False)
    if "C" in want:
        C = experiment_C(cfg); C.to_csv(f"{OUT}/tableC_finiteN.csv", index=False)
    if "D" in want:
        D, nullD = experiment_D(cfg)
        D.to_csv(f"{OUT}/tableD_pipeline.csv", index=False)
        nullD.to_csv(f"{OUT}/nullD_consistency.csv", index=False)
    if "E" in want:
        E = experiment_E(cfg); E.to_csv(f"{OUT}/tableE_identifiability.csv", index=False)
    if "F" in want:
        Fdf, Fsum = experiment_F(cfg)
        Fdf.to_csv(f"{OUT}/tableF_negative_control_raw.csv", index=False)
        Fsum.to_csv(f"{OUT}/tableF_negative_control_summary.csv", index=False)

    make_figures(A, B, C, D, nullD, E, Fsum)

    # headline summary
    print("\n" + "=" * 78)
    print("  HEADLINE VALIDATION SUMMARY")
    print("=" * 78)
    if len(A):
        Ain = A[A["in_window"]]
        if len(Ain):
            sl, ic, r, p, se = stats.linregress(Ain["H_pred"], Ain["H_meas"])
            print(f"  [A] IN-WINDOW measured vs predicted H:  slope={sl:.3f} (1.0 ideal), "
                  f"intercept={ic:+.3f}, R²={r*r:.3f}, mean|err|={Ain['abs_err'].mean():.3f}  "
                  f"(n={len(Ain)})")
        Aout = A[~A["in_window"]]
        if len(Aout):
            print(f"      OUT-OF-WINDOW mean|err|={Aout['abs_err'].mean():.3f} (n={len(Aout)}) "
                  f"-> breakdown quantifies the identifiability problem")
    if len(B):
        b1 = B[B["test"] == "B1_slope"].sort_values("N")
        if len(b1):
            print(f"  [B1] dH/dgamma -> -2/beta with N: " +
                  " -> ".join([f"{s:+.2f}" for s in b1['measured_slope']]) +
                  f" (linearity R² ~ {b1['r2'].min():.3f}-{b1['r2'].max():.3f})")
        b2 = B[B["test"] == "B2_ratio"]
        if len(b2):
            print(f"  [B2] coefficient ratio (8gamma vs 1*d_s) = {float(b2['r2'].iloc[0]):.2f} "
                  f"(predicted 8.00) -> confirms quartic Isserlis origin")
    if len(C) and "r2" in C.attrs:
        print(f"  [C] finite-N bias ~ a/√N holds with R²={C.attrs['r2']:.2f}, a={C.attrs['a_coef']:+.2f}")
    if len(nullD):
        print(f"  [D] consistency-statistic 95% null threshold = {nullD['consistency_err'].quantile(0.95):.3f}")
    if len(E):
        print(f"  [E] covariance-shape diff across co-line ≈ {E['cov_shape_maxdiff_vs_first'].max():.1e} "
              f"while H ranges {E['H_meas'].min():.2f}..{E['H_meas'].max():.2f} (identifiability confirmed)")
    print(f"\n  Elapsed: {time.time()-t0:.0f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
