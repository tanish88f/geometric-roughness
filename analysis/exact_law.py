"""Local roughness exponent of the dispersion process, computed from the exact sum.

For independent stationary Ornstein-Uhlenbeck modes on a graph with Laplacian eigenvalues lam_k,
rates lam_k^beta and modal variances v_k = lam_k^(2 gamma - beta) (up to a constant), the variance of
the lag-tau increment of D = mean_k Y_k^2 is proportional to

    S(tau) = sum_k v_k^2 (1 - exp(-2 lam_k^beta tau)).

The local exponent is H(tau) = (1/2) d log S / d log tau. On a ring the spectral dimension is 1 and the
predicted plateau is H = 1 - (1 + 8 gamma) / (4 beta) when that value lies in (0, 1/2).

Nothing here is random. Run: python analysis/exact_law.py
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def ring_eigenvalues(n):
    """Nonzero Laplacian eigenvalues of a ring with n nodes, one per +/- frequency pair."""
    k = np.arange(1, n // 2 + 1)
    return 1.0 - np.cos(2.0 * np.pi * k / n)


def predicted(beta, gamma, ds=1.0):
    return 1.0 - (ds + 8.0 * gamma) / (4.0 * beta)


def local_exponent(lam, beta, gamma, taus):
    v2 = lam ** (4.0 * gamma - 2.0 * beta)
    rate = lam**beta
    s = np.array([np.sum(-v2 * np.expm1(-2.0 * rate * t)) for t in taus])
    ds = np.array([np.sum(2.0 * v2 * rate * np.exp(-2.0 * rate * t)) for t in taus])
    return 0.5 * taus * ds / s


SIZES = [10**2, 10**4, 10**6]
CASES = [(1.0, 0.25, "inside"), (1.0, 0.10, "above"), (1.0, 0.45, "below")]
FAMILY = [(b, (b - 0.8) / 2) for b in (1.2, 1.5, 2.0, 3.0)]     # one covariance: 2 gamma - beta = -0.8


def curves():
    taus = np.logspace(-3, 9, 97)
    rows = []
    for n in SIZES:
        h = local_exponent(ring_eigenvalues(n), 1.4, 0.3, taus)
        rows += [("size", n, 1.4, 0.3, t, x) for t, x in zip(taus, h)]
    lam = ring_eigenvalues(10**6)
    for panel, cases in (("window", [c[:2] for c in CASES]), ("family", FAMILY)):
        for b, g in cases:
            h = local_exponent(lam, b, g, taus)
            rows += [(panel, 10**6, b, round(g, 4), t, x) for t, x in zip(taus, h)]
    return rows


def main():
    rows = curves()
    out = ROOT / "results" / "exact_law.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "n", "beta", "gamma", "tau", "local_H"])
        w.writerows([a, n, b, g, f"{t:.6e}", f"{h:.6f}"] for a, n, b, g, t, h in rows)


if __name__ == "__main__":
    main()
