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


def curves():
    taus = np.logspace(-3, 9, 97)
    rows = []
    for n in SIZES:
        h = local_exponent(ring_eigenvalues(n), 1.4, 0.3, taus)
        rows += [("size", n, 1.4, 0.3, t, x) for t, x in zip(taus, h)]
    lam = ring_eigenvalues(10**6)
    for b, g, _ in CASES:
        h = local_exponent(lam, b, g, taus)
        rows += [("window", 10**6, b, g, t, x) for t, x in zip(taus, h)]
    return rows


def main():
    rows = curves()
    out = ROOT / "results" / "exact_law.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["panel", "n", "beta", "gamma", "tau", "local_H"])
        w.writerows([a, n, b, g, f"{t:.6e}", f"{h:.6f}"] for a, n, b, g, t, h in rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    blues, cols = ["#a9cdf6", "#6ba7ee", "#257de0"], ["#257de0", "#f47230", "#00b894"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    get = lambda p, n, b, g: np.array([(r[4], r[5]) for r in rows if r[:4] == (p, n, b, g)]).T
    for n, c in zip(SIZES, blues):
        t, h = get("size", n, 1.4, 0.3)
        ax[0].semilogx(t, h, color=c, lw=1.8)
    for lab, xy in [("$N=10^2$", (1.2e4, .17)), ("$10^4$", (2.5e7, .27)), ("$10^6$", (6e8, .412))]:
        ax[0].text(*xy, lab, color=ink, fontsize=8.5)
    p = predicted(1.4, 0.3)
    ax[0].axhline(p, color=muted, lw=0.9, ls=(0, (4, 3)))
    ax[0].text(3e1, p + 0.012, f"predicted {p:.3f}", ha="left", va="bottom", color=muted, fontsize=8.5)
    ax[0].set_title(r"Larger graphs, wider plateau  ($\beta=1.4,\ \gamma=0.3$)", loc="left", fontsize=9, color=ink)
    for (b, g, name), c in zip(CASES, cols):
        t, h = get("window", 10**6, b, g)
        ax[1].semilogx(t, h, color=c, lw=1.8)
    ax[1].text(3e2, .268, "inside window, predicted 0.25", color=ink, fontsize=8.5)
    ax[1].text(3e-1, .515, r"above: stays near $\frac{1}{2}$", color=ink, fontsize=8.5)
    ax[1].text(2e2, .03, "below: falls to 0", color=ink, fontsize=8.5)
    ax[1].set_title(r"Ring of $10^6$ nodes, $\beta=1$, three $\gamma$", loc="left", fontsize=9, color=ink)
    for a in ax:
        a.set_ylim(-0.02, 0.56); a.set_xlabel(r"lag $\tau$ (in units of the fastest mode)")
        a.grid(axis="y", color=grid, lw=0.7); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("local exponent $H(\\tau)$")
    fig.tight_layout()
    for d in (ROOT / "paper" / "figures", ROOT / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "paper" / "figures" / "exact_law.pdf", metadata={"CreationDate": None})
    fig.savefig(ROOT / "figures" / "exact_law.png", dpi=200)


if __name__ == "__main__":
    main()
