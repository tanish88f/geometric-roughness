"""How many days separate two members of the family?

Ring of 256 stocks, common covariance with 2 gamma - beta = -0.8, one observation per time unit. Computes the
evidence per day K for pairs of members and the exact power of the likelihood-ratio test after n day-to-day
changes, from the characteristic function of the log likelihood ratio. Writes results/days.json.
"""
import json
from pathlib import Path

import numpy as np

from graphs import ring_spectrum
from theory import binary_kl, evidence_ceiling, evidence_per_day, fisher_ceiling, mode_variance

ROOT = Path(__file__).resolve().parents[1]
NODES, S, SIZE, POWER = 256, -0.8, 0.05, 0.95
PAIR = (1.5, 1.55)
ROWS = [(1.2, 3.0), (1.2, 1.5), (1.5, 1.6), (1.5, 1.55), (1.5, 1.52), (1.5, 1.51)]
MAX_N = 30


def power_bound(size, evidence):
    """Largest power of a test of the given size when the Kullback-Leibler divergence is `evidence`."""
    lo, hi = size, 1.0 - 1e-12
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if binary_kl(size, mid) <= evidence else (lo, mid)
    return lo


def changes_needed(k01, k10, size=SIZE, power=POWER):
    """Fewest changes allowed by kl(size, power) <= n K01 and kl(power, size) <= n K10."""
    return max(binary_kl(size, power) / k01, binary_kl(power, size) / k10)


def log_ratio_paths(lam, truth, beta0, beta1, n, rng, repeats):
    """Simulated log likelihood ratio (beta1 against beta0) after 1..n changes, data from `truth`."""
    v = mode_variance(lam, S)
    r = {b: np.exp(-lam**b) for b in (beta0, beta1, truth)}
    y = np.sqrt(v) * rng.standard_normal((repeats, len(lam)))
    out = np.zeros((repeats, n))
    total = np.zeros(repeats)
    for t in range(n):
        nxt = r[truth] * y + np.sqrt(v * (1 - r[truth] ** 2)) * rng.standard_normal(y.shape)
        ll = {b: -0.5 * np.log(1 - r[b] ** 2) - (nxt - r[b] * y) ** 2 / (2 * v * (1 - r[b] ** 2)) for b in (beta0, beta1)}
        total += (ll[beta1] - ll[beta0]).sum(1)
        out[:, t] = total
        y = nxt
    return out


def quadratic_form(lam, truth, beta0, beta1, n):
    """The log likelihood ratio of n changes, beta1 against beta0, has the law of const + sum_j mu_j z_j^2 with
    independent standard normals z_j when the data come from `truth`. Returns (mu, const)."""
    r0, r1, r = (np.exp(-lam**b) for b in (beta0, beta1, truth))
    a0, a1 = 0.5 / (1 - r0**2), 0.5 / (1 - r1**2)
    form = np.zeros((len(lam), n + 1, n + 1))
    for t in range(n):
        form[:, t + 1, t + 1] += a0 - a1
        form[:, t, t] += a0 * r0**2 - a1 * r1**2
        form[:, t, t + 1] -= a0 * r0 - a1 * r1
        form[:, t + 1, t] -= a0 * r0 - a1 * r1
    i = np.arange(n + 1)
    root = np.linalg.cholesky(r[:, None, None] ** np.abs(i[:, None] - i[None, :]))
    mu = np.linalg.eigvalsh(np.swapaxes(root, 1, 2) @ form @ root)
    return mu.ravel(), 0.5 * n * np.sum(np.log((1 - r0**2) / (1 - r1**2)))


def tail_function(mu, const, points=4000):
    """x -> P(const + sum_j mu_j z_j^2 > x), by Gil-Pelaez inversion of the characteristic function."""
    top = 1.0
    while 0.25 * np.log1p(4 * top**2 * mu**2).sum() < 28:
        top *= 1.5
    u = (np.arange(points) + 0.5) * top / points
    log_phi = 1j * u * const
    for block in np.array_split(mu, 8):
        log_phi = log_phi - 0.5 * np.log1p(-2j * np.outer(u, block)).sum(1)
    phi = np.exp(log_phi)
    return lambda x: 0.5 + float(np.sum(np.imag(np.exp(-1j * u * x) * phi) / u)) * top / points / np.pi


def exact_power(lam, beta0, beta1, n, size=SIZE, points=4000):
    """Power of the likelihood-ratio test of beta0 against beta1 with the given size after n changes."""
    mu, const = quadratic_form(lam, beta0, beta0, beta1, n)
    null = tail_function(mu, const, points)
    centre, spread = const + mu.sum(), np.sqrt(2 * np.sum(mu**2))
    lo, hi = centre - 12 * spread, centre + 12 * spread
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if null(mid) > size else (lo, mid)
    return tail_function(*quadratic_form(lam, beta1, beta0, beta1, n), points)(lo)


def main(verbose=True):
    lam = ring_spectrum(NODES)
    table = []
    for b0, b1 in ROWS:
        k01, k10 = evidence_per_day(lam, b0, b1), evidence_per_day(lam, b1, b0)
        table.append({"beta0": b0, "beta1": b1, "K01": k01, "K10": k10,
                      "changes_needed_at_least": changes_needed(k01, k10)})
    b0, b1 = PAIR
    k01, k10 = evidence_per_day(lam, b0, b1), evidence_per_day(lam, b1, b0)
    curve = []
    for n in range(1, MAX_N + 1):
        bound = min(power_bound(SIZE, n * k01), 1 - _smallest_miss(SIZE, n * k10))
        curve.append({"n": n, "power": round(exact_power(lam, b0, b1, n), 6), "bound": float(bound)})
    top01, top10 = evidence_ceiling(lam, b0, b1), evidence_ceiling(lam, b1, b0)
    ceiling = {"K01": top01, "K10": top10, "changes_needed_at_least": changes_needed(top01, top10),
               "fisher": fisher_ceiling(lam)}
    out = {"nodes": NODES, "s": S, "size": SIZE, "target_power": POWER, "pairs": table, "ceiling": ceiling,
           "pair": list(PAIR), "power_curve": curve}
    (ROOT / "results/days.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    if verbose:
        for row in table:
            print(row)
        for row in curve[::5]:
            print(row)
    return out


def _smallest_miss(size, evidence_reverse):
    """Smallest miss probability allowed by KL(P1 | P0) >= kl(power, size)."""
    lo, hi = 0.0, 1.0 - size
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        power = 1.0 - mid
        val = binary_kl(min(power, 1 - 1e-15), size)
        lo, hi = (mid, hi) if val > evidence_reverse else (lo, mid)
    return hi


if __name__ == "__main__":
    main()
