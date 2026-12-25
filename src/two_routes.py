"""Two routes to the memory exponent on the same data.

Modes: project on the eigenvectors of the graph and fit beta to the day-to-day transitions of every mode by
maximum likelihood, once with each mode's innovation variance left free (only the graph is used) and once with the
covariance known.
Dispersion: fit the roughness exponent H of D(t) = |X(t)|^2 / N over lags 1..40 and invert H = -(d_s + 4 s)/(4 beta).

For the dispersion route the module also measures how often the usual 95% interval, from a circular block
bootstrap of D with blocks of 10 days, covers the true exponent.

Ring of 256 stocks, 2 gamma - beta = -0.8, one observation per time unit, 200 simulated panels per case.
Writes results/two_routes.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from graphs import ring_spectrum
from simulate import modes
from theory import increment_variance, mode_variance

ROOT = Path(__file__).resolve().parents[1]
NODES, S, BETAS, DAYS, REPEATS = 256, -0.8, (1.2, 1.5, 2.0, 3.0), (504, 5040), 200
LAGS = np.arange(1, 41)
NUMERATOR = -(1 + 4 * S) / 4          # H = NUMERATOR / beta on a ring (d_s = 1)
BLOCK, BOOT = 10, 100


def from_modes(y, lam, variance=None):
    """Maximum likelihood estimate of beta from the transitions y[t] -> y[t+1] of the mode amplitudes, where mode k
    has lag correlation exp(-lam_k^beta). With variance=None the innovation variance of every mode is profiled out;
    otherwise variance[k] is the known stationary variance of mode k."""
    a, b = y[:-1], y[1:]
    s00, s11, s01 = (a * a).sum(0), (b * b).sum(0), (a * b).sum(0)
    n = len(y) - 1

    def loss(beta):
        r = np.exp(-lam**beta)
        rss = s11 - 2 * r * s01 + r * r * s00
        if variance is None:
            return float(n * np.sum(np.log(rss)))
        q = -np.expm1(-2 * lam**beta)
        return float(np.sum(n * np.log(q) + rss / (variance * q)))

    return minimize_scalar(loss, bounds=(0.2, 8.0), method="bounded", options={"xatol": 1e-6}).x


def slope(values, lags=LAGS):
    return 0.5 * np.polyfit(np.log(lags), np.log(values), 1)[0]


def exponent(d):
    """Roughness exponent of a series over the lag window."""
    return slope(np.array([np.mean((d[L:] - d[:-L]) ** 2) for L in LAGS]))


def bootstrap_sd(d, rng):
    """Standard deviation of the exponent over circular block resamples of the series."""
    n, out = len(d), []
    for _ in range(BOOT):
        starts = rng.integers(0, n, size=-(-n // BLOCK))
        index = (starts[:, None] + np.arange(BLOCK)).ravel()[:n] % n
        out.append(exponent(d[index]))
    return float(np.std(out))


def describe(estimates, beta):
    x = np.array(estimates)
    return {"mean": float(x.mean()), "sd": float(x.std()), "rmse": float(np.sqrt(np.mean((x - beta) ** 2))),
            "low": float(np.quantile(x, 0.05)), "high": float(np.quantile(x, 0.95))}


def main(verbose=True):
    lam = ring_spectrum(NODES)
    cases = []
    for i, beta in enumerate(BETAS):
        population_h = slope(increment_variance(lam, beta, S, LAGS.astype(float)))
        for j, days in enumerate(DAYS):
            seeds = np.random.SeedSequence([7, i, j]).spawn(REPEATS)
            free, known, h, covered = [], [], [], []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                y = modes(lam, beta, S, days, 1.0, [rng] * len(lam))
                free.append(from_modes(y, lam))
                known.append(from_modes(y, lam, mode_variance(lam, S)))
                d = (y * y).sum(1) / NODES
                h.append(exponent(d))
                covered.append(abs(h[-1] - NUMERATOR / beta) <= 1.96 * bootstrap_sd(d, np.random.default_rng([8, len(h)])))
            h = np.array(h)
            inside = (h > 0) & (h < 0.5)
            est = NUMERATOR / h[inside]
            cases.append({
                "beta": beta, "days": days, "true_H": NUMERATOR / beta,
                "modes": describe(free, beta), "modes_known_covariance": describe(known, beta),
                "dispersion": {"interval_coverage": float(np.mean(covered)), "H_median": float(np.median(h)), "H_low": float(np.quantile(h, 0.05)),
                               "H_high": float(np.quantile(h, 0.95)), "outside_window": float(1 - inside.mean()),
                               "median": float(np.median(est)), "low": float(np.quantile(est, 0.05)),
                               "high": float(np.quantile(est, 0.95)),
                               "rmse": float(np.sqrt(np.mean((est - beta) ** 2)))},
                "population": {"H": float(population_h), "beta": float(NUMERATOR / population_h)}})
            if verbose:
                print(json.dumps(cases[-1]), flush=True)
    out = {"nodes": NODES, "s": S, "repeats": REPEATS, "lags": [int(LAGS[0]), int(LAGS[-1])], "cases": cases}
    (ROOT / "results/two_routes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    main()
