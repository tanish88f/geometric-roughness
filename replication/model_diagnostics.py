"""Does the modal model describe equity residuals?

Market-adjusted returns of each sector are projected on the eigenvectors of their correlation graph. Three
implications of the model are checked: reversion rates grow like a power of the eigenvalue, so does the noise, and
modes are independent. The second part inverts covariance and roughness on the few windows where that is defined.
Needs returns_log.csv and sector_map.csv from fetch_us_new.py, which are not part of the repository.
Writes results/generative_diagnostics.json and results/slice_vs_map.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from consistency import dispersion_roughness  # noqa: E402
from graphs import correlation_from_returns, laplacian_from_weights  # noqa: E402
from heat_trace import heat_ds  # noqa: E402

RESULTS = HERE.parent / "results"
WINDOW, STEP, MIN_STOCKS = 504, 252, 10


def graph_modes(c):
    """Eigenvalues (ascending) and eigenvectors of the normalized Laplacian of the graph with weights |C|."""
    w, v = np.linalg.eigh(laplacian_from_weights(c))
    order = np.argsort(w)
    return np.maximum(w[order], 0.0), v[:, order]


def dependent_share(y, index):
    """Share of pairs among the first twelve modes of index whose squares are correlated at the 5% level."""
    sub = index[:12]
    tested = dependent = 0
    for a in range(len(sub)):
        for b in range(a + 1, len(sub)):
            _, p = stats.pearsonr(y[:, sub[a]] ** 2, y[:, sub[b]] ** 2)
            tested += 1
            dependent += int(p < 0.05)
    return dependent / tested if tested else np.nan


def median(x):
    return float(np.nanmedian(x)) if len(x) else float("nan")


def iqr(x):
    return [float(np.nanpercentile(x, 25)), float(np.nanpercentile(x, 75))]


def main():
    returns = pd.read_csv(HERE / "returns_log.csv", index_col=0, parse_dates=True)
    sector_map = pd.read_csv(HERE / "sector_map.csv")
    sectors = {s: g.ticker.tolist() for s, g in sector_map.groupby("sector")}
    betas, gammas, r2_rate, r2_noise, low, high, inverted = [], [], [], [], [], [], []
    windows = 0
    for name, tickers in sectors.items():
        cols = [t for t in tickers if t in returns.columns]
        if len(cols) < MIN_STOCKS:
            continue
        a = returns[cols].dropna(how="all").to_numpy()
        for i in range(0, len(a) - 2 * WINDOW, STEP):
            train = a[i:i + WINDOW]
            train = train[np.all(np.isfinite(train), axis=1)]
            after = a[i + WINDOW:i + 2 * WINDOW]
            if len(train) < WINDOW * 0.8 or train.shape[1] < MIN_STOCKS:
                continue
            windows += 1
            x = train - train.mean(axis=1, keepdims=True)          # remove the market mode
            lam, u = graph_modes(correlation_from_returns(x))
            y = (x @ u)[:, lam > 1e-8]
            lk = lam[lam > 1e-8]
            variance = y.var(axis=0)
            phi = np.array([np.corrcoef(y[1:, j], y[:-1, j])[0, 1] for j in range(y.shape[1])])
            good = np.isfinite(phi) & (phi > 0.01) & (phi < 0.999) & (lk > 1e-6)
            if good.sum() >= 8:                                     # rates: log(-log phi) = beta log(lambda) + c
                fit = stats.linregress(np.log(lk[good]), np.log(-np.log(phi[good])))
                betas.append(fit.slope)
                r2_rate.append(fit.rvalue ** 2)
            innovation = np.array([np.var(y[1:, j] - phi[j] * y[:-1, j]) if good[j] else np.nan
                                   for j in range(y.shape[1])])
            use = good & np.isfinite(innovation) & (innovation > 0)
            if use.sum() >= 8:                                      # noise: innovation variance ~ lambda^(2 gamma)
                fit = stats.linregress(np.log(lk[use]), np.log(innovation[use]))
                gammas.append(fit.slope / 2.0)
                r2_noise.append(fit.rvalue ** 2)
            count = y.shape[1]
            low.append(dependent_share(y, list(range(count // 2))))
            high.append(dependent_share(y, list(range(count // 2, count))))
            # invert covariance (v_k ~ lambda^s) and roughness for (beta, gamma)
            d_hat = heat_ds(lam, pctl=25)[0]
            h = dispersion_roughness(x)
            s = stats.linregress(np.log(lk), np.log(np.maximum(variance, 1e-12)))[0]
            if np.isfinite(d_hat) and np.isfinite(h) and h > 0.10 and np.isfinite(s):
                gamma = -(d_hat + 4 * (1 - h) * s) / (8 * h)
                beta = 2 * gamma - s
                after = after - after.mean(axis=1, keepdims=True)
                after = after[np.all(np.isfinite(after), axis=1)]
                if len(after) > WINDOW * 0.6:
                    d_next = heat_ds(graph_modes(correlation_from_returns(after))[0], pctl=25)[0]
                    h_next = dispersion_roughness(after)
                    if np.isfinite(d_next) and np.isfinite(h_next) and abs(beta) > 1e-3:
                        inverted.append(dict(beta=beta, gamma=gamma,
                                             error_specific=abs(h_next - (1 - (d_next + 8 * gamma) / (4 * beta))),
                                             error_quarter=abs(h_next - (0.5 - d_next / 4.0))))

    diagnostics = {
        "n_windows": windows,
        "n_sectors": sum(1 for t in sectors.values() if len([x for x in t if x in returns.columns]) >= MIN_STOCKS),
        "beta_hat_median": median(betas), "beta_hat_iqr": iqr(betas), "AR_OU_fit_r2_median": median(r2_rate),
        "gamma_hat_median": median(gammas), "gamma_hat_iqr": iqr(gammas), "gamma_fit_r2_median": median(r2_noise),
        "crossmode_dep_lowfreq_median": median(low), "crossmode_dep_highfreq_median": median(high),
    }
    table = pd.DataFrame(inverted)
    inversion = {
        "n_folds": int(len(table)),
        "mae_specific_map": float(table.error_specific.mean()) if len(table) else None,
        "mae_canonical_slice": float(table.error_quarter.mean()) if len(table) else None,
        "specific_better_frac": float((table.error_specific < table.error_quarter).mean()) if len(table) else None,
        "beta_map_median": float(table.beta.median()) if len(table) else None,
        "gamma_map_median": float(table.gamma.median()) if len(table) else None,
    }
    for name, out in (("generative_diagnostics", diagnostics), ("slice_vs_map", inversion)):
        (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(name, out)


if __name__ == "__main__":
    main()
