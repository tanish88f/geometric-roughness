"""The consistency statistic of versions up to 3.1: measured roughness against the roughness that the spectral
dimension of the correlation graph would imply. It compares the measured exponent with 1/2 - d_hat/4."""
import numpy as np
from scipy import stats

from graphs import correlation_from_returns, correlation_spectrum
from heat_trace import heat_ds


def variogram_exponent(x, min_r2=None, max_lag=40):
    """Half the log-log slope of the variogram of x over lags 1..max_lag (nan if the fit is rejected)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 100:
        return np.nan
    ml = min(max_lag, len(x) // 4)
    if ml < 4:
        return np.nan
    lags = np.arange(1, ml + 1)
    var = np.array([np.mean((x[L:] - x[:-L]) ** 2) for L in lags])
    ok = var > 1e-30
    if ok.sum() < 5:
        return np.nan
    sl, _, r, *_ = stats.linregress(np.log(lags[ok].astype(float)), np.log(var[ok]))
    if min_r2 is not None and not r * r > min_r2:
        return np.nan
    return sl / 2.0


def dispersion_proxies(returns):
    """Log cross-sectional standard deviation, median absolute deviation and interquartile range, per day."""
    x = np.asarray(returns, float)
    mad = np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
    iqr = np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)
    return [np.log(np.maximum(v, 1e-10)) for v in (np.std(x, axis=1), mad, iqr)]


def dispersion_roughness(returns, min_r2=0.5):
    """Median over the three proxies; a proxy with a poor log-log fit is left out."""
    hs = [variogram_exponent(p, min_r2) for p in dispersion_proxies(returns)]
    hs = [h for h in hs if np.isfinite(h)]
    return float(np.median(hs)) if hs else np.nan


def bootstrap_residual_sd(x, n_boot=24, block=10):
    """Circular block-bootstrap standard deviation of the residual H_obs - (1/2 - d_hat/4)."""
    days, _ = x.shape
    rng = np.random.default_rng(0)
    nblocks = int(np.ceil(days / block))
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, days, size=nblocks)
        idx = np.concatenate([(np.arange(s, s + block) % days) for s in starts])[:days]
        xb = x[idx]
        try:
            d_hat = heat_ds(correlation_spectrum(correlation_from_returns(xb)), pctl=25)[0]
            h = dispersion_roughness(xb)
            if not np.isfinite(h):
                h = dispersion_roughness(xb, None)
            if np.isfinite(d_hat) and np.isfinite(h):
                out.append(h - (0.5 - d_hat / 4.0))
        except Exception:
            continue
    return float(np.std(out)) if len(out) > 3 else np.nan


def window_statistics(x_full, days, n_boot=24):
    """Split a (2 * days) x stocks array into an estimation window and the next window and return the estimated
    dimension, the measured roughness, the residual, its bootstrap standard deviation and the dispersion
    volatility of both windows."""
    if x_full.shape[0] < 2 * days:
        return None
    train, after = x_full[:days], x_full[days:2 * days]
    d_hat = heat_ds(correlation_spectrum(correlation_from_returns(train)), pctl=25)[0]
    h_obs = dispersion_roughness(train)
    if not np.isfinite(h_obs):
        h_obs = dispersion_roughness(train, None)
    both = np.isfinite(h_obs) and np.isfinite(d_hat)
    return dict(d_hat=d_hat, H_obs=h_obs,
                resid=h_obs - (0.5 - d_hat / 4.0) if both else np.nan,
                sig_null=bootstrap_residual_sd(train, n_boot=n_boot),
                implied_H=0.5 - d_hat / 4.0 if np.isfinite(d_hat) else np.nan,
                train_disp_vol=float(np.std(train.std(axis=1))), next_disp_vol=float(np.std(after.std(axis=1))))


def factor_returns(n, days, factors, rng, vol_scale=1.0):
    """A factor model with no graph: k common factors with random loadings plus noise."""
    f = rng.standard_normal((days, factors))
    load = rng.standard_normal((n, factors)) / np.sqrt(factors)
    e = rng.standard_normal((days, n))
    return (f @ load.T + e) * vol_scale
