"""Exact simulation of the mode model."""
import numpy as np
from scipy.signal import lfilter


def modes(lam, beta, s, steps, delta, rngs, sigma=1.0):
    """Stationary paths (steps x modes). Mode m is drawn from rngs[m], so the same generators give the same
    first day for every beta."""
    y = np.empty((steps, len(lam)))
    for m, l in enumerate(lam):
        xi = rngs[m].standard_normal(steps)
        phi = np.exp(-(l**beta) * delta)
        xi[1:] *= np.sqrt(-np.expm1(-2 * l**beta * delta))
        y[:, m] = np.sqrt(0.5 * sigma**2 * l**s) * lfilter([1.0], [1.0, -phi], xi)
    return y


def modal_field(lam, beta, gamma, sigma, days, rng, burn, h=1.0):
    """Days x modes paths after a burn-in, for the nonzero eigenvalues in lam, drawn from one generator."""
    lam = np.asarray(lam, float)
    lk = lam[lam > 1e-12]
    a = lk**beta
    v = (sigma * lk**gamma) ** 2 / (2.0 * a)
    phi = np.exp(-a * h)
    eps = np.sqrt(np.maximum(v * (1.0 - phi * phi), 0.0))
    steps = days + burn
    y = np.empty((steps, lk.size), float)
    y[0] = rng.standard_normal(lk.size) * np.sqrt(v)
    noise = rng.standard_normal((steps - 1, lk.size)) * eps[None, :]
    for t in range(1, steps):
        y[t] = phi * y[t - 1] + noise[t - 1]
    return y[burn:]
