"""Closed forms used in the paper.

Modes follow dY_k = -lam_k**beta Y_k dt + sigma lam_k**gamma dW_k on the nonzero eigenvalues lam_k of the
normalized graph Laplacian, and s = 2 gamma - beta.
"""
import math

import numpy as np


def theta(ds, beta, gamma):
    return 1.0 - (ds + 8.0 * gamma) / (4.0 * beta)


def law_exponent(ds, beta, gamma):
    """Large-graph roughness exponent of dispersion, H = min(1/2, max(0, theta))."""
    return min(0.5, max(0.0, theta(ds, beta, gamma)))


def mode_variance(lam, s, sigma=1.0):
    return 0.5 * sigma**2 * lam**s


def local_exponent(lam, beta, gamma, taus):
    """Half the logarithmic derivative of Var(D(t + tau) - D(t)) on a finite graph."""
    v2 = lam ** (4.0 * gamma - 2.0 * beta)
    rate = lam**beta
    s = np.array([np.sum(-v2 * np.expm1(-2.0 * rate * t)) for t in taus])
    ds = np.array([np.sum(2.0 * v2 * rate * np.exp(-2.0 * rate * t)) for t in taus])
    return 0.5 * taus * ds / s


def increment_variance(lam, beta, s, taus, sigma=1.0):
    """Var(D(t + tau) - D(t)) for D = |X|^2 / N, N = len(lam) + 1."""
    n = len(lam) + 1
    v2 = mode_variance(lam, s, sigma) ** 2
    return np.array([4.0 / n**2 * np.sum(-v2 * np.expm1(-2.0 * lam**beta * t)) for t in taus])


def crossover(x):
    """g(x) = x / (e^x - 1), decreasing from 1 to 0."""
    x = np.asarray(x, float)
    return np.where(x > 700, 0.0, x / np.expm1(np.minimum(x, 700)))


def lattice_density_constant(d):
    """Limit of rho(lam) lam^(1 - d/2) at 0 for the periodic lattice in d dimensions."""
    ball = math.pi ** (d / 2) / math.gamma(d / 2 + 1)
    return (d / 2) * ball * (2 * d) ** (d / 2) / (2 * math.pi) ** d


def law_value(ds, beta, gamma, tau, ell, sigma=1.0):
    """Leading term of N Var(D(t + tau) - D(t)) on a large graph whose density is ell lam^(ds/2 - 1) near 0."""
    th = theta(ds, beta, gamma)
    return sigma**4 / beta * 2 ** (2 * th) * math.gamma(1 - 2 * th) / (2 * th) * tau ** (2 * th) * ell


def kappa(r0, r1):
    """Kullback-Leibler divergence per transition of one mode with lag correlations r0 (null) and r1."""
    q0, q1 = 1.0 - r0**2, 1.0 - r1**2
    return 0.5 * np.log(q1 / q0) + r1 * (r1 - r0) / q1


def evidence_per_day(lam, beta0, beta1, delta=1.0):
    """K: the sum of kappa over the modes, for two members of the family observed every delta."""
    return float(np.sum(kappa(np.exp(-lam**beta0 * delta), np.exp(-lam**beta1 * delta))))


def evidence_ceiling(lam, beta0, beta1):
    """The limit of evidence_per_day as the spacing goes to zero, which no spacing exceeds."""
    t = (beta0 - beta1) * np.log(lam)
    return float(0.5 * np.sum(np.expm1(t) - t))


def fisher_ceiling(lam):
    """Upper bound on the Fisher information of one change, for every beta and every spacing."""
    return float(0.5 * np.sum(np.log(lam) ** 2))


def binary_kl(a, b):
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))
