"""Graphs with known Laplacian spectra, and the graph built from the correlations of a panel of returns."""
import numpy as np
from sklearn.covariance import LedoitWolf


def ring_spectrum(n):
    """The n - 1 nonzero eigenvalues of the normalized Laplacian of a ring with n nodes, with multiplicity."""
    k = np.arange(1, n)
    return np.sort(1.0 - np.cos(2.0 * np.pi * k / n))


def torus_spectrum(d, side):
    """Nonzero eigenvalues of the normalized Laplacian of a periodic lattice with side**d nodes (d_s = d)."""
    e = (1.0 - np.cos(2.0 * np.pi * np.arange(side) / side)) / d
    x = e
    for _ in range(d - 1):
        x = np.add.outer(x, e).ravel()
    return np.sort(x)[1:]


def ring_basis(n):
    """Eigenvalues (ascending) and orthonormal eigenvectors of the combinatorial Laplacian of a ring."""
    m = np.arange(n)
    eigvals = [0.0]
    vecs = [np.ones(n) / np.sqrt(n)]
    for k in range(1, n // 2 + 1):
        lam_k = 2.0 * (1.0 - np.cos(2.0 * np.pi * k / n))
        if k < n / 2:
            c = np.cos(2.0 * np.pi * k * m / n)
            c /= np.linalg.norm(c)
            s = np.sin(2.0 * np.pi * k * m / n)
            s /= np.linalg.norm(s)
            eigvals += [lam_k, lam_k]
            vecs += [c, s]
        else:
            c = np.cos(np.pi * m)
            c /= np.linalg.norm(c)
            eigvals.append(lam_k)
            vecs.append(c)
    eigvals = np.array(eigvals)
    vectors = np.array(vecs).T
    order = np.argsort(eigvals)
    return eigvals[order], vectors[:, order]


def lattice_basis(d, side):
    """Normalized Laplacian eigenvalues (ascending) and eigenvectors of a periodic lattice with side**d nodes."""
    e, u = ring_basis(side)
    lam, vec = e, u
    for _ in range(d - 1):
        lam = np.add.outer(lam, e).ravel()
        vec = np.einsum("ik,jl->ijkl", vec, u).reshape(vec.shape[0] * side, -1)
    order = np.argsort(lam)
    return lam[order] / (2 * d), vec[:, order]


def correlation_from_returns(returns):
    """Ledoit-Wolf shrunk correlation matrix of a (days x stocks) array."""
    cov = LedoitWolf().fit(returns).covariance_
    d = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-12))
    c = cov * np.outer(d, d)
    c = np.clip(0.5 * (c + c.T), -1, 1)
    np.fill_diagonal(c, 1.0)
    return c


def laplacian_from_weights(w):
    """Normalized Laplacian I - D^(-1/2) W D^(-1/2) of the weights with the diagonal removed."""
    w = np.abs(np.asarray(w, float)).copy()
    np.fill_diagonal(w, 0.0)
    deg = np.maximum(w.sum(1), 1e-12)
    di = 1.0 / np.sqrt(deg)
    lap = np.eye(len(w)) - w * np.outer(di, di)
    return 0.5 * (lap + lap.T)


def correlation_spectrum(c):
    """Eigenvalues of the normalized Laplacian of the graph with weights |C|."""
    return np.sort(np.maximum(np.linalg.eigvalsh(laplacian_from_weights(c)), 0.0))
