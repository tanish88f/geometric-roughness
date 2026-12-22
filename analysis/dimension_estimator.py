"""Does the heat-trace estimator recover the dimension of the graph from returns?

Fields are simulated on periodic lattices of known dimension (1, 2, 3) and pushed through the estimator the
pipeline uses, once on the true graph Laplacian and once on the graph built from the correlation matrix of
504 days of returns. Two factor models, which have no lattice at all, are added.
The script also records kappa, the ratio of the largest to the smallest nonzero eigenvalue. By
Proposition 1 of the paper the estimate must lie between 2/kappa and 2 kappa.

Run: python analysis/dimension_estimator.py     (under a minute). Writes results/dimension_estimator.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import grt_spde_validation as g  # noqa: E402

DAYS, SEEDS, BETA, H = 504, 20, 1.0, 0.15


def lattice(d, side):
    """Normalized Laplacian eigenvalues and eigenvectors of a periodic lattice with side**d nodes."""
    e, u = g.ring_eig_full(side)
    lam, vec = e, u
    for _ in range(d - 1):
        lam = np.add.outer(lam, e).ravel()
        vec = np.einsum("ik,jl->ijkl", vec, u).reshape(vec.shape[0] * side, -1)
    order = np.argsort(lam)
    return lam[order] / (2 * d), vec[:, order]


def estimate(eigenvalues):
    e = eigenvalues[eigenvalues > 1e-10]
    return g.heat_ds(e)[0], e.max() / e.min()


def summary(x):
    x = np.array(x)
    return {"median": round(float(np.median(x)), 3), "min": round(float(x.min()), 3), "max": round(float(x.max()), 3)}


def main():
    rows = []
    for d, side in ((1, 216), (2, 15), (3, 6)):
        lam, vec = lattice(d, side)
        gamma = (4 * BETA * (1 - H) - d) / 8
        est, kap = [], []
        for s in range(SEEDS):
            rng = np.random.default_rng([11, d, s])
            _, y = g.simulate_modal_field(lam, BETA, gamma, 1.0, DAYS, 1.0, rng, 500, return_modes_only=False)
            a, k = estimate(g.normalized_laplacian_eigs_from_corr(g.lw_corr_from_returns(y @ vec[:, 1:].T)))
            est.append(a), kap.append(k)
        rows.append({"case": f"lattice, dimension {d}", "nodes": side**d, "true_dimension": d,
                     "from_true_graph": round(float(estimate(lam)[0]), 3), "from_returns": summary(est), "kappa": summary(kap)})
    for name, factors in (("one common factor", 1), ("three common factors", 3)):
        est, kap = [], []
        for s in range(SEEDS):
            rng = np.random.default_rng([12, factors, s])
            common = rng.standard_normal((DAYS, factors)) @ rng.standard_normal((factors, 216))
            x = common / np.sqrt(factors) + rng.standard_normal((DAYS, 216))
            a, k = estimate(g.normalized_laplacian_eigs_from_corr(g.lw_corr_from_returns(x)))
            est.append(a), kap.append(k)
        rows.append({"case": name, "nodes": 216, "true_dimension": None, "from_true_graph": None,
                     "from_returns": summary(est), "kappa": summary(kap)})
    for r in rows:
        print(r)
    (ROOT / "results/dimension_estimator.json").write_text(
        json.dumps({"days": DAYS, "seeds": SEEDS, "beta": BETA, "H": H, "rows": rows}, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
