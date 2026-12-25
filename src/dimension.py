"""Does the heat-trace estimator recover the dimension of the graph from returns?

Fields are simulated on periodic lattices of known dimension (1, 2, 3) and pushed through the estimator used on the
equity panels, once on the true graph Laplacian and once on the graph built from the correlation matrix of 504 days of
returns. Two factor models, which have no lattice at all, are added. kappa is the ratio of the largest to the
smallest nonzero eigenvalue; the estimate is confined to [2/kappa, 2 kappa]. Writes results/dimension_estimator.json.
"""
import json
from pathlib import Path

import numpy as np

from graphs import correlation_from_returns, correlation_spectrum, lattice_basis
from heat_trace import heat_ds
from simulate import modal_field

ROOT = Path(__file__).resolve().parents[1]
DAYS, SEEDS, BETA, H = 504, 20, 1.0, 0.15
LATTICES = ((1, 216), (2, 15), (3, 6))


def estimate(eigenvalues):
    e = eigenvalues[eigenvalues > 1e-10]
    return heat_ds(e)[0], e.max() / e.min()


def correlation_graphs(d, side):
    """Spectra of the graphs built from returns, one per seed, for the lattice of dimension d."""
    lam, vec = lattice_basis(d, side)
    gamma = (4 * BETA * (1 - H) - d) / 8
    out = []
    for seed in range(SEEDS):
        rng = np.random.default_rng([11, d, seed])
        y = modal_field(lam, BETA, gamma, 1.0, DAYS, rng, 500)
        out.append(correlation_spectrum(correlation_from_returns(y @ vec[:, 1:].T)))
    return lam, out


def summary(x):
    x = np.array(x)
    return {"median": round(float(np.median(x)), 3), "min": round(float(x.min()), 3), "max": round(float(x.max()), 3)}


def main(verbose=True):
    rows = []
    for d, side in LATTICES:
        lam, graphs = correlation_graphs(d, side)
        est, kap = zip(*(estimate(g) for g in graphs))
        rows.append({"case": f"lattice, dimension {d}", "nodes": side**d, "true_dimension": d,
                     "from_true_graph": round(float(estimate(lam)[0]), 3), "from_returns": summary(est),
                     "kappa": summary(kap)})
    for name, factors in (("one common factor", 1), ("three common factors", 3)):
        est, kap = [], []
        for seed in range(SEEDS):
            rng = np.random.default_rng([12, factors, seed])
            common = rng.standard_normal((DAYS, factors)) @ rng.standard_normal((factors, 216))
            x = common / np.sqrt(factors) + rng.standard_normal((DAYS, 216))
            a, k = estimate(correlation_spectrum(correlation_from_returns(x)))
            est.append(a)
            kap.append(k)
        rows.append({"case": name, "nodes": 216, "true_dimension": None, "from_true_graph": None,
                     "from_returns": summary(est), "kappa": summary(kap)})
    if verbose:
        for r in rows:
            print(r)
    out = {"days": DAYS, "seeds": SEEDS, "beta": BETA, "H": H, "rows": rows}
    (ROOT / "results/dimension_estimator.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    main()
