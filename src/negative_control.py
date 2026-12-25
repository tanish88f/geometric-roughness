"""Control: does the roughness implied by the correlation graph follow the measured roughness?

Synthetic sectors of two kinds go through the estimation pipeline: fields that spread on a ring, and a factor model
with no graph. Version 3.1 read a match between 1/2 - d_hat/4 and the measured roughness as evidence for the model,
which requires a positive rank correlation between them on the first kind. Writes results/negative_control.json
(about seven minutes).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from consistency import factor_returns, window_statistics
from graphs import ring_basis
from simulate import modal_field

ROOT = Path(__file__).resolve().parents[1]
NODES, DAYS, BURN = 256, 378, 3000


def experiment(n_sectors, n_boot):
    eig, vec = ring_basis(NODES)
    lam = np.sort(np.maximum(eig / 2.0, 0.0))
    rows = []
    for kind in ["geometric", "factor"]:
        for i in range(n_sectors):
            rng = np.random.default_rng(60000 + i + (0 if kind == "geometric" else 25000))
            if kind == "geometric":
                gamma = float(rng.uniform(0.12, 0.30))
                sigma = float(rng.uniform(0.6, 1.6))
                y = modal_field(lam, 1.0, gamma, sigma, 2 * DAYS, rng, BURN)
                x = y @ vec[:, 1:].T
            else:
                factors = int(rng.integers(1, 4))
                x = factor_returns(NODES, 2 * DAYS, factors, rng, vol_scale=float(rng.uniform(0.6, 1.6)))
            rec = window_statistics(x, DAYS, n_boot=n_boot)
            if rec is not None:
                rec.update(kind=kind, sector=i)
                rows.append(rec)
    out = []
    for kind, g in pd.DataFrame(rows).groupby("kind"):
        g = g.replace([np.inf, -np.inf], np.nan)
        a = g.dropna(subset=["implied_H", "H_obs"])
        ic, p = stats.spearmanr(a["implied_H"], a["H_obs"])
        b = g.dropna(subset=["resid", "sig_null", "next_disp_vol"])
        b = b[b["sig_null"] > 1e-6]
        z = (b["resid"] / b["sig_null"]).to_numpy()
        ic_z = stats.spearmanr(z, b["next_disp_vol"].to_numpy())[0]
        rng = np.random.default_rng(999)
        perm = np.array([stats.spearmanr(rng.permutation(z), b["next_disp_vol"].to_numpy())[0] for _ in range(2000)])
        out.append(dict(kind=kind, n=len(g), ic_impliedH_vs_Hobs=float(ic), p_impliedH=float(p),
                        Z_mean=float(np.mean(z)), Z_std=float(np.std(z)), ic_Z_vs_nextdispvol=float(ic_z),
                        p_permutation=float(np.mean(np.abs(perm) >= abs(ic_z)))))
    return pd.DataFrame(out)


def main(verbose=True):
    out = {}
    for label, n_sectors, n_boot in (("quick_20_sectors", 20, 16), ("full_40_sectors", 40, 24)):
        table = experiment(n_sectors, n_boot)
        out[label] = {r["kind"]: {k: v for k, v in r.items() if k != "kind"}
                      for r in json.loads(table.to_json(orient="records", double_precision=6))}
    (ROOT / "results/negative_control.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    if verbose:
        print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
