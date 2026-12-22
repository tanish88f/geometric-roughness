"""Draw the README figure from the saved results. Run: python plots.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES, MARKETS = ["#a9cdf6", "#6ba7ee", "#257de0"], ["#257de0", "#f47230", "#00b894"]
TARGETS = [("next_disp_vol", "volatility of dispersion"), ("next_disp_mean", "mean dispersion"),
           ("next_ret", "return"), ("next_mdd", "max drawdown"), ("next_sharpe", "Sharpe ratio"),
           ("next_H", "roughness"), ("next_vol", "volatility")]


def gains():
    with open(ROOT / "results/repro/all_targets_hybrid.csv", encoding="utf-8") as f:
        us = {r["target"]: float(r["pct_gain"]) for r in csv.DictReader(f)}
    load = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8"))["specificity"]["per_target_gain_pct"]
    return [("U.S. (original)", us), ("U.S. (new stocks)", load("replication_result.json")),
            ("Europe", load("replication_result_europe.json"))]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    with open(ROOT / "results/exact_law.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["panel"] == "size"]
    for n, c, xy in zip((10**2, 10**4, 10**6), BLUES, ((1.2e4, .17), (3e5, .285), (2e5, .415))):
        pts = [(float(r["tau"]), float(r["local_H"])) for r in rows if int(r["n"]) == n]
        a.semilogx(*zip(*pts), color=c, lw=2)
        a.text(*xy, f"{n:,} nodes", fontsize=9.5)
    a.axhline(0.392857, color=MUTED, lw=1, ls=(0, (4, 3)))
    a.text(1.4e-3, 0.383, "predicted", va="top", fontsize=9.5, color=MUTED)
    a.set_ylim(0, 0.55)
    a.set_xlim(1e-3, 1e10)
    a.set_title("Roughness exponent H of dispersion on a ring", loc="left", fontsize=11, pad=10)
    a.set_xlabel("time lag, in units of the fastest mode", fontsize=9.5, color=MUTED)
    a.grid(axis="y", color=GRID, lw=0.8)

    y = np.arange(len(TARGETS))[::-1]
    b.axvline(0, color=MUTED, lw=1)
    b.axhspan(y[1] - 0.5, y[0] + 0.5, color="#f4f4f4", zorder=0)
    for (name, g), c, dy in zip(gains(), MARKETS, (0.2, 0.0, -0.2)):
        b.plot([g[t] for t, _ in TARGETS], y + dy, "o", color=c, ms=8, mec="white", mew=1.2, label=name)
    b.set_yticks(y, [n for _, n in TARGETS])
    b.set_ylim(-0.6, len(TARGETS) - 0.4)
    b.set_title("Forecast error removed by the geometry (%)", loc="left", fontsize=11, pad=10)
    b.set_xlabel("right of zero: better. Shaded: targets named by the theory", fontsize=9.5,
                 color=MUTED)
    b.legend(frameon=False, fontsize=9.5, loc="lower right", handletextpad=0.2)
    b.grid(axis="x", color=GRID, lw=0.8)
    for ax in (a, b):
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
    b.tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(ROOT / "figures/summary.png", dpi=170, facecolor="white")
    print("wrote figures/summary.png")


if __name__ == "__main__":
    main()
