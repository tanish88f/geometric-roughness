"""Draw every figure of the paper, and the README figure, from the saved results. Run: python plots.py"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import (BLUE, BLUES, COL, DASH, FULL, GREEN, GREY, INK, LIGHT, MUTED, ORANGE, clean, dot, panel, plt, rows, save)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
from exact_law import FAMILY, predicted, ring_eigenvalues  # noqa: E402

PAPER = ROOT / "paper" / "figs"
SAMPLES = [("us", "U.S. sectors"), ("us_new", "other U.S. stocks"), ("europe", "European sectors")]
TARGETS = [("next_disp_vol", "volatility of dispersion"), ("next_disp_mean", "average dispersion"),
           ("next_H", "roughness"), ("next_vol", "volatility"), ("next_mdd", "drawdown"),
           ("next_sharpe", "Sharpe ratio"), ("next_ret", "return")]


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def law(panel_name):
    with open(ROOT / "results/exact_law.csv", encoding="utf-8") as f:
        d = pd.DataFrame([r for r in csv.DictReader(f) if r["panel"] == panel_name]).drop(columns="panel").astype(float)
    return {k: (g.tau.to_numpy(), g.local_H.to_numpy()) for k, g in d.groupby(["n", "beta", "gamma"], sort=False)}


def law_axes(ax, top=0.56):
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e9)
    ax.set_ylim(0, top)
    ax.set_xticks([1e-3, 1, 1e3, 1e6, 1e9])
    ax.minorticks_off()
    ax.set_xlabel("time lag, in units of the fastest mode")
    clean(ax)


def draw_sizes(ax):
    for ((n, _, _), (t, h)), c, (x, y, s) in zip(law("size").items(), BLUES, ((1.5e4, .16, "100 nodes"), (2.5e5, .29, "10,000"), (2.2e5, .415, "1,000,000"))):
        ax.plot(t, h, color=c)
        ax.text(x, y, s, fontsize=7)
    ax.axhline(predicted(1.4, 0.3), color=INK, lw=0.8, ls=DASH)
    ax.text(1.4e-3, predicted(1.4, 0.3) - .012, "predicted", va="top", fontsize=7)
    law_axes(ax)
    ax.set_ylabel("roughness exponent $H$")


def draw_family(ax):
    for ((_, b, g), (t, h)), c, y in zip(law("family").items(), BLUES, (.472, .381, .289, .197)):
        ax.plot(t, h, color=c)
        ax.text(2e6 if b > 1.5 else 3e3, y, rf"$\beta$ = {b:g}", fontsize=7, ha="center")
    law_axes(ax)


def gain(ax, sample, y, label=False):
    old, new = (sample[k]["next_disp_vol"] for k in ("overlapping", "known"))
    g, r = new["gain_pct_fold_mean"], new["geometry"]
    ax.plot([r["gain_pct"] - 1.96 * r["se_pct"], r["gain_pct"] + 1.96 * r["se_pct"]], [y - .17] * 2, color=BLUES[0], lw=4, solid_capstyle="butt")
    o = round(old["gain_pct_fold_mean"], 1)
    dot(ax, o, y + .17, ORANGE, hollow=True)
    dot(ax, g, y - .17, BLUE)
    ax.text(o + 1.2, y + .16, f"{o:+.1f}" if o else "0.0", va="center", fontsize=7)
    ax.text(g, y - .3, f"{g:+.1f}".replace("-", "−"), ha="center", va="top", fontsize=7, bbox=dict(fc="white", ec="none", pad=.6))


def table():
    """The paper's table of forecast gains."""
    t = load("timing_correction.json")
    num = lambda v: "$" + f"{v:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0") + "$"  # noqa: E731
    out = [r"\begin{tabular}{@{}lrrrcr@{}}\toprule",
           r" & \multicolumn{2}{c}{Not all known} & \multicolumn{2}{c}{Known only} & Against\\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Sample & all & recent & gain & 95\% interval & last value\\\midrule"]
    for target, name in (("next_disp_vol", "Volatility of dispersion"), ("next_disp_mean", "Average dispersion")):
        out.append(r"\multicolumn{6}{@{}l}{\emph{" + name + r"}}\\")
        for key, label in SAMPLES:
            r = {k: t[key][k][target] for k in ("overlapping", "recent", "known")}
            g = r["known"]["geometry"]
            lo, hi = (g["gain_pct"] + s * 1.96 * g["se_pct"] for s in (-1, 1))
            cells = [num(r[k]["gain_pct_fold_mean"]) for k in r] + [f"${lo:.1f}$ to ${hi:.1f}$", num(r["known"]["full_vs_last_value"]["gain_pct"])]
            out.append(f"{label} & " + " & ".join(cells) + r"\\")
        out.append(r"\addlinespace")
    (ROOT / "paper/tables").mkdir(exist_ok=True)
    (ROOT / "paper/tables/gain.tex").write_text("\n".join(out[:-1] + [r"\bottomrule\end{tabular}"]) + "\n", encoding="utf-8", newline="\n")


def summary():
    t = load("timing_correction.json")
    samples = [(k, n) for k, n in SAMPLES if k in t]
    fig = plt.figure(figsize=(FULL, 2.35))
    a, b, c = fig.add_axes([.06, .19, .27, .66]), fig.add_axes([.385, .19, .27, .66]), fig.add_axes([.80, .19, .19, .66])
    draw_sizes(a)
    panel(a, "a", "The law on rings of three sizes")
    draw_family(b)
    panel(b, "b", "Four systems, one covariance")
    y = np.arange(len(samples))[::-1]
    c.plot([0, 0], [-.62, len(samples) - .45], color=INK, lw=.8, zorder=1)
    for (k, _), yy in zip(samples, y):
        gain(c, t[k], yy)
    rows(c, ["U.S.\nsectors", "other U.S.\nstocks", "European\nsectors"][:len(samples)], y)
    c.set_ylim(-1.15, len(samples) - .45)
    c.set_xlim(-14, 13)
    dot(c, [], [], ORANGE, hollow=True, label="old rule")
    dot(c, [], [], BLUE, label="corrected")
    c.legend(loc="lower left", bbox_to_anchor=(-.3, -.045), ncol=2, columnspacing=.8, handletextpad=.1)
    clean(c, "x")
    c.set_xlabel("forecast error removed (%)")
    panel(c, "c", "Forecasting gain", x=-.6)
    save(fig, "summary", PAPER, ROOT / "figures/summary.png")


def window():
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    fig.subplots_adjust(.13, .2, .965, .97)
    for (t, h), c, (x, y, s) in zip(law("window").values(), (BLUE, ORANGE, GREEN), (
            (3e2, .27, r"$H$ = 0.25: inside"), (3e1, .515, r"$H$ = 0.55: stays at one half"), (6e1, .035, r"$H$ = −0.15: falls to zero"))):
        ax.plot(t, h, color=c)
        ax.text(x, y, s, fontsize=7)
    law_axes(ax, .575)
    ax.set_ylabel("roughness exponent $H$")
    save(fig, "window", PAPER)


def family():
    fig = plt.figure(figsize=(FULL, 2.2))
    a, b, c = (fig.add_axes([x, .2, .25, .65]) for x in (.065, .40, .735))
    lam = ring_eigenvalues(256)[1:]
    k = np.arange(1, len(lam) + 1)
    for (beta, gamma), col, w in zip(FAMILY, BLUES, (6, 4.4, 2.8, 1.2)):
        v = lam ** (2 * gamma - beta)
        a.loglog(k, v / v.max(), color=col, lw=w, label=rf"$\beta$ = {beta:g}")
        b.loglog(k, lam ** -beta, color=col)
    a.legend(loc="lower left", handlelength=1.6)
    a.set_ylabel("eigenvalue of the covariance")
    b.set_ylabel("correlation time of the mode")
    for ax in (a, b):
        ax.set_xlabel("mode, slowest first")
        ax.minorticks_off()
        ax.set_xlim(.9, 150)
        clean(ax)
    b.text(2.2, lam[1] ** -3 * 9, r"$\beta$ = 3", fontsize=7)
    b.text(1.05, lam[0] ** -1.2 * .16, r"$\beta$ = 1.2", fontsize=7, va="top")
    s = pd.read_csv(ROOT / "data/synthetic_validation.csv")
    c.plot([.8, 1.65], [.8, 1.65], color=INK, lw=.8, ls=DASH)
    dot(c, s.beta, s.beta_rec, BLUE, 4.2)
    c.set_xlim(.8, 1.55)
    c.set_ylim(.35, 1.68)
    c.set_xlabel(r"true $\beta$")
    c.set_ylabel(r"$\beta$ from measured roughness")
    clean(c)
    panel(a, "a", "Same covariance spectrum")
    panel(b, "b", "Different memory")
    panel(c, "c", "Recovery from roughness")
    save(fig, "family", PAPER)


def estimator():
    r = load("dimension_estimator.json")["rows"]
    y = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    fig.subplots_adjust(.385, .33, .985, .98)
    ax.axvline(2, color=LIGHT, lw=5, zorder=0)
    for v, yy in zip(r, y):
        if v["true_dimension"]:
            ax.plot([v["true_dimension"]] * 2, [yy - .3, yy + .3], color=INK, lw=1.4, solid_capstyle="butt")
            dot(ax, v["from_true_graph"], yy, GREY)
        dot(ax, v["from_returns"]["median"], yy, BLUE, 5.4)
    ax.plot([], [], color=INK, lw=1.4, marker="|", ms=7, ls="none", mew=1.4, label="true dimension")
    dot(ax, [], [], GREY, label="estimate, exact graph")
    dot(ax, [], [], BLUE, 5.4, label="estimate, from returns")
    rows(ax, [v["case"].replace("lattice, dimension 1", "one-dimensional lattice").replace("lattice, dimension 2", "two-dimensional lattice")
              .replace("lattice, dimension 3", "three-dimensional lattice") for v in r], y)
    ax.set_xlim(.8, 3.2)
    ax.set_ylim(-.6, len(r) - .4)
    clean(ax, "x")
    ax.set_xlabel("spectral dimension")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, columnspacing=1, handletextpad=.1, bbox_to_anchor=(.5, -.02), fontsize=6.8)
    save(fig, "estimator", PAPER)


def calibration():
    d = pd.read_csv(ROOT / "results/zcons_calibration_table.csv")
    y = np.arange(len(d))[::-1]
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    fig.subplots_adjust(.385, .17, .975, .89)
    ax.axvline(5, color=INK, lw=.8, ls=DASH)
    ax.hlines(y, 100 * d.calibrated_size, 100 * d.raw_gaussian_size, color=LIGHT, lw=2.6)
    dot(ax, 100 * d.raw_gaussian_size, y, ORANGE, hollow=True, label="normal reference")
    dot(ax, 100 * d.calibrated_size, y, BLUE, label="simulated reference")
    rows(ax, [f"{'ring' if g == 'ring' else 'torus'}, {n} nodes, $H$ = {h:.2f}" for g, n, h in zip(d.graph, d.N, d.H_true)], y)
    ax.set_xlim(-3, 100)
    ax.set_ylim(-.6, len(d) - .4)
    clean(ax, "x")
    ax.set_xlabel("rejections at a nominal 5% level (%)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.04, .98), ncol=2, columnspacing=1, handletextpad=.1)
    save(fig, "calibration", PAPER)


def timing():
    p = pd.read_csv(ROOT / "data/panel_us.csv", parse_dates=["train_end", "target_end"])
    info = p.groupby("fold_id")[["train_end", "target_end"]].first()
    now, first = 40, 30
    today = info.train_end[now]
    fig = plt.figure(figsize=(FULL, 2.75))
    a, b, c = fig.add_axes([.012, .2, .36, .66]), fig.add_axes([.545, .2, .19, .66]), fig.add_axes([.80, .2, .19, .66])
    for f in range(first, now + 1):
        s, e = info.train_end[f], info.target_end[f]
        col = BLUE if f == now else (GREY if e <= today else ORANGE)
        a.plot([s, e], [now - f] * 2, color=col, lw=4.2, solid_capstyle="butt")
    a.axvline(today, color=INK, lw=.9)
    a.text(today + pd.Timedelta(days=15), 9.5, "forecast date", va="center", fontsize=7)
    a.text(info.target_end[now], .0, "  to be forecast", va="center", fontsize=7)
    a.text(info.target_end[now - 2], 2, "   not yet known", va="center", fontsize=7)
    a.text(info.train_end[now - 8], 8, "known  ", va="center", ha="right", fontsize=7)
    a.set_ylim(now - first + .8, -.9)
    a.set_yticks([])
    a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    a.set_xlim(info.train_end[first] - pd.Timedelta(days=60), info.target_end[now] + pd.Timedelta(days=290))
    clean(a, "x")
    a.set_xlabel("period covered by each training target")
    panel(a, "a", "Labels used on 6 September 2018")
    t = load("timing_correction.json")["us"]
    y = np.arange(len(TARGETS))[::-1].astype(float)
    for ax, key, get in ((b, "geometry", lambda r: r["gain_pct_fold_mean"]), (c, "full_vs_last_value", lambda r: r["full_vs_last_value"]["gain_pct"])):
        ax.axvline(0, color=INK, lw=.8)
        old, new = ([get(t[k][n]) for n, _ in TARGETS] for k in ("overlapping", "known"))
        ax.hlines(y, old, new, color=LIGHT, lw=2.6)
        dot(ax, old, y, ORANGE, hollow=True, label="old rule")
        dot(ax, new, y, BLUE, label="corrected")
        ax.set_ylim(-.6, len(TARGETS) - .4)
        clean(ax, "x")
        ax.set_xlabel("error removed (%)")
    rows(b, [n for _, n in TARGETS], y)
    c.set_yticks([])
    panel(b, "b", "Adding the geometry", x=-.0)
    panel(c, "c", "Full model vs last value", x=0)
    b.legend(*b.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(-.02, -.1), ncol=1, handletextpad=.1, labelspacing=.2)
    save(fig, "timing", PAPER)


if __name__ == "__main__":
    for draw in (table, summary, window, family, estimator, calibration, timing):
        draw()
    print("wrote", ", ".join(sorted(f.name for f in PAPER.glob("*.pdf"))))
