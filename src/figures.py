"""Draw every figure of the paper and write its table.

Curves of the theory are evaluated from its formulas; points and intervals come from the saved results and derived
data. Two figures run small seeded simulations with the repository's own model: the space-time fields of principle()
and the correlation graphs of dimension_figure(). Run through reproduce.py, or: python src/figures.py [name ...]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import days
import dimension
from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DIVERGE, DOT, FAINT, FULL, GREEN, GREY, GRID, INK,
                      LIGHT, MUTED, ORANGE, RUSTS, SEQ_BLUE, clean, dot, label, plt, rows, save)
from graphs import ring_basis, ring_spectrum
from heat_trace import local_slope
from simulate import modes
from theory import evidence_per_day, increment_variance, local_exponent, theta

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "figs"
SAMPLES = [("us", "U.S. sectors"), ("us_new", "other U.S. stocks"), ("europe", "European sectors")]
TARGETS = [("next_disp_vol", "volatility of dispersion"), ("next_disp_mean", "average dispersion"),
           ("next_H", "roughness"), ("next_vol", "volatility"), ("next_mdd", "drawdown"),
           ("next_sharpe", "Sharpe ratio"), ("next_ret", "return")]
N, S = 256, -0.8                                  # the ring of the examples and the common value of 2 gamma - beta
BETAS = (1.2, 1.5, 2.0, 3.0)                      # four members of the family
FAMILY = [(b, (b + S) / 2) for b in BETAS]
MEMBERS = BLUES[1:]                               # beta light to dark
CASES = [(1.0, 0.25), (1.0, 0.10), (1.0, 0.45)]   # inside, above and below the window
minus = lambda s: s.replace("-", "−")  # noqa: E731


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def axes(fig, left, bottom, width, height, **kw):
    """Axes placed in inches, so that panels share edges exactly."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kw)


def head(fig, x, y, letter, title):
    """'(a)  title' at a position in inches."""
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, f"({letter})  {title}", fontsize=8, va="baseline", ha="left")


# ---------------------------------------------------------------- Figure 1: one covariance, many dynamics
def principle():
    lam = ring_spectrum(N)
    comb, basis = ring_basis(N)
    lam_b, u = comb[1:] / 2, basis[:, 1:]
    cov = (u * (0.5 * lam_b ** S)) @ u.T
    fields = {b: modes(lam_b, b, S, 201, 1.0, [np.random.default_rng([2026, m]) for m in range(len(lam_b))]) @ u.T
              for b in (BETAS[0], BETAS[-1])}
    fig = plt.figure(figsize=(FULL, 2.28))

    a = axes(fig, .36, .40, 1.36, 1.36)
    top = np.abs(cov).max()
    a.imshow(cov, cmap=DIVERGE, vmin=-top, vmax=top, interpolation="antialiased")
    a.set_xticks([0, 255], ["1", "256"])
    a.set_yticks([0, 255], ["1", "256"])
    a.set_xlabel("stock", labelpad=-5)
    a.set_ylabel("stock", labelpad=-9)

    top = max(np.abs(x).max() for x in fields.values()) * .8
    for b, y0 in ((BETAS[0], 1.12), (BETAS[-1], .40)):
        ax = axes(fig, 2.20, y0, 1.88, .60)
        ax.imshow(fields[b].T, cmap=DIVERGE, vmin=-top, vmax=top, aspect="auto", origin="lower",
                  extent=(0, 200, 1, 256), interpolation="antialiased")
        ax.set_yticks([1, 256], ["1", "256"])
        ax.set_xticks([0, 50, 100, 150, 200])
        if y0 > 1:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", bottom=False)      # its ticks would run into the title below
        else:
            ax.set_xlabel("day", labelpad=0)
        ax.set_ylabel("stock", labelpad=-9)
        h = theta(1, b, (b + S) / 2)
        ax.set_title(rf"$\beta$ = {b:g}  ($H$ = {h:.2f})", fontsize=7.2, pad=2.0, loc="right", color=INK)
    fig.text(2.20 / FULL, 1.735 / 2.28, "same day 0", fontsize=6.6, color=MUTED, ha="left", va="bottom")

    c = axes(fig, 4.52, .40, 1.00, 1.36)
    k = 24
    lk = 1 - np.cos(2 * np.pi * k / N)
    tau = np.logspace(-1, 4, 300)
    for b, col in zip(BETAS, MEMBERS):
        c.plot(tau, np.exp(-lk ** b * tau), color=col, lw=1.2)
    c.set_xscale("log")
    c.set_xlim(.1, 1e4)
    c.set_ylim(0, 1.04)
    c.set_xticks([.1, 10, 1000], ["0.1", "10", "$10^3$"])
    c.minorticks_off()
    c.set_yticks([0, .5, 1])
    c.set_xlabel("lag (days)", labelpad=0)
    c.set_ylabel("lag correlation", labelpad=1)
    for b, x, y in ((1.2, .14, .60), (3.0, 420, .60)):
        label(c, x, y, rf"$\beta$ = {b:g}", color=MEMBERS[BETAS.index(b)], fontsize=6.8)
    clean(c)

    d = axes(fig, 5.94, .40, .99, 1.36)
    tau = np.logspace(0, 3, 80)
    for b, col in zip(BETAS, MEMBERS):
        v = increment_variance(lam, b, S, tau)
        d.plot(tau, v, color=col, lw=1.2)
    d.set_xscale("log")
    d.set_yscale("log")
    d.set_xlim(1, 1000)
    d.set_xticks([1, 10, 100, 1000], ["1", "10", "$10^2$", "$10^3$"])
    d.minorticks_off()
    d.set_xlabel("lag (days)", labelpad=0)
    d.set_ylabel(r"$\mathrm{Var}\,[D(t+\tau)-D(t)]$", labelpad=0)
    for b, col in ((1.2, MEMBERS[0]), (3.0, MEMBERS[-1])):
        v = increment_variance(lam, b, S, np.array([30.0]))[0]
        label(d, 30, v * (2.2 if b == 1.2 else .28), rf"$\beta$ = {b:g}", color=col, fontsize=6.8, ha="center")
    clean(d)
    for x0, letter, title in ((.02, "a", "one covariance"), (1.94, "b", "two dynamics"), (4.16, "c", "one mode's memory"),
                              (5.55, "d", "dispersion")):
        head(fig, x0, 2.08, letter, title)
    save(fig, "principle", PAPER, ROOT / "figures/one_covariance.png")


# ---------------------------------------------------------------- the law and its window
def law_axes(ax, top=0.56, ylabel=True):
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e9)
    ax.set_ylim(0, top)
    ax.set_xticks([1e-3, 1, 1e3, 1e6, 1e9])
    ax.set_yticks([0, .1, .2, .3, .4, .5])
    ax.minorticks_off()
    ax.set_xlabel("time lag $\\tau$", labelpad=1)
    if ylabel:
        ax.set_ylabel("local exponent $H(\\tau)$")
    clean(ax)


def law_figure():
    lam = ring_spectrum(10 ** 6)
    taus = np.logspace(-3, 9, 97)
    fig = plt.figure(figsize=(FULL, 4.05))

    a = axes(fig, .46, 2.35, 2.78, 1.45)
    beta, gam = np.linspace(.6, 3.2, 521), np.linspace(0, 1.3, 521)
    bb, gg = np.meshgrid(beta, gam)
    th = 1 - (1 + 8 * gg) / (4 * bb)
    a.pcolormesh(beta, gam, np.clip(th, 0, .5), cmap=SEQ_BLUE, vmin=0, vmax=.62, shading="auto", rasterized=True)
    a.contourf(beta, gam, th, levels=[.5, 99], colors=[BAND_ORANGE])
    a.contourf(beta, gam, th, levels=[-99, 0], colors=["#f2f2f2"])
    cs = a.contour(beta, gam, th, levels=[.1, .2, .3, .4], colors="white", linewidths=.7)
    a.contour(beta, gam, th, levels=[0, .5], colors=INK, linewidths=.8)
    on = lambda b, v: (b, (4 * b * (1 - v) - 1) / 8)          # the point of the contour theta = v at beta = b
    a.clabel(cs, fmt="%.1f", fontsize=6.4, colors=[INK, "white", "white", "white"],
             manual=[on(2.6, .1), on(1.6, .2), on(2.6, .3), on(2.6, .4)])
    a.plot(beta, (beta + S) / 2, color=INK, lw=1.0, ls=DASH)
    label(a, 2.13, (2.13 - .8) / 2 + .105, r"$2\gamma-\beta=-0.8$", rotation=27, rotation_mode="anchor", ha="center")
    for (b, g), col in zip(FAMILY, MEMBERS):
        dot(a, b, g, col, 5.6, zorder=5)
    for (b, g), m, col in zip(CASES, ("s", "^", "v"), (BLUE, ORANGE, GREEN)):
        dot(a, b, g, col, 5.4, marker=m, zorder=6)
    label(a, .66, 1.17, "$H=0$")
    label(a, .66, 1.05, "no plateau", fontsize=6.6, color=MUTED)
    label(a, 2.75, .12, r"$H=\frac{1}{2}$", ha="center")
    a.set_xlim(.6, 3.2)
    a.set_ylim(0, 1.3)
    a.set_xticks([1, 2, 3])
    a.set_yticks([0, .5, 1])
    a.set_xlabel(r"memory exponent $\beta$", labelpad=1)
    a.set_ylabel(r"noise exponent $\gamma$", labelpad=2)

    b = axes(fig, 3.98, 2.35, 2.90, 1.45)
    x = np.linspace(.6, 3.2, 400)
    b.plot(x, np.minimum(-(1 + 4 * S) / (4 * x), .5), color=INK, lw=1.0, ls=DASH)
    for (beta_i, gamma_i), col in zip(FAMILY, MEMBERS):
        v = local_exponent(lam, beta_i, gamma_i, np.array([1e3]))[0]
        b.plot([.6, beta_i, beta_i], [v, v, 0], color=col, lw=.6, ls=DOT)
        dot(b, beta_i, v, col, 5.6, zorder=5)
    label(b, 2.25, .32, r"$H=\dfrac{2.2}{4\beta}$", fontsize=7.6)
    b.set_xlim(.6, 3.2)
    b.set_ylim(0, .56)
    b.set_xticks([1.2, 1.5, 2, 3], ["1.2", "1.5", "2", "3"])
    b.set_yticks([0, .1, .2, .3, .4, .5])
    b.set_xlabel(r"$\beta$ along $2\gamma-\beta=-0.8$", labelpad=1)
    b.set_ylabel("exponent at lag $10^3$", labelpad=1)
    clean(b)

    c = axes(fig, .46, .40, 2.78, 1.40)
    curves = [local_exponent(lam, bt, g, taus) for bt, g in CASES]
    for h, col in zip(curves, (BLUE, ORANGE, GREEN)):
        c.plot(taus, h, color=col)
    for h, x0, m, col in zip(curves, (3e5, 3e5, 3e1), ("s", "^", "v"), (BLUE, ORANGE, GREEN)):
        dot(c, x0, h[np.argmin(np.abs(taus - x0))], col, 5.4, marker=m, zorder=5)
    label(c, 2e1, .268, r"$\theta=0.25$: a plateau", color=BLUE)
    label(c, 2e1, .522, r"$\theta=0.55$: stays at $\frac{1}{2}$", color=ORANGE)
    label(c, 2e1, .045, r"$\theta=-0.15$: falls to 0", color=GREEN)
    law_axes(c, .58)

    d = axes(fig, 3.98, .40, 2.90, 1.40)
    for n, col in ((100, BLUES[1]), (10 ** 4, BLUES[2]), (10 ** 6, BLUES[4])):
        d.plot(taus, local_exponent(ring_spectrum(n), 1.4, 0.3, taus), color=col)
    label(d, 4e4, .045, "$N=10^2$", color=BLUES[1])
    label(d, 4e7, .24, "$10^4$", color=BLUES[2])
    label(d, 1.2e8, .418, "$10^6$", color=BLUES[4])
    forget = (1 - np.cos(2 * np.pi / 100)) ** -1.4
    d.axvline(forget, color=BLUES[1], lw=.7, ls=DOT)
    label(d, forget * 1.8, .17, "slowest mode of\n" r"$N=100$ forgets", color=BLUES[2], fontsize=6.6, va="center")
    p = theta(1, 1.4, 0.3)
    d.axhline(p, color=INK, lw=.7, ls=DASH)
    label(d, 1.4e-3, p - .012, rf"$\theta$ = {p:.3f}", va="top")
    law_axes(d)
    head(fig, .02, 3.90, "a", "the law over the two exponents")
    head(fig, 3.54, 3.90, "b", "one covariance, every $H$")
    head(fig, .02, 1.89, "c", r"inside and outside the window, $\beta=1$")
    head(fig, 3.54, 1.89, "d", r"three ring sizes, $\beta=1.4$, $\gamma=0.3$")
    save(fig, "law", PAPER)


# ---------------------------------------------------------------- days of data and the two routes
def days_figure():
    d = load("days.json")
    two = load("two_routes.json")
    lam = ring_spectrum(N)
    fig = plt.figure(figsize=(FULL, 2.3))

    a = axes(fig, .50, .40, 1.62, 1.55)
    for lo, hi in ((1.2, 1.4995), (1.5005, 3.0)):
        x = np.linspace(lo, hi, 300)
        a.plot(x, [days.changes_needed(evidence_per_day(lam, 1.5, v), evidence_per_day(lam, v, 1.5)) for v in x],
               color=BLUE, lw=1.2)
    for row in d["pairs"]:
        if row["beta0"] == 1.5:
            dot(a, row["beta1"], row["changes_needed_at_least"], BLUE, 4.4)
    a.axhline(1, color=FAINT, lw=.7, ls=DASH)
    label(a, 2.95, 1.25, "one change", ha="right", va="bottom", fontsize=6.6, color=MUTED)
    a.set_yscale("log")
    a.set_ylim(1e-2, 1e4)
    a.set_xlim(1.2, 3.0)
    a.set_xticks([1.2, 1.5, 2, 3], ["1.2", "1.5", "2", "3"])
    a.set_yticks([1e-2, 1, 1e2, 1e4])
    a.minorticks_off()
    a.set_xlabel(r"alternative $\beta'$  (truth $\beta=1.5$)", labelpad=1)
    a.set_ylabel("changes needed", labelpad=1)
    clean(a)

    b = axes(fig, 2.70, .40, 1.62, 1.55)
    n = [r["n"] for r in d["power_curve"]]
    b.plot(n, [r["bound"] for r in d["power_curve"]], color=INK, lw=1.0, label="bound for every test")
    dot(b, n, [r["power"] for r in d["power_curve"]], BLUE, 3.6, label="likelihood ratio, exact")
    b.axhline(d["size"], color=ORANGE, lw=1.2, label="one day: power = size")
    b.legend(loc="center right", bbox_to_anchor=(1.03, .46), handletextpad=.4, labelspacing=.35, borderaxespad=0,
             handlelength=1.1, fontsize=6.6)
    b.set_xlim(0, 30)
    b.set_ylim(0, 1.08)
    b.set_xticks([0, 10, 20, 30])
    b.set_yticks([0, .5, 1])
    b.set_xlabel("day-to-day changes $n$", labelpad=1)
    b.set_ylabel(r"power at size 5%", labelpad=1)
    clean(b)

    c = axes(fig, 4.98, .40, 1.92, 1.55)
    cases = [x for x in two["cases"] if x["days"] == 504]
    pos = np.arange(len(cases))
    for i, case in enumerate(cases):
        c.plot([i - .36, i + .36], [case["beta"]] * 2, color=INK, lw=.8, ls=DASH, zorder=1)
        for off, key, col, m in ((-.22, "modes_known_covariance", BLUES[4], "o"), (0.0, "modes", BLUE, "s"),
                                 (.22, "dispersion", ORANGE, "D")):
            r = case[key]
            mid = r["median"] if key == "dispersion" else r["mean"]
            c.plot([i + off] * 2, [r["low"], r["high"]], color=col, lw=1.2, zorder=2)
            dot(c, i + off, mid, col, 3.8, marker=m, zorder=3)
    c.set_xlim(-.55, len(cases) - .45)
    c.set_ylim(.8, 5.2)
    c.set_xticks(pos, [f"{x['beta']:g}" for x in cases])
    c.set_yticks([1, 2, 3, 4, 5])
    c.set_xlabel(r"true $\beta$", labelpad=1)
    c.set_ylabel(r"estimate of $\beta$, 504 days", labelpad=1)
    for key, col, m, text in (("k", BLUES[4], "o", "modes, covariance known"), ("g", BLUE, "s", "modes, graph only"),
                              ("d", ORANGE, "D", "dispersion only")):
        dot(c, [], [], col, 3.8, marker=m, label=text)
    c.legend(loc="upper left", handletextpad=.1, labelspacing=.2, borderaxespad=0, fontsize=6.6)
    clean(c)
    head(fig, .02, 2.11, "a", "changes needed to separate")
    head(fig, 2.30, 2.11, "b", "one day against many")
    head(fig, 4.56, 2.11, "c", "two routes to $\\beta$")
    save(fig, "days", PAPER)


# ---------------------------------------------------------------- why the dimension reads two
def spectra():
    """Eigenvalues of the true lattices and of the correlation graphs built from 504 simulated days (the model,
    settings and seeds of dimension.py, whose saved numbers are checked here)."""
    saved = load("dimension_estimator.json")["rows"]
    out = {}
    for row, (d, side) in enumerate(dimension.LATTICES):
        lam, graphs = dimension.correlation_graphs(d, side)
        med = np.median([dimension.estimate(e)[0] for e in graphs])
        assert abs(med - saved[row]["from_returns"]["median"]) < 2e-3, (d, med)
        out[d] = (lam[lam > 1e-10], [e[e > 1e-10] for e in graphs])
    return out


def dimension_figure():
    spec = spectra()
    saved = load("dimension_estimator.json")["rows"]
    cols = {1: RUSTS[1], 2: RUSTS[2], 3: RUSTS[4]}
    blues = {1: BLUES[1], 2: BLUES[3], 3: BLUES[4]}
    fig = plt.figure(figsize=(FULL, 2.35))
    a, b, c, d = (axes(fig, x, .40, w, 1.62) for x, w in ((.42, 1.42), (2.24, 1.60), (4.30, 1.24), (5.96, 1.0)))
    for k, (true, graphs) in spec.items():
        for lam, col in ((true, cols[k]), (graphs[0], blues[k])):
            a.step(np.sort(lam), np.arange(1, len(lam) + 1) / len(lam), color=col, lw=1.1, where="post")
            t, s = local_slope(lam)
            b.plot(t, s, color=col, lw=1.1)
    a.set_xlim(0, 2.05)
    a.set_ylim(0, 1.02)
    a.set_xticks([0, 1, 2])
    a.set_yticks([0, .5, 1])
    a.set_xlabel(r"eigenvalue $\lambda$", labelpad=1)
    a.set_ylabel(r"share of eigenvalues below $\lambda$", labelpad=1)
    label(a, 1.30, .30, "true\nlattices", color=RUSTS[3], va="bottom", fontsize=6.8)
    label(a, 1.16, .03, "graphs from\nreturns: near 1", color=BLUES[3], va="bottom", fontsize=6.8)
    clean(a)
    b.set_xscale("log")
    b.set_ylim(0, 3.6)
    b.set_xlim(.4, 4e3)
    b.set_xticks([1, 10, 100, 1000], ["1", "10", "$10^2$", "$10^3$"])
    b.minorticks_off()
    for v in (1, 2, 3):
        b.axhline(v, color=FAINT, lw=.6, ls=DASH, zorder=0)
    b.set_yticks([0, 1, 2, 3])
    b.set_xlabel("heat time $t$", labelpad=1)
    b.axhline(2, color=INK, lw=.8, zorder=1)
    b.set_ylabel(r"$-2\,d\log P/d\log t$", labelpad=1)
    label(b, 120, 1.10, "$d=1$", color=cols[1])
    label(b, 45, 2.12, "$d=2$", color=cols[2])
    label(b, 17, 3.22, "$d=3$", color=cols[3])
    label(b, 2.0, 2.3, "from returns", color=BLUES[3], fontsize=6.8)
    clean(b)

    c.plot([.6, 3.4], [.6, 3.4], color=INK, lw=.7, ls=DASH)
    label(c, 2.72, 2.95, "truth", rotation=38)
    for k, row in enumerate(saved[:3]):
        x, r = row["true_dimension"], row["from_returns"]
        dot(c, x, row["from_true_graph"], cols[x], 4.8)
        c.plot([x, x], [r["min"], r["max"]], color=blues[x], lw=1.0)
        dot(c, x, r["median"], blues[x], 4.8, marker="s")
    for x, row in zip((3.75, 4.25), saved[3:]):
        r = row["from_returns"]
        c.plot([x, x], [r["min"], r["max"]], color=BLUES[3], lw=1.0)
        dot(c, x, r["median"], BLUES[3], 4.8, marker="s")
    c.axvline(3.45, color=GRID, lw=.6)
    c.set_xlim(.6, 4.5)
    c.set_ylim(.6, 3.4)
    c.set_xticks([1, 2, 3, 3.75, 4.25], ["1", "2", "3", "1F", "3F"])
    c.set_yticks([1, 2, 3])
    c.set_xlabel("true dimension  |  factors", labelpad=1)
    c.set_ylabel("estimate of $d_s$", labelpad=1)
    dot(c, [], [], cols[2], 4.8, label="true lattice")
    dot(c, [], [], BLUES[3], 4.8, marker="s", label="from returns")
    c.legend(loc="upper left", handletextpad=.1, labelspacing=.2, borderaxespad=.1, fontsize=6.8)
    clean(c)

    real = pd.read_csv(ROOT / "data/panel_us.csv").dr.dropna()
    d.axvline(2, color=FAINT, lw=.6, ls=DASH, zorder=0)
    d.hist(real, bins=np.arange(.6, 3.401, .02), color=BLUES[3], weights=np.full(len(real), 100 / len(real)))
    d.set_xlim(1, 3)
    d.set_ylim(0, 45)
    d.set_xticks([1, 2, 3])
    d.set_xlabel("estimate of $d_s$", labelpad=1)
    d.set_ylabel("% of windows", labelpad=1)
    label(d, 1.05, 43, f"{len(real)} sector\nwindows,\nmedian {real.median():.2f}", va="top", fontsize=6.6)
    clean(d)
    for x0, letter, title in ((.02, "a", "the eigenvalues bunch"), (1.92, "b", "local slope"), (4.00, "c", "estimates"), (5.66, "d", "U.S. equities")):
        head(fig, x0, 2.14, letter, title)
    save(fig, "estimator", PAPER)


# ---------------------------------------------------------------- the correction
def timing_figure():
    p = pd.read_csv(ROOT / "data/panel_us.csv", parse_dates=["train_end", "target_end"])
    info = p.groupby("fold_id")[["train_end", "target_end"]].first()
    now, first = 40, 30
    today, end = info.train_end[now], info.target_end[now]
    t = load("timing_correction.json")
    fig = plt.figure(figsize=(FULL, 4.25))
    a = axes(fig, .12, 2.55, 5.05, 1.42)
    a.axvspan(today, end, color=BAND_BLUE, lw=0)
    unknown = []
    for f in range(first, now + 1):
        s, e = info.train_end[f], info.target_end[f]
        col = BLUE if f == now else (GREY if e <= today else ORANGE)
        a.plot([s, e], [now - f] * 2, color=col if col != ORANGE else RUSTS[0], lw=4.4, solid_capstyle="butt")
        if col == ORANGE:
            a.plot([today, e], [now - f] * 2, color=ORANGE, lw=4.4, solid_capstyle="butt")
            unknown.append(f)
    assert len(unknown) == 6  # the six sets of targets that the text counts
    a.axvline(today, color=INK, lw=.9)
    a.set_ylim(now - first + .7, -1.7)
    a.set_yticks([])
    a.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator())
    a.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    a.set_xlim(info.train_end[first] - pd.Timedelta(days=30), end + pd.Timedelta(days=25))
    clean(a)
    a.spines["left"].set_visible(False)
    label(a, today - pd.Timedelta(days=12), -1.1, "forecast date", ha="right", va="center")
    mid = today + (end - today) / 2
    a.text(mid, -1.1, "period to be forecast", ha="center", va="center", fontsize=7, color=BLUES[4])
    w, h = fig.get_size_inches()
    for yy, txt, col in ((3.86, "to be forecast", BLUE), (3.62, "used by the old rule,\nnot yet known;\ndark: days that are\nto be forecast", ORANGE),
                         (2.98, "known on the\nforecast date", "#686d73")):
        fig.text(5.36 / w, yy / h, txt, fontsize=7.2, color=col, va="top", linespacing=1.15)

    y = np.arange(len(TARGETS))[::-1].astype(float)
    left = [1.42, 2.82, 4.22]
    for x0, (key, name) in zip(left, SAMPLES):
        ax = axes(fig, x0, .40, 1.27, 1.55)
        ax.axvline(0, color=INK, lw=.8)
        for (tg, _), yy in zip(TARGETS, y):
            old, rec, new = (t[key][k][tg] for k in ("overlapping", "recent", "known"))
            g = new["geometry"]
            ax.fill_between([g["gain_pct"] - 1.96 * g["se_pct"], g["gain_pct"] + 1.96 * g["se_pct"]], yy - .24, yy + .24, color=BAND_BLUE, lw=0)
            dot(ax, old["gain_pct_fold_mean"], yy, ORANGE, 4.0, hollow=True)
            dot(ax, rec["gain_pct_fold_mean"], yy, ORANGE, 2.4)
            dot(ax, new["gain_pct_fold_mean"], yy, BLUE, 4.0)
        ax.set_xlim(-36, 27)
        ax.set_xticks([-30, -15, 0, 15], ["−30", "−15", "0", "15"])
        ax.set_ylim(-.6, len(TARGETS) - .4)
        ax.set_title(name, fontsize=7.4, pad=2)
        ax.set_xlabel("error removed (%)", labelpad=1)
        clean(ax, "x")
        ax.spines["left"].set_visible(False)
        if x0 == left[0]:
            rows(ax, [n for _, n in TARGETS], y)
        else:
            ax.set_yticks([])
    c = axes(fig, 5.80, .40, 1.16, 1.55)
    c.axvline(0, color=INK, lw=.8)
    for (key, _), m, col, off in zip(SAMPLES, ("o", "s", "D"), (BLUES[4], BLUES[2], BLUES[1]), (.2, 0, -.2)):
        dot(c, [t[key]["known"][tg]["full_vs_last_value"]["gain_pct"] for tg, _ in TARGETS], y + off, col, 3.4, marker=m,
            label={"us": "U.S.", "us_new": "other U.S.", "europe": "Europe"}[key])
    c.set_xlim(-100, 50)
    c.set_xticks([-100, -50, 0, 50], ["−100", "−50", "0", "50"])
    c.set_ylim(-.6, len(TARGETS) - .4)
    c.set_yticks([])
    c.set_xlabel("error removed (%)", labelpad=1)
    clean(c, "x")
    c.spines["left"].set_visible(False)
    c.legend(loc="center left", bbox_to_anchor=(-.04, .44), handletextpad=.0, labelspacing=.2, fontsize=6.6, borderaxespad=0)
    for ax in fig.axes[1:]:
        for yy in y:
            ax.axhline(yy, color=GRID, lw=.4, zorder=0)
    head(fig, .02, 4.09, "a", "training targets used for one forecast, 6 September 2018, U.S. sectors")
    head(fig, .02, 2.19, "b", "what the geometry block adds")
    head(fig, 5.62, 2.19, "c", "full model vs last value")
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=4.0, mfc="white", mec=ORANGE, mew=.9),
               plt.Line2D([], [], ls="none", marker="o", ms=2.8, mfc=ORANGE, mec="white", mew=.3),
               plt.Line2D([], [], ls="none", marker="o", ms=4.2, mfc=BLUE, mec="white", mew=.5),
               plt.matplotlib.patches.Patch(color=BAND_BLUE, lw=0)]
    fig.legend(handles, ["old rule", "recent (control)", "known only", "95% interval, known only"], loc="lower left",
               bbox_to_anchor=(2.08 / w, 2.13 / h), ncol=4, columnspacing=.9, handletextpad=.3, borderaxespad=0, fontsize=6.8)
    save(fig, "timing", PAPER)


def tables():
    """The three tables of numbers in the paper."""
    t = load("timing_correction.json")
    num = lambda v: "$" + f"{v:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0") + "$"  # noqa: E731
    out = [r"\begin{tabular}{@{}lrrrcr@{}}\toprule",
           r" & \multicolumn{2}{c}{Not all known} & \multicolumn{2}{c}{Known only} & Against\\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Sample & all & recent & gain & 95\% interval & last value\\\midrule"]
    for target, name in (("next_disp_vol", "Volatility of dispersion"), ("next_disp_mean", "Average dispersion")):
        out.append(r"\multicolumn{6}{@{}l}{\emph{" + name + r"}}\\")
        for key, lab in SAMPLES:
            r = {k: t[key][k][target] for k in ("overlapping", "recent", "known")}
            g = r["known"]["geometry"]
            lo, hi = (g["gain_pct"] + s * 1.96 * g["se_pct"] for s in (-1, 1))
            cells = [num(r[k]["gain_pct_fold_mean"]) for k in r] + [f"${lo:.1f}$ to ${hi:.1f}$", num(r["known"]["full_vs_last_value"]["gain_pct"])]
            out.append(f"{lab} & " + " & ".join(cells) + r"\\")
        out.append(r"\addlinespace")
    write_table("gain", out[:-1] + [r"\bottomrule\end{tabular}"])
    days_table()
    routes_table()


def write_table(name, lines):
    (ROOT / "paper/tables").mkdir(exist_ok=True)
    (ROOT / "paper/tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def days_table():
    def show(v):
        if v >= 1e4:
            e = int(math.floor(math.log10(v)))
            return rf"${v / 10 ** e:.1f}\times10^{{{e}}}$"
        return f"{v:#.3g}".rstrip(".")
    out = [r"\begin{tabular}{@{}ccrr@{}}\toprule",
           r"$\beta_0$ & $\beta_1$ & $K$ per change & changes needed\\\midrule"]
    for row in load("days.json")["pairs"]:
        out.append(f"{row['beta0']:g} & {row['beta1']:g} & {show(row['K01'])} & "
                   f"{max(1, math.ceil(row['changes_needed_at_least']))}" + r"\\")
    write_table("days", out + [r"\bottomrule\end{tabular}"])


def routes_table():
    cases = load("two_routes.json")["cases"]
    out = [r"\begin{tabular}{@{}lccccr@{}}\toprule",
           r" & \multicolumn{2}{c}{Modes: error} & \multicolumn{3}{c}{Dispersion only}\\",
           r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
           r"$\beta$, days & known & graph & estimate (5--95\%) & error & cover\\\midrule"]
    for case in cases:
        k, g, d = case["modes_known_covariance"], case["modes"], case["dispersion"]
        days_text = f"{case['days']:,}".replace(",", "{,}")
        out.append(f"{case['beta']:g}, {days_text} & {k['rmse']:.3f} & {g['rmse']:.3f} & "
                   f"{d['median']:.2f} ({d['low']:.2f}--{d['high']:.2f}) & {d['rmse']:.2f} & "
                   f"{100 * d['interval_coverage']:.0f}\\%" + r"\\")
        if case["days"] == cases[1]["days"]:
            pop = case["population"]["beta"]
            out.append(rf"{case['beta']:g}, $\infty$ & & & {pop:.2f} & {abs(pop - case['beta']):.2f} & \\")
            out.append(r"\addlinespace")
    write_table("routes", out[:-1] + [r"\bottomrule\end{tabular}"])


DRAW = (tables, principle, law_figure, days_figure, dimension_figure, timing_figure)


def main(names=()):
    for draw in DRAW:
        if not names or draw.__name__ in names:
            draw()


if __name__ == "__main__":
    main(sys.argv[1:])
