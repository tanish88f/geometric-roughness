"""Draw every figure of the paper, and the README figure. Run: python plots.py

Curves of the law are evaluated from its formulas; points and bars come from the saved results and derived data.
Two figures run small seeded simulations with the repository's own model: the sample paths of blindspot() and the
graph spectra of estimator(). Nothing else is random.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize
from scipy.signal import lfilter

from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DIVERGE, DOT, FAINT, FULL, GREEN, GREY, GRID, INK,
                      LIGHT, MUTED, ORANGE, RUSTS, SEQ_BLUE, clean, dot, label, plt, rows, save)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
from exact_law import CASES, FAMILY, predicted, ring_eigenvalues  # noqa: E402

PAPER = ROOT / "paper" / "figs"
SAMPLES = [("us", "U.S. sectors"), ("us_new", "other U.S. stocks"), ("europe", "European sectors")]
TARGETS = [("next_disp_vol", "volatility of dispersion"), ("next_disp_mean", "average dispersion"),
           ("next_H", "roughness"), ("next_vol", "volatility"), ("next_mdd", "drawdown"),
           ("next_sharpe", "Sharpe ratio"), ("next_ret", "return")]
MEMBERS = BLUES[1:]                 # the four members of the family, beta light to dark
S_FAMILY = -0.8                     # their common value of 2 gamma - beta
minus = lambda s: s.replace("-", "−")  # noqa: E731


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def law(panel_name):
    with open(ROOT / "results/exact_law.csv", encoding="utf-8") as f:
        d = pd.DataFrame([r for r in csv.DictReader(f) if r["panel"] == panel_name]).drop(columns="panel").astype(float)
    return {k: (g.tau.to_numpy(), g.local_H.to_numpy()) for k, g in d.groupby(["n", "beta", "gamma"], sort=False)}


def axes(fig, left, bottom, width, height, **kw):
    """Axes placed in inches, so that panels share edges exactly."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h], **kw)


def head(fig, x, y, letter, title):
    """'(a)  title' at a position in inches."""
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, f"({letter})  {title}", fontsize=8, va="baseline", ha="left")


def law_axes(ax, top=0.56, ylabel=True):
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1e9)
    ax.set_ylim(0, top)
    ax.set_xticks([1e-3, 1, 1e3, 1e6, 1e9])
    ax.set_yticks([0, .1, .2, .3, .4, .5])
    ax.minorticks_off()
    ax.set_xlabel("time lag $\\tau$")
    if ylabel:
        ax.set_ylabel("local exponent $H(\\tau)$")
    clean(ax)


# ---------------------------------------------------------------- the blind spot as a picture
N, STEP, LENGTH = 256, 0.5, 2 ** 19


def ring_modes():
    """All N - 1 nonzero modes of the ring: frequency, phase (cosine or sine) and eigenvalue."""
    k = np.r_[np.arange(1, N // 2 + 1), np.arange(1, N // 2)]
    sine = np.r_[np.zeros(N // 2, bool), np.ones(N // 2 - 1, bool)]
    return k, sine, 1.0 - np.cos(2 * np.pi * k / N)


def simulate(beta, keep=()):
    """Exact simulation of the model on the ring with sigma = 1. Every beta uses the same random numbers, so all
    systems start from the same snapshot and differ only in how fast each mode forgets."""
    k, sine, lam = ring_modes()
    var = 0.5 * lam ** S_FAMILY
    d, kept = np.zeros(LENGTH), {}
    for m in range(len(lam)):
        xi = np.random.default_rng([2026, m]).standard_normal(LENGTH)
        phi = np.exp(-lam[m] ** beta * STEP)
        xi[1:] *= np.sqrt(-np.expm1(-2 * lam[m] ** beta * STEP))
        y = np.sqrt(var[m]) * lfilter([1.0], [1.0, -phi], xi)
        d += y * y
        if not sine[m] and k[m] in keep:
            kept[k[m]] = y[:1601].copy()
    return d / N, kept


def increments(d, lags):
    return np.array([np.mean((d[n:] - d[:-n]) ** 2) for n in lags])


def draw_ring(ax, k, color):
    """A mode of the ring: the eigenvector drawn as a radial displacement of the nodes."""
    a = np.linspace(0, 2 * np.pi, 721)
    ax.plot(np.cos(a), np.sin(a), color=FAINT, lw=.6)
    r = 1 + .27 * np.cos(k * a)
    ax.plot(r * np.cos(a), r * np.sin(a), color=color, lw=.9)
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")


def blindspot():
    betas = [b for b, _ in FAMILY]
    slow, fast = 4, 24
    runs = {b: simulate(b, (slow, fast)) for b in betas}
    fig = plt.figure(figsize=(FULL, 4.55))
    t = np.arange(801) * STEP
    ends = (betas[0], betas[-1])
    colors = (MEMBERS[0], MEMBERS[-1])

    # (a) modes on the graph and what each does in time
    head(fig, .02, 4.38, "a", "modes of a ring of 256 stocks")
    for row, (k, name, y0) in enumerate(((slow, "slow", 3.36), (fast, "fast", 2.56))):
        lam = 1 - np.cos(2 * np.pi * k / N)
        draw_ring(axes(fig, .02, y0 + .02, .64, .64), k, INK)
        w, h = fig.get_size_inches()
        fig.text(.34 / w, (y0 + .34) / h, f"{name}\nmode", ha="center", va="center", fontsize=6.6, linespacing=1.0)
        ax = axes(fig, 1.04, y0, 2.66, .66)
        for b, c, lw in zip(ends, colors, (.8, 1.25)):
            ax.plot(t, runs[b][1][k][:801] / np.sqrt(.5 * lam ** S_FAMILY), color=c, lw=lw)
        ax.axhline(0, color=FAINT, lw=.5, zorder=0)
        ax.set_xlim(0, 400)
        ax.set_ylim(-3.4, 3.4)
        ax.set_yticks([-2, 0, 2])
        clean(ax)
        times = [lam ** -b for b in ends]
        txt = [f"{v:.0f}" if v < 1e4 else rf"${v / 10 ** int(np.log10(v)):.0f}\times10^{{{int(np.log10(v))}}}$" for v in times]
        ax.set_title(rf"frequency {k}, forgetting time $\lambda^{{-\beta}}$:", loc="left", fontsize=6.8, pad=2.5)
        ax.text(.555, 1.035, txt[0], transform=ax.transAxes, color=colors[0], fontsize=6.8, va="bottom")
        ax.text(.66, 1.035, "against", transform=ax.transAxes, fontsize=6.8, va="bottom")
        ax.text(.775, 1.035, txt[1], transform=ax.transAxes, color=BLUES[4], fontsize=6.8, va="bottom")
        if row == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time", labelpad=1)

    w, h = fig.get_size_inches()
    fig.text(.77 / w, 3.29 / h, r"mode amplitude $Y(t)/\sqrt{v}$", rotation=90, ha="center", va="center", fontsize=7.2)

    # (b) the one covariance matrix
    head(fig, 4.22, 4.38, "b", "one covariance matrix")
    lam = ring_eigenvalues(N)
    kk = np.arange(1, N // 2 + 1)
    weight = np.where(kk < N // 2, 2.0, 1.0) * .5 * lam ** S_FAMILY / N
    profile = (weight[:, None] * np.cos(2 * np.pi * np.outer(kk, np.arange(N)) / N)).sum(0)
    cov = profile[(np.arange(N)[:, None] - np.arange(N)[None]) % N]
    ax = axes(fig, 4.50, 2.56, 1.50, 1.50)
    top = np.abs(cov).max()
    im = ax.imshow(cov, cmap=DIVERGE, vmin=-top, vmax=top, interpolation="antialiased")
    ax.set_xticks([0, 128, 255], ["1", "128", "256"])
    ax.set_yticks([0, 128, 255], ["1", "128", "256"])
    ax.set_xlabel("stock $j$", labelpad=1)
    ax.set_ylabel("stock $i$", labelpad=0)
    cax = axes(fig, 6.07, 2.56, .07, 1.50)
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([-4, -2, 0, 2, 4])
    cb.outline.set_linewidth(.4)
    w, h = fig.get_size_inches()
    for i, b in enumerate(betas):
        fig.text(6.40 / w, (3.62 - .17 * i) / h, rf"$\beta$ = {b:g}", color=MEMBERS[i], fontsize=7.2)
    fig.text(6.40 / w, 3.80 / h, "equal for", fontsize=7.2)

    # (c) paths of the dispersion, each on its own scale
    head(fig, .02, 2.02, "c", "dispersion $D(t)$, simulated from one start")
    t2 = np.arange(401) * STEP
    for b, c, y0 in zip(ends, colors, (1.17, .39)):
        ax = axes(fig, .46, y0, 2.78, .66)
        d = runs[b][0][:401]
        ax.plot(t2, d, color=c, lw=.75)
        ax.set_xlim(0, 200)
        span = d.max() - d.min()
        ax.set_ylim(d.min() - .06 * span, d.max() + .38 * span)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
        clean(ax)
        ax.set_ylabel("$D(t)$", labelpad=1)
        label(ax, 198, d.max() + .36 * span, rf"$\beta$ = {b:g},  $H$ = {predicted(b, (b + S_FAMILY) / 2):.2f}", color=c, ha="right", va="top")
        if y0 > 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("time  (each path on its own vertical scale)", labelpad=1)

    # (d) increments: the law (lines) and the simulated paths (points)
    head(fig, 3.62, 2.02, "d", "what separates them: increments of $D$")
    ax = axes(fig, 4.05, .39, 2.42, 1.48)
    lags = np.unique(np.round(np.logspace(0, np.log10(4000), 13)).astype(int))
    tau = np.logspace(np.log10(.5), np.log10(2000), 80)
    k, _, lm = ring_modes()
    v2 = (.5 * lm ** S_FAMILY) ** 2
    for i, (b, c) in enumerate(zip(betas, MEMBERS)):
        exact = 4 / N ** 2 * np.array([np.sum(v2 * -np.expm1(-2 * lm ** b * x)) for x in tau])
        ax.plot(tau, exact, color=c, lw=1.1)
        dot(ax, lags * STEP, increments(runs[b][0], lags), c, 3.6)
        h = predicted(b, (b + S_FAMILY) / 2)
        label(ax, 2600, exact[-1], f"{h:.2f}", color=c, va="center", ha="left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(.4, 2200)
    ax.set_xlabel("time lag $\\tau$", labelpad=1)
    ax.set_ylabel(r"$\mathrm{Var}\,[D(t+\tau)-D(t)]$", labelpad=1)
    clean(ax)
    ax.text(1.035, 1.07, "$H$", transform=ax.transAxes, fontsize=7.5, va="center")
    ax.plot([], [], color=MUTED, lw=1.1, label="law, exact sum")
    dot(ax, [], [], MUTED, 3.6, label="simulated path")
    ax.legend(loc="lower right", handletextpad=.3, labelspacing=.2)
    save(fig, "blindspot", PAPER)


# ---------------------------------------------------------------- main results
def summary():
    t = load("timing_correction.json")
    fig = plt.figure(figsize=(FULL, 2.3))
    a, b, c = axes(fig, .42, .40, 1.93, 1.62), axes(fig, 2.72, .40, 1.72, 1.62), axes(fig, 5.62, .40, 1.34, 1.62)

    lam2 = lambda n: 1 - np.cos(2 * np.pi / n)  # noqa: E731
    for (x, h), col in zip(law("size").values(), (BLUES[1], BLUES[2], BLUES[4])):
        a.plot(x, h, color=col)
    label(a, 4e4, .045, "$N=10^2$", color=BLUES[1])
    label(a, 6e7, .262, "$10^4$", color=BLUES[2])
    label(a, 1.2e8, .418, "$10^6$", color=BLUES[4])
    forget = lam2(100) ** -1.4
    a.axvline(forget, color=BLUES[1], lw=.7, ls=DOT)
    label(a, forget * 1.6, .19, r"$\lambda_2^{-\beta}$: ring of" "\n" "100 forgets", color=BLUES[2], fontsize=6.6, va="center")
    a.axhline(predicted(1.4, 0.3), color=INK, lw=.7, ls=DASH)
    label(a, 1.4e-3, predicted(1.4, 0.3) - .012, f"law: {predicted(1.4, .3):.3f}", va="top")
    law_axes(a)

    for ((_, beta, g), (x, h)), col in zip(law("family").items(), MEMBERS):
        p = predicted(beta, g)
        b.plot(x, h, color=col)
        b.plot([10, 1e9], [p, p], color=INK, lw=.6, ls=DASH, zorder=3)
        label(b, 2.5e7 if beta > 1.3 else 3e3, p + (.012 if beta > 1.3 else .018), rf"$\beta$ = {beta:g}: {p:.2f}", color=col, ha="center", va="bottom")
    law_axes(b, ylabel=False)

    y = np.array([2, 1, 0])
    c.axvline(0, color=INK, lw=.8, zorder=1)
    for (key, name), yy in zip(SAMPLES, y):
        old, new = (t[key][k]["next_disp_vol"] for k in ("overlapping", "known"))
        o, n, g = old["gain_pct_fold_mean"], new["gain_pct_fold_mean"], new["geometry"]
        lo, hi = g["gain_pct"] - 1.96 * g["se_pct"], g["gain_pct"] + 1.96 * g["se_pct"]
        c.fill_between([lo, hi], yy - .30, yy - .04, color=BAND_BLUE, lw=0)
        dot(c, o, yy + .17, ORANGE, 4.6, hollow=True)
        dot(c, n, yy - .17, BLUE, 4.6)
        if round(o, 1) - round(n, 1) > 1:
            c.annotate("", (n + .9, yy - .09), (o - .5, yy + .14), arrowprops=dict(arrowstyle="-|>", color=FAINT, lw=.7, mutation_scale=6, shrinkA=0, shrinkB=0))
        c.text(o + 1.3, yy + .17, minus(f"{round(o, 1) + 0:+.1f}" if round(o, 1) else "0.0"), va="center", fontsize=6.8, color=ORANGE)
        label(c, n - 1.3, yy - .17, minus(f"{n:+.1f}"), ha="right", va="center", fontsize=6.8, color=BLUE, zorder=4)
    rows(c, ["U.S.\nsectors", "other U.S.\nstocks", "European\nsectors"], y)
    c.set_ylim(-.72, 2.55)
    c.set_xlim(-14, 12)
    c.set_xticks([-10, 0, 10], ["−10", "0", "10"])
    clean(c)
    c.spines["left"].set_visible(False)
    c.set_xlabel("forecast error removed (%)")
    dot(c, [], [], ORANGE, 4.6, hollow=True, label="old rule")
    dot(c, [], [], BLUE, 4.6, label="corrected")
    c.legend(loc="lower center", bbox_to_anchor=(.42, .975), ncol=2, columnspacing=.9, handletextpad=.1, borderaxespad=0)
    head(fig, .02, 2.17, "a", "the law on rings of three sizes")
    head(fig, 2.50, 2.17, "b", "four systems, one covariance")
    head(fig, 4.78, 2.17, "c", "and in equity data")
    save(fig, "summary", PAPER, ROOT / "figures/summary.png")


# ---------------------------------------------------------------- map of the law and its window
def window():
    fig = plt.figure(figsize=(FULL, 2.62))
    a = axes(fig, .46, .40, 2.42, 1.93)
    beta, gam = np.linspace(.6, 3.2, 521), np.linspace(0, 1.3, 521)
    bb, gg = np.meshgrid(beta, gam)
    theta = 1 - (1 + 8 * gg) / (4 * bb)
    im = a.pcolormesh(beta, gam, np.clip(theta, 0, .5), cmap=SEQ_BLUE, vmin=0, vmax=.62, shading="auto", rasterized=True)
    a.contourf(beta, gam, theta, levels=[.5, 99], colors=[BAND_ORANGE])
    a.contourf(beta, gam, theta, levels=[-99, 0], colors=["#f2f2f2"])
    cs = a.contour(beta, gam, theta, levels=[.1, .2, .3, .4], colors="white", linewidths=.7)
    a.contour(beta, gam, theta, levels=[0, .5], colors=INK, linewidths=.8)
    a.clabel(cs, fmt="%.1f", fontsize=6.4, manual=[(2.75, (4 * 2.75 * (1 - v) - 1) / 8) for v in (.1, .2, .3, .4)])
    a.plot(beta, (beta + S_FAMILY) / 2, color=INK, lw=1.0, ls=DASH)
    label(a, 2.13, (2.13 - .8) / 2 + .085, r"$2\gamma-\beta=-0.8$", rotation=31, rotation_mode="anchor", ha="center")
    syn = pd.read_csv(ROOT / "data/synthetic_validation.csv")
    a.plot(syn.beta, syn.gamma, ".", color=INK, ms=2.0, mew=0)
    for (b, g), col in zip(FAMILY, MEMBERS):
        dot(a, b, g, col, 5.6, zorder=5)
    for (b, g, _), m, col in zip(CASES, ("s", "^", "v"), (BLUE, ORANGE, GREEN)):
        dot(a, b, g, col, 5.4, marker=m, zorder=6)
    label(a, .66, 1.20, "$H=0$")
    label(a, .66, 1.11, "no plateau", fontsize=6.6, color=MUTED)
    label(a, 2.75, .14, r"$H=\frac{1}{2}$", ha="center")
    a.set_xlim(.6, 3.2)
    a.set_ylim(0, 1.3)
    a.set_xticks([1, 2, 3])
    a.set_yticks([0, .5, 1])
    a.set_xlabel(r"memory exponent $\beta$", labelpad=1)
    a.set_ylabel(r"noise exponent $\gamma$", labelpad=2)

    b = axes(fig, 3.30, .40, 1.42, 1.93)
    x = np.linspace(.6, 3.2, 400)
    b.plot(x, np.minimum(-(1 + 4 * S_FAMILY) / (4 * x), .5), color=INK, lw=1.0, ls=DASH)
    lag = 1e3
    for ((_, beta_i, _), (tau, h)), col in zip(law("family").items(), MEMBERS):
        v = h[np.argmin(np.abs(tau - lag))]
        b.plot([.6, beta_i, beta_i], [v, v, 0], color=col, lw=.6, ls=DOT)
        dot(b, beta_i, v, col, 5.6, zorder=5)
    label(b, 1.9, .37, r"$H=\dfrac{2.2}{4\beta}$", fontsize=7.6)
    b.set_xlim(.6, 3.2)
    b.set_ylim(0, .56)
    b.set_xticks([1.2, 1.5, 2, 3], ["1.2", "1.5", "2", "3"])
    b.set_yticks([0, .1, .2, .3, .4, .5])
    b.set_xlabel(r"$\beta$ along $2\gamma-\beta=-0.8$", labelpad=1)
    b.set_ylabel("roughness exponent $H$", labelpad=1)
    clean(b)

    c = axes(fig, 5.16, .40, 1.80, 1.93)
    for (t, h), col in zip(law("window").values(), (BLUE, ORANGE, GREEN)):
        c.plot(t, h, color=col)
    for (t, h), x0, m, col in zip(law("window").values(), (3e5, 3e5, 3e1), ("s", "^", "v"), (BLUE, ORANGE, GREEN)):
        dot(c, x0, h[np.argmin(np.abs(t - x0))], col, 5.4, marker=m, zorder=5)
    label(c, 2e1, .268, r"$\theta=0.25$: a plateau", color=BLUE)
    label(c, 2e1, .522, r"$\theta=0.55$: stays at $\frac{1}{2}$", color=ORANGE)
    label(c, 2e1, .045, r"$\theta=-0.15$: falls to 0", color=GREEN)
    law_axes(c, .58)
    head(fig, .02, 2.47, "a", "the law over the two exponents")
    head(fig, 3.02, 2.47, "b", "one covariance, every $H$")
    head(fig, 4.84, 2.47, "c", r"inside and outside, $\beta=1$")
    save(fig, "window", PAPER)


def family():
    fig = plt.figure(figsize=(FULL, 2.1))
    a, b, c, d = (axes(fig, x, .40, 1.22, 1.45) for x in (.44, 2.10, 3.82, 5.45))
    lam = ring_eigenvalues(256)
    k = np.arange(1, len(lam) + 1)
    for (beta, gamma), col, w in zip(FAMILY, MEMBERS, (5.0, 3.6, 2.2, .9)):
        v = lam ** (2 * gamma - beta)
        a.loglog(k, v / v.max(), color=col, lw=w)
        b.loglog(k, lam ** -beta, color=col)
    for i, (beta, _) in enumerate(FAMILY):
        a.text(1.15, 10 ** (-2.45 + .24 * (3 - i)), rf"$\beta$ = {beta:g}", color=MEMBERS[i], fontsize=7.2)
    for beta, x, y, va in ((3, 1.9, 4e8, "bottom"), (1.2, 1.15, 12, "top")):
        label(b, x, y, rf"$\beta$ = {beta:g}", color=MEMBERS[-1] if beta == 3 else MEMBERS[0], va=va)
    a.set_ylabel("variance $v_k/v_1$", labelpad=1)
    b.set_ylabel(r"forgetting time $\lambda_k^{-\beta}$", labelpad=1)
    for ax in (a, b):
        ax.set_xlabel("mode $k$, slowest first", labelpad=1)
        ax.minorticks_off()
        ax.set_xlim(.9, 150)
        clean(ax)
    s = pd.read_csv(ROOT / "data/synthetic_validation.csv")
    cmap = ListedColormap([SEQ_BLUE(x) for x in np.linspace(.30, 1.0, 256)])
    norm = Normalize(0, .5)
    slope, icpt = np.polyfit(s.H_true, s.H_meas, 1)
    c.plot([0, .5], [0, .5], color=INK, lw=.7, ls=DASH)
    x = np.array([s.H_true.min(), s.H_true.max()])
    c.plot(x, icpt + slope * x, color=ORANGE, lw=1.1)
    label(c, .30, .13, f"slope {slope:.2f}", color=ORANGE)
    label(c, .06, .415, "equality", rotation=42)
    for ax, xv, yv in ((c, s.H_true, s.H_meas), (d, s.beta, s.beta_rec)):
        ax.scatter(xv, yv, c=s.H_true, cmap=cmap, norm=norm, s=13, edgecolors=INK, linewidths=.35, zorder=3)
        clean(ax)
    c.set_xlim(0, .5)
    c.set_ylim(0, .5)
    c.set_xticks([0, .25, .5], ["0", ".25", ".5"])
    c.set_yticks([0, .25, .5], ["0", ".25", ".5"])
    c.set_xlabel("true $H$", labelpad=1)
    c.set_ylabel("measured $H$", labelpad=1)
    d.plot([.8, 1.65], [.8, 1.65], color=INK, lw=.7, ls=DASH)
    d.set_xlim(.8, 1.55)
    d.set_ylim(.35, 1.68)
    d.set_xlabel(r"true $\beta$", labelpad=1)
    d.set_ylabel(r"recovered $\beta$", labelpad=1)
    cax = axes(fig, 6.74, .40, .06, .72)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_ticks([0, .25, .5], labels=["0", ".25", ".5"])
    cb.outline.set_linewidth(.4)
    cax.tick_params(labelsize=6.4, pad=1)
    w, h = fig.get_size_inches()
    fig.text(6.77 / w, 1.16 / h, "true $H$", fontsize=6.6, ha="center", va="bottom")
    for x0, letter, title in ((.02, "a", "same covariance"), (1.68, "b", "different memory"), (3.40, "c", "measured roughness"), (5.05, "d", r"recovered $\beta$")):
        head(fig, x0, 1.96, letter, title)
    save(fig, "family", PAPER)


# ---------------------------------------------------------------- why the dimension reads two
def spectra():
    """Eigenvalues of the true lattices and of the correlation graphs built from 504 simulated days: the same model,
    settings and seeds as analysis/dimension_estimator.py, whose saved numbers are checked here."""
    import dimension_estimator as de
    saved = load("dimension_estimator.json")["rows"]
    out = {}
    for row, (d, side) in enumerate(((1, 216), (2, 15), (3, 6))):
        lam, vec = de.lattice(d, side)
        gamma = (4 * de.BETA * (1 - de.H) - d) / 8
        graphs = []
        for s in range(de.SEEDS):
            rng = np.random.default_rng([11, d, s])
            _, y = de.g.simulate_modal_field(lam, de.BETA, gamma, 1.0, de.DAYS, 1.0, rng, 500, return_modes_only=False)
            graphs.append(np.sort(de.g.normalized_laplacian_eigs_from_corr(de.g.lw_corr_from_returns(y @ vec[:, 1:].T))))
        med = np.median([de.estimate(e)[0] for e in graphs])
        assert abs(med - saved[row]["from_returns"]["median"]) < 2e-3, (d, med)
        out[d] = (lam[lam > 1e-10], [e[e > 1e-10] for e in graphs])
    return out


def local_slope(lam, points=200):
    """-2 dlog P / dlog t of the heat trace of Proposition 1, over its range of t (weights one half at both ends)."""
    lam = np.sort(lam)
    t = np.logspace(np.log10(1 / lam[-1]), np.log10(1 / lam[0]), points)
    e = np.exp(-np.outer(t, lam))
    w = lambda m: m.sum(1) - .5 * (m[:, 0] + m[:, -1])  # noqa: E731
    return t, 2 * t * w(e * lam) / w(e)


def estimator():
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

    real = pd.read_csv(ROOT / "data/panel_us.csv").ds_C_full.dropna()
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


# ---------------------------------------------------------------- calibration of the old statistic
def calibration():
    d = pd.read_csv(ROOT / "results/zcons_calibration_table.csv")
    y = np.array([8.4, 7.4, 6.4, 5.4, 3.9, 2.9, 1.9, .9])
    fig = plt.figure(figsize=(COL, 2.45))
    a, b = axes(fig, .98, .38, 1.28, 1.72), axes(fig, 2.40, .38, .87, 1.72)
    a.axvspan(-1.96, 1.96, color=LIGHT, lw=0)
    a.axvline(0, color=INK, lw=.6)
    for r, yy in zip(d.itertuples(), y):
        q = d.iloc[r.Index]
        a.plot([q["p2.5"], q["p97.5"]], [yy, yy], color=RUSTS[1], lw=.8)
        a.plot([q["p25"], q["p75"]], [yy, yy], color=RUSTS[2], lw=4.2, solid_capstyle="butt")
        dot(a, q["p50"], yy, "white", 2.6)
    a.set_xlim(-6.8, 7.2)
    a.set_xticks([-6, -3, 0, 3, 6], ["−6", "−3", "0", "3", "6"])
    a.set_xlabel("statistic when model is true", labelpad=1)
    rows(a, [f"{'ring' if g == 'ring' else 'torus'}, {n}, $H$ = {h:.2f}" for g, n, h in zip(d.graph, d.N, d.H_true)], y)
    b.axvline(5, color=INK, lw=.8, ls=DASH)
    b.hlines(y, 100 * d.calibrated_size, 100 * d.raw_gaussian_size, color=LIGHT, lw=2.4)
    dot(b, 100 * d.raw_gaussian_size, y, ORANGE, 4.4, hollow=True, label="normal")
    dot(b, 100 * d.calibrated_size, y, BLUE, 4.4, label="simulated")
    b.set_yticks([])
    b.set_xlim(-3, 100)
    b.set_xticks([5, 50, 100], ["5", "50", "100"])
    b.set_xlabel("rejections (%)", labelpad=1)
    b.legend(loc="lower center", bbox_to_anchor=(.45, .98), ncol=1, handletextpad=.1, labelspacing=.15, borderaxespad=0, fontsize=6.6)
    for ax in (a, b):
        ax.set_ylim(.35, 8.95)
        clean(ax)
        ax.spines["left"].set_visible(False)
    head(fig, .02, 2.31, "a", "not centred at zero")
    head(fig, 2.34, 2.31, "b", "nominal 5%")
    w, h = fig.get_size_inches()
    fig.text(1.62 / w, 2.13 / h, "band: normal 95%", fontsize=6.4, color=MUTED, ha="center")
    save(fig, "calibration", PAPER)


# ---------------------------------------------------------------- the correction
def timing():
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
        for key, lab in SAMPLES:
            r = {k: t[key][k][target] for k in ("overlapping", "recent", "known")}
            g = r["known"]["geometry"]
            lo, hi = (g["gain_pct"] + s * 1.96 * g["se_pct"] for s in (-1, 1))
            cells = [num(r[k]["gain_pct_fold_mean"]) for k in r] + [f"${lo:.1f}$ to ${hi:.1f}$", num(r["known"]["full_vs_last_value"]["gain_pct"])]
            out.append(f"{lab} & " + " & ".join(cells) + r"\\")
        out.append(r"\addlinespace")
    (ROOT / "paper/tables").mkdir(exist_ok=True)
    (ROOT / "paper/tables/gain.tex").write_text("\n".join(out[:-1] + [r"\bottomrule\end{tabular}"]) + "\n", encoding="utf-8", newline="\n")


DRAW = (table, blindspot, summary, window, family, estimator, calibration, timing)

if __name__ == "__main__":
    for draw in DRAW:
        if len(sys.argv) < 2 or draw.__name__ in sys.argv[1:]:
            draw()
    print("wrote", ", ".join(sorted(f.name for f in PAPER.glob("*.pdf"))))
