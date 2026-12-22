"""Forecast results with and without labels that end after the forecast date.

Targets cover 252 days and forecast dates are 42 days apart. Training on every earlier row therefore
includes six sets of targets that are not yet known when the forecast is made, and that overlap the period
being forecast by up to 210 days. Versions of this project up to 3.1 did this. This script evaluates the
full model, the same model without the geometry block, and the last observed value of the target, under
both rules, on every panel in data/. A third rule, "recent", is a control: it trains on as many dates as
"known" and makes the same forecasts, but on the most recent dates, whose targets are not all known.

Run: python analysis/timing_correction.py            (under a minute)
Writes results/timing_correction.json.
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import evaluate_panel as ev  # noqa: E402

RULES = ("overlapping", "recent", "known")
PANELS = {"us": "panel_us.csv", "us_new": "panel_us_new.csv", "europe": "panel_europe.csv"}
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
FULL, WITHOUT, LAST = "hybrid", "hybrid_no_grt", "previous_window"


def paired(errors, a, b):
    """Mean of b minus a on matched rows, with p-values that allow for shared dates and shared sectors."""
    x = errors[[a, b]].dropna()
    d = (x[b] - x[a]).to_numpy()
    fold, sector = (x.index.get_level_values(i).to_numpy() for i in (0, 1))
    n, c = len(d), d - d.mean()
    meat = lambda g: float((pd.Series(c).groupby(g).sum() ** 2).sum())  # noqa: E731
    by_date = math.sqrt(meat(fold)) / n
    both = (meat(fold) + meat(sector) - float((c**2).sum())) / n**2
    se = math.sqrt(both) if both > 0 else float("nan")
    base = float(x[b].mean())
    return {"rows": n, "gain_pct": 100 * d.mean() / base, "se_pct": 100 * se / base,
            "p_by_date": float(stats.t.sf(d.mean() / by_date, len(set(fold)) - 1)),
            "p_by_date_and_sector": float(stats.norm.sf(d.mean() / se))}


def run(panel, labels):
    sets = {k: v for k, v in ev.build_feature_sets(panel.columns).items() if k in (FULL, WITHOUT)}
    preds = ev.walk_forward(panel, sets, ev.TARGETS, 8, "ridge", ALPHAS, labels)
    preds = preds[["fold_id", "sec", "target", "feature_set", "y_true", "y_pred"]]
    scored = preds[["fold_id", "sec", "target"]].drop_duplicates()
    naive = ev.add_rule_baselines(panel, pd.DataFrame(), 0).merge(scored)
    preds = pd.concat([preds, naive[preds.columns]], ignore_index=True)
    summary = ev.evaluate(preds).set_index(["target", "feature_set"])
    out = {}
    for t in ev.TARGETS:
        g = preds[preds.target == t]
        errors = g.assign(e=(g.y_true - g.y_pred).abs()).pivot(index=["fold_id", "sec"], columns="feature_set", values="e")
        m = summary.loc[t].fold_mae_mean
        out[t] = {"folds": int(summary.loc[(t, FULL)].n_folds),
                  "mae_full": m[FULL], "mae_without_geometry": m[WITHOUT], "mae_last_value": m[LAST],
                  "gain_pct_fold_mean": 100 * (1 - m[FULL] / m[WITHOUT]),
                  "geometry": paired(errors, FULL, WITHOUT), "full_vs_last_value": paired(errors, FULL, LAST)}
    return out


def verdict(results):
    """The rule written down before the replications were first run (version 3.1, section 6)."""
    gain = {t: r["geometry"]["gain_pct"] for t, r in results.items()}
    main_target, second, controls = "next_disp_vol", "next_disp_mean", [t for t in ev.TARGETS if "disp" not in t]
    order = sorted(gain, key=gain.get, reverse=True)
    top_two = set(order[:2]) == {main_target, second}
    if results[main_target]["gain_pct_fold_mean"] < 0 or (not top_two and max(gain[c] for c in controls) >= max(gain[main_target], gain[second])):
        return "refutes"
    supported = results[main_target]["geometry"]["p_by_date_and_sector"] < 0.10 and gain[second] > 0 and top_two
    return "corroborates" if supported else "mixed"


def rounded(o):
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    return o if isinstance(o, (int, str)) else float(f"{o:.6g}")


def one(name, labels):
    return run(pd.read_csv(ROOT / "data" / PANELS[name]), labels)


def main():
    out = {}
    with ProcessPoolExecutor(2) as pool:
        jobs = {(name, lab): pool.submit(one, name, lab) for name in PANELS for lab in RULES}
    for name, file in PANELS.items():
        panel = pd.read_csv(ROOT / "data" / file)
        n = [len(ev.usable_folds(panel, f, "overlapping")) - len(ev.usable_folds(panel, f)) for f in sorted(panel.fold_id.unique())]
        out[name] = {"rows": len(panel), "folds_with_unknown_labels": max(n), **{lab: jobs[name, lab].result() for lab in RULES}}
        out[name]["declared_rule"] = {lab: verdict(out[name][lab]) for lab in RULES}
        for lab in RULES:
            print(f"\n{name}, {lab} labels: {out[name]['declared_rule'][lab]}")
            for t, r in out[name][lab].items():
                g, v = r["geometry"], r["full_vs_last_value"]
                print(f"  {t:15} folds {r['folds']}  geometry {r['gain_pct_fold_mean']:+6.1f}% (rows {g['gain_pct']:+.1f} ± {g['se_pct']:.1f}, "
                      f"p {g['p_by_date_and_sector']:.3f})  full model against last value {v['gain_pct']:+6.1f}% (p {v['p_by_date_and_sector']:.3f})", flush=True)
    (ROOT / "results/timing_correction.json").write_text(json.dumps(rounded(out), indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
