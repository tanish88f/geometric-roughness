#!/usr/bin/env python3
"""Walk-forward forecast comparison on a panel of sector statistics.

Each row of the panel describes one sector over a 504-day window and carries targets measured over the
following 252 days. Forecast dates are 42 days apart, so the targets of the six most recent earlier rows
end AFTER the current forecast date. By default a model is trained only on rows whose target period has
ended (labels="known"). Versions of this project up to 3.1 trained on every earlier row
(labels="overlapping"), which lets the model see part of the period it is asked to forecast. That option
is kept so that the old numbers can be reproduced.

    python analysis/evaluate_panel.py --panel data/panel_us.csv --outdir results/repro
    python analysis/evaluate_panel.py --panel data/panel_us.csv --outdir results/repro_v3 --labels overlapping

Writes summary.csv (every feature set and target), all_targets_hybrid.csv (full model against the model
without the geometry block) and predictions.csv.
"""

from __future__ import annotations
import argparse, os, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

EPS = 1e-12

# ---- Feature sets (mirror grt_v27 BASE_FEATURES + the Z_cons additions) ------
BASE_FEATURES = {
    "naive_H": ["H_obs"],
    "lowvol": ["train_vol", "train_sharpe", "train_mdd", "beta_mkt"],
    "factor": ["beta_mkt", "avg_corr", "avg_abs_corr", "train_vol", "train_ret", "train_sharpe", "pca_top1_share"],
    "pca": ["pca_top1_share", "pca_top5_share", "eff_rank", "eff_rank_norm", "top_eig_ratio", "avg_corr", "avg_abs_corr"],
    "grt": ["grt_abs_err", "grt_signed_err", "grt_consistency", "dr", "cal_c", "cal_a", "c", "a", "H_pred", "H_obs", "r2", "dr_std", "H_std_ens"],
    "eigen": ["eff_rank_norm", "eff_rank_10pct", "ipr_top10", "entropy_top10", "top_eig_ratio"],
    "operator": ["op_valid_n", "op_ds_mean", "op_ds_std", "op_ds_cv", "op_disagree_reject_040",
                 "ds_C_full", "ds_C_kNN", "ds_RMT_clean", "ds_Diffusion", "ds_PartialCorr", "ds_MST", "ds_Cov_scaled"],
}
TARGETS = ["next_H", "next_vol", "next_disp_mean", "next_disp_vol", "next_mdd", "next_sharpe", "next_ret"]


def build_feature_sets(panel_cols):
    has = set(panel_cols)
    fs = {k: [c for c in v if c in has] for k, v in BASE_FEATURES.items()}
    hybrid = sorted(set(fs["lowvol"] + fs["factor"] + fs["pca"] + fs["grt"] + fs["eigen"] + fs["operator"]))
    fs["hybrid"] = hybrid
    fs["hybrid_no_grt"] = sorted(set(hybrid) - set(fs["grt"]))
    fs["grt_plus_eigen"] = sorted(set(fs["grt"] + fs["eigen"]))
    # studentized-consistency additions (only if present in the panel)
    if "grt_consistency_z" in has:
        fs["grt"] = sorted(set(fs["grt"]) | {"grt_consistency_z"} | ({"sigma_null"} if "sigma_null" in has else set()))
        fs["hybrid"] = sorted(set(fs["hybrid"]) | {"grt_consistency_z"} | ({"sigma_null"} if "sigma_null" in has else set()))
        fs["zcons_only"] = ["grt_consistency_z"]
        fs["lowvol_plus_zcons"] = sorted(set(fs["lowvol"]) | {"grt_consistency_z"})
    if "grt_consistency" in has:
        fs["lowvol_plus_rawcons"] = sorted(set(fs["lowvol"]) | {"grt_consistency"})
    # drop empty sets
    return {k: v for k, v in fs.items() if v}


def make_model(kind: str, alphas):
    if kind == "huber":
        return Pipeline([("scale", StandardScaler()), ("model", HuberRegressor(alpha=0.01, epsilon=1.35, max_iter=500))])
    return Pipeline([("scale", StandardScaler()), ("model", RidgeCV(alphas=np.array(alphas)))])


def _finite_cols(df, cols):
    out, seen = [], set()
    for c in cols:
        if c in seen or c not in df.columns:
            continue
        seen.add(c)
        v = pd.to_numeric(df[c], errors="coerce")
        if isinstance(v, pd.DataFrame):
            continue
        if np.isfinite(v.to_numpy(dtype=float)).sum() >= 10:
            out.append(c)
    return out


def usable_folds(panel, fold, labels="known"):
    """Earlier folds a model may train on at the forecast date of `fold`.

    labels: "known" (target period has ended), "overlapping" (every earlier fold), or "recent" (the most
    recent earlier folds, as many as "known" allows; a control with the same amount of training data).
    """
    info = panel.groupby("fold_id")[["train_end", "target_end"]].first().astype(str)
    earlier = info[info.index < fold]
    known = earlier[earlier["target_end"] <= info.loc[fold, "train_end"]]
    if labels == "known":
        earlier = known
    elif labels == "recent":
        earlier = earlier.sort_index().tail(len(known))
    return set(earlier.index)


def walk_forward(panel, feature_sets, targets, min_train_folds, model_kind, alphas, labels="known"):
    preds = []
    usable = {f: usable_folds(panel, f, labels) for f in panel["fold_id"].unique()}
    folds = sorted(panel["fold_id"].unique())
    for target in targets:
        if target not in panel.columns:
            continue
        for fs_name, feats0 in feature_sets.items():
            feats = _finite_cols(panel, feats0)
            if not feats:
                continue
            for fold in folds:
                if len(usable[fold]) < min_train_folds:
                    continue
                tr_mask = panel["fold_id"].isin(usable[fold])
                te_mask = panel["fold_id"] == fold
                cols = list(dict.fromkeys(feats + [target, "sec", "fold_id", "train_end", "target_end", "next_ret"]))
                cols = [c for c in cols if c in panel.columns]
                tr = panel.loc[tr_mask, list(dict.fromkeys(feats + [target]))].replace([np.inf, -np.inf], np.nan).dropna()
                te = panel.loc[te_mask, cols].replace([np.inf, -np.inf], np.nan).dropna(subset=feats + [target])
                if len(tr) < max(30, len(feats) + 5) or len(te) < 2:
                    continue
                Xtr = tr[feats].to_numpy(dtype=float)
                ytr = tr[target].to_numpy(dtype=float).ravel()
                Xte = te[feats].to_numpy(dtype=float)
                yte = te[target].to_numpy(dtype=float).ravel()      # ravel() => always 1-D (the v27 bug fix)
                try:
                    m = make_model(model_kind, alphas)
                    m.fit(Xtr, ytr)
                    yhat = np.asarray(m.predict(Xte), dtype=float).ravel()
                except Exception:
                    continue
                if yhat.shape[0] != yte.shape[0]:
                    continue
                sec = te["sec"].to_numpy() if "sec" in te else np.arange(len(yte))
                fid = te["fold_id"].to_numpy()
                nret = te["next_ret"].to_numpy(dtype=float) if "next_ret" in te else np.full(len(yte), np.nan)
                tend = te["target_end"].to_numpy() if "target_end" in te else np.full(len(yte), "")
                for j in range(len(yte)):
                    preds.append(dict(fold_id=int(fid[j]), sec=sec[j], target_end=tend[j],
                                      target=target, feature_set=fs_name,
                                      y_true=float(yte[j]), y_pred=float(yhat[j]),
                                      next_ret=float(nret[j])))
    return pd.DataFrame(preds)


def add_rule_baselines(panel, preds, min_train_folds):
    rows = []
    prev_map = {"next_H": "H_obs", "next_vol": "train_vol", "next_disp_mean": "train_disp_mean",
                "next_disp_vol": "train_disp_vol", "next_mdd": "train_mdd", "next_sharpe": "train_sharpe",
                "next_ret": "train_ret"}
    for target in TARGETS:
        if target not in panel.columns:
            continue
        src = prev_map.get(target)
        for _, r in panel.iterrows():
            if r["fold_id"] < min_train_folds:
                continue
            y = r.get(target, np.nan)
            if not np.isfinite(y):
                continue
            yh = r.get(src, np.nan) if src else np.nan
            if np.isfinite(yh):
                rows.append(dict(fold_id=int(r["fold_id"]), sec=r["sec"], target_end=r.get("target_end", ""),
                                 target=target, feature_set="previous_window",
                                 y_true=float(y), y_pred=float(yh), next_ret=float(r.get("next_ret", np.nan))))
    if rows:
        preds = pd.concat([preds, pd.DataFrame(rows)], ignore_index=True)
    return preds


def rank_ic(g):
    if len(g) < 3:
        return np.nan
    try:
        return float(stats.spearmanr(g["y_pred"], g["y_true"], nan_policy="omit").correlation)
    except Exception:
        return np.nan


def evaluate(preds):
    rows = []
    for (target, fs), g in preds.groupby(["target", "feature_set"]):
        g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["y_true", "y_pred"])
        if g.empty:
            continue
        fold_mae = g.assign(ae=np.abs(g.y_true - g.y_pred)).groupby("fold_id")["ae"].mean()
        fold_ic = g.groupby("fold_id").apply(rank_ic, include_groups=False)
        rows.append(dict(target=target, feature_set=fs, n_obs=int(len(g)), n_folds=int(g["fold_id"].nunique()),
                         mae=float(mean_absolute_error(g.y_true, g.y_pred)),
                         rmse=float(math.sqrt(mean_squared_error(g.y_true, g.y_pred))),
                         fold_mae_mean=float(fold_mae.mean()), fold_mae_median=float(fold_mae.median()),
                         rank_ic_mean=float(fold_ic.mean(skipna=True)), rank_ic_median=float(fold_ic.median(skipna=True))))
    out = pd.DataFrame(rows)
    return out.sort_values(["target", "mae", "feature_set"]).reset_index(drop=True) if not out.empty else out


def paired_tests(preds, challenger):
    rows = []
    for target, gt in preds.groupby("target"):
        piv = gt.assign(ae=np.abs(gt.y_true - gt.y_pred)).groupby(["fold_id", "feature_set"])["ae"].mean().unstack()
        if challenger not in piv.columns:
            continue
        for base in piv.columns:
            if base == challenger:
                continue
            x = piv[[challenger, base]].dropna()
            if len(x) < 5:
                continue
            diff = x[challenger] - x[base]
            try:
                t, p_t = stats.ttest_1samp(diff, 0.0, alternative="less")
            except Exception:
                t, p_t = np.nan, np.nan
            try:
                w_p = stats.wilcoxon(diff, alternative="less").pvalue if np.any(np.abs(diff) > EPS) else np.nan
            except Exception:
                w_p = np.nan
            rows.append(dict(target=target, challenger=challenger, baseline=base, n_folds=int(len(x)),
                             challenger_mae=float(x[challenger].mean()), baseline_mae=float(x[base].mean()),
                             mae_improvement=float(x[base].mean() - x[challenger].mean()),
                             pct_improvement=float((x[base].mean() - x[challenger].mean()) / max(abs(x[base].mean()), EPS)),
                             p_t_less=float(p_t) if np.isfinite(p_t) else np.nan,
                             p_wilcoxon_less=float(w_p) if np.isfinite(w_p) else np.nan))
    out = pd.DataFrame(rows)
    return out.sort_values(["target", "p_t_less", "baseline"]).reset_index(drop=True) if not out.empty else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--primary-target", default="next_disp_vol")
    ap.add_argument("--min-train-folds", type=int, default=8)
    ap.add_argument("--model", default="ridge", choices=["ridge", "huber"])
    ap.add_argument("--outdir", default="empirical_results")
    ap.add_argument("--labels", default="known", choices=["known", "overlapping"])
    args = ap.parse_args()
    alphas = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

    os.makedirs(args.outdir, exist_ok=True)
    panel = pd.read_csv(args.panel)
    if "fold_id" not in panel.columns:
        raise SystemExit("panel must contain a 'fold_id' column")
    fsets = build_feature_sets(panel.columns)
    print(f"loaded panel: {len(panel)} rows, {panel['fold_id'].nunique()} folds, "
          f"{panel['sec'].nunique() if 'sec' in panel else '?'} sectors")
    print(f"feature sets: {sorted(fsets)}")

    preds = walk_forward(panel, fsets, TARGETS, args.min_train_folds, args.model, alphas, args.labels)
    preds = add_rule_baselines(panel, preds, args.min_train_folds)
    if preds.empty:
        raise SystemExit("no predictions produced (check min-train-folds vs number of folds)")
    summ = evaluate(preds)
    th = paired_tests(preds, "hybrid")
    tz = paired_tests(preds, "lowvol_plus_zcons") if "lowvol_plus_zcons" in fsets else pd.DataFrame()

    preds.to_csv(f"{args.outdir}/predictions.csv", index=False)
    summ.to_csv(f"{args.outdir}/summary.csv", index=False)
    th.to_csv(f"{args.outdir}/paired_tests_hybrid.csv", index=False)
    if not tz.empty:
        tz.to_csv(f"{args.outdir}/paired_tests_zcons.csv", index=False)

    # cross-target hybrid vs no-GRT
    pv = summ[summ.feature_set.isin(["hybrid", "hybrid_no_grt"])].pivot_table(index="target", columns="feature_set", values="mae")
    if {"hybrid", "hybrid_no_grt"}.issubset(pv.columns):
        pv["pct_gain"] = (pv["hybrid_no_grt"] - pv["hybrid"]) / pv["hybrid_no_grt"] * 100
        pv.to_csv(f"{args.outdir}/all_targets_hybrid.csv")
    # ---- console report ----
    T = args.primary_target
    print("\n" + "=" * 74)
    print(f"PRIMARY TARGET: {T}")
    print("=" * 74)
    s = summ[summ.target == T].sort_values("mae")
    print("\nHorse-race (MAE ascending):")
    print(s[["feature_set", "mae", "fold_mae_mean", "rank_ic_mean", "n_folds"]].to_string(index=False))
    if not th.empty:
        prim = th[(th.target == T) & (th.baseline == "hybrid_no_grt")]
        if not prim.empty:
            r = prim.iloc[0]
            print(f"\nPRIMARY FAIR COMPARISON  hybrid vs hybrid_no_grt:")
            print(f"  MAE {r.challenger_mae:.6f} vs {r.baseline_mae:.6f}  "
                  f"({r.pct_improvement*100:+.1f}%)  n_folds={int(r.n_folds)}  "
                  f"p_t={r.p_t_less:.4f}  p_wilcoxon={r.p_wilcoxon_less:.4f}")
    if not tz.empty:
        z = tz[(tz.target == T) & (tz.baseline.isin(["lowvol", "lowvol_plus_rawcons"]))]
        for _, r in z.iterrows():
            print(f"  Z_cons increment vs {r.baseline:20s} dMAE={r.mae_improvement:+.6f} "
                  f"p_t={r.p_t_less:.4f} p_wilcoxon={r.p_wilcoxon_less:.4f}")
    print(f"\nSaved tables -> {args.outdir}/")


if __name__ == "__main__":
    main()
