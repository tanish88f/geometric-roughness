# Geometric roughness: what a residual covariance matrix cannot see

Factor models are judged by the covariance of their residuals. That matrix has a blind spot: two systems can
share it exactly and still differ in how rough their cross-sectional dispersion is over time. This project
proves that, gives the law connecting roughness to the shape of the correlation graph, and tests whether the
idea helps forecast dispersion risk in equity sectors.

![Left: the roughness exponent on a ring settles on the predicted value, for longer as the ring grows. Right: change in forecast error from adding the geometry, for seven targets in three samples. The two dispersion targets improve in all three samples.](figures/summary.png)

**Left:** the exponent computed exactly on rings of three sizes. The law holds on a range of time lags that
widens with the size of the graph. **Right:** forecast error removed by adding the geometry features to a
strong baseline. Only the two dispersion targets improve in all three samples.

The paper is [paper/main.pdf](paper/main.pdf). It has not been peer reviewed.

## The idea

Model a sector's residual returns as independent mean-reverting modes on a graph. Mode `k` has eigenvalue
`λ_k`, reverts at rate `λ_k^β`, and is driven by noise that scales as `λ_k^γ`. The covariance depends only on
`2γ − β`, so many pairs `(β, γ)` give the same matrix. The dispersion across stocks then has roughness

```
H = 1 − (d_s + 8γ) / (4β)        when this lies between 0 and 1/2,
```

where `d_s` is the spectral dimension of the graph. `H` separates systems that the covariance matrix cannot.

## What is proved

| | Result |
|---|---|
| Theorem 1 | The residual to use is the one orthogonal in the covariance metric. Least squares is dominated. |
| Theorem 2 | The law above, on an explicit range of lags, and what happens outside it. |
| Theorem 3 | The exponent survives slowly varying corrections to the power law. |
| Theorem 4 | Roughness and covariance together determine `(β, γ, d_s)`. |
| Theorem 5 | No statistic of the contemporaneous covariance can separate the family. Lagged covariances can. |
| Theorem 6 | How much a new predictor adds to a baseline. |

## What the data show

The test adds the geometry features to a model that already has volatility, factor, PCA and eigenvalue
features, then forecasts the next window.

| Sample | Error removed, main target | One-sided p, clustered by date and sector |
|---|---|---|
| U.S. sectors, 2010–2025 | 5.4% | 0.086 |
| U.S. sectors, new stocks | 1.6% | 0.35 |
| European sectors | 6.7% | 0.002 |

The U.S. result alone is weak: p is 0.026 clustering by date only, and 0.139 after correcting for seven
targets. The figure uses errors pooled over rows, so its values differ slightly from this table.

## What does not work

- **The geometric reading of the features is in doubt.** On synthetic rings, where the true dimension never
  changes, the estimated dimension moves against roughness (rank correlation −0.71 with the wrong sign).
  The forecasting gain should not be taken as confirmation of the law.
- The mode model itself is rejected on real returns. Its scaling relations explain about 7% of the variation.
- The test statistic rejects 62% of the time at a nominal 5% level, so it is used only for ranking.
- The stock lists are today's survivors. A test on data free of that bias has not been done.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                                # a few seconds
python plots.py                                 # the figure above
python analysis/exact_law.py                    # the law, computed exactly
python analysis/evaluate_panel.py --panel data/panel_us.csv --outdir results/repro   # about a minute
python analysis/inference_primary.py            # p-values; needs the previous line's output
python analysis/negative_control.py             # the synthetic check that fails, about 7 minutes
```

The replications download prices from Yahoo Finance, which I do not redistribute. Run
`replication/fetch_replication.py` or `replication/fetch_europe.py`, then `run_pipeline.py` or
`run_europe.py`, then `evaluate_replication.py`. Later downloads can differ slightly from mine.

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| Exact law | `analysis/exact_law.py` | `results/exact_law.csv` |
| U.S. forecasts | `analysis/evaluate_panel.py` | `results/repro/` |
| Clustered and bootstrap p-values | `analysis/inference_primary.py` | `results/inference_primary.json` |
| Replications | `replication/evaluate_replication.py` | `results/replication_result*.json` |
| Synthetic check | `analysis/negative_control.py` | `results/negative_control.json` |
| Size of the statistic | `analysis/size_calibration.py` | `results/size_calibration.json` |

`results/generative_diagnostics.json` and `results/slice_vs_map.json` were computed from the raw returns and
cannot be regenerated without them.

## What's here

```
paper/        the paper and its LaTeX source
analysis/     one script per analysis
pipeline/     builds the panel from returns, and the synthetic experiments
replication/  the two out-of-sample tests
data/         derived sector statistics (no prices), sector lists
results/      saved output
tests/        checks of the law and of the saved results
```

This is research on risk models. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *Covariance-Indistinguishable Factor Misspecification and a Roughness-Based Diagnostic*. Preprint.
[doi.org/10.6084/m9.figshare.35468992](https://doi.org/10.6084/m9.figshare.35468992)

To cite this release of the code: [doi.org/10.6084/m9.figshare.35468995](https://doi.org/10.6084/m9.figshare.35468995). See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
