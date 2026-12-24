# Geometric roughness: what a residual covariance matrix cannot see

Factor models are judged by the covariance of their residuals. That matrix has a blind spot: two systems can
share it exactly and still differ in how rough their cross-sectional dispersion is over time. This project
proves that and gives the law behind it. It also tests whether the idea helps forecast dispersion risk in
equity sectors. It does not.

![Three panels. a: the roughness exponent on a ring settles on the predicted value, for longer as the ring grows. b: four systems with the same covariance matrix have four different exponents. c: the forecasting gain reported earlier, +5.4%, 0.0% and +6.7%, becomes −0.2%, −3.4% and −3.7% after the correction.](figures/summary.png)

**a, b:** the law, computed exactly on rings. **c:** forecast error removed by the geometry features in three
samples, under the old evaluation and after the correction below.

The paper is [paper/main.pdf](paper/main.pdf). It has not been peer reviewed.

> **Correction.** Versions up to 3.1 reported that the geometry features improve forecasts by up to 6.7%. Some
> of the training targets in that test were not yet known on the forecast date. With known targets only, the gain
> is gone, and I withdraw the claim. [CHANGES.md](CHANGES.md) has the details.

## The idea

Model a sector's residual returns as independent mean-reverting modes on a graph. Mode `k` has eigenvalue
`λ_k`, reverts at rate `λ_k^β`, and is driven by noise of size `λ_k^γ`. The covariance depends only on
`2γ − β`, so many pairs `(β, γ)` give the same matrix. The dispersion across stocks then has roughness

```
H = 1 − (d_s + 8γ) / (4β)        when this lies between 0 and 1/2,
```

where `d_s` is the spectral dimension of the graph. `H` separates systems that the covariance matrix cannot.

## What is proved

| | Result |
|---|---|
| Theorem 1 | The law above on large graphs, with its constant. |
| Lemma 2 | On any finite graph the local exponent stays between 0 and 1/2, near 1/2 at short lags and near 0 at long ones. |
| Theorem 2 | A whole curve of systems shares one covariance matrix, and `H` takes every value between 0 and 1/2 on it. |
| Corollary 1 | For a known graph, covariance and roughness together determine `β` and `γ`. |
| Proposition 1 | The usual estimate of `d_s` lies between `2/κ` and `2κ`, where `κ` is the ratio of the largest to the smallest nonzero eigenvalue. When `κ` is near 1 it is near 2. |

## What the data show

Error removed by adding the geometry features to a model that already has volatility, factor, principal-component
and eigenvector features. The target is the volatility of dispersion over the next 252 days.

| Sample | Old rule | Same amount of data, targets not all known | Known targets only | 95% interval |
|---|---|---|---|---|
| U.S. sectors | +5.4% | +5.6% | −0.2% | −8.9% to 8.2% |
| Other U.S. stocks | 0.0% | −0.1% | −3.4% | −8.4% to 3.3% |
| European sectors | +6.7% | +5.9% | −3.7% | −12.8% to 5.1% |

The middle column shows that losing training data is not the reason: both rules that give the gains use targets
that were not yet known. With known targets the full model also does
worse than repeating the last observed value, by 9%, 22% and 40%.

## Limits

- On the dense correlation graphs used here the estimate of the dimension stays near 2, also on simulated lattices
  of dimension 1 and 3. So the law cannot be applied to equity returns this way.
- The mode model itself does not fit returns. Its scaling relations explain about 7% of the variation.
- The intervals do not rule out a gain of several per cent. The stock lists are today's survivors.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                          # under a minute
python plots.py                           # figures and the paper's table
python analysis/timing_correction.py      # the corrected forecasts, under a minute
python analysis/dimension_estimator.py    # why the estimate is always near 2
python analysis/exact_law.py              # the law, computed exactly
python analysis/negative_control.py       # a synthetic check that fails, about 7 minutes
```

To rebuild the second and third samples from prices, run `replication/fetch_replication.py` and
`replication/run_pipeline.py`, or `replication/fetch_europe.py` and `replication/run_europe.py`. Prices come from
Yahoo Finance and are not redistributed. Later downloads can differ from mine.

## Where the numbers come from

| Result | Script | Saved output |
|---|---|---|
| Exact law | `analysis/exact_law.py` | `results/exact_law.csv` |
| Forecasts, old and corrected | `analysis/timing_correction.py` | `results/timing_correction.json` |
| Dimension estimates | `analysis/dimension_estimator.py` | `results/dimension_estimator.json` |
| Synthetic check | `analysis/negative_control.py` | `results/negative_control.json` |
| Size of the consistency statistic | `analysis/calibrate_zcons.py`, `analysis/size_calibration.py` | `results/zcons_calibration.json`, `results/size_calibration.json` |
| Fit of the mode model | `analysis/model_diagnostics.py` | `results/generative_diagnostics.json`, `results/slice_vs_map.json` |

The last line needs the raw returns, so it cannot be repeated from the files here alone.

## What's here

```
paper/        the paper and its LaTeX source
analysis/     one script per analysis
pipeline/     builds the panels from returns, and the synthetic experiments
replication/  downloads and builds the second and third samples
data/         derived sector statistics (no prices), sector lists
results/      saved output
tests/        checks of the law and of the saved results
```

This is research on risk models. It is not a trading strategy or investment advice.

To cite the paper: Singh, T. (2026). *Covariance-Indistinguishable Factor Misspecification and a Roughness-Based Diagnostic*. Preprint.
https://github.com/tanish88f/geometric-roughness

DOIs are reserved for the paper (10.6084/m9.figshare.35468992) and the code (10.6084/m9.figshare.35468995). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
