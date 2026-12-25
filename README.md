# Geometric roughness: one covariance, many dynamics

Factor models are checked through the covariance of their residuals. Let the residuals move as mean-reverting modes
on a graph of stocks. Then a whole family of systems, one for each memory exponent `β`, has exactly the same
covariance matrix. On any single day they look the same: no test of one day has power above its size. Consecutive
days tell them apart, and the paper computes how fast. When the mode variances fall fast enough with the eigenvalue,
the roughness of the dispersion across stocks also tells members apart, but much less precisely.

![The same covariance matrix (left). Two systems started from the same day and driven by the same random numbers (middle). The memory of one mode and the variance of dispersion increments for four members (right).](figures/one_covariance.png)

The paper is [paper/main.pdf](paper/main.pdf) (version 5.0). It has not been peer reviewed.

> **Correction.** Versions up to 3.1 reported that features built from the roughness law improve forecasts of
> dispersion risk by up to 6.7%. Some of the training targets in that test were not yet known on the forecast date.
> With known targets only, the gain is gone, and the claim is withdrawn. [CHANGES.md](CHANGES.md) has the details.

## Results

| | Result |
|---|---|
| Theorem 1 | Every member of the family gives one day the same distribution, also with jump noise that runs on the clock of each mode; two consecutive days differ. |
| Theorem 2 | With Gaussian noise the Kullback–Leibler divergence grows by the same amount `K` with every day-to-day change, in closed form, and sampling faster raises `K` only up to a ceiling. On a ring of 256 stocks, telling `β = 1.5` from `1.55` with 95% power at 5% size takes at least 6 changes at any spacing (with daily data the likelihood-ratio test needs 12). |
| Theorem 3, Corollary 1 | On large graphs the roughness of dispersion is `H = min{1/2, max{0, 1 − (d_s + 8γ)/(4β)}}`, with `d_s` the spectral dimension. Along the family it takes every value in `(0, 1/2)` once when `d_s + 4s < 0`, where `s = 2γ − β`. |
| Lemma 2 | On a finite graph the local exponent lies between the values given by the fastest and the slowest mode, with equality when all nonzero eigenvalues are equal. |
| Proposition 1 | The heat-trace slope used to estimate `d_s` lies in `[2/κ, 2κ]` (`κ` = largest over smallest nonzero eigenvalue) and passes through 2 on every graph. |

With 504 simulated days the root-mean-square error of `β` is 0.27 to 0.83 from dispersion alone, against 0.013 to
0.033 from the modes of a known graph.

## What the equity data show

Error removed by adding the dimension and roughness features to a model that already has volatility, factor, principal-component
and eigenvector features. Target: the volatility of dispersion over the next 252 days.

| Sample | Old rule | Same amount of data, targets not all known | Known targets only | 95% interval |
|---|---|---|---|---|
| U.S. sectors | +5.4% | +5.6% | −0.2% | −8.9% to 8.2% |
| Other U.S. stocks | 0.0% | −0.1% | −3.4% | −8.4% to 3.3% |
| European sectors | +6.7% | +5.9% | −3.7% | −12.8% to 5.1% |

Losing training data is not the reason: both rules that give the gains use targets that were not yet known. With known
targets the full model also does worse than repeating the last observed value, by 9%, 21% and 40%.

## Limits

- The estimate of the dimension stays near 2 on the correlation graphs built here, including those of simulated
  lattices of dimension 1 and 3, so the law cannot be applied to equity returns this way.
- The mode model does not fit returns: its scaling relations explain 6% to 7% of the variation.
- The forecast intervals do not rule out a gain of several per cent. The stock lists are today's survivors.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py      # theory, simulations and forecasts; PASS or FAIL per number; rewrites tables and figures
python -m pytest         # tests of the theorems and of the saved results
cd lean && lake exe cache get && lake build      # the Lean proofs
```

`python reproduce.py --slow` also reruns the negative control (about 7 minutes) and the size study (hours).

Prices come from Yahoo Finance and are not redistributed, so two results cannot be rerun from these files alone: the
test of the modes on equity residuals and the sector statistics themselves. `replication/fetch_us_new.py` then
`replication/build_us_new.py` rebuild the second sample, `replication/fetch_europe.py` then
`replication/build_europe.py` the third, and `replication/model_diagnostics.py` reruns the test of the modes. Later
downloads can differ from mine. The main sample is included as derived statistics (`data/panel_us.csv`); its ticker
list is not part of the repository.

## Files

```
paper/         the paper, its LaTeX source, figures and tables
src/           the code behind reproduce.py and the tests
reproduce.py   recomputes and checks the numbers in the paper
tests/         tests of the theorems and the saved results
data/          derived sector statistics (no prices) and sector lists
results/       saved output
replication/   price downloads, panel builds, the test of the modes
lean/          Lean 4 proofs of the core statements
figures/       the figure above
```

This is research on risk models. It is not a trading strategy or investment advice.

## Cite

Singh, T. (2026). *Covariance-Indistinguishable Factor Misspecification and a Roughness-Based Diagnostic*. Working
paper, version 5.0. https://github.com/tanish88f/geometric-roughness

DOIs are reserved for the paper (10.6084/m9.figshare.35468992) and the code (10.6084/m9.figshare.35468995). They are
not active yet, so please cite this repository for now. See also [CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
