# Changes

## 4.0 (December 2026)

**The forecasting result of version 3.1 is withdrawn.** That version said that geometry features reduce the error
of dispersion-risk forecasts by 5.4% in U.S. sectors, 1.6% with other U.S. stocks and 6.7% in European sectors.
Each model was trained on every earlier forecast date. The targets cover the next 252 trading days and dates are 42
days apart, so six sets of training targets were still unknown on each forecast date, and they overlap the period
being forecast by up to 210 days.

Trained on known targets only, the gains are −0.2%, −3.4% and −3.7%. A control that uses the same amount of
training data, but the most recent dates, gives +5.6%, −0.1% and +5.9%. So the old gains came from the unknown
targets and not from the amount of data. `analysis/timing_correction.py` runs all of this.

The second sample was rebuilt, because five of its 208 stocks can no longer be downloaded. Under the old rule its
gain is now 0.0% where version 3.1 had 1.6%.

Also withdrawn or corrected:

- The claim that the forecasts improve where the dimension estimates agree. It relied on the same evaluation.
- The use of the consistency statistic as a ranking flag, and the robustness tables across graph constructions.
- Theorem 6 of version 3.1 on the value of an added predictor, and the statement on the statistic's asymptotic
  distribution. Neither is needed.
- Two regression numbers for the simulated systems that had no saved source. The slope is 0.76, computed from
  `data/synthetic_validation.csv`.
- The statement that no full-sample statistics enter the forecasts. Returns are clipped at full-sample quantiles.

New in this version:

- The constant in the roughness law, a simpler form of the law along the family of systems with one covariance,
  and a shorter proof.
- A bound that confines the heat-trace dimension to `[2/κ, 2κ]`, which is near 2 when the eigenvalues of the graph
  are bunched, with a simulation on lattices of one, two and three dimensions.
- The two replication panels, as derived statistics.
- A lemma bounding the local exponent on finite graphs, and counts of stocks, windows and features stated as they are
  in the shipped panels.

Theorems are renumbered. Theorem 1 is the law (2 and 3 before). Theorem 2 is the blind spot (5 before). Corollary 1
is identification (4 before). Proposition 1 is the bound on the dimension estimate (new). Proposition 2 is the
residual (Theorem 1 before).

The scripts and results behind the withdrawn claims are in the tag `v3.1`.
