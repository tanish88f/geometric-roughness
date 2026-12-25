# Changes

## 5.0 (December 2026)

New:

- The blind spot in its sharp form: every member of the family gives one day the same distribution, so no test of one
  day has power above its size, while two consecutive days have different distributions. This holds for Gaussian noise
  and for any Lévy noise that runs on the clock of each mode's reversion rate (Theorem 1).
- The evidence per day: the Kullback–Leibler divergence between two members grows by an explicit amount with every
  day-to-day change, which gives the number of days a test needs (Theorem 2). That amount falls as the spacing of the
  observations grows and has a sharp ceiling over all spacings. The power of the likelihood-ratio test is computed
  exactly.
- The roughness law now covers every case, including no plateau (`H = 0`) and the boundary `H = 1/2` (Theorem 3).
  The bounds on the local exponent of a finite graph are sharp (Lemma 2). The heat-trace slope passes through 2 on
  every graph, and its bounds cannot be improved (Proposition 1).
- A comparison of the two ways to estimate the memory, from the modes and from dispersion alone, with 200 simulated
  panels per case.
- Lean 4 proofs of the core statements (`lean/`), one command that checks the numbers (`reproduce.py`), and new
  figures.

Corrected:

- The sectors of the main sample have 15 to 42 stocks, not 14 to 41.
- 91% of the main dimension estimates, not 90%, lie between 1.95 and 2.02.
- With known targets the full model is 21%, not 22%, worse than the last value in the second sample (a rounding
  error).

Theorems are renumbered. Theorem 1 is the blind spot (2 in version 4.0), Theorem 2 is the evidence per day (new) and
Theorem 3 is the roughness law (1 in version 4.0). Proposition 1 is still the bound on the dimension estimate.

Removed: the appendix on the residual of a misspecified covariance, the corollary that identified `β` and `γ` from
covariance and roughness (one lag of one mode identifies `β` directly), and the regression across 37 simulated
systems, whose data had no generating script. The new comparison replaces it. Everything removed remains in the tag
`v4.0`.

## 4.0 (December 2026)

**The forecasting result of version 3.1 is withdrawn.** That version said that geometry features reduce the error
of dispersion-risk forecasts by 5.4% in U.S. sectors, 1.6% with other U.S. stocks and 6.7% in European sectors.
Each model was trained on every earlier forecast date. The targets cover the next 252 trading days and dates are 42
days apart, so six sets of training targets were still unknown on each forecast date, and they overlap the period
being forecast by up to 210 days.

Trained on known targets only, the gains are −0.2%, −3.4% and −3.7%. A control that uses the same amount of
training data, but the most recent dates, gives +5.6%, −0.1% and +5.9%. So the old gains came from the unknown
targets and not from the amount of data. `reproduce.py` runs all of this.

The second sample was rebuilt, because five of its 208 stocks can no longer be downloaded. Under the old rule its
gain is now 0.0% where version 3.1 had 1.6%.

Also withdrawn or corrected:

- The claim that the forecasts improve where the dimension estimates agree. It relied on the same evaluation.
- The use of the consistency statistic as a ranking flag, and the robustness tables across graph constructions.
- Theorem 6 of version 3.1 on the value of an added predictor, and the statement on the statistic's asymptotic
  distribution. Neither is needed.
- Two regression numbers for the simulated systems that had no saved source. The slope is 0.76, computed from the
  saved table of simulated systems (version 5.0 replaces this comparison).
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
