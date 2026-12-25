# Lean proofs

Lean 4 with Mathlib (versions fixed by `lean-toolchain` and `lake-manifest.json`). Build with

```bash
lake exe cache get
lake build
lake env lean Axioms.lean   # prints the axioms each main theorem uses
```

No `sorry` and no added axioms: every theorem listed below depends only on `propext`, `Classical.choice` and
`Quot.sound`.

## What is formalized

Throughout, a mode is described by its eigenvalue `lam`, its stationary variance
`modeVar σ lam β γ = (σ lam^γ)² / (2 lam^β)` and its lag correlation `lagCorr lam β Δ = exp(-lam^β Δ)`.

| Paper | Lean theorem | Statement and hypotheses |
|---|---|---|
| One variance for the family, eq. (2) | `modeVar_eq`, `same_variance` | `modeVar` depends on `β, γ` only through `2γ - β`. |
| Theorem 1(1) | `one_day_same_law` | Independent centred normal modes with these variances have the same joint law for every member, hence so does any function of them. |
| Theorem 1(2) | `exists_eigenvalue_gt_one`, `two_days_differ` | If `m = N - 1` positive eigenvalues sum to `N`, some mode has a different covariance between a day and the day `Δ` later when `β ≠ β'`. The sum (the trace identity) is a hypothesis. |
| Eq. (4), one lag gives `β` | `lagCorr_inversion`, `lagCorr_injective` | For `lam ≠ 1`. |
| Lemma 1, one mode | `variance_increment_square` | `Var(b² - a²) = 4 v² (1 - ρ²)` for jointly normal `a, b` with variance `v` and correlation `ρ`. |
| Theorem 2, one mode and one change | `integral_log_ratio`, `kappa_nonneg`, `kappa_eq_zero_iff` | The mean log ratio of the two transition densities is `κ(r0, r1)`; `κ ≥ 0`, with equality only if `r0 = r1`. |
| Theorem 2(5), one mode | `changeKL_eq_kappa`, `changeKL_monotoneOn`, `tendsto_changeKL`, `changeKL_le` | With `r1 = p`, `r0 = p^ϱ` and `ϱ > 0`, `κ` is nondecreasing in `p` on `(0, 1)` (it does not rise as the spacing grows), tends to `(ϱ - 1 - log ϱ)/2` as `p → 1`, and never exceeds that value. |
| Lemma 2 | `localExp_eq`, `localExp_bounds`, `localExp_mem_Ioo`, `localExp_of_equal_rates` | The local exponent is half a weighted average of `g(2ρτ)`; the two bounds, `0 < H_N < 1/2`, and equality when all rates agree. |
| Corollary 1 | `theta_family`, `window_iff`, `every_value_once` | `θ = -(d + 4s)/(4β)` along the family; the window; every value in `(0, 1/2)` once. |
| Integral in the constant of eq. (8) | `law_constant` | `∫₀^∞ u^(-2θ-1) (1 - e^(-u)) du = Γ(1-2θ)/(2θ)` for `0 < θ < 1/2`. |
| Proposition 1 | `slopeAt_eq_logDeriv`, `slopeAt_confined`, `slopeAt_passes_two` | The heat slope lies in `[2a/b, 2b/a]` on `[1/b, 1/a]` and equals 2 somewhere there, for weights `≥ 0` not all zero and eigenvalues in `[a, b]`. |

## What is not formalized

The Ornstein-Uhlenbeck processes and their stationary law, including part (3) of Theorem 1; the trace identity of the
normalized Laplacian; sums of the per-mode identities over modes and days (the Markov factorisation); parts (2) to (4)
of Theorem 2 and the bound on the Fisher information in part (5); the limits of Lemma 2 at short and long lags and its
strict inequalities; the limit theorems of Theorem 3 (dominated convergence over large graphs); least-squares slopes
and the attainment statements of Proposition 1.
