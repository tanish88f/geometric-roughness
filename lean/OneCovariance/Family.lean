import Mathlib

/-! # The family of mode systems with one covariance

A mode with Laplacian eigenvalue `lam` reverts at rate `lam ^ β` and is driven by noise of size
`σ lam ^ γ`. Along `γ = (β + s) / 2` its stationary variance does not depend on `β`. -/

open Real

namespace OneCovariance

/-- Stationary variance of an Ornstein-Uhlenbeck mode: (noise size)² / (2 · rate). -/
noncomputable def modeVar (σ lam β γ : ℝ) : ℝ := (σ * lam ^ γ) ^ 2 / (2 * lam ^ β)

/-- The variance depends on the exponents only through `2γ - β`. -/
theorem modeVar_eq {σ lam β γ : ℝ} (hl : 0 < lam) :
    modeVar σ lam β γ = σ ^ 2 / 2 * lam ^ (2 * γ - β) := by
  have h : lam ^ β ≠ 0 := (rpow_pos_of_pos hl β).ne'
  unfold modeVar
  rw [rpow_sub hl, show (2 : ℝ) * γ = γ + γ by ring, rpow_add hl]
  field_simp

/-- All members `γ = (β + s) / 2` share the variance of every mode. -/
theorem same_variance {σ lam β β' s : ℝ} (hl : 0 < lam) :
    modeVar σ lam β ((β + s) / 2) = modeVar σ lam β' ((β' + s) / 2) := by
  rw [modeVar_eq hl, modeVar_eq hl]
  congr 2
  ring

/-- The exponent of the roughness law. -/
noncomputable def theta (d β γ : ℝ) : ℝ := 1 - (d + 8 * γ) / (4 * β)

/-- Along the family the exponent is `-(d + 4s) / (4β)`. -/
theorem theta_family {d s β : ℝ} (hβ : β ≠ 0) :
    theta d β ((β + s) / 2) = -(d + 4 * s) / (4 * β) := by
  unfold theta
  field_simp
  ring

/-- The member `β` lies inside the window `(0, 1/2)` exactly when `β > -(d + 4s) / 2`. -/
theorem window_iff {d s β : ℝ} (hβ : 0 < β) (h : d + 4 * s < 0) :
    (0 < theta d β ((β + s) / 2) ∧ theta d β ((β + s) / 2) < 1 / 2) ↔ -(d + 4 * s) / 2 < β := by
  rw [theta_family hβ.ne']
  have h4 : (0 : ℝ) < 4 * β := by linarith
  constructor
  · rintro ⟨_, h2⟩
    rw [div_lt_iff₀ h4] at h2
    linarith
  · intro hb
    refine ⟨div_pos (by linarith) h4, ?_⟩
    rw [div_lt_iff₀ h4]
    linarith

/-- Every exponent in `(0, 1/2)` is taken by exactly one member of the family. -/
theorem every_value_once {d s H : ℝ} (h : d + 4 * s < 0) (h0 : 0 < H) :
    ∃! β : ℝ, 0 < β ∧ theta d β ((β + s) / 2) = H := by
  have h4 : (0 : ℝ) < 4 * H := by linarith
  have hpos : 0 < -(d + 4 * s) / (4 * H) := div_pos (by linarith) h4
  have hn : d + 4 * s ≠ 0 := by
    intro hc
    linarith
  refine ⟨-(d + 4 * s) / (4 * H), ⟨hpos, ?_⟩, ?_⟩
  · rw [theta_family hpos.ne', show 4 * (-(d + 4 * s) / (4 * H)) = -(d + 4 * s) / H by
      field_simp, div_div_cancel₀ (neg_ne_zero.2 hn)]
  · rintro β ⟨hβ, hH⟩
    rw [theta_family hβ.ne', div_eq_iff (by linarith : (4 : ℝ) * β ≠ 0)] at hH
    rw [eq_div_iff h4.ne']
    linear_combination -hH

/-- Correlation of a mode with itself `Δ` time units later. -/
noncomputable def lagCorr (lam β Δ : ℝ) : ℝ := exp (-(lam ^ β) * Δ)

/-- One lag correlation of one mode with `lam ≠ 1` returns `β`. -/
theorem lagCorr_inversion {lam β Δ : ℝ} (hl : 0 < lam) (h1 : lam ≠ 1) (hΔ : 0 < Δ) :
    log (-log (lagCorr lam β Δ) / Δ) / log lam = β := by
  have hlog : log lam ≠ 0 := log_ne_zero_of_pos_of_ne_one hl h1
  unfold lagCorr
  rw [log_exp, show -(-(lam ^ β) * Δ) / Δ = lam ^ β by field_simp, log_rpow hl]
  field_simp

/-- Two members with `β ≠ β'` differ in that lag correlation. -/
theorem lagCorr_injective {lam Δ : ℝ} (hl : 0 < lam) (h1 : lam ≠ 1) (hΔ : 0 < Δ) :
    Function.Injective (fun β => lagCorr lam β Δ) := by
  intro β β' h
  have := congrArg (fun r => log (-log r / Δ) / log lam) h
  simpa [lagCorr_inversion hl h1 hΔ] using this

/-- The `m = N - 1` nonzero eigenvalues of the normalized Laplacian of a connected graph on `N`
nodes without self-loops add up to the trace `N = m + 1`. So one of them exceeds 1. -/
theorem exists_eigenvalue_gt_one {m : ℕ} (lam : Fin m → ℝ) (h : ∑ k, lam k = m + 1) :
    ∃ k, 1 < lam k := by
  by_contra hc
  push Not at hc
  have : ∑ k, lam k ≤ ∑ _k : Fin m, (1 : ℝ) := Finset.sum_le_sum fun k _ => hc k
  simp at this
  linarith

/-- **One day.** The mode amplitudes of a single day are independent centred normals with the
variances above, so their joint law is the same for every member; so is the law of any function of
them, such as the residual `X = ∑ Y k • u k` or a test. -/
theorem one_day_same_law {ι α : Type*} [Fintype ι] [MeasurableSpace α] {σ s β β' : ℝ}
    {lam : ι → ℝ} (hl : ∀ k, 0 < lam k) (f : (ι → ℝ) → α) :
    (MeasureTheory.Measure.pi fun k =>
        ProbabilityTheory.gaussianReal 0 (modeVar σ (lam k) β ((β + s) / 2)).toNNReal).map f
      = (MeasureTheory.Measure.pi fun k =>
        ProbabilityTheory.gaussianReal 0 (modeVar σ (lam k) β' ((β' + s) / 2)).toNNReal).map f := by
  have h : ∀ k, modeVar σ (lam k) β ((β + s) / 2) = modeVar σ (lam k) β' ((β' + s) / 2) :=
    fun k => same_variance (hl k)
  simp only [h]

/-- **Two days.** For `β ≠ β'` some mode has a different covariance between a day and the day `Δ`
later, on every spectrum of `m = N - 1` positive eigenvalues with sum `N`. -/
theorem two_days_differ {m : ℕ} {σ s β β' Δ : ℝ} {lam : Fin m → ℝ} (hσ : σ ≠ 0)
    (hl : ∀ k, 0 < lam k) (hsum : ∑ k, lam k = m + 1) (hΔ : 0 < Δ) (hβ : β ≠ β') :
    ∃ k, modeVar σ (lam k) β ((β + s) / 2) * lagCorr (lam k) β Δ
      ≠ modeVar σ (lam k) β' ((β' + s) / 2) * lagCorr (lam k) β' Δ := by
  obtain ⟨k, hk⟩ := exists_eigenvalue_gt_one lam hsum
  refine ⟨k, fun h => hβ ?_⟩
  rw [same_variance (β := β') (β' := β) (hl k)] at h
  have hv : modeVar σ (lam k) β ((β + s) / 2) ≠ 0 := by
    rw [modeVar_eq (hl k)]
    exact mul_ne_zero (div_ne_zero (pow_ne_zero _ hσ) two_ne_zero) (rpow_pos_of_pos (hl k) _).ne'
  exact lagCorr_injective (hl k) hk.ne' hΔ (mul_left_cancel₀ hv h)

end OneCovariance
