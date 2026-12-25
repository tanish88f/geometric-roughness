import Mathlib

/-! # The heat-trace slope

`lam k` are eigenvalues and `w k ≥ 0` weights. The local slope is `-2 d log P / d log t`. -/

open Real Set

namespace OneCovariance

variable {ι : Type*} [Fintype ι] {w lam : ι → ℝ} {t a b : ℝ}

/-- Weighted heat trace. -/
noncomputable def heat (w lam : ι → ℝ) (t : ℝ) : ℝ := ∑ k, w k * exp (-(lam k) * t)

/-- First moment of the heat trace. -/
noncomputable def heat1 (w lam : ι → ℝ) (t : ℝ) : ℝ := ∑ k, w k * lam k * exp (-(lam k) * t)

/-- Local slope of the heat trace. -/
noncomputable def slopeAt (w lam : ι → ℝ) (t : ℝ) : ℝ := 2 * t * (heat1 w lam t / heat w lam t)

lemma heat_pos (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) (t : ℝ) : 0 < heat w lam t := by
  obtain ⟨k, hk⟩ := hne
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hw i) (exp_pos _).le)
    ⟨k, Finset.mem_univ _, mul_pos hk (exp_pos _)⟩

lemma hasDerivAt_heat (w lam : ι → ℝ) (t : ℝ) : HasDerivAt (heat w lam) (-heat1 w lam t) t := by
  unfold heat heat1
  rw [← Finset.sum_neg_distrib]
  refine HasDerivAt.fun_sum fun k _ => ?_
  have h : HasDerivAt (fun u => -(lam k) * u) (-(lam k)) t := by
    simpa using (hasDerivAt_id t).const_mul (-(lam k))
  have h2 := h.exp.const_mul (w k)
  convert h2 using 1
  ring

/-- `slopeAt` is `-2 d log P / d log t`. -/
theorem slopeAt_eq_logDeriv (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) (t : ℝ) :
    slopeAt w lam t = -2 * (t * deriv (fun u => log (heat w lam u)) t) := by
  rw [((hasDerivAt_heat w lam t).log (heat_pos hw hne t).ne').deriv]
  unfold slopeAt
  ring

/-- The weighted mean of the eigenvalues lies between the smallest and the largest. -/
lemma mean_mem (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) (hlo : ∀ k, a ≤ lam k)
    (hhi : ∀ k, lam k ≤ b) (t : ℝ) :
    a ≤ heat1 w lam t / heat w lam t ∧ heat1 w lam t / heat w lam t ≤ b := by
  have hp := heat_pos (lam := lam) hw hne t
  constructor
  · rw [le_div_iff₀ hp]
    unfold heat heat1
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := mul_le_mul_of_nonneg_right (hlo k) (mul_nonneg (hw k) (exp_pos (-(lam k) * t)).le)
    linarith
  · rw [div_le_iff₀ hp]
    unfold heat heat1
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := mul_le_mul_of_nonneg_right (hhi k) (mul_nonneg (hw k) (exp_pos (-(lam k) * t)).le)
    linarith

/-- **Confinement.** On the heat times `[1/b, 1/a]` the slope lies in `[2a/b, 2b/a]`. -/
theorem slopeAt_confined (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) (ha : 0 < a) (hab : a ≤ b)
    (hlo : ∀ k, a ≤ lam k) (hhi : ∀ k, lam k ≤ b) (ht : t ∈ Icc (1 / b) (1 / a)) :
    2 * a / b ≤ slopeAt w lam t ∧ slopeAt w lam t ≤ 2 * b / a := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have htpos : 0 < t := lt_of_lt_of_le (one_div_pos.2 hb) ht.1
  obtain ⟨h1, h2⟩ := mean_mem hw hne hlo hhi t
  unfold slopeAt
  constructor
  · calc 2 * a / b = 2 * (1 / b) * a := by ring
      _ ≤ 2 * t * (heat1 w lam t / heat w lam t) := by
        apply mul_le_mul _ h1 ha.le (by positivity)
        linarith [ht.1]
  · calc 2 * t * (heat1 w lam t / heat w lam t) ≤ 2 * (1 / a) * b := by
          apply mul_le_mul _ h2 (le_trans ha.le h1) (by positivity)
          linarith [ht.2]
      _ = 2 * b / a := by ring

lemma continuous_slopeAt (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) : Continuous (slopeAt w lam) := by
  unfold slopeAt heat1
  have hh : Continuous (heat w lam) := by
    unfold heat
    exact continuous_finsetSum _ fun k _ => by fun_prop
  refine (continuous_const.mul continuous_id).mul (Continuous.div ?_ hh fun t => (heat_pos hw hne t).ne')
  exact continuous_finsetSum _ fun k _ => by fun_prop

/-- **The slope passes through two.** Somewhere on `[1/b, 1/a]` it equals 2 exactly, for every
spectrum in `[a, b]` and all weights. -/
theorem slopeAt_passes_two (hw : ∀ k, 0 ≤ w k) (hne : ∃ k, 0 < w k) (ha : 0 < a) (hab : a ≤ b)
    (hlo : ∀ k, a ≤ lam k) (hhi : ∀ k, lam k ≤ b) :
    ∃ t ∈ Icc (1 / b) (1 / a), slopeAt w lam t = 2 := by
  have hb : 0 < b := lt_of_lt_of_le ha hab
  have hle : 1 / b ≤ 1 / a := one_div_le_one_div_of_le ha hab
  have left : slopeAt w lam (1 / b) ≤ 2 := by
    have h := (mean_mem hw hne hlo hhi (1 / b)).2
    unfold slopeAt
    calc 2 * (1 / b) * (heat1 w lam (1 / b) / heat w lam (1 / b)) ≤ 2 * (1 / b) * b :=
          mul_le_mul_of_nonneg_left h (by positivity)
      _ = 2 := by field_simp
  have right : 2 ≤ slopeAt w lam (1 / a) := by
    have h := (mean_mem hw hne hlo hhi (1 / a)).1
    unfold slopeAt
    calc (2 : ℝ) = 2 * (1 / a) * a := by field_simp
      _ ≤ 2 * (1 / a) * (heat1 w lam (1 / a) / heat w lam (1 / a)) :=
          mul_le_mul_of_nonneg_left h (by positivity)
  exact intermediate_value_Icc hle (continuous_slopeAt hw hne).continuousOn ⟨left, right⟩

end OneCovariance
