import Mathlib

/-! # The local exponent on a finite graph

`c k > 0` stands for the squared variance of mode `k` and `ρ k > 0` for its reversion rate. Up to a
constant, the variance of the increment of dispersion over a lag `τ` is `incVar c ρ τ`. -/

open Real Set

namespace OneCovariance

variable {ι : Type*} [Fintype ι]

/-- The function whose average gives the local exponent. -/
noncomputable def gfun (x : ℝ) : ℝ := x / (exp x - 1)

lemma gfun_eq {x : ℝ} : gfun x = ((exp x - 1) / x)⁻¹ := by
  unfold gfun
  rw [inv_div]

lemma slope_exp_pos {x : ℝ} (hx : 0 < x) : 0 < (exp x - 1) / x :=
  div_pos (by linarith [one_lt_exp_iff.2 hx]) hx

theorem gfun_strictAntiOn : StrictAntiOn gfun (Ioi 0) := by
  intro x hx y hy hxy
  have h := strictConvexOn_exp.secant_strict_mono (a := 0) (x := x) (y := y) (mem_univ _)
    (mem_univ _) (mem_univ _) (ne_of_gt hx) (ne_of_gt hy) hxy
  simp only [exp_zero, sub_zero] at h
  rw [gfun_eq, gfun_eq]
  exact (inv_lt_inv₀ (slope_exp_pos hy) (slope_exp_pos hx)).2 h

lemma gfun_pos {x : ℝ} (hx : 0 < x) : 0 < gfun x := by
  rw [gfun_eq]
  exact inv_pos.2 (slope_exp_pos hx)

lemma gfun_lt_one {x : ℝ} (hx : 0 < x) : gfun x < 1 := by
  unfold gfun
  rw [div_lt_one (by linarith [one_lt_exp_iff.2 hx])]
  linarith [add_one_lt_exp (ne_of_gt hx)]

/-- Variance of the increment of dispersion, up to a constant. -/
noncomputable def incVar (c ρ : ι → ℝ) (τ : ℝ) : ℝ := ∑ k, c k * (1 - exp (-(2 * ρ k * τ)))

/-- Local exponent: half the logarithmic derivative of `incVar`. -/
noncomputable def localExp (c ρ : ι → ℝ) (τ : ℝ) : ℝ :=
  τ / 2 * deriv (fun t => log (incVar c ρ t)) τ

variable {c ρ : ι → ℝ} {τ : ℝ}

omit [Fintype ι] in
lemma term_pos (hc : ∀ k, 0 < c k) (hρ : ∀ k, 0 < ρ k) (hτ : 0 < τ) (k : ι) :
    0 < c k * (1 - exp (-(2 * ρ k * τ))) := by
  have : 0 < 2 * ρ k * τ := by have := hρ k; positivity
  have h1 : exp (-(2 * ρ k * τ)) < 1 := by
    rw [exp_lt_one_iff]
    linarith
  exact mul_pos (hc k) (by linarith)

lemma incVar_pos [Nonempty ι] (hc : ∀ k, 0 < c k) (hρ : ∀ k, 0 < ρ k) (hτ : 0 < τ) :
    0 < incVar c ρ τ :=
  Finset.sum_pos (fun k _ => term_pos hc hρ hτ k) Finset.univ_nonempty

lemma hasDerivAt_incVar (c ρ : ι → ℝ) (τ : ℝ) :
    HasDerivAt (incVar c ρ) (∑ k, c k * (2 * ρ k * exp (-(2 * ρ k * τ)))) τ := by
  unfold incVar
  refine HasDerivAt.fun_sum fun k _ => ?_
  have h : HasDerivAt (fun t => -(2 * ρ k * t)) (-(2 * ρ k)) τ := by
    have h' : HasDerivAt (fun t => -(2 * ρ k) * t) (-(2 * ρ k)) τ := by
      simpa using (hasDerivAt_id τ).const_mul (-(2 * ρ k))
    simpa only [neg_mul] using h'
  have h2 := (h.exp.const_sub 1).const_mul (c k)
  convert h2 using 1
  ring

/-- The local exponent is half a weighted average of `gfun (2 ρ k τ)`. -/
theorem localExp_eq [Nonempty ι] (hc : ∀ k, 0 < c k) (hρ : ∀ k, 0 < ρ k) (hτ : 0 < τ) :
    localExp c ρ τ
      = (∑ k, (c k * (1 - exp (-(2 * ρ k * τ)))) * gfun (2 * ρ k * τ)) / incVar c ρ τ / 2 := by
  have hpos := incVar_pos hc hρ hτ
  unfold localExp
  rw [((hasDerivAt_incVar c ρ τ).log hpos.ne').deriv]
  have hsum : (∑ k, (c k * (1 - exp (-(2 * ρ k * τ)))) * gfun (2 * ρ k * τ))
      = τ * ∑ k, c k * (2 * ρ k * exp (-(2 * ρ k * τ))) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hx : 0 < 2 * ρ k * τ := by have := hρ k; positivity
    have he : exp (2 * ρ k * τ) - 1 ≠ 0 := (by linarith [one_lt_exp_iff.2 hx] : (0:ℝ) < _).ne'
    unfold gfun
    rw [exp_neg]
    field_simp
  rw [hsum]
  field_simp

/-- **Crossover bounds.** The fastest and the slowest mode bound the local exponent. -/
theorem localExp_bounds [Nonempty ι] (hc : ∀ k, 0 < c k) (hρ : ∀ k, 0 < ρ k) (hτ : 0 < τ)
    {a b : ℝ} (ha : 0 < a) (hlo : ∀ k, a ≤ ρ k) (hhi : ∀ k, ρ k ≤ b) :
    gfun (2 * b * τ) / 2 ≤ localExp c ρ τ ∧ localExp c ρ τ ≤ gfun (2 * a * τ) / 2 := by
  have hpos := incVar_pos hc hρ hτ
  have hb : 0 < b := by
    obtain ⟨k⟩ := ‹Nonempty ι›
    exact lt_of_lt_of_le (hρ k) (hhi k)
  have mono : ∀ x y : ℝ, 0 < x → x ≤ y → gfun y ≤ gfun x := by
    intro x y hx hxy
    rcases eq_or_lt_of_le hxy with h | h
    · rw [h]
    · exact (gfun_strictAntiOn hx (lt_trans hx h) h).le
  have up : ∀ k, gfun (2 * ρ k * τ) ≤ gfun (2 * a * τ) := fun k =>
    mono _ _ (by positivity) (by have := hlo k; gcongr)
  have dn : ∀ k, gfun (2 * b * τ) ≤ gfun (2 * ρ k * τ) := fun k =>
    mono _ _ (by have := hρ k; positivity) (by have := hhi k; gcongr)
  rw [localExp_eq hc hρ hτ]
  constructor
  · gcongr
    rw [le_div_iff₀ hpos, incVar, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left (dn k) (term_pos hc hρ hτ k).le
  · gcongr
    rw [div_le_iff₀ hpos, incVar, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [mul_comm (gfun (2 * a * τ))]
    exact mul_le_mul_of_nonneg_left (up k) (term_pos hc hρ hτ k).le

/-- The local exponent of a finite graph lies strictly between 0 and 1/2. -/
theorem localExp_mem_Ioo [Nonempty ι] (hc : ∀ k, 0 < c k) (hρ : ∀ k, 0 < ρ k) (hτ : 0 < τ) :
    0 < localExp c ρ τ ∧ localExp c ρ τ < 1 / 2 := by
  obtain ⟨kmin, _, hmin⟩ := Finset.exists_min_image Finset.univ ρ Finset.univ_nonempty
  obtain ⟨kmax, _, hmax⟩ := Finset.exists_max_image Finset.univ ρ Finset.univ_nonempty
  have h := localExp_bounds hc hρ hτ (hρ kmin) (fun k => hmin k (Finset.mem_univ _))
    (fun k => hmax k (Finset.mem_univ _))
  constructor
  · have hx : 0 < 2 * ρ kmax * τ := by have := hρ kmax; positivity
    linarith [h.1, gfun_pos hx]
  · have hx : 0 < 2 * ρ kmin * τ := by have := hρ kmin; positivity
    linarith [h.2, gfun_lt_one hx]

/-- The bounds are attained: if all rates are equal, the local exponent is `gfun (2 a τ) / 2`. -/
theorem localExp_of_equal_rates [Nonempty ι] (hc : ∀ k, 0 < c k) {a : ℝ} (ha : 0 < a) (hτ : 0 < τ) :
    localExp c (fun _ => a) τ = gfun (2 * a * τ) / 2 := by
  have h := localExp_bounds (ρ := fun _ => a) hc (fun _ => ha) hτ ha (fun _ => le_rfl) (fun _ => le_rfl)
  exact le_antisymm h.2 h.1

end OneCovariance
