import OneCovariance.Gaussian

/-! # The evidence of one change as a function of the spacing

Under the members `β₀` and `β₁` of the family a mode with eigenvalue `lam` has lag correlations `p ^ ϱ` and `p`,
where `p = exp (-(lam ^ β₁) Δ)` and `ϱ = lam ^ (β₀ - β₁)`. The Kullback-Leibler divergence of one change is
`changeKL ϱ p`. A wider spacing `Δ` means a smaller `p`. -/

open Real Set Filter Topology

namespace OneCovariance

/-- `kappa (p ^ ϱ) p`, in the form used for the derivative. -/
noncomputable def changeKL (ϱ p : ℝ) : ℝ :=
  (log (1 - p ^ 2) - log (1 - (p ^ ϱ) ^ 2)) / 2 + p * (p - p ^ ϱ) / (1 - p ^ 2)

lemma rpow_mem_unit {ϱ p : ℝ} (hϱ : 0 < ϱ) (hp : p ∈ Ioo (0:ℝ) 1) : p ^ ϱ ∈ Ioo (0:ℝ) 1 :=
  ⟨rpow_pos_of_pos hp.1 ϱ, rpow_lt_one hp.1.le hp.2 hϱ⟩

lemma one_sub_sq_pos {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : 0 < 1 - p ^ 2 := by
  nlinarith [hp.1, hp.2]

/-- `changeKL` is the divergence `kappa` of one change. -/
theorem changeKL_eq_kappa {ϱ p : ℝ} (hϱ : 0 < ϱ) (hp : p ∈ Ioo (0:ℝ) 1) :
    changeKL ϱ p = kappa (p ^ ϱ) p := by
  have h1 := (one_sub_sq_pos hp).ne'
  have h2 := (one_sub_sq_pos (rpow_mem_unit hϱ hp)).ne'
  unfold changeKL kappa
  rw [log_div h1 h2]
  field_simp
  ring

/-- The derivative of `changeKL` in `p`. -/
lemma hasDerivAt_changeKL {ϱ p : ℝ} (hϱ : 0 < ϱ) (hp : p ∈ Ioo (0:ℝ) 1) :
    HasDerivAt (changeKL ϱ)
      ((p - p ^ ϱ) * (p * (1 + p ^ 2) * (1 - (p ^ ϱ) ^ 2)
          - ϱ * p ^ ϱ * (1 - p ^ 2) * (1 + p * p ^ ϱ))
        / (p * (1 - p ^ 2) ^ 2 * (1 - (p ^ ϱ) ^ 2))) p := by
  have hp0 : p ≠ 0 := hp.1.ne'
  have h1 := (one_sub_sq_pos hp).ne'
  have h2 := (one_sub_sq_pos (rpow_mem_unit hϱ hp)).ne'
  have dq : HasDerivAt (fun x : ℝ => x ^ ϱ) (ϱ * p ^ ϱ / p) p := by
    have h := Real.hasDerivAt_rpow_const (x := p) (p := ϱ) (Or.inl hp0)
    rwa [rpow_sub_one hp0, mul_div_assoc'] at h
  have dA : HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-(2 * p)) p := by
    simpa using (hasDerivAt_pow 2 p).const_sub 1
  have dB : HasDerivAt (fun x : ℝ => 1 - (x ^ ϱ) ^ 2) (-(2 * p ^ ϱ * (ϱ * p ^ ϱ / p))) p := by
    simpa using (dq.pow 2).const_sub 1
  have dC : HasDerivAt (fun x : ℝ => x * (x - x ^ ϱ))
      (1 * (p - p ^ ϱ) + p * (1 - ϱ * p ^ ϱ / p)) p :=
    (hasDerivAt_id' p).mul ((hasDerivAt_id' p).sub dq)
  have h := (((dA.log h1).sub (dB.log h2)).div_const 2).add (dC.div dA h1)
  refine h.congr_deriv ?_
  generalize p ^ ϱ = q at h2 ⊢
  field_simp
  ring

/-- `sinh` is convex on the positive half-line and vanishes at 0. -/
lemma mul_sinh_le {ϱ u : ℝ} (hϱ : 1 ≤ ϱ) (hu : 0 ≤ u) : ϱ * sinh u ≤ sinh (ϱ * u) := by
  have hm : MonotoneOn (fun t => sinh (ϱ * t) - ϱ * sinh t) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (by fun_prop) (by fun_prop) fun t ht => ?_
    have h1 : HasDerivAt (fun t => ϱ * t) ϱ t := by simpa using (hasDerivAt_id' t).const_mul ϱ
    have h : HasDerivAt (fun t => sinh (ϱ * t) - ϱ * sinh t) (cosh (ϱ * t) * ϱ - ϱ * cosh t) t :=
      h1.sinh.sub ((Real.hasDerivAt_sinh t).const_mul ϱ)
    rw [h.deriv]
    rw [interior_Ici] at ht
    have htpos : (0 : ℝ) < t := ht
    have : cosh t ≤ cosh (ϱ * t) := by
      rw [cosh_le_cosh, abs_of_pos htpos, abs_of_nonneg (by positivity)]
      exact le_mul_of_one_le_left htpos.le hϱ
    nlinarith
  have := hm self_mem_Ici hu hu
  simp at this
  linarith

/-- The derivative is nonnegative: both factors have the sign of `ϱ - 1`. -/
lemma changeKL_numerator_nonneg {ϱ p : ℝ} (hϱ : 0 < ϱ) (hp : p ∈ Ioo (0:ℝ) 1) :
    0 ≤ (p - p ^ ϱ) * (p * (1 + p ^ 2) * (1 - (p ^ ϱ) ^ 2)
        - ϱ * p ^ ϱ * (1 - p ^ 2) * (1 + p * p ^ ϱ)) := by
  obtain ⟨u, hu, rfl⟩ : ∃ u, 0 < u ∧ p = exp (-u) :=
    ⟨-log p, by linarith [log_neg hp.1 hp.2], by rw [neg_neg, exp_log hp.1]⟩
  have hq : exp (-u) ^ ϱ = exp (-(ϱ * u)) := by
    rw [← exp_mul]; ring_nf
  rw [hq]
  have key : ∀ x : ℝ, 1 - exp (-x) ^ 2 = 2 * exp (-x) * sinh x := by
    intro x
    have h : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    rw [sinh_eq]
    linear_combination -h
  have hb : exp (-u) * (1 + exp (-u) ^ 2) * (1 - exp (-(ϱ * u)) ^ 2)
      - ϱ * exp (-(ϱ * u)) * (1 - exp (-u) ^ 2) * (1 + exp (-u) * exp (-(ϱ * u)))
      = 2 * exp (-u) * exp (-(ϱ * u)) * ((1 + exp (-u) ^ 2) * sinh (ϱ * u)
          - (1 + exp (-u) * exp (-(ϱ * u))) * (ϱ * sinh u)) := by
    rw [key u, key (ϱ * u)]; ring
  rw [hb]
  have hpos : (0 : ℝ) ≤ 2 * exp (-u) * exp (-(ϱ * u)) := by positivity
  have hsu : 0 ≤ sinh u := (sinh_pos_iff.2 hu).le
  have hsv : 0 ≤ sinh (ϱ * u) := (sinh_pos_iff.2 (mul_pos hϱ hu)).le
  rcases le_total 1 ϱ with h | h
  · have hqp : exp (-(ϱ * u)) ≤ exp (-u) := exp_le_exp.2 (by nlinarith)
    have hfac : 1 + exp (-u) * exp (-(ϱ * u)) ≤ 1 + exp (-u) ^ 2 := by
      rw [sq]; gcongr
    have := mul_le_mul hfac (mul_sinh_le h hu.le) (mul_nonneg hϱ.le hsu) (by positivity)
    exact mul_nonneg (sub_nonneg.2 hqp) (mul_nonneg hpos (sub_nonneg.2 this))
  · have hqp : exp (-u) ≤ exp (-(ϱ * u)) := exp_le_exp.2 (by nlinarith)
    have hfac : 1 + exp (-u) ^ 2 ≤ 1 + exp (-u) * exp (-(ϱ * u)) := by
      rw [sq]; gcongr
    have hs : sinh (ϱ * u) ≤ ϱ * sinh u := by
      have h' := mul_sinh_le (u := ϱ * u) ((one_le_inv₀ hϱ).2 h) (mul_nonneg hϱ.le hu.le)
      rw [inv_mul_cancel_left₀ hϱ.ne'] at h'
      have := mul_le_mul_of_nonneg_left h' hϱ.le
      rwa [mul_inv_cancel_left₀ hϱ.ne'] at this
    have := mul_le_mul hfac hs hsv (by positivity)
    exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.2 hqp)
      (mul_nonpos_of_nonneg_of_nonpos hpos (sub_nonpos.2 this))

/-- **Spacing.** The divergence of one change increases with `p`: it falls as the spacing grows. -/
theorem changeKL_monotoneOn {ϱ : ℝ} (hϱ : 0 < ϱ) : MonotoneOn (changeKL ϱ) (Ioo 0 1) := by
  refine monotoneOn_of_deriv_nonneg (convex_Ioo 0 1) ?_ ?_ fun p hp => ?_
  · exact fun p hp => (hasDerivAt_changeKL hϱ hp).continuousAt.continuousWithinAt
  · rw [interior_Ioo]
    exact fun p hp => (hasDerivAt_changeKL hϱ hp).differentiableAt.differentiableWithinAt
  · rw [interior_Ioo] at hp
    rw [(hasDerivAt_changeKL hϱ hp).deriv]
    have h2 := one_sub_sq_pos (rpow_mem_unit hϱ hp)
    have := hp.1
    exact div_nonneg (changeKL_numerator_nonneg hϱ hp) (by positivity)

/-- As the spacing goes to zero (`p → 1`) the divergence tends to `(ϱ - 1 - log ϱ) / 2`. -/
theorem tendsto_changeKL {ϱ : ℝ} (hϱ : 0 < ϱ) :
    Tendsto (changeKL ϱ) (𝓝[<] 1) (𝓝 ((ϱ - 1 - log ϱ) / 2)) := by
  have dA : HasDerivAt (fun x : ℝ => 1 - x ^ 2) (-2) 1 := by
    simpa using (hasDerivAt_pow 2 (1:ℝ)).const_sub 1
  have dq : HasDerivAt (fun x : ℝ => x ^ ϱ) ϱ 1 := by
    simpa using Real.hasDerivAt_rpow_const (x := (1:ℝ)) (p := ϱ) (Or.inl one_ne_zero)
  have dB : HasDerivAt (fun x : ℝ => 1 - (x ^ ϱ) ^ 2) (-(2 * ϱ)) 1 := by
    simpa using (dq.pow 2).const_sub 1
  have dC : HasDerivAt (fun x : ℝ => x - x ^ ϱ) (1 - ϱ) 1 := (hasDerivAt_id' (1:ℝ)).sub dq
  have hl : (𝓝[<] (1:ℝ)) ≤ 𝓝[≠] 1 := nhdsWithin_mono _ fun x (hx : x < 1) => ne_of_lt hx
  have sA := (hasDerivAt_iff_tendsto_slope.1 dA).mono_left hl
  have sB := (hasDerivAt_iff_tendsto_slope.1 dB).mono_left hl
  have sC := (hasDerivAt_iff_tendsto_slope.1 dC).mono_left hl
  have hx : ∀ᶠ x in 𝓝[<] (1:ℝ), x ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsLT one_pos
  have h2 : (-(2 * ϱ)) ≠ 0 := by simp [hϱ.ne']
  have r1 : Tendsto (fun x : ℝ => log ((1 - x ^ 2) / (1 - (x ^ ϱ) ^ 2))) (𝓝[<] 1) (𝓝 (-log ϱ)) := by
    have h : Tendsto (fun x : ℝ => (1 - x ^ 2) / (1 - (x ^ ϱ) ^ 2)) (𝓝[<] 1) (𝓝 ϱ⁻¹) := by
      have e : (-2 : ℝ) / -(2 * ϱ) = ϱ⁻¹ := by field_simp
      rw [← e]
      refine (sA.div sB h2).congr' ?_
      filter_upwards [hx] with x hx
      have hx1 : x - 1 ≠ 0 := by linarith [hx.2]
      simp only [Pi.div_apply, slope_def_field, one_pow, one_rpow, sub_self, sub_zero]
      rw [div_div_div_cancel_right₀ hx1]
    have := h.log (inv_ne_zero hϱ.ne')
    rwa [log_inv] at this
  have r2 : Tendsto (fun x : ℝ => x * ((x - x ^ ϱ) / (1 - x ^ 2))) (𝓝[<] 1) (𝓝 ((ϱ - 1) / 2)) := by
    have h : Tendsto (fun x : ℝ => (x - x ^ ϱ) / (1 - x ^ 2)) (𝓝[<] 1) (𝓝 ((ϱ - 1) / 2)) := by
      have e : (1 - ϱ) / (-2 : ℝ) = (ϱ - 1) / 2 := by ring
      rw [← e]
      refine (sC.div sA (by norm_num)).congr' ?_
      filter_upwards [hx] with x hx
      have hx1 : x - 1 ≠ 0 := by linarith [hx.2]
      simp only [Pi.div_apply, slope_def_field, one_pow, one_rpow, sub_self, sub_zero]
      rw [div_div_div_cancel_right₀ hx1]
    have hid : Tendsto (fun x : ℝ => x) (𝓝[<] (1:ℝ)) (𝓝 1) := nhdsWithin_le_nhds
    simpa using hid.mul h
  have e : (ϱ - 1 - log ϱ) / 2 = -log ϱ / 2 + (ϱ - 1) / 2 := by ring
  rw [e]
  refine ((r1.div_const 2).add r2).congr' ?_
  filter_upwards [hx] with x hx
  have h1 := (one_sub_sq_pos hx).ne'
  have h3 := (one_sub_sq_pos (rpow_mem_unit hϱ hx)).ne'
  unfold changeKL
  rw [log_div h1 h3, mul_div_assoc]

/-- **Ceiling.** No spacing gives more than `(ϱ - 1 - log ϱ) / 2`. -/
theorem changeKL_le {ϱ p : ℝ} (hϱ : 0 < ϱ) (hp : p ∈ Ioo (0:ℝ) 1) :
    changeKL ϱ p ≤ (ϱ - 1 - log ϱ) / 2 := by
  refine ge_of_tendsto (tendsto_changeKL hϱ) ?_
  filter_upwards [Ioo_mem_nhdsLT hp.2] with x hx
  exact changeKL_monotoneOn hϱ hp ⟨lt_trans hp.1 hx.1, hx.2⟩ hx.1.le

end OneCovariance
