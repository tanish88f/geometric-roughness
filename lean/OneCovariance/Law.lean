import Mathlib

/-! # The constant of the roughness law -/

open MeasureTheory Real Set Filter Topology

namespace OneCovariance

/-- `∫₀^∞ u^(-2θ-1) (1 - e^(-u)) du = Γ(1 - 2θ) / (2θ)` for `0 < θ < 1/2`. -/
theorem law_constant {θ : ℝ} (h0 : 0 < θ) (h1 : θ < 1 / 2) :
    ∫ u in Ioi (0 : ℝ), u ^ (-(2 * θ) - 1) * (1 - exp (-u)) = Gamma (1 - 2 * θ) / (2 * θ) := by
  set F : ℝ → ℝ := fun u => -(u ^ (-(2 * θ)) / (2 * θ)) with hF
  set G : ℝ → ℝ := fun u => 1 - exp (-u) with hG
  have hθ : (2 * θ) ≠ 0 := by positivity
  have dF : ∀ u ∈ Ioi (0 : ℝ), HasDerivAt F (u ^ (-(2 * θ) - 1)) u := by
    intro u hu
    have h := ((hasDerivAt_rpow_const (p := -(2 * θ)) (Or.inl (ne_of_gt hu))).div_const (2 * θ)).neg
    refine h.congr_deriv ?_
    rw [neg_mul, neg_div, neg_neg, mul_div_cancel_left₀ _ hθ]
  have dG : ∀ u ∈ Ioi (0 : ℝ), HasDerivAt G (exp (-u)) u := by
    intro u _
    have h := ((hasDerivAt_neg u).exp).const_sub 1
    refine h.congr_deriv ?_
    ring
  have Gnonneg : ∀ u : ℝ, 0 ≤ u → 0 ≤ G u := by
    intro u hu
    have : exp (-u) ≤ 1 := by
      rw [exp_le_one_iff]; linarith
    simp only [hG]; linarith
  have Gle : ∀ u : ℝ, G u ≤ u := by
    intro u
    have := add_one_le_exp (-u)
    simp only [hG]; linarith
  have Gle1 : ∀ u : ℝ, G u ≤ 1 := by
    intro u
    have := (exp_pos (-u)).le
    simp only [hG]; linarith
  -- integrability of the two products
  have gam : IntegrableOn (fun u : ℝ => exp (-u) * u ^ ((1 - 2 * θ) - 1)) (Ioi 0) :=
    GammaIntegral_convergent (by linarith)
  have iFG' : IntegrableOn (F * fun u => exp (-u)) (Ioi 0) := by
    have : (F * fun u => exp (-u)) = fun u => (-(1 / (2 * θ))) * (exp (-u) * u ^ ((1 - 2 * θ) - 1)) := by
      funext u
      simp only [Pi.mul_apply, hF]
      rw [show (1 - 2 * θ) - 1 = -(2 * θ) by ring]
      ring
    rw [this]
    exact gam.const_mul _
  have iF'G : IntegrableOn ((fun u => u ^ (-(2 * θ) - 1)) * G) (Ioi 0) := by
    have meas : AEStronglyMeasurable ((fun u : ℝ => u ^ (-(2 * θ) - 1)) * G) (volume.restrict (Ioi 0)) := by
      apply Measurable.aestronglyMeasurable
      simp only [hG]
      fun_prop
    rw [← Ioc_union_Ioi_eq_Ioi (zero_le_one : (0 : ℝ) ≤ 1)]
    apply IntegrableOn.union
    · have base : IntegrableOn (fun u : ℝ => u ^ (-(2 * θ))) (Ioc 0 1) := by
        rw [← intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one]
        exact intervalIntegral.intervalIntegrable_rpow' (by linarith)
      refine Integrable.mono' base (meas.mono_set Ioc_subset_Ioi_self) ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioc] with u hu
      have up : 0 < u := hu.1
      rw [Pi.mul_apply, norm_of_nonneg (mul_nonneg (rpow_nonneg up.le _) (Gnonneg u up.le))]
      calc u ^ (-(2 * θ) - 1) * G u ≤ u ^ (-(2 * θ) - 1) * u :=
            mul_le_mul_of_nonneg_left (Gle u) (rpow_nonneg up.le _)
        _ = u ^ (-(2 * θ)) := by
            rw [show u ^ (-(2 * θ) - 1) * u = u ^ (-(2 * θ) - 1) * u ^ (1 : ℝ) by rw [rpow_one],
              ← rpow_add up]
            congr 1; ring
    · have base : IntegrableOn (fun u : ℝ => u ^ (-(2 * θ) - 1)) (Ioi 1) :=
        integrableOn_Ioi_rpow_of_lt (by linarith) one_pos
      refine Integrable.mono' base (meas.mono_set (Ioi_subset_Ioi zero_le_one)) ?_
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
      have up : (0 : ℝ) < u := lt_trans one_pos hu
      rw [Pi.mul_apply, norm_of_nonneg (mul_nonneg (rpow_nonneg up.le _) (Gnonneg u up.le))]
      calc u ^ (-(2 * θ) - 1) * G u ≤ u ^ (-(2 * θ) - 1) * 1 :=
            mul_le_mul_of_nonneg_left (Gle1 u) (rpow_nonneg up.le _)
        _ = _ := mul_one _
  -- boundary values
  have lim0 : Tendsto (F * G) (𝓝[>] 0) (𝓝 0) := by
    have h : Tendsto (fun u : ℝ => u ^ (1 - 2 * θ) / (2 * θ)) (𝓝[>] 0) (𝓝 0) := by
      have hc : ContinuousAt (fun u : ℝ => u ^ (1 - 2 * θ)) 0 :=
        continuousAt_rpow_const 0 _ (Or.inr (by linarith))
      have := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      rw [zero_rpow (by linarith)] at this
      simpa using this.div_const (2 * θ)
    refine squeeze_zero_norm' ?_ h
    filter_upwards [self_mem_nhdsWithin] with u (hu : 0 < u)
    have : ‖(F * G) u‖ = u ^ (-(2 * θ)) / (2 * θ) * G u := by
      rw [Pi.mul_apply, norm_mul, hF]
      simp only [norm_neg]
      rw [norm_of_nonneg (by positivity), norm_of_nonneg (Gnonneg u hu.le)]
    rw [this]
    calc u ^ (-(2 * θ)) / (2 * θ) * G u ≤ u ^ (-(2 * θ)) / (2 * θ) * u :=
          mul_le_mul_of_nonneg_left (Gle u) (by positivity)
      _ = u ^ (1 - 2 * θ) / (2 * θ) := by
          rw [show (1 - 2 * θ) = -(2 * θ) + 1 by ring, rpow_add hu, rpow_one]
          ring
  have limI : Tendsto (F * G) atTop (𝓝 0) := by
    have h : Tendsto (fun u : ℝ => u ^ (-(2 * θ)) / (2 * θ)) atTop (𝓝 0) := by
      simpa using (tendsto_rpow_neg_atTop (show 0 < 2 * θ by positivity)).div_const (2 * θ)
    refine squeeze_zero_norm' ?_ h
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with u hu
    have : ‖(F * G) u‖ = u ^ (-(2 * θ)) / (2 * θ) * G u := by
      rw [Pi.mul_apply, norm_mul, hF]
      simp only [norm_neg]
      rw [norm_of_nonneg (by positivity), norm_of_nonneg (Gnonneg u hu.le)]
    rw [this]
    calc u ^ (-(2 * θ)) / (2 * θ) * G u ≤ u ^ (-(2 * θ)) / (2 * θ) * 1 :=
          mul_le_mul_of_nonneg_left (Gle1 u) (by positivity)
      _ = _ := mul_one _
  have parts := integral_Ioi_deriv_mul_eq_sub (a := (0 : ℝ)) (a' := 0) (b' := 0)
    (u := F) (v := G) (u' := fun u => u ^ (-(2 * θ) - 1)) (v' := fun u => exp (-u))
    dF dG (iF'G.add iFG') lim0 limI
  have split : ∫ u in Ioi (0 : ℝ), (u ^ (-(2 * θ) - 1) * G u + F u * exp (-u))
      = (∫ u in Ioi (0 : ℝ), u ^ (-(2 * θ) - 1) * G u) + ∫ u in Ioi (0 : ℝ), F u * exp (-u) :=
    integral_add iF'G iFG'
  rw [split, sub_zero] at parts
  have second : ∫ u in Ioi (0 : ℝ), F u * exp (-u) = -(Gamma (1 - 2 * θ) / (2 * θ)) := by
    rw [Gamma_eq_integral (by linarith), ← integral_div, ← integral_neg]
    refine setIntegral_congr_fun measurableSet_Ioi fun u _ => ?_
    simp only [hF]
    rw [show (1 - 2 * θ) - 1 = -(2 * θ) by ring]
    ring
  rw [second] at parts
  have : ∫ u in Ioi (0 : ℝ), u ^ (-(2 * θ) - 1) * (1 - exp (-u))
      = ∫ u in Ioi (0 : ℝ), u ^ (-(2 * θ) - 1) * G u := by rfl
  rw [this]
  linarith

end OneCovariance
