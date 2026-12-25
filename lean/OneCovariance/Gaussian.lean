import Mathlib

/-! # The two Gaussian computations

The variance of the increment of a squared mode, and the expected log-likelihood ratio of one
transition of a mode under two values of its lag correlation. -/

open MeasureTheory ProbabilityTheory Real Polynomial

namespace OneCovariance

/-- The standard normal law. -/
noncomputable abbrev stdG : Measure ℝ := gaussianReal 0 1

/-- Two independent standard normals. -/
noncomputable abbrev G2 : Measure (ℝ × ℝ) := stdG.prod stdG

lemma zero_mem_expSet : (0 : ℝ) ∈ interior (integrableExpSet id stdG) := by
  rw [integrableExpSet_id_gaussianReal]
  simp

lemma integrable_pow_stdG (n : ℕ) : Integrable (fun x : ℝ => x ^ n) stdG := by
  simpa using integrable_pow_of_mem_interior_integrableExpSet zero_mem_expSet n

lemma hasDerivAt_gauss (t : ℝ) :
    HasDerivAt (fun t : ℝ => exp (t ^ 2 / 2)) (t * exp (t ^ 2 / 2)) t := by
  have h := ((hasDerivAt_pow 2 t).div_const 2).exp
  convert h using 1
  push_cast
  ring

/-- Differentiating `p(t) exp(t²/2)` replaces `p` by `p' + X p`. -/
noncomputable def step (p : ℝ[X]) : ℝ[X] := derivative p + X * p

lemma iterate_deriv_gauss (n : ℕ) :
    deriv^[n] (fun t : ℝ => exp (t ^ 2 / 2)) =
      fun t => (step^[n] 1).eval t * exp (t ^ 2 / 2) := by
  induction n with
  | zero => funext t; simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', ih, Function.iterate_succ_apply']
    funext t
    have h := ((step^[n] 1).hasDerivAt t).mul (hasDerivAt_gauss t)
    rw [show (fun t => (step^[n] 1).eval t * exp (t ^ 2 / 2))
      = (fun t => (step^[n] 1).eval t) * (fun t => exp (t ^ 2 / 2)) from rfl, h.deriv]
    simp only [step, eval_add, eval_mul, eval_X]
    ring

lemma moment_stdG (n : ℕ) : ∫ x, x ^ n ∂stdG = (step^[n] 1).eval 0 := by
  have hm : mgf (id : ℝ → ℝ) stdG = fun t => exp (t ^ 2 / 2) := by
    rw [mgf_id_gaussianReal]
    funext t
    norm_num
  have h := iteratedDeriv_mgf_zero zero_mem_expSet n
  rw [hm, iteratedDeriv_eq_iterate, iterate_deriv_gauss] at h
  simpa using h.symm

lemma m0 : ∫ x, x ^ 0 ∂stdG = 1 := by simp
lemma m1 : ∫ x, x ^ 1 ∂stdG = 0 := by rw [moment_stdG]; simp [step]
lemma m2 : ∫ x, x ^ 2 ∂stdG = 1 := by
  rw [moment_stdG]; simp [step, Function.iterate_succ_apply']
lemma m3 : ∫ x, x ^ 3 ∂stdG = 0 := by
  rw [moment_stdG]; simp [step, Function.iterate_succ_apply']
lemma m4 : ∫ x, x ^ 4 ∂stdG = 3 := by
  rw [moment_stdG]; simp [step, Function.iterate_succ_apply']; norm_num

lemma integral_mono (i j : ℕ) :
    ∫ p, p.1 ^ i * p.2 ^ j ∂G2 = (∫ x, x ^ i ∂stdG) * ∫ y, y ^ j ∂stdG :=
  integral_prod_mul (fun x : ℝ => x ^ i) (fun y : ℝ => y ^ j)

lemma integrable_mono (c : ℝ) (i j : ℕ) :
    Integrable (fun p : ℝ × ℝ => c * (p.1 ^ i * p.2 ^ j)) G2 :=
  ((integrable_pow_stdG i).mul_prod (integrable_pow_stdG j)).const_mul c

/-- **Variance identity.** Let `a = √v x` and `b = √v (ρ x + √(1-ρ²) y)` with `x, y` independent
standard normals, so that `a, b` are jointly normal with variance `v` and correlation `ρ`.
Then `Var(b² - a²) = 4 v² (1 - ρ²)`. -/
theorem variance_increment_square (v ρ : ℝ) (hv : 0 ≤ v) (hρ : ρ ^ 2 ≤ 1) :
    Var[fun p : ℝ × ℝ => (√v * (ρ * p.1 + √(1 - ρ ^ 2) * p.2)) ^ 2 - (√v * p.1) ^ 2; G2]
      = 4 * v ^ 2 * (1 - ρ ^ 2) := by
  obtain ⟨s, hs⟩ : ∃ s, s = √(1 - ρ ^ 2) := ⟨_, rfl⟩
  have hs2 : s ^ 2 = 1 - ρ ^ 2 := by rw [hs, sq_sqrt]; linarith
  have hv2 : √v ^ 2 = v := sq_sqrt hv
  rw [← hs]
  have hX : (fun p : ℝ × ℝ => (√v * (ρ * p.1 + s * p.2)) ^ 2 - (√v * p.1) ^ 2)
      = fun p => v * s * (s * (p.1 ^ 0 * p.2 ^ 2) + 2 * ρ * (p.1 ^ 1 * p.2 ^ 1)
          - s * (p.1 ^ 2 * p.2 ^ 0)) := by
    funext p
    have : ρ ^ 2 = 1 - s ^ 2 := by rw [hs2]; ring
    rw [mul_pow, mul_pow, hv2]
    linear_combination (v * p.1 ^ 2) * this
  rw [hX, variance_const_mul]
  have h0 : ∫ p, (s * (p.1 ^ 0 * p.2 ^ 2) + 2 * ρ * (p.1 ^ 1 * p.2 ^ 1)
      - s * (p.1 ^ 2 * p.2 ^ 0)) ∂G2 = 0 := by
    have j : Integrable (fun p : ℝ × ℝ => s * (p.1 ^ 0 * p.2 ^ 2) + 2 * ρ * (p.1 ^ 1 * p.2 ^ 1)) G2 :=
      (integrable_mono s 0 2).add (integrable_mono (2 * ρ) 1 1)
    rw [integral_sub j (integrable_mono s 2 0),
      integral_add (integrable_mono s 0 2) (integrable_mono (2 * ρ) 1 1)]
    simp only [integral_const_mul, integral_mono, m0, m1, m2]
    ring
  rw [variance_of_integral_eq_zero (by fun_prop) h0]
  have hsq : (fun p : ℝ × ℝ => (s * (p.1 ^ 0 * p.2 ^ 2) + 2 * ρ * (p.1 ^ 1 * p.2 ^ 1)
        - s * (p.1 ^ 2 * p.2 ^ 0)) ^ 2)
      = fun p => s ^ 2 * (p.1 ^ 0 * p.2 ^ 4) + 4 * ρ ^ 2 * (p.1 ^ 2 * p.2 ^ 2)
          + s ^ 2 * (p.1 ^ 4 * p.2 ^ 0) + 4 * ρ * s * (p.1 ^ 1 * p.2 ^ 3)
          + (-(2 * s ^ 2)) * (p.1 ^ 2 * p.2 ^ 2) + (-(4 * ρ * s)) * (p.1 ^ 3 * p.2 ^ 1) := by
    funext p
    ring
  have i1 := integrable_mono (s ^ 2) 0 4
  have i2 := integrable_mono (4 * ρ ^ 2) 2 2
  have i3 := integrable_mono (s ^ 2) 4 0
  have i4 := integrable_mono (4 * ρ * s) 1 3
  have i5 := integrable_mono (-(2 * s ^ 2)) 2 2
  have i6 := integrable_mono (-(4 * ρ * s)) 3 1
  have h12 : Integrable (fun p : ℝ × ℝ => s ^ 2 * (p.1 ^ 0 * p.2 ^ 4)
      + 4 * ρ ^ 2 * (p.1 ^ 2 * p.2 ^ 2)) G2 := i1.add i2
  have h123 : Integrable (fun p : ℝ × ℝ => s ^ 2 * (p.1 ^ 0 * p.2 ^ 4)
      + 4 * ρ ^ 2 * (p.1 ^ 2 * p.2 ^ 2) + s ^ 2 * (p.1 ^ 4 * p.2 ^ 0)) G2 := h12.add i3
  have h1234 : Integrable (fun p : ℝ × ℝ => s ^ 2 * (p.1 ^ 0 * p.2 ^ 4)
      + 4 * ρ ^ 2 * (p.1 ^ 2 * p.2 ^ 2) + s ^ 2 * (p.1 ^ 4 * p.2 ^ 0)
      + 4 * ρ * s * (p.1 ^ 1 * p.2 ^ 3)) G2 := h123.add i4
  have h12345 : Integrable (fun p : ℝ × ℝ => s ^ 2 * (p.1 ^ 0 * p.2 ^ 4)
      + 4 * ρ ^ 2 * (p.1 ^ 2 * p.2 ^ 2) + s ^ 2 * (p.1 ^ 4 * p.2 ^ 0)
      + 4 * ρ * s * (p.1 ^ 1 * p.2 ^ 3) + (-(2 * s ^ 2)) * (p.1 ^ 2 * p.2 ^ 2)) G2 := h1234.add i5
  rw [hsq, integral_add h12345 i6, integral_add h1234 i5, integral_add h123 i4,
    integral_add h12 i3, integral_add i1 i2]
  simp only [integral_const_mul, integral_mono, m0, m1, m2, m3, m4]
  have : ρ ^ 2 = 1 - s ^ 2 := by rw [hs2]; ring
  rw [show 4 * v ^ 2 * (1 - ρ ^ 2) = 4 * v ^ 2 * s ^ 2 by rw [hs2]]
  linear_combination (4 * (v * s) ^ 2) * this

/-- Evidence per transition: `r0`, `r1` are the lag correlations of a mode under two systems with
the same variance. -/
noncomputable def kappa (r0 r1 : ℝ) : ℝ :=
  (log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) + (1 - r0 ^ 2 + (r0 - r1) ^ 2) / (1 - r1 ^ 2) - 1) / 2

lemma kappa_split {r0 r1 : ℝ} (h0 : r0 ^ 2 < 1) (h1 : r1 ^ 2 < 1) :
    kappa r0 r1 = (((1 - r0 ^ 2) / (1 - r1 ^ 2) - 1 - log ((1 - r0 ^ 2) / (1 - r1 ^ 2)))
      + (r0 - r1) ^ 2 / (1 - r1 ^ 2)) / 2 := by
  have q0 : (1 - r0 ^ 2) ≠ 0 := by linarith [sub_pos.2 h0]
  have q1 : (1 - r1 ^ 2) ≠ 0 := by linarith [sub_pos.2 h1]
  unfold kappa
  rw [log_div q1 q0, log_div q0 q1, add_div]
  ring

theorem kappa_nonneg {r0 r1 : ℝ} (h0 : r0 ^ 2 < 1) (h1 : r1 ^ 2 < 1) : 0 ≤ kappa r0 r1 := by
  have p0 : 0 < 1 - r0 ^ 2 := sub_pos.2 h0
  have p1 : 0 < 1 - r1 ^ 2 := sub_pos.2 h1
  rw [kappa_split h0 h1]
  have := log_le_sub_one_of_pos (div_pos p0 p1)
  have := div_nonneg (sq_nonneg (r0 - r1)) p1.le
  linarith

/-- The evidence vanishes only when the two lag correlations agree. -/
theorem kappa_eq_zero_iff {r0 r1 : ℝ} (h0 : r0 ^ 2 < 1) (h1 : r1 ^ 2 < 1) :
    kappa r0 r1 = 0 ↔ r0 = r1 := by
  have p0 : 0 < 1 - r0 ^ 2 := sub_pos.2 h0
  have p1 : 0 < 1 - r1 ^ 2 := sub_pos.2 h1
  constructor
  · intro h
    rw [kappa_split h0 h1] at h
    have a := log_le_sub_one_of_pos (div_pos p0 p1)
    have b := div_nonneg (sq_nonneg (r0 - r1)) p1.le
    have c : (r0 - r1) ^ 2 / (1 - r1 ^ 2) = 0 := by linarith
    rcases div_eq_zero_iff.1 c with c | c
    · exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 c)
    · exact absurd c p1.ne'
  · rintro rfl
    rw [kappa_split h0 h1]
    simp [div_self p0.ne']

/-- **Evidence per transition.** Draw the present value `y = √v x` of a mode from its stationary law
and the next value `y' = r0 y + √(v (1 - r0²)) z` from the first system. The mean of the logarithm of
the ratio of the two transition densities is `kappa r0 r1`. -/
theorem integral_log_ratio {v r0 r1 : ℝ} (hv : 0 < v) (h0 : r0 ^ 2 < 1) (h1 : r1 ^ 2 < 1) :
    ∫ p : ℝ × ℝ, log
        (gaussianPDFReal (r0 * (√v * p.1)) (v * (1 - r0 ^ 2)).toNNReal
            (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2) /
          gaussianPDFReal (r1 * (√v * p.1)) (v * (1 - r1 ^ 2)).toNNReal
            (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2)) ∂G2 = kappa r0 r1 := by
  have p0 : 0 < 1 - r0 ^ 2 := sub_pos.2 h0
  have p1 : 0 < 1 - r1 ^ 2 := sub_pos.2 h1
  have a0 : 0 < v * (1 - r0 ^ 2) := mul_pos hv p0
  have a1 : 0 < v * (1 - r1 ^ 2) := mul_pos hv p1
  have hpt : ∀ p : ℝ × ℝ, log
        (gaussianPDFReal (r0 * (√v * p.1)) (v * (1 - r0 ^ 2)).toNNReal
            (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2) /
          gaussianPDFReal (r1 * (√v * p.1)) (v * (1 - r1 ^ 2)).toNNReal
            (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2))
      = log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) / 2 * (p.1 ^ 0 * p.2 ^ 0)
        + (-(1 / 2)) * (p.1 ^ 0 * p.2 ^ 2)
        + (1 - r0 ^ 2) / (2 * (1 - r1 ^ 2)) * (p.1 ^ 0 * p.2 ^ 2)
        + √(1 - r0 ^ 2) * (r0 - r1) / (1 - r1 ^ 2) * (p.1 ^ 1 * p.2 ^ 1)
        + (r0 - r1) ^ 2 / (2 * (1 - r1 ^ 2)) * (p.1 ^ 2 * p.2 ^ 0) := by
    intro p
    have b0 : (0 : ℝ) < 2 * π * (v * (1 - r0 ^ 2)) := mul_pos two_pi_pos a0
    have b1 : (0 : ℝ) < 2 * π * (v * (1 - r1 ^ 2)) := mul_pos two_pi_pos a1
    have c0 : (√(2 * π * (v * (1 - r0 ^ 2))))⁻¹ ≠ 0 := inv_ne_zero (sqrt_pos.2 b0).ne'
    have c1 : (√(2 * π * (v * (1 - r1 ^ 2))))⁻¹ ≠ 0 := inv_ne_zero (sqrt_pos.2 b1).ne'
    have hl : log (2 * π * (v * (1 - r1 ^ 2))) - log (2 * π * (v * (1 - r0 ^ 2)))
        = log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) := by
      rw [← log_div b1.ne' b0.ne']
      congr 1
      field_simp
    have hsv : √(v * (1 - r0 ^ 2)) = √v * √(1 - r0 ^ 2) := sqrt_mul hv.le _
    have d0 : (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2 - r0 * (√v * p.1)) ^ 2
        = v * (1 - r0 ^ 2) * p.2 ^ 2 := by
      rw [add_sub_cancel_left, mul_pow, sq_sqrt a0.le]
    have d1 : (r0 * (√v * p.1) + √(v * (1 - r0 ^ 2)) * p.2 - r1 * (√v * p.1)) ^ 2
        = v * (√(1 - r0 ^ 2) * p.2 + (r0 - r1) * p.1) ^ 2 := by
      rw [hsv, show r0 * (√v * p.1) + √v * √(1 - r0 ^ 2) * p.2 - r1 * (√v * p.1)
        = √v * (√(1 - r0 ^ 2) * p.2 + (r0 - r1) * p.1) by ring, mul_pow, sq_sqrt hv.le]
    unfold gaussianPDFReal
    rw [Real.coe_toNNReal _ a0.le, Real.coe_toNNReal _ a1.le, d0, d1,
      log_div (mul_ne_zero c0 (exp_ne_zero _)) (mul_ne_zero c1 (exp_ne_zero _)),
      log_mul c0 (exp_ne_zero _), log_mul c1 (exp_ne_zero _), log_inv, log_inv, log_exp,
      log_exp, log_sqrt b0.le, log_sqrt b1.le, ← hl]
    have e2 : -(v * (1 - r0 ^ 2) * p.2 ^ 2) / (2 * (v * (1 - r0 ^ 2))) = -(p.2 ^ 2 / 2) := by
      field_simp
    have e3 : -(v * (√(1 - r0 ^ 2) * p.2 + (r0 - r1) * p.1) ^ 2) / (2 * (v * (1 - r1 ^ 2)))
        = -((√(1 - r0 ^ 2) * p.2 + (r0 - r1) * p.1) ^ 2 / (2 * (1 - r1 ^ 2))) := by
      field_simp
    have e4 : (√(1 - r0 ^ 2) * p.2 + (r0 - r1) * p.1) ^ 2
        = (1 - r0 ^ 2) * p.2 ^ 2 + 2 * (√(1 - r0 ^ 2) * (r0 - r1)) * (p.1 * p.2)
          + (r0 - r1) ^ 2 * p.1 ^ 2 := by
      rw [add_sq, mul_pow (√(1 - r0 ^ 2)), sq_sqrt p0.le]
      ring
    rw [e2, e3, e4]
    have q1 : (1 - r1 ^ 2) ≠ 0 := p1.ne'
    field_simp
    ring
  simp_rw [hpt]
  have i1 := integrable_mono (log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) / 2) 0 0
  have i2 := integrable_mono (-(1 / 2)) 0 2
  have i3 := integrable_mono ((1 - r0 ^ 2) / (2 * (1 - r1 ^ 2))) 0 2
  have i4 := integrable_mono (√(1 - r0 ^ 2) * (r0 - r1) / (1 - r1 ^ 2)) 1 1
  have i5 := integrable_mono ((r0 - r1) ^ 2 / (2 * (1 - r1 ^ 2))) 2 0
  have h12 : Integrable (fun p : ℝ × ℝ => log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) / 2 * (p.1 ^ 0 * p.2 ^ 0)
      + (-(1 / 2)) * (p.1 ^ 0 * p.2 ^ 2)) G2 := i1.add i2
  have h123 : Integrable (fun p : ℝ × ℝ => log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) / 2 * (p.1 ^ 0 * p.2 ^ 0)
      + (-(1 / 2)) * (p.1 ^ 0 * p.2 ^ 2)
      + (1 - r0 ^ 2) / (2 * (1 - r1 ^ 2)) * (p.1 ^ 0 * p.2 ^ 2)) G2 := h12.add i3
  have h1234 : Integrable (fun p : ℝ × ℝ => log ((1 - r1 ^ 2) / (1 - r0 ^ 2)) / 2 * (p.1 ^ 0 * p.2 ^ 0)
      + (-(1 / 2)) * (p.1 ^ 0 * p.2 ^ 2)
      + (1 - r0 ^ 2) / (2 * (1 - r1 ^ 2)) * (p.1 ^ 0 * p.2 ^ 2)
      + √(1 - r0 ^ 2) * (r0 - r1) / (1 - r1 ^ 2) * (p.1 ^ 1 * p.2 ^ 1)) G2 := h123.add i4
  rw [integral_add h1234 i5, integral_add h123 i4, integral_add h12 i3, integral_add i1 i2]
  simp only [integral_const_mul, integral_mono, m0, m1, m2]
  unfold kappa
  have q1 : (1 - r1 ^ 2) ≠ 0 := p1.ne'
  field_simp
  ring

end OneCovariance
