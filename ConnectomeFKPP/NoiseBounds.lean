import ConnectomeFKPP.VariationalBridge

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
## 1. Deterministic Noise-Robust `m = 2` Diffusivity Lower Bound

Under bounded observation noise `|û_{k,i} - u_i(t_k)| ≤ ε` at two clinical scans `t₁ < t₂`,
if any region exhibits an observed decrease exceeding `2ε` (`û_{1,i} - ε > û_{2,i} + ε > 0`),
non-negative local growth (`α ≥ 0`) certifies an explicit noise-robust lower bound on `ρ > 0`.
-/

theorem m2_noisy_rho_lower_bound {ρ ε : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ : ℝ}
    {uhat₁ uhat₂ : V → ℝ}
    (hρ : 0 ≤ ρ) (hα : ∀ i, 0 ≤ α i) (ht : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (i : V)
    (hnoise₁ : |uhat₁ i - u t₁ i| ≤ ε)
    (hnoise₂ : |uhat₂ i - u t₂ i| ≤ ε)
    (hpos₂ : 0 < uhat₂ i + ε)
    (hdrop : uhat₂ i + ε < uhat₁ i - ε) :
    0 < G.deg i ∧
    0 < Real.log ((uhat₁ i - ε) / (uhat₂ i + ε)) / (G.deg i * (t₂ - t₁)) ∧
    Real.log ((uhat₁ i - ε) / (uhat₂ i + ε)) / (G.deg i * (t₂ - t₁)) ≤ ρ := by
  have hu1_ge : uhat₁ i - ε ≤ u t₁ i := by
    have := (abs_le.mp hnoise₁).2; linarith
  have hu2_le : u t₂ i ≤ uhat₂ i + ε := by
    have := (abs_le.mp hnoise₂).1; linarith
  have htrue_drop : u t₂ i < u t₁ i := lt_of_le_of_lt hu2_le (lt_of_lt_of_le hdrop hu1_ge)
  have hdeg_pos : 0 < G.deg i := by
    by_contra hle
    have hdeg0 : G.deg i = 0 := le_antisymm (not_lt.mp hle) (G.deg_nonneg i)
    have hgr := G.m2_nonneg_exp_lower_bound hρ hα (le_of_lt ht) hsol i
    rw [hdeg0, mul_zero, zero_mul, Real.exp_zero, one_mul] at hgr
    linarith
  obtain ⟨_, htrue_lb⟩ :=
    G.m2_nonneg_rho_degree_lower_bound hρ hα ht hsol hdeg_pos htrue_drop
  have hdt_pos : 0 < t₂ - t₁ := sub_pos.mpr ht
  have hden_pos : 0 < G.deg i * (t₂ - t₁) := mul_pos hdeg_pos hdt_pos
  have hu1_pos : 0 < u t₁ i := (hsol.1 t₁ ⟨le_rfl, le_of_lt ht⟩ i).1
  have hu2_pos : 0 < u t₂ i := (hsol.1 t₂ ⟨le_of_lt ht, le_rfl⟩ i).1
  have hratio_gt1 : 1 < (uhat₁ i - ε) / (uhat₂ i + ε) := (one_lt_div hpos₂).mpr hdrop
  have hlog_pos : 0 < Real.log ((uhat₁ i - ε) / (uhat₂ i + ε)) := Real.log_pos hratio_gt1
  have hratio_le : (uhat₁ i - ε) / (uhat₂ i + ε) ≤ u t₁ i / u t₂ i := by
    rw [div_le_div_iff₀ hpos₂ hu2_pos]
    have h1 : 0 < uhat₁ i - ε := lt_trans hpos₂ hdrop
    nlinarith
  have hlog_le : Real.log ((uhat₁ i - ε) / (uhat₂ i + ε)) ≤ Real.log (u t₁ i / u t₂ i) :=
    Real.log_le_log (div_pos (lt_trans hpos₂ hdrop) hpos₂) hratio_le
  refine ⟨hdeg_pos, div_pos hlog_pos hden_pos, ?_⟩
  exact le_trans (div_le_div_of_nonneg_right hlog_le (le_of_lt hden_pos)) htrue_lb

/-!
## 2. Exact Schur-Complement Cramér–Rao Lower Bounds for `m = 3` Scans

For additive Gaussian observation noise `y(t_k) = u(t_k) + ε_k` (`ε_k ~ N(0, σ² I_N)`) at scan times
`(t₁, t₁ + h, t₁ + τ h)`, the leading `O(h⁴)` Schur-complement Fisher information for `ρ` (after
profiling out all `N` regional rates `α`, and optionally the baseline state `u₀` when baseline PET
is also noisy) reduces by `u_space_schur_shift_second_deriv` to exact quadratic minimization over
the nuisance subspace, yielding closed-form Cramér–Rao variance lower bounds proportional to
`σ² / (h⁴ ‖M(u₀) udot₀‖₂²)`.
-/

omit [DecidableEq V] in
/-- **Exact Schur-Complement Identity (Fixed Baseline `u₀`).**
For any `τ ∈ ℝ` and vectors `x, m : V → ℝ`,
`∑_i [(x_i - (1/2) m_i)² + (τ x_i - (τ²/2) m_i)²] ≥ (τ² (τ - 1)² / (4 (1 + τ²))) ∑_i m_i²`,
with exact equality attained at `x_i = ((1 + τ³) / (2 (1 + τ²))) m_i`. -/
theorem crlb_schur_fixed_u0 (τ : ℝ) (x m : V → ℝ) :
    (τ ^ 2 * (τ - 1) ^ 2 / (4 * (1 + τ ^ 2))) * ∑ i : V, (m i) ^ 2 ≤
      ∑ i : V, ((x i - (1 / 2 : ℝ) * m i) ^ 2 + (τ * x i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2) := by
  have hpos : 0 < 1 + τ ^ 2 := by positivity
  have hne : 1 + τ ^ 2 ≠ 0 := ne_of_gt hpos
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun i _ => ?_)
  have hident :
      (x i - (1 / 2 : ℝ) * m i) ^ 2 + (τ * x i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2 -
        (τ ^ 2 * (τ - 1) ^ 2 / (4 * (1 + τ ^ 2))) * (m i) ^ 2 =
      (1 + τ ^ 2) * (x i - (1 + τ ^ 3) / (2 * (1 + τ ^ 2)) * m i) ^ 2 := by
    field_simp [hne]
    ring
  have hsq : 0 ≤ (1 + τ ^ 2) * (x i - (1 + τ ^ 3) / (2 * (1 + τ ^ 2)) * m i) ^ 2 :=
    mul_nonneg (le_of_lt hpos) (sq_nonneg _)
  linarith

omit [DecidableEq V] in
theorem crlb_schur_fixed_u0_attained (τ : ℝ) (m : V → ℝ) :
    let xstar : V → ℝ := fun i => (1 + τ ^ 3) / (2 * (1 + τ ^ 2)) * m i
    ∑ i : V, ((xstar i - (1 / 2 : ℝ) * m i) ^ 2 + (τ * xstar i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2) =
      (τ ^ 2 * (τ - 1) ^ 2 / (4 * (1 + τ ^ 2))) * ∑ i : V, (m i) ^ 2 := by
  intro xstar
  have hne : 1 + τ ^ 2 ≠ 0 := ne_of_gt (by positivity : 0 < 1 + τ ^ 2)
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  dsimp only [xstar]
  field_simp [hne]
  ring

omit [DecidableEq V] in
/-- **Exact Schur-Complement Identity (All 3 Scans Noisy, Unknown Baseline `u₀`).**
When all three clinical tau-PET scans `(y₁, y₂, y₃)` carry i.i.d. noise `σ`, profiling out BOTH
the baseline state `u₀` and regional rates `α` gives the exact quadratic lower bound
`∑_i [x_{0,i}² + (x_{0,i} + x_{1,i} - (1/2) m_i)² + (x_{0,i} + τ x_{1,i} - (τ²/2) m_i)²]`
`≥ (τ² (τ - 1)² / (8 (τ² - τ + 1))) ∑_i m_i²`,
with exact equality attained explicitly. -/
theorem crlb_schur_noisy_u0 (τ : ℝ) (x₀ x₁ m : V → ℝ) :
    (τ ^ 2 * (τ - 1) ^ 2 / (8 * (τ ^ 2 - τ + 1))) * ∑ i : V, (m i) ^ 2 ≤
      ∑ i : V, ((x₀ i) ^ 2 + (x₀ i + x₁ i - (1 / 2 : ℝ) * m i) ^ 2 +
        (x₀ i + τ * x₁ i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2) := by
  set q : ℝ := τ ^ 2 - τ + 1 with hq_def
  have hq_pos : 0 < q := by
    have : q = (τ - 1 / 2 : ℝ) ^ 2 + 3 / 4 := by rw [hq_def]; ring
    nlinarith [sq_nonneg (τ - 1 / 2 : ℝ)]
  have hq_ne : q ≠ 0 := ne_of_gt hq_pos
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum (fun i _ => ?_)
  -- Complete the square in `x₀ i` first (coefficient 3), then in `x₁ i` (coefficient `2 q / 3`)!
  have hident :
      (x₀ i) ^ 2 + (x₀ i + x₁ i - (1 / 2 : ℝ) * m i) ^ 2 +
        (x₀ i + τ * x₁ i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2 -
        (τ ^ 2 * (τ - 1) ^ 2 / (8 * q)) * (m i) ^ 2 =
      3 * (x₀ i + ((1 + τ) / 3) * x₁ i - ((1 + τ ^ 2) / 6) * m i) ^ 2 +
      (2 * q / 3) *
        (x₁ i - ((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i) ^ 2 := by
    field_simp [hq_ne]
    rw [hq_def]
    ring
  have hnonneg :
      0 ≤ 3 * (x₀ i + ((1 + τ) / 3) * x₁ i - ((1 + τ ^ 2) / 6) * m i) ^ 2 +
        (2 * q / 3) *
          (x₁ i - ((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i) ^ 2 := by
    refine add_nonneg (mul_nonneg (by norm_num) (sq_nonneg _)) ?_
    exact mul_nonneg (by linarith) (sq_nonneg _)
  linarith

omit [DecidableEq V] in
theorem crlb_schur_noisy_u0_attained (τ : ℝ) (m : V → ℝ) :
    let x₁star : V → ℝ := fun i => ((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * (τ ^ 2 - τ + 1))) * m i
    let x₀star : V → ℝ := fun i => ((1 + τ ^ 2) / 6) * m i - ((1 + τ) / 3) * x₁star i
    ∑ i : V, ((x₀star i) ^ 2 + (x₀star i + x₁star i - (1 / 2 : ℝ) * m i) ^ 2 +
        (x₀star i + τ * x₁star i - (τ ^ 2 / 2 : ℝ) * m i) ^ 2) =
      (τ ^ 2 * (τ - 1) ^ 2 / (8 * (τ ^ 2 - τ + 1))) * ∑ i : V, (m i) ^ 2 := by
  intro x₁star x₀star
  set q : ℝ := τ ^ 2 - τ + 1 with hq_def
  have hq_pos : 0 < q := by
    have : q = (τ - 1 / 2 : ℝ) ^ 2 + 3 / 4 := by rw [hq_def]; ring
    nlinarith [sq_nonneg (τ - 1 / 2 : ℝ)]
  have hq_ne : q ≠ 0 := ne_of_gt hq_pos
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  dsimp only [x₀star, x₁star]
  change (((1 + τ ^ 2) / 6) * m i - ((1 + τ) / 3) * (((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i)) ^ 2 +
      ((((1 + τ ^ 2) / 6) * m i - ((1 + τ) / 3) * (((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i)) +
        (((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i) - (1 / 2 : ℝ) * m i) ^ 2 +
      ((((1 + τ ^ 2) / 6) * m i - ((1 + τ) / 3) * (((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i)) +
        τ * (((2 * τ ^ 3 - τ ^ 2 - τ + 2) / (4 * q)) * m i) - (τ ^ 2 / 2 : ℝ) * m i) ^ 2 =
    (τ ^ 2 * (τ - 1) ^ 2 / (8 * q)) * (m i) ^ 2
  field_simp [hq_ne]
  rw [hq_def]
  ring

/-!
## 3. Clinical Trial Design Theorem: Optimal Middle-Scan Placement for Fixed Trial Duration `T`

With fixed total trial duration `T = t₃ - t₁ > 0` and all three scans noisy, setting the middle scan
fraction `s = (t₂ - t₁) / T ∈ (0, 1)` (so `h = s T`, `τ = 1 / s`), the leading Schur-complement
Fisher information scales as `T⁴ · (s² (1 - s)² / (8 (1 - s + s²))) · ‖M(u₀) udot₀‖₂² / σ²`.
We prove that this efficiency factor is **uniquely maximized at the exact midpoint `s = 1/2`**
(equal inter-scan spacing `t₂ = (t₁ + t₃) / 2`), achieving peak value `1 / 96`!
-/

theorem crlb_noisy_u0_optimal_midpoint {s : ℝ} (hs0 : 0 < s) (hs1 : s < 1) :
    s ^ 2 * (1 - s) ^ 2 / (8 * (1 - s + s ^ 2)) ≤ (1 / 96 : ℝ) ∧
    (s ^ 2 * (1 - s) ^ 2 / (8 * (1 - s + s ^ 2)) = (1 / 96 : ℝ) ↔ s = (1 / 2 : ℝ)) := by
  have hq_pos : 0 < 1 - s + s ^ 2 := by
    have : 1 - s + s ^ 2 = (s - 1 / 2 : ℝ) ^ 2 + 3 / 4 := by ring
    nlinarith [sq_nonneg (s - 1 / 2 : ℝ)]
  have hq_ne : 1 - s + s ^ 2 ≠ 0 := ne_of_gt hq_pos
  have hden_pos : 0 < 8 * (1 - s + s ^ 2) := by linarith
  have hden2_pos : 0 < 384 * (1 - s + s ^ 2) := by linarith
  have hdiff : (1 / 96 : ℝ) - s ^ 2 * (1 - s) ^ 2 / (8 * (1 - s + s ^ 2)) =
      (2 * s - 1) ^ 2 * (7 - 3 * (2 * s - 1) ^ 2) / (384 * (1 - s + s ^ 2)) := by
    have h8q : 8 * (1 - s + s ^ 2) ≠ 0 := ne_of_gt hden_pos
    have h384q : 384 * (1 - s + s ^ 2) ≠ 0 := ne_of_gt hden2_pos
    field_simp [hq_ne, h8q, h384q]
    ring
  have hu_sq_lt : (2 * s - 1) ^ 2 < 1 := by nlinarith
  have hpos_factor : 0 < 7 - 3 * (2 * s - 1) ^ 2 := by linarith
  constructor
  · have hnonneg : 0 ≤ (2 * s - 1) ^ 2 * (7 - 3 * (2 * s - 1) ^ 2) / (384 * (1 - s + s ^ 2)) :=
      div_nonneg (mul_nonneg (sq_nonneg _) (le_of_lt hpos_factor)) (le_of_lt hden2_pos)
    linarith
  · constructor
    · intro heq
      have h0 : (2 * s - 1) ^ 2 * (7 - 3 * (2 * s - 1) ^ 2) / (384 * (1 - s + s ^ 2)) = 0 := by
        linarith
      have hnum0 := (div_eq_zero_iff.mp h0).resolve_right (ne_of_gt hden2_pos)
      have hsq0 := (mul_eq_zero.mp hnum0).resolve_right (ne_of_gt hpos_factor)
      have hlin0 := sq_eq_zero_iff.mp hsq0
      linarith
    · intro hs
      subst hs
      norm_num

end ConnectomeGraph
end ConnectomeFKPP
end
