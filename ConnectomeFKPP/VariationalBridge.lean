import ConnectomeFKPP.ContinuousAndM3

open scoped BigOperators
open Finset Filter Topology

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
## 1. General Second-Order Divided-Difference Convergence Lemma

If a real function `g` satisfies `g t₀ = 0`, has derivative `g' t` on a neighborhood of `t₀`,
and `g'` has derivative `g''` at `t₀`, then for every `τ ∉ {0, 1}`, the exact `O(h)` and `O(h²)`
snapshot divided differences converge as `h → 0` (`h ≠ 0`) to `g' t₀` and `g''`.
-/

lemma first_divided_diff_tendsto {g : ℝ → ℝ} {t₀ g'₀ : ℝ}
    (hg0 : g t₀ = 0) (hd : HasDerivAt g g'₀ t₀) :
    Tendsto (fun h : ℝ => g (t₀ + h) / h) (𝓝[≠] (0 : ℝ)) (𝓝 g'₀) := by
  have hslope := hasDerivAt_iff_tendsto_slope_zero.mp hd
  refine hslope.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with h _
  simp [hg0, smul_eq_mul, div_eq_inv_mul]

lemma second_divided_diff_tendsto {g g' : ℝ → ℝ} {t₀ g'' : ℝ} {τ : ℝ}
    (hτ0 : τ ≠ 0) (hτ1 : τ ≠ 1) (hg0 : g t₀ = 0)
    (hderiv_nhds : ∀ᶠ t in 𝓝 t₀, HasDerivAt g (g' t) t)
    (hd2 : HasDerivAt g' g'' t₀) :
    Tendsto
      (fun h : ℝ => (2 / (τ * (τ - 1) * h ^ 2)) * (g (t₀ + τ * h) - τ * g (t₀ + h)))
      (𝓝[≠] (0 : ℝ)) (𝓝 g'') := by
  rw [Metric.tendsto_nhds]
  intro ε hε
  have hτ_abs_pos : 0 < |τ| := abs_pos.mpr hτ0
  have hτ1_abs_pos : 0 < |τ - 1| := abs_pos.mpr (sub_ne_zero.mpr hτ1)
  have hC_pos : 0 < 2 * (|τ| + 1) / |τ - 1| := by positivity
  set η : ℝ := ε / (2 * (|τ| + 1) / |τ - 1|) with hη_def
  have hη_pos : 0 < η := div_pos hε hC_pos
  -- From `HasDerivAt g' g'' t₀`, get `δ₁ > 0` where `|g'(t₀ + r) - g'(t₀) - r * g''| ≤ (η/2) * |r|`
  have hd2_lim := hasDerivAt_iff_tendsto_slope_zero.mp hd2
  rw [Metric.tendsto_nhds] at hd2_lim
  have hball1 := hd2_lim (η / 2) (half_pos hη_pos)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hball1
  obtain ⟨δ₁, hδ₁_pos, hδ₁⟩ := hball1
  -- From `hderiv_nhds`, get `δ₂ > 0` where `HasDerivAt g (g' t) t` on `ball t₀ δ₂`
  rw [Metric.eventually_nhds_iff] at hderiv_nhds
  obtain ⟨δ₂, hδ₂_pos, hδ₂⟩ := hderiv_nhds
  -- Choose `δ = min δ₁ δ₂ / (|τ| + 1) > 0` so both `t₀ + s` and `t₀ + τ*s` lie in both balls
  set δ : ℝ := min δ₁ δ₂ / (|τ| + 1) with hδ_def
  have hδ_pos : 0 < δ := div_pos (lt_min hδ₁_pos hδ₂_pos) (by linarith)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff]
  refine ⟨δ, hδ_pos, fun h hh_ball hh_ne => ?_⟩
  rw [Real.dist_eq, sub_zero] at hh_ball
  have hh_ne0 : h ≠ 0 := hh_ne
  have h_in_balls : ∀ s : ℝ, |s| ≤ |h| →
      |s| < δ₁ ∧ |s| < δ₂ ∧ |τ * s| < δ₁ ∧ |τ * s| < δ₂ := by
    intro s hs
    have hs_lt : |s| < δ := lt_of_le_of_lt hs hh_ball
    have h1 : |s| < min δ₁ δ₂ := by
      have hle : δ ≤ min δ₁ δ₂ := div_le_self (le_of_lt (lt_min hδ₁_pos hδ₂_pos)) (by linarith)
      exact lt_of_lt_of_le hs_lt hle
    have h2 : |τ * s| < min δ₁ δ₂ := by
      rw [abs_mul]
      calc |τ| * |s| ≤ (|τ| + 1) * |s| := by nlinarith [abs_nonneg s]
        _ < (|τ| + 1) * δ := mul_lt_mul_of_pos_left hs_lt (by linarith)
        _ = min δ₁ δ₂ := by rw [hδ_def]; field_simp [show |τ| + 1 ≠ 0 by linarith]
    exact ⟨lt_of_lt_of_le h1 (min_le_left _ _), lt_of_lt_of_le h1 (min_le_right _ _),
      lt_of_lt_of_le h2 (min_le_left _ _), lt_of_lt_of_le h2 (min_le_right _ _)⟩
  -- Auxiliary error function `ψ s = g (t₀ + τ*s) - τ * g (t₀ + s) - (1/2) * τ*(τ - 1) * g'' * s^2`
  let ψ : ℝ → ℝ := fun s =>
    g (t₀ + τ * s) - τ * g (t₀ + s) - (1 / 2 : ℝ) * τ * (τ - 1) * g'' * s ^ 2
  let ψ' : ℝ → ℝ := fun s =>
    τ * ((g' (t₀ + τ * s) - g' t₀ - (τ * s) * g'') - (g' (t₀ + s) - g' t₀ - s * g''))
  have hψ0 : ψ 0 = 0 := by simp [ψ, hg0]
  have hψ_deriv : ∀ s : ℝ, |s| ≤ |h| → HasDerivAt ψ (ψ' s) s := by
    intro s hs
    obtain ⟨_, hs2, _, hτs2⟩ := h_in_balls s hs
    have hg_τ : HasDerivAt g (g' (t₀ + τ * s)) (t₀ + τ * s) :=
      hδ₂ (by rw [Real.dist_eq, add_sub_cancel_left]; exact hτs2)
    have hg_1 : HasDerivAt g (g' (t₀ + s)) (t₀ + s) :=
      hδ₂ (by rw [Real.dist_eq, add_sub_cancel_left]; exact hs2)
    have hcomp1 : HasDerivAt (fun r => g (t₀ + τ * r)) (g' (t₀ + τ * s) * τ) s := by
      have hlin : HasDerivAt (fun r => t₀ + τ * r) τ s := by
        simpa using (hasDerivAt_id s).const_mul τ |>.const_add t₀
      exact hg_τ.comp s hlin
    have hcomp2 : HasDerivAt (fun r => τ * g (t₀ + r)) (τ * g' (t₀ + s)) s := by
      have hlin : HasDerivAt (fun r => t₀ + r) 1 s := by
        simpa using (hasDerivAt_id s).const_add t₀
      simpa using (hg_1.comp s hlin).const_mul τ
    have hquad : HasDerivAt (fun r => (1 / 2 : ℝ) * τ * (τ - 1) * g'' * r ^ 2)
        ((1 / 2 : ℝ) * τ * (τ - 1) * g'' * (2 * s)) s := by
      simpa using (hasDerivAt_pow 2 s).const_mul ((1 / 2 : ℝ) * τ * (τ - 1) * g'')
    have htot := (hcomp1.sub hcomp2).sub hquad
    convert htot using 1
    dsimp only [ψ']
    ring
  have hg'_bound : ∀ r : ℝ, |r| < δ₁ → |g' (t₀ + r) - g' t₀ - r * g''| ≤ (η / 2) * |r| := by
    intro r hr
    by_cases hr0 : r = 0
    · subst hr0; simp
    · have hspec := hδ₁ (by rw [Real.dist_eq, sub_zero]; exact hr) hr0
      rw [Real.dist_eq, smul_eq_mul] at hspec
      have hrew : r⁻¹ * (g' (t₀ + r) - g' t₀) - g'' = (g' (t₀ + r) - g' t₀ - r * g'') / r := by
        field_simp [hr0]
      rw [hrew, abs_div] at hspec
      exact le_of_lt ((div_lt_iff₀ (abs_pos.mpr hr0)).mp hspec)
  have hψ'_bound : ∀ s : ℝ, |s| ≤ |h| → |ψ' s| ≤ (η / 2) * |τ| * (|τ| + 1) * |s| := by
    intro s hs
    obtain ⟨hs1, _, hτs1, _⟩ := h_in_balls s hs
    have b1 := hg'_bound (τ * s) hτs1
    have b2 := hg'_bound s hs1
    dsimp only [ψ']
    rw [abs_mul]
    calc |τ| * |(g' (t₀ + τ * s) - g' t₀ - τ * s * g'') - (g' (t₀ + s) - g' t₀ - s * g'')|
        ≤ |τ| * (|g' (t₀ + τ * s) - g' t₀ - τ * s * g''| + |g' (t₀ + s) - g' t₀ - s * g''|) :=
          mul_le_mul_of_nonneg_left (abs_sub _ _) (abs_nonneg _)
      _ ≤ |τ| * ((η / 2) * |τ * s| + (η / 2) * |s|) :=
          mul_le_mul_of_nonneg_left (add_le_add b1 b2) (abs_nonneg _)
      _ = (η / 2) * |τ| * (|τ| + 1) * |s| := by rw [abs_mul]; ring
  -- Apply Lagrange MVT to `ψ` between `0` and `h`
  have hψ_bound : |ψ h| ≤ (η / 2) * |τ| * (|τ| + 1) * h ^ 2 := by
    rcases lt_or_gt_of_ne hh_ne0 with hneg | hpos
    · have hcont : ContinuousOn ψ (Set.Icc h 0) := fun s hs =>
        (hψ_deriv s (by rw [abs_of_nonpos hs.2, abs_of_neg hneg]; linarith [hs.1])).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo h 0, HasDerivAt ψ (ψ' s) s := fun s hs =>
        hψ_deriv s (by rw [abs_of_neg hs.2, abs_of_neg hneg]; linarith [hs.1])
      obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope ψ ψ' hneg hcont hdiff
      have hψh : ψ h = ψ' c * h := by
        rw [hψ0, zero_sub] at hslope
        have hne : (0 : ℝ) - h ≠ 0 := by linarith
        have := (eq_div_iff hne).mp hslope
        linarith
      have hcle : |c| ≤ |h| := by rw [abs_of_neg hc.2, abs_of_neg hneg]; linarith [hc.1]
      rw [hψh, abs_mul]
      calc |ψ' c| * |h| ≤ ((η / 2) * |τ| * (|τ| + 1) * |c|) * |h| :=
            mul_le_mul_of_nonneg_right (hψ'_bound c hcle) (abs_nonneg _)
        _ ≤ ((η / 2) * |τ| * (|τ| + 1) * |h|) * |h| := by
            have hfac : 0 ≤ (η / 2) * |τ| * (|τ| + 1) := by positivity
            exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hcle hfac) (abs_nonneg h)
        _ = (η / 2) * |τ| * (|τ| + 1) * h ^ 2 := by rw [mul_assoc, ← sq, sq_abs]
    · have hcont : ContinuousOn ψ (Set.Icc 0 h) := fun s hs =>
        (hψ_deriv s (by rw [abs_of_nonneg hs.1, abs_of_pos hpos]; exact hs.2)).continuousAt.continuousWithinAt
      have hdiff : ∀ s ∈ Set.Ioo 0 h, HasDerivAt ψ (ψ' s) s := fun s hs =>
        hψ_deriv s (by rw [abs_of_pos hs.1, abs_of_pos hpos]; exact le_of_lt hs.2)
      obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope ψ ψ' hpos hcont hdiff
      have hψh : ψ h = ψ' c * h := by
        rw [hψ0, sub_zero, sub_zero] at hslope
        have := (eq_div_iff hh_ne0).mp hslope
        linarith
      have hcle : |c| ≤ |h| := by rw [abs_of_pos hc.1, abs_of_pos hpos]; exact le_of_lt hc.2
      rw [hψh, abs_mul]
      calc |ψ' c| * |h| ≤ ((η / 2) * |τ| * (|τ| + 1) * |c|) * |h| :=
            mul_le_mul_of_nonneg_right (hψ'_bound c hcle) (abs_nonneg _)
        _ ≤ ((η / 2) * |τ| * (|τ| + 1) * |h|) * |h| := by
            have hfac : 0 ≤ (η / 2) * |τ| * (|τ| + 1) := by positivity
            exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hcle hfac) (abs_nonneg h)
        _ = (η / 2) * |τ| * (|τ| + 1) * h ^ 2 := by rw [mul_assoc, ← sq, sq_abs]
  -- Convert `|ψ h|` bound into the exact divided-difference distance `< ε`
  rw [Real.dist_eq]
  have hden_ne : τ * (τ - 1) * h ^ 2 ≠ 0 := by
    exact mul_ne_zero (mul_ne_zero hτ0 (sub_ne_zero.mpr hτ1)) (pow_ne_zero 2 hh_ne0)
  have hrew : 2 / (τ * (τ - 1) * h ^ 2) * (g (t₀ + τ * h) - τ * g (t₀ + h)) - g'' =
      2 * ψ h / (τ * (τ - 1) * h ^ 2) := by
    dsimp only [ψ]
    field_simp [hden_ne]
  rw [hrew, abs_div, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hden_abs : |τ * (τ - 1) * h ^ 2| = |τ| * |τ - 1| * h ^ 2 := by
    rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg h)]
  rw [hden_abs]
  have hden_pos : 0 < |τ| * |τ - 1| * h ^ 2 := by positivity
  rw [div_lt_iff₀ hden_pos]
  have hhalf_eq : η * (|τ| + 1) / |τ - 1| = ε / 2 := by
    rw [hη_def]
    field_simp [ne_of_gt hτ1_abs_pos, show |τ| + 1 ≠ 0 by linarith]
  have hcalc : 2 * ((η / 2) * |τ| * (|τ| + 1) * h ^ 2) = (ε / 2) * (|τ| * |τ - 1| * h ^ 2) := by
    have : η * (|τ| + 1) = (ε / 2) * |τ - 1| := by
      have := (div_eq_iff (ne_of_gt hτ1_abs_pos)).mp hhalf_eq
      linarith
    calc 2 * ((η / 2) * |τ| * (|τ| + 1) * h ^ 2) = (η * (|τ| + 1)) * (|τ| * h ^ 2) := by ring
      _ = ((ε / 2) * |τ - 1|) * (|τ| * h ^ 2) := by rw [this]
      _ = (ε / 2) * (|τ| * |τ - 1| * h ^ 2) := by ring
  calc 2 * |ψ h| ≤ 2 * ((η / 2) * |τ| * (|τ| + 1) * h ^ 2) := by linarith
    _ = (ε / 2) * (|τ| * |τ - 1| * h ^ 2) := hcalc
    _ < ε * (|τ| * |τ - 1| * h ^ 2) := by nlinarith

/-!
## 2. Exact Parametric Differentiation of the Logit-ODE RHS
-/

/-- Differentiating the parametric logit-ODE RHS
`ε ↦ (α_i + ε dα_i) - (ρ + ε dρ) f_i(u(ε))` at `ε = 0` yields the exact logit variational RHS
`dα_i - dρ f_i(u₀) - ρ (J_f(u₀) (P(u₀) w))_i`. -/
theorem hasDerivAt_param_logit_rhs {ρ dρ : ℝ} {α dα u₀ w : V → ℝ} {u_param : ℝ → V → ℝ}
    (hu0 : ∀ j, u_param 0 j = u₀ j)
    (hu_mem : ∀ j, 0 < u₀ j ∧ u₀ j < 1)
    (hw : ∀ j, HasDerivAt (fun ε => u_param ε j) (logVar u₀ j * w j) 0) (i : V) :
    HasDerivAt
      (fun ε => (α i + ε * dα i) - (ρ + ε * dρ) * G.diffRatio (u_param ε) i)
      (dα i - dρ * G.diffRatio u₀ i - ρ * G.mulJf u₀ (fun j => logVar u₀ j * w j) i) 0 := by
  have hu_at0 : ∀ j, 0 < u_param 0 j ∧ u_param 0 j < 1 := fun j => by rw [hu0 j]; exact hu_mem j
  have hf_deriv : HasDerivAt (fun ε => G.diffRatio (u_param ε) i)
      (G.mulJf u₀ (fun j => logVar u₀ j * w j) i) 0 := by
    have hd := G.hasDerivAt_diffRatio hu_at0 hw i
    have hfun : u_param 0 = u₀ := funext hu0
    rw [hfun] at hd
    exact hd
  have h1 : HasDerivAt (fun ε => α i + ε * dα i) (dα i) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (dα i)).const_add (α i)
  have h2 : HasDerivAt (fun ε => ρ + ε * dρ) dρ 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const dρ).const_add ρ
  have hprod := h2.mul hf_deriv
  have hsub := h1.sub hprod
  convert hsub using 1
  have hfun : u_param 0 = u₀ := funext hu0
  rw [hfun]
  ring

/-!
## 3. Exact Logit Variational ODE & End-to-End Bridge to `taylorMapKnown` / `taylorMapUnknown`
-/

/-- The logit variational ODE RHS for a directional parameter perturbation `(dρ, dα)` along a
base trajectory `u(t)`:
`w'_i(t) = dα_i - dρ f_i(u(t)) - ρ (J_f(u(t)) (P(u(t)) w(t)))_i`. -/
def logitVarRHS (ρ dρ : ℝ) (dα : V → ℝ) (u_t w_t : V → ℝ) (i : V) : ℝ :=
  dα i - dρ * G.diffRatio u_t i - ρ * G.mulJf u_t (fun j => logVar u_t j * w_t j) i

/-- A curve `w : ℝ → V → ℝ` is the exact logit sensitivity along a base FKPP solution `u` on `I`
for perturbation `(dρ, dα)` with fixed baseline snapshot `u(t₀)` iff `w(t₀) = 0` and `w` solves
the logit variational ODE on `I`. -/
def IsLogitSensitivity (ρ dρ : ℝ) (dα : V → ℝ) (u w : ℝ → V → ℝ) (I : Set ℝ) (t₀ : ℝ) : Prop :=
  (∀ i, w t₀ i = 0) ∧
  (∀ t ∈ I, ∀ i, HasDerivAt (fun s => w s i) (G.logitVarRHS ρ dρ dα (u t) (w t) i) t)

/-- Product-rule helper: differentiating `s ↦ M(u(s)) (P(u(s)) w(s))` at `t₀` where `w(t₀) = 0`
eliminates derivatives of `M(u(s))` and `P(u(s))` identically! -/
lemma hasDerivAt_mulJf_logVar_at_zero {u w w' : ℝ → V → ℝ} {t₀ : ℝ}
    (hu_mem : ∀ j, 0 < u t₀ j ∧ u t₀ j < 1)
    (hu_cont : ∀ j, ContinuousAt (fun s => u s j) t₀)
    (hw0 : ∀ j, w t₀ j = 0)
    (hw_deriv : ∀ j, HasDerivAt (fun s => w s j) (w' t₀ j) t₀) (i : V) :
    HasDerivAt (fun s => G.mulJf (u s) (fun j => logVar (u s) j * w s j) i)
      (G.mulJf (u t₀) (fun j => logVar (u t₀) j * w' t₀ j) i) t₀ := by
  -- Rewrite `mulJf (u s) x i = ∑ j, (matM (u s) i j * (logVar (u s) j / logVar (u s) i)) * w s j`
  have heq : (fun s => G.mulJf (u s) (fun j => logVar (u s) j * w s j) i) =
      fun s => ∑ j : V, (G.matM (u s) i j * logVar (u s) j / logVar (u s) i) * w s j := by
    funext s
    unfold mulJf
    rw [G.mulM_eq_sum_matM, Finset.sum_div]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [heq]
  have hterm : ∀ j ∈ (Finset.univ : Finset V),
      HasDerivAt
        (fun s => (G.matM (u s) i j * logVar (u s) j / logVar (u s) i) * w s j)
        ((G.matM (u t₀) i j * logVar (u t₀) j / logVar (u t₀) i) * w' t₀ j) t₀ := by
    intro j _
    -- Continuity of the coefficient `c(s) = matM (u s) i j * logVar (u s) j / logVar (u s) i` at `t₀`
    have hlogVar_cont : ∀ k, ContinuousAt (fun s => logVar (u s) k) t₀ := fun k =>
      (hu_cont k).mul (continuousAt_const.sub (hu_cont k))
    have hlap_cont : ContinuousAt (fun s => G.lap (u s) i) t₀ := by
      unfold lap
      have hterm_c : ∀ k : V, ContinuousAt (fun s => G.W i k * (u s i - u s k)) t₀ := fun k =>
        continuousAt_const.mul ((hu_cont i).sub (hu_cont k))
      have hfin : ∀ S : Finset V, ContinuousAt (fun s => ∑ k ∈ S, G.W i k * (u s i - u s k)) t₀ := by
        intro S
        induction S using Finset.induction_on with
        | empty => simpa using continuousAt_const
        | insert a s ha ih =>
          have heq_ins : (fun t => ∑ k ∈ insert a s, G.W i k * (u t i - u t k)) =
              fun t => G.W i a * (u t i - u t a) + ∑ k ∈ s, G.W i k * (u t i - u t k) := by
            funext t; exact Finset.sum_insert ha
          rw [heq_ins]
          exact (hterm_c a).add ih
      exact hfin Finset.univ
    have hmatM_cont : ContinuousAt (fun s => G.matM (u s) i j) t₀ := by
      unfold matM
      by_cases hij : i = j
      · simp only [hij, ↓reduceIte]
        have hpi : logVar (u t₀) j ≠ 0 := ne_of_gt (logVar_pos hu_mem j)
        refine continuousAt_const.sub ?_
        have hratio : ContinuousAt (fun s => (1 - 2 * u s j) / logVar (u s) j) t₀ :=
          (continuousAt_const.sub (continuousAt_const.mul (hu_cont j))).div (hlogVar_cont j) hpi
        have hlap_j : ContinuousAt (fun s => G.lap (u s) j) t₀ := by rw [← hij]; exact hlap_cont
        exact hratio.mul hlap_j
      · simp only [hij, ↓reduceIte]
        exact continuousAt_const
    have hcoeff_cont : ContinuousAt
        (fun s => G.matM (u s) i j * logVar (u s) j / logVar (u s) i) t₀ :=
      (hmatM_cont.mul (hlogVar_cont j)).div (hlogVar_cont i) (ne_of_gt (logVar_pos hu_mem i))
    -- Use `HasDerivAt` of `c(s) * w(s)` when `w(t₀) = 0` and `c` is continuous at `t₀`!
    rw [hasDerivAt_iff_tendsto_slope_zero]
    have h1 := hasDerivAt_iff_tendsto_slope_zero.mp (hw_deriv j)
    have h2 : Tendsto (fun h => G.matM (u (t₀ + h)) i j * logVar (u (t₀ + h)) j / logVar (u (t₀ + h)) i)
        (𝓝[≠] (0 : ℝ)) (𝓝 (G.matM (u t₀) i j * logVar (u t₀) j / logVar (u t₀) i)) := by
      have hcont_add : Continuous (fun h : ℝ => t₀ + h) := by fun_prop
      have hadd : Tendsto (fun h : ℝ => t₀ + h) (𝓝[≠] (0 : ℝ)) (𝓝 t₀) := by
        have ht := (hcont_add.tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := ({0}ᶜ : Set ℝ)))
        simpa using ht
      exact hcoeff_cont.tendsto.comp hadd
    have hprod := h2.mul h1
    refine hprod.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with h _
    simp [hw0 j, smul_eq_mul]
    ring
  have hsum := HasDerivAt.fun_sum hterm
  convert hsum using 1
  unfold mulJf
  rw [G.mulM_eq_sum_matM, Finset.sum_div]
  refine Finset.sum_congr rfl (fun j _ => by ring)

/-- **End-to-End First & Second Derivatives of the True ODE Logit Sensitivity at `t₀`.**
Along any actual connectome Fisher–KPP solution `u` on a neighborhood of `t₀`, the true logit
sensitivity `w(t)` has:
1. `w'(t₀) = (taylorMapKnown ρ (u t₀) (fkppRHS ρ α (u t₀)) (dρ, dα)).1`, and
2. `w''(t₀) = (taylorMapKnown ρ (u t₀) (fkppRHS ρ α (u t₀)) (dρ, dα)).2`. -/
theorem logitSensitivity_first_and_second_deriv_at_t0
    {ρ dρ : ℝ} {α dα : V → ℝ} {u w : ℝ → V → ℝ} {I : Set ℝ} {t₀ : ℝ}
    (ht₀ : t₀ ∈ interior I)
    (hsol : G.IsFKPPSolution ρ α u I)
    (hsens : G.IsLogitSensitivity ρ dρ dα u w I t₀) (i : V) :
    let u₀ := u t₀
    let udot₀ := G.fkppRHS ρ α u₀
    G.logitVarRHS ρ dρ dα (u t₀) (w t₀) i = (G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).1 i ∧
    HasDerivAt (fun s => G.logitVarRHS ρ dρ dα (u s) (w s) i)
      ((G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).2 i) t₀ := by
  intro u₀ udot₀
  have ht₀I : t₀ ∈ I := interior_subset ht₀
  have hw0 := hsens.1
  have hu_mem := hsol.1 t₀ ht₀I
  have hu_deriv := hsol.2 t₀ ht₀I
  have hu_cont : ∀ j, ContinuousAt (fun s => u s j) t₀ := fun j => (hu_deriv j).continuousAt
  -- Value of first derivative at t₀ (the ρ-term vanishes since w(t₀) = 0)
  have h1 : ∀ j, G.logitVarRHS ρ dρ dα (u t₀) (w t₀) j = dα j - dρ * G.diffRatio u₀ j := by
    intro j
    unfold logitVarRHS mulJf mulM lap
    simp [hw0, u₀]
  refine ⟨h1 i, ?_⟩
  -- Differentiate `s ↦ dα i - dρ * diffRatio (u s) i - ρ * mulJf (u s) (logVar (u s) * w s) i` at `t₀`
  have hd_f : HasDerivAt (fun s => G.diffRatio (u s) i) (G.mulJf u₀ udot₀ i) t₀ :=
    G.hasDerivAt_diffRatio hu_mem hu_deriv i
  have hw_deriv : ∀ j, HasDerivAt (fun s => w s j) (dα j - dρ * G.diffRatio u₀ j) t₀ := fun j => by
    have hd := hsens.2 t₀ ht₀I j
    rw [h1 j] at hd
    exact hd
  have hd_jf := G.hasDerivAt_mulJf_logVar_at_zero (w' := fun _ j => dα j - dρ * G.diffRatio u₀ j)
    hu_mem hu_cont hw0 hw_deriv i
  have htot : HasDerivAt
      (fun s => dα i - dρ * G.diffRatio (u s) i - ρ * G.mulJf (u s) (fun j => logVar (u s) j * w s j) i)
      (0 - dρ * G.mulJf u₀ udot₀ i - ρ * G.mulJf u₀ (fun j => logVar u₀ j * (dα j - dρ * G.diffRatio u₀ j)) i) t₀ :=
    ((hasDerivAt_const t₀ (dα i)).fun_sub (hd_f.const_mul dρ)).fun_sub (hd_jf.const_mul ρ)
  have hval : 0 - dρ * G.mulJf u₀ udot₀ i -
      ρ * G.mulJf u₀ (fun j => logVar u₀ j * (dα j - dρ * G.diffRatio u₀ j)) i =
      (G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).2 i := by
    dsimp only [taylorMapKnown, mulJf]
    have hsplit : (fun j => logVar u₀ j * (dα j - dρ * G.diffRatio u₀ j)) =
        (fun j => logVar u₀ j * dα j - dρ * (logVar u₀ j * G.diffRatio u₀ j)) := by
      funext j; ring
    rw [hsplit, G.mulM_sub, G.mulM_smul]
    ring
  rw [hval] at htot
  change HasDerivAt
    (fun s => dα i - dρ * G.diffRatio (u s) i - ρ * G.mulJf (u s) (fun j => logVar (u s) j * w s j) i)
    ((G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).2 i) t₀
  exact htot

/-- **Theorem (End-to-End Convergence of True Finite-Interval `m = 3` Known-Time Snapshot
Sensitivities to `taylorMapKnown`).**
Closes the formalization bridge between the actual ODE flow `IsFKPPSolution` and the algebraic
rank operator `taylorMapKnown`: for every `τ ∉ {0, 1}`, the rescaled `O(h)` and `O(h²)` divided
differences of the true logit sensitivities `(w(t₀ + h), w(t₀ + τ h))` converge as `h → 0`
to `G.taylorMapKnown ρ (u t₀) (G.fkppRHS ρ α (u t₀)) (dρ, dα)`. -/
theorem true_snapshot_divided_diff_tendsto_taylorMapKnown
    {ρ dρ : ℝ} {α dα : V → ℝ} {u w : ℝ → V → ℝ} {I : Set ℝ} {t₀ τ : ℝ}
    (ht₀ : t₀ ∈ interior I) (hτ0 : τ ≠ 0) (hτ1 : τ ≠ 1)
    (hsol : G.IsFKPPSolution ρ α u I)
    (hsens : G.IsLogitSensitivity ρ dρ dα u w I t₀) (i : V) :
    let u₀ := u t₀
    let udot₀ := G.fkppRHS ρ α u₀
    Tendsto (fun h : ℝ => w (t₀ + h) i / h) (𝓝[≠] (0 : ℝ))
      (𝓝 ((G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).1 i)) ∧
    Tendsto (fun h : ℝ => (2 / (τ * (τ - 1) * h ^ 2)) * (w (t₀ + τ * h) i - τ * w (t₀ + h) i))
      (𝓝[≠] (0 : ℝ))
      (𝓝 ((G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).2 i)) := by
  intro u₀ udot₀
  obtain ⟨h1, h2⟩ := G.logitSensitivity_first_and_second_deriv_at_t0 ht₀ hsol hsens i
  have ht₀I : t₀ ∈ I := interior_subset ht₀
  have hd_t₀ : HasDerivAt (fun s => w s i) ((G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)).1 i) t₀ := by
    rw [← h1]; exact hsens.2 t₀ ht₀I i
  have hderiv_nhds : ∀ᶠ t in 𝓝 t₀,
      HasDerivAt (fun s => w s i) (G.logitVarRHS ρ dρ dα (u t) (w t) i) t := by
    filter_upwards [mem_interior_iff_mem_nhds.mp ht₀] with t ht
    exact hsens.2 t ht i
  exact ⟨first_divided_diff_tendsto (g := fun s => w s i) (hsens.1 i) hd_t₀,
    second_divided_diff_tendsto (g := fun s => w s i)
      (g' := fun s => G.logitVarRHS ρ dρ dα (u s) (w s) i) hτ0 hτ1 (hsens.1 i) hderiv_nhds h2⟩

/-- **Theorem (End-to-End Convergence for `m = 3` Unknown Scan-Interval Ratio `τ`).**
Adding the true `τ`-perturbation sensitivity `dτ · (τ(τ - 1) h / 2) · (∂_τ logit(u_i(t₀ + τ h)))`
(with `∂_τ logit(u_i(t₀ + τ h)) = h · z'_i(t₀ + τ h)`) to the second divided-difference block
converges as `h → 0` to `G.taylorMapUnknown ρ (u t₀) (G.fkppRHS ρ α (u t₀)) (dρ, dα, dτ)`. -/
theorem true_snapshot_divided_diff_tendsto_taylorMapUnknown
    {ρ dρ dτ : ℝ} {α dα : V → ℝ} {u w : ℝ → V → ℝ} {I : Set ℝ} {t₀ τ : ℝ}
    (ht₀ : t₀ ∈ interior I) (hτ0 : τ ≠ 0) (hτ1 : τ ≠ 1)
    (hsol : G.IsFKPPSolution ρ α u I)
    (hsens : G.IsLogitSensitivity ρ dρ dα u w I t₀) (i : V) :
    let u₀ := u t₀
    let udot₀ := G.fkppRHS ρ α u₀
    Tendsto
      (fun h : ℝ =>
        (2 / (τ * (τ - 1) * h ^ 2)) * (w (t₀ + τ * h) i - τ * w (t₀ + h) i)
          + dτ * (α i - ρ * G.diffRatio (u (t₀ + τ * h)) i))
      (𝓝[≠] (0 : ℝ))
      (𝓝 ((G.taylorMapUnknown ρ u₀ udot₀ (dρ, dα, dτ)).2 i)) := by
  intro u₀ udot₀
  have hknown := (G.true_snapshot_divided_diff_tendsto_taylorMapKnown ht₀ hτ0 hτ1 hsol hsens i).2
  have ht₀I : t₀ ∈ I := interior_subset ht₀
  have hu_mem := hsol.1 t₀ ht₀I
  have hu_cont : ∀ j, ContinuousAt (fun s => u s j) t₀ := fun j => (hsol.2 t₀ ht₀I j).continuousAt
  -- Continuity of `s ↦ α i - ρ * diffRatio (u s) i` at `t₀`
  have hf_cont : ContinuousAt (fun s => G.diffRatio (u s) i) t₀ := by
    unfold diffRatio
    have hlap_c : ContinuousAt (fun s => G.lap (u s) i) t₀ := by
      unfold lap
      have hterm_c : ∀ j : V, ContinuousAt (fun s => G.W i j * (u s i - u s j)) t₀ := fun j =>
        continuousAt_const.mul ((hu_cont i).sub (hu_cont j))
      have hfin : ∀ S : Finset V, ContinuousAt (fun s => ∑ j ∈ S, G.W i j * (u s i - u s j)) t₀ := by
        intro S
        induction S using Finset.induction_on with
        | empty => simpa using continuousAt_const
        | insert a s ha ih =>
          have heq_ins : (fun t => ∑ j ∈ insert a s, G.W i j * (u t i - u t j)) =
              fun t => G.W i a * (u t i - u t a) + ∑ j ∈ s, G.W i j * (u t i - u t j) := by
            funext t; exact Finset.sum_insert ha
          rw [heq_ins]
          exact (hterm_c a).add ih
      exact hfin Finset.univ
    have hp_c : ContinuousAt (fun s => logVar (u s) i) t₀ :=
      (hu_cont i).mul (continuousAt_const.sub (hu_cont i))
    exact hlap_c.div hp_c (ne_of_gt (logVar_pos hu_mem i))
  have hzdot_cont : ContinuousAt (fun s => α i - ρ * G.diffRatio (u s) i) t₀ :=
    continuousAt_const.sub (continuousAt_const.mul hf_cont)
  have hcont_add : Continuous (fun h : ℝ => t₀ + τ * h) := by fun_prop
  have hadd : Tendsto (fun h : ℝ => t₀ + τ * h) (𝓝[≠] (0 : ℝ)) (𝓝 t₀) := by
    have ht := (hcont_add.tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := ({0}ᶜ : Set ℝ)))
    simpa using ht
  have htau_lim : Tendsto (fun h : ℝ => dτ * (α i - ρ * G.diffRatio (u (t₀ + τ * h)) i))
      (𝓝[≠] (0 : ℝ)) (𝓝 (dτ * (udot₀ i / logVar u₀ i))) := by
    have hval : α i - ρ * G.diffRatio u₀ i = udot₀ i / logVar u₀ i := by
      have hp : logVar u₀ i ≠ 0 := ne_of_gt (logVar_pos hu_mem i)
      dsimp only [udot₀, fkppRHS, diffRatio]
      field_simp [hp]
      ring
    rw [← hval]
    exact (hzdot_cont.tendsto.comp hadd).const_mul dτ
  simpa [taylorMapUnknown] using hknown.add htau_lim

/-!
## 4. Exact `u`-Space Schur-Shifted Variational Bridge (for the Cramér–Rao Lower Bound)

In `u`-space, the Fisher Information Schur complement for `ρ` eliminating `α` shifts the `ρ`-column
`y_ρ(t)` by `Y_α(t) f(u₀)`. We prove directly from the `u`-space variational ODEs that the shifted
column `c(t) = y_ρ(t) + y_f(t)` satisfies `c(t₀) = 0`, `c'(t₀) = 0`, and `c''(t₀) = -M(u₀) udot₀`!
-/

/-- Linearized `u`-space Jacobian action `(A(u) y)_i = -ρ (L y)_i + α_i (1 - 2 u_i) y_i`. -/
def linJacU (ρ : ℝ) (α u y : V → ℝ) (i : V) : ℝ :=
  -ρ * G.lap y i + α i * (1 - 2 * u i) * y i

/-- **Exact `u`-Space Schur-Shift Second Derivative (`c''(t₀) = -M(u₀) udot₀`).**
Given the `u`-space variational sensitivities `y_ρ` (solving `y_ρ' = A(u) y_ρ - L u`) and
`y_f = Y_α f(u₀)` (solving `y_f' = A(u) y_f + P(u) f(u₀)`), their sum `c = y_ρ + y_f` vanishes
to first order at `t₀` and has exact second derivative `-M(u₀) udot₀` at `t₀`! -/
theorem u_space_schur_shift_second_deriv
    {ρ : ℝ} {α : V → ℝ} {u yρ yf : ℝ → V → ℝ} {I : Set ℝ} {t₀ : ℝ}
    (ht₀ : t₀ ∈ interior I)
    (hsol : G.IsFKPPSolution ρ α u I)
    (hyρ0 : ∀ j, yρ t₀ j = 0) (hyf0 : ∀ j, yf t₀ j = 0)
    (hyρ_ode : ∀ t ∈ I, ∀ j, HasDerivAt (fun s => yρ s j) (G.linJacU ρ α (u t) (yρ t) j - G.lap (u t) j) t)
    (hyf_ode : ∀ t ∈ I, ∀ j, HasDerivAt (fun s => yf s j)
      (G.linJacU ρ α (u t) (yf t) j + logVar (u t) j * G.diffRatio (u t₀) j) t)
    (i : V) :
    let u₀ := u t₀
    let udot₀ := G.fkppRHS ρ α u₀
    let c' : ℝ → V → ℝ := fun t j =>
      G.linJacU ρ α (u t) (fun k => yρ t k + yf t k) j - G.lap (u t) j +
      logVar (u t) j * G.diffRatio u₀ j
    (∀ j, yρ t₀ j + yf t₀ j = 0) ∧
    (∀ j, c' t₀ j = 0) ∧
    HasDerivAt (fun s => c' s i) (-G.mulM u₀ udot₀ i) t₀ := by
  intro u₀ udot₀ c'
  have ht₀I : t₀ ∈ I := interior_subset ht₀
  have hu_mem := hsol.1 t₀ ht₀I
  have hu_deriv := hsol.2 t₀ ht₀I
  have hc0 : ∀ j, yρ t₀ j + yf t₀ j = 0 := fun j => by rw [hyρ0 j, hyf0 j, add_zero]
  have hlin0 : ∀ j, G.linJacU ρ α u₀ (fun k => yρ t₀ k + yf t₀ k) j = 0 := fun j => by
    unfold linJacU lap
    simp [hc0]
  have hc'0 : ∀ j, c' t₀ j = 0 := fun j => by
    dsimp only [c']
    rw [hlin0 j]
    have hp : logVar u₀ j ≠ 0 := ne_of_gt (logVar_pos hu_mem j)
    unfold diffRatio
    field_simp [hp]
    ring
  refine ⟨hc0, hc'0, ?_⟩
  -- Differentiate `c' s i` at `t₀`: `c(t₀) = 0` and `c'(t₀) = 0`, so `d/dt (linJacU (u s) (c s) i) = 0`!
  have hc_deriv0 : ∀ j, HasDerivAt (fun s => yρ s j + yf s j) 0 t₀ := fun j => by
    have hsum := (hyρ_ode t₀ ht₀I j).add (hyf_ode t₀ ht₀I j)
    have hlap_yρ : G.lap (yρ t₀) j = 0 := by simp [lap, hyρ0]
    have hlap_yf : G.lap (yf t₀) j = 0 := by simp [lap, hyf0]
    have hval : G.linJacU ρ α u₀ (yρ t₀) j - G.lap u₀ j +
        (G.linJacU ρ α u₀ (yf t₀) j + logVar u₀ j * G.diffRatio u₀ j) = 0 := by
      have hp : logVar u₀ j ≠ 0 := ne_of_gt (logVar_pos hu_mem j)
      unfold linJacU diffRatio
      rw [hlap_yρ, hlap_yf, hyρ0 j, hyf0 j]
      field_simp [hp]
      ring
    rw [hval] at hsum
    exact hsum
  have hlin_deriv : HasDerivAt (fun s => G.linJacU ρ α (u s) (fun k => yρ s k + yf s k) i) 0 t₀ := by
    have hlap_c : HasDerivAt (fun s => G.lap (fun k => yρ s k + yf s k) i) 0 t₀ := by
      unfold lap
      have ht : ∀ j ∈ (Finset.univ : Finset V),
          HasDerivAt (fun s => G.W i j * ((yρ s i + yf s i) - (yρ s j + yf s j))) 0 t₀ := by
        intro j _
        simpa using ((hc_deriv0 i).sub (hc_deriv0 j)).const_mul (G.W i j)
      simpa using HasDerivAt.fun_sum ht
    have hdiag_c : HasDerivAt (fun s => α i * (1 - 2 * u s i) * (yρ s i + yf s i)) 0 t₀ := by
      have hcoef : HasDerivAt (fun s => α i * (1 - 2 * u s i)) (α i * (-2 * udot₀ i)) t₀ := by
        have h1 : HasDerivAt (fun s => 1 - 2 * u s i) (-(2 * udot₀ i)) t₀ := by
          simpa using ((hu_deriv i).const_mul 2).const_sub (1 : ℝ)
        simpa [mul_neg] using h1.const_mul (α i)
      have hm := hcoef.fun_mul (hc_deriv0 i)
      have hzero : α i * (-2 * udot₀ i) * (yρ t₀ i + yf t₀ i) + α i * (1 - 2 * u t₀ i) * 0 = 0 := by
        rw [hc0 i]; ring
      rw [hzero] at hm
      exact hm
    have hadd := (hlap_c.const_mul (-ρ)).fun_add hdiag_c
    have hzero : -ρ * 0 + 0 = 0 := by ring
    rw [hzero] at hadd
    exact hadd
  have hlap_u : HasDerivAt (fun s => G.lap (u s) i) (G.lap udot₀ i) t₀ := by
    unfold lap
    have ht : ∀ j ∈ (Finset.univ : Finset V),
        HasDerivAt (fun s => G.W i j * (u s i - u s j)) (G.W i j * (udot₀ i - udot₀ j)) t₀ := by
      intro j _
      exact ((hu_deriv i).sub (hu_deriv j)).const_mul (G.W i j)
    simpa using HasDerivAt.fun_sum ht
  have hp_u : HasDerivAt (fun s => logVar (u s) i * G.diffRatio u₀ i)
      (((1 - 2 * u₀ i) * udot₀ i) * G.diffRatio u₀ i) t₀ := by
    have hlogv : HasDerivAt (fun s => logVar (u s) i) ((1 - 2 * u₀ i) * udot₀ i) t₀ := by
      unfold logVar
      have h1 : HasDerivAt (fun s => 1 - u s i) (-udot₀ i) t₀ := by
        simpa using (hu_deriv i).const_sub (1 : ℝ)
      convert (hu_deriv i).mul h1 using 1
      ring
    exact hlogv.mul_const (G.diffRatio u₀ i)
  have htot := (hlin_deriv.sub hlap_u).add hp_u
  convert htot using 1
  unfold mulM diffRatio
  ring

end ConnectomeGraph
end ConnectomeFKPP
end
