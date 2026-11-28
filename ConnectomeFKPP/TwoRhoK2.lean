import ConnectomeFKPP.EquitableDuals
import ConnectomeFKPP.SnapshotMonotonicity

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
# Arbitrary-`ρ` Two-Diffusivity (`0 ≤ ρ₁ < ρ₂`) `m = 3` Structure and Uniqueness on `K₂`

This module develops the structural machinery for arbitrary-`ρ` two-diffusivity finite-interval
`m = 3` injectivity (`0 ≤ ρ₁ < ρ₂`) on `K₂` and balanced 2-block equitable graphs:

1. **Exact Time-Scaling Reduction (`timeScale_isFKPPSolution`)**:
   On every graph `G`, rescaling time by `λ = ρ₁ / ρ₂ > 0` maps any `(ρ₂, α₂)` solution `v`
   to an exact `(ρ₁, λ α₂)` solution `ṽ(t) = v(t₁ + λ(t - t₁))` sharing the exact same
   diffusivity `ρ₁` and preserving the snapshot time ratio `(t₃ - t₂)/(t₂ - t₁)`.

2. **Unconditional Arbitrary-`ρ` Two-Diffusivity `m = 3` Uniqueness on the Antisymmetric
   Manifold (`BalancedEquitablePartition.antisymmetric_two_rho_m3_unique`)**:
   On every balanced 2-block equitable graph `G` (including `K₂`), no two distinct parameter
   pairs `(ρ₁, a₁)` and `(ρ₂, a₂)` with `0 ≤ ρ₁ < ρ₂` can agree at three known finite timestamps
   `t₁ < t₂ < t₃` along any non-stationary antisymmetric trajectory.

3. **2D Cooperative Quadrant-Barrier and Forbidden-Transition Laws (`coop2_no_Q1_to_Q2_return`)**:
   For any 2-node cooperative linear system `w' = A(t) w + H(t)` (`a₀₁, a₁₀ > 0`) with
   `w(a) = w(b) = 0` and `H ≢ 0`, the forcing `H` cannot stay in any single closed quadrant on
   `[a, b]`, nor can it transition from a diagonal quadrant (`Q₁` or `Q₃`) into an adjacent
   anti-diagonal quadrant (`Q₂` or `Q₄`) across a single coordinate sign change.

4. **Universal Adjoint Second-Derivative Identity (`adjoint_sensitivity_second_deriv`) &
   Opposite-Sign `β` Infinitesimal `m = 3` Injectivity on `K₂`**:
   On **every** connected graph `G`, for any adjoint solution `ψ' = -J(u) ψ` and constrained
   sensitivity `y` with `β = ρ α' - α`, the pairing `F(t) = ρ ⟨ψ(t), y(t)⟩` satisfies
   `F''(t) = ρ ⟨ψ(t), M(u(t)) (β ⊙ p(u(t)))⟩`. On `K₂`, initializing `ψ(t₁) = (1, -1)` yields
   strict convexity `F''(t) > 0` whenever `β₀ ≥ 0 ≥ β₁` (or vice versa), ruling out
   `y(t₁) = y(t₂) = y(t₃) = 0` unconditionally for all `ρ > 0` and all finite `t₁ < t₂ < t₃`.

5. **Equal-`β` Infinitesimal `m = 3` Injectivity & Logit-Sensitivity Contraction Bound on `K₂`
   (`k2_logit_sensitivity_lt_dt`, `k2_infinitesimal_m3_impossible_of_equal_beta`)**:
   On `K₂`, `M(u) p(u) = W₀₁ (u₀ - u₁)² (1, 1) ≥ 0` implies:
   * For every `ρ > 0`, the single-node logit sensitivity `W = ∂_{α₁} z` satisfies
     `0 < W₀(t) < t - t₁` and `0 < W₁(t) < t - t₁` for all `t > t₁`;
   * Whenever `β₀ = β₁ ≠ 0`, `y(t₁) = y(t₂) = y(t₃) = 0` is unconditionally impossible for all
     `ρ > 0`, unrestricted `α ∈ ℝ²`, and arbitrary finite `t₁ < t₂ < t₃`.
-/

/-! ### 0. Local Calculus Helpers -/

private lemma hasDerivAt_nonpos_of_ge_left' {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hge : ∀ s ∈ Set.Ico a t, f t ≤ f s) : f' ≤ 0 := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_left
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), h⁻¹ * (f (t + h) - f t) ≤ 0 := by
    filter_upwards [Ioo_mem_nhdsLT (show a - t < 0 by linarith)] with h hh
    have hmem : t + h ∈ Set.Ico a t := ⟨by linarith [hh.1], by linarith [hh.2]⟩
    have hsub : 0 ≤ f (t + h) - f t := sub_nonneg.mpr (hge (t + h) hmem)
    exact mul_nonpos_of_nonpos_of_nonneg (le_of_lt (inv_lt_zero.mpr hh.2)) hsub
  exact le_of_tendsto hlim hev

private lemma eventually_pos_right_of_hasDerivAt_pos' {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : 0 < f') :
    ∃ δ > 0, ∀ s ∈ Set.Ioo t (t + δ), 0 < f s := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_right
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Ioi 0), 0 < h⁻¹ * (f (t + h) - f t) :=
    hlim.eventually (Ioi_mem_nhds hf')
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  obtain ⟨δ, hδ, hprop⟩ := hev
  refine ⟨δ, hδ, fun s hs => ?_⟩
  have hmem : s - t ∈ Set.Ioi (0 : ℝ) := sub_pos.mpr hs.1
  have hdist : dist (s - t) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hmem]; linarith [hs.2]
  have hpos := hprop hdist hmem
  have hts : t + (s - t) = s := by ring
  rw [hts, hft, sub_zero] at hpos
  exact pos_of_mul_pos_right hpos (le_of_lt (inv_pos.mpr hmem))

private lemma exists_first_nonneg' {g : ℝ → ℝ} {a b : ℝ} (_hab : a ≤ b)
    (hg : ContinuousOn g (Set.Icc a b)) (hga : g a < 0) (hex : ∃ y ∈ Set.Icc a b, 0 ≤ g y) :
    ∃ t₀ ∈ Set.Ioc a b, g t₀ = 0 ∧ ∀ s ∈ Set.Ico a t₀, g s < 0 := by
  let S : Set ℝ := {t ∈ Set.Icc a b | 0 ≤ g t}
  have hS_ne : S.Nonempty := hex
  have hS_bdd : BddBelow S := ⟨a, fun t ht => ht.1.1⟩
  let t₀ : ℝ := sInf S
  have hS_closed : IsClosed S := by
    have h1 : S = Set.Icc a b ∩ g ⁻¹' Set.Ici 0 := by ext t; simp [S]
    rw [h1]
    exact hg.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have ht₀_mem : t₀ ∈ S := hS_closed.csInf_mem hS_ne hS_bdd
  have ht₀_gt : a < t₀ := lt_of_le_of_ne ht₀_mem.1.1 (fun heq => by rw [← heq] at ht₀_mem; linarith [ht₀_mem.2])
  have hlt : ∀ s ∈ Set.Ico a t₀, g s < 0 := by
    intro s hs
    by_contra hge; push Not at hge
    have hs_S : s ∈ S := ⟨⟨hs.1, le_trans (le_of_lt hs.2) ht₀_mem.1.2⟩, hge⟩
    linarith [csInf_le hS_bdd hs_S, hs.2]
  have hg_le : g t₀ ≤ 0 := by
    by_contra hpos; push Not at hpos
    have hev := (hg t₀ ht₀_mem.1).eventually (Ioi_mem_nhds hpos)
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hprop⟩ := hev
    let s := t₀ - min (δ / 2) ((t₀ - a) / 2)
    have hs_ge : a ≤ s := by dsimp only [s]; linarith [min_le_right (δ / 2) ((t₀ - a) / 2)]
    have hs_lt : s < t₀ := by dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr ht₀_gt))]
    have hs_dist : dist s t₀ < δ := by
      rw [Real.dist_eq, abs_lt]
      have h1 : min (δ / 2) ((t₀ - a) / 2) ≤ δ / 2 := min_le_left _ _
      dsimp only [s]; constructor <;> linarith
    have hs_pos : 0 < g s := hprop hs_dist ⟨hs_ge, le_trans (le_of_lt hs_lt) ht₀_mem.1.2⟩
    linarith [hlt s ⟨hs_ge, hs_lt⟩]
  exact ⟨t₀, ⟨ht₀_gt, ht₀_mem.1.2⟩, le_antisymm hg_le ht₀_mem.2, hlt⟩

/-! ### 1. Exact Time-Scaling Reduction (All Graphs `G`) -/

/-- **Exact Time-Scaling Symmetry**: If `v` solves connectome FKPP for `(ρ₂, α₂)` on
`Set.Icc t₁ t₃` and `λ > 0`, then `t ↦ v (t₁ + λ * (t - t₁))` solves connectome FKPP for
`(λ * ρ₂, fun i => λ * α₂ i)` on `Set.Icc t₁ (t₁ + (t₃ - t₁) / λ)`. -/
theorem timeScale_isFKPPSolution {ρ₂ lam : ℝ} (hlam : 0 < lam)
    {α₂ : V → ℝ} {v : ℝ → V → ℝ} {t₁ t₃ : ℝ}
    (hsol : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₃)) :
    G.IsFKPPSolution (lam * ρ₂) (fun i => lam * α₂ i)
      (fun t i => v (t₁ + lam * (t - t₁)) i) (Set.Icc t₁ (t₁ + (t₃ - t₁) / lam)) := by
  have hmap : ∀ t ∈ Set.Icc t₁ (t₁ + (t₃ - t₁) / lam), t₁ + lam * (t - t₁) ∈ Set.Icc t₁ t₃ := by
    intro t ht
    refine ⟨by nlinarith [ht.1], ?_⟩
    have hle : t - t₁ ≤ (t₃ - t₁) / lam := by linarith [ht.2]
    have hmul : lam * (t - t₁) ≤ t₃ - t₁ := by
      have := mul_le_mul_of_nonneg_left hle (le_of_lt hlam)
      rwa [mul_div_cancel₀ _ (ne_of_gt hlam)] at this
    linarith
  refine ⟨fun t ht i => hsol.1 _ (hmap t ht) i, ?_⟩
  intro t ht i
  have hinner : HasDerivAt (fun s => t₁ + lam * (s - t₁)) lam t := by
    have h1 : HasDerivAt (fun s => s - t₁) 1 t := (hasDerivAt_id t).sub_const t₁
    have h2 := h1.const_mul lam
    have h3 := h2.const_add t₁
    simpa [mul_one] using h3
  have hcomp := (hsol.2 _ (hmap t ht) i).comp t hinner
  have hrhs : G.fkppRHS ρ₂ α₂ (v (t₁ + lam * (t - t₁))) i * lam =
      G.fkppRHS (lam * ρ₂) (fun k => lam * α₂ k) (v (t₁ + lam * (t - t₁))) i := by
    unfold fkppRHS; ring
  simpa [Function.comp_def, hrhs] using hcomp

/-! ### 2. Unconditional Two-Diffusivity `m = 3` Uniqueness on the Antisymmetric Manifold -/

/-- A quadratic `h(z) = d * z * (1 - z) - c * (2 * z - 1)` with `c > 0` has opposite signs at
`0` and `1` and therefore has a unique root `x_* ∈ (0, 1)`, strictly positive on `(0, x_*)`
and strictly negative on `(x_*, 1)`, with strictly negative derivative at `x_*`. -/
private lemma antisym_diff_quad_unique_root {c d : ℝ} (hc : 0 < c) :
    ∃ xstar ∈ Set.Ioo (0 : ℝ) 1,
      (d * xstar * (1 - xstar) - c * (2 * xstar - 1) = 0) ∧
      (∀ z ∈ Set.Ioo (0 : ℝ) xstar, 0 < d * z * (1 - z) - c * (2 * z - 1)) ∧
      (∀ z ∈ Set.Ioo xstar (1 : ℝ), d * z * (1 - z) - c * (2 * z - 1) < 0) ∧
      (d * (1 - 2 * xstar) - 2 * c < 0) := by
  let h : ℝ → ℝ := fun z => d * z * (1 - z) - c * (2 * z - 1)
  have hh_cont : ContinuousOn h (Set.Icc 0 1) := by fun_prop
  have h0 : 0 < h 0 := by dsimp only [h]; linarith
  have h1 : h 1 < 0 := by dsimp only [h]; linarith
  have h0_mem : (0 : ℝ) ∈ Set.Icc (h 1) (h 0) := ⟨le_of_lt h1, le_of_lt h0⟩
  obtain ⟨xstar, hxstar_Icc, hxstar_eq⟩ := intermediate_value_Icc' (by norm_num : (0 : ℝ) ≤ 1) hh_cont h0_mem
  have hxstar_pos : 0 < xstar := lt_of_le_of_ne hxstar_Icc.1 (fun heq => by rw [← heq] at hxstar_eq; linarith)
  have hxstar_lt1 : xstar < 1 := lt_of_le_of_ne hxstar_Icc.2 (fun heq => by rw [heq] at hxstar_eq; linarith)
  have hfac : ∀ z : ℝ, h z = (z - xstar) * (-d * (z + xstar - 1) - 2 * c) := by
    intro z
    have hsub : h z = h z - h xstar := by rw [hxstar_eq, sub_zero]
    rw [hsub]; dsimp only [h]; ring
  have hL0 : -d * (0 + xstar - 1) - 2 * c < 0 := by
    have h0eq := hfac 0
    have hneg : 0 - xstar < 0 := by linarith
    nlinarith
  have hL1 : -d * (1 + xstar - 1) - 2 * c < 0 := by
    have h1eq := hfac 1
    have hpos : 0 < 1 - xstar := by linarith
    nlinarith
  have hL_neg : ∀ z ∈ Set.Icc (0 : ℝ) 1, -d * (z + xstar - 1) - 2 * c < 0 := by
    intro z hz
    have hcomb : -d * (z + xstar - 1) - 2 * c =
        (1 - z) * (-d * (0 + xstar - 1) - 2 * c) + z * (-d * (1 + xstar - 1) - 2 * c) := by ring
    rw [hcomb]
    rcases eq_or_lt_of_le hz.1 with rfl | hz0
    · simpa using hL0
    · rcases eq_or_lt_of_le hz.2 with rfl | hz1
      · simpa using hL1
      · nlinarith [mul_neg_of_pos_of_neg (sub_pos.mpr hz1) hL0, mul_neg_of_pos_of_neg hz0 hL1]
  refine ⟨xstar, ⟨hxstar_pos, hxstar_lt1⟩, hxstar_eq, ?_, ?_, ?_⟩
  · intro z hz
    rw [show d * z * (1 - z) - c * (2 * z - 1) = h z from rfl, hfac z]
    exact mul_pos_of_neg_of_neg (sub_neg.mpr hz.2)
      (hL_neg z ⟨le_of_lt hz.1, le_of_lt (lt_trans hz.2 hxstar_lt1)⟩)
  · intro z hz
    rw [show d * z * (1 - z) - c * (2 * z - 1) = h z from rfl, hfac z]
    exact mul_neg_of_pos_of_neg (sub_pos.mpr hz.1)
      (hL_neg z ⟨le_of_lt (lt_trans hxstar_pos hz.1), le_of_lt hz.2⟩)
  · have h := hL_neg xstar ⟨le_of_lt hxstar_pos, le_of_lt hxstar_lt1⟩
    linarith

/-- Core scalar 1D two-`ρ` `m = 3` impossibility for strictly increasing antisymmetric
solutions `x' = g₁(x)` and `y' = g₂(y)` on `[t₁, t₃]`. -/
private lemma antisym_scalar_two_rho_impossible_inc
    {c₁ c₂ a₁ a₂ : ℝ} (hc12 : c₁ < c₂)
    {x y : ℝ → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hx_mem : ∀ s ∈ Set.Icc t₁ t₃, 0 < x s ∧ x s < 1)
    (hx_ode : ∀ s ∈ Set.Icc t₁ t₃, HasDerivAt x (-c₁ * (2 * x s - 1) + a₁ * (x s * (1 - x s))) s)
    (hy_ode : ∀ s ∈ Set.Icc t₁ t₃, HasDerivAt y (-c₂ * (2 * y s - 1) + a₂ * (y s * (1 - y s))) s)
    (hx_inc : StrictMonoOn x (Set.Icc t₁ t₃))
    (hx_pos_vel : ∀ s ∈ Set.Icc t₁ t₃, 0 < -c₁ * (2 * x s - 1) + a₁ * (x s * (1 - x s)))
    (heq1 : x t₁ = y t₁) (heq2 : x t₂ = y t₂) (heq3 : x t₃ = y t₃) :
    False := by
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hm1 : t₁ ∈ Set.Icc t₁ t₃ := ⟨le_rfl, le_of_lt ht13⟩
  have hm2 : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  let g₁ : ℝ → ℝ := fun z => -c₁ * (2 * z - 1) + a₁ * (z * (1 - z))
  let g₂ : ℝ → ℝ := fun z => -c₂ * (2 * z - 1) + a₂ * (z * (1 - z))
  let h : ℝ → ℝ := fun z => (a₂ - a₁) * z * (1 - z) - (c₂ - c₁) * (2 * z - 1)
  have hdiff : ∀ z, g₂ z - g₁ z = h z := fun z => by dsimp only [g₁, g₂, h]; ring
  obtain ⟨xstar, hxstar_Ioo, hxstar_0, hpos_l, hneg_r, hderiv_neg⟩ :=
    antisym_diff_quad_unique_root (c := c₂ - c₁) (d := a₂ - a₁) (sub_pos.mpr hc12)
  have no_return : ∀ {a b : ℝ} {f f' : ℝ → ℝ}, a < b →
      (∀ s ∈ Set.Icc a b, HasDerivAt f (f' s) s) →
      f a = 0 → f b = 0 →
      (∃ δ > 0, ∀ s ∈ Set.Ioo a (a + δ), 0 < f s) →
      (∀ s ∈ Set.Ioc a b, f s = 0 → 0 < f' s) → False := by
    intro a b f f' hab hfd hfa hfb ⟨δ, hδ, hpos_r⟩ hpos_zero
    let a' : ℝ := a + min (δ / 2) ((b - a) / 2)
    have ha'_gt : a < a' := by
      dsimp only [a']; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr hab))]
    have ha'_lt : a' < b := by
      dsimp only [a']; linarith [min_le_right (δ / 2) ((b - a) / 2)]
    have ha'_lt_d : a' < a + δ := by
      dsimp only [a']; linarith [min_le_left (δ / 2) ((b - a) / 2)]
    have hfa'_pos : 0 < f a' := hpos_r a' ⟨ha'_gt, ha'_lt_d⟩
    have hf_cont : ContinuousOn (fun s => -f s) (Set.Icc a' b) := fun s hs =>
      (hfd s ⟨le_trans (le_of_lt ha'_gt) hs.1, hs.2⟩).neg.continuousAt.continuousWithinAt
    obtain ⟨t₀, ht₀_Ioc, ht₀_0, ht₀_lt⟩ := exists_first_nonneg' (le_of_lt ha'_lt) hf_cont
      (by linarith) ⟨b, Set.right_mem_Icc.mpr (le_of_lt ha'_lt), by linarith⟩
    have ht₀_ab : t₀ ∈ Set.Ioc a b := ⟨lt_trans ha'_gt ht₀_Ioc.1, ht₀_Ioc.2⟩
    have hft₀_0 : f t₀ = 0 := by linarith
    have hd_le : f' t₀ ≤ 0 := hasDerivAt_nonpos_of_ge_left' ht₀_Ioc.1
      (hfd t₀ ⟨le_of_lt ht₀_ab.1, ht₀_ab.2⟩) (fun s hs => by linarith [ht₀_lt s hs])
    linarith [hpos_zero t₀ ht₀_ab hft₀_0]
  rcases lt_trichotomy (x t₂) xstar with hlt | heq_xs | hgt
  · refine no_return (f := fun s => y s - x s)
      (f' := fun s => g₂ (y s) - g₁ (x s)) ht12
      (fun s hs => (hy_ode s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩).sub
        (hx_ode s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩))
      (by linarith) (by linarith) ?_ ?_
    · have h1_pos : 0 < g₂ (y t₁) - g₁ (x t₁) := by
        rw [← heq1, hdiff]
        exact hpos_l (x t₁) ⟨(hx_mem t₁ hm1).1, lt_trans (hx_inc hm1 hm2 ht12) hlt⟩
      exact eventually_pos_right_of_hasDerivAt_pos' (by linarith)
        ((hy_ode t₁ hm1).sub (hx_ode t₁ hm1)) h1_pos
    · intro s hs h0
      have hys : y s = x s := by linarith
      rw [hys, hdiff]
      have hs_Icc : s ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hs.1, le_trans hs.2 (le_of_lt ht23)⟩
      have hxs_le : x s ≤ x t₂ := by
        rcases eq_or_lt_of_le hs.2 with rfl | hslt
        · exact le_rfl
        · exact le_of_lt (hx_inc hs_Icc hm2 hslt)
      exact hpos_l (x s) ⟨(hx_mem s hs_Icc).1, lt_of_le_of_lt hxs_le hlt⟩
  · let d : ℝ → ℝ := fun s => x s - y s
    let d' : ℝ → ℝ := fun s => g₁ (x s) - g₂ (y s)
    have hd : ∀ s ∈ Set.Icc t₂ t₃, HasDerivAt d (d' s) s := fun s hs =>
      (hx_ode s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩).sub
        (hy_ode s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩)
    have hd'_at_t2 : d' t₂ = 0 := by
      dsimp only [d']; rw [← heq2]; linarith [hdiff (x t₂), heq_xs ▸ hxstar_0]
    have hg1_deriv : HasDerivAt g₁ (-2 * c₁ + a₁ * (1 - 2 * x t₂)) (x t₂) := by
      have h1 : HasDerivAt (fun z : ℝ => -c₁ * (2 * z - 1)) (-c₁ * 2) (x t₂) := by
        simpa using (((hasDerivAt_id (x t₂)).const_mul 2).sub_const 1).const_mul (-c₁)
      have h2 : HasDerivAt (fun z : ℝ => a₁ * (z * (1 - z))) (a₁ * (1 - 2 * x t₂)) (x t₂) := by
        have hp : HasDerivAt (fun z : ℝ => z * (1 - z)) (1 * (1 - x t₂) + x t₂ * (-1)) (x t₂) :=
          (hasDerivAt_id (x t₂)).mul ((hasDerivAt_id (x t₂)).const_sub 1)
        convert hp.const_mul a₁ using 1; ring
      convert h1.add h2 using 1; ring
    have hg2_deriv : HasDerivAt g₂ (-2 * c₂ + a₂ * (1 - 2 * y t₂)) (y t₂) := by
      have h1 : HasDerivAt (fun z : ℝ => -c₂ * (2 * z - 1)) (-c₂ * 2) (y t₂) := by
        simpa using (((hasDerivAt_id (y t₂)).const_mul 2).sub_const 1).const_mul (-c₂)
      have h2 : HasDerivAt (fun z : ℝ => a₂ * (z * (1 - z))) (a₂ * (1 - 2 * y t₂)) (y t₂) := by
        have hp : HasDerivAt (fun z : ℝ => z * (1 - z)) (1 * (1 - y t₂) + y t₂ * (-1)) (y t₂) :=
          (hasDerivAt_id (y t₂)).mul ((hasDerivAt_id (y t₂)).const_sub 1)
        convert hp.const_mul a₂ using 1; ring
      convert h1.add h2 using 1; ring
    have hd'' : HasDerivAt d'
        ((-2 * c₁ + a₁ * (1 - 2 * x t₂)) * g₁ (x t₂) -
         (-2 * c₂ + a₂ * (1 - 2 * y t₂)) * g₂ (y t₂)) t₂ :=
      (hg1_deriv.comp t₂ (hx_ode t₂ hm2)).sub (hg2_deriv.comp t₂ (hy_ode t₂ hm2))
    have hd''_pos : 0 < (-2 * c₁ + a₁ * (1 - 2 * x t₂)) * g₁ (x t₂) -
        (-2 * c₂ + a₂ * (1 - 2 * y t₂)) * g₂ (y t₂) := by
      have hg2_eq : g₂ (y t₂) = g₁ (x t₂) := by
        rw [← heq2]; linarith [hdiff (x t₂), heq_xs ▸ hxstar_0]
      rw [hg2_eq, ← heq2, heq_xs]
      have hfac : (-2 * c₁ + a₁ * (1 - 2 * xstar)) * g₁ xstar -
          (-2 * c₂ + a₂ * (1 - 2 * xstar)) * g₁ xstar =
          -((a₂ - a₁) * (1 - 2 * xstar) - 2 * (c₂ - c₁)) * g₁ xstar := by ring
      rw [hfac]
      exact mul_pos (by linarith) (heq_xs ▸ hx_pos_vel t₂ hm2)
    obtain ⟨δ₁, hδ₁, hd'_pos⟩ := eventually_pos_right_of_hasDerivAt_pos' hd'_at_t2 hd'' hd''_pos
    have hpos_r : ∃ δ > 0, ∀ s ∈ Set.Ioo t₂ (t₂ + δ), 0 < d s := by
      refine ⟨min δ₁ (t₃ - t₂), lt_min hδ₁ (sub_pos.mpr ht23), fun s hs => ?_⟩
      have hs_le : s ≤ t₃ := by linarith [hs.2, min_le_right δ₁ (t₃ - t₂)]
      have hs_lt_d1 : s < t₂ + δ₁ := by linarith [hs.2, min_le_left δ₁ (t₃ - t₂)]
      have hmono : StrictMonoOn d (Set.Icc t₂ s) := by
        refine strictMonoOn_of_deriv_pos (convex_Icc t₂ s)
          (fun r hr => (hd r ⟨hr.1, le_trans hr.2 hs_le⟩).continuousAt.continuousWithinAt) ?_
        intro r hr; rw [interior_Icc] at hr
        rw [(hd r ⟨le_of_lt hr.1, le_trans (le_of_lt hr.2) hs_le⟩).deriv]
        exact hd'_pos r ⟨hr.1, lt_trans hr.2 hs_lt_d1⟩
      have hlt := hmono (Set.left_mem_Icc.mpr (le_of_lt hs.1)) (Set.right_mem_Icc.mpr (le_of_lt hs.1)) hs.1
      have hd2 : d t₂ = 0 := by dsimp only [d]; linarith
      linarith
    refine no_return ht23 hd (by dsimp only [d]; linarith) (by dsimp only [d]; linarith) hpos_r ?_
    intro s hs h0
    have hys : y s = x s := by dsimp only [d] at h0; linarith
    dsimp only [d']; rw [hys]
    have hs_Icc : s ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt hs.1), hs.2⟩
    have hxs_gt : xstar < x s := heq_xs ▸ hx_inc hm2 hs_Icc hs.1
    linarith [hdiff (x s), hneg_r (x s) ⟨hxs_gt, (hx_mem s hs_Icc).2⟩]
  · refine no_return (f := fun s => x s - y s)
      (f' := fun s => g₁ (x s) - g₂ (y s)) ht23
      (fun s hs => (hx_ode s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩).sub
        (hy_ode s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩))
      (by linarith) (by linarith) ?_ ?_
    · have h2_pos : 0 < g₁ (x t₂) - g₂ (y t₂) := by
        rw [← heq2]
        linarith [hdiff (x t₂), hneg_r (x t₂) ⟨hgt, (hx_mem t₂ hm2).2⟩]
      exact eventually_pos_right_of_hasDerivAt_pos' (by linarith)
        ((hx_ode t₂ hm2).sub (hy_ode t₂ hm2)) h2_pos
    · intro s hs h0
      have hys : y s = x s := by linarith
      rw [hys]
      have hs_Icc : s ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt hs.1), hs.2⟩
      have hxs_gt : xstar < x s := lt_trans hgt (hx_inc hm2 hs_Icc hs.1)
      linarith [hdiff (x s), hneg_r (x s) ⟨hxs_gt, (hx_mem s hs_Icc).2⟩]

/-- **Unconditional Arbitrary-`ρ` Two-Diffusivity (`0 ≤ ρ₁ < ρ₂`) `m = 3` Uniqueness on the
Antisymmetric Manifold of Every Balanced 2-Block Equitable Graph (including `K₂`)**:
No two distinct parameter pairs `(ρ₁, a₁)` and `(ρ₂, a₂)` with `0 ≤ ρ₁ < ρ₂` can produce
antisymmetric solutions `P.antiLift (x t)` and `P.antiLift (y t)` agreeing at three known
finite timestamps `t₁ < t₂ < t₃` unless the trajectory is stationary. -/
theorem BalancedEquitablePartition.antisymmetric_two_rho_m3_unique
    {G : ConnectomeGraph V} (P : BalancedEquitablePartition G)
    {ρ₁ ρ₂ a₁ a₂ : ℝ} (hρ12 : ρ₁ < ρ₂)
    {x y : ℝ → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hx_mem : ∀ s ∈ Set.Icc t₁ t₃, 0 < x s ∧ x s < 1)
    (_hy_mem : ∀ s ∈ Set.Icc t₁ t₃, 0 < y s ∧ y s < 1)
    (hx_ode : ∀ s ∈ Set.Icc t₁ t₃,
      HasDerivAt x (-ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s))) s)
    (hy_ode : ∀ s ∈ Set.Icc t₁ t₃,
      HasDerivAt y (-ρ₂ * P.d_cross * (2 * y s - 1) + a₂ * (y s * (1 - y s))) s)
    (hnonstat : -ρ₁ * P.d_cross * (2 * x t₁ - 1) + a₁ * (x t₁ * (1 - x t₁)) ≠ 0)
    (heq1 : x t₁ = y t₁) (heq2 : x t₂ = y t₂) (heq3 : x t₃ = y t₃) :
    False := by
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hsol_x := P.antiLift_isFKPPSolution hx_mem hx_ode
  have hvel_ne : ∀ s ∈ Set.Icc t₁ t₃,
      -ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s)) ≠ 0 := by
    intro s hs hzero
    have hconst_ode : ∀ r ∈ Set.Icc t₁ t₃,
        HasDerivAt (fun _ => x s) (-ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s))) r := by
      intro r _; rw [hzero]; exact hasDerivAt_const r (x s)
    have hsol_c := P.antiLift_isFKPPSolution (fun _ _ => hx_mem s hs) hconst_ode
    have heq_all := G.fkpp_eq_of_eq_at hs hsol_x hsol_c rfl
    obtain ⟨iA, hiA⟩ := P.nonempty_A
    have hx1_eq : x t₁ = x s := by
      have h := congrFun (heq_all t₁ ⟨le_rfl, le_of_lt ht13⟩) iA
      dsimp only [BalancedEquitablePartition.antiLift] at h
      simpa [hiA] using h
    rw [hx1_eq] at hnonstat
    exact hnonstat hzero
  have hvel_cont : ContinuousOn (fun s => -ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s)))
      (Set.Icc t₁ t₃) := by
    have hxc : ContinuousOn x (Set.Icc t₁ t₃) := fun s hs => (hx_ode s hs).continuousAt.continuousWithinAt
    exact (continuousOn_const.mul ((continuousOn_const.mul hxc).sub continuousOn_const)).add
      (continuousOn_const.mul (hxc.mul (continuousOn_const.sub hxc)))
  have hc12 : ρ₁ * P.d_cross < ρ₂ * P.d_cross := mul_lt_mul_of_pos_right hρ12 P.hd_cross
  rcases lt_or_gt_of_ne hnonstat with hneg1 | hpos1
  · have hvel_neg : ∀ s ∈ Set.Icc t₁ t₃, -ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s)) < 0 := by
      intro s hs
      by_contra hge; push Not at hge
      have hpos_s : 0 < -ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s)) :=
        lt_of_le_of_ne hge (Ne.symm (hvel_ne s hs))
      obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc hs.1
        (hvel_cont.mono (Set.Icc_subset_Icc_right hs.2)) ⟨le_of_lt hneg1, le_of_lt hpos_s⟩
      exact hvel_ne r ⟨hr.1, le_trans hr.2 hs.2⟩ hr0
    let x' : ℝ → ℝ := fun s => 1 - x s
    let y' : ℝ → ℝ := fun s => 1 - y s
    have hx'_mem : ∀ s ∈ Set.Icc t₁ t₃, 0 < x' s ∧ x' s < 1 := fun s hs =>
      ⟨sub_pos.mpr (hx_mem s hs).2, by dsimp only [x']; linarith [(hx_mem s hs).1]⟩
    have hx'_ode : ∀ s ∈ Set.Icc t₁ t₃,
        HasDerivAt x' (-(ρ₁ * P.d_cross) * (2 * x' s - 1) + (-a₁) * (x' s * (1 - x' s))) s := by
      intro s hs
      have hd := (hx_ode s hs).const_sub (1 : ℝ)
      convert hd using 1; dsimp only [x']; ring
    have hy'_ode : ∀ s ∈ Set.Icc t₁ t₃,
        HasDerivAt y' (-(ρ₂ * P.d_cross) * (2 * y' s - 1) + (-a₂) * (y' s * (1 - y' s))) s := by
      intro s hs
      have hd := (hy_ode s hs).const_sub (1 : ℝ)
      convert hd using 1; dsimp only [y']; ring
    have hx'_pos : ∀ s ∈ Set.Icc t₁ t₃,
        0 < -(ρ₁ * P.d_cross) * (2 * x' s - 1) + (-a₁) * (x' s * (1 - x' s)) := by
      intro s hs
      have h := hvel_neg s hs
      have heq : -(ρ₁ * P.d_cross) * (2 * x' s - 1) + (-a₁) * (x' s * (1 - x' s)) =
          -(-ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s))) := by dsimp only [x']; ring
      linarith
    have hx'_inc : StrictMonoOn x' (Set.Icc t₁ t₃) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
        (fun s hs => (hx'_ode s hs).continuousAt.continuousWithinAt) ?_
      intro s hs; rw [interior_Icc] at hs
      have hsI : s ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hs.1, le_of_lt hs.2⟩
      rw [(hx'_ode s hsI).deriv]; exact hx'_pos s hsI
    exact antisym_scalar_two_rho_impossible_inc hc12 ht12 ht23 hx'_mem hx'_ode hy'_ode hx'_inc hx'_pos
      (by dsimp only [x', y']; linarith) (by dsimp only [x', y']; linarith) (by dsimp only [x', y']; linarith)
  · have hvel_pos : ∀ s ∈ Set.Icc t₁ t₃,
        0 < -(ρ₁ * P.d_cross) * (2 * x s - 1) + a₁ * (x s * (1 - x s)) := by
      intro s hs
      by_contra hle; push Not at hle
      have hneg_s : -ρ₁ * P.d_cross * (2 * x s - 1) + a₁ * (x s * (1 - x s)) < 0 :=
        lt_of_le_of_ne (by linarith) (hvel_ne s hs)
      obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc' hs.1
        (hvel_cont.mono (Set.Icc_subset_Icc_right hs.2)) ⟨le_of_lt hneg_s, le_of_lt hpos1⟩
      exact hvel_ne r ⟨hr.1, le_trans hr.2 hs.2⟩ hr0
    have hx_ode' : ∀ s ∈ Set.Icc t₁ t₃,
        HasDerivAt x (-(ρ₁ * P.d_cross) * (2 * x s - 1) + a₁ * (x s * (1 - x s))) s := fun s hs => by
      convert hx_ode s hs using 1; ring
    have hy_ode' : ∀ s ∈ Set.Icc t₁ t₃,
        HasDerivAt y (-(ρ₂ * P.d_cross) * (2 * y s - 1) + a₂ * (y s * (1 - y s))) s := fun s hs => by
      convert hy_ode s hs using 1; ring
    have hx_inc : StrictMonoOn x (Set.Icc t₁ t₃) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
        (fun s hs => (hx_ode' s hs).continuousAt.continuousWithinAt) ?_
      intro s hs; rw [interior_Icc] at hs
      have hsI : s ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hs.1, le_of_lt hs.2⟩
      rw [(hx_ode' s hsI).deriv]; exact hvel_pos s hsI
    exact antisym_scalar_two_rho_impossible_inc hc12 ht12 ht23 hx_mem hx_ode' hy_ode' hx_inc hvel_pos
      heq1 heq2 heq3

/-! ### 3. 2D Linear Cooperative Quadrant-Barrier and Forbidden-Transition Laws -/

/-- **2D Linear Cooperative Non-Negativity**: If `w₀, w₁` solve the linear cooperative system
`w₀' = μ₀ w₀ + ρ₀₁ w₁ + H₀`, `w₁' = ρ₁₀ w₀ + μ₁ w₁ + H₁` on `[a, b]` with `0 ≤ ρ₀₁, ρ₁₀ ≤ R`,
`μ₀, μ₁ ≤ M`, `w₀(a) ≥ 0`, `w₁(a) ≥ 0`, and `H₀, H₁ ≥ 0`, then `w₀(t) ≥ 0` and `w₁(t) ≥ 0`
on all of `[a, b]`. (Asymmetric off-diagonal couplings `ρ₀₁, ρ₁₀` allow direct application
to logit-sensitivity ODEs as well as symmetric `u`-space systems.) -/
lemma coop2_nonneg_of_nonneg_forcing {a b M R : ℝ} (hab : a ≤ b) (hM : 0 ≤ M) (hR : 0 ≤ R)
    {w₀ w₁ μ₀ μ₁ ρ₀₁ ρ₁₀ H₀ H₁ : ℝ → ℝ}
    (hd₀ : ∀ t ∈ Set.Icc a b, HasDerivAt w₀ (μ₀ t * w₀ t + ρ₀₁ t * w₁ t + H₀ t) t)
    (hd₁ : ∀ t ∈ Set.Icc a b, HasDerivAt w₁ (ρ₁₀ t * w₀ t + μ₁ t * w₁ t + H₁ t) t)
    (hρ01_nn : ∀ t ∈ Set.Icc a b, 0 ≤ ρ₀₁ t) (hρ01_le : ∀ t ∈ Set.Icc a b, ρ₀₁ t ≤ R)
    (hρ10_nn : ∀ t ∈ Set.Icc a b, 0 ≤ ρ₁₀ t) (hρ10_le : ∀ t ∈ Set.Icc a b, ρ₁₀ t ≤ R)
    (hμ₀ : ∀ t ∈ Set.Icc a b, μ₀ t ≤ M) (hμ₁ : ∀ t ∈ Set.Icc a b, μ₁ t ≤ M)
    (hw₀a : 0 ≤ w₀ a) (hw₁a : 0 ≤ w₁ a)
    (hH₀ : ∀ t ∈ Set.Icc a b, 0 ≤ H₀ t) (hH₁ : ∀ t ∈ Set.Icc a b, 0 ≤ H₁ t) :
    ∀ t ∈ Set.Icc a b, 0 ≤ w₀ t ∧ 0 ≤ w₁ t := by
  let K : ℝ := M + R + 1
  have hK : 0 < K := by dsimp only [K]; linarith
  have hpos_eps : ∀ ε > 0, ∀ t ∈ Set.Icc a b,
      0 < w₀ t + ε * Real.exp (K * (t - a)) ∧ 0 < w₁ t + ε * Real.exp (K * (t - a)) := by
    intro ε hε
    let z₀ : ℝ → ℝ := fun t => w₀ t + ε * Real.exp (K * (t - a))
    let z₁ : ℝ → ℝ := fun t => w₁ t + ε * Real.exp (K * (t - a))
    let g : ℝ → ℝ := fun t => max (-z₀ t) (-z₁ t)
    have hexp_d : ∀ t : ℝ, HasDerivAt (fun s => ε * Real.exp (K * (s - a)))
        (ε * K * Real.exp (K * (t - a))) t := by
      intro t
      have h1 : HasDerivAt (fun s => K * (s - a)) (K * 1) t :=
        ((hasDerivAt_id t).sub_const a).const_mul K
      have h2 := h1.exp.const_mul ε
      have hv : ε * (Real.exp (K * (t - a)) * (K * 1)) = ε * K * Real.exp (K * (t - a)) := by ring
      rwa [hv] at h2
    have hz₀_d : ∀ t ∈ Set.Icc a b,
        HasDerivAt z₀ (μ₀ t * w₀ t + ρ₀₁ t * w₁ t + H₀ t + ε * K * Real.exp (K * (t - a))) t :=
      fun t ht => (hd₀ t ht).add (hexp_d t)
    have hz₁_d : ∀ t ∈ Set.Icc a b,
        HasDerivAt z₁ (ρ₁₀ t * w₀ t + μ₁ t * w₁ t + H₁ t + ε * K * Real.exp (K * (t - a))) t :=
      fun t ht => (hd₁ t ht).add (hexp_d t)
    have hc0 : ContinuousOn (fun t => -z₀ t) (Set.Icc a b) :=
      fun t ht => (hz₀_d t ht).neg.continuousAt.continuousWithinAt
    have hc1 : ContinuousOn (fun t => -z₁ t) (Set.Icc a b) :=
      fun t ht => (hz₁_d t ht).neg.continuousAt.continuousWithinAt
    have hg_cont : ContinuousOn g (Set.Icc a b) := fun t ht => (hc0 t ht).max (hc1 t ht)
    have hga : g a < 0 := by
      dsimp only [g, z₀, z₁]
      rw [sub_self, mul_zero, Real.exp_zero, mul_one]
      exact max_lt (by linarith) (by linarith)
    intro t ht
    by_contra hnot
    have hgt : 0 ≤ g t := by
      dsimp only [g, z₀, z₁]
      by_cases h0 : w₀ t + ε * Real.exp (K * (t - a)) ≤ 0
      · exact le_trans (by linarith) (le_max_left _ _)
      · push Not at h0
        have h1 : w₁ t + ε * Real.exp (K * (t - a)) ≤ 0 := by
          by_contra h1'; push Not at h1'; exact hnot ⟨h0, h1'⟩
        exact le_trans (by linarith) (le_max_right _ _)
    obtain ⟨t₀, ht₀_Ioc, hg0, hglt⟩ := exists_first_nonneg' hab hg_cont hga ⟨t, ht, hgt⟩
    have ht₀_Icc : t₀ ∈ Set.Icc a b := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
    have hδ_pos : 0 < ε * Real.exp (K * (t₀ - a)) := mul_pos hε (Real.exp_pos _)
    have hz₀_ge : 0 ≤ z₀ t₀ := by have : -z₀ t₀ ≤ g t₀ := le_max_left _ _; linarith
    have hz₁_ge : 0 ≤ z₁ t₀ := by have : -z₁ t₀ ≤ g t₀ := le_max_right _ _; linarith
    have hw₀_ge : -(ε * Real.exp (K * (t₀ - a))) ≤ w₀ t₀ := by dsimp only [z₀] at hz₀_ge; linarith
    have hw₁_ge : -(ε * Real.exp (K * (t₀ - a))) ≤ w₁ t₀ := by dsimp only [z₁] at hz₁_ge; linarith
    rcases eq_or_lt_of_le (le_max_left (-z₀ t₀) (-z₁ t₀)) with h0eq | h0lt
    · have hz₀_0 : z₀ t₀ = 0 := by linarith
      have hw₀_eq : w₀ t₀ = -(ε * Real.exp (K * (t₀ - a))) := by dsimp only [z₀] at hz₀_0; linarith
      have hd_le : μ₀ t₀ * w₀ t₀ + ρ₀₁ t₀ * w₁ t₀ + H₀ t₀ + ε * K * Real.exp (K * (t₀ - a)) ≤ 0 :=
        hasDerivAt_nonpos_of_ge_left' ht₀_Ioc.1 (hz₀_d t₀ ht₀_Icc) (fun s hs => by
          have hgs := hglt s hs
          have : -z₀ s ≤ g s := le_max_left _ _; linarith)
      have hterm1 : -M * (ε * Real.exp (K * (t₀ - a))) ≤ μ₀ t₀ * w₀ t₀ := by
        rw [hw₀_eq]; nlinarith [hμ₀ t₀ ht₀_Icc]
      have hterm2 : -R * (ε * Real.exp (K * (t₀ - a))) ≤ ρ₀₁ t₀ * w₁ t₀ := by
        have h1 : ρ₀₁ t₀ * (-(ε * Real.exp (K * (t₀ - a)))) ≤ ρ₀₁ t₀ * w₁ t₀ :=
          mul_le_mul_of_nonneg_left hw₁_ge (hρ01_nn t₀ ht₀_Icc)
        nlinarith [hρ01_le t₀ ht₀_Icc]
      have hterm3 : 0 ≤ H₀ t₀ := hH₀ t₀ ht₀_Icc
      dsimp only [K] at hd_le hterm1 hterm2 hδ_pos
      nlinarith
    · have h1eq : -z₁ t₀ = g t₀ := by
        rcases max_choice (-z₀ t₀) (-z₁ t₀) with h | h
        · exfalso; linarith
        · exact h.symm
      have hz₁_0 : z₁ t₀ = 0 := by linarith
      have hw₁_eq : w₁ t₀ = -(ε * Real.exp (K * (t₀ - a))) := by dsimp only [z₁] at hz₁_0; linarith
      have hd_le : ρ₁₀ t₀ * w₀ t₀ + μ₁ t₀ * w₁ t₀ + H₁ t₀ + ε * K * Real.exp (K * (t₀ - a)) ≤ 0 :=
        hasDerivAt_nonpos_of_ge_left' ht₀_Ioc.1 (hz₁_d t₀ ht₀_Icc) (fun s hs => by
          have hgs := hglt s hs
          have : -z₁ s ≤ g s := le_max_right _ _; linarith)
      have hterm1 : -R * (ε * Real.exp (K * (t₀ - a))) ≤ ρ₁₀ t₀ * w₀ t₀ := by
        have h1 : ρ₁₀ t₀ * (-(ε * Real.exp (K * (t₀ - a)))) ≤ ρ₁₀ t₀ * w₀ t₀ :=
          mul_le_mul_of_nonneg_left hw₀_ge (hρ10_nn t₀ ht₀_Icc)
        nlinarith [hρ10_le t₀ ht₀_Icc]
      have hterm2 : -M * (ε * Real.exp (K * (t₀ - a))) ≤ μ₁ t₀ * w₁ t₀ := by
        rw [hw₁_eq]; nlinarith [hμ₁ t₀ ht₀_Icc]
      have hterm3 : 0 ≤ H₁ t₀ := hH₁ t₀ ht₀_Icc
      dsimp only [K] at hd_le hterm1 hterm2 hδ_pos
      nlinarith
  intro t ht
  constructor
  · by_contra hneg; push Not at hneg
    let ε : ℝ := (-w₀ t) / (2 * Real.exp (K * (t - a)))
    have hε : 0 < ε := div_pos (by linarith) (mul_pos two_pos (Real.exp_pos _))
    have h := (hpos_eps ε hε t ht).1
    have heq : ε * Real.exp (K * (t - a)) = (-w₀ t) / 2 := by
      dsimp only [ε]; field_simp [ne_of_gt (Real.exp_pos (K * (t - a)))]
    linarith
  · by_contra hneg; push Not at hneg
    let ε : ℝ := (-w₁ t) / (2 * Real.exp (K * (t - a)))
    have hε : 0 < ε := div_pos (by linarith) (mul_pos two_pos (Real.exp_pos _))
    have h := (hpos_eps ε hε t ht).2
    have heq : ε * Real.exp (K * (t - a)) = (-w₁ t) / 2 := by
      dsimp only [ε]; field_simp [ne_of_gt (Real.exp_pos (K * (t - a)))]
    linarith

/-- **2D Linear Cooperative Strict Positivity** (allowing asymmetric positive off-diagonal
couplings `ρ₀₁, ρ₁₀ > 0`). -/
lemma coop2_strictPos_of_nonneg_forcing {a b M R : ℝ} (hab : a < b) (hM : 0 ≤ M) (hR : 0 ≤ R)
    {w₀ w₁ μ₀ μ₁ ρ₀₁ ρ₁₀ H₀ H₁ : ℝ → ℝ}
    (hd₀ : ∀ t ∈ Set.Icc a b, HasDerivAt w₀ (μ₀ t * w₀ t + ρ₀₁ t * w₁ t + H₀ t) t)
    (hd₁ : ∀ t ∈ Set.Icc a b, HasDerivAt w₁ (ρ₁₀ t * w₀ t + μ₁ t * w₁ t + H₁ t) t)
    (hρ01_pos : ∀ t ∈ Set.Icc a b, 0 < ρ₀₁ t) (hρ01_le : ∀ t ∈ Set.Icc a b, ρ₀₁ t ≤ R)
    (hρ10_pos : ∀ t ∈ Set.Icc a b, 0 < ρ₁₀ t) (hρ10_le : ∀ t ∈ Set.Icc a b, ρ₁₀ t ≤ R)
    (hμ₀_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₀ t) (hμ₀_hi : ∀ t ∈ Set.Icc a b, μ₀ t ≤ M)
    (hμ₁_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₁ t) (hμ₁_hi : ∀ t ∈ Set.Icc a b, μ₁ t ≤ M)
    (hw₀a : 0 ≤ w₀ a) (hw₁a : 0 ≤ w₁ a)
    (hH₀ : ∀ t ∈ Set.Icc a b, 0 ≤ H₀ t) (hH₁ : ∀ t ∈ Set.Icc a b, 0 ≤ H₁ t)
    (hH₀_cont : ContinuousOn H₀ (Set.Icc a b)) (hH₁_cont : ContinuousOn H₁ (Set.Icc a b))
    (hpos : ∃ s ∈ Set.Icc a b, 0 < H₀ s ∨ 0 < H₁ s) :
    0 < w₀ b ∧ 0 < w₁ b := by
  have hnn := coop2_nonneg_of_nonneg_forcing (le_of_lt hab) hM hR hd₀ hd₁
    (fun t ht => le_of_lt (hρ01_pos t ht)) hρ01_le
    (fun t ht => le_of_lt (hρ10_pos t ht)) hρ10_le
    hμ₀_hi hμ₁_hi hw₀a hw₁a hH₀ hH₁
  let E₀ : ℝ → ℝ := fun t => Real.exp (M * t) * w₀ t
  let E₁ : ℝ → ℝ := fun t => Real.exp (M * t) * w₁ t
  have hE₀_d : ∀ t ∈ Set.Icc a b, HasDerivAt E₀
      (Real.exp (M * t) * ((μ₀ t + M) * w₀ t + ρ₀₁ t * w₁ t + H₀ t)) t := by
    intro t ht
    have he : HasDerivAt (fun s => Real.exp (M * s)) (M * Real.exp (M * t)) t := by
      simpa [mul_comm] using ((hasDerivAt_id t).const_mul M).exp
    convert he.mul (hd₀ t ht) using 1; ring
  have hE₁_d : ∀ t ∈ Set.Icc a b, HasDerivAt E₁
      (Real.exp (M * t) * (ρ₁₀ t * w₀ t + (μ₁ t + M) * w₁ t + H₁ t)) t := by
    intro t ht
    have he : HasDerivAt (fun s => Real.exp (M * s)) (M * Real.exp (M * t)) t := by
      simpa [mul_comm] using ((hasDerivAt_id t).const_mul M).exp
    convert he.mul (hd₁ t ht) using 1; ring
  have hE₀_mono : MonotoneOn E₀ (Set.Icc a b) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc a b)
      (fun t ht => (hE₀_d t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hE₀_d t (interior_subset ht)).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    have htI := interior_subset ht
    rw [(hE₀_d t htI).deriv]
    exact mul_nonneg (le_of_lt (Real.exp_pos _)) (by
      nlinarith [hμ₀_lo t htI, (hnn t htI).1, (hnn t htI).2, hρ01_pos t htI, hH₀ t htI])
  have hE₁_mono : MonotoneOn E₁ (Set.Icc a b) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc a b)
      (fun t ht => (hE₁_d t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hE₁_d t (interior_subset ht)).differentiableAt.differentiableWithinAt) ?_
    intro t ht
    have htI := interior_subset ht
    rw [(hE₁_d t htI).deriv]
    exact mul_nonneg (le_of_lt (Real.exp_pos _)) (by
      nlinarith [hμ₁_lo t htI, (hnn t htI).1, (hnn t htI).2, hρ10_pos t htI, hH₁ t htI])
  have exists_subint : ∀ {f : ℝ → ℝ}, ContinuousOn f (Set.Icc a b) →
      (∃ s ∈ Set.Icc a b, 0 < f s) →
      ∃ p q, a ≤ p ∧ p < q ∧ q < b ∧ ∀ t ∈ Set.Icc p q, 0 < f t := by
    intro f hf ⟨s, hs, hfs⟩
    have hev := (hf s hs).eventually (Ioi_mem_nhds hfs)
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hprop⟩ := hev
    let l : ℝ := max a (s - δ / 2)
    let r : ℝ := min b (s + δ / 2)
    have hlr : l < r := by
      dsimp only [l, r]
      rw [max_lt_iff, lt_min_iff, lt_min_iff]
      exact ⟨⟨hab, by linarith [hs.1]⟩, ⟨by linarith [hs.2], by linarith⟩⟩
    have hla : a ≤ l := le_max_left _ _
    have hrb : r ≤ b := min_le_left _ _
    have hls : s - δ / 2 ≤ l := le_max_right _ _
    have hrs : r ≤ s + δ / 2 := min_le_right _ _
    let p : ℝ := l + (r - l) / 4
    let q : ℝ := l + (r - l) / 2
    refine ⟨p, q, by dsimp only [p]; linarith, by dsimp only [p, q]; linarith,
      by dsimp only [q]; linarith, fun t ht => ?_⟩
    dsimp only [p, q] at ht
    have ht_Icc : t ∈ Set.Icc a b := ⟨by linarith [ht.1], by linarith [ht.2]⟩
    have hdist : dist t s < δ := by
      rw [Real.dist_eq, abs_lt]; constructor <;> linarith [ht.1, ht.2]
    exact hprop hdist ht_Icc
  have both_of_w0_pos : ∀ {q : ℝ}, a ≤ q → q < b → 0 < w₀ q → 0 < w₀ b ∧ 0 < w₁ b := by
    intro q hqa hqb hw0q
    have hqI : q ∈ Set.Icc a b := ⟨hqa, le_of_lt hqb⟩
    have hE0_pos : ∀ t ∈ Set.Icc q b, 0 < E₀ t := fun t ht =>
      lt_of_lt_of_le (mul_pos (Real.exp_pos _) hw0q) (hE₀_mono hqI ⟨le_trans hqa ht.1, ht.2⟩ ht.1)
    have hw0_pos : ∀ t ∈ Set.Icc q b, 0 < w₀ t := fun t ht =>
      pos_of_mul_pos_right (hE0_pos t ht) (le_of_lt (Real.exp_pos _))
    have hE1_strict : StrictMonoOn E₁ (Set.Icc q b) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc q b)
        (fun t ht => (hE₁_d t ⟨le_trans hqa ht.1, ht.2⟩).continuousAt.continuousWithinAt) ?_
      intro t ht; rw [interior_Icc] at ht
      have htI : t ∈ Set.Icc a b := ⟨le_trans hqa (le_of_lt ht.1), le_of_lt ht.2⟩
      rw [(hE₁_d t htI).deriv]
      have hw0t := hw0_pos t ⟨le_of_lt ht.1, le_of_lt ht.2⟩
      exact mul_pos (Real.exp_pos _) (by
        nlinarith [hρ10_pos t htI, hw0t, hμ₁_lo t htI, (hnn t htI).2, hH₁ t htI])
    have hE1b : 0 < E₁ b := lt_of_le_of_lt (mul_nonneg (le_of_lt (Real.exp_pos _)) (hnn q hqI).2)
      (hE1_strict (Set.left_mem_Icc.mpr (le_of_lt hqb)) (Set.right_mem_Icc.mpr (le_of_lt hqb)) hqb)
    exact ⟨hw0_pos b (Set.right_mem_Icc.mpr (le_of_lt hqb)),
      pos_of_mul_pos_right hE1b (le_of_lt (Real.exp_pos _))⟩
  have both_of_w1_pos : ∀ {q : ℝ}, a ≤ q → q < b → 0 < w₁ q → 0 < w₀ b ∧ 0 < w₁ b := by
    intro q hqa hqb hw1q
    have hqI : q ∈ Set.Icc a b := ⟨hqa, le_of_lt hqb⟩
    have hE1_pos : ∀ t ∈ Set.Icc q b, 0 < E₁ t := fun t ht =>
      lt_of_lt_of_le (mul_pos (Real.exp_pos _) hw1q) (hE₁_mono hqI ⟨le_trans hqa ht.1, ht.2⟩ ht.1)
    have hw1_pos : ∀ t ∈ Set.Icc q b, 0 < w₁ t := fun t ht =>
      pos_of_mul_pos_right (hE1_pos t ht) (le_of_lt (Real.exp_pos _))
    have hE0_strict : StrictMonoOn E₀ (Set.Icc q b) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc q b)
        (fun t ht => (hE₀_d t ⟨le_trans hqa ht.1, ht.2⟩).continuousAt.continuousWithinAt) ?_
      intro t ht; rw [interior_Icc] at ht
      have htI : t ∈ Set.Icc a b := ⟨le_trans hqa (le_of_lt ht.1), le_of_lt ht.2⟩
      rw [(hE₀_d t htI).deriv]
      have hw1t := hw1_pos t ⟨le_of_lt ht.1, le_of_lt ht.2⟩
      exact mul_pos (Real.exp_pos _) (by
        nlinarith [hρ01_pos t htI, hw1t, hμ₀_lo t htI, (hnn t htI).1, hH₀ t htI])
    have hE0b : 0 < E₀ b := lt_of_le_of_lt (mul_nonneg (le_of_lt (Real.exp_pos _)) (hnn q hqI).1)
      (hE0_strict (Set.left_mem_Icc.mpr (le_of_lt hqb)) (Set.right_mem_Icc.mpr (le_of_lt hqb)) hqb)
    exact ⟨pos_of_mul_pos_right hE0b (le_of_lt (Real.exp_pos _)),
      hw1_pos b (Set.right_mem_Icc.mpr (le_of_lt hqb))⟩
  obtain ⟨s, hs, h0 | h1⟩ := hpos
  · obtain ⟨p, q, hap, hpq, hqb, hHpos⟩ := exists_subint hH₀_cont ⟨s, hs, h0⟩
    have hE0_strict : StrictMonoOn E₀ (Set.Icc p q) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc p q)
        (fun t ht => (hE₀_d t ⟨le_trans hap ht.1, le_trans ht.2 (le_of_lt hqb)⟩).continuousAt.continuousWithinAt) ?_
      intro t ht; rw [interior_Icc] at ht
      have htI : t ∈ Set.Icc a b := ⟨le_trans hap (le_of_lt ht.1), le_trans (le_of_lt ht.2) (le_of_lt hqb)⟩
      rw [(hE₀_d t htI).deriv]
      exact mul_pos (Real.exp_pos _) (by
        nlinarith [hμ₀_lo t htI, (hnn t htI).1, (hnn t htI).2, hρ01_pos t htI, hHpos t ⟨le_of_lt ht.1, le_of_lt ht.2⟩])
    have hpI : p ∈ Set.Icc a b := ⟨hap, le_of_lt (lt_trans hpq hqb)⟩
    have hE0q : 0 < E₀ q := lt_of_le_of_lt (mul_nonneg (le_of_lt (Real.exp_pos _)) (hnn p hpI).1)
      (hE0_strict (Set.left_mem_Icc.mpr (le_of_lt hpq)) (Set.right_mem_Icc.mpr (le_of_lt hpq)) hpq)
    exact both_of_w0_pos (le_trans hap (le_of_lt hpq)) hqb (pos_of_mul_pos_right hE0q (le_of_lt (Real.exp_pos _)))
  · obtain ⟨p, q, hap, hpq, hqb, hHpos⟩ := exists_subint hH₁_cont ⟨s, hs, h1⟩
    have hE1_strict : StrictMonoOn E₁ (Set.Icc p q) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc p q)
        (fun t ht => (hE₁_d t ⟨le_trans hap ht.1, le_trans ht.2 (le_of_lt hqb)⟩).continuousAt.continuousWithinAt) ?_
      intro t ht; rw [interior_Icc] at ht
      have htI : t ∈ Set.Icc a b := ⟨le_trans hap (le_of_lt ht.1), le_trans (le_of_lt ht.2) (le_of_lt hqb)⟩
      rw [(hE₁_d t htI).deriv]
      exact mul_pos (Real.exp_pos _) (by
        nlinarith [hμ₁_lo t htI, (hnn t htI).1, (hnn t htI).2, hρ10_pos t htI, hHpos t ⟨le_of_lt ht.1, le_of_lt ht.2⟩])
    have hpI : p ∈ Set.Icc a b := ⟨hap, le_of_lt (lt_trans hpq hqb)⟩
    have hE1q : 0 < E₁ q := lt_of_le_of_lt (mul_nonneg (le_of_lt (Real.exp_pos _)) (hnn p hpI).2)
      (hE1_strict (Set.left_mem_Icc.mpr (le_of_lt hpq)) (Set.right_mem_Icc.mpr (le_of_lt hpq)) hpq)
    exact both_of_w1_pos (le_trans hap (le_of_lt hpq)) hqb (pos_of_mul_pos_right hE1q (le_of_lt (Real.exp_pos _)))

/-- **2D Backward Anti-Diagonal Cooperative Positivity (`Q₂` forcing `H₀ ≤ 0, H₁ ≥ 0`)**. -/
lemma coop2_backward_Q2_of_zero_end {a b M R : ℝ} (hab : a ≤ b) (hM : 0 ≤ M) (hR : 0 ≤ R)
    {w₀ w₁ μ₀ μ₁ ρ H₀ H₁ : ℝ → ℝ}
    (hd₀ : ∀ t ∈ Set.Icc a b, HasDerivAt w₀ (μ₀ t * w₀ t + ρ t * w₁ t + H₀ t) t)
    (hd₁ : ∀ t ∈ Set.Icc a b, HasDerivAt w₁ (ρ t * w₀ t + μ₁ t * w₁ t + H₁ t) t)
    (hρ_nn : ∀ t ∈ Set.Icc a b, 0 ≤ ρ t) (hρ_le : ∀ t ∈ Set.Icc a b, ρ t ≤ R)
    (hμ₀_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₀ t) (hμ₁_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₁ t)
    (hw₀b : w₀ b = 0) (hw₁b : w₁ b = 0)
    (hH₀ : ∀ t ∈ Set.Icc a b, H₀ t ≤ 0) (hH₁ : ∀ t ∈ Set.Icc a b, 0 ≤ H₁ t) :
    0 ≤ w₀ a ∧ w₁ a ≤ 0 := by
  let u₀ : ℝ → ℝ := fun τ => w₀ (b - τ)
  let u₁ : ℝ → ℝ := fun τ => -w₁ (b - τ)
  have hmap : ∀ τ ∈ Set.Icc 0 (b - a), b - τ ∈ Set.Icc a b := fun τ hτ => ⟨by linarith [hτ.2], by linarith [hτ.1]⟩
  have hu₀_d : ∀ τ ∈ Set.Icc 0 (b - a),
      HasDerivAt u₀ ((-μ₀ (b - τ)) * u₀ τ + ρ (b - τ) * u₁ τ + (-H₀ (b - τ))) τ := by
    intro τ hτ
    have hcomp := (hd₀ (b - τ) (hmap τ hτ)).comp τ ((hasDerivAt_id τ).const_sub b)
    have hval : (μ₀ (b - τ) * w₀ (b - τ) + ρ (b - τ) * w₁ (b - τ) + H₀ (b - τ)) * -1 =
        (-μ₀ (b - τ)) * u₀ τ + ρ (b - τ) * u₁ τ + (-H₀ (b - τ)) := by dsimp only [u₀, u₁]; ring
    simpa [Function.comp_def, u₀, hval] using hcomp
  have hu₁_d : ∀ τ ∈ Set.Icc 0 (b - a),
      HasDerivAt u₁ (ρ (b - τ) * u₀ τ + (-μ₁ (b - τ)) * u₁ τ + H₁ (b - τ)) τ := by
    intro τ hτ
    have hcomp : HasDerivAt u₁ (-((ρ (b - τ) * w₀ (b - τ) + μ₁ (b - τ) * w₁ (b - τ) + H₁ (b - τ)) * -1)) τ :=
      ((hd₁ (b - τ) (hmap τ hτ)).comp τ ((hasDerivAt_id τ).const_sub b)).neg
    have hval : -((ρ (b - τ) * w₀ (b - τ) + μ₁ (b - τ) * w₁ (b - τ) + H₁ (b - τ)) * -1) =
        ρ (b - τ) * u₀ τ + (-μ₁ (b - τ)) * u₁ τ + H₁ (b - τ) := by dsimp only [u₀, u₁]; ring
    rwa [hval] at hcomp
  have hres := coop2_nonneg_of_nonneg_forcing (sub_nonneg.mpr hab) hM hR hu₀_d hu₁_d
    (fun τ hτ => hρ_nn _ (hmap τ hτ)) (fun τ hτ => hρ_le _ (hmap τ hτ))
    (fun τ hτ => hρ_nn _ (hmap τ hτ)) (fun τ hτ => hρ_le _ (hmap τ hτ))
    (fun τ hτ => by linarith [hμ₀_lo _ (hmap τ hτ)]) (fun τ hτ => by linarith [hμ₁_lo _ (hmap τ hτ)])
    (by dsimp only [u₀]; rw [sub_zero, hw₀b]) (by dsimp only [u₁]; rw [sub_zero, hw₁b, neg_zero])
    (fun τ hτ => by linarith [hH₀ _ (hmap τ hτ)]) (fun τ hτ => hH₁ _ (hmap τ hτ))
    (b - a) (Set.right_mem_Icc.mpr (sub_nonneg.mpr hab))
  dsimp only [u₀, u₁] at hres
  rw [sub_sub_cancel] at hres
  exact ⟨hres.1, by linarith [hres.2]⟩

/-- Strict version of `coop2_backward_Q2_of_zero_end` when `a < b` and `H ≢ 0`. -/
lemma coop2_backward_Q2_strict_of_zero_end {a b M R : ℝ} (hab : a < b) (hM : 0 ≤ M) (hR : 0 ≤ R)
    {w₀ w₁ μ₀ μ₁ ρ H₀ H₁ : ℝ → ℝ}
    (hd₀ : ∀ t ∈ Set.Icc a b, HasDerivAt w₀ (μ₀ t * w₀ t + ρ t * w₁ t + H₀ t) t)
    (hd₁ : ∀ t ∈ Set.Icc a b, HasDerivAt w₁ (ρ t * w₀ t + μ₁ t * w₁ t + H₁ t) t)
    (hρ_pos : ∀ t ∈ Set.Icc a b, 0 < ρ t) (hρ_le : ∀ t ∈ Set.Icc a b, ρ t ≤ R)
    (hμ₀_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₀ t) (hμ₀_hi : ∀ t ∈ Set.Icc a b, μ₀ t ≤ M)
    (hμ₁_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₁ t) (hμ₁_hi : ∀ t ∈ Set.Icc a b, μ₁ t ≤ M)
    (hw₀b : w₀ b = 0) (hw₁b : w₁ b = 0)
    (hH₀ : ∀ t ∈ Set.Icc a b, H₀ t ≤ 0) (hH₁ : ∀ t ∈ Set.Icc a b, 0 ≤ H₁ t)
    (hH₀_cont : ContinuousOn H₀ (Set.Icc a b)) (hH₁_cont : ContinuousOn H₁ (Set.Icc a b))
    (hpos : ∃ s ∈ Set.Icc a b, H₀ s < 0 ∨ 0 < H₁ s) :
    0 < w₀ a ∧ w₁ a < 0 := by
  let u₀ : ℝ → ℝ := fun τ => w₀ (b - τ)
  let u₁ : ℝ → ℝ := fun τ => -w₁ (b - τ)
  have hmap : ∀ τ ∈ Set.Icc 0 (b - a), b - τ ∈ Set.Icc a b := fun τ hτ => ⟨by linarith [hτ.2], by linarith [hτ.1]⟩
  have hrev_cont : ContinuousOn (fun τ => b - τ) (Set.Icc 0 (b - a)) := continuousOn_const.sub continuousOn_id
  have hu₀_d : ∀ τ ∈ Set.Icc 0 (b - a),
      HasDerivAt u₀ ((-μ₀ (b - τ)) * u₀ τ + ρ (b - τ) * u₁ τ + (-H₀ (b - τ))) τ := by
    intro τ hτ
    have hcomp := (hd₀ (b - τ) (hmap τ hτ)).comp τ ((hasDerivAt_id τ).const_sub b)
    have hval : (μ₀ (b - τ) * w₀ (b - τ) + ρ (b - τ) * w₁ (b - τ) + H₀ (b - τ)) * -1 =
        (-μ₀ (b - τ)) * u₀ τ + ρ (b - τ) * u₁ τ + (-H₀ (b - τ)) := by dsimp only [u₀, u₁]; ring
    simpa [Function.comp_def, u₀, hval] using hcomp
  have hu₁_d : ∀ τ ∈ Set.Icc 0 (b - a),
      HasDerivAt u₁ (ρ (b - τ) * u₀ τ + (-μ₁ (b - τ)) * u₁ τ + H₁ (b - τ)) τ := by
    intro τ hτ
    have hcomp : HasDerivAt u₁ (-((ρ (b - τ) * w₀ (b - τ) + μ₁ (b - τ) * w₁ (b - τ) + H₁ (b - τ)) * -1)) τ :=
      ((hd₁ (b - τ) (hmap τ hτ)).comp τ ((hasDerivAt_id τ).const_sub b)).neg
    have hval : -((ρ (b - τ) * w₀ (b - τ) + μ₁ (b - τ) * w₁ (b - τ) + H₁ (b - τ)) * -1) =
        ρ (b - τ) * u₀ τ + (-μ₁ (b - τ)) * u₁ τ + H₁ (b - τ) := by dsimp only [u₀, u₁]; ring
    rwa [hval] at hcomp
  obtain ⟨s, hs, hnz⟩ := hpos
  have hres := coop2_strictPos_of_nonneg_forcing (sub_pos.mpr hab) hM hR hu₀_d hu₁_d
    (fun τ hτ => hρ_pos _ (hmap τ hτ)) (fun τ hτ => hρ_le _ (hmap τ hτ))
    (fun τ hτ => hρ_pos _ (hmap τ hτ)) (fun τ hτ => hρ_le _ (hmap τ hτ))
    (fun τ hτ => by linarith [hμ₀_hi _ (hmap τ hτ)]) (fun τ hτ => by linarith [hμ₀_lo _ (hmap τ hτ)])
    (fun τ hτ => by linarith [hμ₁_hi _ (hmap τ hτ)]) (fun τ hτ => by linarith [hμ₁_lo _ (hmap τ hτ)])
    (by dsimp only [u₀]; rw [sub_zero, hw₀b]) (by dsimp only [u₁]; rw [sub_zero, hw₁b, neg_zero])
    (fun τ hτ => by linarith [hH₀ _ (hmap τ hτ)]) (fun τ hτ => hH₁ _ (hmap τ hτ))
    (hH₀_cont.comp hrev_cont hmap).neg (hH₁_cont.comp hrev_cont hmap)
    ⟨b - s, ⟨by linarith [hs.2], by linarith [hs.1]⟩, by
      rw [sub_sub_cancel]; rcases hnz with h | h
      · exact Or.inl (by linarith)
      · exact Or.inr h⟩
  dsimp only [u₀, u₁] at hres
  rw [sub_sub_cancel] at hres
  exact ⟨hres.1, by linarith [hres.2]⟩

/-- **Forbidden Transition `Q₁ → Q₂` (and Single-Quadrant `Q₁`/`Q₂` Obstruction)**:
For any 2-node cooperative linear system with `w(a) = w(b) = 0`, it is IMPOSSIBLE to have
`H₁ ≥ 0` on `[a, b]` with `H₀ ≥ 0` on `[a, s*]` and `H₀ ≤ 0` on `[s*, b]` (for any `s* ∈ [a, b]`)
unless `H₀ ≡ 0` and `H₁ ≡ 0` on `[a, b]`. -/
theorem coop2_no_Q1_to_Q2_return {a b sstar M R : ℝ} (hab : a < b) (hs_a : a ≤ sstar) (hs_b : sstar ≤ b)
    (hM : 0 ≤ M) (hR : 0 ≤ R)
    {w₀ w₁ μ₀ μ₁ ρ H₀ H₁ : ℝ → ℝ}
    (hd₀ : ∀ t ∈ Set.Icc a b, HasDerivAt w₀ (μ₀ t * w₀ t + ρ t * w₁ t + H₀ t) t)
    (hd₁ : ∀ t ∈ Set.Icc a b, HasDerivAt w₁ (ρ t * w₀ t + μ₁ t * w₁ t + H₁ t) t)
    (hρ_pos : ∀ t ∈ Set.Icc a b, 0 < ρ t) (hρ_le : ∀ t ∈ Set.Icc a b, ρ t ≤ R)
    (hμ₀_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₀ t) (hμ₀_hi : ∀ t ∈ Set.Icc a b, μ₀ t ≤ M)
    (hμ₁_lo : ∀ t ∈ Set.Icc a b, -M ≤ μ₁ t) (hμ₁_hi : ∀ t ∈ Set.Icc a b, μ₁ t ≤ M)
    (hw₀a : w₀ a = 0) (hw₁a : w₁ a = 0) (hw₀b : w₀ b = 0) (hw₁b : w₁ b = 0)
    (hH₀_l : ∀ t ∈ Set.Icc a sstar, 0 ≤ H₀ t) (hH₀_r : ∀ t ∈ Set.Icc sstar b, H₀ t ≤ 0)
    (hH₁ : ∀ t ∈ Set.Icc a b, 0 ≤ H₁ t)
    (hH₀_cont : ContinuousOn H₀ (Set.Icc a b)) (hH₁_cont : ContinuousOn H₁ (Set.Icc a b))
    (hnz : ∃ t ∈ Set.Icc a b, H₀ t ≠ 0 ∨ H₁ t ≠ 0) :
    False := by
  have hsub_l : Set.Icc a sstar ⊆ Set.Icc a b := Set.Icc_subset_Icc_right hs_b
  have hsub_r : Set.Icc sstar b ⊆ Set.Icc a b := Set.Icc_subset_Icc_left hs_a
  have hf_nn := coop2_nonneg_of_nonneg_forcing hs_a hM hR
    (fun t ht => hd₀ t (hsub_l ht)) (fun t ht => hd₁ t (hsub_l ht))
    (fun t ht => le_of_lt (hρ_pos t (hsub_l ht))) (fun t ht => hρ_le t (hsub_l ht))
    (fun t ht => le_of_lt (hρ_pos t (hsub_l ht))) (fun t ht => hρ_le t (hsub_l ht))
    (fun t ht => hμ₀_hi t (hsub_l ht)) (fun t ht => hμ₁_hi t (hsub_l ht))
    (le_of_eq hw₀a.symm) (le_of_eq hw₁a.symm)
    hH₀_l (fun t ht => hH₁ t (hsub_l ht)) sstar (Set.right_mem_Icc.mpr hs_a)
  have hb_np := coop2_backward_Q2_of_zero_end hs_b hM hR
    (fun t ht => hd₀ t (hsub_r ht)) (fun t ht => hd₁ t (hsub_r ht))
    (fun t ht => le_of_lt (hρ_pos t (hsub_r ht))) (fun t ht => hρ_le t (hsub_r ht))
    (fun t ht => hμ₀_lo t (hsub_r ht)) (fun t ht => hμ₁_lo t (hsub_r ht))
    hw₀b hw₁b hH₀_r (fun t ht => hH₁ t (hsub_r ht))
  obtain ⟨tstar, htstar, hnz_t⟩ := hnz
  rcases le_or_gt tstar sstar with hle | hgt
  · rcases eq_or_lt_of_le hs_a with rfl | has_lt
    · have hb_strict := coop2_backward_Q2_strict_of_zero_end hab hM hR hd₀ hd₁ hρ_pos hρ_le
        hμ₀_lo hμ₀_hi hμ₁_lo hμ₁_hi hw₀b hw₁b hH₀_r hH₁ hH₀_cont hH₁_cont
        ⟨tstar, htstar, by
          rcases hnz_t with h0 | h1
          · exact Or.inl (lt_of_le_of_ne (hH₀_r tstar htstar) h0)
          · exact Or.inr (lt_of_le_of_ne (hH₁ tstar htstar) (Ne.symm h1))⟩
      linarith [hb_strict.2, hw₁a]
    · have hf_strict := coop2_strictPos_of_nonneg_forcing has_lt hM hR
        (fun t ht => hd₀ t (hsub_l ht)) (fun t ht => hd₁ t (hsub_l ht))
        (fun t ht => hρ_pos t (hsub_l ht)) (fun t ht => hρ_le t (hsub_l ht))
        (fun t ht => hρ_pos t (hsub_l ht)) (fun t ht => hρ_le t (hsub_l ht))
        (fun t ht => hμ₀_lo t (hsub_l ht)) (fun t ht => hμ₀_hi t (hsub_l ht))
        (fun t ht => hμ₁_lo t (hsub_l ht)) (fun t ht => hμ₁_hi t (hsub_l ht))
        (le_of_eq hw₀a.symm) (le_of_eq hw₁a.symm)
        hH₀_l (fun t ht => hH₁ t (hsub_l ht))
        (hH₀_cont.mono hsub_l) (hH₁_cont.mono hsub_l)
        ⟨tstar, ⟨htstar.1, hle⟩, by
          rcases hnz_t with h0 | h1
          · exact Or.inl (lt_of_le_of_ne (hH₀_l tstar ⟨htstar.1, hle⟩) (Ne.symm h0))
          · exact Or.inr (lt_of_le_of_ne (hH₁ tstar htstar) (Ne.symm h1))⟩
      linarith [hf_strict.2, hb_np.2]
  · have hsb_lt : sstar < b := lt_of_lt_of_le hgt htstar.2
    have hb_strict := coop2_backward_Q2_strict_of_zero_end hsb_lt hM hR
      (fun t ht => hd₀ t (hsub_r ht)) (fun t ht => hd₁ t (hsub_r ht))
      (fun t ht => hρ_pos t (hsub_r ht)) (fun t ht => hρ_le t (hsub_r ht))
      (fun t ht => hμ₀_lo t (hsub_r ht)) (fun t ht => hμ₀_hi t (hsub_r ht))
      (fun t ht => hμ₁_lo t (hsub_r ht)) (fun t ht => hμ₁_hi t (hsub_r ht))
      hw₀b hw₁b hH₀_r (fun t ht => hH₁ t (hsub_r ht))
      (hH₀_cont.mono hsub_r) (hH₁_cont.mono hsub_r)
      ⟨tstar, ⟨le_of_lt hgt, htstar.2⟩, by
        rcases hnz_t with h0 | h1
        · exact Or.inl (lt_of_le_of_ne (hH₀_r tstar ⟨le_of_lt hgt, htstar.2⟩) h0)
        · exact Or.inr (lt_of_le_of_ne (hH₁ tstar htstar) (Ne.symm h1))⟩
    linarith [hf_nn.2, hb_strict.2]

/-! ### 4. Universal Adjoint Second-Derivative Identity (All Graphs `G`) & Opposite-Sign `β` Uniqueness on `K₂` -/

/-- Exact symmetric Jacobian matrix action `(J_{ρ,α}(u) ξ)_i = -ρ (L ξ)_i + α_i (1 - 2 u_i) ξ_i`. -/
def fkppJacMul (ρ : ℝ) (α u ξ : V → ℝ) (i : V) : ℝ :=
  -ρ * G.lap ξ i + α i * (1 - 2 * u i) * ξ i

/-- Exact symmetry of the connectome FKPP Jacobian: `⟨ψ, J(u) ξ⟩ = ⟨J(u) ψ, ξ⟩`. -/
lemma fkppJacMul_symm (ρ : ℝ) (α u ψ ξ : V → ℝ) :
    ∑ i : V, ψ i * G.fkppJacMul ρ α u ξ i = ∑ i : V, G.fkppJacMul ρ α u ψ i * ξ i := by
  unfold fkppJacMul
  simp_rw [mul_add, add_mul, Finset.sum_add_distrib]
  congr 1
  · have hlap_symm : ∑ i : V, ψ i * G.lap ξ i = ∑ i : V, G.lap ψ i * ξ i := by
      unfold lap
      calc ∑ i : V, ψ i * ∑ j : V, G.W i j * (ξ i - ξ j)
          = ∑ i : V, ∑ j : V, G.W i j * (ψ i * ξ i - ψ i * ξ j) := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun j _ => by ring)
        _ = ∑ i : V, ∑ j : V, G.W i j * (ψ i * ξ i) - ∑ i : V, ∑ j : V, G.W i j * (ψ i * ξ j) := by
              simp_rw [mul_sub, Finset.sum_sub_distrib]
        _ = ∑ i : V, ∑ j : V, G.W i j * (ψ i * ξ i) - ∑ j : V, ∑ i : V, G.W j i * (ψ j * ξ i) := by
              congr 1
        _ = ∑ i : V, ∑ j : V, G.W i j * (ψ i - ψ j) * ξ i := by
              rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun j i => G.W j i * (ψ j * ξ i))]
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl (fun j _ => by rw [G.W_symm]; ring)
        _ = ∑ i : V, (∑ j : V, G.W i j * (ψ i - ψ j)) * ξ i := by
              refine Finset.sum_congr rfl (fun i _ => (Finset.sum_mul _ _ _).symm)
    calc ∑ i : V, ψ i * (-ρ * G.lap ξ i) = -ρ * ∑ i : V, ψ i * G.lap ξ i := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun i _ => by ring)
      _ = -ρ * ∑ i : V, G.lap ψ i * ξ i := by rw [hlap_symm]
      _ = ∑ i : V, -ρ * G.lap ψ i * ξ i := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun i _ => by ring)
  · refine Finset.sum_congr rfl (fun i _ => by ring)

/-- **Universal Algebraic Identity (`v' - J v = ρ M v`)**: On **every** weighted graph `G`,
for any interior state `u ∈ (0, 1)^V`, any `ρ, α`, and any constant vector `β : V → ℝ`,
setting `v_i = β_i u_i (1 - u_i)` satisfies
`β_i (1 - 2 u_i) F_i(u) - (J(u) v)_i = ρ (M(u) v)_i`! -/
theorem logistic_scaled_drift_sub_jac_eq_rho_mulM (ρ : ℝ) (α u β : V → ℝ)
    (hu : ∀ i, 0 < u i ∧ u i < 1) (i : V) :
    β i * (1 - 2 * u i) * G.fkppRHS ρ α u i -
      G.fkppJacMul ρ α u (fun j => β j * logVar u j) i =
    ρ * G.mulM u (fun j => β j * logVar u j) i := by
  have hp_ne : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  unfold fkppRHS fkppJacMul mulM
  have hcancel : (1 - 2 * u i) / logVar u i * G.lap u i * (β i * logVar u i) =
      β i * (1 - 2 * u i) * G.lap u i := by
    field_simp [hp_ne]
  rw [hcancel]
  ring

/-- **Universal Adjoint Second-Derivative Identity (All Connected Graphs `G`)**:
Along any connectome FKPP solution `u` on `I`, for any adjoint solution `ψ' = -J(u) ψ` and any
constrained parameter sensitivity `y` solving `y' = J(u) y + α' ⊙ p(u) - L u`, let `β = ρ α' - α`.
Then `F(t) = ρ ⟨ψ(t), y(t)⟩` has first derivative `F'(t) = ⟨ψ(t), u'(t) + β ⊙ p(u(t))⟩` and
second derivative `F''(t) = ρ ⟨ψ(t), M(u(t)) (β ⊙ p(u(t)))⟩`! -/
theorem adjoint_sensitivity_second_deriv {ρ : ℝ} {α α' : V → ℝ}
    {u y ψ : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I)
    (hy : ∀ t ∈ I, ∀ i, HasDerivAt (fun s => y s i)
      (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hψ : ∀ t ∈ I, ∀ i, HasDerivAt (fun s => ψ s i) (-G.fkppJacMul ρ α (u t) (ψ t) i) t)
    {t : ℝ} (ht : t ∈ I) :
    HasDerivAt (fun s => ρ * ∑ i : V, ψ s i * y s i)
      (∑ i : V, ψ t i * (G.fkppRHS ρ α (u t) i + (ρ * α' i - α i) * logVar (u t) i)) t ∧
    HasDerivAt (fun s => ∑ i : V, ψ s i * (G.fkppRHS ρ α (u s) i + (ρ * α' i - α i) * logVar (u s) i))
      (ρ * ∑ i : V, ψ t i * G.mulM (u t) (fun j => (ρ * α' j - α j) * logVar (u t) j) i) t := by
  let β : V → ℝ := fun i => ρ * α' i - α i
  have hF1 : HasDerivAt (fun s => ρ * ∑ i : V, ψ s i * y s i)
      (∑ i : V, ψ t i * (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i)) t := by
    have hsum : HasDerivAt (fun s => ∑ i : V, ψ s i * y s i)
        (∑ i : V, ((-G.fkppJacMul ρ α (u t) (ψ t) i) * y t i +
          ψ t i * (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i)))) t :=
      HasDerivAt.fun_sum (fun i _ => (hψ t ht i).mul (hy t ht i))
    have hmul := hsum.const_mul ρ
    have hval : ρ * ∑ i : V, ((-G.fkppJacMul ρ α (u t) (ψ t) i) * y t i +
          ψ t i * (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i))) =
        ∑ i : V, ψ t i * (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i) := by
      have hsymm := G.fkppJacMul_symm ρ α (u t) (ψ t) (y t)
      have hsplit : ∑ i : V, ((-G.fkppJacMul ρ α (u t) (ψ t) i) * y t i +
            ψ t i * (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i))) =
          -(∑ i : V, G.fkppJacMul ρ α (u t) (ψ t) i * y t i) +
          (∑ i : V, ψ t i * G.fkppJacMul ρ α (u t) (y t) i) +
          ∑ i : V, ψ t i * (α' i * logVar (u t) i - G.lap (u t) i) := by
        simp_rw [neg_mul, mul_add, Finset.sum_add_distrib, Finset.sum_neg_distrib]; ring
      rw [hsplit, ← hsymm, neg_add_cancel, zero_add, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      unfold fkppRHS; dsimp only [β]; ring
    rwa [hval] at hmul
  have hdu_rhs : ∀ i, HasDerivAt (fun s => G.fkppRHS ρ α (u s) i)
      (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i) t := by
    intro i
    have hlap_d : HasDerivAt (fun s => G.lap (u s) i) (G.lap (G.fkppRHS ρ α (u t)) i) t := by
      unfold lap
      have h := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ =>
        ((hsol.2 t ht i).sub (hsol.2 t ht j)).const_mul (G.W i j))
      simpa using h
    have hp_d : HasDerivAt (fun s => logVar (u s) i) ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) t := by
      unfold logVar
      have h := (hsol.2 t ht i).mul ((hsol.2 t ht i).const_sub (1 : ℝ))
      convert h using 1; ring
    have htot : HasDerivAt (fun s => G.fkppRHS ρ α (u s) i)
        (-ρ * G.lap (G.fkppRHS ρ α (u t)) i + α i * ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) t :=
      (hlap_d.const_mul (-ρ)).add (hp_d.const_mul (α i))
    have hval : -ρ * G.lap (G.fkppRHS ρ α (u t)) i + α i * ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) =
        G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i := by unfold fkppJacMul; ring
    rwa [hval] at htot
  have hdp_d : ∀ i, HasDerivAt (fun s => β i * logVar (u s) i)
      (β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) t := by
    intro i
    unfold logVar
    have h := ((hsol.2 t ht i).mul ((hsol.2 t ht i).const_sub (1 : ℝ))).const_mul (β i)
    convert h using 1; ring
  have hF2 : HasDerivAt (fun s => ∑ i : V, ψ s i * (G.fkppRHS ρ α (u s) i + β i * logVar (u s) i))
      (ρ * ∑ i : V, ψ t i * G.mulM (u t) (fun j => β j * logVar (u t) j) i) t := by
    have hterm : ∀ i : V, HasDerivAt (fun s => ψ s i * (G.fkppRHS ρ α (u s) i + β i * logVar (u s) i))
        ((-G.fkppJacMul ρ α (u t) (ψ t) i) * (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i) +
          ψ t i * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i +
            β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) t := fun i =>
      (hψ t ht i).mul ((hdu_rhs i).add (hdp_d i))
    have hsum := HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hterm i)
    have hval : ∑ i : V, ((-G.fkppJacMul ρ α (u t) (ψ t) i) *
          (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i) +
          ψ t i * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i +
            β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) =
        ρ * ∑ i : V, ψ t i * G.mulM (u t) (fun j => β j * logVar (u t) j) i := by
      have hsym1 := G.fkppJacMul_symm ρ α (u t) (ψ t) (G.fkppRHS ρ α (u t))
      have hsym2 := G.fkppJacMul_symm ρ α (u t) (ψ t) (fun j => β j * logVar (u t) j)
      have hsplit : ∑ i : V, ((-G.fkppJacMul ρ α (u t) (ψ t) i) *
            (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i) +
            ψ t i * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i +
              β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) =
          (-(∑ i : V, G.fkppJacMul ρ α (u t) (ψ t) i * G.fkppRHS ρ α (u t) i) +
            ∑ i : V, ψ t i * G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i) +
          (∑ i : V, ψ t i * (β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) -
            ∑ i : V, G.fkppJacMul ρ α (u t) (ψ t) i * (β i * logVar (u t) i)) := by
        have hrw : ∀ i : V, (-G.fkppJacMul ρ α (u t) (ψ t) i) *
              (G.fkppRHS ρ α (u t) i + β i * logVar (u t) i) +
              ψ t i * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i +
                β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) =
            (-(G.fkppJacMul ρ α (u t) (ψ t) i * G.fkppRHS ρ α (u t) i) +
              ψ t i * G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i) +
            (ψ t i * (β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) -
              G.fkppJacMul ρ α (u t) (ψ t) i * (β i * logVar (u t) i)) := fun i => by ring
        simp_rw [hrw, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib]
      rw [hsplit, ← hsym1, neg_add_cancel, zero_add, ← hsym2, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have hsub := G.logistic_scaled_drift_sub_jac_eq_rho_mulM ρ α (u t) β (hsol.1 t ht) i
      calc ψ t i * (β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) -
            ψ t i * G.fkppJacMul ρ α (u t) (fun j => β j * logVar (u t) j) i
          = ψ t i * (β i * (1 - 2 * u t i) * G.fkppRHS ρ α (u t) i -
              G.fkppJacMul ρ α (u t) (fun j => β j * logVar (u t) j) i) := by ring
        _ = ψ t i * (ρ * G.mulM (u t) (fun j => β j * logVar (u t) j) i) := by rw [hsub]
        _ = ρ * (ψ t i * G.mulM (u t) (fun j => β j * logVar (u t) j) i) := by ring
    rwa [hval] at hsum
  exact ⟨hF1, hF2⟩

/-- Explicit `K₂` formula for `G.mulM u v`. -/
lemma K2_mulM_eval (G : ConnectomeGraph (Fin 2)) (u v : Fin 2 → ℝ) (hu : ∀ i, 0 < u i ∧ u i < 1) :
    G.mulM u v 0 =
      (G.W 0 1 * (u 0 ^ 2 * (1 - u 1) + u 1 * (1 - u 0) ^ 2) / logVar u 0) * v 0 - G.W 0 1 * v 1 ∧
    G.mulM u v 1 =
      (G.W 0 1 * (u 1 ^ 2 * (1 - u 0) + u 0 * (1 - u 1) ^ 2) / logVar u 1) * v 1 - G.W 0 1 * v 0 := by
  have hp0 : logVar u 0 ≠ 0 := ne_of_gt (logVar_pos hu 0)
  have hp1 : logVar u 1 ≠ 0 := ne_of_gt (logVar_pos hu 1)
  constructor
  · unfold mulM lap
    rw [Fin.sum_univ_two, Fin.sum_univ_two, G.W_diag 0]
    simp only [zero_mul, zero_add]
    have hl0 : logVar u 0 = u 0 * (1 - u 0) := rfl
    field_simp [hp0]; rw [hl0]; ring
  · unfold mulM lap
    rw [Fin.sum_univ_two, Fin.sum_univ_two, G.W_diag 1, G.W_symm 1 0]
    simp only [zero_mul, add_zero]
    have hl1 : logVar u 1 = u 1 * (1 - u 1) := rfl
    field_simp [hp1]; rw [hl1]; ring

/-- **Opposite-Sign `β` Infinitesimal `m = 3` Injectivity on `K₂` (Arbitrary `ρ > 0`, Arbitrary
Finite `t₁ < t₂ < t₃`)**:
If `y` is a constrained sensitivity (`y(t₁) = y(t₂) = y(t₃) = 0`) along a `K₂` trajectory with
`β = ρ α' - α` having opposite (or one zero) signs `β 0 ≥ 0 ≥ β 1` (not both 0), and `ψ` is any
adjoint solution in `Q₄` (`ψ₀ > 0 > ψ₁`), then `F(t) = ρ ⟨ψ(t), y(t)⟩` is strictly convex
(`F''(t) > 0`), yielding an immediate contradiction with Rolle's theorem! -/
theorem k2_infinitesimal_m3_impossible_of_opposite_beta (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ}
    {u y ψ : ℝ → Fin 2 → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hψ : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => ψ s i)
      (-G.fkppJacMul ρ α (u t) (ψ t) i) t)
    (hψ_pos0 : ∀ t ∈ Set.Icc t₁ t₃, 0 < ψ t 0)
    (hψ_neg1 : ∀ t ∈ Set.Icc t₁ t₃, ψ t 1 < 0)
    (hβ0 : 0 ≤ ρ * α' 0 - α 0) (hβ1 : ρ * α' 1 - α 1 ≤ 0)
    (hβ_ne : ρ * α' 0 - α 0 ≠ 0 ∨ ρ * α' 1 - α 1 ≠ 0)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0) :
    False := by
  have hW : 0 < G.W 0 1 := G.K2_edge_pos
  let F : ℝ → ℝ := fun s => ρ * ∑ i : Fin 2, ψ s i * y s i
  let F' : ℝ → ℝ := fun s => ∑ i : Fin 2, ψ s i *
    (G.fkppRHS ρ α (u s) i + (ρ * α' i - α i) * logVar (u s) i)
  let F'' : ℝ → ℝ := fun s => ρ * ∑ i : Fin 2, ψ s i *
    G.mulM (u s) (fun j => (ρ * α' j - α j) * logVar (u s) j) i
  have hderivs : ∀ s ∈ Set.Icc t₁ t₃, HasDerivAt F (F' s) s ∧ HasDerivAt F' (F'' s) s :=
    fun s hs => G.adjoint_sensitivity_second_deriv hsol hy hψ hs
  have hF''_pos : ∀ s ∈ Set.Icc t₁ t₃, 0 < F'' s := by
    intro s hs
    dsimp only [F'']
    refine mul_pos hρ ?_
    rw [Fin.sum_univ_two]
    set v₀ : ℝ := (ρ * α' 0 - α 0) * logVar (u s) 0
    set v₁ : ℝ := (ρ * α' 1 - α 1) * logVar (u s) 1
    have hp0 : 0 < logVar (u s) 0 := logVar_pos (hsol.1 s hs) 0
    have hp1 : 0 < logVar (u s) 1 := logVar_pos (hsol.1 s hs) 1
    have hv0_nn : 0 ≤ v₀ := mul_nonneg hβ0 (le_of_lt hp0)
    have hv1_np : v₁ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hβ1 (le_of_lt hp1)
    have hv_ne : 0 < v₀ ∨ v₁ < 0 := by
      rcases hβ_ne with h0 | h1
      · exact Or.inl (mul_pos (lt_of_le_of_ne hβ0 (Ne.symm h0)) hp0)
      · exact Or.inr (mul_neg_of_neg_of_pos (lt_of_le_of_ne hβ1 h1) hp1)
    have hm0_pos : 0 < G.W 0 1 * (u s 0 ^ 2 * (1 - u s 1) + u s 1 * (1 - u s 0) ^ 2) / logVar (u s) 0 := by
      refine div_pos (mul_pos hW ?_) hp0
      have hu0 := hsol.1 s hs 0; have hu1 := hsol.1 s hs 1
      exact add_pos (mul_pos (sq_pos_of_pos hu0.1) (sub_pos.mpr hu1.2))
        (mul_pos hu1.1 (sq_pos_of_pos (sub_pos.mpr hu0.2)))
    have hm1_pos : 0 < G.W 0 1 * (u s 1 ^ 2 * (1 - u s 0) + u s 0 * (1 - u s 1) ^ 2) / logVar (u s) 1 := by
      refine div_pos (mul_pos hW ?_) hp1
      have hu0 := hsol.1 s hs 0; have hu1 := hsol.1 s hs 1
      exact add_pos (mul_pos (sq_pos_of_pos hu1.1) (sub_pos.mpr hu0.2))
        (mul_pos hu0.1 (sq_pos_of_pos (sub_pos.mpr hu1.2)))
    obtain ⟨hM0_eq, hM1_eq⟩ := G.K2_mulM_eval (u s) (fun j => (ρ * α' j - α j) * logVar (u s) j) (hsol.1 s hs)
    rw [hM0_eq, hM1_eq]
    have hM0_pos : 0 < (G.W 0 1 * (u s 0 ^ 2 * (1 - u s 1) + u s 1 * (1 - u s 0) ^ 2) / logVar (u s) 0) * v₀ -
        G.W 0 1 * v₁ := by rcases hv_ne with h0 | h1 <;> nlinarith
    have hM1_neg : (G.W 0 1 * (u s 1 ^ 2 * (1 - u s 0) + u s 0 * (1 - u s 1) ^ 2) / logVar (u s) 1) * v₁ -
        G.W 0 1 * v₀ < 0 := by rcases hv_ne with h0 | h1 <;> nlinarith
    exact add_pos (mul_pos (hψ_pos0 s hs) hM0_pos) (mul_pos_of_neg_of_neg (hψ_neg1 s hs) hM1_neg)
  have hF1 : F t₁ = 0 := by dsimp only [F]; simp [hy1]
  have hF2 : F t₂ = 0 := by dsimp only [F]; simp [hy2]
  have hF3 : F t₃ = 0 := by dsimp only [F]; simp [hy3]
  have hF'_strict : StrictMonoOn F' (Set.Icc t₁ t₃) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
      (fun s hs => (hderivs s hs).2.continuousAt.continuousWithinAt) ?_
    intro s hs; rw [interior_Icc] at hs
    have hsI : s ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hs.1, le_of_lt hs.2⟩
    rw [(hderivs s hsI).2.deriv]; exact hF''_pos s hsI
  obtain ⟨c₁, hc₁, hFc₁⟩ := exists_hasDerivAt_eq_zero ht12
    (fun s hs => (hderivs s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩).1.continuousAt.continuousWithinAt)
    (by rw [hF1, hF2])
    (fun s hs => (hderivs s ⟨le_of_lt hs.1, le_trans (le_of_lt hs.2) (le_of_lt ht23)⟩).1)
  obtain ⟨c₂, hc₂, hFc₂⟩ := exists_hasDerivAt_eq_zero ht23
    (fun s hs => (hderivs s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩).1.continuousAt.continuousWithinAt)
    (by rw [hF2, hF3])
    (fun s hs => (hderivs s ⟨le_trans (le_of_lt ht12) (le_of_lt hs.1), le_of_lt hs.2⟩).1)
  have hc12 : c₁ < c₂ := lt_trans hc₁.2 hc₂.1
  have hlt := hF'_strict ⟨le_of_lt hc₁.1, le_of_lt (lt_trans hc₁.2 ht23)⟩
    ⟨le_of_lt (lt_trans ht12 hc₂.1), le_of_lt hc₂.2⟩ hc12
  linarith

/-! ### 5. Exact `M(u) p(u)` Identity, Logit-Sensitivity Contraction Bound, & Equal-`β` Uniqueness on `K₂` -/

/-- **Exact `M(u) p(u)` Identity on `K₂`**: For every interior state `u ∈ (0, 1)²`,
`(M(u) p(u))_0 = (M(u) p(u))_1 = W_{01} (u_0 - u_1)^2 ≥ 0`! -/
lemma K2_mulM_logVar_eq_sq (G : ConnectomeGraph (Fin 2)) (u : Fin 2 → ℝ) (hu : ∀ i, 0 < u i ∧ u i < 1) :
    G.mulM u (logVar u) 0 = G.W 0 1 * (u 0 - u 1) ^ 2 ∧
    G.mulM u (logVar u) 1 = G.W 0 1 * (u 0 - u 1) ^ 2 := by
  obtain ⟨h0, h1⟩ := G.K2_mulM_eval u (logVar u) hu
  have hp0 : logVar u 0 ≠ 0 := ne_of_gt (logVar_pos hu 0)
  have hp1 : logVar u 1 ≠ 0 := ne_of_gt (logVar_pos hu 1)
  constructor
  · rw [h0, div_mul_cancel₀ _ hp0]; unfold logVar; ring
  · rw [h1, div_mul_cancel₀ _ hp1]; unfold logVar; ring

/-- **Logit-Sensitivity Contraction Bound on `K₂`**: For any `ρ > 0`, along any `K₂` FKPP
solution `u` on `[t₁, t₂]`, the single-node logit sensitivity `W = ∂_{α₁} z` (initialized at
`W(t₁) = 0`) satisfies `0 < W_0(t₂) < t₂ - t₁` and `0 < W_1(t₂) < t₂ - t₁` strictly! -/
theorem k2_logit_sensitivity_bounds (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α : Fin 2 → ℝ} {u W : ℝ → Fin 2 → ℝ} {t₁ t₂ : ℝ} (ht12 : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hW0 : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt (fun s => W s 0)
      (-ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) * W t 0 +
        ρ * G.W 0 1 * (logVar (u t) 1 / logVar (u t) 0) * (W t 1 - W t 0)) t)
    (hW1 : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt (fun s => W s 1)
      (1 - ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 1) * W t 1 +
        ρ * G.W 0 1 * (logVar (u t) 0 / logVar (u t) 1) * (W t 0 - W t 1)) t)
    (hinit0 : W t₁ 0 = 0) (hinit1 : W t₁ 1 = 0) :
    (0 < W t₂ 0 ∧ W t₂ 0 < t₂ - t₁) ∧ (0 < W t₂ 1 ∧ W t₂ 1 < t₂ - t₁) := by
  have hW_edge : 0 < G.W 0 1 := G.K2_edge_pos
  have hu0_c : ContinuousOn (fun t => u t 0) (Set.Icc t₁ t₂) :=
    fun t ht => (hsol.2 t ht 0).continuousAt.continuousWithinAt
  have hu1_c : ContinuousOn (fun t => u t 1) (Set.Icc t₁ t₂) :=
    fun t ht => (hsol.2 t ht 1).continuousAt.continuousWithinAt
  have hp0_c : ContinuousOn (fun t => logVar (u t) 0) (Set.Icc t₁ t₂) :=
    hu0_c.mul (continuousOn_const.sub hu0_c)
  have hp1_c : ContinuousOn (fun t => logVar (u t) 1) (Set.Icc t₁ t₂) :=
    hu1_c.mul (continuousOn_const.sub hu1_c)
  -- Compactness of `[t₁, t₂]` gives uniform positive bounds on coefficients!
  let ρ01 : ℝ → ℝ := fun t => ρ * G.W 0 1 * (logVar (u t) 1 / logVar (u t) 0)
  let ρ10 : ℝ → ℝ := fun t => ρ * G.W 0 1 * (logVar (u t) 0 / logVar (u t) 1)
  let μ0 : ℝ → ℝ := fun t => -ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) - ρ01 t
  let μ1 : ℝ → ℝ := fun t => -ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 1) - ρ10 t
  have hρ01_c : ContinuousOn ρ01 (Set.Icc t₁ t₂) :=
    continuousOn_const.mul (hp1_c.div hp0_c (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 0)))
  have hρ10_c : ContinuousOn ρ10 (Set.Icc t₁ t₂) :=
    continuousOn_const.mul (hp0_c.div hp1_c (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 1)))
  have hμ0_c : ContinuousOn μ0 (Set.Icc t₁ t₂) :=
    (continuousOn_const.mul (((hu0_c.sub hu1_c).pow 2).div hp0_c
      (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 0)))).sub hρ01_c
  have hμ1_c : ContinuousOn μ1 (Set.Icc t₁ t₂) :=
    (continuousOn_const.mul (((hu0_c.sub hu1_c).pow 2).div hp1_c
      (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 1)))).sub hρ10_c
  obtain ⟨R1, hR1⟩ := isCompact_Icc.exists_bound_of_continuousOn hρ01_c
  obtain ⟨R2, hR2⟩ := isCompact_Icc.exists_bound_of_continuousOn hρ10_c
  obtain ⟨M1, hM1⟩ := isCompact_Icc.exists_bound_of_continuousOn hμ0_c
  obtain ⟨M2, hM2⟩ := isCompact_Icc.exists_bound_of_continuousOn hμ1_c
  let R : ℝ := max 0 (max R1 R2)
  let M : ℝ := max 0 (max M1 M2)
  have hR_nn : 0 ≤ R := le_max_left _ _
  have hM_nn : 0 ≤ M := le_max_left _ _
  have hρ01_pos : ∀ t ∈ Set.Icc t₁ t₂, 0 < ρ01 t := fun t ht =>
    mul_pos (mul_pos hρ hW_edge) (div_pos (logVar_pos (hsol.1 t ht) 1) (logVar_pos (hsol.1 t ht) 0))
  have hρ10_pos : ∀ t ∈ Set.Icc t₁ t₂, 0 < ρ10 t := fun t ht =>
    mul_pos (mul_pos hρ hW_edge) (div_pos (logVar_pos (hsol.1 t ht) 0) (logVar_pos (hsol.1 t ht) 1))
  have hρ01_le : ∀ t ∈ Set.Icc t₁ t₂, ρ01 t ≤ R := fun t ht =>
    le_trans (le_trans (le_abs_self _) (by simpa [Real.norm_eq_abs] using hR1 t ht))
      (le_trans (le_max_left _ _) (le_max_right _ _))
  have hρ10_le : ∀ t ∈ Set.Icc t₁ t₂, ρ10 t ≤ R := fun t ht =>
    le_trans (le_trans (le_abs_self _) (by simpa [Real.norm_eq_abs] using hR2 t ht))
      (le_trans (le_max_right _ _) (le_max_right _ _))
  have hμ0_lo : ∀ t ∈ Set.Icc t₁ t₂, -M ≤ μ0 t := fun t ht => by
    have h : |μ0 t| ≤ M1 := by simpa [Real.norm_eq_abs] using hM1 t ht
    have hle : M1 ≤ M := le_trans (le_max_left _ _) (le_max_right _ _)
    linarith [(abs_le.mp h).1]
  have hμ0_hi : ∀ t ∈ Set.Icc t₁ t₂, μ0 t ≤ M := fun t ht => by
    have h : |μ0 t| ≤ M1 := by simpa [Real.norm_eq_abs] using hM1 t ht
    have hle : M1 ≤ M := le_trans (le_max_left _ _) (le_max_right _ _)
    linarith [(abs_le.mp h).2]
  have hμ1_lo : ∀ t ∈ Set.Icc t₁ t₂, -M ≤ μ1 t := fun t ht => by
    have h : |μ1 t| ≤ M2 := by simpa [Real.norm_eq_abs] using hM2 t ht
    have hle : M2 ≤ M := le_trans (le_max_right _ _) (le_max_right _ _)
    linarith [(abs_le.mp h).1]
  have hμ1_hi : ∀ t ∈ Set.Icc t₁ t₂, μ1 t ≤ M := fun t ht => by
    have h : |μ1 t| ≤ M2 := by simpa [Real.norm_eq_abs] using hM2 t ht
    have hle : M2 ≤ M := le_trans (le_max_right _ _) (le_max_right _ _)
    linarith [(abs_le.mp h).2]
  -- Part 1: `0 < W(t₂)` via `coop2_strictPos_of_nonneg_forcing` with forcing `(0, 1)`!
  have hW_pos := coop2_strictPos_of_nonneg_forcing (w₀ := fun t => W t 0) (w₁ := fun t => W t 1)
    ht12 hM_nn hR_nn
    (fun t ht => by convert hW0 t ht using 1; dsimp only [μ0, ρ01]; ring)
    (fun t ht => by convert hW1 t ht using 1; dsimp only [μ1, ρ10]; ring)
    hρ01_pos hρ01_le hρ10_pos hρ10_le hμ0_lo hμ0_hi hμ1_lo hμ1_hi
    (le_of_eq hinit0.symm) (le_of_eq hinit1.symm)
    (fun _ _ => le_rfl) (fun _ _ => zero_le_one)
    continuousOn_const continuousOn_const
    ⟨t₁, Set.left_mem_Icc.mpr (le_of_lt ht12), Or.inr zero_lt_one⟩
  -- Part 2: `E_i(t) = (t - t₁) - W_i(t) > 0` via `coop2_strictPos_of_nonneg_forcing`!
  let E0 : ℝ → ℝ := fun t => (t - t₁) - W t 0
  let E1 : ℝ → ℝ := fun t => (t - t₁) - W t 1
  let H0 : ℝ → ℝ := fun t => 1 + ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) * (t - t₁)
  let H1 : ℝ → ℝ := fun t => ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 1) * (t - t₁)
  have hE0_d : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt E0 (μ0 t * E0 t + ρ01 t * E1 t + H0 t) t := by
    intro t ht
    have hd : HasDerivAt E0 (1 - (-ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) * W t 0 +
        ρ * G.W 0 1 * (logVar (u t) 1 / logVar (u t) 0) * (W t 1 - W t 0))) t :=
      ((hasDerivAt_id t).sub_const t₁).sub (hW0 t ht)
    have hval : 1 - (-ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) * W t 0 +
        ρ * G.W 0 1 * (logVar (u t) 1 / logVar (u t) 0) * (W t 1 - W t 0)) =
        μ0 t * E0 t + ρ01 t * E1 t + H0 t := by dsimp only [E0, E1, μ0, ρ01, H0]; ring
    rwa [hval] at hd
  have hE1_d : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt E1 (ρ10 t * E0 t + μ1 t * E1 t + H1 t) t := by
    intro t ht
    have hd : HasDerivAt E1 (1 - (1 - ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 1) * W t 1 +
        ρ * G.W 0 1 * (logVar (u t) 0 / logVar (u t) 1) * (W t 0 - W t 1))) t :=
      ((hasDerivAt_id t).sub_const t₁).sub (hW1 t ht)
    have hval : 1 - (1 - ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 1) * W t 1 +
        ρ * G.W 0 1 * (logVar (u t) 0 / logVar (u t) 1) * (W t 0 - W t 1)) =
        ρ10 t * E0 t + μ1 t * E1 t + H1 t := by dsimp only [E0, E1, μ1, ρ10, H1]; ring
    rwa [hval] at hd
  have hH0_c : ContinuousOn H0 (Set.Icc t₁ t₂) :=
    continuousOn_const.add ((continuousOn_const.mul (((hu0_c.sub hu1_c).pow 2).div hp0_c
      (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 0)))).mul (continuousOn_id.sub continuousOn_const))
  have hH1_c : ContinuousOn H1 (Set.Icc t₁ t₂) :=
    (continuousOn_const.mul (((hu0_c.sub hu1_c).pow 2).div hp1_c
      (fun t ht => ne_of_gt (logVar_pos (hsol.1 t ht) 1)))).mul (continuousOn_id.sub continuousOn_const)
  have hE_pos := coop2_strictPos_of_nonneg_forcing ht12 hM_nn hR_nn hE0_d hE1_d
    hρ01_pos hρ01_le hρ10_pos hρ10_le hμ0_lo hμ0_hi hμ1_lo hμ1_hi
    (by dsimp only [E0]; linarith) (by dsimp only [E1]; linarith)
    (fun t ht => by
      dsimp only [H0]
      have hterm : 0 ≤ ρ * G.W 0 1 * ((u t 0 - u t 1) ^ 2 / logVar (u t) 0) * (t - t₁) :=
        mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt hρ) (le_of_lt hW_edge))
          (div_nonneg (sq_nonneg _) (le_of_lt (logVar_pos (hsol.1 t ht) 0)))) (sub_nonneg.mpr ht.1)
      linarith)
    (fun t ht => by
      dsimp only [H1]
      exact mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt hρ) (le_of_lt hW_edge))
        (div_nonneg (sq_nonneg _) (le_of_lt (logVar_pos (hsol.1 t ht) 1)))) (sub_nonneg.mpr ht.1))
    hH0_c hH1_c
    ⟨t₁, Set.left_mem_Icc.mpr (le_of_lt ht12), Or.inl (by dsimp only [H0]; simp)⟩
  dsimp only [E0, E1] at hE_pos
  exact ⟨⟨hW_pos.1, by linarith [hE_pos.1]⟩, ⟨hW_pos.2, by linarith [hE_pos.2]⟩⟩

/-- **Equal-`β` Infinitesimal `m = 3` Injectivity on `K₂` (`0 < b`, Arbitrary `ρ > 0`, Arbitrary
Finite `t₁ < t₂ < t₃`)**:
If `y(t₁) = y(t₂) = y(t₃) = 0` along any non-uniform-homogeneous `K₂` trajectory and
`ρ α'_0 - α_0 = ρ α'_1 - α_1 = b > 0`, then:
1. `ỹ = ρ y - (t - t₁) u'` forces `z'(t₂) < (0, 0)`,
2. `D = (t - t₁)(u' + b p) - ρ y` has forcing `ρ (t - t₁) b M(u) p(u) = ρ (t - t₁) b W₀₁ (u₀ - u₁)² (1, 1) ≥ 0`
   (strictly positive somewhere by `no_two_uniform_snapshots`), forcing `z'(t₂) > (-b, -b)`,
3. Hence `M_-(t) ≥ M_-(t₂) > -b` on all of `[t₂, t₃]`, putting `H(t) ∈ Q₁` everywhere on `[t₂, t₃]`,
4. Contradicting `coop2_no_Q1_to_Q2_return`! -/
theorem k2_infinitesimal_m3_impossible_of_equal_beta_pos (G : ConnectomeGraph (Fin 2))
    {ρ b : ℝ} (hρ : 0 < ρ) (hb : 0 < b) {α α' : Fin 2 → ℝ}
    {u y : ℝ → Fin 2 → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j : Fin 2, u t₁ i = u t₁ j) ∧ (∀ i j : Fin 2, α i = α j)))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      (G.fkppJacMul ρ α (u t) (y t) i + (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hβ0 : ρ * α' 0 - α 0 = b) (hβ1 : ρ * α' 1 - α 1 = b)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0) :
    False := by
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hW : 0 < G.W 0 1 := G.K2_edge_pos
  have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsub23 : Set.Icc t₂ t₃ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt ht12)
  have hβ : ∀ i : Fin 2, ρ * α' i - α i = b := fun i => by fin_cases i <;> assumption
  -- Uniform bounds on Jacobian entries on `[t₁, t₃]`
  let μ0 : ℝ → ℝ := fun t => -ρ * G.W 0 1 + α 0 * (1 - 2 * u t 0)
  let μ1 : ℝ → ℝ := fun t => -ρ * G.W 0 1 + α 1 * (1 - 2 * u t 1)
  let ρc : ℝ → ℝ := fun _ => ρ * G.W 0 1
  have hρc_pos : ∀ t ∈ Set.Icc t₁ t₃, 0 < ρc t := fun _ _ => mul_pos hρ hW
  let R : ℝ := ρ * G.W 0 1
  have hR_nn : 0 ≤ R := le_of_lt (mul_pos hρ hW)
  let M : ℝ := ρ * G.W 0 1 + |α 0| + |α 1|
  have hM_nn : 0 ≤ M := by dsimp only [M]; linarith [abs_nonneg (α 0), abs_nonneg (α 1)]
  have hμ0_bd : ∀ t ∈ Set.Icc t₁ t₃, -M ≤ μ0 t ∧ μ0 t ≤ M := by
    intro t ht
    have hu0 := hsol.1 t ht 0
    have h1 : |1 - 2 * u t 0| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
    have h2 : |α 0 * (1 - 2 * u t 0)| ≤ |α 0| := by
      rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) h1
    dsimp only [μ0, M]; constructor <;> linarith [(abs_le.mp h2).1, (abs_le.mp h2).2, abs_nonneg (α 1)]
  have hμ1_bd : ∀ t ∈ Set.Icc t₁ t₃, -M ≤ μ1 t ∧ μ1 t ≤ M := by
    intro t ht
    have hu1 := hsol.1 t ht 1
    have h1 : |1 - 2 * u t 1| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
    have h2 : |α 1 * (1 - 2 * u t 1)| ≤ |α 1| := by
      rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) h1
    dsimp only [μ1, M]; constructor <;> linarith [(abs_le.mp h2).1, (abs_le.mp h2).2, abs_nonneg (α 0)]
  -- Helper: `K₂` Jacobian expansion
  have hJac0 : ∀ t (ξ : Fin 2 → ℝ), G.fkppJacMul ρ α (u t) ξ 0 = μ0 t * ξ 0 + ρc t * ξ 1 := by
    intro t ξ; unfold fkppJacMul lap; rw [Fin.sum_univ_two, G.W_diag 0]; dsimp only [μ0, ρc]; ring
  have hJac1 : ∀ t (ξ : Fin 2 → ℝ), G.fkppJacMul ρ α (u t) ξ 1 = ρc t * ξ 0 + μ1 t * ξ 1 := by
    intro t ξ; unfold fkppJacMul lap; rw [Fin.sum_univ_two, G.W_diag 1, G.W_symm 1 0]; dsimp only [μ1, ρc]; ring
  have hu0_c : ContinuousOn (fun t => u t 0) (Set.Icc t₁ t₃) :=
    fun t ht => (hsol.2 t ht 0).continuousAt.continuousWithinAt
  have hu1_c : ContinuousOn (fun t => u t 1) (Set.Icc t₁ t₃) :=
    fun t ht => (hsol.2 t ht 1).continuousAt.continuousWithinAt
  have hp0_c : ContinuousOn (fun t => logVar (u t) 0) (Set.Icc t₁ t₃) :=
    hu0_c.mul (continuousOn_const.sub hu0_c)
  have hp1_c : ContinuousOn (fun t => logVar (u t) 1) (Set.Icc t₁ t₃) :=
    hu1_c.mul (continuousOn_const.sub hu1_c)
  have hdu_d : ∀ t ∈ Set.Icc t₁ t₃, ∀ i : Fin 2,
      HasDerivAt (fun s => G.fkppRHS ρ α (u s) i) (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i) t := by
    intro t ht i
    have hlap_d : HasDerivAt (fun s => G.lap (u s) i) (G.lap (G.fkppRHS ρ α (u t)) i) t := by
      unfold lap
      simpa using HasDerivAt.fun_sum (u := Finset.univ) (fun j _ =>
        ((hsol.2 t ht i).sub (hsol.2 t ht j)).const_mul (G.W i j))
    have hp_d : HasDerivAt (fun s => logVar (u s) i) ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) t := by
      unfold logVar; convert (hsol.2 t ht i).mul ((hsol.2 t ht i).const_sub (1 : ℝ)) using 1; ring
    have htot : HasDerivAt (fun s => G.fkppRHS ρ α (u s) i)
        (-ρ * G.lap (G.fkppRHS ρ α (u t)) i + α i * ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) t :=
      (hlap_d.const_mul (-ρ)).add (hp_d.const_mul (α i))
    have hval : -ρ * G.lap (G.fkppRHS ρ α (u t)) i + α i * ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) =
        G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) i := by unfold fkppJacMul; ring
    rwa [hval] at htot
  -- Step 1: `D_i(t) = (t - t₁) * (u'_i(t) + b * p_i(t)) - ρ * y_i(t)` has forcing `ρ (t - t₁) b W₀₁ (u₀ - u₁)²`!
  let D0 : ℝ → ℝ := fun t => (t - t₁) * (G.fkppRHS ρ α (u t) 0 + b * logVar (u t) 0) - ρ * y t 0
  let D1 : ℝ → ℝ := fun t => (t - t₁) * (G.fkppRHS ρ α (u t) 1 + b * logVar (u t) 1) - ρ * y t 1
  let HD : ℝ → ℝ := fun t => ρ * (t - t₁) * b * G.W 0 1 * (u t 0 - u t 1) ^ 2
  have hD0_d : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt D0 (μ0 t * D0 t + ρc t * D1 t + HD t) t := by
    intro t ht
    have ht3 := hsub12 ht
    have hp_d : HasDerivAt (fun s => b * logVar (u s) 0) (b * (1 - 2 * u t 0) * G.fkppRHS ρ α (u t) 0) t := by
      unfold logVar; convert ((hsol.2 t ht3 0).mul ((hsol.2 t ht3 0).const_sub (1 : ℝ))).const_mul b using 1; ring
    have hd : HasDerivAt D0
        ((1 * (G.fkppRHS ρ α (u t) 0 + b * logVar (u t) 0) +
          (t - t₁) * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) 0 +
            b * (1 - 2 * u t 0) * G.fkppRHS ρ α (u t) 0)) -
          ρ * (G.fkppJacMul ρ α (u t) (y t) 0 + (α' 0 * logVar (u t) 0 - G.lap (u t) 0))) t :=
      (((hasDerivAt_id t).sub_const t₁).mul ((hdu_d t ht3 0).add hp_d)).sub ((hy t ht3 0).const_mul ρ)
    have hM_id := G.logistic_scaled_drift_sub_jac_eq_rho_mulM ρ α (u t) (fun _ => b) (hsol.1 t ht3) 0
    have hM_sq := (G.K2_mulM_logVar_eq_sq (u t) (hsol.1 t ht3)).1
    have hM_scale : G.mulM (u t) (fun j => b * logVar (u t) j) 0 = b * G.mulM (u t) (logVar (u t)) 0 := by
      unfold mulM lap; simp [Fin.sum_univ_two]; ring
    rw [hM_scale, hM_sq] at hM_id
    have hJy := hJac0 t (y t)
    have hJdu := hJac0 t (G.fkppRHS ρ α (u t))
    have hJbp := hJac0 t (fun j => b * logVar (u t) j)
    have hterm : b * (1 - 2 * u t 0) * G.fkppRHS ρ α (u t) 0 =
        μ0 t * (b * logVar (u t) 0) + ρc t * (b * logVar (u t) 1) +
        ρ * (b * (G.W 0 1 * (u t 0 - u t 1) ^ 2)) := by linarith [hM_id, hJbp]
    have hsub_u : ρ * (α' 0 * logVar (u t) 0 - G.lap (u t) 0) =
        G.fkppRHS ρ α (u t) 0 + b * logVar (u t) 0 := by unfold fkppRHS; rw [← hβ0]; ring
    have hval : (1 * (G.fkppRHS ρ α (u t) 0 + b * logVar (u t) 0) +
          (t - t₁) * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) 0 +
            b * (1 - 2 * u t 0) * G.fkppRHS ρ α (u t) 0)) -
          ρ * (G.fkppJacMul ρ α (u t) (y t) 0 + (α' 0 * logVar (u t) 0 - G.lap (u t) 0)) =
        μ0 t * D0 t + ρc t * D1 t + HD t := by
      rw [hJy, hJdu, hterm, mul_add ρ, hsub_u]
      dsimp only [D0, D1, HD]; ring
    rwa [hval] at hd
  have hD1_d : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt D1 (ρc t * D0 t + μ1 t * D1 t + HD t) t := by
    intro t ht
    have ht3 := hsub12 ht
    have hp_d : HasDerivAt (fun s => b * logVar (u s) 1) (b * (1 - 2 * u t 1) * G.fkppRHS ρ α (u t) 1) t := by
      unfold logVar; convert ((hsol.2 t ht3 1).mul ((hsol.2 t ht3 1).const_sub (1 : ℝ))).const_mul b using 1; ring
    have hd : HasDerivAt D1
        ((1 * (G.fkppRHS ρ α (u t) 1 + b * logVar (u t) 1) +
          (t - t₁) * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) 1 +
            b * (1 - 2 * u t 1) * G.fkppRHS ρ α (u t) 1)) -
          ρ * (G.fkppJacMul ρ α (u t) (y t) 1 + (α' 1 * logVar (u t) 1 - G.lap (u t) 1))) t :=
      (((hasDerivAt_id t).sub_const t₁).mul ((hdu_d t ht3 1).add hp_d)).sub ((hy t ht3 1).const_mul ρ)
    have hM_id := G.logistic_scaled_drift_sub_jac_eq_rho_mulM ρ α (u t) (fun _ => b) (hsol.1 t ht3) 1
    have hM_sq := (G.K2_mulM_logVar_eq_sq (u t) (hsol.1 t ht3)).2
    have hM_scale : G.mulM (u t) (fun j => b * logVar (u t) j) 1 = b * G.mulM (u t) (logVar (u t)) 1 := by
      unfold mulM lap; simp [Fin.sum_univ_two]; ring
    rw [hM_scale, hM_sq] at hM_id
    have hJy := hJac1 t (y t)
    have hJdu := hJac1 t (G.fkppRHS ρ α (u t))
    have hJbp := hJac1 t (fun j => b * logVar (u t) j)
    have hterm : b * (1 - 2 * u t 1) * G.fkppRHS ρ α (u t) 1 =
        ρc t * (b * logVar (u t) 0) + μ1 t * (b * logVar (u t) 1) +
        ρ * (b * (G.W 0 1 * (u t 0 - u t 1) ^ 2)) := by linarith [hM_id, hJbp]
    have hsub_u : ρ * (α' 1 * logVar (u t) 1 - G.lap (u t) 1) =
        G.fkppRHS ρ α (u t) 1 + b * logVar (u t) 1 := by unfold fkppRHS; rw [← hβ1]; ring
    have hval : (1 * (G.fkppRHS ρ α (u t) 1 + b * logVar (u t) 1) +
          (t - t₁) * (G.fkppJacMul ρ α (u t) (G.fkppRHS ρ α (u t)) 1 +
            b * (1 - 2 * u t 1) * G.fkppRHS ρ α (u t) 1)) -
          ρ * (G.fkppJacMul ρ α (u t) (y t) 1 + (α' 1 * logVar (u t) 1 - G.lap (u t) 1)) =
        ρc t * D0 t + μ1 t * D1 t + HD t := by
      rw [hJy, hJdu, hterm, mul_add ρ, hsub_u]
      dsimp only [D0, D1, HD]; ring
    rwa [hval] at hd
  -- Non-uniformity at some `s* ∈ (t₁, t₂]` by `no_two_uniform_snapshots` + continuity!
  have hex_nu : ∃ s ∈ Set.Icc t₁ t₂, t₁ < s ∧ u s 0 ≠ u s 1 := by
    by_cases h1 : u t₁ 0 = u t₁ 1
    · have hunif1 : ∀ i j : Fin 2, u t₁ i = u t₁ j := fun i j => by fin_cases i <;> fin_cases j <;> simp [h1]
      have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
        ⟨fun t ht => hsol.1 t (hsub12 ht), fun t ht => hsol.2 t (hsub12 ht)⟩
      have hnu2 := G.no_two_uniform_snapshots hρ ht12 hsol12 hnot_unif hunif1
      have hne2 : u t₂ 0 ≠ u t₂ 1 := by
        intro heq; exact hnu2 (fun i j => by fin_cases i <;> fin_cases j <;> simp [heq])
      exact ⟨t₂, Set.right_mem_Icc.mpr (le_of_lt ht12), ht12, hne2⟩
    · have hcont : ContinuousOn (fun t => u t 0 - u t 1) (Set.Icc t₁ t₂) :=
        (hu0_c.mono hsub12).sub (hu1_c.mono hsub12)
      have hev := (hcont t₁ (Set.left_mem_Icc.mpr (le_of_lt ht12))).eventually
        (isOpen_ne.mem_nhds (sub_ne_zero.mpr h1))
      rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
      obtain ⟨δ, hδ, hprop⟩ := hev
      let s := t₁ + min (δ / 2) ((t₂ - t₁) / 2)
      have hs1 : t₁ < s := by dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr ht12))]
      have hs2 : s ≤ t₂ := by dsimp only [s]; linarith [min_le_right (δ / 2) ((t₂ - t₁) / 2)]
      have hdist : dist s t₁ < δ := by
        rw [Real.dist_eq, abs_lt]
        have hle : min (δ / 2) ((t₂ - t₁) / 2) ≤ δ / 2 := min_le_left _ _
        dsimp only [s]; constructor <;> linarith
      exact ⟨s, ⟨le_of_lt hs1, hs2⟩, hs1, sub_ne_zero.mp (hprop hdist ⟨le_of_lt hs1, hs2⟩)⟩
  obtain ⟨sstar, hsstar_I, hsstar_gt, hnu⟩ := hex_nu
  have hHD_c : ContinuousOn HD (Set.Icc t₁ t₂) :=
    ((((continuousOn_const.mul (continuousOn_id.sub continuousOn_const)).mul continuousOn_const).mul
      continuousOn_const).mul (((hu0_c.mono hsub12).sub (hu1_c.mono hsub12)).pow 2))
  have hHD_nn : ∀ t ∈ Set.Icc t₁ t₂, 0 ≤ HD t := fun t ht => by
    dsimp only [HD]
    exact mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt hρ) (sub_nonneg.mpr ht.1)) (le_of_lt hb))
      (le_of_lt hW)) (sq_nonneg _)
  have hD_pos := coop2_strictPos_of_nonneg_forcing ht12 hM_nn hR_nn hD0_d hD1_d
    (fun t ht => hρc_pos t (hsub12 ht)) (fun _ _ => le_rfl)
    (fun t ht => hρc_pos t (hsub12 ht)) (fun _ _ => le_rfl)
    (fun t ht => (hμ0_bd t (hsub12 ht)).1) (fun t ht => (hμ0_bd t (hsub12 ht)).2)
    (fun t ht => (hμ1_bd t (hsub12 ht)).1) (fun t ht => (hμ1_bd t (hsub12 ht)).2)
    (by dsimp only [D0]; simp [hy1]) (by dsimp only [D1]; simp [hy1])
    hHD_nn hHD_nn hHD_c hHD_c
    ⟨sstar, hsstar_I, Or.inl (by
      dsimp only [HD]
      exact mul_pos (mul_pos (mul_pos (mul_pos hρ (sub_pos.mpr hsstar_gt)) hb) hW)
        (sq_pos_of_ne_zero (sub_ne_zero.mpr hnu)))⟩
  -- Step 2: At `t₂`, `z'_i(t₂) + b > 0` for both `i`, so `M_-(t₂) > -b` and `H_i(t) > 0` on all of `[t₂, t₃]`!
  have ht2_I : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have hvel_gt : ∀ i : Fin 2, -b < G.logitVel ρ α (u t₂) i := by
    intro i
    have hp_pos : 0 < logVar (u t₂) i := logVar_pos (hsol.1 t₂ ht2_I) i
    have hD_i : 0 < (t₂ - t₁) * (G.fkppRHS ρ α (u t₂) i + b * logVar (u t₂) i) := by
      fin_cases i
      · simpa [D0, hy2] using hD_pos.1
      · simpa [D1, hy2] using hD_pos.2
    have hsum_pos : 0 < G.fkppRHS ρ α (u t₂) i + b * logVar (u t₂) i :=
      pos_of_mul_pos_right hD_i (le_of_lt (sub_pos.mpr ht12))
    have hrew : G.fkppRHS ρ α (u t₂) i = G.logitVel ρ α (u t₂) i * logVar (u t₂) i := by
      unfold fkppRHS logitVel diffRatio; field_simp [ne_of_gt hp_pos]; ring
    rw [hrew] at hsum_pos
    nlinarith
  have hM_min_gt : -b < G.logitVelMin ρ α (u t₂) := by
    unfold logitVelMin
    refine lt_min (by linarith) ?_
    rw [Finset.lt_inf'_iff]; intro i _; exact hvel_gt i
  have hH_pos : ∀ t ∈ Set.Icc t₂ t₃, ∀ i : Fin 2, 0 < α' i * logVar (u t) i - G.lap (u t) i := by
    intro t ht i
    have ht3 := hsub23 ht
    have hmono := G.logitVelMin_monotone (le_of_lt hρ) hsol ht2_I ht3 ht.1
    have hle_vel : G.logitVelMin ρ α (u t) ≤ G.logitVel ρ α (u t) i :=
      le_trans (min_le_right _ _) (Finset.inf'_le _ (Finset.mem_univ i))
    have hvel_t : -b < G.logitVel ρ α (u t) i := lt_of_lt_of_le hM_min_gt (le_trans hmono hle_vel)
    have hp_pos : 0 < logVar (u t) i := logVar_pos (hsol.1 t ht3) i
    have hrew : ρ * (α' i * logVar (u t) i - G.lap (u t) i) =
        (G.logitVel ρ α (u t) i + b) * logVar (u t) i := by
      unfold logitVel diffRatio; rw [← hβ i]; field_simp [ne_of_gt hp_pos]; ring
    have hprod : 0 < ρ * (α' i * logVar (u t) i - G.lap (u t) i) := by
      rw [hrew]; exact mul_pos (by linarith) hp_pos
    exact pos_of_mul_pos_right hprod (le_of_lt hρ)
  -- Step 3: Forward cooperative strict positivity on `[t₂, t₃]` gives `0 < y(t₃)`, contradicting `y(t₃) = 0`!
  let H0 : ℝ → ℝ := fun t => α' 0 * logVar (u t) 0 - G.lap (u t) 0
  let H1 : ℝ → ℝ := fun t => α' 1 * logVar (u t) 1 - G.lap (u t) 1
  have hH0_c : ContinuousOn H0 (Set.Icc t₂ t₃) := by
    have hlap0 : ∀ t, G.lap (u t) 0 = G.W 0 1 * (u t 0 - u t 1) := fun t => by
      unfold lap; rw [Fin.sum_univ_two, G.W_diag 0]; ring
    dsimp only [H0]; simp_rw [hlap0]
    exact (continuousOn_const.mul (hp0_c.mono hsub23)).sub
      (continuousOn_const.mul ((hu0_c.mono hsub23).sub (hu1_c.mono hsub23)))
  have hH1_c : ContinuousOn H1 (Set.Icc t₂ t₃) := by
    have hlap1 : ∀ t, G.lap (u t) 1 = G.W 0 1 * (u t 1 - u t 0) := fun t => by
      unfold lap; rw [Fin.sum_univ_two, G.W_diag 1, G.W_symm 1 0]; ring
    dsimp only [H1]; simp_rw [hlap1]
    exact (continuousOn_const.mul (hp1_c.mono hsub23)).sub
      (continuousOn_const.mul ((hu1_c.mono hsub23).sub (hu0_c.mono hsub23)))
  have hy3_pos := coop2_strictPos_of_nonneg_forcing (w₀ := fun t => y t 0) (w₁ := fun t => y t 1)
    ht23 hM_nn hR_nn
    (fun t ht => by have h := hy t (hsub23 ht) 0; rw [hJac0 t (y t)] at h; exact h)
    (fun t ht => by have h := hy t (hsub23 ht) 1; rw [hJac1 t (y t)] at h; exact h)
    (fun t ht => hρc_pos t (hsub23 ht)) (fun _ _ => le_rfl)
    (fun t ht => hρc_pos t (hsub23 ht)) (fun _ _ => le_rfl)
    (fun t ht => (hμ0_bd t (hsub23 ht)).1) (fun t ht => (hμ0_bd t (hsub23 ht)).2)
    (fun t ht => (hμ1_bd t (hsub23 ht)).1) (fun t ht => (hμ1_bd t (hsub23 ht)).2)
    (by simp [hy2]) (by simp [hy2])
    (fun t ht => le_of_lt (hH_pos t ht 0))
    (fun t ht => le_of_lt (hH_pos t ht 1))
    hH0_c hH1_c
    ⟨t₂, Set.left_mem_Icc.mpr (le_of_lt ht23), Or.inl (hH_pos t₂ (Set.left_mem_Icc.mpr (le_of_lt ht23)) 0)⟩
  have hy3_0 : y t₃ 0 = 0 := by simp [hy3]
  linarith [hy3_pos.1]

end ConnectomeGraph
end ConnectomeFKPP
end
