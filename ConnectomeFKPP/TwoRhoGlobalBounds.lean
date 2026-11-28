import ConnectomeFKPP.Basic
import ConnectomeFKPP.LargeRhoGlobal
import ConnectomeFKPP.TwoRhoK2
import ConnectomeFKPP.GlobalContraction

/-!
# Global Two-Diffusivity Chord Bounds, Independent-Set Fixed-`ρ` `m = 2` Uniqueness,
and Complete Arbitrary-`ρ` Infinitesimal `m = 3` Reduction on `K₂`

This module establishes four machine-checked arbitrary-`ρ` results on arbitrary connected
weighted graphs `G = (V, E, W)` and on `K₂`:

1. **Global Finite-Difference Chord Bounds (All Connected Graphs `G`, Arbitrary `0 < ρ₁ < ρ₂`)**:
   Using `timeScale_isFKPPSolution` and `logit_shift_comparison_strict`, whenever two distinct
   diffusivities `0 < ρ₁ < ρ₂` match at two scans `u(t₁) = v(t₁)` and `u(t₂) = v(t₂)` on a
   non-uniform trajectory, the finite-difference parameter vector
   `β_fin i = (ρ₁ * α₂ i - ρ₂ * α₁ i) / (ρ₂ - ρ₁)` strictly bounds every nodal logit chord of `v`
   across the lag `Δτ = ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)`:
   `|(logit (v t₂ i) - logit (v (t₂ - Δτ) i)) / Δτ| < ‖β_fin‖_∞`
   (`general_graph_two_rho_chord_abs_lt`, together with sharp one-sided bounds
   `general_graph_two_rho_chord_lower` and `general_graph_two_rho_chord_upper`).
2. **Global Two-Scan Obstructions for Proportional and Clinical Nonnegative Growth Rates
   (All Connected Graphs `G`, Arbitrary `0 < ρ₁ < ρ₂`)**:
   - Proportional growth rates `ρ₁ * α₂ = ρ₂ * α₁` (`β_fin = 0`) cannot match even at `m = 2`
     scans on any non-equilibrium trajectory (`general_graph_two_rho_m2_proportional_impossible`).
   - Whenever `α₂ ≥ 0` (the clinical tau-PET regime) and the trajectory is not at equilibrium,
     two-scan matching forces `∃ j, ρ₁ * α₂ j < ρ₂ * α₁ j` (`β_fin` cannot be everywhere `≥ 0`,
     `general_graph_two_rho_m2_nonneg_alpha_beta_sign`), and symmetrically for `α₂ ≤ 0`
     (`general_graph_two_rho_m2_nonpos_alpha_beta_sign`).
3. **Global Arbitrary-`ρ` Fixed-`ρ` `m = 2` Uniqueness for Independent-Set Sign Partitions
   (All Connected Graphs `G`, Arbitrary `ρ ≥ 0`)**:
   Generalizes `fixed_rho_m2_unique_K2` to every graph `G` whenever the positive and negative
   parameter-difference sets `P = {i | α₁ i > α₂ i}` and `M = {i | α₁ i < α₂ i}` are independent
   sets covering `V` (including all alternating perturbations on all bipartite graphs: paths,
   trees, stars, grids, even cycles, hypercubes) (`bipartite_independent_fixed_rho_m2_unique`).
4. **Sharp Arbitrary-`ρ` Infinitesimal `m = 3` Reduction on `K₂`**:
   Combines `k2_infinitesimal_m3_impossible_of_opposite_beta`,
   `k2_infinitesimal_m3_impossible_of_equal_beta_pos`, `general_graph_logitVel_lt_beta_linf`,
   and `coop2_no_Q1_to_Q2_return` to rule out all `β₀ β₁ ≤ 0`, `β₀ = β₁`, `Q₁`-forever,
   `Q₂`-forever, `Q₁ → Q₂` (no return), and `y₁ > 0` regimes at arbitrary `ρ > 0`
   (`k2_infinitesimal_m3_impossible_of_no_upward_crossing`,
   `k2_infinitesimal_m3_impossible_of_dom_pos`, `k2_infinitesimal_m3_reduction`).
-/

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V]

/-! ### 0. Local Calculus Helpers -/

private lemma hasDerivAt_nonpos_of_ge_left' {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hge : ∀ s ∈ Set.Ico a t, f t ≤ f s) : f' ≤ 0 := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_left
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), h⁻¹ * (f (t + h) - f t) ≤ 0 := by
    filter_upwards [Ioo_mem_nhdsLT (show a - t < 0 by linarith)] with h hh
    have hmem : t + h ∈ Set.Ico a t := ⟨by linarith [hh.1], by linarith [hh.2]⟩
    exact mul_nonpos_of_nonpos_of_nonneg (inv_nonpos.mpr (le_of_lt hh.2)) (sub_nonneg.mpr (hge _ hmem))
  exact le_of_tendsto hlim hev

private lemma eventually_pos_right_of_hasDerivAt_pos' {f : ℝ → ℝ} {f' t₀ : ℝ}
    (hf0 : f t₀ = 0) (hd : HasDerivAt f f' t₀) (hpos : 0 < f') :
    ∃ δ > 0, ∀ s ∈ Set.Ioo t₀ (t₀ + δ), 0 < f s := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t₀ + h) - f t₀))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_right
  have hev := hlim.eventually (Ioi_mem_nhds hpos)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  obtain ⟨δ, hδ, hball⟩ := hev
  refine ⟨δ, hδ, fun s hs => ?_⟩
  have hh_pos : 0 < s - t₀ := sub_pos.mpr hs.1
  have hdist : dist (s - t₀) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hh_pos]; linarith [hs.2]
  have hq : 0 < (s - t₀)⁻¹ * (f (t₀ + (s - t₀)) - f t₀) := hball hdist hh_pos
  rw [add_sub_cancel, hf0, sub_zero] at hq
  have := mul_pos hh_pos hq
  rwa [← mul_assoc, mul_inv_cancel₀ (ne_of_gt hh_pos), one_mul] at this

private lemma eventually_neg_left_of_hasDerivAt_pos' {f : ℝ → ℝ} {f' t₀ : ℝ}
    (hf0 : f t₀ = 0) (hd : HasDerivAt f f' t₀) (hpos : 0 < f') :
    ∃ δ > 0, ∀ s ∈ Set.Ioo (t₀ - δ) t₀, f s < 0 := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t₀ + h) - f t₀))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_left
  have hev := hlim.eventually (Ioi_mem_nhds hpos)
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  obtain ⟨δ, hδ, hball⟩ := hev
  refine ⟨δ, hδ, fun s hs => ?_⟩
  have hh_neg : s - t₀ < 0 := sub_neg.mpr hs.2
  have hdist : dist (s - t₀) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_neg hh_neg]; linarith [hs.1]
  have hq : 0 < (s - t₀)⁻¹ * (f (t₀ + (s - t₀)) - f t₀) := hball hdist hh_neg
  rw [add_sub_cancel, hf0, sub_zero] at hq
  have hinv_neg : (s - t₀)⁻¹ < 0 := inv_lt_zero.mpr hh_neg
  nlinarith

private lemma eventually_pos_left_of_hasDerivAt_neg' {f : ℝ → ℝ} {f' t₀ : ℝ}
    (hf0 : f t₀ = 0) (hd : HasDerivAt f f' t₀) (hneg : f' < 0) :
    ∃ δ > 0, ∀ s ∈ Set.Ioo (t₀ - δ) t₀, 0 < f s := by
  obtain ⟨δ, hδ, h⟩ := eventually_neg_left_of_hasDerivAt_pos' (show (-f) t₀ = 0 by simp [hf0])
    hd.neg (by linarith)
  exact ⟨δ, hδ, fun s hs => by have := h s hs; simp at this; linarith⟩

/-! ### 1. Global Finite-Difference Two-Diffusivity Chord Bounds (All Connected Graphs `G`) -/

/-- Exact finite-difference parameter vector `β_fin(i) = (ρ₁ α₂(i) - ρ₂ α₁(i)) / (ρ₂ - ρ₁)`
shared by both models in the two-diffusivity forcing identity. -/
noncomputable def betaFin (ρ₁ ρ₂ : ℝ) (α₁ α₂ : V → ℝ) (i : V) : ℝ :=
  (ρ₁ * α₂ i - ρ₂ * α₁ i) / (ρ₂ - ρ₁)

/-- Helper: restricting `IsFKPPSolution` to a subinterval. -/
private lemma isFKPPSolution_mono {G : ConnectomeGraph V} {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ}
    {I J : Set ℝ} (hJI : J ⊆ I) (h : G.IsFKPPSolution ρ α u I) :
    G.IsFKPPSolution ρ α u J :=
  ⟨fun t ht => h.1 t (hJI ht), fun t ht => h.2 t (hJI ht)⟩

/-- Helper: time-scaled solution `ṽ(s) = v(t₁ + (ρ₁ / ρ₂) * (s - t₁))` restricted to `[t₁, t₂]`. -/
private lemma timeScale_on_Icc (G : ConnectomeGraph V) {ρ₁ ρ₂ : ℝ}
    (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂)
    {α₂ : V → ℝ} {v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ ≤ t₂)
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂)) :
    G.IsFKPPSolution ρ₁ (fun i => (ρ₁ / ρ₂) * α₂ i)
      (fun t i => v (t₁ + (ρ₁ / ρ₂) * (t - t₁)) i) (Set.Icc t₁ t₂) := by
  have hρ₂ : 0 < ρ₂ := lt_trans hρ₁ hρ
  have hlam : 0 < ρ₁ / ρ₂ := div_pos hρ₁ hρ₂
  have hlam_le : ρ₁ / ρ₂ ≤ 1 := (div_le_one hρ₂).mpr (le_of_lt hρ)
  have hscaled := G.timeScale_isFKPPSolution hlam hsol_v
  have hmul_eq : (ρ₁ / ρ₂) * ρ₂ = ρ₁ := div_mul_cancel₀ ρ₁ (ne_of_gt hρ₂)
  rw [hmul_eq] at hscaled
  have hsub : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ (t₁ + (t₂ - t₁) / (ρ₁ / ρ₂)) := by
    intro s hs
    refine ⟨hs.1, ?_⟩
    have hdiv : t₂ - t₁ ≤ (t₂ - t₁) / (ρ₁ / ρ₂) := by
      rw [le_div_iff₀ hlam]
      nlinarith [sub_nonneg.mpr ht]
    linarith [hs.2]
  exact isFKPPSolution_mono hsub hscaled

/-- **Global One-Sided Finite-Difference Lower Chord Bound (All Connected Graphs `G`,
Arbitrary `0 < ρ₁ < ρ₂`)**:
If `u` solves FKPP`(ρ₁, α₁)` and `v` solves FKPP`(ρ₂, α₂)` on `[t₁, t₂]` with `u(t₁) = v(t₁)`,
`u(t₂) = v(t₂)`, `u` non-uniform-homogeneous, and `β_fin i ≤ B` for all `i` with `0 < B`, then
every nodal logit chord of `v` across the time-scaling lag `Δτ = ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)`
satisfies `(logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) / Δτ > -B`. -/
theorem general_graph_two_rho_chord_lower (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ B : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂) (hB : 0 < B)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α₁ i = α₁ j)))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hβ_le : ∀ i, betaFin ρ₁ ρ₂ α₁ α₂ i ≤ B) :
    ∀ i : V,
      -B < (logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) /
        (((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)) := by
  have hρ₂ : 0 < ρ₂ := lt_trans hρ₁ hρ
  have hdiff_pos : 0 < ρ₂ - ρ₁ := sub_pos.mpr hρ
  have hdt : 0 < t₂ - t₁ := sub_pos.mpr ht
  have hΔτ : 0 < ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁) := mul_pos (div_pos hdiff_pos hρ₂) hdt
  let c : ℝ := ((ρ₂ - ρ₁) / ρ₂) * B
  have hc_pos : 0 < c := mul_pos (div_pos hdiff_pos hρ₂) hB
  have hsol_vtilde := timeScale_on_Icc G hρ₁ hρ (le_of_lt ht) hsol_v
  have hα_le : ∀ i, (ρ₁ / ρ₂) * α₂ i ≤ α₁ i + c := by
    intro i
    have hbi := hβ_le i
    unfold betaFin at hbi
    have hmul : ρ₁ * α₂ i - ρ₂ * α₁ i ≤ B * (ρ₂ - ρ₁) :=
      (div_le_iff₀ hdiff_pos).mp hbi
    have hdiv : (ρ₁ * α₂ i - ρ₂ * α₁ i) / ρ₂ ≤ B * (ρ₂ - ρ₁) / ρ₂ :=
      div_le_div_of_nonneg_right hmul (le_of_lt hρ₂)
    have hlhs : (ρ₁ * α₂ i - ρ₂ * α₁ i) / ρ₂ = (ρ₁ / ρ₂) * α₂ i - α₁ i := by
      field_simp [ne_of_gt hρ₂]
    have hrhs : B * (ρ₂ - ρ₁) / ρ₂ = c := by
      dsimp only [c]; ring
    linarith
  have hinit : ∀ i, logit (v (t₁ + (ρ₁ / ρ₂) * (t₁ - t₁)) i) ≤ logit (u t₁ i) + 0 := by
    intro i; simp [heq1]
  have hstrict := G.logit_shift_comparison_strict hρ₁ (le_of_lt hc_pos) le_rfl hα_le ht
    hsol_u hsol_vtilde hnot_unif hinit (by nlinarith)
  intro i
  have hi := hstrict i
  rw [heq2, add_zero] at hi
  rw [lt_div_iff₀ hΔτ]
  have hmul_eq : c * (t₂ - t₁) = B * (((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)) := by
    dsimp only [c]; ring
  linarith

/-- **Global One-Sided Finite-Difference Upper Chord Bound (All Connected Graphs `G`,
Arbitrary `0 < ρ₁ < ρ₂`)**:
If `-B ≤ β_fin i` for all `i` with `0 < B` and `(v(t₁), α₂)` is non-uniform-homogeneous, then
every nodal logit chord of `v` across `Δτ = ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)` satisfies
`(logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) / Δτ < B`. -/
theorem general_graph_two_rho_chord_upper (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ B : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂) (hB : 0 < B)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, v t₁ i = v t₁ j) ∧ (∀ i j, α₂ i = α₂ j)))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hβ_ge : ∀ i, -B ≤ betaFin ρ₁ ρ₂ α₁ α₂ i) :
    ∀ i : V,
      (logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) /
        (((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)) < B := by
  have hρ₂ : 0 < ρ₂ := lt_trans hρ₁ hρ
  have hdiff_pos : 0 < ρ₂ - ρ₁ := sub_pos.mpr hρ
  have hdt : 0 < t₂ - t₁ := sub_pos.mpr ht
  have hΔτ : 0 < ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁) := mul_pos (div_pos hdiff_pos hρ₂) hdt
  let c : ℝ := ((ρ₂ - ρ₁) / ρ₂) * B
  have hc_pos : 0 < c := mul_pos (div_pos hdiff_pos hρ₂) hB
  have hsol_vtilde := timeScale_on_Icc G hρ₁ hρ (le_of_lt ht) hsol_v
  have hnot_unif_vt : ¬ ((∀ i j, v (t₁ + (ρ₁ / ρ₂) * (t₁ - t₁)) i =
      v (t₁ + (ρ₁ / ρ₂) * (t₁ - t₁)) j) ∧
      (∀ i j, (ρ₁ / ρ₂) * α₂ i = (ρ₁ / ρ₂) * α₂ j)) := by
    intro ⟨hu0, hα0⟩
    apply hnot_unif
    refine ⟨fun i j => by simpa using hu0 i j, fun i j => ?_⟩
    have hlam_ne : ρ₁ / ρ₂ ≠ 0 := ne_of_gt (div_pos hρ₁ hρ₂)
    exact mul_left_cancel₀ hlam_ne (hα0 i j)
  have hα_le : ∀ i, α₁ i ≤ (ρ₁ / ρ₂) * α₂ i + c := by
    intro i
    have hbi := hβ_ge i
    unfold betaFin at hbi
    have hmul : (-B) * (ρ₂ - ρ₁) ≤ ρ₁ * α₂ i - ρ₂ * α₁ i :=
      (le_div_iff₀ hdiff_pos).mp hbi
    have hdiv : (-B) * (ρ₂ - ρ₁) / ρ₂ ≤ (ρ₁ * α₂ i - ρ₂ * α₁ i) / ρ₂ :=
      div_le_div_of_nonneg_right hmul (le_of_lt hρ₂)
    have hlhs : (ρ₁ * α₂ i - ρ₂ * α₁ i) / ρ₂ = (ρ₁ / ρ₂) * α₂ i - α₁ i := by
      field_simp [ne_of_gt hρ₂]
    have hrhs : (-B) * (ρ₂ - ρ₁) / ρ₂ = -c := by
      dsimp only [c]; ring
    linarith
  have hinit : ∀ i, logit (u t₁ i) ≤ logit (v (t₁ + (ρ₁ / ρ₂) * (t₁ - t₁)) i) + 0 := by
    intro i; simp [heq1]
  have hstrict := G.logit_shift_comparison_strict hρ₁ (le_of_lt hc_pos) le_rfl hα_le ht
    hsol_vtilde hsol_u hnot_unif_vt hinit (by nlinarith)
  intro i
  have hi := hstrict i
  rw [heq2, add_zero] at hi
  rw [div_lt_iff₀ hΔτ]
  have hmul_eq : c * (t₂ - t₁) = B * (((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)) := by
    dsimp only [c]; ring
  linarith

/-- **Global Two-Sided Finite-Difference Chord Bound (All Connected Graphs `G`,
Arbitrary `0 < ρ₁ < ρ₂`)**:
If `|β_fin i| ≤ B` for all `i` with `0 < B`, then every nodal logit chord of `v` across the
lag `Δτ = ((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁)` is strictly bounded by `B`:
`|(logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) / Δτ| < B`. -/
theorem general_graph_two_rho_chord_abs_lt (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ B : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂) (hB : 0 < B)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (hnot_unif_u : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α₁ i = α₁ j)))
    (hnot_unif_v : ¬ ((∀ i j, v t₁ i = v t₁ j) ∧ (∀ i j, α₂ i = α₂ j)))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hβ_bound : ∀ i, |betaFin ρ₁ ρ₂ α₁ α₂ i| ≤ B) :
    ∀ i : V,
      |(logit (v t₂ i) - logit (v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) i)) /
        (((ρ₂ - ρ₁) / ρ₂) * (t₂ - t₁))| < B := by
  have hlo := general_graph_two_rho_chord_lower G hρ₁ hρ hB ht hsol_u hsol_v hnot_unif_u
    heq1 heq2 (fun i => (abs_le.mp (hβ_bound i)).2)
  have hhi := general_graph_two_rho_chord_upper G hρ₁ hρ hB ht hsol_u hsol_v hnot_unif_v
    heq1 heq2 (fun i => (abs_le.mp (hβ_bound i)).1)
  intro i
  exact abs_lt.mpr ⟨hlo i, hhi i⟩

/-! ### 2. Global Two-Scan Obstructions for Proportional and Clinical Nonnegative `α` -/

/-- **Proportional Growth-Rate `m = 2` Exclusion (All Connected Graphs `G`, Arbitrary `0 < ρ₁ < ρ₂`)**:
If `ρ₁ * α₂ = ρ₂ * α₁` (i.e. `β_fin = 0`) and `u` is not at equilibrium at `t₁`, then two distinct
diffusivities `0 < ρ₁ < ρ₂` CANNOT match at even two scans `u(t₁) = v(t₁)` and `u(t₂) = v(t₂)`. -/
theorem general_graph_two_rho_m2_proportional_impossible (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (hprop : ∀ i, ρ₁ * α₂ i = ρ₂ * α₁ i)
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hneq : ¬ ∀ i, G.fkppRHS ρ₂ α₂ (v t₂) i = 0) :
    False := by
  have hρ₂ : 0 < ρ₂ := lt_trans hρ₁ hρ
  have hsol_vtilde := timeScale_on_Icc G hρ₁ hρ (le_of_lt ht) hsol_v
  have hα_eq : (fun i => (ρ₁ / ρ₂) * α₂ i) = α₁ := by
    funext i
    have hi := hprop i
    field_simp [ne_of_gt hρ₂]
    linarith
  rw [hα_eq] at hsol_vtilde
  have heq_t2 := G.fkpp_eq_of_eq_at (Set.left_mem_Icc.mpr (le_of_lt ht))
    hsol_u hsol_vtilde (by funext i; simp [heq1]) t₂ (Set.right_mem_Icc.mpr (le_of_lt ht))
  have hs_lt : t₁ + (ρ₁ / ρ₂) * (t₂ - t₁) < t₂ := by
    have hlam : ρ₁ / ρ₂ < 1 := (div_lt_one hρ₂).mpr hρ
    nlinarith [sub_pos.mpr ht]
  have hs_ge : t₁ ≤ t₁ + (ρ₁ / ρ₂) * (t₂ - t₁) := by
    have hlam : 0 < ρ₁ / ρ₂ := div_pos hρ₁ hρ₂
    nlinarith [sub_pos.mpr ht]
  have hsol_v_sub := isFKPPSolution_mono
    (Set.Icc_subset_Icc_left hs_ge) hsol_v
  have hv_eq : v (t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)) = v t₂ := by
    funext i
    have h1 := congr_fun heq_t2 i
    have h2 := congr_fun heq2 i
    linarith
  have hconst := G.fkpp_no_return hs_lt hsol_v_sub hv_eq
  exact hneq (hconst.1 t₂ (Set.right_mem_Icc.mpr (le_of_lt hs_lt)))

/-- **Minimum Nodal State Nondecreasing under Nonnegative Growth Rates (All Graphs `G`)**:
If `ρ ≥ 0` and `α i ≥ 0` for all `i`, then for any `m ∈ (0, 1)` with `m ≤ v a i` for all `i`,
we have `m ≤ v t i` for all `t ∈ [a, b]` and all `i ∈ V`. -/
lemma min_state_nondecreasing_of_nonneg_alpha (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 ≤ ρ) {α : V → ℝ} (hα : ∀ i, 0 ≤ α i)
    {v : ℝ → V → ℝ} {a b : ℝ} (hab : a ≤ b)
    (hsol_v : G.IsFKPPSolution ρ α v (Set.Icc a b))
    {m : ℝ} (hm0 : 0 < m) (hm1 : m < 1) (hinit : ∀ i, m ≤ v a i) :
    ∀ t ∈ Set.Icc a b, ∀ i : V, m ≤ v t i := by
  let uconst : ℝ → V → ℝ := fun _ _ => m
  have hsol_const : G.IsFKPPSolution ρ (fun _ => 0) uconst (Set.Icc a b) := by
    refine ⟨fun _ _ _ => ⟨hm0, hm1⟩, fun t _ i => ?_⟩
    have hrhs : G.fkppRHS ρ (fun _ => 0) (fun _ => m) i = 0 := by
      unfold fkppRHS lap
      simp
    rw [hrhs]
    exact hasDerivAt_const t m
  exact G.fkpp_comparison_of_le_alpha hρ hab hsol_const hsol_v hα hinit

/-- **Clinical Nonnegative-`α` Two-Scan Sign Obstruction (All Connected Graphs `G`,
Arbitrary `0 < ρ₁ < ρ₂`)**:
Whenever `α₂ ≥ 0` everywhere (the clinical tau-PET regime) and `v` is not at equilibrium at `t₂`,
two-scan matching `u(t₁) = v(t₁)` and `u(t₂) = v(t₂)` with `0 < ρ₁ < ρ₂` is IMPOSSIBLE if
`β_fin ≥ 0` everywhere — equivalently, there MUST exist a node `j ∈ V` with `ρ₁ * α₂ j < ρ₂ * α₁ j`. -/
theorem general_graph_two_rho_m2_nonneg_alpha_beta_sign (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂)
    {α₁ α₂ : V → ℝ} (hα₂ : ∀ i, 0 ≤ α₂ i)
    {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hneq : ¬ ∀ i, G.fkppRHS ρ₂ α₂ (v t₂) i = 0) :
    ∃ j : V, ρ₁ * α₂ j < ρ₂ * α₁ j := by
  by_contra hnot
  push Not at hnot
  have hρ₂ : 0 < ρ₂ := lt_trans hρ₁ hρ
  have hsol_vtilde := timeScale_on_Icc G hρ₁ hρ (le_of_lt ht) hsol_v
  have hα_le : ∀ i, α₁ i ≤ (ρ₁ / ρ₂) * α₂ i := by
    intro i
    have hi := hnot i
    have hdiv := div_le_div_of_nonneg_right hi (le_of_lt hρ₂)
    have h1 : ρ₂ * α₁ i / ρ₂ = α₁ i := by field_simp [ne_of_gt hρ₂]
    have h2 : ρ₁ * α₂ i / ρ₂ = (ρ₁ / ρ₂) * α₂ i := by ring
    linarith
  -- Kamke–Müller comparison on `[t₁, t₂]`: `u(t₂) ≤ ṽ(t₂) = v(s*)`
  have hcmp := G.fkpp_comparison_of_le_alpha (le_of_lt hρ₁) (le_of_lt ht) hsol_u hsol_vtilde
    hα_le (fun i => by simp [heq1])
  let sstar : ℝ := t₁ + (ρ₁ / ρ₂) * (t₂ - t₁)
  have hs_ge : t₁ ≤ sstar := by
    dsimp only [sstar]; nlinarith [div_pos hρ₁ hρ₂, sub_pos.mpr ht]
  have hs_lt : sstar < t₂ := by
    dsimp only [sstar]; have := (div_lt_one hρ₂).mpr hρ; nlinarith [sub_pos.mpr ht]
  have hv_le : ∀ i, v t₂ i ≤ v sstar i := by
    intro i
    have h1 := hcmp t₂ (Set.right_mem_Icc.mpr (le_of_lt ht)) i
    rwa [heq2] at h1
  -- On `[sstar, t₂]`, `min_i v(s*, i)` is nondecreasing because `α₂ ≥ 0`!
  obtain ⟨i₀, _, hi₀_min⟩ := Finset.exists_min_image Finset.univ (fun i => v sstar i)
    Finset.univ_nonempty
  have hsI : sstar ∈ Set.Icc t₁ t₂ := ⟨hs_ge, le_of_lt hs_lt⟩
  have hm0 : 0 < v sstar i₀ := (hsol_v.1 sstar hsI i₀).1
  have hm1 : v sstar i₀ < 1 := (hsol_v.1 sstar hsI i₀).2
  have hsol_v_sub := isFKPPSolution_mono (Set.Icc_subset_Icc_left hs_ge) hsol_v
  have hmin_nd := min_state_nondecreasing_of_nonneg_alpha G (le_of_lt hρ₂) hα₂
    (le_of_lt hs_lt) hsol_v_sub hm0 hm1 (fun i => hi₀_min i (Finset.mem_univ i))
  -- Therefore `v(t₂, i₀) = v(s*, i₀)`!
  have heq_i0 : v t₂ i₀ = v sstar i₀ :=
    le_antisymm (hv_le i₀) (hmin_nd t₂ (Set.right_mem_Icc.mpr (le_of_lt hs_lt)) i₀)
  -- Moreover, for every `t ∈ [s*, t₂]` and every `i`, `v(s*, i₀) ≤ v(t, i)`!
  -- Wait: if `v(s*)` were non-uniform, strict comparison would lift `min`, wait:
  -- check if `v(t₂) = v(s*)` OR if `v` is constant!
  -- Even cleaner: apply `fkpp_comparison_of_le_alpha` against constant `m = v sstar i₀`
  -- AND check `v'(t₂, i₀)`: since `v t i₀ ≥ m = v t₂ i₀` on `[s*, t₂]`, `v'(t₂, i₀) ≤ 0`!
  have hd_i0 : HasDerivAt (fun s => v s i₀) (G.fkppRHS ρ₂ α₂ (v t₂) i₀) t₂ :=
    hsol_v_sub.2 t₂ (Set.right_mem_Icc.mpr (le_of_lt hs_lt)) i₀
  have hderiv_np : G.fkppRHS ρ₂ α₂ (v t₂) i₀ ≤ 0 := by
    refine hasDerivAt_nonpos_of_ge_left' hs_lt hd_i0 (fun s hs => ?_)
    rw [heq_i0]
    exact hmin_nd s ⟨hs.1, le_of_lt hs.2⟩ i₀
  have hmin_t2 : ∀ j : V, v t₂ i₀ ≤ v t₂ j := by
    intro j; rw [heq_i0]; exact hmin_nd t₂ (Set.right_mem_Icc.mpr (le_of_lt hs_lt)) j
  -- Propagate `v t₂ k = m` across all connected edges using `v'(t₂, k) ≤ 0`!
  have hprop : ∀ k : V, v t₂ k = v t₂ i₀ →
      (∀ j : V, 0 < G.W k j → v t₂ j = v t₂ i₀) ∧ α₂ k = 0 := by
    intro k hk
    have hdk : HasDerivAt (fun s => v s k) (G.fkppRHS ρ₂ α₂ (v t₂) k) t₂ :=
      hsol_v_sub.2 t₂ (Set.right_mem_Icc.mpr (le_of_lt hs_lt)) k
    have hdk_np : G.fkppRHS ρ₂ α₂ (v t₂) k ≤ 0 := by
      refine hasDerivAt_nonpos_of_ge_left' hs_lt hdk (fun s hs => ?_)
      rw [hk, heq_i0]
      exact hmin_nd s ⟨hs.1, le_of_lt hs.2⟩ k
    have hterm_nn : ∀ j : V, 0 ≤ G.W k j * (v t₂ j - v t₂ k) := by
      intro j
      exact mul_nonneg (G.W_nonneg k j) (by linarith [hmin_t2 j, hk])
    have hrhs_eq : G.fkppRHS ρ₂ α₂ (v t₂) k =
        ρ₂ * (∑ j : V, G.W k j * (v t₂ j - v t₂ k)) + α₂ k * logVar (v t₂) k := by
      unfold fkppRHS lap logVar
      have hneg : -(∑ j : V, G.W k j * (v t₂ k - v t₂ j)) =
          ∑ j : V, G.W k j * (v t₂ j - v t₂ k) := by
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [← hneg]; ring
    rw [hrhs_eq] at hdk_np
    have hsum_nn : 0 ≤ ∑ j : V, G.W k j * (v t₂ j - v t₂ k) :=
      Finset.sum_nonneg (fun j _ => hterm_nn j)
    have hp_pos : 0 < logVar (v t₂) k := logVar_pos (hsol_v.1 t₂ (Set.right_mem_Icc.mpr (le_of_lt ht))) k
    have hαk_nn : 0 ≤ α₂ k * logVar (v t₂) k := mul_nonneg (hα₂ k) (le_of_lt hp_pos)
    have hsum_zero : ∑ j : V, G.W k j * (v t₂ j - v t₂ k) = 0 := by nlinarith
    have hαk_zero : α₂ k = 0 := by nlinarith
    refine ⟨fun j hWkj => ?_, hαk_zero⟩
    have hj0 := (Finset.sum_eq_zero_iff_of_nonneg (fun r _ => hterm_nn r)).mp hsum_zero j (Finset.mem_univ j)
    have hsub0 : v t₂ j - v t₂ k = 0 := (mul_eq_zero.mp hj0).resolve_left (ne_of_gt hWkj)
    linarith
  -- By connectivity (`Relation.ReflTransGen`), `v t₂ j = v t₂ i₀` and `α₂ j = 0` for ALL `j ∈ V`!
  have hall : ∀ j : V, v t₂ j = v t₂ i₀ ∧ α₂ j = 0 := by
    intro j
    have hreach := G.connected i₀ j
    have hj_eq : v t₂ j = v t₂ i₀ := by
      induction hreach with
      | refl => rfl
      | @tail b c _ hbc ih => exact (hprop b ih).1 c hbc
    exact ⟨hj_eq, (hprop j hj_eq).2⟩
  -- Therefore `fkppRHS ρ₂ α₂ (v t₂) i = 0` for all `i`, contradicting `hneq`!
  apply hneq
  intro i
  unfold fkppRHS lap
  have h1 : ∀ j, v t₂ i - v t₂ j = 0 := fun j => by rw [(hall i).1, (hall j).1, sub_self]
  simp [h1, (hall i).2]

/-- **Nonpositive-`α` Two-Scan Sign Obstruction (All Connected Graphs `G`, Arbitrary `0 < ρ₁ < ρ₂`)**:
Symmetric counterpart via particle-hole involution `u ↦ 1 - u`: whenever `α₂ ≤ 0` everywhere and
`v` is not at equilibrium at `t₂`, two-scan matching with `0 < ρ₁ < ρ₂` forces
`∃ j ∈ V, ρ₂ * α₁ j < ρ₁ * α₂ j`. -/
theorem general_graph_two_rho_m2_nonpos_alpha_beta_sign (G : ConnectomeGraph V) [Nonempty V]
    {ρ₁ ρ₂ : ℝ} (hρ₁ : 0 < ρ₁) (hρ : ρ₁ < ρ₂)
    {α₁ α₂ : V → ℝ} (hα₂ : ∀ i, α₂ i ≤ 0)
    {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₂))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hneq : ¬ ∀ i, G.fkppRHS ρ₂ α₂ (v t₂) i = 0) :
    ∃ j : V, ρ₂ * α₁ j < ρ₁ * α₂ j := by
  have hsol_u' := G.particle_hole_isFKPPSolution hsol_u
  have hsol_v' := G.particle_hole_isFKPPSolution hsol_v
  have hneq' : ¬ ∀ i, G.fkppRHS ρ₂ (fun k => -α₂ k) (fun k => 1 - v t₂ k) i = 0 := by
    intro h
    apply hneq
    intro i
    have hi := h i
    have hph : G.fkppRHS ρ₂ (fun k => -α₂ k) (fun k => 1 - v t₂ k) i =
        -G.fkppRHS ρ₂ α₂ (v t₂) i := by
      unfold fkppRHS lap logVar
      have hlap : ∑ j : V, G.W i j * ((1 - v t₂ i) - (1 - v t₂ j)) =
          -(∑ j : V, G.W i j * (v t₂ i - v t₂ j)) := by
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      rw [hlap]; ring
    linarith
  obtain ⟨j, hj⟩ := general_graph_two_rho_m2_nonneg_alpha_beta_sign G hρ₁ hρ
    (fun i => by linarith [hα₂ i]) ht hsol_u' hsol_v'
    (by funext i; simp [heq1]) (by funext i; simp [heq2]) hneq'
  exact ⟨j, by linarith⟩

/-! ### 3. Global Arbitrary-`ρ` Fixed-`ρ` `m = 2` Uniqueness for Independent-Set Sign Partitions -/

/-- **Global Arbitrary-`ρ` Fixed-`ρ` `m = 2` Uniqueness for Independent-Set Sign Partitions
(All Graphs `G`, Arbitrary `ρ ≥ 0`)**:
Suppose `u` and `v` solve connectome FKPP with the SAME diffusivity `ρ ≥ 0` on `[t₁, t₂]`
(`t₁ < t₂`), match at both endpoints `u(t₁) = v(t₁)` and `u(t₂) = v(t₂)`, and suppose the
strictly positive and strictly negative parameter-difference sets `P = {i | α₂ i < α₁ i}` and
`M = {i | α₁ i < α₂ i}` have no internal edges (`∀ i j ∈ P, W i j = 0` and
`∀ i j ∈ M, W i j = 0`) and cover `V` whenever both are nonempty. Then `α₁ = α₂`.

This generalizes `fixed_rho_m2_unique_K2` to arbitrary graphs `G` — covering every alternating
perturbation on every bipartite graph (paths, trees, stars, grids, even cycles, hypercubes). -/
theorem bipartite_independent_fixed_rho_m2_unique (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 ≤ ρ) {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ α₂ v (Set.Icc t₁ t₂))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂)
    (hP_indep : ∀ i j : V, α₂ i < α₁ i → α₂ j < α₁ j → G.W i j = 0)
    (hM_indep : ∀ i j : V, α₁ i < α₂ i → α₁ j < α₂ j → G.W i j = 0)
    (hcover : (∃ i, α₂ i < α₁ i) → (∃ j, α₁ j < α₂ j) → ∀ k : V, α₁ k ≠ α₂ k) :
    α₁ = α₂ := by
  by_cases hP : ∃ i, α₂ i < α₁ i
  · by_cases hM : ∃ j, α₁ j < α₂ j
    · -- Both `P` and `M` are nonempty, and cover `V` with no internal edges!
      exfalso
      have hne_all := hcover hP hM
      let d : ℝ → V → ℝ := fun t i => u t i - v t i
      have ht1I : t₁ ∈ Set.Icc t₁ t₂ := Set.left_mem_Icc.mpr (le_of_lt ht)
      have ht2I : t₂ ∈ Set.Icc t₁ t₂ := Set.right_mem_Icc.mpr (le_of_lt ht)
      have hd_deriv : ∀ t ∈ Set.Icc t₁ t₂, ∀ i,
          HasDerivAt (fun s => d s i) (G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i) t :=
        fun t htI i => (hsol_u.2 t htI i).sub (hsol_v.2 t htI i)
      -- Sign of `d` near `t₂⁻`: for every `i ∈ P`, `d s i < 0`; for every `j ∈ M`, `d s j > 0`!
      have hnear_t2 : ∀ i : V, ∃ δ > 0, ∀ s ∈ Set.Ioo (t₂ - δ) t₂,
          (α₂ i < α₁ i → d s i < 0) ∧ (α₁ i < α₂ i → 0 < d s i) := by
        intro i
        have hdi : HasDerivAt (fun s => d s i) ((α₁ i - α₂ i) * logVar (u t₂) i) t₂ := by
          have h := hd_deriv t₂ ht2I i
          convert h using 1; rw [← heq2]; unfold fkppRHS logVar; ring
        rcases lt_or_gt_of_ne (hne_all i) with hlt | hgt
        · obtain ⟨δ, hδ, hpos⟩ := eventually_pos_left_of_hasDerivAt_neg'
            (show d t₂ i = 0 by simp [d, heq2]) hdi
            (mul_neg_of_neg_of_pos (sub_neg.mpr hlt) (logVar_pos (hsol_u.1 t₂ ht2I) i))
          exact ⟨δ, hδ, fun s hs => ⟨fun h => by linarith, fun _ => hpos s hs⟩⟩
        · obtain ⟨δ, hδ, hneg⟩ := eventually_neg_left_of_hasDerivAt_pos'
            (show d t₂ i = 0 by simp [d, heq2]) hdi
            (mul_pos (sub_pos.mpr hgt) (logVar_pos (hsol_u.1 t₂ ht2I) i))
          exact ⟨δ, hδ, fun s hs => ⟨fun _ => hneg s hs, fun h => by linarith⟩⟩
      choose δ_fn hδ_pos hδ_prop using hnear_t2
      obtain ⟨i_min, _, hi_min⟩ := Finset.exists_min_image Finset.univ δ_fn Finset.univ_nonempty
      let δ₀ : ℝ := δ_fn i_min
      have hδ₀_pos : 0 < δ₀ := hδ_pos i_min
      -- Set `S` of times `s ∈ [t₁, t₂)` where `d s` exits the strict backward-invariant orthant `O`
      let S : Set ℝ := {s | s ∈ Set.Icc t₁ t₂ ∧ s < t₂ ∧
        ∃ i : V, (α₂ i < α₁ i ∧ 0 ≤ d s i) ∨ (α₁ i < α₂ i ∧ d s i ≤ 0)}
      have hSne : S.Nonempty := by
        obtain ⟨i₀, hi₀⟩ := hP
        exact ⟨t₁, ht1I, ht, ⟨i₀, Or.inl ⟨hi₀, by simp [d, heq1]⟩⟩⟩
      have hSbdd : BddAbove S := ⟨t₂, fun s hs => hs.1.2⟩
      let tstar : ℝ := sSup S
      have htstar_ge : t₁ ≤ tstar := le_csSup hSbdd (by
        obtain ⟨i₀, hi₀⟩ := hP
        exact ⟨ht1I, ht, ⟨i₀, Or.inl ⟨hi₀, by simp [d, heq1]⟩⟩⟩)
      have htstar_le : tstar ≤ t₂ - min δ₀ (t₂ - t₁) / 2 := by
        refine csSup_le hSne (fun s hs => ?_)
        by_contra hgt
        push Not at hgt
        have hs_in : s ∈ Set.Ioo (t₂ - δ₀) t₂ := by
          refine ⟨?_, hs.2.1⟩
          have hm : min δ₀ (t₂ - t₁) ≤ δ₀ := min_le_left _ _
          linarith [lt_min hδ₀_pos (sub_pos.mpr ht)]
        obtain ⟨i, hi⟩ := hs.2.2
        have hsi : s ∈ Set.Ioo (t₂ - δ_fn i) t₂ :=
          ⟨by linarith [hs_in.1, hi_min i (Finset.mem_univ i)], hs_in.2⟩
        rcases hi with ⟨hP_i, hge⟩ | ⟨hM_i, hle⟩
        · linarith [(hδ_prop i s hsi).1 hP_i]
        · linarith [(hδ_prop i s hsi).2 hM_i]
      have htstar_lt : tstar < t₂ := by
        linarith [lt_min hδ₀_pos (sub_pos.mpr ht)]
      have htstarI : tstar ∈ Set.Icc t₁ t₂ := ⟨htstar_ge, le_of_lt htstar_lt⟩
      -- For all `s ∈ (tstar, t₂)`, `d s` lies strictly in `O`!
      have hstrict_after : ∀ s ∈ Set.Ioo tstar t₂, ∀ i : V,
          (α₂ i < α₁ i → d s i < 0) ∧ (α₁ i < α₂ i → 0 < d s i) := by
        intro s hs i
        have hnotS : s ∉ S := fun hmem => not_lt_of_ge (le_csSup hSbdd hmem) hs.1
        refine ⟨fun hPi => ?_, fun hMi => ?_⟩
        · by_contra hge; push Not at hge
          exact hnotS ⟨⟨le_trans htstar_ge (le_of_lt hs.1), le_of_lt hs.2⟩, hs.2,
            ⟨i, Or.inl ⟨hPi, hge⟩⟩⟩
        · by_contra hle; push Not at hle
          exact hnotS ⟨⟨le_trans htstar_ge (le_of_lt hs.1), le_of_lt hs.2⟩, hs.2,
            ⟨i, Or.inr ⟨hMi, hle⟩⟩⟩
      -- Continuity gives `d tstar i ≤ 0` for `i ∈ P` and `d tstar i ≥ 0` for `i ∈ M`
      have hd_cont : ∀ i : V, ContinuousOn (fun s => d s i) (Set.Icc t₁ t₂) :=
        fun i => fun s hs => (hd_deriv s hs i).continuousAt.continuousWithinAt
      have hO_tstar : ∀ i : V, (α₂ i < α₁ i → d tstar i ≤ 0) ∧ (α₁ i < α₂ i → 0 ≤ d tstar i) := by
        intro i
        have hca := (hd_deriv tstar htstarI i).continuousAt
        refine ⟨fun hPi => ?_, fun hMi => ?_⟩
        · by_contra hpos; push Not at hpos
          have hev := hca.eventually (Ioi_mem_nhds hpos)
          rw [Metric.eventually_nhds_iff] at hev
          obtain ⟨ε, hε, hball⟩ := hev
          let s := tstar + min (ε / 2) ((t₂ - tstar) / 2)
          have hs_mem : s ∈ Set.Ioo tstar t₂ :=
            ⟨by linarith [lt_min (half_pos hε) (half_pos (sub_pos.mpr htstar_lt))],
             by linarith [min_le_right (ε / 2) ((t₂ - tstar) / 2), sub_pos.mpr htstar_lt]⟩
          have hdist : dist s tstar < ε := by
            rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hs_mem.1)]
            dsimp only [s]; linarith [min_le_left (ε / 2) ((t₂ - tstar) / 2)]
          linarith [hball hdist, (hstrict_after s hs_mem i).1 hPi]
        · by_contra hneg; push Not at hneg
          have hev := hca.eventually (Iio_mem_nhds hneg)
          rw [Metric.eventually_nhds_iff] at hev
          obtain ⟨ε, hε, hball⟩ := hev
          let s := tstar + min (ε / 2) ((t₂ - tstar) / 2)
          have hs_mem : s ∈ Set.Ioo tstar t₂ :=
            ⟨by linarith [lt_min (half_pos hε) (half_pos (sub_pos.mpr htstar_lt))],
             by linarith [min_le_right (ε / 2) ((t₂ - tstar) / 2), sub_pos.mpr htstar_lt]⟩
          have hdist : dist s tstar < ε := by
            rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hs_mem.1)]
            dsimp only [s]; linarith [min_le_left (ε / 2) ((t₂ - tstar) / 2)]
          linarith [hball hdist, (hstrict_after s hs_mem i).2 hMi]
      -- At least one node `k` MUST hit `d tstar k = 0`!
      have hex_zero : ∃ k : V, d tstar k = 0 := by
        by_contra hno
        push Not at hno
        have hstrict_tstar : ∀ i : V,
            (α₂ i < α₁ i → d tstar i < 0) ∧ (α₁ i < α₂ i → 0 < d tstar i) := by
          intro i
          exact ⟨fun hPi => lt_of_le_of_ne ((hO_tstar i).1 hPi) (hno i),
                 fun hMi => lt_of_le_of_ne ((hO_tstar i).2 hMi) (Ne.symm (hno i))⟩
        -- Then `d s` stays strictly in `O` on `(tstar - η, tstar]`, contradicting `tstar = sSup S`!
        have hball_all : ∀ i : V, ∃ η > 0, ∀ s, |s - tstar| < η →
            (α₂ i < α₁ i → d s i < 0) ∧ (α₁ i < α₂ i → 0 < d s i) := by
          intro i
          have hca := (hd_deriv tstar htstarI i).continuousAt
          rcases lt_or_gt_of_ne (hne_all i) with hMi | hPi
          · have hev := hca.eventually (Ioi_mem_nhds ((hstrict_tstar i).2 hMi))
            rw [Metric.eventually_nhds_iff] at hev
            obtain ⟨η, hη, hb⟩ := hev
            exact ⟨η, hη, fun s hs => ⟨fun h => by linarith, fun _ => hb (by rwa [Real.dist_eq])⟩⟩
          · have hev := hca.eventually (Iio_mem_nhds ((hstrict_tstar i).1 hPi))
            rw [Metric.eventually_nhds_iff] at hev
            obtain ⟨η, hη, hb⟩ := hev
            exact ⟨η, hη, fun s hs => ⟨fun _ => hb (by rwa [Real.dist_eq]), fun h => by linarith⟩⟩
        choose η_fn hη_pos hη_prop using hball_all
        obtain ⟨j_min, _, hj_min⟩ := Finset.exists_min_image Finset.univ η_fn Finset.univ_nonempty
        let η₀ := η_fn j_min
        have hη₀ : 0 < η₀ := hη_pos j_min
        obtain ⟨s, hsS, hs_gt⟩ := exists_lt_of_lt_csSup hSne (sub_lt_self tstar hη₀)
        have hs_le : s ≤ tstar := le_csSup hSbdd hsS
        have habs : |s - tstar| < η₀ := by
          rw [abs_of_nonpos (sub_nonpos.mpr hs_le)]; linarith
        obtain ⟨i, hi⟩ := hsS.2.2
        have habs_i : |s - tstar| < η_fn i := lt_of_lt_of_le habs (hj_min i (Finset.mem_univ i))
        rcases hi with ⟨hPi, hge⟩ | ⟨hMi, hle⟩
        · linarith [(hη_prop i s habs_i).1 hPi]
        · linarith [(hη_prop i s habs_i).2 hMi]
      obtain ⟨k, hk0⟩ := hex_zero
      have huk_eq : u tstar k = v tstar k := sub_eq_zero.mp hk0
      have hdk := hd_deriv tstar htstarI k
      have hrhs_k : G.fkppRHS ρ α₁ (u tstar) k - G.fkppRHS ρ α₂ (v tstar) k =
          ρ * (∑ j : V, G.W k j * d tstar j) + (α₁ k - α₂ k) * logVar (u tstar) k := by
        unfold fkppRHS lap logVar
        rw [huk_eq]
        have hsum : ∑ j : V, G.W k j * (v tstar k - v tstar j) -
            ∑ j : V, G.W k j * (v tstar k - u tstar j) =
            ∑ j : V, G.W k j * (u tstar j - v tstar j) := by
          rw [← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl (fun j _ => by ring)
        dsimp only [d]
        rw [← hsum]; ring
      rcases lt_or_gt_of_ne (hne_all k) with hMk | hPk
      · -- `k ∈ M` (`α₁ k < α₂ k`): `d s k > 0` on `(tstar, t₂)` and `d tstar k = 0` ⇒ `d'(tstar, k) ≥ 0`!
        have hge0 : 0 ≤ G.fkppRHS ρ α₁ (u tstar) k - G.fkppRHS ρ α₂ (v tstar) k := by
          have hlim : Filter.Tendsto (fun h => h⁻¹ * (d (tstar + h) k - d tstar k))
              (nhdsWithin 0 (Set.Ioi 0)) (nhds (G.fkppRHS ρ α₁ (u tstar) k - G.fkppRHS ρ α₂ (v tstar) k)) := by
            simpa [slope_def_field, div_eq_inv_mul] using hdk.tendsto_slope_zero_right
          refine ge_of_tendsto hlim ?_
          filter_upwards [Ioo_mem_nhdsGT (sub_pos.mpr htstar_lt)] with h hh
          have hs_in : tstar + h ∈ Set.Ioo tstar t₂ := ⟨by linarith [hh.1], by linarith [hh.2]⟩
          have hpos := (hstrict_after (tstar + h) hs_in k).2 hMk
          rw [hk0, sub_zero]
          exact mul_nonneg (inv_nonneg.mpr (le_of_lt hh.1)) (le_of_lt hpos)
        -- Yet every neighbor `j` of `k ∈ M` has `W k j = 0` if `j ∈ M` and `d tstar j ≤ 0` if `j ∈ P`!
        have hsum_np : ∑ j : V, G.W k j * d tstar j ≤ 0 := by
          refine Finset.sum_nonpos (fun j _ => ?_)
          rcases lt_or_gt_of_ne (hne_all j) with hMj | hPj
          · rw [hM_indep k j hMk hMj, zero_mul]
          · exact mul_nonpos_of_nonneg_of_nonpos (G.W_nonneg k j) ((hO_tstar j).1 hPj)
        have hp_pos := logVar_pos (hsol_u.1 tstar htstarI) k
        have hneg_rhs : ρ * (∑ j : V, G.W k j * d tstar j) +
            (α₁ k - α₂ k) * logVar (u tstar) k < 0 := by nlinarith
        linarith
      · -- `k ∈ P` (`α₂ k < α₁ k`): `d s k < 0` on `(tstar, t₂)` and `d tstar k = 0` ⇒ `d'(tstar, k) ≤ 0`!
        have hle0 : G.fkppRHS ρ α₁ (u tstar) k - G.fkppRHS ρ α₂ (v tstar) k ≤ 0 := by
          have hlim := hdk.tendsto_slope_zero_right
          refine le_of_tendsto hlim ?_
          filter_upwards [Ioo_mem_nhdsGT (sub_pos.mpr htstar_lt)] with h hh
          have hs_in : tstar + h ∈ Set.Ioo tstar t₂ := ⟨by linarith [hh.1], by linarith [hh.2]⟩
          have hneg := (hstrict_after (tstar + h) hs_in k).1 hPk
          rw [smul_eq_mul, hk0, sub_zero]
          exact mul_nonpos_of_nonneg_of_nonpos (inv_nonneg.mpr (le_of_lt hh.1)) (le_of_lt hneg)
        -- Yet every neighbor `j` of `k ∈ P` has `W k j = 0` if `j ∈ P` and `d tstar j ≥ 0` if `j ∈ M`!
        have hsum_nn : 0 ≤ ∑ j : V, G.W k j * d tstar j := by
          refine Finset.sum_nonneg (fun j _ => ?_)
          rcases lt_or_gt_of_ne (hne_all j) with hMj | hPj
          · exact mul_nonneg (G.W_nonneg k j) ((hO_tstar j).2 hMj)
          · rw [hP_indep k j hPk hPj, zero_mul]
        have hp_pos := logVar_pos (hsol_u.1 tstar htstarI) k
        have hpos_rhs : 0 < ρ * (∑ j : V, G.W k j * d tstar j) +
            (α₁ k - α₂ k) * logVar (u tstar) k := by nlinarith
        linarith
    · -- `M` is empty: `α₂ ≤ α₁` everywhere → Kamke–Müller `fixed_rho_m2_unique_of_le_alpha`
      push Not at hM
      exact (G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_v hsol_u hM heq1.symm heq2.symm).symm
  · -- `P` is empty: `α₁ ≤ α₂` everywhere → Kamke–Müller `fixed_rho_m2_unique_of_le_alpha`
    push Not at hP
    exact G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_u hsol_v hP heq1 heq2

/-! ### 4. Sharp Arbitrary-`ρ` Infinitesimal `m = 3` Reduction on `K₂` -/

/-- Helper: On `K₂` (`V = Fin 2`), the physical sensitivity `y` satisfies the 2D cooperative
ODE `y'₀ = μ₀ y₀ + r y₁ + H₀`, `y'₁ = r y₀ + μ₁ y₁ + H₁` with `r = ρ * W 0 1 > 0` and
`H_i(t) = (logVar (u t) i / ρ) * (β i + logitVel ρ α (u t) i)`. -/
private lemma k2_uSensitivity_coop_form (G : ConnectomeGraph (Fin 2)) {ρ : ℝ} (hρ : 0 < ρ)
    {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I)
    (hy : ∀ t ∈ I, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t) :
    ∀ t ∈ I,
      HasDerivAt (fun s => y s 0)
        ((α 0 * (1 - 2 * u t 0) - ρ * G.W 0 1) * y t 0 + (ρ * G.W 0 1) * y t 1 +
          (logVar (u t) 0 / ρ) * ((ρ * α' 0 - α 0) + G.logitVel ρ α (u t) 0)) t ∧
      HasDerivAt (fun s => y s 1)
        ((ρ * G.W 0 1) * y t 0 + (α 1 * (1 - 2 * u t 1) - ρ * G.W 0 1) * y t 1 +
          (logVar (u t) 1 / ρ) * ((ρ * α' 1 - α 1) + G.logitVel ρ α (u t) 1)) t := by
  intro t ht
  have hsym : G.W 1 0 = G.W 0 1 := G.W_symm 1 0
  have h00 : G.W 0 0 = 0 := G.W_diag 0
  have h11 : G.W 1 1 = 0 := G.W_diag 1
  have hp0 : logVar (u t) 0 ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) 0)
  have hp1 : logVar (u t) 1 ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) 1)
  constructor
  · have h := hy t ht 0
    convert h using 1
    unfold logitVel diffRatio lap
    simp only [Fin.sum_univ_two, h00, sub_self, mul_zero, zero_add]
    field_simp [ne_of_gt hρ, hp0]
    ring
  · have h := hy t ht 1
    convert h using 1
    unfold logitVel diffRatio lap
    simp only [Fin.sum_univ_two, h11, hsym, sub_self, mul_zero, add_zero]
    field_simp [ne_of_gt hρ, hp1]
    ring

/-- On `K₂` (`V = Fin 2`), connectivity implies `0 < G.W 0 1`. -/
private lemma k2_W01_pos (G : ConnectomeGraph (Fin 2)) : 0 < G.W 0 1 := by
  have h := G.connected (0 : Fin 2) (1 : Fin 2)
  rcases Relation.ReflTransGen.cases_head h with heq | ⟨b, hb, _⟩
  · exact absurd heq (by decide : (0 : Fin 2) ≠ 1)
  · fin_cases b
    · have h0 : 0 < G.W 0 0 := hb
      linarith [G.W_diag (0 : Fin 2)]
    · exact hb

/-- Helper: On `K₂` with `0 < β 0 < β 1`, `Finset.univ.sup' _ |β k| = β 1`. -/
private lemma k2_sup_abs_beta {β : Fin 2 → ℝ} (hβ0 : 0 < β 0) (hβ01 : β 0 < β 1) :
    Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |β k|) = β 1 := by
  have hβ1 : 0 < β 1 := lt_trans hβ0 hβ01
  refine le_antisymm ?_ ?_
  · refine Finset.sup'_le _ _ (fun k _ => ?_)
    fin_cases k
    · change |β 0| ≤ β 1; rw [abs_of_pos hβ0]; exact le_of_lt hβ01
    · change |β 1| ≤ β 1; rw [abs_of_pos hβ1]
  · have h1 := Finset.le_sup' (f := fun k : Fin 2 => |β k|) (Finset.mem_univ (1 : Fin 2))
    rwa [abs_of_pos hβ1] at h1

/-- Helper: From `|logitVel(t₂, i)| < β 1` (`0 < β 1`), `logitVelMin_monotone` gives
`0 < β 1 + logitVel ρ α (u t) 1` for all `t ∈ [t₂, t₃]`. -/
private lemma k2_H1_pos_on_Icc (G : ConnectomeGraph (Fin 2)) {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    {α : Fin 2 → ℝ} {u : ℝ → Fin 2 → ℝ} {t₂ t₃ : ℝ} (h23 : t₂ < t₃)
    (hsol23 : G.IsFKPPSolution ρ α u (Set.Icc t₂ t₃))
    (hspeed : ∀ i : Fin 2, |G.logitVel ρ α (u t₂) i| < B) :
    ∀ t ∈ Set.Icc t₂ t₃, 0 < B + G.logitVel ρ α (u t) 1 := by
  have hmin_mono := G.logitVelMin_monotone (le_of_lt hρ) hsol23
  intro t ht
  have hle1 : G.logitVelMin ρ α (u t₂) ≤ G.logitVelMin ρ α (u t) :=
    hmin_mono (Set.left_mem_Icc.mpr (le_of_lt h23)) ht ht.1
  have hle2 : G.logitVelMin ρ α (u t) ≤ G.logitVel ρ α (u t) 1 := by
    unfold logitVelMin
    exact le_trans (min_le_right _ _) (Finset.inf'_le (f := fun i : Fin 2 => G.logitVel ρ α (u t) i) (Finset.mem_univ (1 : Fin 2)))
  have hgt_min : -B < G.logitVelMin ρ α (u t₂) := by
    unfold logitVelMin
    refine lt_min (by linarith) ?_
    obtain ⟨j₀, _, hj₀⟩ := Finset.exists_min_image Finset.univ (fun i : Fin 2 => G.logitVel ρ α (u t₂) i)
      Finset.univ_nonempty
    have hinf_ge : G.logitVel ρ α (u t₂) j₀ ≤
        Finset.univ.inf' Finset.univ_nonempty (fun i : Fin 2 => G.logitVel ρ α (u t₂) i) :=
      Finset.le_inf' _ _ (fun j _ => hj₀ j (Finset.mem_univ j))
    linarith [(abs_lt.mp (hspeed j₀)).1]
  linarith

/-- **Arbitrary-`ρ` Infinitesimal `m = 3` Exclusion on `K₂` Under Single-Crossing / No-Upward-Crossing**:
On `K₂` at ANY `ρ > 0`, if `0 < β 0 < β 1` (with `β i = ρ * α' i - α i`) and there exists a
split point `s* ∈ [t₂, t₃]` such that `β 0 + logitVel ρ α (u t) 0 ≥ 0` on `[t₂, s*]` and `≤ 0`
on `[s*, t₃]` (which includes ALL `Q₁`-forever with `s* = t₃`, ALL `Q₂`-forever with `s* = t₂`,
and ALL `Q₁ → Q₂` transitions with no return!), then `y(t₁) = y(t₂) = y(t₃) = 0` is IMPOSSIBLE. -/
theorem k2_infinitesimal_m3_impossible_of_no_upward_crossing (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ sstar : ℝ} (h12 : t₁ < t₂) (h23 : t₂ < t₃)
    (hs_l : t₂ ≤ sstar) (hs_r : sstar ≤ t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0)
    (hβ0 : 0 < ρ * α' 0 - α 0) (hβ01 : ρ * α' 0 - α 0 < ρ * α' 1 - α 1)
    (hH₀_l : ∀ t ∈ Set.Icc t₂ sstar, 0 ≤ (ρ * α' 0 - α 0) + G.logitVel ρ α (u t) 0)
    (hH₀_r : ∀ t ∈ Set.Icc sstar t₃, (ρ * α' 0 - α 0) + G.logitVel ρ α (u t) 0 ≤ 0) :
    False := by
  let β : Fin 2 → ℝ := fun i => ρ * α' i - α i
  have hβ_pos : 0 < β 1 := lt_trans hβ0 hβ01
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |ρ * α' k - α k|) = β 1 :=
    k2_sup_abs_beta hβ0 hβ01
  -- By `general_graph_logitVel_lt_beta_linf` (from `GlobalContraction.lean`), `|logitVel(t₂, i)| < β 1`!
  have hsol12 := isFKPPSolution_mono (Set.Icc_subset_Icc_right (le_of_lt h23)) hsol
  have hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)
  have hspeed_t2 : ∀ i : Fin 2, |G.logitVel ρ α (u t₂) i| < β 1 := by
    have h := G.general_graph_logitVel_lt_beta_linf hρ h12 hsol12 hnot_unif hy12 hy1 hy2
      (by rwa [hsup_eq])
    intro i; have hi := h i; rwa [hsup_eq] at hi
  -- By `logitVelMin_monotone`, `logitVel(t, 1) ≥ logitVelMin(t) ≥ logitVelMin(t₂) > -β 1` on `[t₂, t₃]`!
  have hsol23 := isFKPPSolution_mono (Set.Icc_subset_Icc_left (le_of_lt h12)) hsol
  have hH1_pos := k2_H1_pos_on_Icc G hρ hβ_pos h23 hsol23 hspeed_t2
  -- Apply `coop2_no_Q1_to_Q2_return` on `[t₂, t₃]`!
  have hcoop := k2_uSensitivity_coop_form G hρ hsol hy
  have hW01 : 0 < G.W 0 1 := k2_W01_pos G
  let R : ℝ := ρ * G.W 0 1
  let M : ℝ := |α 0| + |α 1| + R + 1
  have hR_pos : 0 < R := mul_pos hρ hW01
  have hM_nn : 0 ≤ M := by dsimp only [M]; positivity
  have hμ_bd : ∀ t ∈ Set.Icc t₂ t₃,
      -M ≤ α 0 * (1 - 2 * u t 0) - R ∧ α 0 * (1 - 2 * u t 0) - R ≤ M ∧
      -M ≤ α 1 * (1 - 2 * u t 1) - R ∧ α 1 * (1 - 2 * u t 1) - R ≤ M := by
    intro t ht
    have htI : t ∈ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt h12) ht
    have hu0 := hsol.1 t htI 0
    have hu1 := hsol.1 t htI 1
    have ha0 : |α 0 * (1 - 2 * u t 0)| ≤ |α 0| := by
      rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 0 ∧ 1 - 2 * u t 0 ≤ 1 by constructor <;> linarith), abs_nonneg (α 0)]
    have ha1 : |α 1 * (1 - 2 * u t 1)| ≤ |α 1| := by
      rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 1 ∧ 1 - 2 * u t 1 ≤ 1 by constructor <;> linarith), abs_nonneg (α 1)]
    have h0 := abs_le.mp ha0
    have h1 := abs_le.mp ha1
    dsimp only [M]
    refine ⟨by linarith [abs_nonneg (α 1)], by linarith [abs_nonneg (α 1)],
            by linarith [abs_nonneg (α 0)], by linarith [abs_nonneg (α 0)]⟩
  have hu_cont : ∀ i : Fin 2, ContinuousOn (fun t => u t i) (Set.Icc t₂ t₃) := by
    intro i t ht
    exact (hsol.2 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht) i).continuousAt.continuousWithinAt
  have hH_cont : ∀ i : Fin 2,
      ContinuousOn (fun t => (logVar (u t) i / ρ) * (β i + G.logitVel ρ α (u t) i)) (Set.Icc t₂ t₃) := by
    intro i
    have hlv : ContinuousOn (fun t => logVar (u t) i) (Set.Icc t₂ t₃) :=
      (hu_cont i).mul (continuousOn_const.sub (hu_cont i))
    have hlap : ContinuousOn (fun t => G.lap (u t) i) (Set.Icc t₂ t₃) := by
      unfold lap
      simp only [Fin.sum_univ_two]
      exact (continuousOn_const.mul ((hu_cont i).sub (hu_cont 0))).add
        (continuousOn_const.mul ((hu_cont i).sub (hu_cont 1)))
    have hvel : ContinuousOn (fun t => G.logitVel ρ α (u t) i) (Set.Icc t₂ t₃) := by
      unfold logitVel diffRatio
      exact continuousOn_const.sub (continuousOn_const.mul
        (hlap.div hlv (fun t ht => ne_of_gt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) i))))
    exact (hlv.div_const ρ).mul (continuousOn_const.add hvel)
  exact coop2_no_Q1_to_Q2_return h23 hs_l hs_r hM_nn (le_of_lt hR_pos)
    (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).1)
    (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).2)
    (fun _ _ => hR_pos) (fun _ _ => le_rfl)
    (fun t ht => (hμ_bd t ht).1) (fun t ht => (hμ_bd t ht).2.1)
    (fun t ht => (hμ_bd t ht).2.2.1) (fun t ht => (hμ_bd t ht).2.2.2)
    (congr_fun hy2 0) (congr_fun hy2 1) (congr_fun hy3 0) (congr_fun hy3 1)
    (fun t ht => mul_nonneg (div_nonneg (le_of_lt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ⟨ht.1, le_trans ht.2 hs_r⟩)) 0)) (le_of_lt hρ)) (hH₀_l t ht))
    (fun t ht => mul_nonpos_of_nonneg_of_nonpos (div_nonneg (le_of_lt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ⟨le_trans hs_l ht.1, ht.2⟩)) 0)) (le_of_lt hρ)) (hH₀_r t ht))
    (fun t ht => le_of_lt (mul_pos (div_pos (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) 1) hρ) (hH1_pos t ht)))
    (hH_cont 0) (hH_cont 1)
    ⟨t₂, Set.left_mem_Icc.mpr (le_of_lt h23),
     Or.inr (ne_of_gt (mul_pos (div_pos (logVar_pos (hsol.1 t₂ (Set.Icc_subset_Icc_left (le_of_lt h12) (Set.left_mem_Icc.mpr (le_of_lt h23)))) 1) hρ) (hH1_pos t₂ (Set.left_mem_Icc.mpr (le_of_lt h23)))))⟩

/-- **Arbitrary-`ρ` Infinitesimal `m = 3` Exclusion on `K₂` Whenever the Dominant Coordinate
Stays Positive on `(t₂, t₃)`**:
In the ordered same-sign branch `0 < β 0 < β 1`, if `y(t, 1) > 0` for all `t ∈ (t₂, t₃)`, then
`y(t₃) = 0` is impossible because `y'(t₃, 1) = (logVar(u t₃, 1) / ρ) * (β 1 + logitVel(t₃, 1)) > 0`
forces `y(t, 1) < 0` immediately to the left of `t₃`! -/
theorem k2_infinitesimal_m3_impossible_of_dom_pos (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ : ℝ} (h12 : t₁ < t₂) (h23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0)
    (hβ0 : 0 < ρ * α' 0 - α 0) (hβ01 : ρ * α' 0 - α 0 < ρ * α' 1 - α 1)
    (hy1_pos : ∀ t ∈ Set.Ioo t₂ t₃, 0 < y t 1) :
    False := by
  let β : Fin 2 → ℝ := fun i => ρ * α' i - α i
  have hβ_pos : 0 < β 1 := lt_trans hβ0 hβ01
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |ρ * α' k - α k|) = β 1 :=
    k2_sup_abs_beta hβ0 hβ01
  have hsol12 := isFKPPSolution_mono (Set.Icc_subset_Icc_right (le_of_lt h23)) hsol
  have hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)
  have hspeed_t2 : ∀ i : Fin 2, |G.logitVel ρ α (u t₂) i| < β 1 := by
    have h := G.general_graph_logitVel_lt_beta_linf hρ h12 hsol12 hnot_unif hy12 hy1 hy2
      (by rwa [hsup_eq])
    intro i; have hi := h i; rwa [hsup_eq] at hi
  have hsol23 := isFKPPSolution_mono (Set.Icc_subset_Icc_left (le_of_lt h12)) hsol
  have hH1_t3 : 0 < β 1 + G.logitVel ρ α (u t₃) 1 :=
    k2_H1_pos_on_Icc G hρ hβ_pos h23 hsol23 hspeed_t2 t₃ (Set.right_mem_Icc.mpr (le_of_lt h23))
  have hd3 := (k2_uSensitivity_coop_form G hρ hsol hy t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans h12 h23)))).2
  have hd3_simp : HasDerivAt (fun s => y s 1)
      ((logVar (u t₃) 1 / ρ) * (β 1 + G.logitVel ρ α (u t₃) 1)) t₃ := by
    convert hd3 using 1
    have h0 : y t₃ 0 = 0 := congr_fun hy3 0
    have h1 : y t₃ 1 = 0 := congr_fun hy3 1
    rw [h0, h1]; dsimp only [β]; ring
  have hd3_pos : 0 < (logVar (u t₃) 1 / ρ) * (β 1 + G.logitVel ρ α (u t₃) 1) :=
    mul_pos (div_pos (logVar_pos (hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans h12 h23)))) 1) hρ) hH1_t3
  obtain ⟨δ, hδ, hneg⟩ := eventually_neg_left_of_hasDerivAt_pos' (congr_fun hy3 1) hd3_simp hd3_pos
  let s := t₃ - min (δ / 2) ((t₃ - t₂) / 2)
  have hs_in : s ∈ Set.Ioo t₂ t₃ :=
    ⟨by linarith [min_le_right (δ / 2) ((t₃ - t₂) / 2), sub_pos.mpr h23],
     by linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr h23))]⟩
  have hs_l : s ∈ Set.Ioo (t₃ - δ) t₃ :=
    ⟨by linarith [min_le_left (δ / 2) ((t₃ - t₂) / 2), hδ], hs_in.2⟩
  linarith [hy1_pos s hs_in, hneg s hs_l]

/-- **Sharp Arbitrary-`ρ` Infinitesimal `m = 3` Reduction on `K₂`**:
In the sole remaining ordered same-sign branch `0 < β 0 < β 1` of arbitrary-`ρ` infinitesimal
`m = 3` on `K₂`, if `y(t₁) = y(t₂) = y(t₃) = 0`, then BOTH:
1. the dominant coordinate `y(·, 1)` MUST hit zero at some `t₀ ∈ (t₂, t₃)`, AND
2. the minor forcing `H₀(t) = β 0 + logitVel ρ α (u t) 0` MUST change sign from strictly
   negative to strictly positive at some `t_a < t_b` in `(t₂, t₃)`! -/
theorem k2_infinitesimal_m3_reduction (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ : ℝ} (h12 : t₁ < t₂) (h23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0)
    (hβ0 : 0 < ρ * α' 0 - α 0) (hβ01 : ρ * α' 0 - α 0 < ρ * α' 1 - α 1) :
    (∃ t₀ ∈ Set.Ioo t₂ t₃, y t₀ 1 = 0) ∧
    (∃ t_a ∈ Set.Icc t₂ t₃, ∃ t_b ∈ Set.Icc t₂ t₃, t_a < t_b ∧
      (ρ * α' 0 - α 0) + G.logitVel ρ α (u t_a) 0 < 0 ∧
      0 < (ρ * α' 0 - α 0) + G.logitVel ρ α (u t_b) 0) := by
  let β : Fin 2 → ℝ := fun i => ρ * α' i - α i
  have hβ_pos : 0 < β 1 := lt_trans hβ0 hβ01
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |ρ * α' k - α k|) = β 1 :=
    k2_sup_abs_beta hβ0 hβ01
  have hsol12 := isFKPPSolution_mono (Set.Icc_subset_Icc_right (le_of_lt h23)) hsol
  have hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)
  have hspeed_t2 : ∀ i : Fin 2, |G.logitVel ρ α (u t₂) i| < β 1 := by
    have h := G.general_graph_logitVel_lt_beta_linf hρ h12 hsol12 hnot_unif hy12 hy1 hy2
      (by rwa [hsup_eq])
    intro i; have hi := h i; rwa [hsup_eq] at hi
  have hH1_t2 : 0 < β 1 + G.logitVel ρ α (u t₂) 1 := by
    linarith [(abs_lt.mp (hspeed_t2 1)).1]
  constructor
  · -- Part 1: `y(·, 1)` starts positive at `t₂⁺` and cannot stay positive on `(t₂, t₃)`, so IVT gives a zero `t₀ ∈ (t₂, t₃)`!
    have hnot_pos : ¬ ∀ t ∈ Set.Ioo t₂ t₃, 0 < y t 1 := fun hall =>
      k2_infinitesimal_m3_impossible_of_dom_pos G hρ h12 h23 hsol hy hnot_unif hy1 hy2 hy3 hβ0 hβ01 hall
    push Not at hnot_pos
    obtain ⟨t_le, ht_le, hyle⟩ := hnot_pos
    rcases eq_or_lt_of_le hyle with hzero | hlt
    · exact ⟨t_le, ht_le, hzero⟩
    · -- Near `t₂⁺`, `y'(t₂, 1) > 0`, so `y(s, 1) > 0` for some `s ∈ (t₂, t_le)`!
      have hd2 := (k2_uSensitivity_coop_form G hρ hsol hy t₂ ⟨le_of_lt h12, le_of_lt h23⟩).2
      have hd2_simp : HasDerivAt (fun s => y s 1)
          ((logVar (u t₂) 1 / ρ) * (β 1 + G.logitVel ρ α (u t₂) 1)) t₂ := by
        convert hd2 using 1
        have h0 : y t₂ 0 = 0 := congr_fun hy2 0
        have h1 : y t₂ 1 = 0 := congr_fun hy2 1
        rw [h0, h1]; dsimp only [β]; ring
      have hd2_pos : 0 < (logVar (u t₂) 1 / ρ) * (β 1 + G.logitVel ρ α (u t₂) 1) :=
        mul_pos (div_pos (logVar_pos (hsol.1 t₂ ⟨le_of_lt h12, le_of_lt h23⟩) 1) hρ) hH1_t2
      obtain ⟨δ, hδ, hpos⟩ := eventually_pos_right_of_hasDerivAt_pos' (congr_fun hy2 1) hd2_simp hd2_pos
      let s := t₂ + min (δ / 2) ((t_le - t₂) / 2)
      have hs_gt : t₂ < s := by linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr ht_le.1))]
      have hs_lt : s < t_le := by linarith [min_le_right (δ / 2) ((t_le - t₂) / 2), sub_pos.mpr ht_le.1]
      have hs_pos : 0 < y s 1 := hpos s ⟨hs_gt, by linarith [min_le_left (δ / 2) ((t_le - t₂) / 2), hδ]⟩
      have hcont : ContinuousOn (fun t => y t 1) (Set.Icc s t_le) := by
        intro t ht
        exact (hy t ⟨le_trans (le_of_lt h12) (le_trans (le_of_lt hs_gt) ht.1),
          le_trans ht.2 (le_of_lt ht_le.2)⟩ 1).continuousAt.continuousWithinAt
      have h0_mem : (0 : ℝ) ∈ Set.Icc (y t_le 1) (y s 1) := ⟨le_of_lt hlt, le_of_lt hs_pos⟩
      obtain ⟨t₀, ht₀, hy0⟩ := intermediate_value_Icc' (le_of_lt hs_lt) hcont h0_mem
      exact ⟨t₀, ⟨lt_of_lt_of_le hs_gt ht₀.1, lt_of_le_of_lt ht₀.2 ht_le.2⟩, hy0⟩
  · -- Part 2: If no `t_a < t_b` with `H₀(t_a) < 0 < H₀(t_b)`, then `s* = sSup {t ∈ [t₂, t₃] | H₀(t) > 0}` splits `[t₂, t₃]`!
    by_contra hno
    push Not at hno
    let H₀ : ℝ → ℝ := fun t => β 0 + G.logitVel ρ α (u t) 0
    let Spos : Set ℝ := {t | t ∈ Set.Icc t₂ t₃ ∧ 0 < H₀ t}
    by_cases hSne : Spos.Nonempty
    · -- First check if `H₀ ≥ 0` everywhere on `[t₂, t₃]` (the `Q₁`-forever case)
      by_cases hQ1 : ∀ t ∈ Set.Icc t₂ t₃, 0 ≤ H₀ t
      · -- Apply `coop2_strictPos_of_nonneg_forcing` on `[t₂, t₃]`!
        have hsol23 := isFKPPSolution_mono (Set.Icc_subset_Icc_left (le_of_lt h12)) hsol
        have hH1_pos := k2_H1_pos_on_Icc G hρ hβ_pos h23 hsol23 hspeed_t2
        have hcoop := k2_uSensitivity_coop_form G hρ hsol hy
        have hW01 : 0 < G.W 0 1 := k2_W01_pos G
        let R : ℝ := ρ * G.W 0 1
        let M : ℝ := |α 0| + |α 1| + R + 1
        have hR_pos : 0 < R := mul_pos hρ hW01
        have hM_nn : 0 ≤ M := by dsimp only [M]; positivity
        have hμ_bd : ∀ t ∈ Set.Icc t₂ t₃,
            -M ≤ α 0 * (1 - 2 * u t 0) - R ∧ α 0 * (1 - 2 * u t 0) - R ≤ M ∧
            -M ≤ α 1 * (1 - 2 * u t 1) - R ∧ α 1 * (1 - 2 * u t 1) - R ≤ M := by
          intro t ht
          have htI : t ∈ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt h12) ht
          have hu0 := hsol.1 t htI 0; have hu1 := hsol.1 t htI 1
          have ha0 : |α 0 * (1 - 2 * u t 0)| ≤ |α 0| := by
            rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 0 ∧ 1 - 2 * u t 0 ≤ 1 by constructor <;> linarith), abs_nonneg (α 0)]
          have ha1 : |α 1 * (1 - 2 * u t 1)| ≤ |α 1| := by
            rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 1 ∧ 1 - 2 * u t 1 ≤ 1 by constructor <;> linarith), abs_nonneg (α 1)]
          have h0 := abs_le.mp ha0; have h1 := abs_le.mp ha1
          dsimp only [M]
          exact ⟨by linarith [abs_nonneg (α 1)], by linarith [abs_nonneg (α 1)],
                 by linarith [abs_nonneg (α 0)], by linarith [abs_nonneg (α 0)]⟩
        have hu_cont : ∀ i : Fin 2, ContinuousOn (fun t => u t i) (Set.Icc t₂ t₃) :=
          fun i t ht => (hsol.2 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht) i).continuousAt.continuousWithinAt
        have hH_cont : ∀ i : Fin 2,
            ContinuousOn (fun t => (logVar (u t) i / ρ) * (β i + G.logitVel ρ α (u t) i)) (Set.Icc t₂ t₃) := by
          intro i
          have hlv : ContinuousOn (fun t => logVar (u t) i) (Set.Icc t₂ t₃) :=
            (hu_cont i).mul (continuousOn_const.sub (hu_cont i))
          have hlap : ContinuousOn (fun t => G.lap (u t) i) (Set.Icc t₂ t₃) := by
            unfold lap
            simp only [Fin.sum_univ_two]
            exact (continuousOn_const.mul ((hu_cont i).sub (hu_cont 0))).add
              (continuousOn_const.mul ((hu_cont i).sub (hu_cont 1)))
          have hvel : ContinuousOn (fun t => G.logitVel ρ α (u t) i) (Set.Icc t₂ t₃) := by
            unfold logitVel diffRatio
            exact continuousOn_const.sub (continuousOn_const.mul
              (hlap.div hlv (fun t ht => ne_of_gt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) i))))
          exact (hlv.div_const ρ).mul (continuousOn_const.add hvel)
        have hpos3 := coop2_strictPos_of_nonneg_forcing h23 hM_nn (le_of_lt hR_pos)
          (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).1)
          (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).2)
          (fun _ _ => hR_pos) (fun _ _ => le_rfl)
          (fun _ _ => hR_pos) (fun _ _ => le_rfl)
          (fun t ht => (hμ_bd t ht).1) (fun t ht => (hμ_bd t ht).2.1)
          (fun t ht => (hμ_bd t ht).2.2.1) (fun t ht => (hμ_bd t ht).2.2.2)
          (le_of_eq (congr_fun hy2 0).symm) (le_of_eq (congr_fun hy2 1).symm)
          (fun t ht => mul_nonneg (div_nonneg (le_of_lt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) 0)) (le_of_lt hρ)) (hQ1 t ht))
          (fun t ht => le_of_lt (mul_pos (div_pos (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) 1) hρ) (hH1_pos t ht)))
          (hH_cont 0) (hH_cont 1)
          ⟨t₂, Set.left_mem_Icc.mpr (le_of_lt h23),
           Or.inr (mul_pos (div_pos (logVar_pos (hsol.1 t₂ (Set.Icc_subset_Icc_left (le_of_lt h12) (Set.left_mem_Icc.mpr (le_of_lt h23)))) 1) hρ) (hH1_pos t₂ (Set.left_mem_Icc.mpr (le_of_lt h23))))⟩
        have hy3_1 : y t₃ 1 = 0 := congr_fun hy3 1
        linarith [hpos3.2]
      · -- `Spos` is nonempty AND `∃ t_neg ∈ [t₂, t₃], H₀ t_neg < 0`, so `sstar = sSup Spos < t₃`!
        push Not at hQ1
        obtain ⟨t_neg, ht_neg, hH_neg⟩ := hQ1
        let sstar : ℝ := sSup Spos
        have hs_l : t₂ ≤ sstar := by
          obtain ⟨t, ht⟩ := hSne
          exact le_trans ht.1.1 (le_csSup ⟨t₃, fun s hs => hs.1.2⟩ ht)
        have hs_le_neg : sstar ≤ t_neg := by
          refine csSup_le hSne (fun t ht => ?_)
          by_contra hgt; push Not at hgt
          exact absurd ht.2 (not_lt_of_ge (hno t_neg ht_neg t ht.1 hgt hH_neg))
        have hs_r : sstar ≤ t₃ := le_trans hs_le_neg ht_neg.2
        have hu_cont : ∀ i : Fin 2, ContinuousOn (fun s => u s i) (Set.Icc t₂ t₃) :=
          fun i s hs => (hsol.2 s (Set.Icc_subset_Icc_left (le_of_lt h12) hs) i).continuousAt.continuousWithinAt
        have hH₀_cont : ContinuousOn H₀ (Set.Icc t₂ t₃) := by
          dsimp only [H₀]; unfold logitVel diffRatio lap
          have hlv : ContinuousOn (fun s => logVar (u s) 0) (Set.Icc t₂ t₃) :=
            (hu_cont 0).mul (continuousOn_const.sub (hu_cont 0))
          have hlap : ContinuousOn (fun s => ∑ j : Fin 2, G.W 0 j * (u s 0 - u s j)) (Set.Icc t₂ t₃) := by
            simp only [Fin.sum_univ_two]
            exact (continuousOn_const.mul ((hu_cont 0).sub (hu_cont 0))).add
              (continuousOn_const.mul ((hu_cont 0).sub (hu_cont 1)))
          exact continuousOn_const.add (continuousOn_const.sub (continuousOn_const.mul
            (hlap.div hlv (fun s hs => ne_of_gt (logVar_pos (hsol.1 s (Set.Icc_subset_Icc_left (le_of_lt h12) hs)) 0)))))
        have hH₀_l : ∀ t ∈ Set.Icc t₂ sstar, 0 ≤ H₀ t := by
          intro t ht
          rcases eq_or_lt_of_le ht.2 with rfl | hlt
          · by_contra hneg; push Not at hneg
            have hcw := hH₀_cont sstar ⟨hs_l, hs_r⟩
            rw [Metric.continuousWithinAt_iff] at hcw
            obtain ⟨δ, hδ, hball⟩ := hcw (-H₀ sstar) (by linarith)
            obtain ⟨r, hrS, hr_gt⟩ := exists_lt_of_lt_csSup hSne (sub_lt_self sstar hδ)
            have hr_le : r ≤ sstar := le_csSup ⟨t₃, fun s hs => hs.1.2⟩ hrS
            have hdist : dist r sstar < δ := by
              rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hr_le)]; linarith
            have hclose := hball hrS.1 hdist
            rw [Real.dist_eq] at hclose
            linarith [(abs_lt.mp hclose).2, hrS.2]
          · obtain ⟨tb, htbS, htb_gt⟩ := exists_lt_of_lt_csSup hSne hlt
            by_contra hneg; push Not at hneg
            exact absurd htbS.2 (not_lt_of_ge (hno t ⟨ht.1, le_trans ht.2 hs_r⟩ tb htbS.1 htb_gt hneg))
        have hs_lt : sstar < t₃ := by
          rcases eq_or_lt_of_le hs_r with heq | hlt
          · exfalso
            have hneg_eq : t_neg = t₃ := le_antisymm ht_neg.2 (heq ▸ hs_le_neg)
            have hge := hH₀_l t₃ ⟨le_of_lt h23, le_of_eq heq.symm⟩
            rw [← hneg_eq] at hge
            linarith
          · exact hlt
        have hH₀_r : ∀ t ∈ Set.Icc sstar t₃, H₀ t ≤ 0 := by
          intro t ht
          rcases eq_or_lt_of_le ht.1 with rfl | hgt
          · by_contra hpos; push Not at hpos
            have hcw := hH₀_cont sstar ⟨hs_l, le_of_lt hs_lt⟩
            rw [Metric.continuousWithinAt_iff] at hcw
            obtain ⟨δ, hδ, hball⟩ := hcw (H₀ sstar) hpos
            let r := sstar + min (δ / 2) ((t₃ - sstar) / 2)
            have hr_gt : sstar < r := by linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr hs_lt))]
            have hr_in : r ∈ Set.Icc t₂ t₃ :=
              ⟨le_trans hs_l (le_of_lt hr_gt), by linarith [min_le_right (δ / 2) ((t₃ - sstar) / 2), sub_pos.mpr hs_lt]⟩
            have hdist : dist r sstar < δ := by
              rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hr_gt)]
              dsimp only [r]; linarith [min_le_left (δ / 2) ((t₃ - sstar) / 2)]
            have hclose := hball hr_in hdist
            rw [Real.dist_eq] at hclose
            have hr_pos : 0 < H₀ r := by linarith [(abs_lt.mp hclose).1]
            have hr_le : r ≤ sstar := le_csSup ⟨t₃, fun s hs => hs.1.2⟩ ⟨hr_in, hr_pos⟩
            linarith
          · by_contra hpos; push Not at hpos
            have ht_le : t ≤ sstar := le_csSup ⟨t₃, fun s hs => hs.1.2⟩ ⟨⟨le_trans hs_l (le_of_lt hgt), ht.2⟩, hpos⟩
            linarith
        exact k2_infinitesimal_m3_impossible_of_no_upward_crossing G hρ h12 h23 hs_l hs_r
          hsol hy hnot_unif hy1 hy2 hy3 hβ0 hβ01 hH₀_l hH₀_r
    · -- `Spos` is empty: `H₀ ≤ 0` everywhere on `[t₂, t₃]` (`Q₂`-forever) → `coop2_backward_Q2_strict_of_zero_end`!
      have hH₀_np : ∀ t ∈ Set.Icc t₂ t₃, H₀ t ≤ 0 := by
        intro t ht; by_contra hpos; push Not at hpos
        exact hSne ⟨t, ht, hpos⟩
      have hsol23 := isFKPPSolution_mono (Set.Icc_subset_Icc_left (le_of_lt h12)) hsol
      have hH1_pos := k2_H1_pos_on_Icc G hρ hβ_pos h23 hsol23 hspeed_t2
      have hcoop := k2_uSensitivity_coop_form G hρ hsol hy
      have hW01 : 0 < G.W 0 1 := k2_W01_pos G
      let R : ℝ := ρ * G.W 0 1
      let M : ℝ := |α 0| + |α 1| + R + 1
      have hR_pos : 0 < R := mul_pos hρ hW01
      have hM_nn : 0 ≤ M := by dsimp only [M]; positivity
      have hμ_bd : ∀ t ∈ Set.Icc t₂ t₃,
          -M ≤ α 0 * (1 - 2 * u t 0) - R ∧ α 0 * (1 - 2 * u t 0) - R ≤ M ∧
          -M ≤ α 1 * (1 - 2 * u t 1) - R ∧ α 1 * (1 - 2 * u t 1) - R ≤ M := by
        intro t ht
        have htI : t ∈ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt h12) ht
        have hu0 := hsol.1 t htI 0; have hu1 := hsol.1 t htI 1
        have ha0 : |α 0 * (1 - 2 * u t 0)| ≤ |α 0| := by
          rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 0 ∧ 1 - 2 * u t 0 ≤ 1 by constructor <;> linarith), abs_nonneg (α 0)]
        have ha1 : |α 1 * (1 - 2 * u t 1)| ≤ |α 1| := by
          rw [abs_mul]; nlinarith [abs_le.mpr (show -1 ≤ 1 - 2 * u t 1 ∧ 1 - 2 * u t 1 ≤ 1 by constructor <;> linarith), abs_nonneg (α 1)]
        have h0 := abs_le.mp ha0; have h1 := abs_le.mp ha1
        dsimp only [M]
        exact ⟨by linarith [abs_nonneg (α 1)], by linarith [abs_nonneg (α 1)],
               by linarith [abs_nonneg (α 0)], by linarith [abs_nonneg (α 0)]⟩
      have hu_cont : ∀ i : Fin 2, ContinuousOn (fun t => u t i) (Set.Icc t₂ t₃) :=
        fun i t ht => (hsol.2 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht) i).continuousAt.continuousWithinAt
      have hH_cont : ∀ i : Fin 2,
          ContinuousOn (fun t => (logVar (u t) i / ρ) * (β i + G.logitVel ρ α (u t) i)) (Set.Icc t₂ t₃) := by
        intro i
        have hlv : ContinuousOn (fun t => logVar (u t) i) (Set.Icc t₂ t₃) :=
          (hu_cont i).mul (continuousOn_const.sub (hu_cont i))
        have hlap : ContinuousOn (fun t => G.lap (u t) i) (Set.Icc t₂ t₃) := by
          unfold lap
          simp only [Fin.sum_univ_two]
          exact (continuousOn_const.mul ((hu_cont i).sub (hu_cont 0))).add
            (continuousOn_const.mul ((hu_cont i).sub (hu_cont 1)))
        have hvel : ContinuousOn (fun t => G.logitVel ρ α (u t) i) (Set.Icc t₂ t₃) := by
          unfold logitVel diffRatio
          exact continuousOn_const.sub (continuousOn_const.mul
            (hlap.div hlv (fun t ht => ne_of_gt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) i))))
        exact (hlv.div_const ρ).mul (continuousOn_const.add hvel)
      have hback := coop2_backward_Q2_strict_of_zero_end h23 hM_nn (le_of_lt hR_pos)
        (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).1)
        (fun t ht => (hcoop t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)).2)
        (fun _ _ => hR_pos) (fun _ _ => le_rfl)
        (fun t ht => (hμ_bd t ht).1) (fun t ht => (hμ_bd t ht).2.1)
        (fun t ht => (hμ_bd t ht).2.2.1) (fun t ht => (hμ_bd t ht).2.2.2)
        (congr_fun hy3 0) (congr_fun hy3 1)
        (fun t ht => mul_nonpos_of_nonneg_of_nonpos (div_nonneg (le_of_lt (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) 0)) (le_of_lt hρ)) (hH₀_np t ht))
        (fun t ht => le_of_lt (mul_pos (div_pos (logVar_pos (hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)) 1) hρ) (hH1_pos t ht)))
        (hH_cont 0) (hH_cont 1)
        ⟨t₂, Set.left_mem_Icc.mpr (le_of_lt h23),
         Or.inr (mul_pos (div_pos (logVar_pos (hsol.1 t₂ (Set.Icc_subset_Icc_left (le_of_lt h12) (Set.left_mem_Icc.mpr (le_of_lt h23)))) 1) hρ) (hH1_pos t₂ (Set.left_mem_Icc.mpr (le_of_lt h23))))⟩
      have hy2_1 : y t₂ 1 = 0 := congr_fun hy2 1
      linarith [hback.2]

end ConnectomeGraph
end ConnectomeFKPP
