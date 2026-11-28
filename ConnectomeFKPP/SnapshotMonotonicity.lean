import ConnectomeFKPP.LargeRhoGlobal

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
# Universal Snapshot-Velocity Monotonicity and Unconditional Arbitrary-`ρ` `m = 3` Uncoupling Impossibility

This module proves three **arbitrary-`ρ` global** results for connectome Fisher–KPP dynamics
`u'_i = -ρ (L u)_i + α_i u_i (1 - u_i)` on finite connected weighted graphs `G = (V, E, W)`:

1. **No Two Uniform Snapshots (`no_two_uniform_snapshots`)**:
   On any connected graph `G` with `ρ > 0`, a non-uniform-homogeneous trajectory can be spatially
   uniform at most once (an immediate corollary of `logitSpeedLinf_strictAnti`).

2. **Universal Snapshot-Velocity Monotonicity Law & Forced Triple Level-Crossing
   (`snapshot_logitVel_strictAnti_of_uncoupling`, `m3_uncoupling_forces_triple_crossing`)**:
   On **any connected graph `G`** at **arbitrary `ρ > 0`**, if a non-uniform-homogeneous solution
   `u` is matched at finite timestamps `t₁ < t₂ < t₃` by an uncoupled (`ρ' = 0`) trajectory with
   logit velocity `α'` (having `∃ k, 0 < α' k`, which holds WLOG by particle–hole symmetry), then
   there exists an extremal-average vertex `i₀` (`α' i₀ = max_k α' k > 0`) such that:
   * `z'_{i₀}(t₁) > z'_{i₀}(t₂) > z'_{i₀}(t₃)` strictly, and
   * `z'_{i₀}(t)` crosses `α' i₀` at least three times `t₁ < p₁ < p₂ < p₃ < t₃` with alternating
     accelerations `z''_{i₀}(p₁) ≤ 0`, `z''_{i₀}(p₂) ≥ 0`, `z''_{i₀}(p₃) ≤ 0`.

3. **Unconditional Arbitrary-`ρ` `m = 3` Uncoupling Impossibility on All 2-Block Equitable
   Partitions and on `K₂` (`finite_interval_m3_uncoupling_impossible_two_block_equitable`,
   `finite_interval_m3_uncoupling_impossible_K2`)**:
   Along any level parabola `z'_A = a_A > 0` of a 2-block equitable partition (`V = A ⊔ B` with
   arbitrary positive cross-degrees `d_{AB}, d_{BA} > 0`, including `K₂`, all star graphs `S_k`,
   and all complete bipartite graphs `K_{p,q}`), the logit acceleration is an exact quadratic
   polynomial `z''_A = ρ d_{AB} Q_{c₀}(u_A)` in `u_A`, ruling out the forced triple crossing
   completely for all `ρ > 0`, unrestricted `α_A, α_B ∈ ℝ`, and arbitrary finite `t₁ < t₂ < t₃`.
-/

/-! ### 1. Elementary Calculus and Triple-Crossing Lemmas -/

private lemma eventually_pos_right_of_hasDerivAt_pos {f : ℝ → ℝ} {f' t : ℝ}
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

private lemma eventually_neg_left_of_hasDerivAt_pos {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : 0 < f') :
    ∃ δ > 0, ∀ s ∈ Set.Ioo (t - δ) t, f s < 0 := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_left
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), 0 < h⁻¹ * (f (t + h) - f t) :=
    hlim.eventually (Ioi_mem_nhds hf')
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
  obtain ⟨δ, hδ, hprop⟩ := hev
  refine ⟨δ, hδ, fun s hs => ?_⟩
  have hmem : s - t ∈ Set.Iio (0 : ℝ) := sub_neg.mpr hs.2
  have hdist : dist (s - t) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_neg hmem]; linarith [hs.1]
  have hpos := hprop hdist hmem
  have hts : t + (s - t) = s := by ring
  rw [hts, hft, sub_zero] at hpos
  have hinv : (s - t)⁻¹ < 0 := inv_lt_zero.mpr hmem
  by_contra hge
  push Not at hge
  have hle : (s - t)⁻¹ * f s ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hinv) hge
  linarith

private lemma eventually_pos_left_of_hasDerivAt_neg {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : f' < 0) :
    ∃ δ > 0, ∀ s ∈ Set.Ioo (t - δ) t, 0 < f s := by
  obtain ⟨δ, hδ, h⟩ := eventually_neg_left_of_hasDerivAt_pos
    (f := fun s => -f s) (by simp [hft]) hd.neg (by linarith)
  exact ⟨δ, hδ, fun s hs => by linarith [h s hs]⟩

private lemma eventually_neg_right_of_hasDerivAt_neg {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : f' < 0) :
    ∃ δ > 0, ∀ s ∈ Set.Ioo t (t + δ), f s < 0 := by
  obtain ⟨δ, hδ, h⟩ := eventually_pos_right_of_hasDerivAt_pos
    (f := fun s => -f s) (by simp [hft]) hd.neg (by linarith)
  exact ⟨δ, hδ, fun s hs => by linarith [h s hs]⟩

private lemma hasDerivAt_nonpos_of_ge_left {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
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

private lemma exists_first_nonneg {g : ℝ → ℝ} {a b : ℝ} (_hab : a ≤ b)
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
  have ht₀_gt : a < t₀ := by
    refine lt_of_le_of_ne ht₀_mem.1.1 ?_
    intro hEq
    have : 0 ≤ g a := hEq ▸ ht₀_mem.2
    linarith
  have hlt : ∀ s ∈ Set.Ico a t₀, g s < 0 := by
    intro s hs
    by_contra hge
    push Not at hge
    have hsS : s ∈ S := ⟨⟨hs.1, le_trans (le_of_lt hs.2) ht₀_mem.1.2⟩, hge⟩
    have : t₀ ≤ s := csInf_le hS_bdd hsS
    linarith [hs.2]
  have hg_le : g t₀ ≤ 0 := by
    have hcont : ContinuousWithinAt g (Set.Icc a b) t₀ := hg t₀ ht₀_mem.1
    by_contra hpos
    push Not at hpos
    have hev : ∀ᶠ s in nhdsWithin t₀ (Set.Icc a b), 0 < g s :=
      hcont.eventually (Ioi_mem_nhds hpos)
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hprop⟩ := hev
    let s := t₀ - min (δ / 2) ((t₀ - a) / 2)
    have hs_ge : a ≤ s := by
      dsimp only [s]; linarith [min_le_right (δ / 2) ((t₀ - a) / 2)]
    have hs_lt : s < t₀ := by
      dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr ht₀_gt))]
    have hs_dist : dist s t₀ < δ := by
      rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hs_lt)]
      dsimp only [s]; linarith [min_le_left (δ / 2) ((t₀ - a) / 2)]
    have hgs := hprop hs_dist ⟨hs_ge, le_trans (le_of_lt hs_lt) ht₀_mem.1.2⟩
    linarith [hlt s ⟨hs_ge, hs_lt⟩]
  exact ⟨t₀, ⟨ht₀_gt, ht₀_mem.1.2⟩, le_antisymm hg_le ht₀_mem.2, hlt⟩

/-- Interior first- and second-derivative test at a maximum on `[a, b]`. -/
private lemma isMaxOn_Icc_first_second_deriv {w w' : ℝ → ℝ} {w'' a b p : ℝ}
    (hp : p ∈ Set.Ioo a b) (hmax : IsMaxOn w (Set.Icc a b) p)
    (hw : ∀ t ∈ Set.Icc a b, HasDerivAt w (w' t) t)
    (hw'' : HasDerivAt w' w'' p) :
    w' p = 0 ∧ w'' ≤ 0 := by
  have hloc : IsLocalMax w p := hmax.isLocalMax (Icc_mem_nhds hp.1 hp.2)
  have hw'0 : w' p = 0 := hloc.hasDerivAt_eq_zero (hw p ⟨le_of_lt hp.1, le_of_lt hp.2⟩)
  refine ⟨hw'0, ?_⟩
  by_contra hpos
  push Not at hpos
  obtain ⟨δ, hδ, hpos_r⟩ := eventually_pos_right_of_hasDerivAt_pos hw'0 hw'' hpos
  let q := p + min (δ / 2) ((b - p) / 2)
  have hpq : p < q := by
    dsimp only [q]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr hp.2))]
  have hqb : q ≤ b := by
    dsimp only [q]; linarith [min_le_right (δ / 2) ((b - p) / 2)]
  have hqδ : q < p + δ := by
    dsimp only [q]; linarith [min_le_left (δ / 2) ((b - p) / 2)]
  have hw_cont : ContinuousOn w (Set.Icc p q) := fun t ht =>
    (hw t ⟨le_trans (le_of_lt hp.1) ht.1, le_trans ht.2 hqb⟩).continuousAt.continuousWithinAt
  have hw_diff : ∀ t ∈ Set.Ioo p q, HasDerivAt w (w' t) t := fun t ht =>
    hw t ⟨le_trans (le_of_lt hp.1) (le_of_lt ht.1), le_trans (le_of_lt ht.2) hqb⟩
  obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope w w' hpq hw_cont hw_diff
  have hc_pos : 0 < w' c := hpos_r c ⟨hc.1, lt_trans hc.2 hqδ⟩
  have hdiff_pos : 0 < w q - w p := by
    have := div_pos_iff.mp (hslope ▸ hc_pos)
    rcases this with ⟨h1, _⟩ | ⟨_, h2⟩
    · exact h1
    · linarith
  have hle : w q ≤ w p := hmax ⟨le_trans (le_of_lt hp.1) (le_of_lt hpq), hqb⟩
  linarith

/-- Interior first- and second-derivative test at a minimum on `[a, b]`. -/
private lemma isMinOn_Icc_first_second_deriv {w w' : ℝ → ℝ} {w'' a b p : ℝ}
    (hp : p ∈ Set.Ioo a b) (hmin : IsMinOn w (Set.Icc a b) p)
    (hw : ∀ t ∈ Set.Icc a b, HasDerivAt w (w' t) t)
    (hw'' : HasDerivAt w' w'' p) :
    w' p = 0 ∧ 0 ≤ w'' := by
  have hmax : IsMaxOn (fun t => -w t) (Set.Icc a b) p := fun t ht =>
    show -w t ≤ -w p from neg_le_neg (hmin ht)
  have ⟨h1, h2⟩ := isMaxOn_Icc_first_second_deriv hp hmax
    (fun t ht => (hw t ht).neg) hw''.neg
  exact ⟨by linarith, by linarith⟩

/-- Pure 1D triple-crossing theorem: if `w` vanishes at `t₁ < t₂ < t₃` and its derivative obeys
`w'(t₁) > w'(t₂) > w'(t₃)`, then `w'` vanishes at three strictly ordered interior points
`t₁ < p₁ < p₂ < p₃ < t₃` with alternating second-derivative signs
`w''(p₁) ≤ 0`, `w''(p₂) ≥ 0`, `w''(p₃) ≤ 0`. -/
theorem triple_level_crossing_of_zeros_and_strictAnti_deriv
    {w w' w'' : ℝ → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hw : ∀ t ∈ Set.Icc t₁ t₃, HasDerivAt w (w' t) t)
    (hw' : ∀ t ∈ Set.Icc t₁ t₃, HasDerivAt w' (w'' t) t)
    (hz1 : w t₁ = 0) (hz2 : w t₂ = 0) (hz3 : w t₃ = 0)
    (hd12 : w' t₂ < w' t₁) (hd23 : w' t₃ < w' t₂) :
    ∃ p₁ p₂ p₃ : ℝ,
      t₁ < p₁ ∧ p₁ < p₂ ∧ p₂ < p₃ ∧ p₃ < t₃ ∧
      w' p₁ = 0 ∧ w' p₂ = 0 ∧ w' p₃ = 0 ∧
      w'' p₁ ≤ 0 ∧ 0 ≤ w'' p₂ ∧ w'' p₃ ≤ 0 := by
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hw_cont : ContinuousOn w (Set.Icc t₁ t₃) := fun t ht =>
    (hw t ht).continuousAt.continuousWithinAt
  have hmem1 : t₁ ∈ Set.Icc t₁ t₃ := Set.left_mem_Icc.mpr (le_of_lt ht13)
  have hmem2 : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have hmem3 : t₃ ∈ Set.Icc t₁ t₃ := Set.right_mem_Icc.mpr (le_of_lt ht13)
  by_cases h2 : 0 ≤ w' t₂
  · -- Case A: `0 ≤ w'(t₂) < w'(t₁)`
    have h1pos : 0 < w' t₁ := lt_of_le_of_lt h2 hd12
    obtain ⟨δ₁, hδ₁, hpos1⟩ := eventually_pos_right_of_hasDerivAt_pos hz1 (hw t₁ hmem1) h1pos
    let q₁ := t₁ + min (δ₁ / 2) ((t₂ - t₁) / 2)
    have hq₁_Ioo : q₁ ∈ Set.Ioo t₁ t₂ := by
      refine ⟨by dsimp only [q₁]; linarith [lt_min (half_pos hδ₁) (half_pos (sub_pos.mpr ht12))],
              by dsimp only [q₁]; linarith [min_le_right (δ₁ / 2) ((t₂ - t₁) / 2)]⟩
    have hq₁_pos : 0 < w q₁ := hpos1 q₁ ⟨hq₁_Ioo.1, by dsimp only [q₁]; linarith [min_le_left (δ₁ / 2) ((t₂ - t₁) / 2)]⟩
    obtain ⟨p₁, hp₁_Icc, hp₁_max⟩ := isCompact_Icc.exists_isMaxOn
      (Set.nonempty_Icc.mpr (le_of_lt ht12)) (hw_cont.mono (Set.Icc_subset_Icc_right (le_of_lt ht23)))
    have hp₁_pos : 0 < w p₁ := lt_of_lt_of_le hq₁_pos (hp₁_max ⟨le_of_lt hq₁_Ioo.1, le_of_lt hq₁_Ioo.2⟩)
    have hp₁_Ioo : p₁ ∈ Set.Ioo t₁ t₂ :=
      ⟨lt_of_le_of_ne hp₁_Icc.1 (fun h => by rw [← h] at hp₁_pos; linarith),
       lt_of_le_of_ne hp₁_Icc.2 (fun h => by rw [h] at hp₁_pos; linarith)⟩
    have hp₁_13 : p₁ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hp₁_Ioo.1, le_trans (le_of_lt hp₁_Ioo.2) (le_of_lt ht23)⟩
    obtain ⟨hw'p₁, hw''p₁⟩ := isMaxOn_Icc_first_second_deriv hp₁_Ioo hp₁_max
      (fun t ht => hw t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩) (hw' p₁ hp₁_13)
    by_cases h2pos : 0 < w' t₂
    · -- Subcase A1: `0 < w'(t₂)`
      obtain ⟨δ₂, hδ₂, hneg2⟩ := eventually_neg_left_of_hasDerivAt_pos hz2 (hw t₂ hmem2) h2pos
      let q₂ := t₂ - min (δ₂ / 2) ((t₂ - p₁) / 2)
      have hq₂_Ioo : q₂ ∈ Set.Ioo p₁ t₂ := by
        refine ⟨by dsimp only [q₂]; linarith [min_le_right (δ₂ / 2) ((t₂ - p₁) / 2), hp₁_Ioo.2],
                by dsimp only [q₂]; linarith [lt_min (half_pos hδ₂) (half_pos (sub_pos.mpr hp₁_Ioo.2))]⟩
      have hq₂_neg : w q₂ < 0 := hneg2 q₂ ⟨by dsimp only [q₂]; linarith [min_le_left (δ₂ / 2) ((t₂ - p₁) / 2)], hq₂_Ioo.2⟩
      obtain ⟨p₂, hp₂_Icc, hp₂_min⟩ := isCompact_Icc.exists_isMinOn
        (Set.nonempty_Icc.mpr (le_of_lt hp₁_Ioo.2))
        (hw_cont.mono (Set.Icc_subset_Icc (le_of_lt hp₁_Ioo.1) (le_of_lt ht23)))
      have hp₂_neg : w p₂ < 0 := lt_of_le_of_lt (hp₂_min ⟨le_of_lt hq₂_Ioo.1, le_of_lt hq₂_Ioo.2⟩) hq₂_neg
      have hp₂_Ioo : p₂ ∈ Set.Ioo p₁ t₂ :=
        ⟨lt_of_le_of_ne hp₂_Icc.1 (fun h => by rw [← h] at hp₂_neg; linarith),
         lt_of_le_of_ne hp₂_Icc.2 (fun h => by rw [h] at hp₂_neg; linarith)⟩
      have hp₂_13 : p₂ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt hp₁_Ioo.1) (le_of_lt hp₂_Ioo.1), le_trans (le_of_lt hp₂_Ioo.2) (le_of_lt ht23)⟩
      obtain ⟨hw'p₂, hw''p₂⟩ := isMinOn_Icc_first_second_deriv hp₂_Ioo hp₂_min
        (fun t ht => hw t ⟨le_trans (le_of_lt hp₁_Ioo.1) ht.1, le_trans ht.2 (le_of_lt ht23)⟩) (hw' p₂ hp₂_13)
      obtain ⟨δ₃, hδ₃, hpos3⟩ := eventually_pos_right_of_hasDerivAt_pos hz2 (hw t₂ hmem2) h2pos
      let q₃ := t₂ + min (δ₃ / 2) ((t₃ - t₂) / 2)
      have hq₃_Ioo : q₃ ∈ Set.Ioo t₂ t₃ := by
        refine ⟨by dsimp only [q₃]; linarith [lt_min (half_pos hδ₃) (half_pos (sub_pos.mpr ht23))],
                by dsimp only [q₃]; linarith [min_le_right (δ₃ / 2) ((t₃ - t₂) / 2)]⟩
      have hq₃_pos : 0 < w q₃ := hpos3 q₃ ⟨hq₃_Ioo.1, by dsimp only [q₃]; linarith [min_le_left (δ₃ / 2) ((t₃ - t₂) / 2)]⟩
      obtain ⟨p₃, hp₃_Icc, hp₃_max⟩ := isCompact_Icc.exists_isMaxOn
        (Set.nonempty_Icc.mpr (le_of_lt ht23))
        (hw_cont.mono (Set.Icc_subset_Icc_left (le_of_lt ht12)))
      have hp₃_pos : 0 < w p₃ := lt_of_lt_of_le hq₃_pos (hp₃_max ⟨le_of_lt hq₃_Ioo.1, le_of_lt hq₃_Ioo.2⟩)
      have hp₃_Ioo : p₃ ∈ Set.Ioo t₂ t₃ :=
        ⟨lt_of_le_of_ne hp₃_Icc.1 (fun h => by rw [← h] at hp₃_pos; linarith),
         lt_of_le_of_ne hp₃_Icc.2 (fun h => by rw [h] at hp₃_pos; linarith)⟩
      have hp₃_13 : p₃ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt hp₃_Ioo.1), le_of_lt hp₃_Ioo.2⟩
      obtain ⟨hw'p₃, hw''p₃⟩ := isMaxOn_Icc_first_second_deriv hp₃_Ioo hp₃_max
        (fun t ht => hw t ⟨le_trans (le_of_lt ht12) ht.1, ht.2⟩) (hw' p₃ hp₃_13)
      exact ⟨p₁, p₂, p₃, hp₁_Ioo.1, hp₂_Ioo.1, lt_trans hp₂_Ioo.2 hp₃_Ioo.1, hp₃_Ioo.2,
        hw'p₁, hw'p₂, hw'p₃, hw''p₁, hw''p₂, hw''p₃⟩
    · -- Subcase A2: `w'(t₂) = 0`, so `w'(t₃) < 0`
      have h3neg : w' t₃ < 0 := by linarith
      obtain ⟨δ₃, hδ₃, hpos3⟩ := eventually_pos_left_of_hasDerivAt_neg hz3 (hw t₃ hmem3) h3neg
      let q₃ := t₃ - min (δ₃ / 2) ((t₃ - t₂) / 2)
      have hq₃_Ioo : q₃ ∈ Set.Ioo t₂ t₃ := by
        refine ⟨by dsimp only [q₃]; linarith [min_le_right (δ₃ / 2) ((t₃ - t₂) / 2), ht23],
                by dsimp only [q₃]; linarith [lt_min (half_pos hδ₃) (half_pos (sub_pos.mpr ht23))]⟩
      have hq₃_pos : 0 < w q₃ := hpos3 q₃ ⟨by dsimp only [q₃]; linarith [min_le_left (δ₃ / 2) ((t₃ - t₂) / 2)], hq₃_Ioo.2⟩
      obtain ⟨p₃, hp₃_Icc, hp₃_max⟩ := isCompact_Icc.exists_isMaxOn
        (Set.nonempty_Icc.mpr (le_of_lt ht23))
        (hw_cont.mono (Set.Icc_subset_Icc_left (le_of_lt ht12)))
      have hp₃_pos : 0 < w p₃ := lt_of_lt_of_le hq₃_pos (hp₃_max ⟨le_of_lt hq₃_Ioo.1, le_of_lt hq₃_Ioo.2⟩)
      have hp₃_Ioo : p₃ ∈ Set.Ioo t₂ t₃ :=
        ⟨lt_of_le_of_ne hp₃_Icc.1 (fun h => by rw [← h] at hp₃_pos; linarith),
         lt_of_le_of_ne hp₃_Icc.2 (fun h => by rw [h] at hp₃_pos; linarith)⟩
      have hp₃_13 : p₃ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt hp₃_Ioo.1), le_of_lt hp₃_Ioo.2⟩
      obtain ⟨hw'p₃, hw''p₃⟩ := isMaxOn_Icc_first_second_deriv hp₃_Ioo hp₃_max
        (fun t ht => hw t ⟨le_trans (le_of_lt ht12) ht.1, ht.2⟩) (hw' p₃ hp₃_13)
      have hp13 : p₁ < p₃ := lt_trans hp₁_Ioo.2 hp₃_Ioo.1
      obtain ⟨p₂, hp₂_Icc, hp₂_min⟩ := isCompact_Icc.exists_isMinOn
        (Set.nonempty_Icc.mpr (le_of_lt hp13))
        (hw_cont.mono (Set.Icc_subset_Icc (le_of_lt hp₁_Ioo.1) (le_of_lt hp₃_Ioo.2)))
      have hp₂_le0 : w p₂ ≤ 0 := hz2 ▸ hp₂_min ⟨le_of_lt hp₁_Ioo.2, le_of_lt hp₃_Ioo.1⟩
      have hp₂_Ioo : p₂ ∈ Set.Ioo p₁ p₃ :=
        ⟨lt_of_le_of_ne hp₂_Icc.1 (fun h => by rw [← h] at hp₂_le0; linarith),
         lt_of_le_of_ne hp₂_Icc.2 (fun h => by rw [h] at hp₂_le0; linarith)⟩
      have hp₂_13 : p₂ ∈ Set.Icc t₁ t₃ :=
        ⟨le_trans (le_of_lt hp₁_Ioo.1) (le_of_lt hp₂_Ioo.1), le_trans (le_of_lt hp₂_Ioo.2) (le_of_lt hp₃_Ioo.2)⟩
      obtain ⟨hw'p₂, hw''p₂⟩ := isMinOn_Icc_first_second_deriv hp₂_Ioo hp₂_min
        (fun t ht => hw t ⟨le_trans (le_of_lt hp₁_Ioo.1) ht.1, le_trans ht.2 (le_of_lt hp₃_Ioo.2)⟩) (hw' p₂ hp₂_13)
      exact ⟨p₁, p₂, p₃, hp₁_Ioo.1, hp₂_Ioo.1, hp₂_Ioo.2, hp₃_Ioo.2,
        hw'p₁, hw'p₂, hw'p₃, hw''p₁, hw''p₂, hw''p₃⟩
  · -- Case B: `w'(t₃) < w'(t₂) < 0`
    push Not at h2
    have h3neg : w' t₃ < 0 := lt_trans hd23 h2
    obtain ⟨δ₁, hδ₁, hpos1⟩ := eventually_pos_left_of_hasDerivAt_neg hz2 (hw t₂ hmem2) h2
    let q₁ := t₂ - min (δ₁ / 2) ((t₂ - t₁) / 2)
    have hq₁_Ioo : q₁ ∈ Set.Ioo t₁ t₂ := by
      refine ⟨by dsimp only [q₁]; linarith [min_le_right (δ₁ / 2) ((t₂ - t₁) / 2), ht12],
              by dsimp only [q₁]; linarith [lt_min (half_pos hδ₁) (half_pos (sub_pos.mpr ht12))]⟩
    have hq₁_pos : 0 < w q₁ := hpos1 q₁ ⟨by dsimp only [q₁]; linarith [min_le_left (δ₁ / 2) ((t₂ - t₁) / 2)], hq₁_Ioo.2⟩
    obtain ⟨p₁, hp₁_Icc, hp₁_max⟩ := isCompact_Icc.exists_isMaxOn
      (Set.nonempty_Icc.mpr (le_of_lt ht12)) (hw_cont.mono (Set.Icc_subset_Icc_right (le_of_lt ht23)))
    have hp₁_pos : 0 < w p₁ := lt_of_lt_of_le hq₁_pos (hp₁_max ⟨le_of_lt hq₁_Ioo.1, le_of_lt hq₁_Ioo.2⟩)
    have hp₁_Ioo : p₁ ∈ Set.Ioo t₁ t₂ :=
      ⟨lt_of_le_of_ne hp₁_Icc.1 (fun h => by rw [← h] at hp₁_pos; linarith),
       lt_of_le_of_ne hp₁_Icc.2 (fun h => by rw [h] at hp₁_pos; linarith)⟩
    have hp₁_13 : p₁ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hp₁_Ioo.1, le_trans (le_of_lt hp₁_Ioo.2) (le_of_lt ht23)⟩
    obtain ⟨hw'p₁, hw''p₁⟩ := isMaxOn_Icc_first_second_deriv hp₁_Ioo hp₁_max
      (fun t ht => hw t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩) (hw' p₁ hp₁_13)
    obtain ⟨δ₂, hδ₂, hneg2⟩ := eventually_neg_right_of_hasDerivAt_neg hz2 (hw t₂ hmem2) h2
    let q₂ := t₂ + min (δ₂ / 2) ((t₃ - t₂) / 2)
    have hq₂_Ioo : q₂ ∈ Set.Ioo t₂ t₃ := by
      refine ⟨by dsimp only [q₂]; linarith [lt_min (half_pos hδ₂) (half_pos (sub_pos.mpr ht23))],
              by dsimp only [q₂]; linarith [min_le_right (δ₂ / 2) ((t₃ - t₂) / 2)]⟩
    have hq₂_neg : w q₂ < 0 := hneg2 q₂ ⟨hq₂_Ioo.1, by dsimp only [q₂]; linarith [min_le_left (δ₂ / 2) ((t₃ - t₂) / 2)]⟩
    obtain ⟨p₂, hp₂_Icc, hp₂_min⟩ := isCompact_Icc.exists_isMinOn
      (Set.nonempty_Icc.mpr (le_of_lt ht23)) (hw_cont.mono (Set.Icc_subset_Icc_left (le_of_lt ht12)))
    have hp₂_neg : w p₂ < 0 := lt_of_le_of_lt (hp₂_min ⟨le_of_lt hq₂_Ioo.1, le_of_lt hq₂_Ioo.2⟩) hq₂_neg
    have hp₂_Ioo : p₂ ∈ Set.Ioo t₂ t₃ :=
      ⟨lt_of_le_of_ne hp₂_Icc.1 (fun h => by rw [← h] at hp₂_neg; linarith),
       lt_of_le_of_ne hp₂_Icc.2 (fun h => by rw [h] at hp₂_neg; linarith)⟩
    have hp₂_13 : p₂ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt hp₂_Ioo.1), le_of_lt hp₂_Ioo.2⟩
    obtain ⟨hw'p₂, hw''p₂⟩ := isMinOn_Icc_first_second_deriv hp₂_Ioo hp₂_min
      (fun t ht => hw t ⟨le_trans (le_of_lt ht12) ht.1, ht.2⟩) (hw' p₂ hp₂_13)
    obtain ⟨δ₃, hδ₃, hpos3⟩ := eventually_pos_left_of_hasDerivAt_neg hz3 (hw t₃ hmem3) h3neg
    let q₃ := t₃ - min (δ₃ / 2) ((t₃ - p₂) / 2)
    have hq₃_Ioo : q₃ ∈ Set.Ioo p₂ t₃ := by
      refine ⟨by dsimp only [q₃]; linarith [min_le_right (δ₃ / 2) ((t₃ - p₂) / 2), hp₂_Ioo.2],
              by dsimp only [q₃]; linarith [lt_min (half_pos hδ₃) (half_pos (sub_pos.mpr hp₂_Ioo.2))]⟩
    have hq₃_pos : 0 < w q₃ := hpos3 q₃ ⟨by dsimp only [q₃]; linarith [min_le_left (δ₃ / 2) ((t₃ - p₂) / 2)], hq₃_Ioo.2⟩
    obtain ⟨p₃, hp₃_Icc, hp₃_max⟩ := isCompact_Icc.exists_isMaxOn
      (Set.nonempty_Icc.mpr (le_of_lt hp₂_Ioo.2))
      (hw_cont.mono (Set.Icc_subset_Icc_left (le_trans (le_of_lt ht12) (le_of_lt hp₂_Ioo.1))))
    have hp₃_pos : 0 < w p₃ := lt_of_lt_of_le hq₃_pos (hp₃_max ⟨le_of_lt hq₃_Ioo.1, le_of_lt hq₃_Ioo.2⟩)
    have hp₃_Ioo : p₃ ∈ Set.Ioo p₂ t₃ :=
      ⟨lt_of_le_of_ne hp₃_Icc.1 (fun h => by rw [← h] at hp₃_pos; linarith),
       lt_of_le_of_ne hp₃_Icc.2 (fun h => by rw [h] at hp₃_pos; linarith)⟩
    have hp₃_13 : p₃ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_trans (le_of_lt hp₂_Ioo.1) (le_of_lt hp₃_Ioo.1)), le_of_lt hp₃_Ioo.2⟩
    obtain ⟨hw'p₃, hw''p₃⟩ := isMaxOn_Icc_first_second_deriv hp₃_Ioo hp₃_max
      (fun t ht => hw t ⟨le_trans (le_of_lt ht12) (le_trans (le_of_lt hp₂_Ioo.1) ht.1), ht.2⟩) (hw' p₃ hp₃_13)
    exact ⟨p₁, p₂, p₃, hp₁_Ioo.1, lt_trans hp₁_Ioo.2 hp₂_Ioo.1, hp₃_Ioo.1, hp₃_Ioo.2,
      hw'p₁, hw'p₂, hw'p₃, hw''p₁, hw''p₂, hw''p₃⟩

/-! ### 2. General Connected-Graph Theorems: No Two Uniform Snapshots & Universal Snapshot-Velocity Monotonicity -/

/-- On any connected graph `G` with `ρ > 0`, a non-uniform-homogeneous solution cannot be
spatially uniform at two distinct timestamps `t₁ < t₂`. -/
theorem no_two_uniform_snapshots [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ)
    {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht12 : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hu1_unif : ∀ i j, u t₁ i = u t₁ j) :
    ¬ (∀ i j, u t₂ i = u t₂ j) := by
  intro hu2_unif
  have hα_nc : ¬ ∀ i j, α i = α j := fun h => hnot_unif ⟨hu1_unif, h⟩
  have hα_ne0 : ∃ i : V, α i ≠ 0 := by
    by_contra h
    push Not at h
    exact hα_nc (fun i j => by rw [h i, h j])
  have hdiff1 : ∀ i, G.diffRatio (u t₁) i = 0 := by
    intro i; unfold diffRatio lap
    have h0 : ∑ j : V, G.W i j * (u t₁ i - u t₁ j) = 0 :=
      Finset.sum_eq_zero (fun j _ => by rw [hu1_unif i j, sub_self, mul_zero])
    rw [h0, zero_div]
  have hdiff2 : ∀ i, G.diffRatio (u t₂) i = 0 := by
    intro i; unfold diffRatio lap
    have h0 : ∑ j : V, G.W i j * (u t₂ i - u t₂ j) = 0 :=
      Finset.sum_eq_zero (fun j _ => by rw [hu2_unif i j, sub_self, mul_zero])
    rw [h0, zero_div]
  have hvel_eq : ∀ i, G.logitVel ρ α (u t₁) i = α i ∧ G.logitVel ρ α (u t₂) i = α i := by
    intro i; unfold logitVel; rw [hdiff1 i, hdiff2 i]; simp
  have hne0 : ∃ i : V, G.logitVel ρ α (u t₁) i ≠ 0 := by
    obtain ⟨i, hi⟩ := hα_ne0
    exact ⟨i, by rw [(hvel_eq i).1]; exact hi⟩
  have hstrict := G.logitSpeedLinf_strictAnti hρ ht12 hsol hnot_unif hne0
  have hlinf_eq : G.logitSpeedLinf ρ α (u t₂) = G.logitSpeedLinf ρ α (u t₁) := by
    unfold logitSpeedLinf
    congr 1; ext i; rw [(hvel_eq i).1, (hvel_eq i).2]
  linarith

private lemma hasDerivAt_uncoupled_ref {W : Type*} (u₀ α' : W → ℝ) (t₁ t : ℝ) (k : W) :
    HasDerivAt (fun s => sigmoid (logit (u₀ k) + α' k * (s - t₁)))
      (α' k * logVar (fun j => sigmoid (logit (u₀ j) + α' j * (t - t₁))) k) t := by
  have hlin : HasDerivAt (fun s => logit (u₀ k) + α' k * (s - t₁)) (α' k) t := by
    simpa using ((hasDerivAt_id t).sub_const t₁).const_mul (α' k) |>.const_add (logit (u₀ k))
  have hcomp := (hasDerivAt_sigmoid (logit (u₀ k) + α' k * (t - t₁))).comp t hlin
  have hval : sigmoid (logit (u₀ k) + α' k * (t - t₁)) *
        (1 - sigmoid (logit (u₀ k) + α' k * (t - t₁))) * α' k =
      α' k * logVar (fun j => sigmoid (logit (u₀ j) + α' j * (t - t₁))) k := by
    unfold logVar; ring
  rw [hval] at hcomp
  exact hcomp

/-- **Universal Snapshot-Velocity Monotonicity Law** (all connected graphs `G`, arbitrary `ρ > 0`):
If a non-uniform-homogeneous solution `u` is matched at finite times `t₁ < t₂ < t₃` by an
uncoupled trajectory with constant logit velocity `α'` having `∃ k, 0 < α' k`, then there exists
an extremal-average vertex `i₀` (`α' i₀ = max_k α' k > 0`) at which the true logit velocity drops
strictly across all three snapshots: `z'_{i₀}(t₁) > z'_{i₀}(t₂) > z'_{i₀}(t₃)`. -/
theorem snapshot_logitVel_strictAnti_of_uncoupling [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ)
    {α α' : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (h12 : ∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁))
    (h23 : ∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂))
    (hpos_ex : ∃ k : V, 0 < α' k) :
    ∃ i₀ : V, (∀ k, α' k ≤ α' i₀) ∧ 0 < α' i₀ ∧
      G.logitVel ρ α (u t₂) i₀ < G.logitVel ρ α (u t₁) i₀ ∧
      G.logitVel ρ α (u t₃) i₀ < G.logitVel ρ α (u t₂) i₀ := by
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hmem1 : t₁ ∈ Set.Icc t₁ t₃ := Set.left_mem_Icc.mpr (le_of_lt ht13)
  have hmem2 : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have hmem3 : t₃ ∈ Set.Icc t₁ t₃ := Set.right_mem_Icc.mpr (le_of_lt ht13)
  let v : ℝ → V → ℝ := fun t k => sigmoid (logit (u t₁ k) + α' k * (t - t₁))
  have hv_in : ∀ t k, 0 < v t k ∧ v t k < 1 := fun t k => ⟨sigmoid_pos _, sigmoid_lt_one _⟩
  have hv_eq1 : v t₁ = u t₁ := funext fun k => by
    dsimp only [v]; simp only [sub_self, mul_zero, add_zero]
    exact sigmoid_logit (hsol.1 t₁ hmem1 k).1 (hsol.1 t₁ hmem1 k).2
  have hv_eq2 : v t₂ = u t₂ := funext fun k => by
    dsimp only [v]
    have harg : logit (u t₁ k) + α' k * (t₂ - t₁) = logit (u t₂ k) := by linarith [h12 k]
    rw [harg, sigmoid_logit (hsol.1 t₂ hmem2 k).1 (hsol.1 t₂ hmem2 k).2]
  have hv_eq3 : v t₃ = u t₃ := funext fun k => by
    dsimp only [v]
    have harg : logit (u t₁ k) + α' k * (t₃ - t₁) = logit (u t₃ k) := by
      have h13 : α' k * (t₃ - t₁) = α' k * (t₂ - t₁) + α' k * (t₃ - t₂) := by ring
      linarith [h12 k, h23 k, h13]
    rw [harg, sigmoid_logit (hsol.1 t₃ hmem3 k).1 (hsol.1 t₃ hmem3 k).2]
  have hv_deriv : ∀ t k, HasDerivAt (fun s => v s k) (α' k * logVar (v t) k) t :=
    fun t k => hasDerivAt_uncoupled_ref (u t₁) α' t₁ t k
  have hex_i0 : ∃ i₀ : V, (∀ k, α' k ≤ α' i₀) ∧ 0 < α' i₀ ∧
      ∀ t ∈ Set.Icc t₁ t₃,
        0 < (∑ j : V, G.W i₀ j * (α' i₀ * (v t i₀ - v t j) ^ 2 + (α' i₀ - α' j) * logVar (v t) j))
            / logVar (v t) i₀ := by
    by_cases hconst : ∀ i j, α' i = α' j
    · have hu1_nc : ¬ ∀ i j, u t₁ i = u t₁ j := by
        intro hu1_u
        have hu2_u : ∀ i j, u t₂ i = u t₂ j := by
          intro i j
          rw [← congrFun hv_eq2 i, ← congrFun hv_eq2 j]
          dsimp only [v]; rw [hu1_u i j, hconst i j]
        have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
          ⟨fun t ht => hsol.1 t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩,
           fun t ht => hsol.2 t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩⟩
        exact G.no_two_uniform_snapshots hρ ht12 hsol12 hnot_unif hu1_u hu2_u
      obtain ⟨i₀, j₀, _, hW, hlt⟩ := G.exists_edge_max_gt hu1_nc
      obtain ⟨k₀, hk₀⟩ := hpos_ex
      have ha_pos : 0 < α' i₀ := by rw [hconst i₀ k₀]; exact hk₀
      refine ⟨i₀, fun k => le_of_eq (hconst k i₀), ha_pos, fun t _ => ?_⟩
      refine div_pos ?_ (logVar_pos (hv_in t) i₀)
      have hterm_nn : ∀ j ∈ Finset.univ,
          0 ≤ G.W i₀ j * (α' i₀ * (v t i₀ - v t j) ^ 2 + (α' i₀ - α' j) * logVar (v t) j) := by
        intro j _
        rw [hconst j i₀, sub_self, zero_mul, add_zero]
        exact mul_nonneg (G.W_nonneg i₀ j) (mul_nonneg (le_of_lt ha_pos) (sq_nonneg _))
      have hne : v t i₀ ≠ v t j₀ := by
        intro hEq
        have hlog_eq := congrArg logit hEq
        dsimp only [v] at hlog_eq
        rw [logit_sigmoid, logit_sigmoid, hconst j₀ i₀] at hlog_eq
        have hlog_lt : logit (u t₁ j₀) < logit (u t₁ i₀) :=
          (logit_lt_logit_iff (hsol.1 t₁ hmem1 j₀) (hsol.1 t₁ hmem1 i₀)).mpr hlt
        linarith
      have hterm_pos : 0 < G.W i₀ j₀ * (α' i₀ * (v t i₀ - v t j₀) ^ 2 + (α' i₀ - α' j₀) * logVar (v t) j₀) := by
        rw [hconst j₀ i₀, sub_self, zero_mul, add_zero]
        exact mul_pos hW (mul_pos ha_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hne)))
      exact Finset.sum_pos' hterm_nn ⟨j₀, Finset.mem_univ j₀, hterm_pos⟩
    · obtain ⟨i₀, j₀, hmax, hW, hlt⟩ := G.exists_edge_max_gt hconst
      obtain ⟨k₀, hk₀⟩ := hpos_ex
      have ha_pos : 0 < α' i₀ := lt_of_lt_of_le hk₀ (hmax k₀)
      refine ⟨i₀, hmax, ha_pos, fun t _ => ?_⟩
      refine div_pos ?_ (logVar_pos (hv_in t) i₀)
      have hterm_nn : ∀ j ∈ Finset.univ,
          0 ≤ G.W i₀ j * (α' i₀ * (v t i₀ - v t j) ^ 2 + (α' i₀ - α' j) * logVar (v t) j) := fun j _ =>
        mul_nonneg (G.W_nonneg i₀ j) (add_nonneg
          (mul_nonneg (le_of_lt ha_pos) (sq_nonneg _))
          (mul_nonneg (sub_nonneg.mpr (hmax j)) (le_of_lt (logVar_pos (hv_in t) j))))
      have hterm_pos : 0 < G.W i₀ j₀ * (α' i₀ * (v t i₀ - v t j₀) ^ 2 + (α' i₀ - α' j₀) * logVar (v t) j₀) :=
        mul_pos hW (add_pos_of_nonneg_of_pos
          (mul_nonneg (le_of_lt ha_pos) (sq_nonneg _))
          (mul_pos (sub_pos.mpr hlt) (logVar_pos (hv_in t) j₀)))
      exact Finset.sum_pos' hterm_nn ⟨j₀, Finset.mem_univ j₀, hterm_pos⟩
  obtain ⟨i₀, hmax, ha_pos, hderiv_pos⟩ := hex_i0
  have hf_deriv : ∀ t ∈ Set.Icc t₁ t₃,
      HasDerivAt (fun s => G.diffRatio (v s) i₀)
        ((∑ j : V, G.W i₀ j * (α' i₀ * (v t i₀ - v t j) ^ 2 + (α' i₀ - α' j) * logVar (v t) j))
          / logVar (v t) i₀) t :=
    fun t _ => G.hasDerivAt_diffRatio_logit_vel (hv_in t) (hv_deriv t) i₀
  have hf_strict : StrictMonoOn (fun s => G.diffRatio (v s) i₀) (Set.Icc t₁ t₃) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
      (fun t ht => (hf_deriv t ht).continuousAt.continuousWithinAt) ?_
    intro t ht
    rw [interior_Icc] at ht
    have htI : t ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht.1, le_of_lt ht.2⟩
    rw [(hf_deriv t htI).deriv]
    exact hderiv_pos t htI
  have hf12 : G.diffRatio (u t₁) i₀ < G.diffRatio (u t₂) i₀ := by
    have h : G.diffRatio (v t₁) i₀ < G.diffRatio (v t₂) i₀ := hf_strict hmem1 hmem2 ht12
    rwa [hv_eq1, hv_eq2] at h
  have hf23 : G.diffRatio (u t₂) i₀ < G.diffRatio (u t₃) i₀ := by
    have h : G.diffRatio (v t₂) i₀ < G.diffRatio (v t₃) i₀ := hf_strict hmem2 hmem3 ht23
    rwa [hv_eq2, hv_eq3] at h
  refine ⟨i₀, hmax, ha_pos, ?_, ?_⟩
  · unfold logitVel; nlinarith
  · unfold logitVel; nlinarith

/-- Exact logit-acceleration expression `z''_i(t)` along a Fisher–KPP solution. -/
def logitAcc (ρ : ℝ) (α u : V → ℝ) (i : V) : ℝ :=
  -ρ * ((∑ j : V, G.W i j *
    (G.logitVel ρ α u i * (u i - u j) ^ 2 +
     (G.logitVel ρ α u i - G.logitVel ρ α u j) * logVar u j)) / logVar u i)

lemma hasDerivAt_logitVel_acc {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) {t : ℝ} (ht : t ∈ I) (i : V) :
    HasDerivAt (fun s => G.logitVel ρ α (u s) i) (G.logitAcc ρ α (u t) i) t :=
  G.hasDerivAt_logitVel hsol ht i

private lemma hasDerivAt_logit_residual {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ}
    {I : Set ℝ} (hsol : G.IsFKPPSolution ρ α u I) {t₁ t : ℝ} (ht : t ∈ I) (i : V) (c : ℝ) :
    HasDerivAt (fun s => logit (u s i) - logit (u t₁ i) - c * (s - t₁))
      (G.logitVel ρ α (u t) i - c) t := by
  have hlog := G.hasDerivAt_logit_fkpp hsol ht i
  have hlin : HasDerivAt (fun s => logit (u t₁ i) + c * (s - t₁)) c t := by
    simpa using ((hasDerivAt_id t).sub_const t₁).const_mul c |>.const_add (logit (u t₁ i))
  have hsub := hlog.sub hlin
  have hfun : ((fun s => logit (u s i)) - fun s => logit (u t₁ i) + c * (s - t₁)) =
      (fun s => logit (u s i) - logit (u t₁ i) - c * (s - t₁)) := by
    ext s; simp only [Pi.sub_apply]; ring
  rw [hfun] at hsub
  exact hsub

/-- **Forced Triple Level-Crossing Theorem** (all connected graphs `G`, arbitrary `ρ > 0`):
Whenever an uncoupled trajectory with logit velocity `α'` (`∃ k, 0 < α' k`) matches a
non-uniform-homogeneous coupled (`ρ > 0`) trajectory `u` at `t₁ < t₂ < t₃`, there exist an
extremal-average vertex `i₀` (`α' i₀ = max_k α' k > 0`) and three strictly ordered interior times
`t₁ < p₁ < p₂ < p₃ < t₃` at which `z'_{i₀}(p_k) = α' i₀` with alternating accelerations
`z''_{i₀}(p₁) ≤ 0`, `z''_{i₀}(p₂) ≥ 0`, `z''_{i₀}(p₃) ≤ 0`. -/
theorem m3_uncoupling_forces_triple_crossing [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ)
    {α α' : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (h12 : ∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁))
    (h23 : ∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂))
    (hpos_ex : ∃ k : V, 0 < α' k) :
    ∃ i₀ : V, ∃ p₁ p₂ p₃ : ℝ,
      (∀ k, α' k ≤ α' i₀) ∧ 0 < α' i₀ ∧
      t₁ < p₁ ∧ p₁ < p₂ ∧ p₂ < p₃ ∧ p₃ < t₃ ∧
      G.logitVel ρ α (u p₁) i₀ = α' i₀ ∧
      G.logitVel ρ α (u p₂) i₀ = α' i₀ ∧
      G.logitVel ρ α (u p₃) i₀ = α' i₀ ∧
      G.logitAcc ρ α (u p₁) i₀ ≤ 0 ∧
      0 ≤ G.logitAcc ρ α (u p₂) i₀ ∧
      G.logitAcc ρ α (u p₃) i₀ ≤ 0 := by
  obtain ⟨i₀, hmax, ha_pos, hvel12, hvel23⟩ :=
    G.snapshot_logitVel_strictAnti_of_uncoupling hρ ht12 ht23 hsol hnot_unif h12 h23 hpos_ex
  let w : ℝ → ℝ := fun t => logit (u t i₀) - logit (u t₁ i₀) - α' i₀ * (t - t₁)
  let w' : ℝ → ℝ := fun t => G.logitVel ρ α (u t) i₀ - α' i₀
  let w'' : ℝ → ℝ := fun t => G.logitAcc ρ α (u t) i₀
  have hw_deriv : ∀ t ∈ Set.Icc t₁ t₃, HasDerivAt w (w' t) t :=
    fun t ht => G.hasDerivAt_logit_residual hsol ht i₀ (α' i₀)
  have hw'_deriv : ∀ t ∈ Set.Icc t₁ t₃, HasDerivAt w' (w'' t) t :=
    fun t ht => (G.hasDerivAt_logitVel hsol ht i₀).sub_const (α' i₀)
  have hz1 : w t₁ = 0 := by dsimp only [w]; ring
  have hz2 : w t₂ = 0 := by dsimp only [w]; linarith [h12 i₀]
  have hz3 : w t₃ = 0 := by
    dsimp only [w]
    have h13 : α' i₀ * (t₃ - t₁) = α' i₀ * (t₂ - t₁) + α' i₀ * (t₃ - t₂) := by ring
    linarith [h12 i₀, h23 i₀, h13]
  obtain ⟨p₁, p₂, p₃, h1, h2, h3, h4, hwp1, hwp2, hwp3, ha1, ha2, ha3⟩ :=
    triple_level_crossing_of_zeros_and_strictAnti_deriv ht12 ht23 hw_deriv hw'_deriv
      hz1 hz2 hz3 (by dsimp only [w']; linarith) (by dsimp only [w']; linarith)
  exact ⟨i₀, p₁, p₂, p₃, hmax, ha_pos, h1, h2, h3, h4,
    sub_eq_zero.mp hwp1, sub_eq_zero.mp hwp2, sub_eq_zero.mp hwp3, ha1, ha2, ha3⟩

/-! ### 3. Unconditional Arbitrary-`ρ` `m = 3` Uncoupling Impossibility on 2-Block Equitable Partitions & `K₂` -/

/-- Exact quadratic level-curve polynomial `Q_{c₀}(x)` governing `z''_A = ρ d_{AB} Q_{c₀}(u_A)`
along the level parabola `z'_A = a₀` of any 2-block equitable partition. -/
private def levelQuadPoly (κ₁ αB a₀ c₀ x : ℝ) : ℝ :=
  αB * c₀ ^ 2 * x ^ 2 + c₀ * (αB * (2 - c₀) - 2 * a₀) * x + κ₁ * c₀ + (αB - a₀) * (1 - c₀)

private lemma two_block_acc_eq_levelQuadPoly {κ₀ κ₁ αB a₀ c₀ x₀ x₁ : ℝ}
    (hp₀ : x₀ * (1 - x₀) ≠ 0) (hp₁ : x₁ * (1 - x₁) ≠ 0)
    (hx₁ : x₁ = x₀ - c₀ * (x₀ * (1 - x₀))) :
    -κ₀ * ((a₀ * (x₀ - x₁) ^ 2 + (a₀ - (αB - κ₁ * ((x₁ - x₀) / (x₁ * (1 - x₁))))) * (x₁ * (1 - x₁)))
      / (x₀ * (1 - x₀))) =
    κ₀ * levelQuadPoly κ₁ αB a₀ c₀ x₀ := by
  have hcancel : (αB - κ₁ * ((x₁ - x₀) / (x₁ * (1 - x₁)))) * (x₁ * (1 - x₁)) =
      αB * (x₁ * (1 - x₁)) - κ₁ * (x₁ - x₀) := by
    rw [sub_mul, mul_assoc, div_mul_cancel₀ _ hp₁]
  have hnum : a₀ * (x₀ - x₁) ^ 2 + (a₀ - (αB - κ₁ * ((x₁ - x₀) / (x₁ * (1 - x₁))))) * (x₁ * (1 - x₁)) =
      -(x₀ * (1 - x₀)) * levelQuadPoly κ₁ αB a₀ c₀ x₀ := by
    rw [sub_mul, hcancel, hx₁]
    unfold levelQuadPoly
    ring
  rw [hnum]
  have hdiv : -(x₀ * (1 - x₀)) * levelQuadPoly κ₁ αB a₀ c₀ x₀ / (x₀ * (1 - x₀)) =
      -levelQuadPoly κ₁ αB a₀ c₀ x₀ := by
    rw [neg_mul, neg_div, mul_div_cancel_left₀ _ hp₀]
  rw [hdiv]
  ring

private lemma quad_leading_nonpos_of_alt_signs {A B C x₁ x₂ x₃ : ℝ}
    (h12 : x₁ < x₂) (h23 : x₂ < x₃)
    (hq1 : A * x₁ ^ 2 + B * x₁ + C ≤ 0)
    (hq2 : 0 ≤ A * x₂ ^ 2 + B * x₂ + C)
    (hq3 : A * x₃ ^ 2 + B * x₃ + C ≤ 0) :
    A ≤ 0 ∧ (A = 0 → B = 0 ∧ C = 0) := by
  set Q₁ := A * x₁ ^ 2 + B * x₁ + C
  set Q₂ := A * x₂ ^ 2 + B * x₂ + C
  set Q₃ := A * x₃ ^ 2 + B * x₃ + C
  have hdd : (Q₃ - Q₂) / (x₃ - x₂) - (Q₂ - Q₁) / (x₂ - x₁) = A * (x₃ - x₁) := by
    dsimp only [Q₁, Q₂, Q₃]
    have h1 : x₂ - x₁ ≠ 0 := ne_of_gt (sub_pos.mpr h12)
    have h2 : x₃ - x₂ ≠ 0 := ne_of_gt (sub_pos.mpr h23)
    field_simp [h1, h2]
    ring
  have hterm1 : (Q₃ - Q₂) / (x₃ - x₂) ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (by linarith) (le_of_lt (sub_pos.mpr h23))
  have hterm2 : 0 ≤ (Q₂ - Q₁) / (x₂ - x₁) :=
    div_nonneg (by linarith) (le_of_lt (sub_pos.mpr h12))
  have hA_le : A ≤ 0 := by nlinarith [sub_pos.mpr (lt_trans h12 h23)]
  refine ⟨hA_le, fun hA0 => ?_⟩
  rw [hA0, zero_mul] at hdd
  have ht10 : (Q₃ - Q₂) / (x₃ - x₂) = 0 := by linarith
  have ht20 : (Q₂ - Q₁) / (x₂ - x₁) = 0 := by linarith
  have hQ32 : Q₃ = Q₂ := by
    have := (div_eq_zero_iff.mp ht10).resolve_right (ne_of_gt (sub_pos.mpr h23))
    linarith
  have hQ21 : Q₂ = Q₁ := by
    have := (div_eq_zero_iff.mp ht20).resolve_right (ne_of_gt (sub_pos.mpr h12))
    linarith
  have hQ10 : Q₁ = 0 := by linarith
  have hQ20 : Q₂ = 0 := by linarith
  dsimp only [Q₁, Q₂] at hQ10 hQ20
  rw [hA0] at hQ10 hQ20
  have hB0 : B = 0 := by nlinarith
  have hC0 : C = 0 := by nlinarith
  exact ⟨hB0, hC0⟩

private lemma levelQuadPoly_sub (κ₁ αB a₀ c₀ x₁ x₂ : ℝ) :
    levelQuadPoly κ₁ αB a₀ c₀ x₂ - levelQuadPoly κ₁ αB a₀ c₀ x₁ =
      c₀ * (x₂ - x₁) * (αB * (1 - c₀ * (1 - x₁)) + αB * (1 + c₀ * x₂) - 2 * a₀) := by
  unfold levelQuadPoly; ring

/-- Pure algebraic impossibility from the quadratic level-curve signs at `x₁ < x₂ < x₃`:
if `c₀ ≠ 0` or `αB ≠ aA` (non-uniformity), `0 < aA`, `0 < κ₁`, `0 < x₁ < 1`, `0 < x₂ < 1`,
`x₁' = x₁ - c₀ x₁(1-x₁) > 0`, `x₂' = x₂ - c₀ x₂(1-x₂) ∈ (0, 1)`, `vB₂ > 0`,
and `Q(x₁) ≤ 0`, `0 ≤ Q(x₂)`, `Q(x₃) ≤ 0`, then `False`. -/
private lemma two_block_levelQuad_contradiction
    {κ₁ αB aA c₀ x₁ x₂ x₃ y₁ y₂ : ℝ}
    (hκ₁ : 0 < κ₁) (haA : 0 < aA) (h12 : x₁ < x₂) (h23 : x₂ < x₃)
    (hx1_pos : 0 < x₁) (hx2_pos : 0 < x₂) (hx2_lt1 : x₂ < 1)
    (hy1_pos : 0 < y₁) (hy2_pos : 0 < y₂) (hy2_lt1 : y₂ < 1)
    (hy1_eq : y₁ = x₁ - c₀ * (x₁ * (1 - x₁)))
    (hy2_eq : y₂ = x₂ - c₀ * (x₂ * (1 - x₂)))
    (hvB2_pos : 0 < αB - κ₁ * ((y₂ - x₂) / (y₂ * (1 - y₂))))
    (hQ1 : levelQuadPoly κ₁ αB aA c₀ x₁ ≤ 0)
    (hQ2 : 0 ≤ levelQuadPoly κ₁ αB aA c₀ x₂)
    (hQ3 : levelQuadPoly κ₁ αB aA c₀ x₃ ≤ 0)
    (hnot_c0_zero : ¬ (c₀ = 0 ∧ αB = aA)) :
    False := by
  have hq := quad_leading_nonpos_of_alt_signs
    (A := αB * c₀ ^ 2) (B := c₀ * (αB * (2 - c₀) - 2 * aA)) (C := κ₁ * c₀ + (αB - aA) * (1 - c₀))
    h12 h23
    (by unfold levelQuadPoly at hQ1; linarith)
    (by unfold levelQuadPoly at hQ2; linarith)
    (by unfold levelQuadPoly at hQ3; linarith)
  have hlead_ne : αB * c₀ ^ 2 ≠ 0 := by
    intro h0
    obtain ⟨hB0, hC0⟩ := hq.2 h0
    rcases mul_eq_zero.mp h0 with hαB0 | hc0_sq
    · have hc0 : c₀ = 0 := by rw [hαB0] at hB0; nlinarith
      rw [hαB0, hc0] at hC0; linarith
    · have hc0 : c₀ = 0 := sq_eq_zero_iff.mp hc0_sq
      have hαB_eq : αB = aA := by rw [hc0] at hC0; linarith
      exact hnot_c0_zero ⟨hc0, hαB_eq⟩
  have hlead_neg : αB * c₀ ^ 2 < 0 := lt_of_le_of_ne hq.1 hlead_ne
  have hc0_ne : c₀ ≠ 0 := fun h => hlead_ne (by simp [h])
  have hαB_neg : αB < 0 := by nlinarith [sq_pos_of_ne_zero hc0_ne]
  -- Positive `vB₂` with `αB < 0` forces `c₀ > 0`!
  have hpA2 : 0 < x₂ * (1 - x₂) := mul_pos hx2_pos (sub_pos.mpr hx2_lt1)
  have hpB2 : 0 < y₂ * (1 - y₂) := mul_pos hy2_pos (sub_pos.mpr hy2_lt1)
  have hc0_pos : 0 < c₀ := by
    have hdiff : y₂ - x₂ = -c₀ * (x₂ * (1 - x₂)) := by linarith
    rw [hdiff] at hvB2_pos
    have hrew : αB - κ₁ * (-c₀ * (x₂ * (1 - x₂)) / (y₂ * (1 - y₂))) =
        αB + c₀ * (κ₁ * ((x₂ * (1 - x₂)) / (y₂ * (1 - y₂)))) := by ring
    rw [hrew] at hvB2_pos
    have hfac : 0 < κ₁ * ((x₂ * (1 - x₂)) / (y₂ * (1 - y₂))) := mul_pos hκ₁ (div_pos hpA2 hpB2)
    nlinarith
  -- Final contradiction via `levelQuadPoly_sub`:
  have h1m_pos : 0 < 1 - c₀ * (1 - x₁) := by
    have hfac : y₁ = x₁ * (1 - c₀ * (1 - x₁)) := by linarith
    nlinarith
  have h1p_pos : 0 < 1 + c₀ * x₂ := by nlinarith
  have hbr_neg : αB * (1 - c₀ * (1 - x₁)) + αB * (1 + c₀ * x₂) - 2 * aA < 0 := by nlinarith
  have hQdiff_neg : levelQuadPoly κ₁ αB aA c₀ x₂ - levelQuadPoly κ₁ αB aA c₀ x₁ < 0 := by
    rw [levelQuadPoly_sub]
    exact mul_neg_of_pos_of_neg (mul_pos hc0_pos (sub_pos.mpr h12)) hbr_neg
  linarith

/-- Block-wise Laplacian and acceleration identities for an arbitrary 2-block equitable partition. -/
private lemma two_block_lap_A (inA : V → Bool) {dAB : ℝ}
    (hdegAB : ∀ i, inA i = true → ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W i j = dAB)
    (x₀ x₁ : ℝ) {i : V} (hi : inA i = true) :
    G.lap (fun k => if inA k then x₀ else x₁) i = dAB * (x₀ - x₁) := by
  unfold lap
  have hsplit : ∑ j : V, G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁)) =
      (∑ j ∈ Finset.univ.filter (fun j => inA j = true),
        G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁))) +
      (∑ j ∈ Finset.univ.filter (fun j => inA j = false),
        G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁))) := by
    have h := (Finset.sum_filter_add_sum_filter_not Finset.univ (fun j => inA j = true)
      (fun j => G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁)))).symm
    rw [h]; congr 1
  rw [hsplit]
  have h1 : ∑ j ∈ Finset.univ.filter (fun j => inA j = true),
      G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁)) = 0 :=
    Finset.sum_eq_zero (fun j hj => by rw [hi, (Finset.mem_filter.mp hj).2]; simp)
  have h2 : ∑ j ∈ Finset.univ.filter (fun j => inA j = false),
      G.W i j * ((if inA i then x₀ else x₁) - (if inA j then x₀ else x₁)) = dAB * (x₀ - x₁) := by
    calc _ = ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W i j * (x₀ - x₁) :=
          Finset.sum_congr rfl (fun j hj => by rw [hi, (Finset.mem_filter.mp hj).2]; simp)
      _ = (∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W i j) * (x₀ - x₁) :=
          (Finset.sum_mul _ _ _).symm
      _ = dAB * (x₀ - x₁) := by rw [hdegAB i hi]
  rw [h1, h2, zero_add]

private lemma two_block_lap_B (inA : V → Bool) {dBA : ℝ}
    (hdegBA : ∀ i, inA i = false → ∑ j ∈ Finset.univ.filter (fun j => inA j = true), G.W i j = dBA)
    (x₀ x₁ : ℝ) {i : V} (hi : inA i = false) :
    G.lap (fun k => if inA k then x₀ else x₁) i = dBA * (x₁ - x₀) := by
  have hA := G.two_block_lap_A (fun j => !inA j)
    (fun k hk => by
      have hf : Finset.univ.filter (fun j => (!inA j) = false) =
          Finset.univ.filter (fun j => inA j = true) := by ext j; simp
      rw [hf]; exact hdegBA k (by simpa using hk))
    x₁ x₀ (by simpa using hi)
  have hfun : (fun k => if !inA k then x₁ else x₀) = (fun k => if inA k then x₀ else x₁) := by
    ext k; cases inA k <;> simp
  rwa [hfun] at hA

/-- Core directional impossibility for an arbitrary (possibly asymmetric) 2-block equitable
partition when block `A` has strictly positive average logit velocity `aA > 0` and `aB ≤ aA`. -/
private theorem two_block_equitable_m3_uncoupling_impossible_dir [Nonempty V]
    {ρ dAB dBA : ℝ} (hρ : 0 < ρ) (hdAB : 0 < dAB) (hdBA : 0 < dBA)
    (inA : V → Bool) (hA_ne : ∃ i, inA i = true) (hB_ne : ∃ i, inA i = false)
    (hdegAB : ∀ i, inA i = true → ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W i j = dAB)
    (hdegBA : ∀ i, inA i = false → ∑ j ∈ Finset.univ.filter (fun j => inA j = true), G.W i j = dBA)
    {αA αB aA aB : ℝ} {x₀ x₁ : ℝ → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ (fun i => if inA i then αA else αB)
      (fun t i => if inA i then x₀ t else x₁ t) (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, (if inA i then x₀ t₁ else x₁ t₁) = (if inA j then x₀ t₁ else x₁ t₁)) ∧
      (∀ i j, (if inA i then αA else αB) = (if inA j then αA else αB))))
    (h12 : ∀ i, logit (if inA i then x₀ t₂ else x₁ t₂) - logit (if inA i then x₀ t₁ else x₁ t₁) =
      (if inA i then aA else aB) * (t₂ - t₁))
    (h23 : ∀ i, logit (if inA i then x₀ t₃ else x₁ t₃) - logit (if inA i then x₀ t₂ else x₁ t₂) =
      (if inA i then aA else aB) * (t₃ - t₂))
    (haA_pos : 0 < aA) (haB_le : aB ≤ aA) :
    False := by
  let α : V → ℝ := fun i => if inA i then αA else αB
  let α' : V → ℝ := fun i => if inA i then aA else aB
  let u : ℝ → V → ℝ := fun t i => if inA i then x₀ t else x₁ t
  obtain ⟨iA, hiA⟩ := hA_ne
  obtain ⟨iB, hiB⟩ := hB_ne
  have ht13 : t₁ < t₃ := lt_trans ht12 ht23
  have hmem1 : t₁ ∈ Set.Icc t₁ t₃ := Set.left_mem_Icc.mpr (le_of_lt ht13)
  have hmem2 : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have hmem3 : t₃ ∈ Set.Icc t₁ t₃ := Set.right_mem_Icc.mpr (le_of_lt ht13)
  -- Block-constant logit velocities
  have hvel_A : ∀ t, ∀ i, inA i = true →
      G.logitVel ρ α (u t) i = αA - (ρ * dAB) * ((x₀ t - x₁ t) / (x₀ t * (1 - x₀ t))) := by
    intro t i hi
    unfold logitVel diffRatio logVar
    rw [G.two_block_lap_A inA hdegAB (x₀ t) (x₁ t) hi]
    dsimp only [α, u]; rw [hi]; simp; ring
  have hvel_B : ∀ t, ∀ i, inA i = false →
      G.logitVel ρ α (u t) i = αB - (ρ * dBA) * ((x₁ t - x₀ t) / (x₁ t * (1 - x₁ t))) := by
    intro t i hi
    unfold logitVel diffRatio logVar
    rw [G.two_block_lap_B inA hdegBA (x₀ t) (x₁ t) hi]
    dsimp only [α, u]; rw [hi]; simp; ring
  -- Block-constant acceleration on A
  have hacc_A : ∀ t,
      G.logitAcc ρ α (u t) iA =
        -(ρ * dAB) * ((G.logitVel ρ α (u t) iA * (x₀ t - x₁ t) ^ 2 +
          (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) iB) * (x₁ t * (1 - x₁ t)))
          / (x₀ t * (1 - x₀ t))) := by
    intro t
    unfold logitAcc
    have hsplit : ∑ j : V, G.W iA j *
          (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
           (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j) =
        (∑ j ∈ Finset.univ.filter (fun j => inA j = true), G.W iA j *
          (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
           (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j)) +
        (∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W iA j *
          (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
           (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j)) := by
      have h := (Finset.sum_filter_add_sum_filter_not Finset.univ (fun j => inA j = true)
        (fun j => G.W iA j * (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
          (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j))).symm
      rw [h]; congr 1
    rw [hsplit]
    have h1 : ∑ j ∈ Finset.univ.filter (fun j => inA j = true), G.W iA j *
          (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
           (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j) = 0 :=
      Finset.sum_eq_zero (fun j hj => by
        have hj' := (Finset.mem_filter.mp hj).2
        have hvj : G.logitVel ρ α (u t) j = G.logitVel ρ α (u t) iA := by
          rw [hvel_A t j hj', hvel_A t iA hiA]
        rw [hvj]; dsimp only [u]; rw [hiA, hj']; simp)
    have h2 : ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W iA j *
          (G.logitVel ρ α (u t) iA * (u t iA - u t j) ^ 2 +
           (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) j) * logVar (u t) j) =
        dAB * (G.logitVel ρ α (u t) iA * (x₀ t - x₁ t) ^ 2 +
          (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) iB) * (x₁ t * (1 - x₁ t))) := by
      calc _ = ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W iA j *
              (G.logitVel ρ α (u t) iA * (x₀ t - x₁ t) ^ 2 +
               (G.logitVel ρ α (u t) iA - G.logitVel ρ α (u t) iB) * (x₁ t * (1 - x₁ t))) :=
            Finset.sum_congr rfl (fun j hj => by
              have hj' := (Finset.mem_filter.mp hj).2
              have hvj : G.logitVel ρ α (u t) j = G.logitVel ρ α (u t) iB := by
                rw [hvel_B t j hj', hvel_B t iB hiB]
              rw [hvj]; unfold logVar; dsimp only [u]; rw [hiA, hj']; simp)
        _ = (∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W iA j) * _ :=
            (Finset.sum_mul _ _ _).symm
        _ = _ := by rw [hdegAB iA hiA]
    rw [h1, h2, zero_add]
    unfold logVar; dsimp only [u]; rw [hiA]; simp; ring
  -- Step 1: Universal snapshot-velocity monotonicity on block A (`z'_{iA}(t₁) > z'_{iA}(t₂) > z'_{iA}(t₃)`)!
  let v : ℝ → V → ℝ := fun t k => sigmoid (logit (u t₁ k) + α' k * (t - t₁))
  have hv_in : ∀ t k, 0 < v t k ∧ v t k < 1 := fun t k => ⟨sigmoid_pos _, sigmoid_lt_one _⟩
  have hv_eq1 : v t₁ = u t₁ := funext fun k => by
    dsimp only [v]; simp only [sub_self, mul_zero, add_zero]
    exact sigmoid_logit (hsol.1 t₁ hmem1 k).1 (hsol.1 t₁ hmem1 k).2
  have hv_eq2 : v t₂ = u t₂ := funext fun k => by
    dsimp only [v]
    have harg : logit (u t₁ k) + α' k * (t₂ - t₁) = logit (u t₂ k) := by linarith [h12 k]
    rw [harg, sigmoid_logit (hsol.1 t₂ hmem2 k).1 (hsol.1 t₂ hmem2 k).2]
  have hv_eq3 : v t₃ = u t₃ := funext fun k => by
    dsimp only [v]
    have harg : logit (u t₁ k) + α' k * (t₃ - t₁) = logit (u t₃ k) := by
      have h13 : α' k * (t₃ - t₁) = α' k * (t₂ - t₁) + α' k * (t₃ - t₂) := by ring
      linarith [h12 k, h23 k, h13]
    rw [harg, sigmoid_logit (hsol.1 t₃ hmem3 k).1 (hsol.1 t₃ hmem3 k).2]
  have hv_deriv : ∀ t k, HasDerivAt (fun s => v s k) (α' k * logVar (v t) k) t :=
    fun t k => hasDerivAt_uncoupled_ref (u t₁) α' t₁ t k
  have hpos_edge : ∃ j₀ : V, inA j₀ = false ∧ 0 < G.W iA j₀ := by
    by_contra h; push Not at h
    have hsum0 : ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W iA j = 0 :=
      Finset.sum_eq_zero (fun j hj => le_antisymm (h j (Finset.mem_filter.mp hj).2) (G.W_nonneg iA j))
    rw [hdegAB iA hiA] at hsum0; linarith
  obtain ⟨j₀, hj₀B, hWj₀⟩ := hpos_edge
  have ha'_iA : α' iA = aA := by dsimp only [α']; rw [hiA]; simp
  have ha'_max : ∀ k, α' k ≤ α' iA := by
    intro k; dsimp only [α']; rw [hiA]; simp; split_ifs <;> linarith
  have hderiv_pos : ∀ t ∈ Set.Icc t₁ t₃,
      0 < (∑ j : V, G.W iA j * (α' iA * (v t iA - v t j) ^ 2 + (α' iA - α' j) * logVar (v t) j))
          / logVar (v t) iA := by
    intro t _
    refine div_pos ?_ (logVar_pos (hv_in t) iA)
    have hterm_nn : ∀ j ∈ Finset.univ,
        0 ≤ G.W iA j * (α' iA * (v t iA - v t j) ^ 2 + (α' iA - α' j) * logVar (v t) j) := fun j _ =>
      mul_nonneg (G.W_nonneg iA j) (add_nonneg
        (mul_nonneg (by rw [ha'_iA]; exact le_of_lt haA_pos) (sq_nonneg _))
        (mul_nonneg (sub_nonneg.mpr (ha'_max j)) (le_of_lt (logVar_pos (hv_in t) j))))
    have hterm_pos : 0 < G.W iA j₀ * (α' iA * (v t iA - v t j₀) ^ 2 + (α' iA - α' j₀) * logVar (v t) j₀) := by
      by_cases hab_lt : aB < aA
      · have hj₀_lt : α' j₀ < α' iA := by dsimp only [α']; rw [hiA, hj₀B]; simpa
        exact mul_pos hWj₀ (add_pos_of_nonneg_of_pos
          (mul_nonneg (by rw [ha'_iA]; exact le_of_lt haA_pos) (sq_nonneg _))
          (mul_pos (sub_pos.mpr hj₀_lt) (logVar_pos (hv_in t) j₀)))
      · have hab_eq : aB = aA := le_antisymm haB_le (not_lt.mp hab_lt)
        have hx01_ne : x₀ t₁ ≠ x₁ t₁ := by
          intro hx_eq
          have hu1_u : ∀ i j, u t₁ i = u t₁ j := fun i j => by dsimp only [u]; split_ifs <;> simp [hx_eq]
          have hu2_u : ∀ i j, u t₂ i = u t₂ j := fun i j => by
            rw [← congrFun hv_eq2 i, ← congrFun hv_eq2 j]; dsimp only [v]
            have ha'_eq : α' i = α' j := by dsimp only [α']; split_ifs <;> simp [hab_eq]
            rw [hu1_u i j, ha'_eq]
          have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
            ⟨fun s hs => hsol.1 s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩,
             fun s hs => hsol.2 s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩⟩
          exact G.no_two_uniform_snapshots hρ ht12 hsol12 hnot_unif hu1_u hu2_u
        have hv_ne : v t iA ≠ v t j₀ := by
          intro hEq
          have hlog_eq := congrArg logit hEq
          dsimp only [v] at hlog_eq
          have ha'_eq : α' j₀ = α' iA := by dsimp only [α']; rw [hiA, hj₀B]; simp [hab_eq]
          rw [logit_sigmoid, logit_sigmoid, ha'_eq] at hlog_eq
          have hlog_u : logit (u t₁ iA) = logit (u t₁ j₀) := by linarith
          have hs := congrArg sigmoid hlog_u
          rw [sigmoid_logit (hsol.1 t₁ hmem1 iA).1 (hsol.1 t₁ hmem1 iA).2,
              sigmoid_logit (hsol.1 t₁ hmem1 j₀).1 (hsol.1 t₁ hmem1 j₀).2] at hs
          dsimp only [u] at hs; rw [hiA, hj₀B] at hs; simp at hs
          exact hx01_ne hs
        have hαj : α' iA - α' j₀ = 0 := by dsimp only [α']; rw [hiA, hj₀B]; simp [hab_eq]
        rw [hαj, zero_mul, add_zero, ha'_iA]
        exact mul_pos hWj₀ (mul_pos haA_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hv_ne)))
    exact Finset.sum_pos' hterm_nn ⟨j₀, Finset.mem_univ j₀, hterm_pos⟩
  have hf_strict : StrictMonoOn (fun s => G.diffRatio (v s) iA) (Set.Icc t₁ t₃) := by
    have hf_d : ∀ t ∈ Set.Icc t₁ t₃, HasDerivAt (fun s => G.diffRatio (v s) iA) _ t :=
      fun t _ => G.hasDerivAt_diffRatio_logit_vel (hv_in t) (hv_deriv t) iA
    refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
      (fun t ht => (hf_d t ht).continuousAt.continuousWithinAt) ?_
    intro t ht; rw [interior_Icc] at ht
    have htI : t ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht.1, le_of_lt ht.2⟩
    rw [(hf_d t htI).deriv]; exact hderiv_pos t htI
  have hvel12 : G.logitVel ρ α (u t₂) iA < G.logitVel ρ α (u t₁) iA := by
    have h : G.diffRatio (v t₁) iA < G.diffRatio (v t₂) iA := hf_strict hmem1 hmem2 ht12
    rw [hv_eq1, hv_eq2] at h; unfold logitVel; nlinarith
  have hvel23 : G.logitVel ρ α (u t₃) iA < G.logitVel ρ α (u t₂) iA := by
    have h : G.diffRatio (v t₂) iA < G.diffRatio (v t₃) iA := hf_strict hmem2 hmem3 ht23
    rw [hv_eq2, hv_eq3] at h; unfold logitVel; nlinarith
  -- Step 2: Triple crossing `t₁ < p₁ < p₂ < p₃ < t₃` of `z'_{iA} = aA`!
  have h12_iA : logit (u t₂ iA) - logit (u t₁ iA) = aA * (t₂ - t₁) := by
    simpa [u, hiA] using h12 iA
  have h23_iA : logit (u t₃ iA) - logit (u t₂ iA) = aA * (t₃ - t₂) := by
    simpa [u, hiA] using h23 iA
  have hz3_eq : logit (u t₃ iA) - logit (u t₁ iA) - aA * (t₃ - t₁) = 0 := by
    have h13 : aA * (t₃ - t₁) = aA * (t₂ - t₁) + aA * (t₃ - t₂) := by ring
    linarith
  obtain ⟨p₁, p₂, p₃, hp1_gt, hp12, hp23, hp3_lt, hzp1, hzp2, hzp3, hap1, hap2, hap3⟩ :=
    triple_level_crossing_of_zeros_and_strictAnti_deriv ht12 ht23
      (fun t ht => G.hasDerivAt_logit_residual hsol ht iA aA)
      (fun t ht => (G.hasDerivAt_logitVel_acc hsol ht iA).sub_const aA)
      (by ring) (by linarith) hz3_eq (by linarith) (by linarith)
  have hvp1 : G.logitVel ρ α (u p₁) iA = aA := sub_eq_zero.mp hzp1
  have hvp2 : G.logitVel ρ α (u p₂) iA = aA := sub_eq_zero.mp hzp2
  have hvp3 : G.logitVel ρ α (u p₃) iA = aA := sub_eq_zero.mp hzp3
  have hp1_I : p₁ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt hp1_gt, le_of_lt (lt_trans hp12 (lt_trans hp23 hp3_lt))⟩
  have hp2_I : p₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt (lt_trans hp1_gt hp12), le_of_lt (lt_trans hp23 hp3_lt)⟩
  have hp3_I : p₃ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt (lt_trans hp1_gt (lt_trans hp12 hp23)), le_of_lt hp3_lt⟩
  -- Step 3: No zero-crossing return on `[p₁, p₃]` -> `z'_A > 0` on `[p₁, p₃]` -> `x₀(p₁) < x₀(p₂) < x₀(p₃)`!
  have hvelA_pos : ∀ t ∈ Set.Icc p₁ p₃, 0 < G.logitVel ρ α (u t) iA := by
    intro t ht
    by_contra hle0; push Not at hle0
    have hp13 : p₁ ≤ p₃ := le_of_lt (lt_trans hp12 hp23)
    have hv_cont : ContinuousOn (fun s => -G.logitVel ρ α (u s) iA) (Set.Icc p₁ p₃) := fun s hs =>
      (G.hasDerivAt_logitVel hsol ⟨le_trans hp1_I.1 hs.1, le_trans hs.2 hp3_I.2⟩ iA).neg.continuousAt.continuousWithinAt
    obtain ⟨t₀, ht₀_Ioc, ht₀_neg0, hlt_l⟩ := exists_first_nonneg hp13 hv_cont
      (by rw [hvp1]; linarith) ⟨t, ht, by linarith⟩
    have ht₀_I : t₀ ∈ Set.Icc t₁ t₃ := ⟨le_trans hp1_I.1 (le_of_lt ht₀_Ioc.1), le_trans ht₀_Ioc.2 hp3_I.2⟩
    have hvA0 : G.logitVel ρ α (u t₀) iA = 0 := by linarith
    have hacc_le : G.logitAcc ρ α (u t₀) iA ≤ 0 :=
      hasDerivAt_nonpos_of_ge_left ht₀_Ioc.1 (G.hasDerivAt_logitVel hsol ht₀_I iA) (fun s hs => by linarith [hlt_l s hs])
    have hacc_val := hacc_A t₀
    rw [hvA0, zero_mul, zero_add, zero_sub] at hacc_val
    have hpA_pos : 0 < x₀ t₀ * (1 - x₀ t₀) := by
      have h := logVar_pos (hsol.1 t₀ ht₀_I) iA; unfold logVar at h; dsimp only [u] at h; rw [hiA] at h; simpa using h
    have hpB_pos : 0 < x₁ t₀ * (1 - x₁ t₀) := by
      have h := logVar_pos (hsol.1 t₀ ht₀_I) iB; unfold logVar at h; dsimp only [u] at h; rw [hiB] at h; simpa using h
    have hvB_le0 : G.logitVel ρ α (u t₀) iB ≤ 0 := by
      have hrew : -(ρ * dAB) * ((-G.logitVel ρ α (u t₀) iB * (x₁ t₀ * (1 - x₁ t₀))) / (x₀ t₀ * (1 - x₀ t₀))) =
          (ρ * dAB * (x₁ t₀ * (1 - x₁ t₀)) / (x₀ t₀ * (1 - x₀ t₀))) * G.logitVel ρ α (u t₀) iB := by ring
      rw [hrew] at hacc_val
      have hcoeff : 0 < ρ * dAB * (x₁ t₀ * (1 - x₁ t₀)) / (x₀ t₀ * (1 - x₀ t₀)) :=
        div_pos (mul_pos (mul_pos hρ hdAB) hpB_pos) hpA_pos
      nlinarith
    have hM0 : G.logitVelMax ρ α (u t₀) ≤ 0 := by
      unfold logitVelMax
      refine max_le (le_refl 0) ?_
      rw [Finset.sup'_le_iff]; intro k _
      cases hk : inA k
      · rw [hvel_B t₀ k hk, ← hvel_B t₀ iB hiB]; exact hvB_le0
      · rw [hvel_A t₀ k hk, ← hvel_A t₀ iA hiA, hvA0]
    have hanti := G.logitVelMax_antitone (le_of_lt hρ) hsol ht₀_I hp3_I ht₀_Ioc.2
    have hv3_le : G.logitVel ρ α (u p₃) iA ≤ G.logitVelMax ρ α (u p₃) :=
      le_trans (Finset.le_sup' (fun i => G.logitVel ρ α (u p₃) i) (Finset.mem_univ iA)) (le_max_right _ _)
    linarith
  have hx0_strict : StrictMonoOn x₀ (Set.Icc p₁ p₃) := by
    have hx0_d : ∀ t ∈ Set.Icc p₁ p₃, HasDerivAt x₀ (G.logitVel ρ α (u t) iA * (x₀ t * (1 - x₀ t))) t := by
      intro t ht
      have htI : t ∈ Set.Icc t₁ t₃ := ⟨le_trans hp1_I.1 ht.1, le_trans ht.2 hp3_I.2⟩
      have hd := hsol.2 t htI iA
      have hfun : (fun s => u s iA) = x₀ := by ext s; dsimp only [u]; rw [hiA]; simp
      rw [hfun] at hd
      have hp_ne : logVar (u t) iA ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t htI) iA)
      have hrhs : G.fkppRHS ρ α (u t) iA = G.logitVel ρ α (u t) iA * (x₀ t * (1 - x₀ t)) := by
        have hp_eq : logVar (u t) iA = x₀ t * (1 - x₀ t) := by unfold logVar; dsimp only [u]; rw [hiA]; simp
        unfold fkppRHS logitVel diffRatio
        rw [← hp_eq, sub_mul, mul_assoc, div_mul_cancel₀ _ hp_ne]; ring
      rwa [hrhs] at hd
    refine strictMonoOn_of_deriv_pos (convex_Icc p₁ p₃)
      (fun t ht => (hx0_d t ht).continuousAt.continuousWithinAt) ?_
    intro t ht; rw [interior_Icc] at ht
    have htP : t ∈ Set.Icc p₁ p₃ := ⟨le_of_lt ht.1, le_of_lt ht.2⟩
    have htI : t ∈ Set.Icc t₁ t₃ := ⟨le_trans hp1_I.1 htP.1, le_trans htP.2 hp3_I.2⟩
    rw [(hx0_d t htP).deriv]
    have hpA : 0 < x₀ t * (1 - x₀ t) := by
      have h := logVar_pos (hsol.1 t htI) iA; unfold logVar at h; dsimp only [u] at h; rw [hiA] at h; simpa using h
    exact mul_pos (hvelA_pos t htP) hpA
  have hx12 : x₀ p₁ < x₀ p₂ := hx0_strict (Set.left_mem_Icc.mpr (le_of_lt (lt_trans hp12 hp23)))
    ⟨le_of_lt hp12, le_of_lt hp23⟩ hp12
  have hx23 : x₀ p₂ < x₀ p₃ := hx0_strict ⟨le_of_lt hp12, le_of_lt hp23⟩
    (Set.right_mem_Icc.mpr (le_of_lt (lt_trans hp12 hp23))) hp23
  -- Step 4: Evaluate quadratic level-curve polynomial and conclude via `two_block_levelQuad_contradiction`!
  set κ₀ : ℝ := ρ * dAB
  set κ₁ : ℝ := ρ * dBA
  have hκ₀ : 0 < κ₀ := mul_pos hρ hdAB
  have hκ₁ : 0 < κ₁ := mul_pos hρ hdBA
  set c₀ : ℝ := (αA - aA) / κ₀
  have hQ_at : ∀ p ∈ Set.Icc t₁ t₃, G.logitVel ρ α (u p) iA = aA →
      x₁ p = x₀ p - c₀ * (x₀ p * (1 - x₀ p)) ∧
      G.logitAcc ρ α (u p) iA = κ₀ * levelQuadPoly κ₁ αB aA c₀ (x₀ p) := by
    intro p hp hvA
    have hpA_pos : 0 < x₀ p * (1 - x₀ p) := by
      have h := logVar_pos (hsol.1 p hp) iA; unfold logVar at h; dsimp only [u] at h; rw [hiA] at h; simpa using h
    have hpB_pos : 0 < x₁ p * (1 - x₁ p) := by
      have h := logVar_pos (hsol.1 p hp) iB; unfold logVar at h; dsimp only [u] at h; rw [hiB] at h; simpa using h
    have hvA_form := hvel_A p iA hiA
    rw [hvA] at hvA_form
    have hx₁_eq : x₁ p = x₀ p - c₀ * (x₀ p * (1 - x₀ p)) := by
      have h1 : κ₀ * ((x₀ p - x₁ p) / (x₀ p * (1 - x₀ p))) = αA - aA := by dsimp only [κ₀]; linarith
      have h2 : (x₀ p - x₁ p) / (x₀ p * (1 - x₀ p)) = c₀ := by
        dsimp only [c₀]; exact (eq_div_iff (ne_of_gt hκ₀)).mpr (by linarith)
      have h3 : x₀ p - x₁ p = c₀ * (x₀ p * (1 - x₀ p)) := (div_eq_iff (ne_of_gt hpA_pos)).mp h2
      linarith
    refine ⟨hx₁_eq, ?_⟩
    rw [hacc_A p, hvA, hvel_B p iB hiB]
    exact two_block_acc_eq_levelQuadPoly (ne_of_gt hpA_pos) (ne_of_gt hpB_pos) hx₁_eq
  obtain ⟨hx1_p1, hQ1_eq⟩ := hQ_at p₁ hp1_I hvp1
  obtain ⟨hx1_p2, hQ2_eq⟩ := hQ_at p₂ hp2_I hvp2
  obtain ⟨_, hQ3_eq⟩ := hQ_at p₃ hp3_I hvp3
  have hQ1 : levelQuadPoly κ₁ αB aA c₀ (x₀ p₁) ≤ 0 :=
    nonpos_of_mul_nonpos_right (hQ1_eq ▸ hap1) hκ₀
  have hQ2 : 0 ≤ levelQuadPoly κ₁ αB aA c₀ (x₀ p₂) :=
    nonneg_of_mul_nonneg_right (hQ2_eq ▸ hap2) hκ₀
  have hQ3 : levelQuadPoly κ₁ αB aA c₀ (x₀ p₃) ≤ 0 :=
    nonpos_of_mul_nonpos_right (hQ3_eq ▸ hap3) hκ₀
  have hvB2_pos : 0 < αB - κ₁ * ((x₁ p₂ - x₀ p₂) / (x₁ p₂ * (1 - x₁ p₂))) := by
    rw [← hvel_B p₂ iB hiB]
    have hacc2 := hacc_A p₂; rw [hvp2] at hacc2
    have hpA2_pos : 0 < x₀ p₂ * (1 - x₀ p₂) := by
      have h := logVar_pos (hsol.1 p₂ hp2_I) iA; unfold logVar at h; dsimp only [u] at h; rw [hiA] at h; simpa using h
    have hpB2_pos : 0 < x₁ p₂ * (1 - x₁ p₂) := by
      have h := logVar_pos (hsol.1 p₂ hp2_I) iB; unfold logVar at h; dsimp only [u] at h; rw [hiB] at h; simpa using h
    have hdiv_le : (aA * (x₀ p₂ - x₁ p₂) ^ 2 + (aA - G.logitVel ρ α (u p₂) iB) * (x₁ p₂ * (1 - x₁ p₂)))
        / (x₀ p₂ * (1 - x₀ p₂)) ≤ 0 := by
      have hneg_ge : 0 ≤ -κ₀ * ((aA * (x₀ p₂ - x₁ p₂) ^ 2 + (aA - G.logitVel ρ α (u p₂) iB) * (x₁ p₂ * (1 - x₁ p₂)))
          / (x₀ p₂ * (1 - x₀ p₂))) := hacc2 ▸ hap2
      have hmul_le : κ₀ * ((aA * (x₀ p₂ - x₁ p₂) ^ 2 + (aA - G.logitVel ρ α (u p₂) iB) * (x₁ p₂ * (1 - x₁ p₂)))
          / (x₀ p₂ * (1 - x₀ p₂))) ≤ 0 := by
        rw [neg_mul] at hneg_ge; exact neg_nonneg.mp hneg_ge
      exact nonpos_of_mul_nonpos_right hmul_le hκ₀
    have hnum_le : aA * (x₀ p₂ - x₁ p₂) ^ 2 + (aA - G.logitVel ρ α (u p₂) iB) * (x₁ p₂ * (1 - x₁ p₂)) ≤ 0 := by
      have h := mul_nonpos_of_nonpos_of_nonneg hdiv_le (le_of_lt hpA2_pos)
      rwa [div_mul_cancel₀ _ (ne_of_gt hpA2_pos)] at h
    have hsq_nn : 0 ≤ aA * (x₀ p₂ - x₁ p₂) ^ 2 := mul_nonneg (le_of_lt haA_pos) (sq_nonneg _)
    have hdiff_le : (aA - G.logitVel ρ α (u p₂) iB) * (x₁ p₂ * (1 - x₁ p₂)) ≤ 0 := by linarith
    have ha_le : aA - G.logitVel ρ α (u p₂) iB ≤ 0 := nonpos_of_mul_nonpos_left hdiff_le hpB2_pos
    linarith
  have hnot_c0 : ¬ (c₀ = 0 ∧ αB = aA) := by
    intro ⟨hc0, hαB_eq⟩
    have hαA_eq : αA = aA := by
      dsimp only [c₀] at hc0
      have := (div_eq_zero_iff.mp hc0).resolve_right (ne_of_gt hκ₀)
      linarith
    have hx_eq : x₁ p₁ = x₀ p₁ := by rw [hc0] at hx1_p1; linarith
    have hu_unif_p1 : ∀ i j, u p₁ i = u p₁ j := fun i j => by dsimp only [u]; split_ifs <;> simp [hx_eq]
    have hα_unif : ∀ i j, α i = α j := fun i j => by dsimp only [α]; split_ifs <;> simp [hαA_eq, hαB_eq]
    exact hnot_unif ⟨G.uniform_on_Icc_of_uniform_at hp1_I hsol hu_unif_p1 hα_unif t₁ hmem1, hα_unif⟩
  have h1A := hsol.1 p₁ hp1_I iA; dsimp only [u] at h1A; rw [hiA] at h1A; simp only [↓reduceIte] at h1A
  have h1B := hsol.1 p₁ hp1_I iB; dsimp only [u] at h1B; rw [hiB] at h1B; simp only [Bool.false_eq_true, ↓reduceIte] at h1B
  have h2A := hsol.1 p₂ hp2_I iA; dsimp only [u] at h2A; rw [hiA] at h2A; simp only [↓reduceIte] at h2A
  have h2B := hsol.1 p₂ hp2_I iB; dsimp only [u] at h2B; rw [hiB] at h2B; simp only [Bool.false_eq_true, ↓reduceIte] at h2B
  exact two_block_levelQuad_contradiction hκ₁ haA_pos hx12 hx23
    h1A.1 h2A.1 h2A.2 h1B.1 h2B.1 h2B.2 hx1_p1 hx1_p2 hvB2_pos hQ1 hQ2 hQ3 hnot_c0

/-- **Unconditional Arbitrary-`ρ` Global `m = 3` Uncoupling Impossibility on Every 2-Block
Equitable Partition** (arbitrary positive cross-degrees `d_{AB}, d_{BA} > 0`, arbitrary `ρ > 0`,
unrestricted `α_A, α_B ∈ ℝ`, arbitrary finite `t₁ < t₂ < t₃`). Covers `K₂`, every star graph
`S_k`, every complete bipartite graph `K_{p,q}`, and every 2-community stochastic block model
with block-constant initial data and vulnerability. -/
theorem finite_interval_m3_uncoupling_impossible_two_block_equitable [Nonempty V]
    {ρ dAB dBA : ℝ} (hρ : 0 < ρ) (hdAB : 0 < dAB) (hdBA : 0 < dBA)
    (inA : V → Bool) (hA_ne : ∃ i, inA i = true) (hB_ne : ∃ i, inA i = false)
    (hdegAB : ∀ i, inA i = true → ∑ j ∈ Finset.univ.filter (fun j => inA j = false), G.W i j = dAB)
    (hdegBA : ∀ i, inA i = false → ∑ j ∈ Finset.univ.filter (fun j => inA j = true), G.W i j = dBA)
    {αA αB : ℝ} {x₀ x₁ : ℝ → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ (fun i => if inA i then αA else αB)
      (fun t i => if inA i then x₀ t else x₁ t) (Set.Icc t₁ t₃))
    (hnonstat : ∃ i : V, G.fkppRHS ρ (fun j => if inA j then αA else αB)
      (fun j => if inA j then x₀ t₁ else x₁ t₁) i ≠ 0)
    (hnot_unif : ¬ ((∀ i j, (if inA i then x₀ t₁ else x₁ t₁) = (if inA j then x₀ t₁ else x₁ t₁)) ∧
      (∀ i j, (if inA i then αA else αB) = (if inA j then αA else αB)))) :
    ¬ ∃ α' : V → ℝ,
        (∀ i, logit (if inA i then x₀ t₂ else x₁ t₂) - logit (if inA i then x₀ t₁ else x₁ t₁) =
          α' i * (t₂ - t₁)) ∧
        (∀ i, logit (if inA i then x₀ t₃ else x₁ t₃) - logit (if inA i then x₀ t₂ else x₁ t₂) =
          α' i * (t₃ - t₂)) := by
  intro ⟨α', h12, h23⟩
  rcases hA_ne with ⟨iA, hiA⟩
  rcases hB_ne with ⟨iB, hiB⟩
  set aA : ℝ := α' iA
  set aB : ℝ := α' iB
  have hα'_bc : ∀ i, α' i = if inA i then aA else aB := by
    intro i
    have hdt : t₂ - t₁ ≠ 0 := ne_of_gt (sub_pos.mpr ht12)
    cases hi : inA i
    · have h1 := h12 i; have h2 := h12 iB
      rw [hi] at h1; rw [hiB] at h2; simp only [Bool.false_eq_true, ↓reduceIte] at h1 h2 ⊢
      exact mul_right_cancel₀ hdt (h1.symm.trans h2)
    · have h1 := h12 i; have h2 := h12 iA
      rw [hi] at h1; rw [hiA] at h2; simp only [↓reduceIte] at h1 h2 ⊢
      exact mul_right_cancel₀ hdt (h1.symm.trans h2)
  have h12' : ∀ i, logit (if inA i then x₀ t₂ else x₁ t₂) - logit (if inA i then x₀ t₁ else x₁ t₁) =
      (if inA i then aA else aB) * (t₂ - t₁) := fun i => by rw [← hα'_bc i]; exact h12 i
  have h23' : ∀ i, logit (if inA i then x₀ t₃ else x₁ t₃) - logit (if inA i then x₀ t₂ else x₁ t₂) =
      (if inA i then aA else aB) * (t₃ - t₂) := fun i => by rw [← hα'_bc i]; exact h23 i
  have hne0 : aA ≠ 0 ∨ aB ≠ 0 := by
    by_contra h0; push Not at h0
    have heq12 : (fun i => if inA i then x₀ t₁ else x₁ t₁) = (fun i => if inA i then x₀ t₂ else x₁ t₂) := by
      ext i
      have h := h12' i
      have ha0 : (if inA i then aA else aB) = 0 := by split_ifs <;> simp [h0.1, h0.2]
      rw [ha0, zero_mul, sub_eq_zero] at h
      have ht13 : t₁ < t₃ := lt_trans ht12 ht23
      have h1_in := hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt ht13)) i
      have h2_in := hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i
      have := congrArg sigmoid h.symm
      rwa [sigmoid_logit h1_in.1 h1_in.2, sigmoid_logit h2_in.1 h2_in.2] at this
    have hsol12 : G.IsFKPPSolution ρ (fun i => if inA i then αA else αB)
        (fun t i => if inA i then x₀ t else x₁ t) (Set.Icc t₁ t₂) :=
      ⟨fun t ht => hsol.1 t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩,
       fun t ht => hsol.2 t ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩⟩
    have hstat := G.fkpp_no_return ht12 hsol12 heq12
    obtain ⟨i, hi⟩ := hnonstat
    exact hi (hstat.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt ht12)) i)
  have hlogit_ph : ∀ {y : ℝ}, 0 < y → y < 1 → logit (1 - y) = -logit y := by
    intro y hy0 hy1; unfold logit
    rw [show (1 - y) / (1 - (1 - y)) = (y / (1 - y))⁻¹ by
      field_simp [ne_of_gt hy0, ne_of_gt (sub_pos.mpr hy1)]; ring, Real.log_inv]
  have hph_sol : G.IsFKPPSolution ρ (fun i => if inA i then -αA else -αB)
      (fun t i => if inA i then 1 - x₀ t else 1 - x₁ t) (Set.Icc t₁ t₃) := by
    have h := G.particle_hole_isFKPPSolution hsol
    have hα_eq : (fun i => -(if inA i then αA else αB)) = (fun i => if inA i then -αA else -αB) := by
      ext i; split_ifs <;> rfl
    have hu_eq : (fun t i => 1 - (if inA i then x₀ t else x₁ t)) =
        (fun t i => if inA i then 1 - x₀ t else 1 - x₁ t) := by
      ext t i; split_ifs <;> rfl
    rwa [hα_eq, hu_eq] at h
  have hph_not_unif : ¬ ((∀ i j, (if inA i then 1 - x₀ t₁ else 1 - x₁ t₁) = (if inA j then 1 - x₀ t₁ else 1 - x₁ t₁)) ∧
      (∀ i j, (if inA i then -αA else -αB) = (if inA j then -αA else -αB))) := by
    intro ⟨hu, hα⟩
    refine hnot_unif ⟨fun i j => ?_, fun i j => ?_⟩
    · have := hu i j; split_ifs at this ⊢ <;> linarith
    · have := hα i j; split_ifs at this ⊢ <;> linarith
  have hph_12 : ∀ i, logit (if inA i then 1 - x₀ t₂ else 1 - x₁ t₂) - logit (if inA i then 1 - x₀ t₁ else 1 - x₁ t₁) =
      (if inA i then -aA else -aB) * (t₂ - t₁) := by
    intro i
    have h1 := hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i
    have h2 := hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i
    have h := h12' i
    cases hi : inA i <;> simp only [hi, Bool.false_eq_true, ↓reduceIte] at h1 h2 h ⊢
    · rw [hlogit_ph h2.1 h2.2, hlogit_ph h1.1 h1.2]; linarith
    · rw [hlogit_ph h2.1 h2.2, hlogit_ph h1.1 h1.2]; linarith
  have hph_23 : ∀ i, logit (if inA i then 1 - x₀ t₃ else 1 - x₁ t₃) - logit (if inA i then 1 - x₀ t₂ else 1 - x₁ t₂) =
      (if inA i then -aA else -aB) * (t₃ - t₂) := by
    intro i
    have h2 := hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i
    have h3 := hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i
    have h := h23' i
    cases hi : inA i <;> simp only [hi, Bool.false_eq_true, ↓reduceIte] at h2 h3 h ⊢
    · rw [hlogit_ph h3.1 h3.2, hlogit_ph h2.1 h2.2]; linarith
    · rw [hlogit_ph h3.1 h3.2, hlogit_ph h2.1 h2.2]; linarith
  let inB : V → Bool := fun i => !inA i
  have hswap_filter_f : Finset.univ.filter (fun j => inB j = false) =
      Finset.univ.filter (fun j => inA j = true) := by ext j; simp [inB]
  have hswap_filter_t : Finset.univ.filter (fun j => inB j = true) =
      Finset.univ.filter (fun j => inA j = false) := by ext j; simp [inB]
  have hdegBA' : ∀ i, inB i = true → ∑ j ∈ Finset.univ.filter (fun j => inB j = false), G.W i j = dBA := by
    intro i hi; rw [hswap_filter_f]; exact hdegBA i (by simpa [inB] using hi)
  have hdegAB' : ∀ i, inB i = false → ∑ j ∈ Finset.univ.filter (fun j => inB j = true), G.W i j = dAB := by
    intro i hi; rw [hswap_filter_t]; exact hdegAB i (by simpa [inB] using hi)
  have hif_swap : ∀ {cA cB : ℝ} (i : V), (if inA i then cA else cB) = (if inB i then cB else cA) := by
    intro cA cB i; cases hi : inA i <;> simp [inB, hi]
  by_cases hmax_pos : 0 < max aA aB
  · by_cases hle : aB ≤ aA
    · have haA_pos : 0 < aA := by rwa [max_eq_left hle] at hmax_pos
      exact G.two_block_equitable_m3_uncoupling_impossible_dir hρ hdAB hdBA inA ⟨iA, hiA⟩ ⟨iB, hiB⟩
        hdegAB hdegBA ht12 ht23 hsol hnot_unif h12' h23' haA_pos hle
    · push Not at hle
      have haB_pos : 0 < aB := by rwa [max_eq_right (le_of_lt hle)] at hmax_pos
      have hsol_s : G.IsFKPPSolution ρ (fun i => if inB i then αB else αA)
          (fun t i => if inB i then x₁ t else x₀ t) (Set.Icc t₁ t₃) := by
        convert hsol using 1
        · ext i; exact (hif_swap i).symm
        · ext t i; exact (hif_swap i).symm
      exact G.two_block_equitable_m3_uncoupling_impossible_dir hρ hdBA hdAB inB
        ⟨iB, by simp [inB, hiB]⟩ ⟨iA, by simp [inB, hiA]⟩ hdegBA' hdegAB' ht12 ht23 hsol_s
        (by intro ⟨hu, hα⟩; exact hnot_unif ⟨fun i j => by rw [hif_swap i, hif_swap j]; exact hu i j,
            fun i j => by rw [hif_swap i, hif_swap j]; exact hα i j⟩)
        (fun i => by rw [← hif_swap i, ← hif_swap i, ← hif_swap i]; exact h12' i)
        (fun i => by rw [← hif_swap i, ← hif_swap i, ← hif_swap i]; exact h23' i)
        haB_pos (le_of_lt hle)
  · push Not at hmax_pos
    have haA_le0 : aA ≤ 0 := le_trans (le_max_left _ _) hmax_pos
    have haB_le0 : aB ≤ 0 := le_trans (le_max_right _ _) hmax_pos
    have hneg_pos : 0 < max (-aA) (-aB) := by
      rcases hne0 with h | h
      · exact lt_of_lt_of_le (neg_pos.mpr (lt_of_le_of_ne haA_le0 h)) (le_max_left _ _)
      · exact lt_of_lt_of_le (neg_pos.mpr (lt_of_le_of_ne haB_le0 h)) (le_max_right _ _)
    by_cases hle : -aB ≤ -aA
    · have haA_pos : 0 < -aA := by rwa [max_eq_left hle] at hneg_pos
      exact G.two_block_equitable_m3_uncoupling_impossible_dir hρ hdAB hdBA inA ⟨iA, hiA⟩ ⟨iB, hiB⟩
        hdegAB hdegBA ht12 ht23 hph_sol hph_not_unif hph_12 hph_23 haA_pos hle
    · push Not at hle
      have haB_pos : 0 < -aB := by rwa [max_eq_right (le_of_lt hle)] at hneg_pos
      have hsol_s : G.IsFKPPSolution ρ (fun i => if inB i then -αB else -αA)
          (fun t i => if inB i then 1 - x₁ t else 1 - x₀ t) (Set.Icc t₁ t₃) := by
        convert hph_sol using 1
        · ext i; exact (hif_swap i).symm
        · ext t i; exact (hif_swap i).symm
      exact G.two_block_equitable_m3_uncoupling_impossible_dir hρ hdBA hdAB inB
        ⟨iB, by simp [inB, hiB]⟩ ⟨iA, by simp [inB, hiA]⟩ hdegBA' hdegAB' ht12 ht23 hsol_s
        (by intro ⟨hu, hα⟩; exact hph_not_unif ⟨fun i j => by rw [hif_swap i, hif_swap j]; exact hu i j,
            fun i j => by rw [hif_swap i, hif_swap j]; exact hα i j⟩)
        (fun i => by rw [← hif_swap i, ← hif_swap i, ← hif_swap i]; exact hph_12 i)
        (fun i => by rw [← hif_swap i, ← hif_swap i, ← hif_swap i]; exact hph_23 i)
        haB_pos (le_of_lt hle)

/-- Connectivity of `K₂` (`Fin 2`) automatically implies `0 < G.W 0 1`. -/
lemma K2_edge_pos (G : ConnectomeGraph (Fin 2)) : 0 < G.W 0 1 := by
  have hpath := G.connected 0 1
  have hstep : ∀ x y : Fin 2, Relation.ReflTransGen (fun p q => 0 < G.W p q) x y →
      x ≠ y → 0 < G.W 0 1 := by
    intro x y hp
    induction hp with
    | refl => intro h; exact absurd rfl h
    | @tail b c _ hbc ih =>
      intro hxc
      by_cases hxb : x = b
      · subst hxb
        fin_cases x <;> fin_cases c
        · exact absurd rfl hxc
        · exact hbc
        · rw [G.W_symm]; exact hbc
        · exact absurd rfl hxc
      · exact ih hxb
  exact hstep 0 1 hpath (by decide)

/-- **Unconditional Arbitrary-`ρ` Global Finite-Interval `m = 3` Uncoupling Impossibility on `K₂`**:
For **any** connected two-node connectome `K₂`, **any** `ρ > 0`, **unrestricted** `α ∈ ℝ²`, and
**any** finite known scan timestamps `t₁ < t₂ < t₃`, no uncoupled (`ρ' = 0`, arbitrary `α' ∈ ℝ²`)
trajectory can match a non-stationary, non-uniform-homogeneous coupled trajectory at `(t₁, t₂, t₃)`. -/
theorem finite_interval_m3_uncoupling_impossible_K2 (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α : Fin 2 → ℝ} {u : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnonstat : ∃ i : Fin 2, G.fkppRHS ρ α (u t₁) i ≠ 0)
    (hnot_unif : ¬ ((∀ i j : Fin 2, u t₁ i = u t₁ j) ∧ (∀ i j : Fin 2, α i = α j))) :
    ¬ ∃ α' : Fin 2 → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  have hW : 0 < G.W 0 1 := G.K2_edge_pos
  let inA : Fin 2 → Bool := fun i => decide (i = 0)
  have hα_eq : (fun i : Fin 2 => if inA i then α 0 else α 1) = α := by
    ext i; fin_cases i <;> simp [inA]
  have hu_eq : (fun t (i : Fin 2) => if inA i then u t 0 else u t 1) = u := by
    ext t i; fin_cases i <;> simp [inA]
  have hdegAB : ∀ i : Fin 2, inA i = true →
      ∑ j ∈ Finset.univ.filter (fun j : Fin 2 => inA j = false), G.W i j = G.W 0 1 := by
    intro i hi
    have hi0 : i = 0 := by fin_cases i <;> simp [inA] at hi ⊢
    subst hi0
    have hf : Finset.univ.filter (fun j : Fin 2 => inA j = false) = {1} := by decide
    rw [hf, Finset.sum_singleton]
  have hdegBA : ∀ i : Fin 2, inA i = false →
      ∑ j ∈ Finset.univ.filter (fun j : Fin 2 => inA j = true), G.W i j = G.W 0 1 := by
    intro i hi
    have hi1 : i = 1 := by fin_cases i <;> simp [inA] at hi ⊢
    subst hi1
    have hf : Finset.univ.filter (fun j : Fin 2 => inA j = true) = {0} := by decide
    rw [hf, Finset.sum_singleton, G.W_symm]
  have hres := G.finite_interval_m3_uncoupling_impossible_two_block_equitable
    hρ hW hW inA ⟨0, by decide⟩ ⟨1, by decide⟩ hdegAB hdegBA ht12 ht23
    (by rw [hα_eq, hu_eq]; exact hsol)
    (by
      have hu1 : (fun j : Fin 2 => if inA j then u t₁ 0 else u t₁ 1) = u t₁ := congrFun hu_eq t₁
      rw [hα_eq, hu1]; exact hnonstat)
    (by
      have hu1 : (fun j : Fin 2 => if inA j then u t₁ 0 else u t₁ 1) = u t₁ := congrFun hu_eq t₁
      intro ⟨hu, hα⟩
      exact hnot_unif ⟨fun i j => by
          have := hu i j; exact (congrFun hu1 i).symm.trans (this.trans (congrFun hu1 j)),
        fun i j => by
          have := hα i j; exact (congrFun hα_eq i).symm.trans (this.trans (congrFun hα_eq j))⟩)
  intro ⟨α', h12, h23⟩
  apply hres
  refine ⟨α', fun i => ?_, fun i => ?_⟩
  · have h1 := congrFun (congrFun hu_eq t₁) i
    have h2 := congrFun (congrFun hu_eq t₂) i
    rw [h1, h2]; exact h12 i
  · have h2 := congrFun (congrFun hu_eq t₂) i
    have h3 := congrFun (congrFun hu_eq t₃) i
    rw [h2, h3]; exact h23 i

end ConnectomeGraph
end ConnectomeFKPP
end
