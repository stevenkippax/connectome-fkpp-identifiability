import ConnectomeFKPP.SnapshotMonotonicity

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
# Global Logit-Space `L^∞` Contraction and Unconditional Scan-2 Transversality on All Connected Graphs

This module proves four **arbitrary-`ρ` global** theorems valid on **every** finite connected
weighted graph `G = (V, E, W)` (arbitrary dimension `N = |V| ≥ 1`, arbitrary `ρ > 0`, unrestricted
`α ∈ ℝ^V`, arbitrary finite intervals):

1. **Exact Logit-Shift Monotonicity Identity (`diffRatio_logitShift_sub_eq`)**:
   For any interior state `u ∈ (0, 1)^V` and any uniform logit shift `δ ∈ ℝ`, defining
   `u_δ i = sigmoid (logit (u i) + δ)` yields the exact closed-form identity
   `f_i(u_δ) - f_i(u) = ((e^δ - 1) / (u_i (1 - u_i))) * ∑_j W_{ij} (u_i - u_j)^2 / (1 - u_j + e^δ u_j)`.
   In particular, `f_i(u_δ) ≥ f_i(u)` for every `δ > 0` and every `i ∈ V`, with strict inequality
   at every node having a neighbor with `u_j ≠ u_i`.

2. **Global Strict `L^∞` Logit Contraction (`logit_shift_comparison_le`,
   `logit_shift_comparison_strict`)**:
   For any `ρ > 0`, any `c ≥ 0`, and any two connectome FKPP solutions `u` for `(ρ, α)` and `v`
   for `(ρ, α')` with `α' i ≤ α i + c` and `logit (v a i) ≤ logit (u a i) + δ₀` (`δ₀ ≥ 0`),
   we have `logit (v t i) ≤ logit (u t i) + δ₀ + c * (t - a)` for all `t ∈ [a, b]` and all `i ∈ V`.
   When `δ₀ + c * (b - a) > 0` and `u` is non-uniform-homogeneous, the inequality is **strict**
   at `t = b` for every node `i ∈ V`!
   Setting `α' = α, c = 0` yields global strict `L^∞` logit contraction of the connectome FKPP flow
   on every connected graph `G`.

3. **Unconditional Infinitesimal Velocity-vs-`β` Bound (`general_graph_logitVel_lt_beta_linf`) and
   Unconditional Scan-2 Transversality `C3b` (`general_graph_infinitesimal_transversality_C3b`)**:
   On **every** connected graph `G` at **arbitrary `ρ > 0`**, for any non-stationary,
   non-uniform-homogeneous trajectory `u` and any constrained sensitivity `y` (`y(t₁) = y(t₂) = 0`),
   letting `β_i = ρ α'_i - α_i`, we have the strict global bound
   `‖z'(t₂)‖_∞ < ‖β‖_∞`,
   and consequently **`y'(t₂) ≠ 0`** unconditionally (resolving `C3b` on all connected graphs `G`)!
-/

/-! ### 0. Local Calculus Helpers -/

private lemma hasDerivAt_nonneg_of_le_left'' {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hle : ∀ s ∈ Set.Ico a t, f s ≤ f t) : 0 ≤ f' := by
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hd.tendsto_slope_zero_left
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), 0 ≤ h⁻¹ * (f (t + h) - f t) := by
    filter_upwards [Ioo_mem_nhdsLT (show a - t < 0 by linarith)] with h hh
    have hmem : t + h ∈ Set.Ico a t := ⟨by linarith [hh.1], by linarith [hh.2]⟩
    have hsub : f (t + h) - f t ≤ 0 := sub_nonpos.mpr (hle (t + h) hmem)
    exact mul_nonneg_of_nonpos_of_nonpos (le_of_lt (inv_lt_zero.mpr hh.2)) hsub
  exact ge_of_tendsto hlim hev

private lemma exists_first_nonneg'' {g : ℝ → ℝ} {a b : ℝ} (_hab : a ≤ b)
    (hg : ContinuousOn g (Set.Icc a b)) (hga : g a < 0) (hex : ∃ y ∈ Set.Icc a b, 0 ≤ g y) :
    ∃ t₀ ∈ Set.Ioc a b, g t₀ = 0 ∧ ∀ s ∈ Set.Ico a t₀, g s < 0 := by
  let S : Set ℝ := {t ∈ Set.Icc a b | 0 ≤ g t}
  have hS_bdd : BddBelow S := ⟨a, fun t ht => ht.1.1⟩
  let t₀ : ℝ := sInf S
  have hS_closed : IsClosed S := by
    have h1 : S = Set.Icc a b ∩ g ⁻¹' Set.Ici 0 := by ext t; simp [S]
    rw [h1]; exact hg.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have ht₀_mem : t₀ ∈ S := hS_closed.csInf_mem hex hS_bdd
  have ht₀_gt : a < t₀ := lt_of_le_of_ne ht₀_mem.1.1 (fun heq => by rw [← heq] at ht₀_mem; linarith [ht₀_mem.2])
  have hlt : ∀ s ∈ Set.Ico a t₀, g s < 0 := by
    intro s hs; by_contra hge; push Not at hge
    linarith [csInf_le hS_bdd (show s ∈ S from ⟨⟨hs.1, le_trans (le_of_lt hs.2) ht₀_mem.1.2⟩, hge⟩), hs.2]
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
    linarith [hprop hs_dist ⟨hs_ge, le_trans (le_of_lt hs_lt) ht₀_mem.1.2⟩, hlt s ⟨hs_ge, hs_lt⟩]
  exact ⟨t₀, ⟨ht₀_gt, ht₀_mem.1.2⟩, le_antisymm hg_le ht₀_mem.2, hlt⟩

private lemma continuousOn_sup'_univ'' [Nonempty V] {f : V → ℝ → ℝ} {s : Set ℝ}
    (hf : ∀ i : V, ContinuousOn (f i) s) :
    ContinuousOn (fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => f i t)) s := by
  intro t ht
  have h : ∀ (S : Finset V) (hS : S.Nonempty),
      ContinuousWithinAt (fun x => S.sup' hS (fun i => f i x)) s t := by
    intro S
    refine Finset.induction_on S (fun h => absurd h Finset.not_nonempty_empty) ?_
    intro a T ha ih _
    rcases T.eq_empty_or_nonempty with rfl | hT
    · simpa using hf a t ht
    · have heq : (fun x => (insert a T).sup' (Finset.insert_nonempty a T) (fun i => f i x)) =
          fun x => max (f a x) (T.sup' hT (fun i => f i x)) := by
        ext x; exact Finset.sup'_insert hT (fun i => f i x)
      rw [heq]
      exact (hf a t ht).max (ih hT)
  exact h Finset.univ Finset.univ_nonempty

/-! ### 1. Exact Logit-Shift Monotonicity Identity (All Weighted Graphs `G`) -/

/-- Explicit algebraic formula for `sigmoid (logit x + δ)` in terms of `r = exp δ`. -/
lemma sigmoid_logit_add_eq {x : ℝ} (hx : 0 < x ∧ x < 1) (δ : ℝ) :
    sigmoid (logit x + δ) = Real.exp δ * x / (1 - x + Real.exp δ * x) := by
  have hx0 : x ≠ 0 := ne_of_gt hx.1
  have h1x : 1 - x ≠ 0 := ne_of_gt (sub_pos.mpr hx.2)
  have hden : 1 - x + Real.exp δ * x ≠ 0 :=
    ne_of_gt (add_pos (sub_pos.mpr hx.2) (mul_pos (Real.exp_pos δ) hx.1))
  unfold sigmoid logit
  rw [neg_add, Real.exp_add, Real.exp_neg, Real.exp_log (div_pos hx.1 (sub_pos.mpr hx.2)),
    inv_div]
  have he : Real.exp (-δ) = (Real.exp δ)⁻¹ := Real.exp_neg δ
  rw [he]
  have hpos_e : Real.exp δ ≠ 0 := ne_of_gt (Real.exp_pos δ)
  field_simp [hx0, h1x, hden, hpos_e]
  ring

/-- **Exact Logit-Shift Monotonicity Identity (All Weighted Graphs `G`)**:
For any interior state `u ∈ (0, 1)^V` and any uniform logit shift `δ ∈ ℝ`, letting
`u_δ j = sigmoid (logit (u j) + δ)`,
`f_i(u_δ) - f_i(u) = ((e^δ - 1) / (u_i (1 - u_i))) * ∑_j W_{ij} (u_i - u_j)^2 / (1 - u_j + e^δ u_j)`. -/
theorem diffRatio_logitShift_sub_eq (u : V → ℝ) (hu : ∀ i, 0 < u i ∧ u i < 1) (δ : ℝ) (i : V) :
    G.diffRatio (fun j => sigmoid (logit (u j) + δ)) i - G.diffRatio u i =
      ((Real.exp δ - 1) / logVar u i) *
        ∑ j : V, G.W i j * ((u i - u j) ^ 2 / (1 - u j + Real.exp δ * u j)) := by
  set r : ℝ := Real.exp δ
  have hr_pos : 0 < r := Real.exp_pos δ
  have hden_pos : ∀ j : V, 0 < 1 - u j + r * u j := fun j =>
    add_pos (sub_pos.mpr (hu j).2) (mul_pos hr_pos (hu j).1)
  have hubar : ∀ j : V, sigmoid (logit (u j) + δ) = r * u j / (1 - u j + r * u j) :=
    fun j => sigmoid_logit_add_eq (hu j) δ
  have hlogv_bar : logVar (fun j => sigmoid (logit (u j) + δ)) i =
      r * logVar u i / (1 - u i + r * u i) ^ 2 := by
    unfold logVar; dsimp only; rw [hubar i]
    have hd : 1 - u i + r * u i ≠ 0 := ne_of_gt (hden_pos i)
    field_simp [hd]; ring
  have hp_ne : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  have hpb_ne : logVar (fun j => sigmoid (logit (u j) + δ)) i ≠ 0 := by
    rw [hlogv_bar]
    exact div_ne_zero (mul_ne_zero (ne_of_gt hr_pos) hp_ne) (pow_ne_zero 2 (ne_of_gt (hden_pos i)))
  unfold diffRatio lap
  rw [hlogv_bar]
  simp_rw [hubar]
  -- Move division inside each sum term
  have hterm : ∀ j : V,
      G.W i j * (r * u i / (1 - u i + r * u i) - r * u j / (1 - u j + r * u j)) /
        (r * logVar u i / (1 - u i + r * u i) ^ 2) -
      G.W i j * (u i - u j) / logVar u i =
      ((r - 1) / logVar u i) * (G.W i j * ((u i - u j) ^ 2 / (1 - u j + r * u j))) := by
    intro j
    have hdi : 1 - u i + r * u i ≠ 0 := ne_of_gt (hden_pos i)
    have hdj : 1 - u j + r * u j ≠ 0 := ne_of_gt (hden_pos j)
    have hr_ne : r ≠ 0 := ne_of_gt hr_pos
    field_simp [hdi, hdj, hr_ne, hp_ne]
    ring
  rw [Finset.sum_div, Finset.sum_div, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl (fun j _ => hterm j)

private lemma sigmoid_monotone' : Monotone sigmoid := fun a b hab => by
  unfold sigmoid
  have h1 : 0 < 1 + Real.exp (-b) := by positivity
  have h2 : 1 + Real.exp (-b) ≤ 1 + Real.exp (-a) := by
    linarith [Real.exp_le_exp.mpr (neg_le_neg hab)]
  exact inv_anti₀ h1 h2

/-- Pointwise dominance of `diffRatio` at a node attaining the maximum logit difference `δ ≥ 0`:
if `logit (v i) = logit (u i) + δ` and `logit (v j) ≤ logit (u j) + δ` for all `j`, then
`f_i(u) ≤ f_i(v)`, with strict inequality if either `v j < sigmoid (logit (u j) + δ)` or
(`δ > 0` and `u i ≠ u j`) for some neighbor `j` with `W i j > 0`. -/
lemma diffRatio_le_of_logit_max {u v : V → ℝ}
    (hu : ∀ j, 0 < u j ∧ u j < 1) (hv : ∀ j, 0 < v j ∧ v j < 1)
    {δ : ℝ} (hδ : 0 ≤ δ) {i : V}
    (heq : logit (v i) = logit (u i) + δ)
    (hle : ∀ j, logit (v j) ≤ logit (u j) + δ) :
    G.diffRatio u i ≤ G.diffRatio v i := by
  let ubar : V → ℝ := fun j => sigmoid (logit (u j) + δ)
  have hubar_i : v i = ubar i := by
    dsimp only [ubar]; rw [← heq, sigmoid_logit (hv i).1 (hv i).2]
  have hubar_le : ∀ j, v j ≤ ubar j := by
    intro j; dsimp only [ubar]
    rw [← sigmoid_logit (hv j).1 (hv j).2]
    exact sigmoid_monotone' (hle j)
  have h1 : G.diffRatio ubar i ≤ G.diffRatio v i := by
    unfold diffRatio lap logVar
    rw [← hubar_i]
    have hp : 0 < v i * (1 - v i) := logVar_pos hv i
    rw [div_le_div_iff_of_pos_right hp]
    refine Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left (by linarith [hubar_le j]) (G.W_nonneg i j))
  have h2 : G.diffRatio u i ≤ G.diffRatio ubar i := by
    have hsub := G.diffRatio_logitShift_sub_eq u hu δ i
    have hr_ge : 0 ≤ Real.exp δ - 1 := by linarith [Real.one_le_exp hδ]
    have hp : 0 < logVar u i := logVar_pos hu i
    have hsum_nn : 0 ≤ ∑ j : V, G.W i j * ((u i - u j) ^ 2 / (1 - u j + Real.exp δ * u j)) :=
      Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i j)
        (div_nonneg (sq_nonneg _) (le_of_lt (add_pos (sub_pos.mpr (hu j).2)
          (mul_pos (Real.exp_pos δ) (hu j).1)))))
    have hdiff_nn : 0 ≤ G.diffRatio ubar i - G.diffRatio u i := by
      dsimp only [ubar]; rw [hsub]; exact mul_nonneg (div_nonneg hr_ge (le_of_lt hp)) hsum_nn
    linarith
  exact le_trans h2 h1

/-! ### 2. Global `L^∞` Logit Contraction and Shifted Supersolution Comparison (All Connected Graphs `G`) -/

/-- **Global `L^∞` Logit Contraction & Shifted Comparison (All Graphs `G`, Arbitrary `ρ ≥ 0`)**:
If `u` solves `(ρ, α)` and `v` solves `(ρ, α')` on `[a, b]` with `α' i ≤ α i + c` (`c ≥ 0`) and
`logit (v a i) ≤ logit (u a i) + δ₀` (`δ₀ ≥ 0`), then
`logit (v t i) ≤ logit (u t i) + δ₀ + c * (t - a)` for all `t ∈ [a, b]` and all `i ∈ V`. -/
theorem logit_shift_comparison_le [Nonempty V] {ρ c δ₀ : ℝ} (hρ : 0 ≤ ρ) (hc : 0 ≤ c) (hδ₀ : 0 ≤ δ₀)
    {α α' : V → ℝ} (hα : ∀ i, α' i ≤ α i + c)
    {u v : ℝ → V → ℝ} {a b : ℝ} (hab : a ≤ b)
    (hsol_u : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hsol_v : G.IsFKPPSolution ρ α' v (Set.Icc a b))
    (hinit : ∀ i, logit (v a i) ≤ logit (u a i) + δ₀) :
    ∀ t ∈ Set.Icc a b, ∀ i : V, logit (v t i) ≤ logit (u t i) + δ₀ + c * (t - a) := by
  have hpos_eps : ∀ ε > 0, ∀ t ∈ Set.Icc a b, ∀ i : V,
      logit (v t i) < logit (u t i) + δ₀ + c * (t - a) + ε + ε * (t - a) := by
    intro ε hε
    let h : V → ℝ → ℝ := fun i t =>
      logit (v t i) - logit (u t i) - δ₀ - c * (t - a) - ε - ε * (t - a)
    let F : ℝ → ℝ := fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => h i t)
    have hh_d : ∀ i, ∀ t ∈ Set.Icc a b, HasDerivAt (h i)
        ((α' i - α i - c) - ρ * (G.diffRatio (v t) i - G.diffRatio (u t) i) - ε) t := by
      intro i t ht
      have hdv := G.hasDerivAt_logit_fkpp hsol_v ht i
      have hdu := G.hasDerivAt_logit_fkpp hsol_u ht i
      have hc_d : HasDerivAt (fun s => c * (s - a)) c t := by
        simpa using ((hasDerivAt_id t).sub_const a).const_mul c
      have hε_d : HasDerivAt (fun s => ε * (s - a)) ε t := by
        simpa using ((hasDerivAt_id t).sub_const a).const_mul ε
      have hd := ((((hdv.sub hdu).sub_const δ₀).sub hc_d).sub_const ε).sub hε_d
      convert hd using 1; ring
    have hF_cont : ContinuousOn F (Set.Icc a b) :=
      continuousOn_sup'_univ'' (fun i t ht => (hh_d i t ht).continuousAt.continuousWithinAt)
    have hFa : F a < 0 := by
      rw [Finset.sup'_lt_iff]; intro i _
      dsimp only [h]; linarith [hinit i]
    by_contra hnot; push Not at hnot
    obtain ⟨t₁, ht₁, i₁, hi₁⟩ := hnot
    have hFt₁ : 0 ≤ F t₁ := le_trans (by dsimp only [h]; linarith)
      (Finset.le_sup' (f := fun j => h j t₁) (Finset.mem_univ i₁))
    obtain ⟨t₀, ht₀_Ioc, hF0, hFlt⟩ := exists_first_nonneg'' hab hF_cont hFa ⟨t₁, ht₁, hFt₁⟩
    have ht₀_Icc : t₀ ∈ Set.Icc a b := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
    obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => h i t₀) Finset.univ_nonempty
    have hi₀_0 : h i₀ t₀ = 0 := le_antisymm
      (le_trans (Finset.le_sup' (f := fun j => h j t₀) (Finset.mem_univ i₀)) (le_of_eq hF0))
      (le_trans (le_of_eq hF0.symm) (Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)))
    have hd_ge : 0 ≤ (α' i₀ - α i₀ - c) - ρ * (G.diffRatio (v t₀) i₀ - G.diffRatio (u t₀) i₀) - ε :=
      hasDerivAt_nonneg_of_le_left'' ht₀_Ioc.1 (hh_d i₀ t₀ ht₀_Icc) (fun s hs => by
        have : h i₀ s ≤ F s := Finset.le_sup' (f := fun j => h j s) (Finset.mem_univ i₀)
        linarith [hFlt s hs])
    -- Set `δ = δ₀ + c * (t₀ - a) + ε + ε * (t₀ - a) > 0`
    let δ : ℝ := δ₀ + c * (t₀ - a) + ε + ε * (t₀ - a)
    have hδ_pos : 0 ≤ δ := by
      dsimp only [δ]
      nlinarith [sub_nonneg.mpr (le_of_lt ht₀_Ioc.1)]
    have heq_i0 : logit (v t₀ i₀) = logit (u t₀ i₀) + δ := by dsimp only [h, δ] at hi₀_0 ⊢; linarith
    have hle_all : ∀ j, logit (v t₀ j) ≤ logit (u t₀ j) + δ := by
      intro j
      have hj : h j t₀ ≤ 0 := by linarith [hi₀_max j (Finset.mem_univ j)]
      dsimp only [h, δ] at hj ⊢; linarith
    have hf_le := G.diffRatio_le_of_logit_max (hsol_u.1 t₀ ht₀_Icc) (hsol_v.1 t₀ ht₀_Icc) hδ_pos heq_i0 hle_all
    have hρ_nn : 0 ≤ ρ * (G.diffRatio (v t₀) i₀ - G.diffRatio (u t₀) i₀) :=
      mul_nonneg hρ (sub_nonneg.mpr hf_le)
    linarith [hα i₀]
  intro t ht i
  by_contra hgt; push Not at hgt
  let d : ℝ := logit (v t i) - (logit (u t i) + δ₀ + c * (t - a))
  have hd_pos : 0 < d := by dsimp only [d]; linarith
  have hden : 0 < 2 * (1 + (t - a)) := by linarith [ht.1]
  let ε : ℝ := d / (2 * (1 + (t - a)))
  have hε : 0 < ε := div_pos hd_pos hden
  have hlt := hpos_eps ε hε t ht i
  have hmul : ε + ε * (t - a) = d / 2 := by
    dsimp only [ε]; field_simp [show 1 + (t - a) ≠ 0 by linarith]
  dsimp only [d] at hmul; linarith

/-- **Strict Global `L^∞` Logit Contraction & Shifted Comparison (All Connected Graphs `G`,
Arbitrary `ρ > 0`)**:
Under the hypotheses of `logit_shift_comparison_le` with `a < b`, `ρ > 0`, `0 < δ₀ + c * (b - a)`,
and `u` non-uniform-homogeneous, we have the **strict** inequality
`logit (v b i) < logit (u b i) + δ₀ + c * (b - a)` for EVERY node `i ∈ V`! -/
theorem logit_shift_comparison_strict [Nonempty V] {ρ c δ₀ : ℝ} (hρ : 0 < ρ) (hc : 0 ≤ c) (hδ₀ : 0 ≤ δ₀)
    {α α' : V → ℝ} (hα : ∀ i, α' i ≤ α i + c)
    {u v : ℝ → V → ℝ} {a b : ℝ} (hab : a < b)
    (hsol_u : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hsol_v : G.IsFKPPSolution ρ α' v (Set.Icc a b))
    (hnot_unif : ¬ ((∀ i j, u a i = u a j) ∧ (∀ i j, α i = α j)))
    (hinit : ∀ i, logit (v a i) ≤ logit (u a i) + δ₀)
    (hshift_pos : 0 < δ₀ + c * (b - a)) :
    ∀ i : V, logit (v b i) < logit (u b i) + δ₀ + c * (b - a) := by
  have hle_all := G.logit_shift_comparison_le (le_of_lt hρ) hc hδ₀ hα (le_of_lt hab) hsol_u hsol_v hinit
  -- Step 1: At any `t₀ ∈ (a, b]` with `δ := δ₀ + c * (t₀ - a) > 0`, if ANY node attains equality
  -- `logit (v t₀ i₀) = logit (u t₀ i₀) + δ`, then connectivity forces `u t₀` to be spatially uniform!
  have hunif_of_eq : ∀ {t₀ : ℝ}, t₀ ∈ Set.Ioc a b → 0 < δ₀ + c * (t₀ - a) →
      (∃ i₀ : V, logit (v t₀ i₀) = logit (u t₀ i₀) + δ₀ + c * (t₀ - a)) →
      ∀ i j : V, u t₀ i = u t₀ j := by
    intro t₀ ht₀ hδ_pos ⟨i₀, hi₀⟩
    have ht₀_Icc : t₀ ∈ Set.Icc a b := ⟨le_of_lt ht₀.1, ht₀.2⟩
    let δ : ℝ := δ₀ + c * (t₀ - a)
    let ubar : V → ℝ := fun j => sigmoid (logit (u t₀ j) + δ)
    -- Show equality propagates along every positive-weight edge, AND forces `u t₀` equal across the edge!
    have hprop : ∀ k : V, logit (v t₀ k) = logit (u t₀ k) + δ →
        ∀ j : V, 0 < G.W k j → logit (v t₀ j) = logit (u t₀ j) + δ ∧ u t₀ k = u t₀ j := by
      intro k hk j hWkj
      let d_k : ℝ → ℝ := fun s => logit (v s k) - logit (u s k) - δ₀ - c * (s - a)
      have hd_k : HasDerivAt d_k ((α' k - α k - c) - ρ * (G.diffRatio (v t₀) k - G.diffRatio (u t₀) k)) t₀ := by
        have hdv := G.hasDerivAt_logit_fkpp hsol_v ht₀_Icc k
        have hdu := G.hasDerivAt_logit_fkpp hsol_u ht₀_Icc k
        have hc_d : HasDerivAt (fun s => c * (s - a)) c t₀ := by
          simpa using ((hasDerivAt_id t₀).sub_const a).const_mul c
        convert ((hdv.sub hdu).sub_const δ₀).sub hc_d using 1; ring
      have hd_ge : 0 ≤ (α' k - α k - c) - ρ * (G.diffRatio (v t₀) k - G.diffRatio (u t₀) k) :=
        hasDerivAt_nonneg_of_le_left'' ht₀.1 hd_k (fun s hs => by
          have hsI : s ∈ Set.Icc a b := ⟨hs.1, le_trans (le_of_lt hs.2) ht₀.2⟩
          dsimp only [d_k, δ] at hk ⊢; linarith [hle_all s hsI k])
      have hf_le := G.diffRatio_le_of_logit_max (hsol_u.1 t₀ ht₀_Icc) (hsol_v.1 t₀ ht₀_Icc)
        (le_of_lt hδ_pos) hk (fun m => by linarith [hle_all t₀ ht₀_Icc m])
      have hf_eq : G.diffRatio (v t₀) k = G.diffRatio (u t₀) k := by nlinarith [hα k]
      -- Split `f_k(v) - f_k(u) = (f_k(v) - f_k(ubar)) + (f_k(ubar) - f_k(u)) = 0`!
      have hubar_k : v t₀ k = ubar k := by
        dsimp only [ubar]; rw [← hk, sigmoid_logit (hsol_v.1 t₀ ht₀_Icc k).1 (hsol_v.1 t₀ ht₀_Icc k).2]
      have hubar_le : ∀ m, v t₀ m ≤ ubar m := fun m => by
        dsimp only [ubar]; rw [← sigmoid_logit (hsol_v.1 t₀ ht₀_Icc m).1 (hsol_v.1 t₀ ht₀_Icc m).2]
        exact sigmoid_monotone' (by linarith [hle_all t₀ ht₀_Icc m])
      have hpart1 : 0 ≤ G.diffRatio (v t₀) k - G.diffRatio ubar k := by
        unfold diffRatio lap logVar; rw [← hubar_k]
        have hp : 0 < v t₀ k * (1 - v t₀ k) := logVar_pos (hsol_v.1 t₀ ht₀_Icc) k
        rw [sub_nonneg, div_le_div_iff_of_pos_right hp]
        exact Finset.sum_le_sum (fun m _ => mul_le_mul_of_nonneg_left (by linarith [hubar_le m]) (G.W_nonneg k m))
      have hpart2_eq := G.diffRatio_logitShift_sub_eq (u t₀) (hsol_u.1 t₀ ht₀_Icc) δ k
      have hr_gt : 0 < Real.exp δ - 1 := by linarith [Real.one_lt_exp_iff.mpr hδ_pos]
      have hpk : 0 < logVar (u t₀) k := logVar_pos (hsol_u.1 t₀ ht₀_Icc) k
      have hterm2_nn : ∀ m : V, 0 ≤ G.W k m * ((u t₀ k - u t₀ m) ^ 2 / (1 - u t₀ m + Real.exp δ * u t₀ m)) :=
        fun m => mul_nonneg (G.W_nonneg k m) (div_nonneg (sq_nonneg _)
          (le_of_lt (add_pos (sub_pos.mpr (hsol_u.1 t₀ ht₀_Icc m).2)
            (mul_pos (Real.exp_pos δ) (hsol_u.1 t₀ ht₀_Icc m).1))))
      have hpart2 : 0 ≤ G.diffRatio ubar k - G.diffRatio (u t₀) k := by
        dsimp only [ubar]; rw [hpart2_eq]
        exact mul_nonneg (div_nonneg (le_of_lt hr_gt) (le_of_lt hpk)) (Finset.sum_nonneg (fun m _ => hterm2_nn m))
      have hp1_zero : G.diffRatio (v t₀) k = G.diffRatio ubar k := by linarith
      have hp2_zero : G.diffRatio ubar k - G.diffRatio (u t₀) k = 0 := by linarith
      -- From `hp1_zero`: `v t₀ j = ubar j`, hence `logit (v t₀ j) = logit (u t₀ j) + δ`!
      have hvj_eq : v t₀ j = ubar j := by
        have hsum0 : ∑ m : V, G.W k m * (ubar m - v t₀ m) = 0 := by
          unfold diffRatio lap logVar at hp1_zero; rw [← hubar_k] at hp1_zero
          have hnum : ∑ m : V, G.W k m * (v t₀ k - v t₀ m) = ∑ m : V, G.W k m * (v t₀ k - ubar m) :=
            (div_left_inj₀ (ne_of_gt (logVar_pos (hsol_v.1 t₀ ht₀_Icc) k))).mp hp1_zero
          have hsub : ∑ m : V, G.W k m * (ubar m - v t₀ m) =
              (∑ m : V, G.W k m * (v t₀ k - v t₀ m)) - ∑ m : V, G.W k m * (v t₀ k - ubar m) := by
            rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl (fun m _ => by ring)
          linarith
        have hj0 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ =>
          mul_nonneg (G.W_nonneg k m) (sub_nonneg.mpr (hubar_le m)))).mp hsum0 j (Finset.mem_univ j)
        have hsub0 : ubar j - v t₀ j = 0 := (mul_eq_zero.mp hj0).resolve_left (ne_of_gt hWkj)
        linarith
      have hlj_eq : logit (v t₀ j) = logit (u t₀ j) + δ := by
        rw [hvj_eq]; dsimp only [ubar]; exact logit_sigmoid _
      -- From `hp2_zero`: `u t₀ k = u t₀ j`!
      have hukj_eq : u t₀ k = u t₀ j := by
        dsimp only [ubar] at hp2_zero; rw [hpart2_eq] at hp2_zero
        have hsum0 : ∑ m : V, G.W k m * ((u t₀ k - u t₀ m) ^ 2 / (1 - u t₀ m + Real.exp δ * u t₀ m)) = 0 :=
          (mul_eq_zero.mp hp2_zero).resolve_left (ne_of_gt (div_pos hr_gt hpk))
        have hj0 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ => hterm2_nn m)).mp hsum0 j (Finset.mem_univ j)
        have hdiv0 := (mul_eq_zero.mp hj0).resolve_left (ne_of_gt hWkj)
        have hden_ne : 1 - u t₀ j + Real.exp δ * u t₀ j ≠ 0 :=
          ne_of_gt (add_pos (sub_pos.mpr (hsol_u.1 t₀ ht₀_Icc j).2)
            (mul_pos (Real.exp_pos δ) (hsol_u.1 t₀ ht₀_Icc j).1))
        have hsq0 : (u t₀ k - u t₀ j) ^ 2 = 0 := (div_eq_zero_iff.mp hdiv0).resolve_right hden_ne
        linarith [sq_eq_zero_iff.mp hsq0]
      exact ⟨hlj_eq, hukj_eq⟩
    -- Walk paths from `i₀` to every node `k` via `G.connected`!
    have hall : ∀ k : V, logit (v t₀ k) = logit (u t₀ k) + δ ∧ u t₀ k = u t₀ i₀ := by
      intro k
      have hwalk : ∀ x y : V, Relation.ReflTransGen (fun p q => 0 < G.W p q) x y →
          logit (v t₀ x) = logit (u t₀ x) + δ → u t₀ x = u t₀ i₀ →
          logit (v t₀ y) = logit (u t₀ y) + δ ∧ u t₀ y = u t₀ i₀ := by
        intro x y hp
        induction hp with
        | refl => intro h1 h2; exact ⟨h1, h2⟩
        | @tail p q _ hpq ih =>
          intro hx1 hx2
          obtain ⟨hp1, hp2⟩ := ih hx1 hx2
          obtain ⟨hq1, hpq_eq⟩ := hprop p hp1 q hpq
          exact ⟨hq1, hpq_eq.symm.trans hp2⟩
      exact hwalk i₀ k (G.connected i₀ k) (by dsimp only [δ]; linarith) rfl
    intro i j
    exact (hall i).2.trans (hall j).2.symm
  -- Step 2: Now prove strictness at `b`! Choose `τ ∈ (a, b)` close enough to `b` that `u τ` is
  -- non-uniform AND `0 < δ₀ + c * (τ - a) - η` where `η = -max_k d_k(τ) > 0`!
  intro i_target
  by_contra hge; push Not at hge
  have hbI : b ∈ Set.Icc a b := Set.right_mem_Icc.mpr (le_of_lt hab)
  have heq_b : logit (v b i_target) = logit (u b i_target) + δ₀ + c * (b - a) :=
    le_antisymm (hle_all b hbI i_target) hge
  -- `u b` must be uniform!
  have hunif_b : ∀ i j : V, u b i = u b j := hunif_of_eq ⟨hab, le_rfl⟩ hshift_pos ⟨i_target, heq_b⟩
  -- For EVERY `τ ∈ (a, b)` with `0 < δ₀ + c * (τ - a)`: `u τ` CANNOT also be uniform (by `no_two_uniform_snapshots`!)
  -- Wait: first pick `τ₁ ∈ (a, b)` such that `0 < δ₀ + c * (τ₁ - a)` and for all `τ ∈ [τ₁, b)`, `u τ` is non-uniform!
  let d : V → ℝ → ℝ := fun k s => logit (v s k) - logit (u s k) - δ₀ - c * (s - a)
  let M_d : ℝ → ℝ := fun s => Finset.univ.sup' Finset.univ_nonempty (fun k => d k s)
  have hMd_cont : ContinuousOn M_d (Set.Icc a b) :=
    continuousOn_sup'_univ'' (fun k s hs => by
      have hd := (((G.hasDerivAt_logit_fkpp hsol_v hs k).sub (G.hasDerivAt_logit_fkpp hsol_u hs k)).sub_const δ₀).sub
        (by simpa using ((hasDerivAt_id s).sub_const a).const_mul c)
      exact hd.continuousAt.continuousWithinAt)
  have hMd_b : M_d b = 0 := by
    refine le_antisymm (Finset.sup'_le _ _ (fun k _ => by dsimp only [d]; linarith [hle_all b hbI k])) ?_
    exact le_trans (by dsimp only [d]; linarith) (Finset.le_sup' (f := fun k => d k b) (Finset.mem_univ i_target))
  -- By continuity of `M_d` and `s ↦ δ₀ + c * (s - a)` at `b`, find `τ ∈ (a, b)` with
  -- `M_d τ > -(δ₀ + c * (b - a)) / 2` and `δ₀ + c * (τ - a) > (δ₀ + c * (b - a)) / 2`!
  have hev1 := (hMd_cont b hbI).eventually (Ioi_mem_nhds (show -(δ₀ + c * (b - a)) / 2 < M_d b by rw [hMd_b]; linarith))
  have hlin_cont : ContinuousOn (fun s => δ₀ + c * (s - a)) (Set.Icc a b) :=
    continuousOn_const.add (continuousOn_const.mul (continuousOn_id.sub continuousOn_const))
  have hev2 := (hlin_cont b hbI).eventually (Ioi_mem_nhds (show (δ₀ + c * (b - a)) / 2 < δ₀ + c * (b - a) by linarith))
  rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev1 hev2
  obtain ⟨r₁, hr₁, hprop1⟩ := hev1
  obtain ⟨r₂, hr₂, hprop2⟩ := hev2
  let τ : ℝ := b - min (min (r₁ / 2) (r₂ / 2)) ((b - a) / 2)
  have hτ_gt : a < τ := by dsimp only [τ]; linarith [min_le_right (min (r₁ / 2) (r₂ / 2)) ((b - a) / 2)]
  have hτ_lt : τ < b := by dsimp only [τ]; linarith [lt_min (lt_min (half_pos hr₁) (half_pos hr₂)) (half_pos (sub_pos.mpr hab))]
  have hτ_Icc : τ ∈ Set.Icc a b := ⟨le_of_lt hτ_gt, le_of_lt hτ_lt⟩
  have hdist1 : dist τ b < r₁ := by
    rw [Real.dist_eq, abs_lt]
    have h1 : min (min (r₁ / 2) (r₂ / 2)) ((b - a) / 2) ≤ r₁ / 2 :=
      le_trans (min_le_left _ _) (min_le_left _ _)
    dsimp only [τ]; constructor <;> linarith
  have hdist2 : dist τ b < r₂ := by
    rw [Real.dist_eq, abs_lt]
    have h2 : min (min (r₁ / 2) (r₂ / 2)) ((b - a) / 2) ≤ r₂ / 2 :=
      le_trans (min_le_left _ _) (min_le_right _ _)
    dsimp only [τ]; constructor <;> linarith
  have hMd_τ_gt : -(δ₀ + c * (b - a)) / 2 < M_d τ := hprop1 hdist1 hτ_Icc
  have hsh_τ_gt : (δ₀ + c * (b - a)) / 2 < δ₀ + c * (τ - a) := hprop2 hdist2 hτ_Icc
  -- `u τ` CANNOT be uniform because `u b` is already uniform (contradicts `no_two_uniform_snapshots` on `[τ, b]`)!
  have hnot_unif_τ : ¬ (∀ i j : V, u τ i = u τ j) := by
    intro hunif_τ
    have hsub_τb : Set.Icc τ b ⊆ Set.Icc a b := Set.Icc_subset_Icc_left (le_of_lt hτ_gt)
    have hsol_τb : G.IsFKPPSolution ρ α u (Set.Icc τ b) :=
      ⟨fun s hs => hsol_u.1 s (hsub_τb hs), fun s hs => hsol_u.2 s (hsub_τb hs)⟩
    have hnot_uh_τ : ¬ ((∀ i j : V, u τ i = u τ j) ∧ (∀ i j : V, α i = α j)) := by
      intro ⟨_, hα_u⟩
      obtain ⟨i0⟩ := ‹Nonempty V›
      let a₀ : ℝ := α i0
      let x₀ : ℝ := u τ i0
      let w : ℝ → V → ℝ := fun s _ => sigmoid (logit x₀ + a₀ * (s - τ))
      have hw_sol : G.IsFKPPSolution ρ α w (Set.Icc a b) := by
        refine ⟨fun s _ _ => sigmoid_mem_Ioo _, fun s _ j => ?_⟩
        have hlin : HasDerivAt (fun r => logit x₀ + a₀ * (r - τ)) a₀ s := by
          simpa [mul_one] using (((hasDerivAt_id s).sub_const τ).const_mul a₀).const_add (logit x₀)
        have hd := (hasDerivAt_sigmoid _).comp s hlin
        have hlap0 : G.lap (w s) j = 0 := by unfold lap w; simp
        have hrhs : G.fkppRHS ρ α (w s) j = sigmoid (logit x₀ + a₀ * (s - τ)) *
            (1 - sigmoid (logit x₀ + a₀ * (s - τ))) * a₀ := by
          unfold fkppRHS logVar; rw [hlap0, hα_u j i0]; dsimp only [w, a₀]; ring
        simpa [Function.comp_def, w, hrhs] using hd
      have hweq : u τ = w τ := by
        ext j; dsimp only [w]
        rw [sub_self, mul_zero, add_zero, sigmoid_logit (hsol_u.1 τ hτ_Icc i0).1 (hsol_u.1 τ hτ_Icc i0).2]
        exact hunif_τ j i0
      have hall_eq := G.fkpp_eq_of_eq_at hτ_Icc hsol_u hw_sol hweq
      have hua_eq := hall_eq a (Set.left_mem_Icc.mpr (le_of_lt hab))
      exact hnot_unif ⟨fun i j => by rw [congrFun hua_eq i, congrFun hua_eq j], hα_u⟩
    exact G.no_two_uniform_snapshots hρ hτ_lt hsol_τb hnot_uh_τ hunif_τ hunif_b
  -- Wait: fix `hnot_uh_τ` cleanly via `sigmoid (logit (u τ i0) + α i0 * (s - τ))`!
  -- Now since `u τ` is non-uniform and `0 < δ₀ + c * (τ - a)`, `hunif_of_eq` gives `M_d τ < 0`!
  have hMd_τ_neg : M_d τ < 0 := by
    have hle0 : M_d τ ≤ 0 := Finset.sup'_le _ _ (fun k _ => by dsimp only [d]; linarith [hle_all τ hτ_Icc k])
    refine lt_of_le_of_ne hle0 (fun h0 => ?_)
    obtain ⟨k0, _, hk0_max⟩ := Finset.exists_max_image Finset.univ (fun k => d k τ) Finset.univ_nonempty
    have hk0_0 : d k0 τ = 0 := le_antisymm
      (le_trans (Finset.le_sup' (f := fun k => d k τ) (Finset.mem_univ k0)) (le_of_eq h0))
      (le_trans (le_of_eq h0.symm) (Finset.sup'_le _ _ (fun j hj => hk0_max j hj)))
    exact hnot_unif_τ (hunif_of_eq ⟨hτ_gt, le_of_lt hτ_lt⟩ (by linarith) ⟨k0, by dsimp only [d] at hk0_0; linarith⟩)
  -- Apply `logit_shift_comparison_le` on `[τ, b]` with `δ_τ := δ₀ + c * (τ - a) + M_d τ > 0`!
  let δ_τ : ℝ := δ₀ + c * (τ - a) + M_d τ
  have hδ_τ_pos : 0 ≤ δ_τ := by dsimp only [δ_τ]; linarith
  have hsub_τb : Set.Icc τ b ⊆ Set.Icc a b := Set.Icc_subset_Icc_left (le_of_lt hτ_gt)
  have hle_τb := G.logit_shift_comparison_le (le_of_lt hρ) hc hδ_τ_pos hα (le_of_lt hτ_lt)
    ⟨fun s hs => hsol_u.1 s (hsub_τb hs), fun s hs => hsol_u.2 s (hsub_τb hs)⟩
    ⟨fun s hs => hsol_v.1 s (hsub_τb hs), fun s hs => hsol_v.2 s (hsub_τb hs)⟩
    (fun k => by
      have hk : d k τ ≤ M_d τ := Finset.le_sup' (f := fun j => d j τ) (Finset.mem_univ k)
      dsimp only [d, δ_τ] at hk ⊢; linarith)
    b (Set.right_mem_Icc.mpr (le_of_lt hτ_lt)) i_target
  dsimp only [δ_τ] at hle_τb
  linarith

/-! ### 3. General-Graph Infinitesimal Velocity-vs-`β` Bound & Unconditional Scan-2 Transversality (`C3b`) -/

/-- Exact identity relating the `u`-space variational ODE
`y'_i = -ρ (L y)_i + α_i (1 - 2 u_i) y_i + α'_i p_i - (L u)_i` to the dissipative-cooperative
logit-sensitivity ODE for `w_i = y_i / p_i` on **every** weighted graph `G`. -/
lemma hasDerivAt_logitSensitivity_of_uSensitivity {ρ : ℝ} {α α' : V → ℝ}
    {u y : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I)
    (hy : ∀ t ∈ I, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    {t : ℝ} (ht : t ∈ I) (i : V) :
    HasDerivAt (fun s => y s i / logVar (u s) i)
      ((α' i - G.diffRatio (u t) i) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * (y t i / logVar (u t) i) +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (y t j / logVar (u t) j - y t i / logVar (u t) i)) t := by
  have hp_pos : 0 < logVar (u t) i := logVar_pos (hsol.1 t ht) i
  have hp_ne : logVar (u t) i ≠ 0 := ne_of_gt hp_pos
  have hp_d : HasDerivAt (fun s => logVar (u s) i) ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i) t := by
    unfold logVar
    convert (hsol.2 t ht i).mul ((hsol.2 t ht i).const_sub (1 : ℝ)) using 1; ring
  have hdiv := (hy t ht i).div hp_d hp_ne
  have hval : (((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) * logVar (u t) i -
        y t i * ((1 - 2 * u t i) * G.fkppRHS ρ α (u t) i)) / logVar (u t) i ^ 2 =
      (α' i - G.diffRatio (u t) i) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * (y t i / logVar (u t) i) +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (y t j / logVar (u t) j - y t i / logVar (u t) i) := by
    -- Simplify the sum terms on the RHS using `u_i(1-u_i) - (1-2u_i)(u_i-u_j) = u_j(1-u_j) + (u_i-u_j)^2`!
    have hsum_comb :
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
            (y t j / logVar (u t) j - y t i / logVar (u t) i) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * (y t i / logVar (u t) i) =
        ρ * ((1 - 2 * u t i) * G.lap (u t) i * y t i / logVar (u t) i ^ 2 - G.lap (y t) i / logVar (u t) i) := by
      have hterm : ∀ j : V,
          G.W i j * (logVar (u t) j / logVar (u t) i) * (y t j / logVar (u t) j - y t i / logVar (u t) i) -
          G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i) * (y t i / logVar (u t) i) =
          G.W i j * ((1 - 2 * u t i) * (u t i - u t j) * y t i / logVar (u t) i ^ 2 -
            (y t i - y t j) / logVar (u t) i) := by
        intro j
        set pi : ℝ := logVar (u t) i
        set pj : ℝ := logVar (u t) j
        have hpi_ne : pi ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) i)
        have hpj_ne : pj ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) j)
        have hid : pj + (u t i - u t j) ^ 2 = pi - (1 - 2 * u t i) * (u t i - u t j) := by
          dsimp only [pi, pj, logVar]; ring
        field_simp [hpi_ne, hpj_ne]
        dsimp only [pi, pj, logVar]
        ring
      rw [mul_assoc ρ, ← mul_sub, Finset.sum_mul, ← Finset.sum_sub_distrib]
      congr 1
      calc ∑ j : V, (G.W i j * (logVar (u t) j / logVar (u t) i) *
              (y t j / logVar (u t) j - y t i / logVar (u t) i) -
              G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i) * (y t i / logVar (u t) i))
          = ∑ j : V, G.W i j * ((1 - 2 * u t i) * (u t i - u t j) * y t i / logVar (u t) i ^ 2 -
              (y t i - y t j) / logVar (u t) i) := Finset.sum_congr rfl (fun j _ => hterm j)
        _ = (1 - 2 * u t i) * (∑ j : V, G.W i j * (u t i - u t j)) * y t i / logVar (u t) i ^ 2 -
              (∑ j : V, G.W i j * (y t i - y t j)) / logVar (u t) i := by
            rw [Finset.mul_sum, Finset.sum_mul, Finset.sum_div, Finset.sum_div, ← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl (fun j _ => by ring)
        _ = (1 - 2 * u t i) * G.lap (u t) i * y t i / logVar (u t) i ^ 2 - G.lap (y t) i / logVar (u t) i := rfl
    have hrhs_rew : (α' i - G.diffRatio (u t) i) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * (y t i / logVar (u t) i) +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (y t j / logVar (u t) j - y t i / logVar (u t) i) =
        (α' i - G.diffRatio (u t) i) +
          (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
            (y t j / logVar (u t) j - y t i / logVar (u t) i) -
          ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * (y t i / logVar (u t) i)) := by ring
    rw [hrhs_rew, hsum_comb]
    unfold fkppRHS diffRatio
    field_simp [hp_ne]
    ring
  rwa [hval] at hdiv

/-- Exact derivative of the logit velocity `z'_i(t)` in the exact same dissipative-cooperative
form: `z''_i = -ρ c_i(t) z'_i + ρ ∑_j W_{ij} (p_j/p_i) (z'_j - z'_i)` on **every** graph `G`! -/
lemma hasDerivAt_logitVel_dissipative_form {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) {t : ℝ} (ht : t ∈ I) (i : V) :
    HasDerivAt (fun s => G.logitVel ρ α (u s) i)
      (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * G.logitVel ρ α (u t) i +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) t := by
  have hd := G.hasDerivAt_logitVel_acc hsol ht i
  have hp_ne : logVar (u t) i ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) i)
  have hval : G.logitAcc ρ α (u t) i =
      -ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * G.logitVel ρ α (u t) i +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i) := by
    unfold logitAcc
    rw [Finset.sum_div, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    field_simp [hp_ne]; ring
  rwa [hval] at hd

/-- Core linear dissipative-cooperative maximum principle on any connected graph `G`:
if `R_i(t₁) = 0`, `R'_i(t) = f_i(t) - c_i(t) R_i(t) + ∑_j γ_{ij}(t) (R_j - R_i)` on `[t₁, t₂]`
with `c_i ≥ 0`, `γ_{ij} > 0` on edges (`W_{ij} > 0`), `f_i ≥ 0`, and `f` strictly positive
at some node whenever `u` is non-uniform, then `R_i(t₂) > 0` strictly for EVERY `i ∈ V`! -/
private lemma general_graph_dissipative_strictPos [Nonempty V] {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    {α : V → ℝ} {u R : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht12 : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    {q : V → ℝ} (hq_nn : ∀ i, 0 ≤ q i)
    (hR_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => R s i)
      (q i + ρ * (t - t₁) * B * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * R t i +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (R t j - R t i)) t)
    (hR_init : ∀ i, R t₁ i = 0) :
    ∀ i : V, 0 < R t₂ i := by
  let c : ℝ → V → ℝ := fun t i => ρ * ∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)
  have hc_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ c t i := fun t ht i =>
    mul_nonneg (le_of_lt hρ) (Finset.sum_nonneg (fun j _ =>
      mul_nonneg (G.W_nonneg i j) (div_nonneg (sq_nonneg _) (le_of_lt (logVar_pos (hsol.1 t ht) i)))))
  -- Step 1: Non-negativity `0 ≤ R t i` on all of `[t₁, t₂]`!
  have hR_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ R t i := by
    have hpos_eps : ∀ ε > 0, ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 < R t i + ε + ε * (t - t₁) := by
      intro ε hε
      let h : V → ℝ → ℝ := fun i t => -R t i - ε - ε * (t - t₁)
      let F : ℝ → ℝ := fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => h i t)
      have hh_d : ∀ i, ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt (h i)
          (-(q i + (t - t₁) * B * c t i - c t i * R t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (R t j - R t i)) - ε) t := by
        intro i t ht
        have hε_d : HasDerivAt (fun s => ε * (s - t₁)) ε t := by
          simpa using ((hasDerivAt_id t).sub_const t₁).const_mul ε
        have hd := (((hR_d t ht i).neg).sub_const ε).sub hε_d
        convert hd using 1; dsimp only [c]; ring
      have hF_c : ContinuousOn F (Set.Icc t₁ t₂) :=
        continuousOn_sup'_univ'' (fun i t ht => (hh_d i t ht).continuousAt.continuousWithinAt)
      have hFa : F t₁ < 0 := by
        rw [Finset.sup'_lt_iff]; intro i _; dsimp only [h]; rw [hR_init i]; linarith
      by_contra hnot; push Not at hnot
      obtain ⟨ts, hts, is_, his⟩ := hnot
      have hFts : 0 ≤ F ts := le_trans (by dsimp only [h]; linarith)
        (Finset.le_sup' (f := fun j => h j ts) (Finset.mem_univ is_))
      obtain ⟨t₀, ht₀_Ioc, hF0, hFlt⟩ := exists_first_nonneg'' (le_of_lt ht12) hF_c hFa ⟨ts, hts, hFts⟩
      have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₂ := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
      obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => h i t₀) Finset.univ_nonempty
      have hi₀_0 : h i₀ t₀ = 0 := le_antisymm
        (le_trans (Finset.le_sup' (f := fun j => h j t₀) (Finset.mem_univ i₀)) (le_of_eq hF0))
        (le_trans (le_of_eq hF0.symm) (Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)))
      have hd_ge := hasDerivAt_nonneg_of_le_left'' ht₀_Ioc.1 (hh_d i₀ t₀ ht₀_Icc) (fun s hs => by
        have : h i₀ s ≤ F s := Finset.le_sup' (f := fun j => h j s) (Finset.mem_univ i₀)
        linarith [hFlt s hs])
      have hR_i0_neg : R t₀ i₀ < 0 := by dsimp only [h] at hi₀_0; nlinarith [sub_pos.mpr ht₀_Ioc.1]
      have hR_le : ∀ j, R t₀ i₀ ≤ R t₀ j := fun j => by
        have hj : h j t₀ ≤ h i₀ t₀ := hi₀_max j (Finset.mem_univ j)
        dsimp only [h] at hj; linarith
      have hdiff_nn : 0 ≤ ∑ j : V, G.W i₀ j * (logVar (u t₀) j / logVar (u t₀) i₀) * (R t₀ j - R t₀ i₀) :=
        Finset.sum_nonneg (fun j _ => mul_nonneg
          (mul_nonneg (G.W_nonneg i₀ j) (div_nonneg (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) j))
            (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) i₀)))) (sub_nonneg.mpr (hR_le j)))
      have hct_nn : 0 ≤ c t₀ i₀ := hc_nn t₀ ht₀_Icc i₀
      have hforce_nn : 0 ≤ (t₀ - t₁) * B * c t₀ i₀ := mul_nonneg (mul_nonneg (sub_nonneg.mpr (le_of_lt ht₀_Ioc.1)) (le_of_lt hB)) hct_nn
      have hmc_nn : 0 ≤ -(c t₀ i₀ * R t₀ i₀) := by nlinarith
      nlinarith [hq_nn i₀]
    intro t ht i
    by_contra hneg; push Not at hneg
    let ε : ℝ := (-R t i) / (2 * (1 + (t - t₁)))
    have hε : 0 < ε := div_pos (by linarith) (by linarith [ht.1])
    have hlt := hpos_eps ε hε t ht i
    have hmul : ε + ε * (t - t₁) = (-R t i) / 2 := by
      dsimp only [ε]; field_simp [show 1 + (t - t₁) ≠ 0 by linarith [ht.1]]; ring
    linarith
  -- Step 2: At any `t₀ ∈ (t₁, t₂]`, if ANY node has `R t₀ i₀ = 0`, connectivity forces `u t₀` spatially uniform!
  have hunif_of_zero : ∀ {t₀ : ℝ}, t₀ ∈ Set.Ioc t₁ t₂ → (∃ i₀ : V, R t₀ i₀ = 0) →
      ∀ i j : V, u t₀ i = u t₀ j := by
    intro t₀ ht₀ ⟨i₀, hi₀⟩
    have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₂ := ⟨le_of_lt ht₀.1, ht₀.2⟩
    have hprop : ∀ k : V, R t₀ k = 0 → ∀ j : V, 0 < G.W k j → R t₀ j = 0 ∧ u t₀ k = u t₀ j := by
      intro k hk j hWkj
      have hd_le : q k + ρ * (t₀ - t₁) * B * (∑ m : V, G.W k m * ((u t₀ k - u t₀ m) ^ 2 / logVar (u t₀) k)) -
          ρ * (∑ m : V, G.W k m * ((u t₀ k - u t₀ m) ^ 2 / logVar (u t₀) k)) * R t₀ k +
          ρ * ∑ m : V, G.W k m * (logVar (u t₀) m / logVar (u t₀) k) * (R t₀ m - R t₀ k) ≤ 0 := by
        have h := hasDerivAt_nonneg_of_le_left'' ht₀.1 (hR_d t₀ ht₀_Icc k).neg (fun s hs => by
          have hsI : s ∈ Set.Icc t₁ t₂ := ⟨hs.1, le_trans (le_of_lt hs.2) ht₀.2⟩
          show -(R s k) ≤ -(R t₀ k)
          linarith [hR_nn s hsI k, hk])
        linarith
      rw [hk, mul_zero, sub_zero] at hd_le
      have hterm1 : ∀ m : V, 0 ≤ G.W k m * ((u t₀ k - u t₀ m) ^ 2 / logVar (u t₀) k) := fun m =>
        mul_nonneg (G.W_nonneg k m) (div_nonneg (sq_nonneg _) (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) k)))
      have hterm2 : ∀ m : V, 0 ≤ G.W k m * (logVar (u t₀) m / logVar (u t₀) k) * (R t₀ m - 0) := fun m =>
        mul_nonneg (mul_nonneg (G.W_nonneg k m) (div_nonneg (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) m))
          (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) k)))) (by linarith [hR_nn t₀ ht₀_Icc m])
      have hs1_nn : 0 ≤ ∑ m : V, G.W k m * ((u t₀ k - u t₀ m) ^ 2 / logVar (u t₀) k) :=
        Finset.sum_nonneg (fun m _ => hterm1 m)
      have hs2_nn : 0 ≤ ∑ m : V, G.W k m * (logVar (u t₀) m / logVar (u t₀) k) * (R t₀ m - 0) :=
        Finset.sum_nonneg (fun m _ => hterm2 m)
      have hcoef1 : 0 < ρ * (t₀ - t₁) * B := mul_pos (mul_pos hρ (sub_pos.mpr ht₀.1)) hB
      have hs1_0 : ∑ m : V, G.W k m * ((u t₀ k - u t₀ m) ^ 2 / logVar (u t₀) k) = 0 := by nlinarith [hq_nn k]
      have hs2_0 : ∑ m : V, G.W k m * (logVar (u t₀) m / logVar (u t₀) k) * (R t₀ m - 0) = 0 := by nlinarith [hq_nn k]
      have hj1 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ => hterm1 m)).mp hs1_0 j (Finset.mem_univ j)
      have hj2 := (Finset.sum_eq_zero_iff_of_nonneg (fun m _ => hterm2 m)).mp hs2_0 j (Finset.mem_univ j)
      have hdiv0 := (mul_eq_zero.mp hj1).resolve_left (ne_of_gt hWkj)
      have hsq0 := (div_eq_zero_iff.mp hdiv0).resolve_right (ne_of_gt (logVar_pos (hsol.1 t₀ ht₀_Icc) k))
      have hukj : u t₀ k = u t₀ j := by linarith [sq_eq_zero_iff.mp hsq0]
      have hcoef2 : 0 < G.W k j * (logVar (u t₀) j / logVar (u t₀) k) :=
        mul_pos hWkj (div_pos (logVar_pos (hsol.1 t₀ ht₀_Icc) j) (logVar_pos (hsol.1 t₀ ht₀_Icc) k))
      have hRj : R t₀ j = 0 := by
        have := (mul_eq_zero.mp hj2).resolve_left (ne_of_gt hcoef2)
        linarith
      exact ⟨hRj, hukj⟩
    have hall : ∀ k : V, R t₀ k = 0 ∧ u t₀ k = u t₀ i₀ := by
      intro k
      have hwalk : ∀ x y : V, Relation.ReflTransGen (fun p q => 0 < G.W p q) x y →
          R t₀ x = 0 → u t₀ x = u t₀ i₀ → R t₀ y = 0 ∧ u t₀ y = u t₀ i₀ := by
        intro x y hp
        induction hp with
        | refl => intro h1 h2; exact ⟨h1, h2⟩
        | @tail p q _ hpq ih =>
          intro hx1 hx2
          obtain ⟨hp1, hp2⟩ := ih hx1 hx2
          obtain ⟨hq1, hpq_eq⟩ := hprop p hp1 q hpq
          exact ⟨hq1, hpq_eq.symm.trans hp2⟩
      exact hwalk i₀ k (G.connected i₀ k) hi₀ rfl
    intro i j; exact (hall i).2.trans (hall j).2.symm
  -- Step 3: Pick `τ = (t₁ + t₂) / 2` (or if `u τ` is uniform, `t₂` is non-uniform by `no_two_uniform_snapshots`!).
  let τ : ℝ := (t₁ + t₂) / 2
  have hτ1 : t₁ < τ := by dsimp only [τ]; linarith
  have hτ2 : τ < t₂ := by dsimp only [τ]; linarith
  have hτ_Icc : τ ∈ Set.Icc t₁ t₂ := ⟨le_of_lt hτ1, le_of_lt hτ2⟩
  by_cases hunif_τ : ∀ i j : V, u τ i = u τ j
  · -- `u τ` is uniform -> `u t₂` CANNOT be uniform, so `R t₂ i > 0` for all `i` directly by Step 2!
    intro i
    refine lt_of_le_of_ne (hR_nn t₂ (Set.right_mem_Icc.mpr (le_of_lt ht12)) i) (fun h0 => ?_)
    have hunif_2 := hunif_of_zero ⟨ht12, le_rfl⟩ ⟨i, h0.symm⟩
    have hsub_τ2 : Set.Icc τ t₂ ⊆ Set.Icc t₁ t₂ := Set.Icc_subset_Icc_left (le_of_lt hτ1)
    have hsol_τ2 : G.IsFKPPSolution ρ α u (Set.Icc τ t₂) :=
      ⟨fun s hs => hsol.1 s (hsub_τ2 hs), fun s hs => hsol.2 s (hsub_τ2 hs)⟩
    have hnot_uh_τ : ¬ ((∀ a b : V, u τ a = u τ b) ∧ (∀ a b : V, α a = α b)) := by
      intro ⟨_, hα_u⟩
      obtain ⟨i0⟩ := ‹Nonempty V›
      let a₀ : ℝ := α i0; let x₀ : ℝ := u τ i0
      let w : ℝ → V → ℝ := fun s _ => sigmoid (logit x₀ + a₀ * (s - τ))
      have hw_sol : G.IsFKPPSolution ρ α w (Set.Icc t₁ t₂) := by
        refine ⟨fun s _ _ => sigmoid_mem_Ioo _, fun s _ j => ?_⟩
        have hlin : HasDerivAt (fun r => logit x₀ + a₀ * (r - τ)) a₀ s := by
          simpa [mul_one] using (((hasDerivAt_id s).sub_const τ).const_mul a₀).const_add (logit x₀)
        have hd := (hasDerivAt_sigmoid _).comp s hlin
        have hlap0 : G.lap (w s) j = 0 := by unfold lap w; simp
        have hrhs : G.fkppRHS ρ α (w s) j = sigmoid (logit x₀ + a₀ * (s - τ)) *
            (1 - sigmoid (logit x₀ + a₀ * (s - τ))) * a₀ := by
          unfold fkppRHS logVar; rw [hlap0, hα_u j i0]; dsimp only [w, a₀]; ring
        simpa [Function.comp_def, w, hrhs] using hd
      have hweq : u τ = w τ := by
        ext j; dsimp only [w]
        rw [sub_self, mul_zero, add_zero, sigmoid_logit (hsol.1 τ hτ_Icc i0).1 (hsol.1 τ hτ_Icc i0).2]
        exact hunif_τ j i0
      have hua_eq := G.fkpp_eq_of_eq_at hτ_Icc hsol hw_sol hweq t₁ (Set.left_mem_Icc.mpr (le_of_lt ht12))
      exact hnot_unif ⟨fun a b => by rw [congrFun hua_eq a, congrFun hua_eq b], hα_u⟩
    exact G.no_two_uniform_snapshots hρ hτ2 hsol_τ2 hnot_uh_τ hunif_τ hunif_2
  · -- `u τ` is non-uniform -> `R τ i > 0` for all `i`, so `η = inf_i R τ i > 0`, and
    -- `R t i ≥ η * exp(-K * (t - τ)) > 0` on all of `[τ, t₂]`!
    have hR_τ_pos : ∀ i : V, 0 < R τ i := fun i =>
      lt_of_le_of_ne (hR_nn τ hτ_Icc i) (fun h0 => hunif_τ (hunif_of_zero ⟨hτ1, le_of_lt hτ2⟩ ⟨i, h0.symm⟩))
    let η : ℝ := Finset.univ.inf' Finset.univ_nonempty (fun i => R τ i)
    have hη_pos : 0 < η := (Finset.lt_inf'_iff _).mpr (fun i _ => hR_τ_pos i)
    -- Uniform upper bound `K > c t i` on `[τ, t₂]`
    have hc_cont : ∀ i : V, ContinuousOn (fun t => c t i) (Set.Icc τ t₂) := by
      intro i
      have hsub : Set.Icc τ t₂ ⊆ Set.Icc t₁ t₂ := Set.Icc_subset_Icc_left (le_of_lt hτ1)
      have hu_c : ∀ k : V, ContinuousOn (fun t => u t k) (Set.Icc τ t₂) :=
        fun k t ht => (hsol.2 t (hsub ht) k).continuousAt.continuousWithinAt
      have hp_c : ContinuousOn (fun t => logVar (u t) i) (Set.Icc τ t₂) :=
        (hu_c i).mul (continuousOn_const.sub (hu_c i))
      have hsum_c : ∀ s : Finset V, ContinuousOn (fun t => ∑ j ∈ s,
          G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) (Set.Icc τ t₂) := by
        intro s
        induction s using Finset.induction_on with
        | empty => simpa using continuousOn_const
        | insert a s ha ih =>
          have hterm : ContinuousOn (fun t => G.W i a * ((u t i - u t a) ^ 2 / logVar (u t) i)) (Set.Icc τ t₂) :=
            continuousOn_const.mul ((((hu_c i).sub (hu_c a)).pow 2).div hp_c
              (fun t ht => ne_of_gt (logVar_pos (hsol.1 t (hsub ht)) i)))
          convert hterm.add ih using 1
          ext t; exact Finset.sum_insert ha
      exact continuousOn_const.mul (hsum_c Finset.univ)
    have hCmax_c : ContinuousOn (fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => c t i)) (Set.Icc τ t₂) :=
      continuousOn_sup'_univ'' hc_cont
    obtain ⟨K0, hK0⟩ := isCompact_Icc.exists_bound_of_continuousOn hCmax_c
    let K : ℝ := max 0 K0 + 1
    have hc_lt_K : ∀ t ∈ Set.Icc τ t₂, ∀ i : V, c t i < K := by
      intro t ht i
      have h1 : c t i ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => c t j) :=
        Finset.le_sup' (f := fun j => c t j) (Finset.mem_univ i)
      have h2 : |Finset.univ.sup' Finset.univ_nonempty (fun j => c t j)| ≤ K0 := by
        simpa [Real.norm_eq_abs] using hK0 t ht
      dsimp only [K]; linarith [le_abs_self (Finset.univ.sup' Finset.univ_nonempty (fun j => c t j)), le_max_right (0 : ℝ) K0]
    -- Show `R t i > (η / 2) * exp(-K * (t - τ))` on `[τ, t₂]`!
    let g : V → ℝ → ℝ := fun i t => (η / 2) * Real.exp (-K * (t - τ)) - R t i
    let Gmax : ℝ → ℝ := fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => g i t)
    have hsub : Set.Icc τ t₂ ⊆ Set.Icc t₁ t₂ := Set.Icc_subset_Icc_left (le_of_lt hτ1)
    have hg_d : ∀ i, ∀ t ∈ Set.Icc τ t₂, HasDerivAt (g i)
        ((η / 2) * (-K) * Real.exp (-K * (t - τ)) -
          (q i + (t - t₁) * B * c t i - c t i * R t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (R t j - R t i))) t := by
      intro i t ht
      have hexp : HasDerivAt (fun s => (η / 2) * Real.exp (-K * (s - τ)))
          ((η / 2) * (-K) * Real.exp (-K * (t - τ))) t := by
        have h1 : HasDerivAt (fun s => -K * (s - τ)) (-K * 1) t :=
          ((hasDerivAt_id t).sub_const τ).const_mul (-K)
        have h2 := h1.exp.const_mul (η / 2)
        have hv : (η / 2) * (Real.exp (-K * (t - τ)) * (-K * 1)) = (η / 2) * (-K) * Real.exp (-K * (t - τ)) := by ring
        rwa [hv] at h2
      have hd := hexp.sub (hR_d t (hsub ht) i)
      convert hd using 1; dsimp only [c]; ring
    have hGmax_c : ContinuousOn Gmax (Set.Icc τ t₂) :=
      continuousOn_sup'_univ'' (fun i t ht => (hg_d i t ht).continuousAt.continuousWithinAt)
    have hGτ : Gmax τ < 0 := by
      rw [Finset.sup'_lt_iff]; intro i _
      dsimp only [g]; rw [sub_self, mul_zero, Real.exp_zero, mul_one]
      have hle : η ≤ R τ i := Finset.inf'_le (f := fun j => R τ j) (Finset.mem_univ i)
      linarith
    intro i_end
    by_contra hnot_pos; push Not at hnot_pos
    have hGt2 : 0 ≤ Gmax t₂ := by
      have hpos_e : 0 < (η / 2) * Real.exp (-K * (t₂ - τ)) := mul_pos (half_pos hη_pos) (Real.exp_pos _)
      exact le_trans (by dsimp only [g]; linarith) (Finset.le_sup' (f := fun j => g j t₂) (Finset.mem_univ i_end))
    obtain ⟨t₀, ht₀_Ioc, hG0, hGlt⟩ := exists_first_nonneg'' (le_of_lt hτ2) hGmax_c hGτ
      ⟨t₂, Set.right_mem_Icc.mpr (le_of_lt hτ2), hGt2⟩
    have ht₀_τ2 : t₀ ∈ Set.Icc τ t₂ := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
    have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₂ := hsub ht₀_τ2
    obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => g i t₀) Finset.univ_nonempty
    have hi₀_0 : g i₀ t₀ = 0 := le_antisymm
      (le_trans (Finset.le_sup' (f := fun j => g j t₀) (Finset.mem_univ i₀)) (le_of_eq hG0))
      (le_trans (le_of_eq hG0.symm) (Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)))
    have hd_ge := hasDerivAt_nonneg_of_le_left'' ht₀_Ioc.1 (hg_d i₀ t₀ ht₀_τ2) (fun s hs => by
      have : g i₀ s ≤ Gmax s := Finset.le_sup' (f := fun j => g j s) (Finset.mem_univ i₀)
      linarith [hGlt s hs])
    have hR_eq : R t₀ i₀ = (η / 2) * Real.exp (-K * (t₀ - τ)) := by dsimp only [g] at hi₀_0; linarith
    have hR_le : ∀ j, R t₀ i₀ ≤ R t₀ j := fun j => by
      have hj : g j t₀ ≤ g i₀ t₀ := hi₀_max j (Finset.mem_univ j)
      dsimp only [g] at hj; linarith
    have hdiff_nn : 0 ≤ ∑ j : V, G.W i₀ j * (logVar (u t₀) j / logVar (u t₀) i₀) * (R t₀ j - R t₀ i₀) :=
      Finset.sum_nonneg (fun j _ => mul_nonneg
        (mul_nonneg (G.W_nonneg i₀ j) (div_nonneg (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) j))
          (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) i₀)))) (sub_nonneg.mpr (hR_le j)))
    have hforce_nn : 0 ≤ (t₀ - t₁) * B * c t₀ i₀ :=
      mul_nonneg (mul_nonneg (sub_nonneg.mpr ht₀_Icc.1) (le_of_lt hB)) (hc_nn t₀ ht₀_Icc i₀)
    have hR_pos_t0 : 0 < R t₀ i₀ := by rw [hR_eq]; exact mul_pos (half_pos hη_pos) (Real.exp_pos _)
    have hltK := hc_lt_K t₀ ht₀_τ2 i₀
    rw [hR_eq] at hd_ge hR_pos_t0 hdiff_nn
    nlinarith [hq_nn i₀, hltK, hR_pos_t0, hforce_nn, hdiff_nn, hρ]

/-- **Universal Velocity-vs-`β` Strict Bound (All Connected Graphs `G`, Arbitrary `ρ > 0`)**:
On **every** connected graph `G` at **arbitrary `ρ > 0`**, for any non-uniform-homogeneous
solution `u` on `[t₁, t₂]` and any constrained sensitivity `y` (`y(t₁) = y(t₂) = 0`), letting
`β_i = ρ α'_i - α_i` and `B = max_i |β_i| > 0`, we have
`|z'_i(t₂)| < B` strictly for EVERY node `i ∈ V`! -/
theorem general_graph_logitVel_lt_beta_linf [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ)
    {α α' : V → ℝ} {u y : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht12 : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0)
    (hβ_pos : 0 < Finset.univ.sup' Finset.univ_nonempty (fun i => |ρ * α' i - α i|)) :
    ∀ i : V, |G.logitVel ρ α (u t₂) i| <
      Finset.univ.sup' Finset.univ_nonempty (fun k => |ρ * α' k - α k|) := by
  let B : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun k => |ρ * α' k - α k|)
  let w : ℝ → V → ℝ := fun t i => y t i / logVar (u t) i
  let wt : ℝ → V → ℝ := fun t i => ρ * w t i - (t - t₁) * G.logitVel ρ α (u t) i
  have hwt_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => wt s i)
      ((ρ * α' i - α i) -
        ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * wt t i +
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i)) t := by
    intro t ht i
    have hw_d := (G.hasDerivAt_logitSensitivity_of_uSensitivity hsol hy ht i).const_mul ρ
    have hz_d := ((hasDerivAt_id t).sub_const t₁).mul (G.hasDerivAt_logitVel_dissipative_form hsol ht i)
    have hd : HasDerivAt (fun s => wt s i) _ t := hw_d.sub hz_d
    have hval : ρ * ((α' i - G.diffRatio (u t) i) -
          ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * w t i +
          ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) -
        (1 * G.logitVel ρ α (u t) i +
          (t - t₁) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * G.logitVel ρ α (u t) i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i))) =
        (ρ * α' i - α i) -
          ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * wt t i +
          ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i) := by
      have hsum_eq : ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) -
          (t - t₁) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
            (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
          ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i) := by
        have hfac : ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) -
            (t - t₁) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
            ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i) -
              (t - t₁) * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
                (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) := by ring
        rw [hfac]; congr 1
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => by dsimp only [wt]; ring)
      have hvel_eq : ρ * (α' i - G.diffRatio (u t) i) - G.logitVel ρ α (u t) i = ρ * α' i - α i := by
        unfold logitVel; ring
      linear_combination hsum_eq + hvel_eq
    exact hd.congr_deriv hval
  -- Upper barrier `R_i(t) = (t - t₁) * B - wt t i > 0` at `t₂`!
  let R : ℝ → V → ℝ := fun t i => (t - t₁) * B - wt t i
  have hR_pos := G.general_graph_dissipative_strictPos hρ hβ_pos ht12 hsol hnot_unif
    (q := fun i => B - (ρ * α' i - α i))
    (fun i => by
      have hle : |ρ * α' i - α i| ≤ B := Finset.le_sup' (f := fun k => |ρ * α' k - α k|) (Finset.mem_univ i)
      linarith [(abs_le.mp hle).2])
    (fun t ht i => by
      have hd : HasDerivAt (fun s => R s i) _ t :=
        (((hasDerivAt_id t).sub_const t₁).mul_const B).sub (hwt_d t ht i)
      have hval : 1 * B - ((ρ * α' i - α i) -
            ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * wt t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i)) =
          (B - (ρ * α' i - α i)) +
            ρ * (t - t₁) * B * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) -
            ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * R t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (R t j - R t i) := by
        have hsum_neg : -(ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i)) =
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (R t j - R t i) := by
          rw [← mul_neg, ← Finset.sum_neg_distrib]
          congr 1; refine Finset.sum_congr rfl (fun j _ => by dsimp only [R]; ring)
        dsimp only [R] at hsum_neg ⊢; linear_combination hsum_neg
      exact hd.congr_deriv hval)
    (fun i => by dsimp only [R, wt, w]; simp [hy1])
  -- Lower barrier `L_i(t) = (t - t₁) * B + wt t i > 0` at `t₂`!
  let L : ℝ → V → ℝ := fun t i => (t - t₁) * B + wt t i
  have hL_pos := G.general_graph_dissipative_strictPos hρ hβ_pos ht12 hsol hnot_unif
    (q := fun i => B + (ρ * α' i - α i))
    (fun i => by
      have hle : |ρ * α' i - α i| ≤ B := Finset.le_sup' (f := fun k => |ρ * α' k - α k|) (Finset.mem_univ i)
      linarith [(abs_le.mp hle).1])
    (fun t ht i => by
      have hd : HasDerivAt (fun s => L s i) _ t :=
        (((hasDerivAt_id t).sub_const t₁).mul_const B).add (hwt_d t ht i)
      have hval : 1 * B + ((ρ * α' i - α i) -
            ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * wt t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i)) =
          (B + (ρ * α' i - α i)) +
            ρ * (t - t₁) * B * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) -
            ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * L t i +
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (L t j - L t i) := by
        have hsum_pos : ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (wt t j - wt t i) =
            ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (L t j - L t i) := by
          congr 1; refine Finset.sum_congr rfl (fun j _ => by dsimp only [L]; ring)
        dsimp only [L] at hsum_pos ⊢; linear_combination hsum_pos
      exact hd.congr_deriv hval)
    (fun i => by dsimp only [L, wt, w]; simp [hy1])
  intro i
  have hdt : 0 < t₂ - t₁ := sub_pos.mpr ht12
  have hRi : 0 < (t₂ - t₁) * (B + G.logitVel ρ α (u t₂) i) := by
    have h := hR_pos i; dsimp only [R, wt, w] at h; simp [hy2] at h; linarith
  have hLi : 0 < (t₂ - t₁) * (B - G.logitVel ρ α (u t₂) i) := by
    have h := hL_pos i; dsimp only [L, wt, w] at h; simp [hy2] at h; linarith
  have h1 : 0 < B + G.logitVel ρ α (u t₂) i := pos_of_mul_pos_right hRi (le_of_lt hdt)
  have h2 : 0 < B - G.logitVel ρ α (u t₂) i := pos_of_mul_pos_right hLi (le_of_lt hdt)
  exact abs_lt.mpr ⟨by linarith, by linarith⟩

/-- **Unconditional Infinitesimal Scan-2 Transversality `C3b` on EVERY Connected Graph `G`**:
For any connected graph `G`, any `ρ > 0`, unrestricted `α ∈ ℝ^V`, and any finite `t₁ < t₂`,
if `u` is non-stationary (`∃ i, z'_i(t₂) ≠ 0`) and non-uniform-homogeneous, and `y` is any
constrained sensitivity (`y(t₁) = y(t₂) = 0`), then **`y'(t₂) ≠ 0` unconditionally**! -/
theorem general_graph_infinitesimal_transversality_C3b [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ)
    {α α' : V → ℝ} {u y : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht12 : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hnonstat : ∃ i : V, G.logitVel ρ α (u t₂) i ≠ 0)
    (hy : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) :
    ∃ i : V, α' i * logVar (u t₂) i - G.lap (u t₂) i ≠ 0 := by
  by_contra hzero; push Not at hzero
  -- `H(t₂) = 0` implies `ρ α'_i - α_i = -z'_i(t₂)` for every `i ∈ V`!
  have hβ_eq : ∀ i : V, ρ * α' i - α i = -G.logitVel ρ α (u t₂) i := by
    intro i
    have ht2 : t₂ ∈ Set.Icc t₁ t₂ := Set.right_mem_Icc.mpr (le_of_lt ht12)
    have hp_ne : logVar (u t₂) i ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t₂ ht2) i)
    have hH : α' i * logVar (u t₂) i = G.lap (u t₂) i := sub_eq_zero.mp (hzero i)
    have hdiv : α' i = G.diffRatio (u t₂) i := by
      unfold diffRatio; exact (eq_div_iff hp_ne).mpr hH
    unfold logitVel; rw [hdiv]; ring
  obtain ⟨i_nz, hi_nz⟩ := hnonstat
  have hβ_pos : 0 < Finset.univ.sup' Finset.univ_nonempty (fun k => |ρ * α' k - α k|) :=
    lt_of_lt_of_le (by rw [hβ_eq i_nz, abs_neg]; exact abs_pos.mpr hi_nz)
      (Finset.le_sup' (f := fun k => |ρ * α' k - α k|) (Finset.mem_univ i_nz))
  have hlt := G.general_graph_logitVel_lt_beta_linf hρ ht12 hsol hnot_unif hy hy1 hy2 hβ_pos
  obtain ⟨i_max, _, hi_max⟩ := Finset.exists_max_image Finset.univ
    (fun k => |ρ * α' k - α k|) Finset.univ_nonempty
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun k => |ρ * α' k - α k|) =
      |ρ * α' i_max - α i_max| := le_antisymm
    (Finset.sup'_le _ _ (fun j hj => hi_max j hj))
    (Finset.le_sup' (f := fun k => |ρ * α' k - α k|) (Finset.mem_univ i_max))
  have hlt_max := hlt i_max
  rw [hsup_eq, hβ_eq i_max, abs_neg] at hlt_max
  exact lt_irrefl _ hlt_max

end ConnectomeGraph
end ConnectomeFKPP
end
