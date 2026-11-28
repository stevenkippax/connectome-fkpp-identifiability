import ConnectomeFKPP.FiniteIntervalM3

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-!
# Arbitrary-`ρ` Global Dynamics, Monotonicity, Fixed-`ρ` Uniqueness, and `m = 3` Impossibility

This module establishes five classes of **arbitrary-`ρ` global** results for connectome
Fisher–KPP dynamics `u'_i = -ρ (L u)_i + α_i u_i (1 - u_i)` on finite connected weighted
graphs `G = (V, E, W)`, with no small-`ρ` or compact-box restriction:

1. **Exact Cubic Gradient-Flow Structure & Global No-Return (`fkpp_no_return`)**:
   Every connectome Fisher–KPP system is the exact Euclidean gradient flow `u' = -∇E_{ρ,α}(u)`
   of the cubic energy functional
   `E_{ρ,α}(u) = (ρ/2) ⟨u, L u⟩ - ∑_i α_i (u_i^2/2 - u_i^3/3)`, so `d/dt E(u(t)) = -‖u'(t)‖₂² ≤ 0`.
   Hence `u(t₁) = u(t₂)` (`t₁ < t₂`) forces `u` to be stationary on `[t₁, t₂]` (no periodic
   orbits or self-returning trajectories for any `ρ ≥ 0`).

2. **Exact Global Monotonicity Identity for `f(u)` & Uniqueness of Interior Equilibria
   (`diffRatio_monotone_pairing_eq_quadM_sum`, `diffRatio_injective_of_nonuniform`,
   `interior_equilibrium_unique_of_nonuniform`, `logit_vel_ne_of_lt`)**:
   For any `u, v ∈ (0, 1)^V`,
   `∑_i (u_i - v_i)(u_i(1 - v_i) + v_i(1 - u_i))(f_i(u) - f_i(v)) = (u-v)^T (M(u) + M(v)) (u-v)`.
   Together with `quadM_pos_of_nonuniform`, this yields global injectivity of `f` on non-uniform
   states, global uniqueness of non-uniform interior equilibria on every connected graph, and
   non-repetition of logit velocities `z'(t₁) ≠ z'(t₂)` for all `t₁ < t₂` (`ρ > 0`).

3. **Global Strict Decay of Logit-Velocity Bounds (`logit_vel_max_strictAnti`,
   `logit_vel_min_strictMono`, `logit_speed_linf_strictAnti`)**:
   For arbitrary `ρ > 0` on every connected graph `G`, `M_+(t) = max(0, max_i z'_i(t))` is
   strictly decreasing wherever positive, `M_-(t) = min(0, min_i z'_i(t))` is strictly increasing
   wherever negative, and `‖z'(t)‖_∞ = max_i |z'_i(t)|` is strictly decreasing along every
   non-stationary, non-uniform-homogeneous trajectory.

4. **Global ODE Uniqueness, Monotone Comparison, & Arbitrary-`ρ` Fixed-`ρ` `m = 2` Uniqueness
   (`fkpp_eq_of_eq_at`, `fkpp_comparison_of_le_alpha`, `fixed_rho_m2_unique_of_le_alpha`,
   `fixed_rho_m2_unique_K2`)**:
   Global Kamke–Müller monotone comparison for `α₁ ≤ α₂` on arbitrary graphs `G` and arbitrary
   `ρ ≥ 0`, yielding fixed-`ρ` `m = 2` uniqueness whenever `α₁ ≤ α₂` or `α₂ ≤ α₁`, plus
   **unconditional** arbitrary-`ρ` fixed-`ρ` `m = 2` uniqueness on `K₂` for all `α₁, α₂ ∈ ℝ²`.

5. **Arbitrary-`ρ` Finite-Interval `m = 3` Uncoupling Impossibility**:
   * One-sided first-interval extremal velocity theorem on arbitrary connected graphs `G`
     (`finite_interval_m3_uncoupling_impossible_first_interval_max` / `_min`), dropping all
     assumptions on `[t₂, t₃]`.
   * Complete arbitrary-`ρ` uncoupling impossibility on `K₂` for all uniform-`α` trajectories
     (`finite_interval_m3_uncoupling_impossible_K2_uniform_alpha`).
   * **Snapshot-checkable** arbitrary-`ρ` uncoupling impossibility on `K₂` under scan-2-to-scan-3
     rank reversal (`finite_interval_m3_uncoupling_impossible_K2_rank_reversal`).
-/

/-! ### Helper calculus lemmas -/

private lemma hasDerivAt_nonneg_of_lt_left {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hle : ∀ s ∈ Set.Ico a t, f s ≤ f t) : 0 ≤ f' := by
  have hslo := hd.tendsto_slope_zero_left
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Iio 0), 0 ≤ h⁻¹ * (f (t + h) - f t) := by
    filter_upwards [Ioo_mem_nhdsLT (show a - t < 0 by linarith)] with h hh
    have hmem : t + h ∈ Set.Ico a t := ⟨by linarith [hh.1], by linarith [hh.2]⟩
    have hsub : f (t + h) - f t ≤ 0 := sub_nonpos.mpr (hle (t + h) hmem)
    have hinv : h⁻¹ < 0 := inv_lt_zero.mpr hh.2
    exact mul_nonneg_of_nonpos_of_nonpos (le_of_lt hinv) hsub
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hslo
  exact ge_of_tendsto hlim hev

private lemma hasDerivAt_nonpos_of_ge_left {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hge : ∀ s ∈ Set.Ico a t, f t ≤ f s) : f' ≤ 0 := by
  have h := hasDerivAt_nonneg_of_lt_left hat hd.neg (fun s hs => neg_le_neg (hge s hs))
  linarith

private lemma hasDerivAt_nonpos_of_le_right {f : ℝ → ℝ} {f' t b : ℝ} (htb : t < b)
    (hd : HasDerivAt f f' t) (hle : ∀ s ∈ Set.Ioc t b, f s ≤ f t) : f' ≤ 0 := by
  have hslo := hd.tendsto_slope_zero_right
  have hev : ∀ᶠ h in nhdsWithin (0 : ℝ) (Set.Ioi 0), h⁻¹ * (f (t + h) - f t) ≤ 0 := by
    filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < b - t by linarith)] with h hh
    have hmem : t + h ∈ Set.Ioc t b := ⟨by linarith [hh.1], by linarith [hh.2]⟩
    have hsub : f (t + h) - f t ≤ 0 := sub_nonpos.mpr (hle (t + h) hmem)
    have hinv : 0 < h⁻¹ := inv_pos.mpr hh.1
    exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hinv) hsub
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hslo
  exact le_of_tendsto hlim hev

private lemma hasDerivAt_nonneg_of_ge_right {f : ℝ → ℝ} {f' t b : ℝ} (htb : t < b)
    (hd : HasDerivAt f f' t) (hge : ∀ s ∈ Set.Ioc t b, f t ≤ f s) : 0 ≤ f' := by
  have h := hasDerivAt_nonpos_of_le_right htb hd.neg (fun s hs => neg_le_neg (hge s hs))
  linarith

private lemma eventually_pos_right_of_hasDerivAt_pos {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : 0 < f') :
    ∃ δ > 0, ∀ s ∈ Set.Ioo t (t + δ), 0 < f s := by
  have hslo := hd.tendsto_slope_zero_right
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Ioi 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hslo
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
  have hslo := hd.tendsto_slope_zero_left
  have hlim : Filter.Tendsto (fun h => h⁻¹ * (f (t + h) - f t))
      (nhdsWithin 0 (Set.Iio 0)) (nhds f') := by
    simpa [slope_def_field, div_eq_inv_mul] using hslo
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
  have : (s - t)⁻¹ * f s ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hinv) hge
  linarith

private lemma eventually_pos_left_of_hasDerivAt_neg {f : ℝ → ℝ} {f' t : ℝ}
    (hft : f t = 0) (hd : HasDerivAt f f' t) (hf' : f' < 0) :
    ∃ δ > 0, ∀ s ∈ Set.Ioo (t - δ) t, 0 < f s := by
  obtain ⟨δ, hδ, h⟩ := eventually_neg_left_of_hasDerivAt_pos (f := fun s => -f s)
    (by simp [hft]) hd.neg (by linarith)
  exact ⟨δ, hδ, fun s hs => by linarith [h s hs]⟩

/-- First hitting time from below: if `F` is continuous on `[a, b]`, `F a < 0`, and `∃ s ∈ [a, b],
0 ≤ F s`, then `t* = sInf {t ∈ [a, b] | 0 ≤ F t}` lies in `(a, b]` with `F t* = 0` and
`∀ s ∈ [a, t*), F s < 0`. -/
private lemma exists_first_nonneg {F : ℝ → ℝ} {a b : ℝ} (_hab : a ≤ b)
    (hcont : ContinuousOn F (Set.Icc a b)) (hFa : F a < 0)
    (hex : ∃ s ∈ Set.Icc a b, 0 ≤ F s) :
    ∃ tstar ∈ Set.Ioc a b, F tstar = 0 ∧ ∀ s ∈ Set.Ico a tstar, F s < 0 := by
  let S : Set ℝ := {t | t ∈ Set.Icc a b ∧ 0 ≤ F t}
  have hSne : S.Nonempty := hex
  have hSbdd : BddBelow S := ⟨a, fun t ht => ht.1.1⟩
  let tstar : ℝ := sInf S
  have hts_ge : a ≤ tstar := le_csInf hSne (fun t ht => ht.1.1)
  obtain ⟨s₀, hs₀I, hs₀F⟩ := hex
  have hts_le : tstar ≤ b := le_trans (csInf_le hSbdd ⟨hs₀I, hs₀F⟩) hs₀I.2
  have hts_mem : tstar ∈ Set.Icc a b := ⟨hts_ge, hts_le⟩
  have hS_closed : IsClosed S := by
    have heq : S = Set.Icc a b ∩ (F ⁻¹' Set.Ici 0) := by ext t; simp [S]
    rw [heq]
    exact hcont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  have hts_in_S : tstar ∈ S := hS_closed.csInf_mem hSne hSbdd
  have hFts_ge : 0 ≤ F tstar := hts_in_S.2
  have hts_gt : a < tstar := by
    refine lt_of_le_of_ne hts_ge (fun heq => ?_)
    rw [← heq] at hFts_ge
    linarith
  have hlt_left : ∀ s ∈ Set.Ico a tstar, F s < 0 := by
    intro s hs
    by_contra hge
    push Not at hge
    have hsS : s ∈ S := ⟨⟨hs.1, le_trans (le_of_lt hs.2) hts_le⟩, hge⟩
    have := csInf_le hSbdd hsS
    linarith [hs.2]
  have hFts_le : F tstar ≤ 0 := by
    by_contra hpos
    push Not at hpos
    have hca := hcont tstar hts_mem
    have hev : ∀ᶠ s in nhdsWithin tstar (Set.Icc a b), 0 < F s :=
      hca.eventually (Ioi_mem_nhds hpos)
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
    obtain ⟨δ, hδ, hprop⟩ := hev
    let s : ℝ := max a (tstar - δ / 2)
    have hs_lt : s < tstar := max_lt hts_gt (by linarith)
    have hs_mem : s ∈ Set.Icc a b := ⟨le_max_left _ _, le_trans (le_of_lt hs_lt) hts_le⟩
    have hs_dist : dist s tstar < δ := by
      rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hs_lt)]
      have : tstar - δ / 2 ≤ s := le_max_right _ _
      linarith
    have hFs_pos : 0 < F s := hprop hs_dist hs_mem
    have hFs_neg : F s < 0 := hlt_left s ⟨le_max_left _ _, hs_lt⟩
    linarith
  exact ⟨tstar, ⟨hts_gt, hts_le⟩, le_antisymm hFts_le hFts_ge, hlt_left⟩

private lemma continuousOn_sup'_univ [Nonempty V] {s : Set ℝ} {f : V → ℝ → ℝ}
    (hf : ∀ i : V, ContinuousOn (f i) s) :
    ContinuousOn (fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => f i t)) s := by
  have hfin : ∀ (S : Finset V) (hS : S.Nonempty),
      ContinuousOn (fun t => S.sup' hS (fun i => f i t)) s := by
    intro S
    induction S using Finset.induction_on with
    | empty => intro hS; exact absurd hS Finset.not_nonempty_empty
    | insert a T ha ih =>
      intro hne
      by_cases hT : T.Nonempty
      · have heq : (fun t => (insert a T).sup' hne (fun i => f i t)) =
            fun t => (f a t + T.sup' hT (fun i => f i t) + |f a t - T.sup' hT (fun i => f i t)|) / 2 := by
          funext t
          rw [Finset.sup'_insert hT (fun i => f i t), max_def_lt]
          split_ifs with hlt
          · rw [abs_of_neg (sub_neg.mpr hlt)]; ring
          · rw [abs_of_nonneg (sub_nonneg.mpr (not_lt.mp hlt))]; ring
        rw [heq]
        exact (((hf a).add (ih hT)).add ((ContinuousOn.sub (hf a) (ih hT)).abs)).div_const 2
      · have hTe : T = ∅ := Finset.not_nonempty_iff_eq_empty.mp hT
        subst hTe
        simpa using hf a
  exact hfin Finset.univ Finset.univ_nonempty

/-!
## 1. Exact Cubic Gradient-Flow Structure & Global No-Return Theorem
-/

/-- Exact cubic Lyapunov / energy functional of the connectome Fisher–KPP ODE:
`E_{ρ,α}(u) = (ρ/2) ⟨u, L u⟩ - ∑_i α_i (u_i^2 / 2 - u_i^3 / 3)`. -/
def fkppEnergy (ρ : ℝ) (α u : V → ℝ) : ℝ :=
  (ρ / 2) * (∑ i : V, u i * G.lap u i) - ∑ i : V, α i * (u i ^ 2 / 2 - u i ^ 3 / 3)

/-- **Theorem (Exact Euclidean Gradient-Flow Dissipation Identity).**
Along any connectome Fisher–KPP solution `u(t)` with arbitrary `ρ ∈ ℝ` and `α ∈ ℝ^V`,
`d/dt E_{ρ,α}(u(t)) = - ∑_i (u'_i(t))² ≤ 0`. -/
theorem hasDerivAt_fkppEnergy {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) {t : ℝ} (ht : t ∈ I) :
    HasDerivAt (fun s => G.fkppEnergy ρ α (u s))
      (-(∑ i : V, (G.fkppRHS ρ α (u t) i) ^ 2)) t := by
  have hdu := hsol.2 t ht
  -- Express Dirichlet energy via symmetric pairwise squares `(1/2) ∑_{i,j} W_{ij} (u_i - u_j)^2`
  have hdir_eq : (fun s => (ρ / 2) * ∑ i : V, u s i * G.lap (u s) i) =
      fun s => (ρ / 4) * ∑ i : V, ∑ j : V, G.W i j * (u s i - u s j) ^ 2 := by
    funext s
    rw [G.lap_quad_form (u s)]
    ring
  have hdir_deriv : HasDerivAt (fun s => (ρ / 4) * ∑ i : V, ∑ j : V, G.W i j * (u s i - u s j) ^ 2)
      ((ρ / 4) * ∑ i : V, ∑ j : V,
        G.W i j * (2 * (u t i - u t j) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j))) t := by
    refine HasDerivAt.const_mul (ρ / 4) ?_
    have houter : ∀ i ∈ (Finset.univ : Finset V),
        HasDerivAt (fun s => ∑ j : V, G.W i j * (u s i - u s j) ^ 2)
          (∑ j : V, G.W i j * (2 * (u t i - u t j) *
            (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j))) t := by
      intro i _
      have hinner : ∀ j ∈ (Finset.univ : Finset V),
          HasDerivAt (fun s => G.W i j * (u s i - u s j) ^ 2)
            (G.W i j * (2 * (u t i - u t j) *
              (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j))) t := by
        intro j _
        have hdiff : HasDerivAt (fun s => u s i - u s j)
            (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j) t := (hdu i).sub (hdu j)
        have hsq : HasDerivAt (fun s => (u s i - u s j) ^ 2)
            ((2 : ℕ) * (u t i - u t j) ^ (2 - 1) *
              (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j)) t := hdiff.pow 2
        convert hsq.const_mul (G.W i j) using 1
        norm_num
      simpa using HasDerivAt.fun_sum hinner
    simpa using HasDerivAt.fun_sum houter
  -- Symmetrize the Dirichlet derivative to `ρ * ∑_i u'_i (L u)_i`
  have hdir_simp : (ρ / 4) * ∑ i : V, ∑ j : V,
        G.W i j * (2 * (u t i - u t j) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (u t) j)) =
      ∑ i : V, G.fkppRHS ρ α (u t) i * (ρ * G.lap (u t) i) := by
    set v := G.fkppRHS ρ α (u t)
    have hswap : ∑ i : V, ∑ j : V, G.W i j * (u t i - u t j) * v j =
        -(∑ i : V, ∑ j : V, G.W i j * (u t i - u t j) * v i) := by
      rw [Finset.sum_comm]
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [G.W_symm j i]
      ring
    have hsplit : ∑ i : V, ∑ j : V,
          G.W i j * (2 * (u t i - u t j) * (v i - v j)) =
        2 * (∑ i : V, ∑ j : V, G.W i j * (u t i - u t j) * v i) -
        2 * (∑ i : V, ∑ j : V, G.W i j * (u t i - u t j) * v j) := by
      have h1 : ∀ i j, G.W i j * (2 * (u t i - u t j) * (v i - v j)) =
          2 * (G.W i j * (u t i - u t j) * v i) - 2 * (G.W i j * (u t i - u t j) * v j) := by
        intro i j; ring
      simp_rw [h1, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hlap_sum : ∑ i : V, ∑ j : V, G.W i j * (u t i - u t j) * v i =
        ∑ i : V, v i * G.lap (u t) i := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      unfold lap
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    have hpull : ∑ i : V, v i * (ρ * G.lap (u t) i) = ρ * ∑ i : V, v i * G.lap (u t) i := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hsplit, hswap, hlap_sum, hpull]
    ring
  rw [hdir_simp] at hdir_deriv
  -- Derivative of the cubic logistic potential `∑_i α_i (u_i^2 / 2 - u_i^3 / 3)`
  have hpot_deriv : HasDerivAt (fun s => ∑ i : V, α i * (u s i ^ 2 / 2 - u s i ^ 3 / 3))
      (∑ i : V, G.fkppRHS ρ α (u t) i * (α i * (u t i * (1 - u t i)))) t := by
    have hterm : ∀ i ∈ (Finset.univ : Finset V),
        HasDerivAt (fun s => α i * (u s i ^ 2 / 2 - u s i ^ 3 / 3))
          (G.fkppRHS ρ α (u t) i * (α i * (u t i * (1 - u t i)))) t := by
      intro i _
      have h2 := ((hdu i).pow 2).div_const 2
      have h3 := ((hdu i).pow 3).div_const 3
      have hsub := (h2.sub h3).const_mul (α i)
      convert hsub using 1
      norm_num
      ring
    simpa using HasDerivAt.fun_sum hterm
  have hfull : HasDerivAt (fun s => G.fkppEnergy ρ α (u s))
      ((∑ i : V, G.fkppRHS ρ α (u t) i * (ρ * G.lap (u t) i)) -
       (∑ i : V, G.fkppRHS ρ α (u t) i * (α i * (u t i * (1 - u t i))))) t := by
    have hfun : (fun s => G.fkppEnergy ρ α (u s)) =
        fun s => ((ρ / 4) * ∑ i : V, ∑ j : V, G.W i j * (u s i - u s j) ^ 2) -
          (∑ i : V, α i * (u s i ^ 2 / 2 - u s i ^ 3 / 3)) := by
      funext s; unfold fkppEnergy; rw [congr_fun hdir_eq s]
    rw [hfun]
    exact hdir_deriv.sub hpot_deriv
  convert hfull using 1
  rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  unfold fkppRHS logVar
  ring

/-- The cubic energy `E_{ρ,α}(u(t))` is globally non-increasing along every FKPP solution. -/
theorem fkppEnergy_antitone {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {a b : ℝ}
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b)) :
    AntitoneOn (fun t => G.fkppEnergy ρ α (u t)) (Set.Icc a b) := by
  have hcont : ContinuousOn (fun t => G.fkppEnergy ρ α (u t)) (Set.Icc a b) :=
    fun t ht => (G.hasDerivAt_fkppEnergy hsol ht).continuousAt.continuousWithinAt
  have hdiff : DifferentiableOn ℝ (fun t => G.fkppEnergy ρ α (u t)) (interior (Set.Icc a b)) :=
    fun t ht => (G.hasDerivAt_fkppEnergy hsol (interior_subset ht)).differentiableAt.differentiableWithinAt
  refine antitoneOn_of_deriv_nonpos (convex_Icc a b) hcont hdiff (fun t ht => ?_)
  rw [(G.hasDerivAt_fkppEnergy hsol (interior_subset ht)).deriv]
  have hnn : 0 ≤ ∑ i : V, (G.fkppRHS ρ α (u t) i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  linarith

/-- **Global No-Return / No-Periodic-Orbits Theorem (Arbitrary `ρ ∈ ℝ`, Arbitrary Graph `G`).**
If a connectome Fisher–KPP solution satisfies `u(a) = u(b)` for `a < b`, then it is stationary
(`u'(t) = 0` and `u(t) = u(a)`) throughout `[a, b]`. -/
theorem fkpp_no_return {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {a b : ℝ}
    (hab : a < b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (heq : u a = u b) :
    (∀ t ∈ Set.Icc a b, ∀ i : V, G.fkppRHS ρ α (u t) i = 0) ∧
    (∀ t ∈ Set.Icc a b, u t = u a) := by
  have hanti := G.fkppEnergy_antitone hsol
  have hconst : ∀ t ∈ Set.Icc a b, G.fkppEnergy ρ α (u t) = G.fkppEnergy ρ α (u a) := by
    intro t ht
    have hle1 : G.fkppEnergy ρ α (u t) ≤ G.fkppEnergy ρ α (u a) :=
      hanti (Set.left_mem_Icc.mpr (le_of_lt hab)) ht ht.1
    have hle2 : G.fkppEnergy ρ α (u b) ≤ G.fkppEnergy ρ α (u t) :=
      hanti ht (Set.right_mem_Icc.mpr (le_of_lt hab)) ht.2
    rw [← heq] at hle2
    exact le_antisymm hle1 hle2
  have hzero_Ioo : ∀ t ∈ Set.Ioo a b, ∀ i : V, G.fkppRHS ρ α (u t) i = 0 := by
    intro t ht
    have hev : (fun s => G.fkppEnergy ρ α (u s)) =ᶠ[nhds t] (fun _ => G.fkppEnergy ρ α (u a)) := by
      filter_upwards [Ioo_mem_nhds ht.1 ht.2] with s hs
      exact hconst s (Set.Ioo_subset_Icc_self hs)
    have hd0 : HasDerivAt (fun s => G.fkppEnergy ρ α (u s)) 0 t :=
      (hasDerivAt_const t (G.fkppEnergy ρ α (u a))).congr_of_eventuallyEq hev
    have hd1 := G.hasDerivAt_fkppEnergy hsol (Set.Ioo_subset_Icc_self ht)
    have hsum0 : ∑ i : V, (G.fkppRHS ρ α (u t) i) ^ 2 = 0 := by linarith [hd1.unique hd0]
    intro i
    have hsq := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg _)).mp hsum0 i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp hsq
  -- Constant `u` on `[a, b]` since `u' = 0` on `(a, b)`
  have hu_const : ∀ t ∈ Set.Icc a b, u t = u a := by
    intro t ht
    funext i
    have hcont : ContinuousOn (fun s => u s i) (Set.Icc a b) :=
      fun s hs => (hsol.2 s hs i).continuousAt.continuousWithinAt
    have hdiff : DifferentiableOn ℝ (fun s => u s i) (interior (Set.Icc a b)) :=
      fun s hs => (hsol.2 s (interior_subset hs) i).differentiableAt.differentiableWithinAt
    have hderiv0 : ∀ s ∈ interior (Set.Icc a b), deriv (fun r => u r i) s = 0 := by
      intro s hs
      rw [interior_Icc] at hs
      rw [(hsol.2 s (Set.Ioo_subset_Icc_self hs) i).deriv, hzero_Ioo s hs i]
    have hmono := monotoneOn_of_deriv_nonneg (convex_Icc a b) hcont hdiff
      (fun s hs => le_of_eq (hderiv0 s hs).symm)
    have hanti' := antitoneOn_of_deriv_nonpos (convex_Icc a b) hcont hdiff
      (fun s hs => le_of_eq (hderiv0 s hs))
    exact le_antisymm (hanti' (Set.left_mem_Icc.mpr (le_of_lt hab)) ht ht.1)
      (hmono (Set.left_mem_Icc.mpr (le_of_lt hab)) ht ht.1)
  refine ⟨fun t ht i => ?_, hu_const⟩
  -- Pick midpoint `m ∈ (a, b)` where `u m = u a = u t`
  let m : ℝ := (a + b) / 2
  have hm : m ∈ Set.Ioo a b := ⟨by dsimp only [m]; linarith, by dsimp only [m]; linarith⟩
  have hutm : u t = u m := (hu_const t ht).trans (hu_const m (Set.Ioo_subset_Icc_self hm)).symm
  rw [hutm]
  exact hzero_Ioo m hm i

/-!
## 2. Exact Global Monotonicity Identity for `diffRatio`, Global Injectivity,
and Global Uniqueness of Non-Uniform Interior Equilibria
-/

/-- **Exact Global Monotonicity Identity for `f(u) = (L u) / (u(1 - u))`.**
For any connected weighted graph `G` and ANY two interior states `u, v ∈ (0, 1)^V`,
`∑_i (u_i - v_i) (u_i (1 - v_i) + v_i (1 - u_i)) (f_i(u) - f_i(v)) = (u - v)^T (M(u) + M(v)) (u - v)`. -/
theorem diffRatio_monotone_pairing_eq_quadM_sum {u v : V → ℝ}
    (hu : ∀ i, 0 < u i ∧ u i < 1) (hv : ∀ i, 0 < v i ∧ v i < 1) :
    ∑ i : V, (u i - v i) * (u i * (1 - v i) + v i * (1 - u i)) *
        (G.diffRatio u i - G.diffRatio v i) =
      G.quadM u (fun i => u i - v i) + G.quadM v (fun i => u i - v i) := by
  unfold quadM
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  have hpu : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  have hpv : logVar v i ≠ 0 := ne_of_gt (logVar_pos hv i)
  have hlap_sub : G.lap (fun j => u j - v j) i = G.lap u i - G.lap v i := by
    unfold lap
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  have hlu : G.lap u i = logVar u i * G.diffRatio u i := by
    unfold diffRatio; exact (mul_div_cancel₀ _ hpu).symm
  have hlv : G.lap v i = logVar v i * G.diffRatio v i := by
    unfold diffRatio; exact (mul_div_cancel₀ _ hpv).symm
  unfold mulM
  rw [hlap_sub, hlu, hlv]
  have h1 : (1 - 2 * u i) / logVar u i * (logVar u i * G.diffRatio u i) =
      (1 - 2 * u i) * G.diffRatio u i := by
    rw [← mul_assoc, div_mul_cancel₀ _ hpu]
  have h2 : (1 - 2 * v i) / logVar v i * (logVar v i * G.diffRatio v i) =
      (1 - 2 * v i) * G.diffRatio v i := by
    rw [← mul_assoc, div_mul_cancel₀ _ hpv]
  rw [h1, h2]
  unfold logVar
  ring

/-- Strict positivity of the global monotonicity pairing whenever `u ≠ v` and `u` is non-uniform. -/
theorem diffRatio_monotone_pairing_pos {u v : V → ℝ}
    (hu : ∀ i, 0 < u i ∧ u i < 1) (hv : ∀ i, 0 < v i ∧ v i < 1)
    (hnu : ¬ ∀ i j, u i = u j) (hne : u ≠ v) :
    0 < ∑ i : V, (u i - v i) * (u i * (1 - v i) + v i * (1 - u i)) *
          (G.diffRatio u i - G.diffRatio v i) := by
  rw [G.diffRatio_monotone_pairing_eq_quadM_sum hu hv]
  have hx : ∃ k : V, u k - v k ≠ 0 := by
    by_contra h
    push Not at h
    exact hne (funext fun k => sub_eq_zero.mp (h k))
  have hpos := G.quadM_pos_of_nonuniform hu hnu hx
  have hnn := G.quadM_nonneg hv (fun i => u i - v i)
  linarith

/-- **Global Injectivity of `f(u)` on Non-Uniform Interior States (Every Connected Graph `G`).**
If `f(u) = f(v)` for `u, v ∈ (0, 1)^V` and `u` is non-uniform, then `u = v`. -/
theorem diffRatio_injective_of_nonuniform {u v : V → ℝ}
    (hu : ∀ i, 0 < u i ∧ u i < 1) (hv : ∀ i, 0 < v i ∧ v i < 1)
    (hnu : ¬ ∀ i j, u i = u j) (hf : ∀ i, G.diffRatio u i = G.diffRatio v i) :
    u = v := by
  by_contra hne
  have hpos := G.diffRatio_monotone_pairing_pos hu hv hnu hne
  have hzero : ∑ i : V, (u i - v i) * (u i * (1 - v i) + v i * (1 - u i)) *
      (G.diffRatio u i - G.diffRatio v i) = 0 :=
    Finset.sum_eq_zero (fun i _ => by rw [hf i, sub_self, mul_zero])
  linarith

/-- **Global Uniqueness of Non-Uniform Interior Equilibria (Every Connected Graph `G`, Arbitrary `ρ > 0`).**
Every connectome Fisher–KPP system with `ρ > 0` admits at most one non-uniform interior
equilibrium `u* ∈ (0, 1)^V`. -/
theorem interior_equilibrium_unique_of_nonuniform {ρ : ℝ} (hρ : 0 < ρ) {α u v : V → ℝ}
    (hu : ∀ i, 0 < u i ∧ u i < 1) (hv : ∀ i, 0 < v i ∧ v i < 1)
    (hnu : ¬ ∀ i j, u i = u j)
    (heq_u : ∀ i, G.fkppRHS ρ α u i = 0) (heq_v : ∀ i, G.fkppRHS ρ α v i = 0) :
    u = v := by
  refine G.diffRatio_injective_of_nonuniform hu hv hnu (fun i => ?_)
  have hpu : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  have hpv : logVar v i ≠ 0 := ne_of_gt (logVar_pos hv i)
  have h1 : ρ * G.diffRatio u i = α i := by
    have h0 := heq_u i
    unfold fkppRHS at h0
    unfold diffRatio
    rw [← mul_div_assoc, div_eq_iff hpu]
    linarith
  have h2 : ρ * G.diffRatio v i = α i := by
    have h0 := heq_v i
    unfold fkppRHS at h0
    unfold diffRatio
    rw [← mul_div_assoc, div_eq_iff hpv]
    linarith
  exact mul_left_cancel₀ (ne_of_gt hρ) (h1.trans h2.symm)

/-- Logit velocity `z'_i = α_i - ρ f_i(u)` along an interior state. -/
def logitVel (ρ : ℝ) (α u : V → ℝ) (i : V) : ℝ := α i - ρ * G.diffRatio u i

/-- **Global Logit-Velocity Monotonicity Pairing & Non-Repetition (Every Connected Graph `G`, Arbitrary `ρ > 0`).**
Along any non-stationary solution with `ρ > 0` and `t₁ < t₂`, if `u(t₁)` is non-uniform then
`∑_i (u_i(t₂) - u_i(t₁)) (u_i(t₂)(1 - u_i(t₁)) + u_i(t₁)(1 - u_i(t₂))) (z'_i(t₂) - z'_i(t₁)) < 0`,
and in particular `z'(t₁) ≠ z'(t₂)`. -/
theorem logit_vel_monotone_pairing_neg {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {t₁ t₂ : ℝ} (ht : t₁ < t₂) (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnonstat : ∃ t ∈ Set.Icc t₁ t₂, ∃ i, G.fkppRHS ρ α (u t) i ≠ 0)
    (hnu : ¬ ∀ i j, u t₁ i = u t₁ j) :
    ∑ i : V, (u t₂ i - u t₁ i) * (u t₂ i * (1 - u t₁ i) + u t₁ i * (1 - u t₂ i)) *
        (G.logitVel ρ α (u t₂) i - G.logitVel ρ α (u t₁) i) < 0 := by
  have hne : u t₁ ≠ u t₂ := by
    intro heq
    obtain ⟨t, htI, i, hi⟩ := hnonstat
    exact hi ((G.fkpp_no_return ht hsol heq).1 t htI i)
  have h1 := hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt ht))
  have h2 := hsol.1 t₂ (Set.right_mem_Icc.mpr (le_of_lt ht))
  have hpos := G.diffRatio_monotone_pairing_pos h1 h2 hnu hne
  have hrew : ∑ i : V, (u t₂ i - u t₁ i) * (u t₂ i * (1 - u t₁ i) + u t₁ i * (1 - u t₂ i)) *
        (G.logitVel ρ α (u t₂) i - G.logitVel ρ α (u t₁) i) =
      -ρ * ∑ i : V, (u t₁ i - u t₂ i) * (u t₁ i * (1 - u t₂ i) + u t₂ i * (1 - u t₁ i)) *
        (G.diffRatio (u t₁) i - G.diffRatio (u t₂) i) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold logitVel
    ring
  rw [hrew]
  nlinarith

theorem logit_vel_ne_of_lt {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {t₁ t₂ : ℝ} (ht : t₁ < t₂) (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    (hnonstat : ∃ t ∈ Set.Icc t₁ t₂, ∃ i, G.fkppRHS ρ α (u t) i ≠ 0)
    (hnu : ¬ ∀ i j, u t₁ i = u t₁ j) :
    ∃ i : V, G.logitVel ρ α (u t₁) i ≠ G.logitVel ρ α (u t₂) i := by
  by_contra h
  push Not at h
  have hneg := G.logit_vel_monotone_pairing_neg hρ ht hsol hnonstat hnu
  have hzero : ∑ i : V, (u t₂ i - u t₁ i) * (u t₂ i * (1 - u t₁ i) + u t₁ i * (1 - u t₂ i)) *
      (G.logitVel ρ α (u t₂) i - G.logitVel ρ α (u t₁) i) = 0 :=
    Finset.sum_eq_zero (fun i _ => by rw [h i, sub_self, mul_zero])
  linarith

/-!
## 3. Global ODE Uniqueness & Kamke–Müller Monotone Comparison (Arbitrary `ρ ≥ 0`)
-/

/-- **Global ODE Uniqueness for Connectome Fisher–KPP (Forward and Backward, Arbitrary `ρ ∈ ℝ`).**
Two interior solutions with the same `(ρ, α)` that agree at any point `t₀ ∈ [a, b]` coincide
throughout `[a, b]`. -/
theorem fkpp_eq_of_eq_at {ρ : ℝ} {α : V → ℝ} {u v : ℝ → V → ℝ} {a b t₀ : ℝ}
    (ht₀ : t₀ ∈ Set.Icc a b)
    (hsol_u : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hsol_v : G.IsFKPPSolution ρ α v (Set.Icc a b))
    (heq : u t₀ = v t₀) :
    ∀ t ∈ Set.Icc a b, u t = v t := by
  -- Choose uniform linear Lipschitz constant `K > 0` for the squared norm `N(t) = ∑_i (u_i - v_i)^2`
  let K : ℝ := 2 * (|ρ| * (∑ i : V, 2 * G.deg i) + ∑ i : V, |α i| + 1)
  have hK_pos : 0 < K := by
    have h1 : 0 ≤ ∑ i : V, 2 * G.deg i := Finset.sum_nonneg (fun i _ => by linarith [G.deg_nonneg i])
    have h2 : 0 ≤ ∑ i : V, |α i| := Finset.sum_nonneg (fun i _ => abs_nonneg _)
    have h3 : 0 ≤ |ρ| * (∑ i : V, 2 * G.deg i) := mul_nonneg (abs_nonneg _) h1
    dsimp only [K]; linarith
  let N : ℝ → ℝ := fun t => ∑ i : V, (u t i - v t i) ^ 2
  have hN_nn : ∀ t, 0 ≤ N t := fun t => Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hN_t0 : N t₀ = 0 := Finset.sum_eq_zero (fun i _ => by rw [heq, sub_self]; ring)
  -- Derivative of `N(t)` and bound `|N'(t)| ≤ K * N(t)`
  have hN_deriv : ∀ t ∈ Set.Icc a b,
      HasDerivAt N (∑ i : V, 2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)) t := by
    intro t ht
    have hterm : ∀ i ∈ (Finset.univ : Finset V),
        HasDerivAt (fun s => (u s i - v s i) ^ 2)
          (2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)) t := by
      intro i _
      have hdiff : HasDerivAt (fun s => u s i - v s i)
          (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i) t := (hsol_u.2 t ht i).sub (hsol_v.2 t ht i)
      have hd : HasDerivAt (fun s => (u s i - v s i) ^ 2)
          ((2 : ℕ) * (u t i - v t i) ^ (2 - 1) *
            (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)) t := hdiff.pow 2
      have hval : (2 : ℕ) * (u t i - v t i) ^ (2 - 1) *
          (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i) =
          2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i) := by
        norm_num
      rwa [hval] at hd
    simpa [N] using HasDerivAt.fun_sum hterm
  have hN_bound : ∀ t ∈ Set.Icc a b,
      |∑ i : V, 2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)| ≤ K * N t := by
    intro t ht
    set d : V → ℝ := fun i => u t i - v t i
    have hduv : ∀ i, G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i =
        -ρ * G.lap d i + α i * (1 - u t i - v t i) * d i := by
      intro i
      have hlap_d : G.lap d i = G.lap (u t) i - G.lap (v t) i := by
        unfold lap; rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun j _ => by dsimp only [d]; ring)
      unfold fkppRHS logVar
      rw [hlap_d]; dsimp only [d]; ring
    have hrew : ∑ i : V, 2 * d i * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i) =
        (-2 * ρ) * (∑ i : V, d i * G.lap d i) +
        ∑ i : V, 2 * α i * (1 - u t i - v t i) * (d i) ^ 2 := by
      have h1 : ∀ i, 2 * d i * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i) =
          (-2 * ρ) * (d i * G.lap d i) + 2 * α i * (1 - u t i - v t i) * (d i) ^ 2 := by
        intro i; rw [hduv i]; ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hrew]
    -- Bound Laplacian term: `0 ≤ ∑_i d_i (L d)_i = (1/2) ∑_{i,j} W_{ij} (d_i - d_j)^2 ≤ (∑_i 2 d_i_deg) * N t`
    have hlap_abs : |(-2 * ρ) * ∑ i : V, d i * G.lap d i| ≤
        2 * |ρ| * (∑ i : V, 2 * G.deg i) * N t := by
      have hquad_nn : 0 ≤ ∑ i : V, d i * G.lap d i := by
        rw [G.lap_quad_form]
        exact mul_nonneg (by norm_num) (Finset.sum_nonneg (fun i _ =>
          Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i j) (sq_nonneg _))))
      have hquad_le : ∑ i : V, d i * G.lap d i ≤ (∑ i : V, 2 * G.deg i) * N t := by
        rw [G.lap_quad_form]
        have hstep : ∑ i : V, ∑ j : V, G.W i j * (d i - d j) ^ 2 ≤
            2 * ∑ i : V, 2 * G.deg i * N t := by
          have hsq : ∀ i j, G.W i j * (d i - d j) ^ 2 ≤ 2 * G.W i j * ((d i) ^ 2 + (d j) ^ 2) := by
            intro i j
            have : (d i - d j) ^ 2 ≤ 2 * ((d i) ^ 2 + (d j) ^ 2) := by nlinarith [sq_nonneg (d i + d j)]
            nlinarith [G.W_nonneg i j]
          calc ∑ i : V, ∑ j : V, G.W i j * (d i - d j) ^ 2
              ≤ ∑ i : V, ∑ j : V, 2 * G.W i j * ((d i) ^ 2 + (d j) ^ 2) :=
                Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => hsq i j))
            _ ≤ ∑ i : V, ∑ j : V, 2 * G.W i j * (2 * N t) := by
                refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => ?_))
                have hdi : (d i) ^ 2 ≤ N t :=
                  Finset.single_le_sum (f := fun k => (d k) ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
                have hdj : (d j) ^ 2 ≤ N t :=
                  Finset.single_le_sum (f := fun k => (d k) ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ j)
                nlinarith [G.W_nonneg i j]
            _ = 2 * ∑ i : V, 2 * G.deg i * N t := by
                have : ∀ i, ∑ j : V, 2 * G.W i j * (2 * N t) = 2 * (2 * G.deg i * N t) := by
                  intro i; unfold deg
                  have h1 : ∀ j : V, 2 * G.W i j * (2 * N t) = (4 * N t) * G.W i j := fun j => by ring
                  simp_rw [h1, ← Finset.mul_sum]; ring
                simp_rw [this, ← Finset.mul_sum]
        rw [← Finset.sum_mul] at hstep
        linarith
      rw [abs_mul, abs_of_nonneg hquad_nn, show |-2 * ρ| = 2 * |ρ| by rw [abs_mul]; norm_num]
      have := mul_le_mul_of_nonneg_left hquad_le (show 0 ≤ 2 * |ρ| by positivity)
      linarith
    -- Bound reaction term: `|∑_i 2 α_i (1 - u_i - v_i) d_i^2| ≤ 2 (∑_i |α_i|) N t`
    have hreac_abs : |∑ i : V, 2 * α i * (1 - u t i - v t i) * (d i) ^ 2| ≤
        2 * (∑ i : V, |α i|) * N t := by
      calc |∑ i : V, 2 * α i * (1 - u t i - v t i) * (d i) ^ 2|
          ≤ ∑ i : V, |2 * α i * (1 - u t i - v t i) * (d i) ^ 2| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i : V, 2 * |α i| * N t := by
            refine Finset.sum_le_sum (fun i _ => ?_)
            have h1uv : |1 - u t i - v t i| ≤ 1 := by
              rw [abs_le]
              constructor <;> linarith [(hsol_u.1 t ht i).1, (hsol_u.1 t ht i).2,
                (hsol_v.1 t ht i).1, (hsol_v.1 t ht i).2]
            have hdi : (d i) ^ 2 ≤ N t :=
              Finset.single_le_sum (f := fun k => (d k) ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
            rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg (d i))]
            have h2abs : |(2 : ℝ)| = 2 := by norm_num
            rw [h2abs]
            have hstep1 : 2 * |α i| * |1 - u t i - v t i| ≤ 2 * |α i| := by
              nlinarith [abs_nonneg (α i)]
            calc 2 * |α i| * |1 - u t i - v t i| * (d i) ^ 2
                ≤ 2 * |α i| * (d i) ^ 2 := mul_le_mul_of_nonneg_right hstep1 (sq_nonneg _)
              _ ≤ 2 * |α i| * N t := mul_le_mul_of_nonneg_left hdi (by positivity)
        _ = 2 * (∑ i : V, |α i|) * N t := by
            rw [← Finset.sum_mul, ← Finset.mul_sum]
    have htri := abs_add_le ((-2 * ρ) * ∑ i : V, d i * G.lap d i)
      (∑ i : V, 2 * α i * (1 - u t i - v t i) * (d i) ^ 2)
    have hK_eq : K * N t = 2 * |ρ| * (∑ i : V, 2 * G.deg i) * N t +
        2 * (∑ i : V, |α i|) * N t + 2 * N t := by dsimp only [K]; ring
    linarith [hN_nn t]
  -- Forward Grönwall on `[t₀, b]` via `exp(-K * t) * N(t)` antitone
  have hfwd : ∀ t ∈ Set.Icc t₀ b, N t = 0 := by
    let g : ℝ → ℝ := fun t => Real.exp (-K * t) * N t
    have hg_deriv : ∀ t ∈ Set.Icc t₀ b,
        HasDerivAt g (Real.exp (-K * t) *
          ((∑ i : V, 2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)) - K * N t)) t := by
      intro t ht
      have htI : t ∈ Set.Icc a b := ⟨le_trans ht₀.1 ht.1, ht.2⟩
      have he : HasDerivAt (fun s => Real.exp (-K * s)) (Real.exp (-K * t) * (-K)) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul (-K)).exp
      convert he.mul (hN_deriv t htI) using 1; ring
    have hanti : AntitoneOn g (Set.Icc t₀ b) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc t₀ b)
        (fun t ht => (hg_deriv t ht).continuousAt.continuousWithinAt)
        (fun t ht => (hg_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
        (fun t ht => ?_)
      have htI : t ∈ Set.Icc a b := ⟨le_trans ht₀.1 (interior_subset ht).1, (interior_subset ht).2⟩
      rw [(hg_deriv t (interior_subset ht)).deriv]
      have hb := (abs_le.mp (hN_bound t htI)).2
      exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt (Real.exp_pos _)) (by linarith)
    intro t ht
    have hle := hanti (Set.left_mem_Icc.mpr (le_trans ht.1 ht.2)) ht ht.1
    dsimp only [g] at hle
    rw [hN_t0, mul_zero] at hle
    have hNle : N t ≤ 0 := nonpos_of_mul_nonpos_right hle (Real.exp_pos _)
    exact le_antisymm hNle (hN_nn t)
  -- Backward Grönwall on `[a, t₀]` via `exp(K * t) * N(t)` monotone
  have hbwd : ∀ t ∈ Set.Icc a t₀, N t = 0 := by
    let g : ℝ → ℝ := fun t => Real.exp (K * t) * N t
    have hg_deriv : ∀ t ∈ Set.Icc a t₀,
        HasDerivAt g (Real.exp (K * t) *
          ((∑ i : V, 2 * (u t i - v t i) * (G.fkppRHS ρ α (u t) i - G.fkppRHS ρ α (v t) i)) + K * N t)) t := by
      intro t ht
      have htI : t ∈ Set.Icc a b := ⟨ht.1, le_trans ht.2 ht₀.2⟩
      have he : HasDerivAt (fun s => Real.exp (K * s)) (Real.exp (K * t) * K) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul K).exp
      convert he.mul (hN_deriv t htI) using 1; ring
    have hmono : MonotoneOn g (Set.Icc a t₀) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc a t₀)
        (fun t ht => (hg_deriv t ht).continuousAt.continuousWithinAt)
        (fun t ht => (hg_deriv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
        (fun t ht => ?_)
      have htI : t ∈ Set.Icc a b := ⟨(interior_subset ht).1, le_trans (interior_subset ht).2 ht₀.2⟩
      rw [(hg_deriv t (interior_subset ht)).deriv]
      have hb := (abs_le.mp (hN_bound t htI)).1
      exact mul_nonneg (le_of_lt (Real.exp_pos _)) (by linarith)
    intro t ht
    have hle := hmono ht (Set.right_mem_Icc.mpr (le_trans ht.1 ht.2)) ht.2
    dsimp only [g] at hle
    rw [hN_t0, mul_zero] at hle
    have hNle : N t ≤ 0 := nonpos_of_mul_nonpos_right hle (Real.exp_pos _)
    exact le_antisymm hNle (hN_nn t)
  intro t ht
  have hNt0 : N t = 0 := by
    rcases le_total t t₀ with hle | hge
    · exact hbwd t ⟨ht.1, hle⟩
    · exact hfwd t ⟨hge, ht.2⟩
  funext i
  have hsq := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg _)).mp hNt0 i (Finset.mem_univ i)
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)

/-- If both `u(t₀)` and `α` are spatially uniform at any single point `t₀ ∈ [a, b]`, then
`u(t)` is spatially uniform throughout `[a, b]`. -/
theorem uniform_on_Icc_of_uniform_at [Nonempty V] {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {a b t₀ : ℝ}
    (ht₀ : t₀ ∈ Set.Icc a b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hu_unif : ∀ i j, u t₀ i = u t₀ j) (hα_unif : ∀ i j, α i = α j) :
    ∀ t ∈ Set.Icc a b, ∀ i j, u t i = u t j := by
  obtain ⟨v₀⟩ := ‹Nonempty V›
  let z₀ : ℝ := logit (u t₀ v₀)
  let c : ℝ := α v₀
  let v : ℝ → V → ℝ := fun t _ => sigmoid (z₀ + c * (t - t₀))
  have hsol_v : G.IsFKPPSolution ρ α v (Set.Icc a b) := by
    refine ⟨fun t _ _ => sigmoid_mem_Ioo _, fun t _ i => ?_⟩
    have hlin : HasDerivAt (fun s => z₀ + c * (s - t₀)) c t := by
      have h1 : HasDerivAt (fun s => s - t₀) 1 t := (hasDerivAt_id t).sub_const t₀
      simpa using (h1.const_mul c).const_add z₀
    have hcomp := (hasDerivAt_sigmoid (z₀ + c * (t - t₀))).comp t hlin
    have hlap0 : G.lap (v t) i = 0 := G.lap_const _ i
    have hαi : α i = c := hα_unif i v₀
    have hfun : (sigmoid ∘ fun s => z₀ + c * (s - t₀)) = fun s => v s i := rfl
    have hval : sigmoid (z₀ + c * (t - t₀)) * (1 - sigmoid (z₀ + c * (t - t₀))) * c =
        G.fkppRHS ρ α (v t) i := by
      unfold fkppRHS logVar; rw [hlap0, hαi]; dsimp only [v]; ring
    rw [hfun, hval] at hcomp
    exact hcomp
  have heq0 : u t₀ = v t₀ := by
    funext i
    rw [hu_unif i v₀]
    dsimp only [v, z₀]
    rw [sub_self, mul_zero, add_zero, sigmoid_logit (hsol.1 t₀ ht₀ v₀).1 (hsol.1 t₀ ht₀ v₀).2]
  have huv := G.fkpp_eq_of_eq_at ht₀ hsol hsol_v heq0
  intro t ht i j
  rw [huv t ht]

/-- **Global Kamke–Müller Monotone Comparison Principle (Every Graph `G`, Arbitrary `ρ ≥ 0`).**
If `u` solves `(ρ, α₁)` and `v` solves `(ρ, α₂)` on `[a, b]` with `ρ ≥ 0`, `α₁ ≤ α₂`, and
`u(a) ≤ v(a)`, then `u(t) ≤ v(t)` componentwise for all `t ∈ [a, b]`. -/
theorem fkpp_comparison_of_le_alpha [Nonempty V] {ρ : ℝ} (hρ : 0 ≤ ρ)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {a b : ℝ} (hab : a ≤ b)
    (hsol_u : G.IsFKPPSolution ρ α₁ u (Set.Icc a b))
    (hsol_v : G.IsFKPPSolution ρ α₂ v (Set.Icc a b))
    (hα : ∀ i, α₁ i ≤ α₂ i) (hinit : ∀ i, u a i ≤ v a i) :
    ∀ t ∈ Set.Icc a b, ∀ i : V, u t i ≤ v t i := by
  let K : ℝ := (∑ i : V, |α₂ i|) + 1
  have hK_gt : ∀ i, |α₂ i| < K := by
    intro i
    have hle : |α₂ i| ≤ ∑ j : V, |α₂ j| :=
      Finset.single_le_sum (f := fun j => |α₂ j|) (fun j _ => abs_nonneg _) (Finset.mem_univ i)
    dsimp only [K]; linarith
  -- Show `e^{-K t} (u t i - v t i) ≤ ε + ε (t - a)` for every `ε > 0`
  have hpert : ∀ ε > 0, ∀ t ∈ Set.Icc a b, ∀ i : V,
      Real.exp (-K * t) * (u t i - v t i) ≤ ε + ε * (t - a) := by
    intro ε hε
    let h : V → ℝ → ℝ := fun i t => Real.exp (-K * t) * (u t i - v t i) - ε - ε * (t - a)
    let F : ℝ → ℝ := fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => h i t)
    have hh_deriv : ∀ i, ∀ t ∈ Set.Icc a b,
        HasDerivAt (h i)
          (Real.exp (-K * t) *
            ((G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i) - K * (u t i - v t i)) - ε) t := by
      intro i t ht
      have he : HasDerivAt (fun s => Real.exp (-K * s)) (Real.exp (-K * t) * (-K)) t := by
        simpa [mul_comm] using ((hasDerivAt_id t).const_mul (-K)).exp
      have hd : HasDerivAt (fun s => u s i - v s i)
          (G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i) t := (hsol_u.2 t ht i).sub (hsol_v.2 t ht i)
      have hprod : HasDerivAt (fun s => Real.exp (-K * s) * (u s i - v s i))
          (Real.exp (-K * t) * (-K) * (u t i - v t i) +
            Real.exp (-K * t) * (G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i)) t := he.mul hd
      have hlin : HasDerivAt (fun s => ε * (s - a)) ε t := by
        simpa using ((hasDerivAt_id t).sub_const a).const_mul ε
      have hcomb : HasDerivAt (h i)
          ((Real.exp (-K * t) * (-K) * (u t i - v t i) +
            Real.exp (-K * t) * (G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i)) - ε) t :=
        (hprod.sub_const ε).sub hlin
      have hval : (Real.exp (-K * t) * (-K) * (u t i - v t i) +
          Real.exp (-K * t) * (G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i)) - ε =
          Real.exp (-K * t) *
            ((G.fkppRHS ρ α₁ (u t) i - G.fkppRHS ρ α₂ (v t) i) - K * (u t i - v t i)) - ε := by ring
      rwa [hval] at hcomb
    have hF_cont : ContinuousOn F (Set.Icc a b) :=
      continuousOn_sup'_univ (fun i t ht => (hh_deriv i t ht).continuousAt.continuousWithinAt)
    have hFa_neg : F a < 0 := by
      rw [Finset.sup'_lt_iff]
      intro i _
      dsimp only [h]
      have hle : Real.exp (-K * a) * (u a i - v a i) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (le_of_lt (Real.exp_pos _)) (sub_nonpos.mpr (hinit i))
      linarith
    by_contra hnot
    push Not at hnot
    obtain ⟨t₁, ht₁, i₁, hi₁⟩ := hnot
    have hFt₁ : 0 ≤ F t₁ := by
      have hle : h i₁ t₁ ≤ F t₁ := Finset.le_sup' (f := fun j => h j t₁) (Finset.mem_univ i₁)
      dsimp only [h] at hle; linarith
    obtain ⟨tstar, hts_Ioc, hFts0, hFlt⟩ := exists_first_nonneg hab hF_cont hFa_neg ⟨t₁, ht₁, hFt₁⟩
    have hts_Icc : tstar ∈ Set.Icc a b := ⟨le_of_lt hts_Ioc.1, hts_Ioc.2⟩
    -- Pick `i₀` attaining `h i₀ tstar = F tstar = 0`
    obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => h i tstar) Finset.univ_nonempty
    have hi₀_eq : h i₀ tstar = 0 := by
      have hle1 : h i₀ tstar ≤ F tstar := Finset.le_sup' (f := fun j => h j tstar) (Finset.mem_univ i₀)
      have hle2 : F tstar ≤ h i₀ tstar := Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)
      linarith [le_antisymm hle1 hle2]
    -- Left derivative gives `(h i₀)'(tstar) ≥ 0`
    have hd_nonneg : 0 ≤ Real.exp (-K * tstar) *
        ((G.fkppRHS ρ α₁ (u tstar) i₀ - G.fkppRHS ρ α₂ (v tstar) i₀) -
          K * (u tstar i₀ - v tstar i₀)) - ε := by
      refine hasDerivAt_nonneg_of_lt_left hts_Ioc.1 (hh_deriv i₀ tstar hts_Icc) (fun s hs => ?_)
      have h1 : h i₀ s ≤ F s := Finset.le_sup' (f := fun j => h j s) (Finset.mem_univ i₀)
      have h2 : F s < 0 := hFlt s hs
      linarith
    -- Yet the cooperative PDE right-hand side is strictly negative at `tstar`!
    have hu_gt_v : 0 < u tstar i₀ - v tstar i₀ := by
      have hpos_rhs : 0 < ε + ε * (tstar - a) := by nlinarith [hts_Ioc.1]
      have hval : Real.exp (-K * tstar) * (u tstar i₀ - v tstar i₀) = ε + ε * (tstar - a) := by
        dsimp only [h] at hi₀_eq; linarith
      exact pos_of_mul_pos_right (by linarith) (le_of_lt (Real.exp_pos _))
    have hdiff_max : ∀ j : V, u tstar j - v tstar j ≤ u tstar i₀ - v tstar i₀ := by
      intro j
      have hj : h j tstar ≤ h i₀ tstar := hi₀_max j (Finset.mem_univ j)
      dsimp only [h] at hj
      have hm : Real.exp (-K * tstar) * (u tstar j - v tstar j) ≤
          Real.exp (-K * tstar) * (u tstar i₀ - v tstar i₀) := by linarith
      exact le_of_mul_le_mul_left hm (Real.exp_pos _)
    have hlap_nn : 0 ≤ G.lap (fun j => u tstar j - v tstar j) i₀ := by
      unfold lap
      refine Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i₀ j) (sub_nonneg.mpr (hdiff_max j)))
    have hrhs_decomp : G.fkppRHS ρ α₁ (u tstar) i₀ - G.fkppRHS ρ α₂ (v tstar) i₀ -
        K * (u tstar i₀ - v tstar i₀) =
        -ρ * G.lap (fun j => u tstar j - v tstar j) i₀ +
        (α₂ i₀ * (1 - u tstar i₀ - v tstar i₀) - K) * (u tstar i₀ - v tstar i₀) +
        (α₁ i₀ - α₂ i₀) * logVar (u tstar) i₀ := by
      have hlap_sub : G.lap (fun j => u tstar j - v tstar j) i₀ = G.lap (u tstar) i₀ - G.lap (v tstar) i₀ := by
        unfold lap; rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun j _ => by ring)
      unfold fkppRHS logVar
      rw [hlap_sub]; ring
    have hterm1 : -ρ * G.lap (fun j => u tstar j - v tstar j) i₀ ≤ 0 := by nlinarith
    have hterm2 : (α₂ i₀ * (1 - u tstar i₀ - v tstar i₀) - K) * (u tstar i₀ - v tstar i₀) < 0 := by
      have h1uv : |1 - u tstar i₀ - v tstar i₀| ≤ 1 := by
        rw [abs_le]; constructor <;> linarith [(hsol_u.1 tstar hts_Icc i₀).1,
          (hsol_u.1 tstar hts_Icc i₀).2, (hsol_v.1 tstar hts_Icc i₀).1, (hsol_v.1 tstar hts_Icc i₀).2]
      have habs : α₂ i₀ * (1 - u tstar i₀ - v tstar i₀) ≤ |α₂ i₀| := by
        have hle := le_abs_self (α₂ i₀ * (1 - u tstar i₀ - v tstar i₀))
        rw [abs_mul] at hle
        nlinarith [abs_nonneg (α₂ i₀)]
      have hneg : α₂ i₀ * (1 - u tstar i₀ - v tstar i₀) - K < 0 := by linarith [hK_gt i₀]
      exact mul_neg_of_neg_of_pos hneg hu_gt_v
    have hterm3 : (α₁ i₀ - α₂ i₀) * logVar (u tstar) i₀ ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hα i₀)) (le_of_lt (logVar_pos (hsol_u.1 tstar hts_Icc) i₀))
    have htot_neg : G.fkppRHS ρ α₁ (u tstar) i₀ - G.fkppRHS ρ α₂ (v tstar) i₀ -
        K * (u tstar i₀ - v tstar i₀) < 0 := by linarith
    have hexp_neg : Real.exp (-K * tstar) *
        ((G.fkppRHS ρ α₁ (u tstar) i₀ - G.fkppRHS ρ α₂ (v tstar) i₀) -
          K * (u tstar i₀ - v tstar i₀)) < 0 := mul_neg_of_pos_of_neg (Real.exp_pos _) htot_neg
    linarith
  -- Let `ε → 0⁺`
  intro t ht i
  have hle0 : Real.exp (-K * t) * (u t i - v t i) ≤ 0 := by
    by_contra hpos
    push Not at hpos
    let D : ℝ := 1 + (t - a)
    have hD : 0 < D := by dsimp only [D]; linarith [ht.1]
    let ε : ℝ := (Real.exp (-K * t) * (u t i - v t i)) / (2 * D)
    have hε : 0 < ε := div_pos hpos (by linarith)
    have hb := hpert ε hε t ht i
    have hval : ε + ε * (t - a) = (Real.exp (-K * t) * (u t i - v t i)) / 2 := by
      dsimp only [ε, D]
      have hDne : 1 + (t - a) ≠ 0 := ne_of_gt hD
      field_simp [hDne]
    linarith
  have hsub : u t i - v t i ≤ 0 := nonpos_of_mul_nonpos_right hle0 (Real.exp_pos _)
  linarith

/-- **Global Fixed-`ρ` `m = 2` Uniqueness for Ordered Vulnerabilities (Every Graph `G`, Arbitrary `ρ ≥ 0`).**
If `u` and `v` share the same `ρ ≥ 0`, agree at `t₁` and `t₂` (`t₁ < t₂`), and satisfy `α₁ ≤ α₂`,
then `α₁ = α₂`. -/
theorem fixed_rho_m2_unique_of_le_alpha [Nonempty V] {ρ : ℝ} (hρ : 0 ≤ ρ)
    {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ α₂ v (Set.Icc t₁ t₂))
    (hα : ∀ i, α₁ i ≤ α₂ i)
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂) :
    α₁ = α₂ := by
  have hcmp := G.fkpp_comparison_of_le_alpha hρ (le_of_lt ht) hsol_u hsol_v hα
    (fun i => le_of_eq (congr_fun heq1 i))
  funext i
  have ht2I : t₂ ∈ Set.Icc t₁ t₂ := Set.right_mem_Icc.mpr (le_of_lt ht)
  have hd : HasDerivAt (fun s => v s i - u s i)
      (G.fkppRHS ρ α₂ (v t₂) i - G.fkppRHS ρ α₁ (u t₂) i) t₂ :=
    (hsol_v.2 t₂ ht2I i).sub (hsol_u.2 t₂ ht2I i)
  have hnonpos : G.fkppRHS ρ α₂ (v t₂) i - G.fkppRHS ρ α₁ (u t₂) i ≤ 0 := by
    refine hasDerivAt_nonpos_of_ge_left ht hd (fun s hs => ?_)
    have h0 : v t₂ i - u t₂ i = 0 := by rw [heq2, sub_self]
    rw [h0]
    exact sub_nonneg.mpr (hcmp s ⟨hs.1, le_of_lt hs.2⟩ i)
  have hrhs_eq : G.fkppRHS ρ α₂ (v t₂) i - G.fkppRHS ρ α₁ (u t₂) i =
      (α₂ i - α₁ i) * logVar (u t₂) i := by
    rw [← heq2]; unfold fkppRHS logVar; ring
  rw [hrhs_eq] at hnonpos
  have hp := logVar_pos (hsol_u.1 t₂ ht2I) i
  have hle : α₂ i ≤ α₁ i := by nlinarith
  exact le_antisymm (hα i) hle

/-- **Unconditional Arbitrary-`ρ` Global Fixed-`ρ` `m = 2` Uniqueness on `K₂`.**
On a 2-node connectome `K₂` (`V = Fin 2`) with ANY `ρ ≥ 0`, ANY `t₁ < t₂`, and ANY
unrestricted `α₁, α₂ ∈ ℝ²`, agreement at two snapshots `u(t₁) = v(t₁)` and `u(t₂) = v(t₂)`
uniquely determines `α₁ = α₂`. -/
theorem fixed_rho_m2_unique_K2 (G : ConnectomeGraph (Fin 2)) {ρ : ℝ} (hρ : 0 ≤ ρ)
    {α₁ α₂ : Fin 2 → ℝ} {u v : ℝ → Fin 2 → ℝ} {t₁ t₂ : ℝ} (ht : t₁ < t₂)
    (hsol_u : G.IsFKPPSolution ρ α₁ u (Set.Icc t₁ t₂))
    (hsol_v : G.IsFKPPSolution ρ α₂ v (Set.Icc t₁ t₂))
    (heq1 : u t₁ = v t₁) (heq2 : u t₂ = v t₂) :
    α₁ = α₂ := by
  -- Helper handling the opposite-sign case `α₁ 0 > α₂ 0` and `α₁ 1 < α₂ 1`
  have hopp : ∀ (a₁ a₂ : Fin 2 → ℝ) (x y : ℝ → Fin 2 → ℝ),
      G.IsFKPPSolution ρ a₁ x (Set.Icc t₁ t₂) →
      G.IsFKPPSolution ρ a₂ y (Set.Icc t₁ t₂) →
      x t₁ = y t₁ → x t₂ = y t₂ →
      a₂ 0 < a₁ 0 → a₁ 1 < a₂ 1 → False := by
    intro a₁ a₂ x y hx hy hxy1 hxy2 h0 h1
    let d : ℝ → Fin 2 → ℝ := fun t i => x t i - y t i
    have ht1I : t₁ ∈ Set.Icc t₁ t₂ := Set.left_mem_Icc.mpr (le_of_lt ht)
    have ht2I : t₂ ∈ Set.Icc t₁ t₂ := Set.right_mem_Icc.mpr (le_of_lt ht)
    have hd_deriv : ∀ t ∈ Set.Icc t₁ t₂, ∀ i,
        HasDerivAt (fun s => d s i) (G.fkppRHS ρ a₁ (x t) i - G.fkppRHS ρ a₂ (y t) i) t :=
      fun t htI i => (hx.2 t htI i).sub (hy.2 t htI i)
    -- At `t₁` and `t₂`, `d = 0` so `d'_i = (a₁ i - a₂ i) * logVar(x) i`
    have hd1_0 : HasDerivAt (fun s => d s 0) ((a₁ 0 - a₂ 0) * logVar (x t₁) 0) t₁ := by
      have h := hd_deriv t₁ ht1I 0
      convert h using 1; rw [← hxy1]; unfold fkppRHS logVar; ring
    have hd2_0 : HasDerivAt (fun s => d s 0) ((a₁ 0 - a₂ 0) * logVar (x t₂) 0) t₂ := by
      have h := hd_deriv t₂ ht2I 0
      convert h using 1; rw [← hxy2]; unfold fkppRHS logVar; ring
    have hd2_1 : HasDerivAt (fun s => d s 1) ((a₁ 1 - a₂ 1) * logVar (x t₂) 1) t₂ := by
      have h := hd_deriv t₂ ht2I 1
      convert h using 1; rw [← hxy2]; unfold fkppRHS logVar; ring
    -- Near `t₁⁺`: `d s 0 > 0`
    obtain ⟨δ₁, hδ₁, hpos1⟩ := eventually_pos_right_of_hasDerivAt_pos
      (show d t₁ 0 = 0 by simp [d, hxy1]) hd1_0
      (mul_pos (sub_pos.mpr h0) (logVar_pos (hx.1 t₁ ht1I) 0))
    -- Near `t₂⁻`: `d s 0 < 0` and `d s 1 > 0`
    obtain ⟨δ₂a, hδ₂a, hneg2⟩ := eventually_neg_left_of_hasDerivAt_pos
      (show d t₂ 0 = 0 by simp [d, hxy2]) hd2_0
      (mul_pos (sub_pos.mpr h0) (logVar_pos (hx.1 t₂ ht2I) 0))
    obtain ⟨δ₂b, hδ₂b, hpos2⟩ := eventually_pos_left_of_hasDerivAt_neg
      (show d t₂ 1 = 0 by simp [d, hxy2]) hd2_1
      (mul_neg_of_neg_of_pos (sub_neg.mpr h1) (logVar_pos (hx.1 t₂ ht2I) 1))
    -- Last time `t* ∈ (t₁, t₂)` where `d s 0 ≥ 0 ∨ d s 1 ≤ 0`
    let S : Set ℝ := {s | s ∈ Set.Icc t₁ t₂ ∧ s < t₂ ∧ (0 ≤ d s 0 ∨ d s 1 ≤ 0)}
    have hSne : S.Nonempty := ⟨t₁, ht1I, ht, Or.inl (by simp [d, hxy1])⟩
    have hSbdd : BddAbove S := ⟨t₂, fun s hs => hs.1.2⟩
    let tstar : ℝ := sSup S
    -- `t₁ < t*` because `t₁ + min(δ₁/2, (t₂ - t₁)/2) ∈ S`
    have htstar_gt : t₁ < tstar := by
      let s₁ : ℝ := t₁ + min (δ₁ / 2) ((t₂ - t₁) / 2)
      have hs1_gt : t₁ < s₁ := by dsimp only [s₁]; linarith [lt_min (half_pos hδ₁) (half_pos (sub_pos.mpr ht))]
      have hs1_lt2 : s₁ < t₂ := by
        have hle : min (δ₁ / 2) ((t₂ - t₁) / 2) ≤ (t₂ - t₁) / 2 := min_le_right _ _
        dsimp only [s₁]; linarith
      have hs1_ltδ : s₁ < t₁ + δ₁ := by
        have hle : min (δ₁ / 2) ((t₂ - t₁) / 2) ≤ δ₁ / 2 := min_le_left _ _
        dsimp only [s₁]; linarith
      have hs1S : s₁ ∈ S := ⟨⟨le_of_lt hs1_gt, le_of_lt hs1_lt2⟩, hs1_lt2,
        Or.inl (le_of_lt (hpos1 s₁ ⟨hs1_gt, hs1_ltδ⟩))⟩
      exact lt_of_lt_of_le hs1_gt (le_csSup hSbdd hs1S)
    -- `t* < t₂` because `S` contains no points in `(t₂ - min(δ₂a, δ₂b), t₂)`
    let δ₂ : ℝ := min (min δ₂a δ₂b) (t₂ - t₁)
    have hδ₂ : 0 < δ₂ := lt_min (lt_min hδ₂a hδ₂b) (sub_pos.mpr ht)
    have htstar_le_gap : tstar ≤ t₂ - δ₂ := by
      refine csSup_le hSne (fun s hs => ?_)
      by_contra hgt
      push Not at hgt
      have hsa : s ∈ Set.Ioo (t₂ - δ₂a) t₂ := ⟨by linarith [min_le_left δ₂a δ₂b, min_le_left (min δ₂a δ₂b) (t₂ - t₁)], hs.2.1⟩
      have hsb : s ∈ Set.Ioo (t₂ - δ₂b) t₂ := ⟨by linarith [min_le_right δ₂a δ₂b, min_le_left (min δ₂a δ₂b) (t₂ - t₁)], hs.2.1⟩
      rcases hs.2.2 with hge0 | hle1
      · linarith [hneg2 s hsa]
      · linarith [hpos2 s hsb]
    have htstar_lt2 : tstar < t₂ := by linarith
    have htsI : tstar ∈ Set.Icc t₁ t₂ := ⟨le_of_lt htstar_gt, le_of_lt htstar_lt2⟩
    -- On `(t*, t₂)`, `d s 0 < 0` and `d s 1 > 0`
    have hon_right : ∀ s ∈ Set.Ioo tstar t₂, d s 0 < 0 ∧ 0 < d s 1 := by
      intro s hs
      have hnotS : s ∉ S := fun hsS => by linarith [le_csSup hSbdd hsS, hs.1]
      have hsI : s ∈ Set.Icc t₁ t₂ := ⟨le_of_lt (lt_trans htstar_gt hs.1), le_of_lt hs.2⟩
      by_contra hbad
      push Not at hbad
      by_cases h0s : d s 0 < 0
      · exact hnotS ⟨hsI, hs.2, Or.inr (hbad h0s)⟩
      · exact hnotS ⟨hsI, hs.2, Or.inl (not_lt.mp h0s)⟩
    have hc0 : ContinuousOn (fun s => d s 0) (Set.Icc t₁ t₂) :=
      fun s hs => (hd_deriv s hs 0).continuousAt.continuousWithinAt
    have hc1 : ContinuousOn (fun s => d s 1) (Set.Icc t₁ t₂) :=
      fun s hs => (hd_deriv s hs 1).continuousAt.continuousWithinAt
    -- By right continuity at `t*`, `d t* 0 ≤ 0` and `0 ≤ d t* 1`
    have hd0_le : d tstar 0 ≤ 0 := by
      by_contra hpos; push Not at hpos
      have hev := (hc0 tstar htsI).eventually (Ioi_mem_nhds hpos)
      rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
      obtain ⟨δ, hδ, hprop⟩ := hev
      let s := tstar + min (δ / 2) ((t₂ - tstar) / 2)
      have hs_gt : tstar < s := by dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr htstar_lt2))]
      have hs_lt : s < t₂ := by dsimp only [s]; linarith [min_le_right (δ / 2) ((t₂ - tstar) / 2)]
      have hs_dist : dist s tstar < δ := by
        rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hs_gt)]
        dsimp only [s]; linarith [min_le_left (δ / 2) ((t₂ - tstar) / 2)]
      have hFs := hprop hs_dist ⟨le_of_lt (lt_trans htstar_gt hs_gt), le_of_lt hs_lt⟩
      linarith [(hon_right s ⟨hs_gt, hs_lt⟩).1]
    have hd1_ge : 0 ≤ d tstar 1 := by
      by_contra hneg; push Not at hneg
      have hev := (hc1 tstar htsI).eventually (Iio_mem_nhds hneg)
      rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
      obtain ⟨δ, hδ, hprop⟩ := hev
      let s := tstar + min (δ / 2) ((t₂ - tstar) / 2)
      have hs_gt : tstar < s := by dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr htstar_lt2))]
      have hs_lt : s < t₂ := by dsimp only [s]; linarith [min_le_right (δ / 2) ((t₂ - tstar) / 2)]
      have hs_dist : dist s tstar < δ := by
        rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hs_gt)]
        dsimp only [s]; linarith [min_le_left (δ / 2) ((t₂ - tstar) / 2)]
      have hFs := hprop hs_dist ⟨le_of_lt (lt_trans htstar_gt hs_gt), le_of_lt hs_lt⟩
      linarith [(hon_right s ⟨hs_gt, hs_lt⟩).2]
    -- Because `t* = sSup S`, we MUST have `d t* 0 = 0 ∨ d t* 1 = 0`!
    have hzero_or : d tstar 0 = 0 ∨ d tstar 1 = 0 := by
      by_contra hboth
      push Not at hboth
      have h0neg : d tstar 0 < 0 := lt_of_le_of_ne hd0_le hboth.1
      have h1pos : 0 < d tstar 1 := lt_of_le_of_ne hd1_ge (Ne.symm hboth.2)
      have hev0 := (hc0 tstar htsI).eventually (Iio_mem_nhds h0neg)
      have hev1 := (hc1 tstar htsI).eventually (Ioi_mem_nhds h1pos)
      rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev0 hev1
      obtain ⟨δa, hδa, hpa⟩ := hev0
      obtain ⟨δb, hδb, hpb⟩ := hev1
      let δ := min δa δb
      have hδ : 0 < δ := lt_min hδa hδb
      obtain ⟨s, hsS, hs_gt⟩ := exists_lt_of_lt_csSup hSne (show tstar - δ < tstar by linarith)
      have hs_le : s ≤ tstar := le_csSup hSbdd hsS
      have hdist_a : dist s tstar < δa := by
        rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hs_le)]
        linarith [min_le_left δa δb]
      have hdist_b : dist s tstar < δb := by
        rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hs_le)]
        linarith [min_le_right δa δb]
      have ha := hpa hdist_a hsS.1
      have hb := hpb hdist_b hsS.1
      rcases hsS.2.2 with hge | hle
      · linarith
      · linarith
    -- Exact `Fin 2` Laplacian formulas
    have hlap0 : ∀ z : Fin 2 → ℝ, G.lap z 0 = G.W 0 1 * (z 0 - z 1) := by
      intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 0]; ring
    have hlap1 : ∀ z : Fin 2 → ℝ, G.lap z 1 = G.W 1 0 * (z 1 - z 0) := by
      intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 1]; ring
    -- Contradict the right derivative sign at `t*`!
    rcases hzero_or with h0z | h1z
    · have hle0 : G.fkppRHS ρ a₁ (x tstar) 0 - G.fkppRHS ρ a₂ (y tstar) 0 ≤ 0 := by
        refine hasDerivAt_nonpos_of_le_right htstar_lt2 (hd_deriv tstar htsI 0) (fun s hs => ?_)
        rw [h0z]
        rcases eq_or_lt_of_le hs.2 with rfl | hlt
        · simp [d, hxy2]
        · exact le_of_lt (hon_right s ⟨hs.1, hlt⟩).1
      have hxy0 : x tstar 0 = y tstar 0 := sub_eq_zero.mp h0z
      have hrhs_val : G.fkppRHS ρ a₁ (x tstar) 0 - G.fkppRHS ρ a₂ (y tstar) 0 =
          ρ * G.W 0 1 * d tstar 1 + (a₁ 0 - a₂ 0) * logVar (y tstar) 0 := by
        unfold fkppRHS logVar
        rw [hlap0, hlap0, hxy0]; dsimp only [d]; ring
      have hpos : 0 < ρ * G.W 0 1 * d tstar 1 + (a₁ 0 - a₂ 0) * logVar (y tstar) 0 := by
        have h1t : 0 ≤ ρ * G.W 0 1 * d tstar 1 := mul_nonneg (mul_nonneg hρ (G.W_nonneg 0 1)) hd1_ge
        have h2t : 0 < (a₁ 0 - a₂ 0) * logVar (y tstar) 0 :=
          mul_pos (sub_pos.mpr h0) (logVar_pos (hy.1 tstar htsI) 0)
        linarith
      linarith
    · have hge0 : 0 ≤ G.fkppRHS ρ a₁ (x tstar) 1 - G.fkppRHS ρ a₂ (y tstar) 1 := by
        refine hasDerivAt_nonneg_of_ge_right htstar_lt2 (hd_deriv tstar htsI 1) (fun s hs => ?_)
        rw [h1z]
        rcases eq_or_lt_of_le hs.2 with rfl | hlt
        · simp [d, hxy2]
        · exact le_of_lt (hon_right s ⟨hs.1, hlt⟩).2
      have hxy1 : x tstar 1 = y tstar 1 := sub_eq_zero.mp h1z
      have hrhs_val : G.fkppRHS ρ a₁ (x tstar) 1 - G.fkppRHS ρ a₂ (y tstar) 1 =
          ρ * G.W 1 0 * d tstar 0 + (a₁ 1 - a₂ 1) * logVar (y tstar) 1 := by
        unfold fkppRHS logVar
        rw [hlap1, hlap1, hxy1]; dsimp only [d]; ring
      have hneg : ρ * G.W 1 0 * d tstar 0 + (a₁ 1 - a₂ 1) * logVar (y tstar) 1 < 0 := by
        have h1t : ρ * G.W 1 0 * d tstar 0 ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (mul_nonneg hρ (G.W_nonneg 1 0)) hd0_le
        have h2t : (a₁ 1 - a₂ 1) * logVar (y tstar) 1 < 0 :=
          mul_neg_of_neg_of_pos (sub_neg.mpr h1) (logVar_pos (hy.1 tstar htsI) 1)
        linarith
      linarith
  -- Case split on signs of `(α₁ 0 - α₂ 0, α₁ 1 - α₂ 1)`
  rcases le_total (α₁ 0) (α₂ 0) with h0le | h0ge <;> rcases le_total (α₁ 1) (α₂ 1) with h1le | h1ge
  · exact G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_u hsol_v
      (fun i => by fin_cases i <;> assumption) heq1 heq2
  · rcases eq_or_lt_of_le h0le with h0eq | h0lt
    · exact (G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_v hsol_u
        (fun i => by fin_cases i; exact le_of_eq h0eq.symm; exact h1ge) heq1.symm heq2.symm).symm
    · rcases eq_or_lt_of_le h1ge with h1eq | h1gt
      · exact G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_u hsol_v
          (fun i => by fin_cases i; exact h0le; exact le_of_eq h1eq.symm) heq1 heq2
      · exact False.elim (hopp α₂ α₁ v u hsol_v hsol_u heq1.symm heq2.symm h0lt h1gt)
  · rcases eq_or_lt_of_le h0ge with h0eq | h0gt
    · exact G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_u hsol_v
        (fun i => by fin_cases i; exact le_of_eq h0eq.symm; exact h1le) heq1 heq2
    · rcases eq_or_lt_of_le h1le with h1eq | h1lt
      · exact (G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_v hsol_u
          (fun i => by fin_cases i; exact h0ge; exact le_of_eq h1eq.symm) heq1.symm heq2.symm).symm
      · exact False.elim (hopp α₁ α₂ u v hsol_u hsol_v heq1 heq2 h0gt h1lt)
  · exact (G.fixed_rho_m2_unique_of_le_alpha hρ ht hsol_v hsol_u
      (fun i => by fin_cases i <;> assumption) heq1.symm heq2.symm).symm

/-!
## 4. Global Strict Decay of Logit-Velocity Bounds `M_+(t)`, `M_-(t)`, `‖z'(t)‖_∞`
(Every Connected Graph `G`, Arbitrary `ρ > 0`)
-/

/-- Positive-part maximum logit velocity `M_+(t) = max(0, max_i z'_i(t))`. -/
def logitVelMax [Nonempty V] (ρ : ℝ) (α u : V → ℝ) : ℝ :=
  max 0 (Finset.univ.sup' Finset.univ_nonempty (fun i => G.logitVel ρ α u i))

/-- Negative-part minimum logit velocity `M_-(t) = min(0, min_i z'_i(t))`. -/
def logitVelMin [Nonempty V] (ρ : ℝ) (α u : V → ℝ) : ℝ :=
  min 0 (Finset.univ.inf' Finset.univ_nonempty (fun i => G.logitVel ρ α u i))

/-- Logit speed `ℓ_∞` norm `‖z'(t)‖_∞ = max_i |z'_i(t)|`. -/
def logitSpeedLinf [Nonempty V] (ρ : ℝ) (α u : V → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => |G.logitVel ρ α u i|)

/-- Exact derivative of the logit velocity `z'_i(t) = α_i - ρ f_i(u(t))`:
`z''_i(t) = -(ρ / p_i(u)) ∑_j W_{ij} [ z'_i (u_i - u_j)^2 + (z'_i - z'_j) p_j(u) ]`. -/
theorem hasDerivAt_logitVel {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) {t : ℝ} (ht : t ∈ I) (i : V) :
    HasDerivAt (fun s => G.logitVel ρ α (u s) i)
      (-ρ * ((∑ j : V, G.W i j *
        (G.logitVel ρ α (u t) i * (u t i - u t j) ^ 2 +
         (G.logitVel ρ α (u t) i - G.logitVel ρ α (u t) j) * logVar (u t) j))
        / logVar (u t) i)) t := by
  have hdu : ∀ j, HasDerivAt (fun s => u s j) (G.logitVel ρ α (u t) j * logVar (u t) j) t := by
    intro j
    have h := hsol.2 t ht j
    have hp : logVar (u t) j ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) j)
    have hval : G.fkppRHS ρ α (u t) j = G.logitVel ρ α (u t) j * logVar (u t) j := by
      unfold logitVel diffRatio fkppRHS
      rw [sub_mul, mul_assoc, div_mul_cancel₀ _ hp]
      ring
    rwa [hval] at h
  have hdf := G.hasDerivAt_diffRatio_logit_vel (hsol.1 t ht) hdu i
  have hmul := hdf.const_mul ρ
  have hsub := hmul.const_sub (α i)
  have hfun : (fun s => α i - ρ * G.diffRatio (u s) i) = fun s => G.logitVel ρ α (u s) i := rfl
  have hval : -(ρ * ((∑ j : V, G.W i j *
        (G.logitVel ρ α (u t) i * (u t i - u t j) ^ 2 +
         (G.logitVel ρ α (u t) i - G.logitVel ρ α (u t) j) * logVar (u t) j))
        / logVar (u t) i)) =
      -ρ * ((∑ j : V, G.W i j *
        (G.logitVel ρ α (u t) i * (u t i - u t j) ^ 2 +
         (G.logitVel ρ α (u t) i - G.logitVel ρ α (u t) j) * logVar (u t) j))
        / logVar (u t) i) := by ring
  rw [hfun, hval] at hsub
  exact hsub

/-- `M_+(t) = max(0, max_i z'_i(t))` is globally non-increasing for arbitrary `ρ ≥ 0` on every graph `G`. -/
theorem logitVelMax_antitone [Nonempty V] {ρ : ℝ} (hρ : 0 ≤ ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {a b : ℝ} (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b)) :
    AntitoneOn (fun t => G.logitVelMax ρ α (u t)) (Set.Icc a b) := by
  -- Suffices to show `∀ t ∈ [t₁, t₂], ∀ i, z'_i(t) ≤ M_+(t₁)` whenever `a ≤ t₁ ≤ t₂ ≤ b`
  intro t₁ ht₁ t₂ ht₂ ht12
  have hsol_sub : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
    ⟨fun t ht => hsol.1 t ⟨le_trans ht₁.1 ht.1, le_trans ht.2 ht₂.2⟩,
     fun t ht => hsol.2 t ⟨le_trans ht₁.1 ht.1, le_trans ht.2 ht₂.2⟩⟩
  set M₀ : ℝ := G.logitVelMax ρ α (u t₁)
  have hM₀_nn : 0 ≤ M₀ := le_max_left _ _
  have hM₀_ge : ∀ i, G.logitVel ρ α (u t₁) i ≤ M₀ := fun i =>
    le_trans (Finset.le_sup' (f := fun j => G.logitVel ρ α (u t₁) j) (Finset.mem_univ i))
      (le_max_right _ _)
  have hpert : ∀ ε > 0, ∀ t ∈ Set.Icc t₁ t₂, ∀ i : V,
      G.logitVel ρ α (u t) i ≤ M₀ + ε + ε * (t - t₁) := by
    intro ε hε
    let h : V → ℝ → ℝ := fun i t => G.logitVel ρ α (u t) i - (M₀ + ε) - ε * (t - t₁)
    let F : ℝ → ℝ := fun t => Finset.univ.sup' Finset.univ_nonempty (fun i => h i t)
    have hh_deriv : ∀ i, ∀ t ∈ Set.Icc t₁ t₂,
        HasDerivAt (h i)
          (-ρ * ((∑ j : V, G.W i j *
            (G.logitVel ρ α (u t) i * (u t i - u t j) ^ 2 +
             (G.logitVel ρ α (u t) i - G.logitVel ρ α (u t) j) * logVar (u t) j))
            / logVar (u t) i) - ε) t := by
      intro i t ht
      have hd := G.hasDerivAt_logitVel hsol_sub ht i
      have hlin : HasDerivAt (fun s => ε * (s - t₁)) ε t := by
        simpa using ((hasDerivAt_id t).sub_const t₁).const_mul ε
      exact (hd.sub_const (M₀ + ε)).sub hlin
    have hF_cont : ContinuousOn F (Set.Icc t₁ t₂) :=
      continuousOn_sup'_univ (fun i t ht => (hh_deriv i t ht).continuousAt.continuousWithinAt)
    have hFt1_neg : F t₁ < 0 := by
      rw [Finset.sup'_lt_iff]
      intro i _
      dsimp only [h]
      linarith [hM₀_ge i]
    by_contra hnot
    push Not at hnot
    obtain ⟨s₁, hs₁, i₁, hi₁⟩ := hnot
    have hFs1 : 0 ≤ F s₁ := by
      have hle : h i₁ s₁ ≤ F s₁ := Finset.le_sup' (f := fun j => h j s₁) (Finset.mem_univ i₁)
      dsimp only [h] at hle; linarith
    obtain ⟨tstar, hts_Ioc, hFts0, hFlt⟩ := exists_first_nonneg ht12 hF_cont hFt1_neg ⟨s₁, hs₁, hFs1⟩
    have hts_Icc : tstar ∈ Set.Icc t₁ t₂ := ⟨le_of_lt hts_Ioc.1, hts_Ioc.2⟩
    obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => h i tstar) Finset.univ_nonempty
    have hi₀_eq : h i₀ tstar = 0 := by
      have hle1 : h i₀ tstar ≤ F tstar := Finset.le_sup' (f := fun j => h j tstar) (Finset.mem_univ i₀)
      have hle2 : F tstar ≤ h i₀ tstar := Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)
      linarith [le_antisymm hle1 hle2]
    -- Left derivative says `(h i₀)'(tstar) ≥ 0`
    have hd_nn : 0 ≤ -ρ * ((∑ j : V, G.W i₀ j *
        (G.logitVel ρ α (u tstar) i₀ * (u tstar i₀ - u tstar j) ^ 2 +
         (G.logitVel ρ α (u tstar) i₀ - G.logitVel ρ α (u tstar) j) * logVar (u tstar) j))
        / logVar (u tstar) i₀) - ε := by
      refine hasDerivAt_nonneg_of_lt_left hts_Ioc.1 (hh_deriv i₀ tstar hts_Icc) (fun s hs => ?_)
      have h1 : h i₀ s ≤ F s := Finset.le_sup' (f := fun j => h j s) (Finset.mem_univ i₀)
      linarith [hFlt s hs]
    -- Yet `z'_{i₀}(tstar) > 0` and `z'_{i₀}(tstar) ≥ z'_j(tstar)` for all `j`, so `z''_{i₀}(tstar) ≤ 0`!
    have hzi0_pos : 0 < G.logitVel ρ α (u tstar) i₀ := by
      dsimp only [h] at hi₀_eq
      have : 0 ≤ ε * (tstar - t₁) := mul_nonneg (le_of_lt hε) (le_of_lt (sub_pos.mpr hts_Ioc.1))
      linarith
    have hzi0_max : ∀ j : V, G.logitVel ρ α (u tstar) j ≤ G.logitVel ρ α (u tstar) i₀ := by
      intro j
      have hj := hi₀_max j (Finset.mem_univ j)
      dsimp only [h] at hj; linarith
    have hsum_nn : 0 ≤ ∑ j : V, G.W i₀ j *
        (G.logitVel ρ α (u tstar) i₀ * (u tstar i₀ - u tstar j) ^ 2 +
         (G.logitVel ρ α (u tstar) i₀ - G.logitVel ρ α (u tstar) j) * logVar (u tstar) j) := by
      refine Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i₀ j) (add_nonneg ?_ ?_))
      · exact mul_nonneg (le_of_lt hzi0_pos) (sq_nonneg _)
      · exact mul_nonneg (sub_nonneg.mpr (hzi0_max j)) (le_of_lt (logVar_pos (hsol_sub.1 tstar hts_Icc) j))
    have hdiv_nn : 0 ≤ (∑ j : V, G.W i₀ j *
        (G.logitVel ρ α (u tstar) i₀ * (u tstar i₀ - u tstar j) ^ 2 +
         (G.logitVel ρ α (u tstar) i₀ - G.logitVel ρ α (u tstar) j) * logVar (u tstar) j))
        / logVar (u tstar) i₀ :=
      div_nonneg hsum_nn (le_of_lt (logVar_pos (hsol_sub.1 tstar hts_Icc) i₀))
    nlinarith
  -- Let `ε → 0⁺` at `t = t₂`
  have hle_M0 : ∀ i : V, G.logitVel ρ α (u t₂) i ≤ M₀ := by
    intro i
    by_contra hgt
    push Not at hgt
    let D : ℝ := 1 + (t₂ - t₁)
    have hD : 0 < D := by dsimp only [D]; linarith
    let ε : ℝ := (G.logitVel ρ α (u t₂) i - M₀) / (2 * D)
    have hε : 0 < ε := div_pos (sub_pos.mpr hgt) (by linarith)
    have hb := hpert ε hε t₂ (Set.right_mem_Icc.mpr ht12) i
    have hval : ε + ε * (t₂ - t₁) = (G.logitVel ρ α (u t₂) i - M₀) / 2 := by
      dsimp only [ε, D]
      have hDne : 1 + (t₂ - t₁) ≠ 0 := ne_of_gt hD
      field_simp [hDne]
    linarith
  unfold logitVelMax
  exact max_le hM₀_nn (Finset.sup'_le _ _ (fun i _ => hle_M0 i))

/-- **Particle-Hole Symmetry (`u ↦ 1 - u`)**: preserves connectome FKPP solutions with the
same `ρ` and negated `α ↦ -α`, negating logit velocities `z' ↦ -z'`. -/
theorem particle_hole_isFKPPSolution {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) :
    G.IsFKPPSolution ρ (fun i => -α i) (fun t i => 1 - u t i) I := by
  refine ⟨fun t ht i => ⟨sub_pos.mpr (hsol.1 t ht i).2, by linarith [(hsol.1 t ht i).1]⟩, ?_⟩
  intro t ht i
  have hd := (hsol.2 t ht i).const_sub (1 : ℝ)
  have hlap : G.lap (fun j => 1 - u t j) i = -G.lap (u t) i := by
    unfold lap; rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hval : -G.fkppRHS ρ α (u t) i = G.fkppRHS ρ (fun k => -α k) (fun k => 1 - u t k) i := by
    unfold fkppRHS logVar
    rw [hlap]; ring
  rwa [hval] at hd

lemma logitVel_particle_hole (ρ : ℝ) (α u : V → ℝ) (i : V) :
    G.logitVel ρ (fun k => -α k) (fun k => 1 - u k) i = -G.logitVel ρ α u i := by
  have hlap : G.lap (fun k => 1 - u k) i = -G.lap u i := by
    unfold lap; rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hlv : logVar (fun k => 1 - u k) i = logVar u i := by unfold logVar; ring
  unfold logitVel diffRatio
  rw [hlap, hlv]; ring

lemma logitVelMin_eq_neg_max_particle_hole [Nonempty V] (ρ : ℝ) (α u : V → ℝ) :
    G.logitVelMin ρ α u = -G.logitVelMax ρ (fun k => -α k) (fun k => 1 - u k) := by
  unfold logitVelMin logitVelMax
  simp_rw [G.logitVel_particle_hole]
  have hinf : Finset.univ.inf' Finset.univ_nonempty (fun i => G.logitVel ρ α u i) =
      -(Finset.univ.sup' Finset.univ_nonempty (fun i => -G.logitVel ρ α u i)) := by
    apply le_antisymm
    · rw [le_neg]
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      have h := Finset.inf'_le (f := fun j => G.logitVel ρ α u j) (Finset.mem_univ i)
      linarith
    · refine Finset.le_inf' Finset.univ_nonempty _ (fun i _ => ?_)
      have h := Finset.le_sup' (f := fun j => -G.logitVel ρ α u j) (Finset.mem_univ i)
      linarith
  rw [hinf]
  set M := Finset.univ.sup' Finset.univ_nonempty (fun i => -G.logitVel ρ α u i)
  rcases le_total 0 M with h | h
  · rw [max_eq_right h, min_eq_right (by linarith)]
  · rw [max_eq_left h, min_eq_left (by linarith), neg_zero]

/-- `M_-(t) = min(0, min_i z'_i(t))` is globally non-decreasing for arbitrary `ρ ≥ 0` on every graph `G`. -/
theorem logitVelMin_monotone [Nonempty V] {ρ : ℝ} (hρ : 0 ≤ ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {a b : ℝ} (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b)) :
    MonotoneOn (fun t => G.logitVelMin ρ α (u t)) (Set.Icc a b) := by
  have hanti := G.logitVelMax_antitone hρ (G.particle_hole_isFKPPSolution hsol)
  intro t₁ ht₁ t₂ ht₂ ht12
  dsimp only
  rw [G.logitVelMin_eq_neg_max_particle_hole, G.logitVelMin_eq_neg_max_particle_hole]
  exact neg_le_neg (hanti ht₁ ht₂ ht12)

/-- **Global Strict Decay of `M_+(t)` (Every Connected Graph `G`, Arbitrary `ρ > 0`).**
If `a < b`, `M_+(b) > 0`, and `(u, α)` is not uniform-homogeneous (at `a`), then
`M_+(b) < M_+(a)` strictly. -/
theorem logitVelMax_strictAnti [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {a b : ℝ} (hab : a < b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hnot_unif : ¬ ((∀ i j, u a i = u a j) ∧ (∀ i j, α i = α j)))
    (hMb_pos : 0 < G.logitVelMax ρ α (u b)) :
    G.logitVelMax ρ α (u b) < G.logitVelMax ρ α (u a) := by
  have hanti := G.logitVelMax_antitone (le_of_lt hρ) hsol
  have hle := hanti (Set.left_mem_Icc.mpr (le_of_lt hab)) (Set.right_mem_Icc.mpr (le_of_lt hab)) (le_of_lt hab)
  refine lt_of_le_of_ne hle (fun heq => ?_)
  set c : ℝ := G.logitVelMax ρ α (u a)
  have hc_pos : 0 < c := by linarith
  -- `M_+(t) = c` on all of `[a, b]`
  have hM_const : ∀ t ∈ Set.Icc a b, G.logitVelMax ρ α (u t) = c := by
    intro t ht
    have h1 := hanti (Set.left_mem_Icc.mpr (le_of_lt hab)) ht ht.1
    have h2 := hanti ht (Set.right_mem_Icc.mpr (le_of_lt hab)) ht.2
    linarith
  let t₀ : ℝ := (a + b) / 2
  have ht₀_Ioo : t₀ ∈ Set.Ioo a b := ⟨by dsimp only [t₀]; linarith, by dsimp only [t₀]; linarith⟩
  have ht₀_Icc : t₀ ∈ Set.Icc a b := Set.Ioo_subset_Icc_self ht₀_Ioo
  -- At `t₀`, `sup'_i z'_i(t₀) = c > 0`, so some `i₀` attains `z'_{i₀}(t₀) = c`
  obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun i => G.logitVel ρ α (u t₀) i) Finset.univ_nonempty
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun i => G.logitVel ρ α (u t₀) i) = c := by
    have hMc := hM_const t₀ ht₀_Icc
    unfold logitVelMax at hMc
    have hge : 0 < Finset.univ.sup' Finset.univ_nonempty (fun i => G.logitVel ρ α (u t₀) i) := by
      by_contra hle0; push Not at hle0
      rw [max_eq_left hle0] at hMc; linarith
    rwa [max_eq_right (le_of_lt hge)] at hMc
  have hzi0 : G.logitVel ρ α (u t₀) i₀ = c := by
    have h1 : G.logitVel ρ α (u t₀) i₀ ≤ c :=
      hsup_eq ▸ Finset.le_sup' (f := fun j => G.logitVel ρ α (u t₀) j) (Finset.mem_univ i₀)
    have h2 : c ≤ G.logitVel ρ α (u t₀) i₀ :=
      hsup_eq ▸ Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)
    exact le_antisymm h1 h2
  -- Any vertex `x` with `z'_x(t₀) = c` has an interior local max at `t₀`, hence `z''_x(t₀) = 0`,
  -- forcing `u_y(t₀) = u_x(t₀)` and `z'_y(t₀) = c` for every positive-weight neighbor `y`!
  have hstep : ∀ x y : V, G.logitVel ρ α (u t₀) x = c → 0 < G.W x y →
      u t₀ x = u t₀ y ∧ G.logitVel ρ α (u t₀) y = c := by
    intro x y hzx hWxy
    have hlocMax : IsLocalMax (fun s => G.logitVel ρ α (u s) x) t₀ := by
      filter_upwards [Ioo_mem_nhds ht₀_Ioo.1 ht₀_Ioo.2] with s hs
      have hMs := hM_const s (Set.Ioo_subset_Icc_self hs)
      have hle_s : G.logitVel ρ α (u s) x ≤ G.logitVelMax ρ α (u s) :=
        le_trans (Finset.le_sup' (f := fun j => G.logitVel ρ α (u s) j) (Finset.mem_univ x))
          (le_max_right _ _)
      linarith
    have hd0 : -ρ * ((∑ j : V, G.W x j *
        (G.logitVel ρ α (u t₀) x * (u t₀ x - u t₀ j) ^ 2 +
         (G.logitVel ρ α (u t₀) x - G.logitVel ρ α (u t₀) j) * logVar (u t₀) j))
        / logVar (u t₀) x) = 0 := hlocMax.hasDerivAt_eq_zero (G.hasDerivAt_logitVel hsol ht₀_Icc x)
    have hdiv0 : (∑ j : V, G.W x j *
        (G.logitVel ρ α (u t₀) x * (u t₀ x - u t₀ j) ^ 2 +
         (G.logitVel ρ α (u t₀) x - G.logitVel ρ α (u t₀) j) * logVar (u t₀) j))
        / logVar (u t₀) x = 0 := (mul_eq_zero.mp hd0).resolve_left (by linarith)
    have hsum0 : ∑ j : V, G.W x j *
        (G.logitVel ρ α (u t₀) x * (u t₀ x - u t₀ j) ^ 2 +
         (G.logitVel ρ α (u t₀) x - G.logitVel ρ α (u t₀) j) * logVar (u t₀) j) = 0 :=
      (div_eq_zero_iff.mp hdiv0).resolve_right (ne_of_gt (logVar_pos (hsol.1 t₀ ht₀_Icc) x))
    have hterm_nn : ∀ j : V, 0 ≤ G.W x j *
        (G.logitVel ρ α (u t₀) x * (u t₀ x - u t₀ j) ^ 2 +
         (G.logitVel ρ α (u t₀) x - G.logitVel ρ α (u t₀) j) * logVar (u t₀) j) := by
      intro j
      have hzj_le : G.logitVel ρ α (u t₀) j ≤ c :=
        hsup_eq ▸ Finset.le_sup' (f := fun k => G.logitVel ρ α (u t₀) k) (Finset.mem_univ j)
      refine mul_nonneg (G.W_nonneg x j) (add_nonneg ?_ ?_)
      · rw [hzx]; exact mul_nonneg (le_of_lt hc_pos) (sq_nonneg _)
      · rw [hzx]; exact mul_nonneg (sub_nonneg.mpr hzj_le) (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) j))
    have hterm_y := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hterm_nn j)).mp hsum0 y (Finset.mem_univ y)
    have hbrack0 : c * (u t₀ x - u t₀ y) ^ 2 + (c - G.logitVel ρ α (u t₀) y) * logVar (u t₀) y = 0 := by
      rw [hzx] at hterm_y
      exact (mul_eq_zero.mp hterm_y).resolve_left (ne_of_gt hWxy)
    have hzy_le : G.logitVel ρ α (u t₀) y ≤ c :=
      hsup_eq ▸ Finset.le_sup' (f := fun k => G.logitVel ρ α (u t₀) k) (Finset.mem_univ y)
    have ha_nn : 0 ≤ c * (u t₀ x - u t₀ y) ^ 2 := mul_nonneg (le_of_lt hc_pos) (sq_nonneg _)
    have hb_nn : 0 ≤ (c - G.logitVel ρ α (u t₀) y) * logVar (u t₀) y :=
      mul_nonneg (sub_nonneg.mpr hzy_le) (le_of_lt (logVar_pos (hsol.1 t₀ ht₀_Icc) y))
    have hu_eq : u t₀ x = u t₀ y := by
      have hsq0 : (u t₀ x - u t₀ y) ^ 2 = 0 := (mul_eq_zero.mp (by linarith : c * (u t₀ x - u t₀ y) ^ 2 = 0)).resolve_left (ne_of_gt hc_pos)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    have hz_eq : G.logitVel ρ α (u t₀) y = c := by
      have h0 : c - G.logitVel ρ α (u t₀) y = 0 :=
        (mul_eq_zero.mp (by linarith : (c - G.logitVel ρ α (u t₀) y) * logVar (u t₀) y = 0)).resolve_right
          (ne_of_gt (logVar_pos (hsol.1 t₀ ht₀_Icc) y))
      linarith
    exact ⟨hu_eq, hz_eq⟩
  -- Propagate along `G.connected i₀ k` to deduce `u(t₀)` and `α` are both spatially uniform!
  have hall : ∀ k : V, u t₀ k = u t₀ i₀ ∧ G.logitVel ρ α (u t₀) k = c := by
    intro k
    induction G.connected i₀ k with
    | refl => exact ⟨rfl, hzi0⟩
    | tail _ hbc ih =>
      obtain ⟨hu_b, hz_b⟩ := ih
      obtain ⟨hu_bc, hz_c⟩ := hstep _ _ hz_b hbc
      exact ⟨hu_bc.symm.trans hu_b, hz_c⟩
  have hu_t0_unif : ∀ i j, u t₀ i = u t₀ j := fun i j => (hall i).1.trans (hall j).1.symm
  have hα_unif : ∀ i j, α i = α j := by
    have hα_eq_c : ∀ k, α k = c := by
      intro k
      have hL : G.lap (u t₀) k = 0 := (G.lap_eq_zero_iff_uniform (u t₀)).mpr hu_t0_unif k
      have hzk := (hall k).2
      unfold logitVel diffRatio at hzk
      rw [hL, zero_div, mul_zero, sub_zero] at hzk
      exact hzk
    intro i j; rw [hα_eq_c i, hα_eq_c j]
  -- By `uniform_on_Icc_of_uniform_at`, `u(a)` is also uniform!
  have hu_a_unif : ∀ i j, u a i = u a j :=
    G.uniform_on_Icc_of_uniform_at ht₀_Icc hsol hu_t0_unif hα_unif a (Set.left_mem_Icc.mpr (le_of_lt hab))
  exact hnot_unif ⟨hu_a_unif, hα_unif⟩

/-- **Global Strict Increase of `M_-(t)` (Every Connected Graph `G`, Arbitrary `ρ > 0`).** -/
theorem logitVelMin_strictMono [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {a b : ℝ} (hab : a < b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hnot_unif : ¬ ((∀ i j, u a i = u a j) ∧ (∀ i j, α i = α j)))
    (hMb_neg : G.logitVelMin ρ α (u b) < 0) :
    G.logitVelMin ρ α (u a) < G.logitVelMin ρ α (u b) := by
  have hnot_unif' : ¬ ((∀ i j, (1 - u a i) = (1 - u a j)) ∧ (∀ i j, -α i = -α j)) := by
    intro ⟨hu', hα'⟩
    exact hnot_unif ⟨fun i j => by linarith [hu' i j], fun i j => by linarith [hα' i j]⟩
  have hMb_pos' : 0 < G.logitVelMax ρ (fun k => -α k) (fun k => 1 - u b k) := by
    rw [G.logitVelMin_eq_neg_max_particle_hole] at hMb_neg; linarith
  have hlt := G.logitVelMax_strictAnti hρ hab (G.particle_hole_isFKPPSolution hsol) hnot_unif' hMb_pos'
  rw [G.logitVelMin_eq_neg_max_particle_hole, G.logitVelMin_eq_neg_max_particle_hole]
  linarith

lemma logitSpeedLinf_eq_max [Nonempty V] (ρ : ℝ) (α u : V → ℝ) :
    G.logitSpeedLinf ρ α u = max (G.logitVelMax ρ α u) (-G.logitVelMin ρ α u) := by
  unfold logitSpeedLinf logitVelMax logitVelMin
  apply le_antisymm
  · refine Finset.sup'_le _ _ (fun i _ => ?_)
    rcases le_total 0 (G.logitVel ρ α u i) with hge | hle
    · rw [abs_of_nonneg hge]
      exact le_trans (le_trans (Finset.le_sup' (f := fun j => G.logitVel ρ α u j) (Finset.mem_univ i))
        (le_max_right _ _)) (le_max_left _ _)
    · rw [abs_of_nonpos hle]
      have hinf : Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j) ≤ G.logitVel ρ α u i :=
        Finset.inf'_le (f := fun j => G.logitVel ρ α u j) (Finset.mem_univ i)
      have hmin : min 0 (Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j)) ≤ G.logitVel ρ α u i :=
        le_trans (min_le_right _ _) hinf
      exact le_trans (neg_le_neg hmin) (le_max_right _ _)
  · refine max_le ?_ ?_
    · refine max_le ?_ (Finset.sup'_le _ _ (fun i _ => le_trans (le_abs_self _)
        (Finset.le_sup' (f := fun j => |G.logitVel ρ α u j|) (Finset.mem_univ i))))
      obtain ⟨v₀⟩ := ‹Nonempty V›
      exact le_trans (abs_nonneg _) (Finset.le_sup' (f := fun j => |G.logitVel ρ α u j|) (Finset.mem_univ v₀))
    · have hneg : -min 0 (Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j)) =
          max 0 (-(Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j))) := by
        set m := Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j)
        rcases le_total 0 m with h | h
        · rw [min_eq_left h, max_eq_left (by linarith), neg_zero]
        · rw [min_eq_right h, max_eq_right (by linarith)]
      rw [hneg]
      refine max_le ?_ ?_
      · obtain ⟨v₀⟩ := ‹Nonempty V›
        exact le_trans (abs_nonneg _) (Finset.le_sup' (f := fun j => |G.logitVel ρ α u j|) (Finset.mem_univ v₀))
      · obtain ⟨i₀, _, hi₀⟩ := Finset.exists_min_image Finset.univ (fun j => G.logitVel ρ α u j) Finset.univ_nonempty
        have hinf_eq : Finset.univ.inf' Finset.univ_nonempty (fun j => G.logitVel ρ α u j) = G.logitVel ρ α u i₀ :=
          le_antisymm (Finset.inf'_le _ (Finset.mem_univ i₀)) (Finset.le_inf' _ _ (fun j hj => hi₀ j hj))
        rw [hinf_eq]
        exact le_trans (neg_le_abs _) (Finset.le_sup' (f := fun j => |G.logitVel ρ α u j|) (Finset.mem_univ i₀))

/-- **Global Strict Decay of `‖z'(t)‖_∞` (Every Connected Graph `G`, Arbitrary `ρ > 0`).**
Along every non-stationary, non-uniform-homogeneous connectome Fisher–KPP solution with `ρ > 0`,
`‖z'(b)‖_∞ < ‖z'(a)‖_∞` strictly for every `a < b`. -/
theorem logitSpeedLinf_strictAnti [Nonempty V] {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ}
    {a b : ℝ} (hab : a < b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b))
    (hnot_unif : ¬ ((∀ i j, u a i = u a j) ∧ (∀ i j, α i = α j)))
    (hnonstat_a : ∃ i, G.logitVel ρ α (u a) i ≠ 0) :
    G.logitSpeedLinf ρ α (u b) < G.logitSpeedLinf ρ α (u a) := by
  rw [G.logitSpeedLinf_eq_max, G.logitSpeedLinf_eq_max]
  have hMa_pos_or : 0 < G.logitVelMax ρ α (u a) ∨ G.logitVelMin ρ α (u a) < 0 := by
    obtain ⟨i, hi⟩ := hnonstat_a
    rcases lt_or_gt_of_ne hi with hlt | hgt
    · right
      exact lt_of_le_of_lt (le_trans (min_le_right _ _)
        (Finset.inf'_le (f := fun j => G.logitVel ρ α (u a) j) (Finset.mem_univ i))) hlt
    · left
      exact lt_of_lt_of_le hgt (le_trans (Finset.le_sup' (f := fun j => G.logitVel ρ α (u a) j) (Finset.mem_univ i))
        (le_max_right _ _))
  have hnorm_a_pos : 0 < max (G.logitVelMax ρ α (u a)) (-G.logitVelMin ρ α (u a)) := by
    rcases hMa_pos_or with h | h
    · exact lt_of_lt_of_le h (le_max_left _ _)
    · exact lt_of_lt_of_le (by linarith : 0 < -G.logitVelMin ρ α (u a)) (le_max_right _ _)
  refine max_lt ?_ ?_
  · rcases eq_or_lt_of_le (show 0 ≤ G.logitVelMax ρ α (u b) from le_max_left _ _) with h0 | hpos
    · rw [← h0]; exact hnorm_a_pos
    · exact lt_of_lt_of_le (G.logitVelMax_strictAnti hρ hab hsol hnot_unif hpos) (le_max_left _ _)
  · rcases eq_or_lt_of_le (show G.logitVelMin ρ α (u b) ≤ 0 from min_le_left _ _) with h0 | hneg
    · rw [h0, neg_zero]; exact hnorm_a_pos
    · have hlt := G.logitVelMin_strictMono hρ hab hsol hnot_unif hneg
      exact lt_of_lt_of_le (neg_lt_neg hlt) (le_max_right _ _)

/-!
## 5. Arbitrary-`ρ` Global Finite-Interval `m = 3` Uncoupling Impossibility Theorems
-/

/-- Helper: FTC for logit average `∫_a^b logitVel = logit(u(b)) - logit(u(a))`. -/
private lemma integral_logitVel_eq {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {a b : ℝ}
    (hab : a ≤ b) (hsol : G.IsFKPPSolution ρ α u (Set.Icc a b)) (i : V) :
    (∫ s in a..b, G.logitVel ρ α (u s) i) = logit (u b i) - logit (u a i) := by
  have hcont : ContinuousOn (fun s => G.logitVel ρ α (u s) i) (Set.Icc a b) :=
    fun s hs => (G.hasDerivAt_logitVel hsol hs i).continuousAt.continuousWithinAt
  have hderiv : ∀ s ∈ Set.uIcc a b,
      HasDerivAt (fun r => logit (u r i)) (G.logitVel ρ α (u s) i) s := by
    intro s hs
    rw [Set.uIcc_of_le hab] at hs
    exact G.hasDerivAt_logit_fkpp hsol hs i
  rw [Set.uIcc_of_le hab] at hderiv
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun s hs => hderiv s (by rwa [Set.uIcc_of_le hab] at hs))
    (by rw [← Set.uIcc_of_le hab] at hcont; exact hcont.intervalIntegrable)

/-- **One-Sided First-Interval Maximum-Velocity Uncoupling Impossibility (Every Connected Graph `G`,
Arbitrary `ρ > 0`).**
Strengthens the dominant-node impossibility theorem by **completely dropping all assumptions on
`[t₂, t₃]`**: if a vertex `i₀` attains `z'_{i₀}(t₂) = M_+(t₂) > 0` and has first-interval average
`≥ z'_{i₀}(t₂)` (in particular, if `i₀` stays maximal on `[t₁, t₂]` alone), then NO uncoupled
model (`ρ' = 0`, arbitrary `α' ∈ ℝ^V`) can match `u(t₁), u(t₂), u(t₃)`. -/
theorem finite_interval_m3_uncoupling_impossible_first_interval_max [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    {i₀ : V} (hi₀_pos : 0 < G.logitVel ρ α (u t₂) i₀)
    (hi₀_max : ∀ j, G.logitVel ρ α (u t₂) j ≤ G.logitVel ρ α (u t₂) i₀)
    (hfirst_avg : G.logitVel ρ α (u t₂) i₀ ≤
      (logit (u t₂ i₀) - logit (u t₁ i₀)) / (t₂ - t₁)) :
    ¬ ∃ α' : V → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  intro ⟨α', h12, h23⟩
  have hdt12 : 0 < t₂ - t₁ := sub_pos.mpr ht12
  have hdt23 : 0 < t₃ - t₂ := sub_pos.mpr ht23
  -- From `h12` and `hfirst_avg`, `z'_{i₀}(t₂) ≤ α' i₀`
  have hα_ge : G.logitVel ρ α (u t₂) i₀ ≤ α' i₀ := by
    have havg : (logit (u t₂ i₀) - logit (u t₁ i₀)) / (t₂ - t₁) = α' i₀ := by
      rw [h12 i₀, mul_div_cancel_right₀ _ (ne_of_gt hdt12)]
    linarith
  -- On `(t₂, t₃]`, `z'_{i₀}(s) ≤ M_+(s) < M_+(t₂) = z'_{i₀}(t₂)`!
  have hM2_eq : G.logitVelMax ρ α (u t₂) = G.logitVel ρ α (u t₂) i₀ := by
    unfold logitVelMax
    have hsup : Finset.univ.sup' Finset.univ_nonempty (fun j => G.logitVel ρ α (u t₂) j) =
        G.logitVel ρ α (u t₂) i₀ :=
      le_antisymm (Finset.sup'_le _ _ (fun j _ => hi₀_max j))
        (Finset.le_sup' (f := fun j => G.logitVel ρ α (u t₂) j) (Finset.mem_univ i₀))
    rw [hsup, max_eq_right (le_of_lt hi₀_pos)]
  have hsol23 : G.IsFKPPSolution ρ α u (Set.Icc t₂ t₃) :=
    ⟨fun s hs => hsol.1 s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩,
     fun s hs => hsol.2 s ⟨le_trans (le_of_lt ht12) hs.1, hs.2⟩⟩
  have hnot_unif2 : ¬ ((∀ i j, u t₂ i = u t₂ j) ∧ (∀ i j, α i = α j)) := by
    intro ⟨hu2, hα2⟩
    exact hnot_unif ⟨G.uniform_on_Icc_of_uniform_at ⟨le_of_lt ht12, le_of_lt ht23⟩ hsol hu2 hα2
      t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))), hα2⟩
  -- For EVERY `s ∈ (t₂, t₃]`, `z'_{i₀}(s) < z'_{i₀}(t₂)`!
  have hlt_on : ∀ s ∈ Set.Ioc t₂ t₃, G.logitVel ρ α (u s) i₀ < G.logitVel ρ α (u t₂) i₀ := by
    intro s hs
    have hsol2s : G.IsFKPPSolution ρ α u (Set.Icc t₂ s) :=
      ⟨fun r hr => hsol23.1 r ⟨hr.1, le_trans hr.2 hs.2⟩,
       fun r hr => hsol23.2 r ⟨hr.1, le_trans hr.2 hs.2⟩⟩
    have hle_Ms : G.logitVel ρ α (u s) i₀ ≤ G.logitVelMax ρ α (u s) :=
      le_trans (Finset.le_sup' (f := fun j => G.logitVel ρ α (u s) j) (Finset.mem_univ i₀))
        (le_max_right _ _)
    rcases eq_or_lt_of_le (show 0 ≤ G.logitVelMax ρ α (u s) from le_max_left _ _) with h0 | hpos
    · linarith
    · have hstrict := G.logitVelMax_strictAnti hρ hs.1 hsol2s hnot_unif2 hpos
      linarith
  -- Strict integral inequality: `∫_{t₂}^{t₃} z'_{i₀}(s) ds < z'_{i₀}(t₂) * (t₃ - t₂)`
  have hcont23 : ContinuousOn (fun s => G.logitVel ρ α (u s) i₀) (Set.Icc t₂ t₃) :=
    fun s hs => (G.hasDerivAt_logitVel hsol23 hs i₀).continuousAt.continuousWithinAt
  have hint_lt : (∫ s in t₂..t₃, G.logitVel ρ α (u s) i₀) < G.logitVel ρ α (u t₂) i₀ * (t₃ - t₂) := by
    let m := (t₂ + t₃) / 2
    have hm : m ∈ Set.Ioo t₂ t₃ := ⟨by dsimp only [m]; linarith, by dsimp only [m]; linarith⟩
    have hm_lt : G.logitVel ρ α (u m) i₀ < G.logitVel ρ α (u t₂) i₀ :=
      hlt_on m ⟨hm.1, le_of_lt hm.2⟩
    have hlt_int := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
      ht23 hcont23 continuousOn_const (fun s hs => le_of_lt (hlt_on s hs))
      ⟨m, Set.Ioo_subset_Icc_self hm, hm_lt⟩
    simpa [intervalIntegral.integral_const, smul_eq_mul, mul_comm] using hlt_int
  rw [G.integral_logitVel_eq (le_of_lt ht23) hsol23 i₀, h23 i₀] at hint_lt
  nlinarith

/-- Corollary: if `i₀` attains `max_j z'_j(t)` throughout `[t₁, t₂]` alone and `z'_{i₀}(t₂) > 0`,
then no uncoupled model matches `u(t₁), u(t₂), u(t₃)` (no assumption on `[t₂, t₃]`). -/
theorem finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_max [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    {i₀ : V} (hi₀_pos : 0 < G.logitVel ρ α (u t₂) i₀)
    (hdom12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ j, G.logitVel ρ α (u t) j ≤ G.logitVel ρ α (u t) i₀) :
    ¬ ∃ α' : V → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
    ⟨fun s hs => hsol.1 s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩,
     fun s hs => hsol.2 s ⟨hs.1, le_trans hs.2 (le_of_lt ht23)⟩⟩
  have hanti := G.logitVelMax_antitone (le_of_lt hρ) hsol12
  have hge_on : ∀ s ∈ Set.Icc t₁ t₂, G.logitVel ρ α (u t₂) i₀ ≤ G.logitVel ρ α (u s) i₀ := by
    intro s hs
    have hM2 : G.logitVelMax ρ α (u t₂) = G.logitVel ρ α (u t₂) i₀ := by
      unfold logitVelMax
      have hsup : Finset.univ.sup' Finset.univ_nonempty (fun j => G.logitVel ρ α (u t₂) j) =
          G.logitVel ρ α (u t₂) i₀ :=
        le_antisymm (Finset.sup'_le _ _ (fun j _ => hdom12 t₂ (Set.right_mem_Icc.mpr (le_of_lt ht12)) j))
          (Finset.le_sup' (f := fun j => G.logitVel ρ α (u t₂) j) (Finset.mem_univ i₀))
      rw [hsup, max_eq_right (le_of_lt hi₀_pos)]
    have hMs_ge : G.logitVel ρ α (u t₂) i₀ ≤ G.logitVelMax ρ α (u s) := by
      rw [← hM2]; exact hanti hs (Set.right_mem_Icc.mpr (le_of_lt ht12)) hs.2
    have hMs_pos : 0 < G.logitVelMax ρ α (u s) := lt_of_lt_of_le hi₀_pos hMs_ge
    have hsup_s : Finset.univ.sup' Finset.univ_nonempty (fun j => G.logitVel ρ α (u s) j) =
        G.logitVel ρ α (u s) i₀ :=
      le_antisymm (Finset.sup'_le _ _ (fun j _ => hdom12 s hs j))
        (Finset.le_sup' (f := fun j => G.logitVel ρ α (u s) j) (Finset.mem_univ i₀))
    have hMs_eq : G.logitVelMax ρ α (u s) = G.logitVel ρ α (u s) i₀ := by
      unfold logitVelMax at hMs_pos ⊢
      rw [hsup_s] at hMs_pos ⊢
      have hpos_s : 0 < G.logitVel ρ α (u s) i₀ := by
        by_contra hle; push Not at hle; rw [max_eq_left hle] at hMs_pos; linarith
      exact max_eq_right (le_of_lt hpos_s)
    linarith
  have hcont12 : ContinuousOn (fun s => G.logitVel ρ α (u s) i₀) (Set.Icc t₁ t₂) :=
    fun s hs => (G.hasDerivAt_logitVel hsol12 hs i₀).continuousAt.continuousWithinAt
  have hint_ge : G.logitVel ρ α (u t₂) i₀ * (t₂ - t₁) ≤ ∫ s in t₁..t₂, G.logitVel ρ α (u s) i₀ := by
    have hconst_int : IntervalIntegrable (fun _ : ℝ => G.logitVel ρ α (u t₂) i₀) MeasureTheory.volume t₁ t₂ :=
      continuousOn_const.intervalIntegrable
    have hvel_int : IntervalIntegrable (fun s => G.logitVel ρ α (u s) i₀) MeasureTheory.volume t₁ t₂ := by
      rw [← Set.uIcc_of_le (le_of_lt ht12)] at hcont12
      exact hcont12.intervalIntegrable
    have hle := intervalIntegral.integral_mono_on (le_of_lt ht12) hconst_int hvel_int hge_on
    simpa [intervalIntegral.integral_const, smul_eq_mul, mul_comm] using hle
  rw [G.integral_logitVel_eq (le_of_lt ht12) hsol12 i₀] at hint_ge
  have havg : G.logitVel ρ α (u t₂) i₀ ≤ (logit (u t₂ i₀) - logit (u t₁ i₀)) / (t₂ - t₁) :=
    (le_div_iff₀ (sub_pos.mpr ht12)).mpr hint_ge
  exact G.finite_interval_m3_uncoupling_impossible_first_interval_max hρ ht12 ht23 hsol hnot_unif
    hi₀_pos (hdom12 t₂ (Set.right_mem_Icc.mpr (le_of_lt ht12))) havg

/-- Symmetric one-sided first-interval minimum-velocity impossibility (`z'_{i₀}(t₂) = M_-(t₂) < 0`). -/
theorem finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_min [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    {i₀ : V} (hi₀_neg : G.logitVel ρ α (u t₂) i₀ < 0)
    (hdom12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ j, G.logitVel ρ α (u t) i₀ ≤ G.logitVel ρ α (u t) j) :
    ¬ ∃ α' : V → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  have hnot_unif' : ¬ ((∀ i j, (1 - u t₁ i) = (1 - u t₁ j)) ∧ (∀ i j, -α i = -α j)) := by
    intro ⟨hu', hα'⟩
    exact hnot_unif ⟨fun i j => by linarith [hu' i j], fun i j => by linarith [hα' i j]⟩
  have hi₀_pos' : 0 < G.logitVel ρ (fun k => -α k) (fun k => 1 - u t₂ k) i₀ := by
    rw [G.logitVel_particle_hole]; linarith
  have hdom12' : ∀ t ∈ Set.Icc t₁ t₂, ∀ j,
      G.logitVel ρ (fun k => -α k) (fun k => 1 - u t k) j ≤
      G.logitVel ρ (fun k => -α k) (fun k => 1 - u t k) i₀ := by
    intro t ht j; simp_rw [G.logitVel_particle_hole]; exact neg_le_neg (hdom12 t ht j)
  have hph := G.finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_max hρ ht12 ht23
    (G.particle_hole_isFKPPSolution hsol) hnot_unif' hi₀_pos' hdom12'
  intro ⟨α', h12, h23⟩
  apply hph
  refine ⟨fun i => -α' i, fun i => ?_, fun i => ?_⟩
  · have hlog1 : logit (1 - u t₁ i) = -logit (u t₁ i) := by
      unfold logit
      have h1 := (hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).1
      have h2 := (hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).2
      rw [show (1 - u t₁ i) / (1 - (1 - u t₁ i)) = (u t₁ i / (1 - u t₁ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
    have hlog2 : logit (1 - u t₂ i) = -logit (u t₂ i) := by
      unfold logit
      have h1 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).1
      have h2 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).2
      rw [show (1 - u t₂ i) / (1 - (1 - u t₂ i)) = (u t₂ i / (1 - u t₂ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
    rw [hlog1, hlog2]; linarith [h12 i]
  · have hlog2 : logit (1 - u t₂ i) = -logit (u t₂ i) := by
      unfold logit
      have h1 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).1
      have h2 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).2
      rw [show (1 - u t₂ i) / (1 - (1 - u t₂ i)) = (u t₂ i / (1 - u t₂ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
    have hlog3 : logit (1 - u t₃ i) = -logit (u t₃ i) := by
      unfold logit
      have h1 := (hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).1
      have h2 := (hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).2
      rw [show (1 - u t₃ i) / (1 - (1 - u t₃ i)) = (u t₃ i / (1 - u t₃ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
    rw [hlog2, hlog3]; linarith [h23 i]

/-- Helper on `K₂`: if `z'_0(t) > z'_1(t)` throughout `[t₁, t₂]` (arbitrary sign of `z'_0(t₂)`),
then no uncoupled model matches `u(t₁), u(t₂), u(t₃)`! -/
private theorem K2_uncoupling_impossible_of_strict_vel_order (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α : Fin 2 → ℝ} {u : ℝ → Fin 2 → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hord : ∀ t ∈ Set.Icc t₁ t₂, G.logitVel ρ α (u t) 1 < G.logitVel ρ α (u t) 0) :
    ¬ ∃ α' : Fin 2 → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  rcases lt_or_ge 0 (G.logitVel ρ α (u t₂) 0) with hpos | hle0
  · refine G.finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_max hρ ht12 ht23
      hsol hnot_unif (i₀ := 0) hpos (fun t ht j => ?_)
    fin_cases j
    · exact le_refl _
    · exact le_of_lt (hord t ht)
  · have hneg1 : G.logitVel ρ α (u t₂) 1 < 0 :=
      lt_of_lt_of_le (hord t₂ (Set.right_mem_Icc.mpr (le_of_lt ht12))) hle0
    refine G.finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_min hρ ht12 ht23
      hsol hnot_unif (i₀ := 1) hneg1 (fun t ht j => ?_)
    fin_cases j
    · exact le_of_lt (hord t ht)
    · exact le_refl _

/-- **Arbitrary-`ρ` Global `m = 3` Uncoupling Impossibility on `K₂` for Uniform Regional Vulnerability.**
On `K₂` (`0 < W 0 1`), for ANY `ρ > 0`, ANY uniform `α` (`α 0 = α 1`), ANY non-uniform initial
state `u(t₁) 0 ≠ u(t₁) 1`, and ANY `t₁ < t₂ < t₃`, NO uncoupled model (even with arbitrary
heterogeneous `α' ∈ ℝ²`) can match `u(t₁), u(t₂), u(t₃)`. -/
theorem finite_interval_m3_uncoupling_impossible_K2_uniform_alpha (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α : Fin 2 → ℝ} {u : ℝ → Fin 2 → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hα_unif : α 0 = α 1) (hnu : u t₁ 0 ≠ u t₁ 1) :
    ¬ ∃ α' : Fin 2 → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  have hW : 0 < G.W 0 1 := by
    have hdeg := G.deg_pos ⟨0, 1, by decide⟩ 0
    unfold deg at hdeg; rw [Fin.sum_univ_two, G.W_diag 0, zero_add] at hdeg; exact hdeg
  have hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)) :=
    fun h => hnu (h.1 0 1)
  -- Since `α 0 = α 1`, `u t 0 ≠ u t 1` for ALL `t ∈ [t₁, t₃]` (by `uniform_on_Icc_of_uniform_at`)
  have hne_all : ∀ t ∈ Set.Icc t₁ t₃, u t 0 ≠ u t 1 := by
    intro t ht heq
    have hu_t : ∀ i j : Fin 2, u t i = u t j := by
      intro i j; fin_cases i <;> fin_cases j <;> simp [heq]
    have hα_all : ∀ i j : Fin 2, α i = α j := by
      intro i j; fin_cases i <;> fin_cases j <;> simp [hα_unif]
    exact hnu (G.uniform_on_Icc_of_uniform_at ht hsol hu_t hα_all t₁
      (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) 0 1)
  have hcont_diff : ContinuousOn (fun t => u t 0 - u t 1) (Set.Icc t₁ t₃) :=
    ContinuousOn.sub (fun t ht => (hsol.2 t ht 0).continuousAt.continuousWithinAt)
      (fun t ht => (hsol.2 t ht 1).continuousAt.continuousWithinAt)
  have hlap0 : ∀ z : Fin 2 → ℝ, G.lap z 0 = G.W 0 1 * (z 0 - z 1) := by
    intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 0]; ring
  have hlap1 : ∀ z : Fin 2 → ℝ, G.lap z 1 = G.W 0 1 * (z 1 - z 0) := by
    intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 1, G.W_symm 1 0]; ring
  rcases lt_or_gt_of_ne hnu with hlt | hgt
  · -- `u t 0 < u t 1` on `[t₁, t₃]`, hence `z'_0(t) > α 0 = α 1 > z'_1(t)` everywhere!
    have hlt_all : ∀ t ∈ Set.Icc t₁ t₃, u t 0 < u t 1 := by
      intro t ht
      by_contra hge; push Not at hge
      have hgt' : 0 < u t 0 - u t 1 := sub_pos.mpr (lt_of_le_of_ne hge (hne_all t ht).symm)
      have h0mem : (0 : ℝ) ∈ Set.Icc (u t₁ 0 - u t₁ 1) (u t 0 - u t 1) :=
        ⟨le_of_lt (sub_neg.mpr hlt), le_of_lt hgt'⟩
      obtain ⟨s, hs, hs0⟩ := intermediate_value_Icc ht.1 (hcont_diff.mono (Set.Icc_subset_Icc_right ht.2)) h0mem
      exact hne_all s ⟨hs.1, le_trans hs.2 ht.2⟩ (sub_eq_zero.mp hs0)
    refine G.K2_uncoupling_impossible_of_strict_vel_order hρ ht12 ht23 hsol hnot_unif (fun t ht => ?_)
    have htI : t ∈ Set.Icc t₁ t₃ := ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩
    have h01 := hlt_all t htI
    have hf0 : G.diffRatio (u t) 0 < 0 := by
      unfold diffRatio; rw [hlap0]
      exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hW (sub_neg.mpr h01)) (logVar_pos (hsol.1 t htI) 0)
    have hf1 : 0 < G.diffRatio (u t) 1 := by
      unfold diffRatio; rw [hlap1]
      exact div_pos (mul_pos hW (sub_pos.mpr h01)) (logVar_pos (hsol.1 t htI) 1)
    unfold logitVel; rw [hα_unif]; nlinarith
  · -- Symmetric: `u t 1 < u t 0` on `[t₁, t₃]`, hence `z'_1(t) > α 1 = α 0 > z'_0(t)` everywhere!
    have hgt_all : ∀ t ∈ Set.Icc t₁ t₃, u t 1 < u t 0 := by
      intro t ht
      by_contra hge; push Not at hge
      have hlt' : u t 0 - u t 1 < 0 := sub_neg.mpr (lt_of_le_of_ne hge (hne_all t ht))
      have h0mem : (0 : ℝ) ∈ Set.Icc (u t 0 - u t 1) (u t₁ 0 - u t₁ 1) :=
        ⟨le_of_lt hlt', le_of_lt (sub_pos.mpr hgt)⟩
      obtain ⟨s, hs, hs0⟩ := intermediate_value_Icc' ht.1 (hcont_diff.mono (Set.Icc_subset_Icc_right ht.2)) h0mem
      exact hne_all s ⟨hs.1, le_trans hs.2 ht.2⟩ (sub_eq_zero.mp hs0)
    -- Apply `K2_uncoupling_impossible_of_strict_vel_order` via swapping? Direct 6-line split on sign of `z'_1(t₂)`!
    have hord : ∀ t ∈ Set.Icc t₁ t₂, G.logitVel ρ α (u t) 0 < G.logitVel ρ α (u t) 1 := by
      intro t ht
      have htI : t ∈ Set.Icc t₁ t₃ := ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩
      have h10 := hgt_all t htI
      have hf0 : 0 < G.diffRatio (u t) 0 := by
        unfold diffRatio; rw [hlap0]
        exact div_pos (mul_pos hW (sub_pos.mpr h10)) (logVar_pos (hsol.1 t htI) 0)
      have hf1 : G.diffRatio (u t) 1 < 0 := by
        unfold diffRatio; rw [hlap1]
        exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hW (sub_neg.mpr h10)) (logVar_pos (hsol.1 t htI) 1)
      unfold logitVel; rw [hα_unif]; nlinarith
    rcases lt_or_ge 0 (G.logitVel ρ α (u t₂) 1) with hpos | hle0
    · refine G.finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_max hρ ht12 ht23
        hsol hnot_unif (i₀ := 1) hpos (fun t ht j => ?_)
      fin_cases j
      · exact le_of_lt (hord t ht)
      · exact le_refl _
    · have hneg0 : G.logitVel ρ α (u t₂) 0 < 0 :=
        lt_of_lt_of_le (hord t₂ (Set.right_mem_Icc.mpr (le_of_lt ht12))) hle0
      refine G.finite_interval_m3_uncoupling_impossible_of_first_interval_dominant_min hρ ht12 ht23
        hsol hnot_unif (i₀ := 0) hneg0 (fun t ht j => ?_)
      fin_cases j
      · exact le_refl _
      · exact le_of_lt (hord t ht)

/-- **Snapshot-Checkable Arbitrary-`ρ` Global `m = 3` Uncoupling Impossibility on `K₂` Under Rank Reversal.**
On `K₂`, for **arbitrary `ρ > 0`**, **arbitrary unrestricted `α ∈ ℝ²`**, and **arbitrary `t₁ < t₂ < t₃`**,
if the observed snapshots at `t₂` and `t₃` satisfy a rank reversal (or tie-breaking)
`(u t₂ 0 - u t₂ 1) * (u t₃ 0 - u t₃ 1) ≤ 0` with `u t₂ 0 ≠ u t₂ 1 ∨ u t₃ 0 ≠ u t₃ 1`,
then **NO** uncoupled model (`ρ' = 0`, arbitrary `α' ∈ ℝ²`) can match `(u(t₁), u(t₂), u(t₃))`. -/
theorem finite_interval_m3_uncoupling_impossible_K2_rank_reversal (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α : Fin 2 → ℝ} {u : ℝ → Fin 2 → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hrev : (u t₂ 0 - u t₂ 1) * (u t₃ 0 - u t₃ 1) ≤ 0)
    (hnot_both_eq : u t₂ 0 ≠ u t₂ 1 ∨ u t₃ 0 ≠ u t₃ 1) :
    ¬ ∃ α' : Fin 2 → ℝ,
        (∀ i, logit (u t₂ i) - logit (u t₁ i) = α' i * (t₂ - t₁)) ∧
        (∀ i, logit (u t₃ i) - logit (u t₂ i) = α' i * (t₃ - t₂)) := by
  have hW : 0 < G.W 0 1 := by
    have hdeg := G.deg_pos ⟨0, 1, by decide⟩ 0
    unfold deg at hdeg; rw [Fin.sum_univ_two, G.W_diag 0, zero_add] at hdeg; exact hdeg
  have hlap0 : ∀ z : Fin 2 → ℝ, G.lap z 0 = G.W 0 1 * (z 0 - z 1) := by
    intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 0]; ring
  have hlap1 : ∀ z : Fin 2 → ℝ, G.lap z 1 = G.W 0 1 * (z 1 - z 0) := by
    intro z; unfold lap; rw [Fin.sum_univ_two, G.W_diag 1, G.W_symm 1 0]; ring
  -- Helper for one direction: `u t₂ 0 ≤ u t₂ 1` and `u t₃ 1 ≤ u t₃ 0` (not both equal)
  have hdir : ∀ (a : Fin 2 → ℝ) (x : ℝ → Fin 2 → ℝ),
      G.IsFKPPSolution ρ a x (Set.Icc t₁ t₃) →
      x t₂ 0 ≤ x t₂ 1 → x t₃ 1 ≤ x t₃ 0 → (x t₂ 0 ≠ x t₂ 1 ∨ x t₃ 0 ≠ x t₃ 1) →
      ¬ ∃ α' : Fin 2 → ℝ,
          (∀ i, logit (x t₂ i) - logit (x t₁ i) = α' i * (t₂ - t₁)) ∧
          (∀ i, logit (x t₃ i) - logit (x t₂ i) = α' i * (t₃ - t₂)) := by
    intro a x hsol_x hle2 hge3 hne23
    let g : ℝ → ℝ := fun t => x t 0 - x t 1
    have hg_deriv : ∀ t ∈ Set.Icc t₁ t₃,
        HasDerivAt g (G.fkppRHS ρ a (x t) 0 - G.fkppRHS ρ a (x t) 1) t :=
      fun t ht => (hsol_x.2 t ht 0).sub (hsol_x.2 t ht 1)
    have hg_cont : ContinuousOn g (Set.Icc t₁ t₃) :=
      fun t ht => (hg_deriv t ht).continuousAt.continuousWithinAt
    -- Find a crossing point `t₀ ∈ [t₂, t₃]` where `g(t₀) = 0` and `g'(t₀) ≥ 0`
    have hex_cross : ∃ t₀ ∈ Set.Icc t₂ t₃, g t₀ = 0 ∧ 0 ≤ G.fkppRHS ρ a (x t₀) 0 - G.fkppRHS ρ a (x t₀) 1 := by
      rcases eq_or_lt_of_le hle2 with h2eq | h2lt
      · -- `g(t₂) = 0` and `g(t₃) > 0`
        have h3pos : 0 < g t₃ := sub_pos.mpr (lt_of_le_of_ne hge3 (Ne.symm (hne23.resolve_left (not_not.mpr h2eq))))
        -- Let `t₀ = sSup {t ∈ [t₂, t₃] | g(t) ≤ 0}`
        let S : Set ℝ := {t | t ∈ Set.Icc t₂ t₃ ∧ g t ≤ 0}
        have hSne : S.Nonempty := ⟨t₂, Set.left_mem_Icc.mpr (le_of_lt ht23), by simp [g, h2eq]⟩
        have hSbdd : BddAbove S := ⟨t₃, fun t ht => ht.1.2⟩
        let t₀ := sSup S
        have ht₀_mem : t₀ ∈ Set.Icc t₂ t₃ := ⟨le_csSup hSbdd ⟨Set.left_mem_Icc.mpr (le_of_lt ht23), by simp [g, h2eq]⟩,
          csSup_le hSne (fun t ht => ht.1.2)⟩
        have hS_closed : IsClosed S := by
          have : S = Set.Icc t₂ t₃ ∩ (g ⁻¹' Set.Iic 0) := by ext t; simp [S]
          rw [this]
          exact (hg_cont.mono (Set.Icc_subset_Icc_left (le_of_lt ht12))).preimage_isClosed_of_isClosed
            isClosed_Icc isClosed_Iic
        have ht₀S : t₀ ∈ S := hS_closed.csSup_mem hSne hSbdd
        have ht₀_lt3 : t₀ < t₃ := lt_of_le_of_ne ht₀_mem.2 (fun heq => by rw [heq] at ht₀S; linarith [ht₀S.2])
        have hpos_r : ∀ s ∈ Set.Ioc t₀ t₃, 0 < g s := by
          intro s hs
          by_contra hle; push Not at hle
          have hsS : s ∈ S := ⟨⟨le_trans ht₀_mem.1 (le_of_lt hs.1), hs.2⟩, hle⟩
          linarith [le_csSup hSbdd hsS, hs.1]
        have hg0_ge : 0 ≤ g t₀ := by
          by_contra hneg; push Not at hneg
          have hev := (hg_cont t₀ ⟨le_trans (le_of_lt ht12) ht₀_mem.1, ht₀_mem.2⟩).eventually (Iio_mem_nhds hneg)
          rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at hev
          obtain ⟨δ, hδ, hprop⟩ := hev
          let s := t₀ + min (δ / 2) ((t₃ - t₀) / 2)
          have hs_gt : t₀ < s := by dsimp only [s]; linarith [lt_min (half_pos hδ) (half_pos (sub_pos.mpr ht₀_lt3))]
          have hs_le : s ≤ t₃ := by dsimp only [s]; linarith [min_le_right (δ / 2) ((t₃ - t₀) / 2)]
          have hs_dist : dist s t₀ < δ := by
            rw [Real.dist_eq, abs_of_pos (sub_pos.mpr hs_gt)]
            dsimp only [s]; linarith [min_le_left (δ / 2) ((t₃ - t₀) / 2)]
          have hgs := hprop hs_dist ⟨le_trans (le_of_lt ht12) (le_trans ht₀_mem.1 (le_of_lt hs_gt)), hs_le⟩
          linarith [hpos_r s ⟨hs_gt, hs_le⟩]
        have hg0 : g t₀ = 0 := le_antisymm ht₀S.2 hg0_ge
        have hd_nn := hasDerivAt_nonneg_of_ge_right ht₀_lt3
          (hg_deriv t₀ ⟨le_trans (le_of_lt ht12) ht₀_mem.1, ht₀_mem.2⟩)
          (fun s hs => by rw [hg0]; exact le_of_lt (hpos_r s hs))
        exact ⟨t₀, ht₀_mem, hg0, hd_nn⟩
      · -- `g(t₂) < 0 ≤ g(t₃)`: take first hitting time of `g ≥ 0` on `[t₂, t₃]`!
        obtain ⟨t₀, ht₀_Ioc, hg0, hlt_l⟩ := exists_first_nonneg (le_of_lt ht23)
          (hg_cont.mono (Set.Icc_subset_Icc_left (le_of_lt ht12))) (sub_neg.mpr h2lt)
          ⟨t₃, Set.right_mem_Icc.mpr (le_of_lt ht23), sub_nonneg.mpr hge3⟩
        have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) (le_of_lt ht₀_Ioc.1), ht₀_Ioc.2⟩
        have hd_nn := hasDerivAt_nonneg_of_lt_left ht₀_Ioc.1 (hg_deriv t₀ ht₀_Icc)
          (fun s hs => by rw [hg0]; exact le_of_lt (hlt_l s hs))
        exact ⟨t₀, ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩, hg0, hd_nn⟩
    obtain ⟨t₀, ht₀_23, hg0, hd0_nn⟩ := hex_cross
    have ht₀_13 : t₀ ∈ Set.Icc t₁ t₃ := ⟨le_trans (le_of_lt ht12) ht₀_23.1, ht₀_23.2⟩
    have hx0_eq : x t₀ 0 = x t₀ 1 := sub_eq_zero.mp hg0
    -- At `t₀`, `g'(t₀) = (a 0 - a 1) * logVar (x t₀) 0 ≥ 0`, so `a 1 ≤ a 0`, and strictly `a 1 < a 0`!
    have hgd0_val : G.fkppRHS ρ a (x t₀) 0 - G.fkppRHS ρ a (x t₀) 1 = (a 0 - a 1) * logVar (x t₀) 0 := by
      unfold fkppRHS logVar; rw [hlap0, hlap1, hx0_eq]; ring
    rw [hgd0_val] at hd0_nn
    have ha_le : a 1 ≤ a 0 := by
      have hp := logVar_pos (hsol_x.1 t₀ ht₀_13) 0; nlinarith
    have ha_lt : a 1 < a 0 := by
      refine lt_of_le_of_ne ha_le (fun ha_eq => ?_)
      have hu_t0 : ∀ i j : Fin 2, x t₀ i = x t₀ j := by
        intro i j; fin_cases i <;> fin_cases j <;> simp [hx0_eq]
      have ha_all : ∀ i j : Fin 2, a i = a j := by
        intro i j; fin_cases i <;> fin_cases j <;> simp [ha_eq]
      have hunif := G.uniform_on_Icc_of_uniform_at ht₀_13 hsol_x hu_t0 ha_all
      rcases hne23 with h2ne | h3ne
      · exact h2ne (hunif t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ 0 1)
      · exact h3ne (hunif t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) 0 1)
    -- Therefore `g(t) ≤ 0` for ALL `t ∈ [t₁, t₀]` (hence ALL `t ∈ [t₁, t₂]`!)
    have hg_le12 : ∀ t ∈ Set.Icc t₁ t₂, x t 0 ≤ x t 1 := by
      intro t ht
      by_contra hgt; push Not at hgt
      have ht_lt_t0 : t < t₀ := lt_of_le_of_ne (le_trans ht.2 ht₀_23.1) (fun heq => by rw [heq] at hgt; linarith)
      -- First hitting time of `-g ≥ 0` on `[t, t₀]`!
      let ng : ℝ → ℝ := fun r => -(x r 0 - x r 1)
      have hng_cont : ContinuousOn ng (Set.Icc t t₀) :=
        ContinuousOn.neg (hg_cont.mono (Set.Icc_subset_Icc ht.1 ht₀_23.2))
      obtain ⟨sstar, hss_Ioc, hneg0, hlt_l⟩ := exists_first_nonneg (le_of_lt ht_lt_t0)
        hng_cont (show ng t < 0 by dsimp only [ng]; linarith)
        ⟨t₀, Set.right_mem_Icc.mpr (le_of_lt ht_lt_t0), show 0 ≤ ng t₀ by dsimp only [ng]; dsimp only [g] at hg0; linarith⟩
      have hss_13 : sstar ∈ Set.Icc t₁ t₃ := ⟨le_trans ht.1 (le_of_lt hss_Ioc.1), le_trans hss_Ioc.2 ht₀_23.2⟩
      have hxs_eq : x sstar 0 = x sstar 1 := by dsimp only [ng] at hneg0; linarith
      have hgd_le : G.fkppRHS ρ a (x sstar) 0 - G.fkppRHS ρ a (x sstar) 1 ≤ 0 := by
        refine hasDerivAt_nonpos_of_ge_left hss_Ioc.1 (hg_deriv sstar hss_13) (fun s hs => ?_)
        have h1 := hlt_l s hs
        dsimp only [ng] at h1 hneg0
        dsimp only [g]; linarith
      have hgd_val : G.fkppRHS ρ a (x sstar) 0 - G.fkppRHS ρ a (x sstar) 1 =
          (a 0 - a 1) * logVar (x sstar) 0 := by
        unfold fkppRHS logVar; rw [hlap0, hlap1, hxs_eq]; ring
      have hgd_pos : 0 < (a 0 - a 1) * logVar (x sstar) 0 :=
        mul_pos (sub_pos.mpr ha_lt) (logVar_pos (hsol_x.1 sstar hss_13) 0)
      linarith
    -- On `[t₁, t₂]`, `x t 0 ≤ x t 1` and `a 1 < a 0` force `z'_0(t) > z'_1(t)` everywhere!
    have hnot_unif : ¬ ((∀ i j, x t₁ i = x t₁ j) ∧ (∀ i j, a i = a j)) :=
      fun h => (ne_of_lt ha_lt) (h.2 1 0)
    refine G.K2_uncoupling_impossible_of_strict_vel_order hρ ht12 ht23 hsol_x hnot_unif (fun t ht => ?_)
    have htI : t ∈ Set.Icc t₁ t₃ := ⟨ht.1, le_trans ht.2 (le_of_lt ht23)⟩
    have h01 := hg_le12 t ht
    have hf0 : G.diffRatio (x t) 0 ≤ 0 := by
      unfold diffRatio; rw [hlap0]
      exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (le_of_lt hW) (sub_nonpos.mpr h01))
        (le_of_lt (logVar_pos (hsol_x.1 t htI) 0))
    have hf1 : 0 ≤ G.diffRatio (x t) 1 := by
      unfold diffRatio; rw [hlap1]
      exact div_nonneg (mul_nonneg (le_of_lt hW) (sub_nonneg.mpr h01))
        (le_of_lt (logVar_pos (hsol_x.1 t htI) 1))
    unfold logitVel; nlinarith
  -- Split `(u t₂ 0 - u t₂ 1) * (u t₃ 0 - u t₃ 1) ≤ 0` into the two symmetric sign cases!
  rcases mul_nonpos_iff.mp hrev with ⟨h2ge, h3le⟩ | ⟨h2le, h3ge⟩
  · -- Case `u t₂ 1 ≤ u t₂ 0` and `u t₃ 0 ≤ u t₃ 1`: apply `hdir` to particle-hole `(1 - u, -α)`!
    have hph := hdir (fun i => -α i) (fun t i => 1 - u t i)
      (G.particle_hole_isFKPPSolution hsol) (by linarith) (by linarith)
      (by rcases hnot_both_eq with h | h
          · exact Or.inl (fun heq => h (by linarith))
          · exact Or.inr (fun heq => h (by linarith)))
    intro ⟨α', h12, h23⟩
    apply hph
    refine ⟨fun i => -α' i, fun i => ?_, fun i => ?_⟩
    · have hlog1 : logit (1 - u t₁ i) = -logit (u t₁ i) := by
        unfold logit
        have h1 := (hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).1
        have h2 := (hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).2
        rw [show (1 - u t₁ i) / (1 - (1 - u t₁ i)) = (u t₁ i / (1 - u t₁ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
      have hlog2 : logit (1 - u t₂ i) = -logit (u t₂ i) := by
        unfold logit
        have h1 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).1
        have h2 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).2
        rw [show (1 - u t₂ i) / (1 - (1 - u t₂ i)) = (u t₂ i / (1 - u t₂ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
      rw [hlog1, hlog2]; linarith [h12 i]
    · have hlog2 : logit (1 - u t₂ i) = -logit (u t₂ i) := by
        unfold logit
        have h1 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).1
        have h2 := (hsol.1 t₂ ⟨le_of_lt ht12, le_of_lt ht23⟩ i).2
        rw [show (1 - u t₂ i) / (1 - (1 - u t₂ i)) = (u t₂ i / (1 - u t₂ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
      have hlog3 : logit (1 - u t₃ i) = -logit (u t₃ i) := by
        unfold logit
        have h1 := (hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).1
        have h2 := (hsol.1 t₃ (Set.right_mem_Icc.mpr (le_of_lt (lt_trans ht12 ht23))) i).2
        rw [show (1 - u t₃ i) / (1 - (1 - u t₃ i)) = (u t₃ i / (1 - u t₃ i))⁻¹ by field_simp [ne_of_gt h1, ne_of_gt (sub_pos.mpr h2)]; ring, Real.log_inv]
      rw [hlog2, hlog3]; linarith [h23 i]
  · exact hdir α u hsol (sub_nonpos.mp h2le) (sub_nonneg.mp h3ge) hnot_both_eq

end ConnectomeGraph
end ConnectomeFKPP
end
