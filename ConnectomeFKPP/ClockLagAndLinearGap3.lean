import ConnectomeFKPP.TwoRhoGlobalBounds
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Clock-Lag Doob `h`-Transform, Sharp `K₂` Infinitesimal Reduction, and `L¹`-Contraction Gap 3

This module formalizes four structural theorems for the global `m = 3` and fixed-`ρ` `m = 2`
identifiability problem at arbitrary diffusivity `ρ > 0`:

1. **Global Velocity Sign under Nonnegative `β` (All Connected Graphs `G`)**:
   `general_graph_logitVel_neg_of_beta_pos` proves that whenever `y(t₁) = y(t₂) = 0` and
   `β = ρ α' - α ≥ 0` (not identically `0`), the logit velocity is strictly negative
   (`z'_i(t) < 0`) at EVERY node `i ∈ V` for ALL `t ∈ [t₂, t₃]`.

2. **Exact Damping-Free Clock-Lag Markov ODE (All Connected Graphs `G`)**:
   `hasDerivAt_clockLag_markov_form` proves that the Doob `h`-transformed nodal clock lag
   `τ_i(t) = -w_i(t) / z'_i(t)` cancels the nonlinear damping `-ρ c_i(t)` identically and
   obeys the reversible pure-Markov ODE
   `τ'_i = (β_i + z'_i) / (ρ (-z'_i)) + ρ ∑_j W_{ij} (u'_j / u'_i) (τ_j - τ_i)`.

3. **Sharp Arbitrary-`ρ` Infinitesimal `m = 3` Exclusions on `K₂`**:
   - `k2_infinitesimal_m3_impossible_of_ratio_order`: using the explicit closed-form scalar
     integrating factor `η₁(t)` on the pure-Markov clock-lag ODE, eliminates the entire sector
     `β₁ (-z'_0(t)) ≥ β₀ (-z'_1(t))` on `[t₂, t₃]`.
   - `general_graph_logVel_lower_bound_of_nonpos_alpha`: exact log-velocity maximum principle
     for `V_i(t) = (1 - u_i(t)) z'_i(t)` on ALL connected graphs `G` when `α ≤ 0`.
   - `k2_infinitesimal_m3_sharp_reduction`: combines the above with `k2_infinitesimal_m3_reduction`
     to sharpen the sole remaining `0 < β₀ < β₁` branch on `K₂`.

4. **General-Graph `L¹`-Contraction Uniqueness for Fixed-`ρ` `m = 2` (Gap 3)**:
   - `linear_submarkov_monotone_forcing_unique`: proves via smooth `L¹`-contraction
     `φ_ε(x) = √(x² + ε²)` that on EVERY connected graph `G` at arbitrary `ρ > 0`, `α ≤ 0`,
     and arbitrary positive nondecreasing forcing weights `g_i(t) > 0` (`g'_i ≥ 0`),
     `y' = (-ρ L + diag α) y + ξ ⊙ g` with `y(t₁) = y(t₂) = 0` implies `ξ = 0`.
   - `fkpp_zero_alpha_monotone_var_m2_unique`: immediate nonlinear FKPP corollary on EVERY
     connected graph `G` (arbitrary `N`, arbitrary `ρ > 0`): if `u` solves pure diffusion
     `(ρ, 0)` and `v` solves `(ρ, α₂)` with `u(t₁) = v(t₁)`, `u(t₂) = v(t₂)`, and
     `v_i(t)(1 - v_i(t))` nondecreasing (e.g. growing below 50% saturation), then `α₂ = 0`.
-/

namespace ConnectomeFKPP

namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V]

/-! ### Local elementary calculus helpers -/

private lemma hasDerivAt_nonneg_of_le_left_cl {f : ℝ → ℝ} {f' a t : ℝ} (hat : a < t)
    (hd : HasDerivAt f f' t) (hle : ∀ s ∈ Set.Ico a t, f s ≤ f t) : 0 ≤ f' := by
  by_contra hlt; push Not at hlt
  have hten := hd.tendsto_slope_zero_left
  rw [Metric.tendsto_nhds] at hten
  have hev := eventually_nhdsWithin_iff.mp (hten (-f' / 2) (by linarith))
  obtain ⟨δ, hδ, hnear⟩ := Metric.eventually_nhds_iff.mp hev
  let h := min (δ / 2) ((t - a) / 2)
  have hh_pos : 0 < h := lt_min (half_pos hδ) (half_pos (sub_pos.mpr hat))
  have hneg : -h ∈ Set.Iio (0 : ℝ) := by simp [hh_pos]
  have hdist : dist (-h) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos hh_pos]
    linarith [min_le_left (δ / 2) ((t - a) / 2)]
  have hslope := hnear hdist hneg
  rw [Real.dist_eq, smul_eq_mul] at hslope
  have hlt0 : (-h)⁻¹ * (f (t + -h) - f t) < 0 := by linarith [(abs_lt.mp hslope).2]
  have hs_in : t + -h ∈ Set.Ico a t := ⟨by linarith [min_le_right (δ / 2) ((t - a) / 2)], by linarith⟩
  have hge0 : 0 ≤ (-h)⁻¹ * (f (t + -h) - f t) :=
    mul_nonneg_of_nonpos_of_nonpos (inv_nonpos.mpr (by linarith)) (sub_nonpos.mpr (hle _ hs_in))
  linarith

private lemma exists_first_nonneg_cl {g : ℝ → ℝ} {a b : ℝ} (_hab : a ≤ b)
    (hg_cont : ContinuousOn g (Set.Icc a b)) (hga : g a < 0)
    (hex : ∃ t ∈ Set.Icc a b, 0 ≤ g t) :
    ∃ t₀ ∈ Set.Ioc a b, g t₀ = 0 ∧ ∀ s ∈ Set.Ico a t₀, g s < 0 := by
  let S : Set ℝ := {t ∈ Set.Icc a b | 0 ≤ g t}
  have hS_ne : S.Nonempty := by obtain ⟨t, ht, hgt⟩ := hex; exact ⟨t, ht, hgt⟩
  have hS_bdd : BddBelow S := ⟨a, fun t ht => ht.1.1⟩
  have hS_cl : IsClosed S := hg_cont.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  let t₀ := sInf S
  have ht₀_mem : t₀ ∈ S := hS_cl.csInf_mem hS_ne hS_bdd
  have ht₀_gt : a < t₀ := by
    rcases eq_or_lt_of_le ht₀_mem.1.1 with heq | hgt
    · exfalso; linarith [ht₀_mem.2, heq ▸ hga]
    · exact hgt
  have hlt_before : ∀ s ∈ Set.Ico a t₀, g s < 0 := by
    intro s hs
    by_contra hge; push Not at hge
    have hmem : s ∈ S := ⟨⟨hs.1, le_trans (le_of_lt hs.2) ht₀_mem.1.2⟩, hge⟩
    have hle_s : t₀ ≤ s := csInf_le hS_bdd hmem
    linarith [hs.2]
  have hgt0 : g t₀ ≤ 0 := by
    by_contra hpos; push Not at hpos
    have hlim := hg_cont t₀ ht₀_mem.1
    rw [Metric.continuousWithinAt_iff] at hlim
    obtain ⟨δ, hδ, hclose⟩ := hlim (g t₀) hpos
    let s' := max a (t₀ - δ / 2)
    have hs'_lt : s' < t₀ := max_lt ht₀_gt (by linarith)
    have hs'_mem : s' ∈ Set.Icc a b := ⟨le_max_left _ _, le_trans (le_of_lt hs'_lt) ht₀_mem.1.2⟩
    have hdist : dist s' t₀ < δ := by
      rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hs'_lt)]
      linarith [le_max_right a (t₀ - δ / 2)]
    have hcl := hclose hs'_mem hdist
    rw [Real.dist_eq] at hcl
    have hgs'_lt : g s' < 0 := hlt_before s' ⟨le_max_left _ _, hs'_lt⟩
    linarith [(abs_lt.mp hcl).1]
  exact ⟨t₀, ⟨ht₀_gt, ht₀_mem.1.2⟩, le_antisymm hgt0 ht₀_mem.2, hlt_before⟩

private lemma continuousOn_sup'_univ_cl [Nonempty V] {f : V → ℝ → ℝ} {s : Set ℝ}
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

/-! ### Part 1: General-Graph Cooperative Positivity and Global Velocity Sign -/

/-- General-graph cooperative nonnegativity: if `q(t₁) ≥ 0` and
`q'_i = f_i(t) - c_i(t) q_i + ∑_j a_{ij}(t) (q_j - q_i)` with `a_{ij} ≥ 0`, `f_i ≥ 0`, and
`c_i(t) ≥ -M`, then `q(t, i) ≥ 0` for all `t ∈ [t₁, t₂]` and `i ∈ V`. -/
lemma general_graph_coop_nonneg (_G : ConnectomeGraph V) [Nonempty V]
    {a : ℝ → V → V → ℝ} {c f q : ℝ → V → ℝ} {t₁ t₂ M : ℝ} (h12 : t₁ ≤ t₂)
    (ha_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i j, 0 ≤ a t i j)
    (hc_lo : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, -M ≤ c t i)
    (hf_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ f t i)
    (hq_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => q s i)
      (f t i - c t i * q t i + ∑ j : V, a t i j * (q t j - q t i)) t)
    (hq1 : ∀ i, 0 ≤ q t₁ i) :
    ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ q t i := by
  intro t ht i
  by_contra hneg; push Not at hneg
  let K : ℝ := |M| + 1
  have hK_add : ∀ s ∈ Set.Icc t₁ t₂, ∀ k, 0 < K + c s k := fun s hs k => by
    have := hc_lo s hs k; have := le_abs_self M; dsimp only [K]; linarith
  let ε : ℝ := (-q t i) / (2 * Real.exp (K * (t - t₁)))
  have hε_pos : 0 < ε := div_pos (by linarith) (mul_pos two_pos (Real.exp_pos _))
  let h : V → ℝ → ℝ := fun k s => -ε * Real.exp (K * (s - t₁)) - q s k
  let H : ℝ → ℝ := fun s => Finset.univ.sup' Finset.univ_nonempty (fun k => h k s)
  have hh_d : ∀ k, ∀ s ∈ Set.Icc t₁ t₂, HasDerivAt (h k)
      (-ε * K * Real.exp (K * (s - t₁)) -
        (f s k - c s k * q s k + ∑ j : V, a s k j * (q s j - q s k))) s := by
    intro k s hs
    have he : HasDerivAt (fun r => -ε * Real.exp (K * (r - t₁)))
        (-ε * K * Real.exp (K * (s - t₁))) s := by
      have h1 : HasDerivAt (fun r => K * (r - t₁)) (K * 1) s :=
        ((hasDerivAt_id s).sub_const t₁).const_mul K
      exact (h1.exp.const_mul (-ε)).congr_deriv (by ring)
    exact he.sub (hq_d s hs k)
  have hH_cont : ContinuousOn H (Set.Icc t₁ t₂) :=
    continuousOn_sup'_univ_cl (fun k s hs => (hh_d k s hs).continuousAt.continuousWithinAt)
  have hH1 : H t₁ < 0 := by
    rw [Finset.sup'_lt_iff]; intro k _
    dsimp only [h]; rw [sub_self, mul_zero, Real.exp_zero, mul_one]
    linarith [hq1 k]
  have hHt : 0 ≤ H t := by
    have hhi : h i t = -q t i / 2 := by
      dsimp only [h, ε]; field_simp [ne_of_gt (Real.exp_pos (K * (t - t₁)))]; ring
    exact le_trans (by linarith) (Finset.le_sup' (f := fun k => h k t) (Finset.mem_univ i))
  obtain ⟨t₀, ht₀_Ioc, hH0, hHlt⟩ := exists_first_nonneg_cl h12 hH_cont hH1 ⟨t, ht, hHt⟩
  have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₂ := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
  obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun k => h k t₀) Finset.univ_nonempty
  have hi₀_0 : h i₀ t₀ = 0 := le_antisymm
    (le_trans (Finset.le_sup' (f := fun k => h k t₀) (Finset.mem_univ i₀)) (le_of_eq hH0))
    (le_trans (le_of_eq hH0.symm) (Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)))
  have hd_ge := hasDerivAt_nonneg_of_le_left_cl ht₀_Ioc.1 (hh_d i₀ t₀ ht₀_Icc) (fun s hs => by
    have : h i₀ s ≤ H s := Finset.le_sup' (f := fun k => h k s) (Finset.mem_univ i₀)
    linarith [hHlt s hs])
  have hq_eq : q t₀ i₀ = -ε * Real.exp (K * (t₀ - t₁)) := by dsimp only [h] at hi₀_0; linarith
  have hq_neg : q t₀ i₀ < 0 := by rw [hq_eq]; nlinarith [Real.exp_pos (K * (t₀ - t₁))]
  have hq_le : ∀ j, q t₀ i₀ ≤ q t₀ j := fun j => by
    have hj : h j t₀ ≤ h i₀ t₀ := hi₀_max j (Finset.mem_univ j)
    dsimp only [h] at hj; linarith
  have hsum_nn : 0 ≤ ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀) :=
    Finset.sum_nonneg (fun j _ => mul_nonneg (ha_nn t₀ ht₀_Icc i₀ j) (sub_nonneg.mpr (hq_le j)))
  have hKc_pos := hK_add t₀ ht₀_Icc i₀
  have hderiv_val : -ε * K * Real.exp (K * (t₀ - t₁)) -
      (f t₀ i₀ - c t₀ i₀ * q t₀ i₀ + ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀)) =
      (K + c t₀ i₀) * q t₀ i₀ - f t₀ i₀ - ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀) := by
    rw [hq_eq]; ring
  rw [hderiv_val] at hd_ge
  nlinarith [hf_nn t₀ ht₀_Icc i₀, hsum_nn, hKc_pos, hq_neg]

/-- General-graph cooperative strict positivity from strictly positive initial data: if `q(t₁) > 0`
and `c_i(t) ≤ M` on `[t₁, t₂]`, then `q(t, i) > 0` for all `t ∈ [t₁, t₂]` and `i ∈ V`. -/
lemma general_graph_coop_strictPos_of_pos_init (_G : ConnectomeGraph V) [Nonempty V]
    {a : ℝ → V → V → ℝ} {c f q : ℝ → V → ℝ} {t₁ t₂ M : ℝ} (h12 : t₁ ≤ t₂)
    (ha_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i j, 0 ≤ a t i j)
    (hc_hi : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, c t i ≤ M)
    (hf_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ f t i)
    (hq_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => q s i)
      (f t i - c t i * q t i + ∑ j : V, a t i j * (q t j - q t i)) t)
    (hq1 : ∀ i, 0 < q t₁ i) :
    ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 < q t i := by
  let η : ℝ := Finset.univ.inf' Finset.univ_nonempty (fun k => q t₁ k)
  have hη_pos : 0 < η := (Finset.lt_inf'_iff _).mpr (fun k _ => hq1 k)
  let K : ℝ := |M| + 1
  have hK_sub : ∀ s ∈ Set.Icc t₁ t₂, ∀ k, c s k < K := fun s hs k => by
    have := hc_hi s hs k; have := le_abs_self M; dsimp only [K]; linarith
  let h : V → ℝ → ℝ := fun k s => (η / 2) * Real.exp (-K * (s - t₁)) - q s k
  let H : ℝ → ℝ := fun s => Finset.univ.sup' Finset.univ_nonempty (fun k => h k s)
  have hh_d : ∀ k, ∀ s ∈ Set.Icc t₁ t₂, HasDerivAt (h k)
      ((η / 2) * (-K) * Real.exp (-K * (s - t₁)) -
        (f s k - c s k * q s k + ∑ j : V, a s k j * (q s j - q s k))) s := by
    intro k s hs
    have he : HasDerivAt (fun r => (η / 2) * Real.exp (-K * (r - t₁)))
        ((η / 2) * (-K) * Real.exp (-K * (s - t₁))) s := by
      have h1 : HasDerivAt (fun r => -K * (r - t₁)) (-K * 1) s :=
        ((hasDerivAt_id s).sub_const t₁).const_mul (-K)
      exact (h1.exp.const_mul (η / 2)).congr_deriv (by ring)
    exact he.sub (hq_d s hs k)
  have hH_cont : ContinuousOn H (Set.Icc t₁ t₂) :=
    continuousOn_sup'_univ_cl (fun k s hs => (hh_d k s hs).continuousAt.continuousWithinAt)
  have hH1 : H t₁ < 0 := by
    rw [Finset.sup'_lt_iff]; intro k _
    dsimp only [h]; rw [sub_self, mul_zero, Real.exp_zero, mul_one]
    have := Finset.inf'_le (f := fun j => q t₁ j) (Finset.mem_univ k)
    linarith
  intro t ht i
  by_contra hle; push Not at hle
  have hHt : 0 ≤ H t := by
    have hpos_e : 0 < (η / 2) * Real.exp (-K * (t - t₁)) := mul_pos (half_pos hη_pos) (Real.exp_pos _)
    exact le_trans (by dsimp only [h]; linarith) (Finset.le_sup' (f := fun k => h k t) (Finset.mem_univ i))
  obtain ⟨t₀, ht₀_Ioc, hH0, hHlt⟩ := exists_first_nonneg_cl h12 hH_cont hH1 ⟨t, ht, hHt⟩
  have ht₀_Icc : t₀ ∈ Set.Icc t₁ t₂ := ⟨le_of_lt ht₀_Ioc.1, ht₀_Ioc.2⟩
  obtain ⟨i₀, _, hi₀_max⟩ := Finset.exists_max_image Finset.univ (fun k => h k t₀) Finset.univ_nonempty
  have hi₀_0 : h i₀ t₀ = 0 := le_antisymm
    (le_trans (Finset.le_sup' (f := fun k => h k t₀) (Finset.mem_univ i₀)) (le_of_eq hH0))
    (le_trans (le_of_eq hH0.symm) (Finset.sup'_le _ _ (fun j hj => hi₀_max j hj)))
  have hd_ge := hasDerivAt_nonneg_of_le_left_cl ht₀_Ioc.1 (hh_d i₀ t₀ ht₀_Icc) (fun s hs => by
    have : h i₀ s ≤ H s := Finset.le_sup' (f := fun k => h k s) (Finset.mem_univ i₀)
    linarith [hHlt s hs])
  have hq_eq : q t₀ i₀ = (η / 2) * Real.exp (-K * (t₀ - t₁)) := by dsimp only [h] at hi₀_0; linarith
  have hq_pos : 0 < q t₀ i₀ := by rw [hq_eq]; exact mul_pos (half_pos hη_pos) (Real.exp_pos _)
  have hq_le : ∀ j, q t₀ i₀ ≤ q t₀ j := fun j => by
    have hj : h j t₀ ≤ h i₀ t₀ := hi₀_max j (Finset.mem_univ j)
    dsimp only [h] at hj; linarith
  have hsum_nn : 0 ≤ ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀) :=
    Finset.sum_nonneg (fun j _ => mul_nonneg (ha_nn t₀ ht₀_Icc i₀ j) (sub_nonneg.mpr (hq_le j)))
  have hderiv_val : (η / 2) * (-K) * Real.exp (-K * (t₀ - t₁)) -
      (f t₀ i₀ - c t₀ i₀ * q t₀ i₀ + ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀)) =
      (c t₀ i₀ - K) * q t₀ i₀ - f t₀ i₀ - ∑ j : V, a t₀ i₀ j * (q t₀ j - q t₀ i₀) := by
    rw [hq_eq]; ring
  rw [hderiv_val] at hd_ge
  nlinarith [hf_nn t₀ ht₀_Icc i₀, hsum_nn, hK_sub t₀ ht₀_Icc i₀, hq_pos]

/-- General-graph cooperative strict positivity from nonnegative initial data and positive forcing
at one node `i₀` on `(t₁, t₂]`. -/
lemma general_graph_coop_strictPos_of_forcing_pos (G : ConnectomeGraph V) [Nonempty V]
    {a : ℝ → V → V → ℝ} {c f q : ℝ → V → ℝ} {t₁ t₂ M : ℝ} (h12 : t₁ < t₂)
    (ha_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i j, 0 ≤ a t i j)
    (ha_edge : ∀ t ∈ Set.Icc t₁ t₂, ∀ i j, 0 < G.W i j → 0 < a t i j)
    (hc_lo : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, -M ≤ c t i)
    (hf_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ f t i)
    (i₀ : V) (hf_pos : ∀ t ∈ Set.Ioc t₁ t₂, 0 < f t i₀)
    (hq_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => q s i)
      (f t i - c t i * q t i + ∑ j : V, a t i j * (q t j - q t i)) t)
    (hq1 : ∀ i, 0 ≤ q t₁ i) :
    ∀ t ∈ Set.Ioc t₁ t₂, ∀ i, 0 < q t i := by
  have hnn := G.general_graph_coop_nonneg (le_of_lt h12) ha_nn hc_lo hf_nn hq_d hq1
  intro t ht i
  have ht_Icc : t ∈ Set.Icc t₁ t₂ := ⟨le_of_lt ht.1, ht.2⟩
  rcases eq_or_lt_of_le (hnn t ht_Icc i) with h0 | hpos
  · exfalso
    have hprop : ∀ k : V, q t k = 0 → ∀ j : V, 0 < G.W k j → q t j = 0 := by
      intro k hk j hWkj
      have hle : 0 ≤ -(f t k - c t k * q t k + ∑ l : V, a t k l * (q t l - q t k)) :=
        hasDerivAt_nonneg_of_le_left_cl ht.1 (hq_d t ht_Icc k).neg (fun s hs => by
          have hs_Icc : s ∈ Set.Icc t₁ t₂ := ⟨hs.1, le_trans (le_of_lt hs.2) ht.2⟩
          have hs_nn := hnn s hs_Icc k
          show -q s k ≤ -q t k
          linarith)
      rw [hk, mul_zero, sub_zero] at hle
      have hterm_nn : ∀ l ∈ Finset.univ, 0 ≤ a t k l * (q t l - 0) := fun l _ =>
        mul_nonneg (ha_nn t ht_Icc k l) (by linarith [hnn t ht_Icc l])
      have hsum_ge : a t k j * (q t j - 0) ≤ ∑ l : V, a t k l * (q t l - 0) :=
        Finset.single_le_sum hterm_nn (Finset.mem_univ j)
      have hprod_le : a t k j * q t j ≤ 0 := by linarith [hf_nn t ht_Icc k]
      have haj_pos : 0 < a t k j := ha_edge t ht_Icc k j hWkj
      have hqj_nn : 0 ≤ q t j := hnn t ht_Icc j
      nlinarith
    have hall_zero : ∀ k : V, q t k = 0 := by
      intro k
      have hwalk : Relation.ReflTransGen (fun u v => 0 < G.W u v) i k := G.connected i k
      induction hwalk with
      | refl => exact h0.symm
      | @tail b d _ hbd ih => exact hprop b ih d hbd
    have hi₀_0 : q t i₀ = 0 := hall_zero i₀
    have hle : 0 ≤ -(f t i₀ - c t i₀ * q t i₀ + ∑ l : V, a t i₀ l * (q t l - q t i₀)) :=
      hasDerivAt_nonneg_of_le_left_cl ht.1 (hq_d t ht_Icc i₀).neg (fun s hs => by
        have hs_Icc : s ∈ Set.Icc t₁ t₂ := ⟨hs.1, le_trans (le_of_lt hs.2) ht.2⟩
        have hs_nn := hnn s hs_Icc i₀
        show -q s i₀ ≤ -q t i₀
        linarith)
    rw [hi₀_0, mul_zero, sub_zero] at hle
    have hsum_nn : 0 ≤ ∑ l : V, a t i₀ l * (q t l - 0) :=
      Finset.sum_nonneg (fun l _ => mul_nonneg (ha_nn t ht_Icc i₀ l) (by linarith [hnn t ht_Icc l]))
    linarith [hf_pos t ht]
  · exact hpos

/-- **Global Strict Negative Velocity under Nonnegative `β` (All Connected Graphs `G`, Arbitrary `ρ > 0`)**:
On EVERY connected graph `G`, if `y(t₁) = y(t₂) = 0` and `β_i = ρ α'_i - α_i ≥ 0` for all `i ∈ V`
with `0 < β_{i₀}` at some node `i₀`, then `G.logitVel ρ α (u t) i < 0` strictly at EVERY node
`i ∈ V` and EVERY time `t ∈ [t₂, t₃]`! -/
theorem general_graph_logitVel_neg_of_beta_pos (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : V → ℝ} {u y : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ}
    (h12 : t₁ < t₂) (h23 : t₂ ≤ t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0)
    (hβ_nn : ∀ i, 0 ≤ ρ * α' i - α i)
    (i₀ : V) (hβ_pos : 0 < ρ * α' i₀ - α i₀) :
    ∀ t ∈ Set.Icc t₂ t₃, ∀ i : V, G.logitVel ρ α (u t) i < 0 := by
  have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
    ⟨fun t ht => hsol.1 t (Set.Icc_subset_Icc_right h23 ht),
     fun t ht => hsol.2 t (Set.Icc_subset_Icc_right h23 ht)⟩
  have hsol23 : G.IsFKPPSolution ρ α u (Set.Icc t₂ t₃) :=
    ⟨fun t ht => hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht),
     fun t ht => hsol.2 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)⟩
  let w : ℝ → V → ℝ := fun t i => y t i / logVar (u t) i
  let wt : ℝ → V → ℝ := fun t i => ρ * w t i - (t - t₁) * G.logitVel ρ α (u t) i
  let a : ℝ → V → V → ℝ := fun t i j => ρ * (G.W i j * (logVar (u t) j / logVar (u t) i))
  let c : ℝ → V → ℝ := fun t i => ρ * ∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)
  have ha_nn : ∀ t ∈ Set.Icc t₁ t₃, ∀ i j, 0 ≤ a t i j := fun t ht i j =>
    mul_nonneg (le_of_lt hρ) (mul_nonneg (G.W_nonneg i j)
      (div_nonneg (le_of_lt (logVar_pos (hsol.1 t ht) j)) (le_of_lt (logVar_pos (hsol.1 t ht) i))))
  have ha_edge : ∀ t ∈ Set.Icc t₁ t₃, ∀ i j, 0 < G.W i j → 0 < a t i j := fun t ht i j hW =>
    mul_pos hρ (mul_pos hW (div_pos (logVar_pos (hsol.1 t ht) j) (logVar_pos (hsol.1 t ht) i)))
  have hc_nn : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, 0 ≤ c t i := fun t ht i =>
    mul_nonneg (le_of_lt hρ) (Finset.sum_nonneg (fun j _ =>
      mul_nonneg (G.W_nonneg i j) (div_nonneg (sq_nonneg _) (le_of_lt (logVar_pos (hsol.1 t ht) i)))))
  have hwt_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => wt s i)
      ((ρ * α' i - α i) - c t i * wt t i + ∑ j : V, a t i j * (wt t j - wt t i)) t := by
    intro t ht i
    have hw_d := (G.hasDerivAt_logitSensitivity_of_uSensitivity hsol12 hy12 ht i).const_mul ρ
    have hz_d := ((hasDerivAt_id t).sub_const t₁).mul (G.hasDerivAt_logitVel_dissipative_form hsol12 ht i)
    have hd : HasDerivAt (fun s => wt s i) _ t := hw_d.sub hz_d
    refine hd.congr_deriv ?_
    have hsum_eq : ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) -
        (t - t₁) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
        ∑ j : V, a t i j * (wt t j - wt t i) := by
      have h1 : ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) -
          (t - t₁) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
            (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
          ρ * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i) -
            (t - t₁) * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) := by ring
      rw [h1, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by dsimp only [a, wt]; ring)
    have hvel_eq : ρ * (α' i - G.diffRatio (u t) i) - G.logitVel ρ α (u t) i = ρ * α' i - α i := by
      unfold logitVel; ring
    dsimp only [c, wt, id] at hsum_eq ⊢
    linear_combination hsum_eq + hvel_eq
  have hwt_pos_t2 : ∀ i, 0 < wt t₂ i :=
    G.general_graph_coop_strictPos_of_forcing_pos h12
      (fun t ht => ha_nn t (Set.Icc_subset_Icc_right h23 ht))
      (fun t ht => ha_edge t (Set.Icc_subset_Icc_right h23 ht))
      (M := 0) (fun t ht i => by linarith [hc_nn t (Set.Icc_subset_Icc_right h23 ht) i])
      (fun _ _ i => hβ_nn i) i₀ (fun _ _ => hβ_pos) hwt_d
      (fun i => by dsimp only [wt, w]; simp [hy1])
      t₂ ⟨h12, le_refl t₂⟩
  have hv_t2_pos : ∀ i : V, 0 < -G.logitVel ρ α (u t₂) i := by
    intro i
    have h1 := hwt_pos_t2 i
    have hw2 : w t₂ i = 0 := by dsimp only [w]; have hy2i : y t₂ i = 0 := congr_fun hy2 i; rw [hy2i, zero_div]
    have hwt2 : wt t₂ i = (t₂ - t₁) * (-G.logitVel ρ α (u t₂) i) := by
      dsimp only [wt]; rw [hw2]; ring
    rw [hwt2] at h1
    nlinarith [sub_pos.mpr h12]
  have hc_cont : ∀ i : V, ContinuousOn (fun t => c t i) (Set.Icc t₂ t₃) := by
    intro i
    have hu_c : ∀ k, ContinuousOn (fun t => u t k) (Set.Icc t₂ t₃) :=
      fun k t ht => (hsol23.2 t ht k).continuousAt.continuousWithinAt
    have hp_c : ContinuousOn (fun t => logVar (u t) i) (Set.Icc t₂ t₃) :=
      (hu_c i).mul (continuousOn_const.sub (hu_c i))
    have hsum : ∀ (S : Finset V), ContinuousOn (fun t => ∑ j ∈ S,
        G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) (Set.Icc t₂ t₃) := by
      intro S
      induction S using Finset.induction_on with
      | empty => simpa using continuousOn_const
      | insert b s hb ih =>
        have hterm : ContinuousOn (fun t => G.W i b * ((u t i - u t b) ^ 2 / logVar (u t) i)) (Set.Icc t₂ t₃) :=
          continuousOn_const.mul ((((hu_c i).sub (hu_c b)).pow 2).div hp_c
            (fun t ht => ne_of_gt (logVar_pos (hsol23.1 t ht) i)))
        convert hterm.add ih using 1; ext t; exact Finset.sum_insert hb
    exact continuousOn_const.mul (hsum Finset.univ)
  obtain ⟨M, hM⟩ := isCompact_Icc.exists_bound_of_continuousOn (continuousOn_sup'_univ_cl hc_cont)
  have hc_hi : ∀ t ∈ Set.Icc t₂ t₃, ∀ i, c t i ≤ M := fun t ht i => by
    have h1 := Finset.le_sup' (f := fun k => c t k) (Finset.mem_univ i)
    have h2 : |Finset.univ.sup' Finset.univ_nonempty (fun k => c t k)| ≤ M := by
      simpa [Real.norm_eq_abs] using hM t ht
    linarith [le_abs_self (Finset.univ.sup' Finset.univ_nonempty (fun k => c t k))]
  have hv_d : ∀ t ∈ Set.Icc t₂ t₃, ∀ i, HasDerivAt (fun s => -G.logitVel ρ α (u s) i)
      (0 - c t i * (-G.logitVel ρ α (u t) i) +
        ∑ j : V, a t i j * ((-G.logitVel ρ α (u t) j) - (-G.logitVel ρ α (u t) i))) t := by
    intro t ht i
    have hd := (G.hasDerivAt_logitVel_dissipative_form hsol23 ht i).neg
    refine hd.congr_deriv ?_
    have hsum_neg : -(ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
          (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
        ∑ j : V, a t i j * ((-G.logitVel ρ α (u t) j) - (-G.logitVel ρ α (u t) i)) := by
      rw [← mul_neg, ← Finset.sum_neg_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by dsimp only [a]; ring)
    dsimp only [c] at hsum_neg ⊢
    linear_combination hsum_neg
  have hv_pos := G.general_graph_coop_strictPos_of_pos_init h23
    (fun t ht => ha_nn t (Set.Icc_subset_Icc_left (le_of_lt h12) ht))
    hc_hi (fun _ _ _ => le_refl 0) hv_d hv_t2_pos
  intro t ht i; linarith [hv_pos t ht i]

/-! ### Part 2: Exact Damping-Free Clock-Lag Markov ODE (All Connected Graphs `G`) -/

/-- **Exact Damping-Free Reversible Markov ODE for Nodal Clock Lags (All Connected Graphs `G`)**:
Define the nodal clock lag `τ_i(t) := -(y_i(t) / logVar (u t) i) / z'_i(t) = -w_i(t) / z'_i(t)`.
Whenever `z'_i(t) ≠ 0` for all `i ∈ V`, the nonlinear damping `-ρ c_i(t)` cancels identically and
`τ` solves the exact conservative reversible Markov ODE:
`τ'_i = (ρ α'_i - α_i + z'_i) / (ρ (-z'_i)) + ρ ∑_j W_{ij} (u'_j / u'_i) (τ_j - τ_i)`. -/
theorem hasDerivAt_clockLag_markov_form (G : ConnectomeGraph V)
    {ρ : ℝ} (hρ : ρ ≠ 0) {α α' : V → ℝ} {u y : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I)
    (hy : ∀ t ∈ I, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    {t : ℝ} (ht : t ∈ I) (hz_ne : ∀ k : V, G.logitVel ρ α (u t) k ≠ 0) (i : V) :
    HasDerivAt (fun s => -(y s i / logVar (u s) i) / G.logitVel ρ α (u s) i)
      (((ρ * α' i - α i) + G.logitVel ρ α (u t) i) / (ρ * (-G.logitVel ρ α (u t) i)) +
        ρ * ∑ j : V, G.W i j *
          ((logVar (u t) j * G.logitVel ρ α (u t) j) / (logVar (u t) i * G.logitVel ρ α (u t) i)) *
          ((-(y t j / logVar (u t) j) / G.logitVel ρ α (u t) j) -
           (-(y t i / logVar (u t) i) / G.logitVel ρ α (u t) i))) t := by
  let w : ℝ → V → ℝ := fun s k => y s k / logVar (u s) k
  let z' : ℝ → V → ℝ := fun s k => G.logitVel ρ α (u s) k
  have hw_d := (G.hasDerivAt_logitSensitivity_of_uSensitivity hsol hy ht i).neg
  have hz_d := G.hasDerivAt_logitVel_dissipative_form hsol ht i
  have hq := hw_d.div hz_d (hz_ne i)
  refine hq.congr_deriv ?_
  have hp_i : logVar (u t) i ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) i)
  have hz_i : z' t i ≠ 0 := hz_ne i
  have hsum_eq :
      (-(ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) * z' t i -
       (-w t i) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (z' t j - z' t i))) /
        (z' t i) ^ 2 =
      ρ * ∑ j : V, G.W i j *
        ((logVar (u t) j * z' t j) / (logVar (u t) i * z' t i)) *
        ((-w t j / z' t j) - (-w t i / z' t i)) := by
    have hnum : -(ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) * z' t i -
        (-w t i) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (z' t j - z' t i)) =
        ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t i * z' t j - w t j * z' t i) := by
      have h1 : -(ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) * z' t i -
          (-w t i) * (ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (z' t j - z' t i)) =
          ρ * (-(z' t i * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (w t j - w t i)) +
            w t i * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) * (z' t j - z' t i)) := by ring
      rw [h1]; congr 1
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hnum, mul_div_assoc, Finset.sum_div]
    congr 1
    refine Finset.sum_congr rfl (fun j _ => ?_)
    have hzj : z' t j ≠ 0 := hz_ne j
    field_simp [hp_i, hz_i, hzj]
    ring
  have hforce : -(α' i - G.diffRatio (u t) i) * z' t i / (z' t i) ^ 2 =
      ((ρ * α' i - α i) + z' t i) / (ρ * (-z' t i)) := by
    have hvel : ρ * (α' i - G.diffRatio (u t) i) = (ρ * α' i - α i) + z' t i := by
      dsimp only [z']; unfold logitVel; ring
    field_simp [hρ, hz_i]
    linarith [hvel]
  dsimp only [w, z'] at hsum_eq hforce ⊢
  simp only [Pi.neg_apply]
  rw [← hforce, ← hsum_eq]
  field_simp [hz_i]; ring

/-! ### Part 3: Sharp `K₂` Ratio-Order Exclusion and Log-Velocity Maximum Principle -/

/-- **Clock-Lag Integrating-Factor Exclusion on `K₂` (Arbitrary `ρ > 0`)**:
In the ordered same-sign branch `0 < β₀ < β₁` on `K₂`, if `β₁ (-z'_0(t)) ≥ β₀ (-z'_1(t))`
(equivalently `r₁(t) ≥ r₀(t)` / `W_A(t) ≤ 0`) for all `t ∈ [t₂, t₃]`, then `y(t₃) = 0` is
IMPOSSIBLE! Proved via the explicit closed-form scalar integrating factor
`η₁(t) = 1 + exp(P(t)) ∫_{t₂}^t c₁₀(s) exp(-P(s)) ds ≥ 1`. -/
theorem k2_infinitesimal_m3_impossible_of_ratio_order (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ : ℝ} (h12 : t₁ < t₂) (h23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0)
    (hβ0 : 0 < ρ * α' 0 - α 0) (hβ01 : ρ * α' 0 - α 0 < ρ * α' 1 - α 1)
    (hratio : ∀ t ∈ Set.Icc t₂ t₃,
      (ρ * α' 0 - α 0) * (-G.logitVel ρ α (u t) 1) ≤ (ρ * α' 1 - α 1) * (-G.logitVel ρ α (u t) 0)) :
    False := by
  let β : Fin 2 → ℝ := fun i => ρ * α' i - α i
  have hβ1 : 0 < β 1 := lt_trans hβ0 hβ01
  have hβ_nn : ∀ i : Fin 2, 0 ≤ β i := fun i => by
    fin_cases i
    · exact le_of_lt hβ0
    · exact le_of_lt hβ1
  have hsol12 : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂) :=
    ⟨fun t ht => hsol.1 t (Set.Icc_subset_Icc_right (le_of_lt h23) ht),
     fun t ht => hsol.2 t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)⟩
  have hsol23 : G.IsFKPPSolution ρ α u (Set.Icc t₂ t₃) :=
    ⟨fun t ht => hsol.1 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht),
     fun t ht => hsol.2 t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)⟩
  have hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)
  have hy23 : ∀ t ∈ Set.Icc t₂ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_left (le_of_lt h12) ht)
  have hz_neg : ∀ t ∈ Set.Icc t₂ t₃, ∀ i : Fin 2, G.logitVel ρ α (u t) i < 0 :=
    G.general_graph_logitVel_neg_of_beta_pos hρ h12 (le_of_lt h23) hsol hy12 hy1 hy2 hβ_nn 1 hβ1
  have hsup_eq : Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |ρ * α' k - α k|) = β 1 := by
    have h0 : |ρ * α' 0 - α 0| = β 0 := abs_of_pos hβ0
    have h1 : |ρ * α' 1 - α 1| = β 1 := abs_of_pos hβ1
    apply le_antisymm
    · refine Finset.sup'_le _ _ (fun k _ => ?_)
      fin_cases k
      · change |ρ * α' 0 - α 0| ≤ β 1; rw [h0]; exact le_of_lt hβ01
      · change |ρ * α' 1 - α 1| ≤ β 1; rw [h1]
    · calc β 1 = |ρ * α' 1 - α 1| := h1.symm
        _ ≤ Finset.univ.sup' Finset.univ_nonempty (fun k : Fin 2 => |ρ * α' k - α k|) :=
          Finset.le_sup' (f := fun k : Fin 2 => |ρ * α' k - α k|) (Finset.mem_univ (1 : Fin 2))
  have hspeed_t2 : ∀ i : Fin 2, |G.logitVel ρ α (u t₂) i| < β 1 := by
    have h := G.general_graph_logitVel_lt_beta_linf hρ h12 hsol12 hnot_unif hy12 hy1 hy2
      (by rwa [hsup_eq])
    intro i; have hi := h i; rwa [hsup_eq] at hi
  have hH1_pos : ∀ t ∈ Set.Icc t₂ t₃, 0 < β 1 + G.logitVel ρ α (u t) 1 := by
    have hmin_mono := G.logitVelMin_monotone (le_of_lt hρ) hsol23
    intro t ht
    have hle1 : G.logitVelMin ρ α (u t₂) ≤ G.logitVelMin ρ α (u t) :=
      hmin_mono (Set.left_mem_Icc.mpr (le_of_lt h23)) ht ht.1
    have hle2 : G.logitVelMin ρ α (u t) ≤ G.logitVel ρ α (u t) 1 := by
      unfold logitVelMin
      exact le_trans (min_le_right _ _)
        (Finset.inf'_le (f := fun i : Fin 2 => G.logitVel ρ α (u t) i) (Finset.mem_univ (1 : Fin 2)))
    have hgt_min : -β 1 < G.logitVelMin ρ α (u t₂) := by
      unfold logitVelMin
      refine lt_min (by linarith) ?_
      obtain ⟨j₀, _, hj₀⟩ := Finset.exists_min_image Finset.univ (fun i : Fin 2 => G.logitVel ρ α (u t₂) i)
        Finset.univ_nonempty
      have hinf_ge : G.logitVel ρ α (u t₂) j₀ ≤
          Finset.univ.inf' Finset.univ_nonempty (fun i : Fin 2 => G.logitVel ρ α (u t₂) i) :=
        Finset.le_inf' _ _ (fun j _ => hj₀ j (Finset.mem_univ j))
      linarith [(abs_lt.mp (hspeed_t2 j₀)).1]
    linarith
  let τ : ℝ → Fin 2 → ℝ := fun t i => -(y t i / logVar (u t) i) / G.logitVel ρ α (u t) i
  let udot : ℝ → Fin 2 → ℝ := fun t i => logVar (u t) i * G.logitVel ρ α (u t) i
  let c01 : ℝ → ℝ := fun t => ρ * G.W 0 1 * (udot t 1 / udot t 0)
  let c10 : ℝ → ℝ := fun t => ρ * G.W 1 0 * (udot t 0 / udot t 1)
  let g : ℝ → Fin 2 → ℝ := fun t i => (β i + G.logitVel ρ α (u t) i) / (ρ * (-G.logitVel ρ α (u t) i))
  have hudot_neg : ∀ t ∈ Set.Icc t₂ t₃, ∀ i : Fin 2, udot t i < 0 := fun t ht i =>
    mul_neg_of_pos_of_neg (logVar_pos (hsol23.1 t ht) i) (hz_neg t ht i)
  have hW01_pos : 0 < G.W 0 1 := by
    have hconn := G.connected (0 : Fin 2) 1
    rcases Relation.ReflTransGen.cases_head hconn with h01 | ⟨b, h0b, _⟩
    · exact absurd h01 (by decide)
    · fin_cases b
      · exfalso; have h00 : G.W 0 0 = 0 := G.W_diag 0; change 0 < G.W 0 0 at h0b; linarith
      · exact h0b
  have hW10_pos : 0 < G.W 1 0 := by rw [G.W_symm]; exact hW01_pos
  have hc01_pos : ∀ t ∈ Set.Icc t₂ t₃, 0 < c01 t := fun t ht =>
    mul_pos (mul_pos hρ hW01_pos) (div_pos_of_neg_of_neg (hudot_neg t ht 1) (hudot_neg t ht 0))
  have hc10_pos : ∀ t ∈ Set.Icc t₂ t₃, 0 < c10 t := fun t ht =>
    mul_pos (mul_pos hρ hW10_pos) (div_pos_of_neg_of_neg (hudot_neg t ht 0) (hudot_neg t ht 1))
  have hu_cont : ∀ i : Fin 2, ContinuousOn (fun t => u t i) (Set.Icc t₂ t₃) :=
    fun i t ht => (hsol23.2 t ht i).continuousAt.continuousWithinAt
  have hudot_cont : ∀ i : Fin 2, ContinuousOn (fun t => udot t i) (Set.Icc t₂ t₃) := by
    intro i
    have hlv : ContinuousOn (fun t => logVar (u t) i) (Set.Icc t₂ t₃) :=
      (hu_cont i).mul (continuousOn_const.sub (hu_cont i))
    have hvel : ContinuousOn (fun t => G.logitVel ρ α (u t) i) (Set.Icc t₂ t₃) :=
      fun t ht => (G.hasDerivAt_logitVel_dissipative_form hsol23 ht i).continuousAt.continuousWithinAt
    exact hlv.mul hvel
  have hc01_cont : ContinuousOn c01 (Set.Icc t₂ t₃) :=
    continuousOn_const.mul ((hudot_cont 1).div (hudot_cont 0) (fun t ht => ne_of_lt (hudot_neg t ht 0)))
  have hc10_cont : ContinuousOn c10 (Set.Icc t₂ t₃) :=
    continuousOn_const.mul ((hudot_cont 0).div (hudot_cont 1) (fun t ht => ne_of_lt (hudot_neg t ht 1)))
  -- Extend `c01` and `c10` continuously to all of `ℝ` by clamping to `[t₂, t₃]` for seamless FTC!
  let clamp : ℝ → ℝ := fun s => max t₂ (min t₃ s)
  have hclamp_cont : Continuous clamp := continuous_const.max (continuous_const.min continuous_id)
  have hclamp_mem : ∀ s : ℝ, clamp s ∈ Set.Icc t₂ t₃ := fun s =>
    ⟨le_max_left _ _, max_le (le_of_lt h23) (min_le_left _ _)⟩
  have hclamp_eq : ∀ s ∈ Set.Icc t₂ t₃, clamp s = s := fun s hs => by
    dsimp only [clamp]; rw [min_eq_right hs.2, max_eq_right hs.1]
  let c01e : ℝ → ℝ := fun s => c01 (clamp s)
  let c10e : ℝ → ℝ := fun s => c10 (clamp s)
  have hc01e_cont : Continuous c01e := hc01_cont.comp_continuous hclamp_cont hclamp_mem
  have hc10e_cont : Continuous c10e := hc10_cont.comp_continuous hclamp_cont hclamp_mem
  have hsum_ce_cont : Continuous (fun s => c01e s + c10e s) := hc01e_cont.add hc10e_cont
  let P : ℝ → ℝ := fun t => ∫ s in t₂..t, (c01e s + c10e s)
  have hP_d : ∀ t : ℝ, HasDerivAt P (c01e t + c10e t) t := fun t =>
    intervalIntegral.integral_hasDerivAt_right (hsum_ce_cont.intervalIntegrable _ _)
      hsum_ce_cont.aestronglyMeasurable.stronglyMeasurableAtFilter hsum_ce_cont.continuousAt
  have hP_cont : Continuous P := continuous_iff_continuousAt.mpr (fun t => (hP_d t).continuousAt)
  let Q : ℝ → ℝ := fun t => ∫ s in t₂..t, c10e s * Real.exp (-P s)
  have hQe_cont : Continuous (fun s => c10e s * Real.exp (-P s)) :=
    hc10e_cont.mul (Real.continuous_exp.comp hP_cont.neg)
  have hQ_d : ∀ t : ℝ, HasDerivAt Q (c10e t * Real.exp (-P t)) t := fun t =>
    intervalIntegral.integral_hasDerivAt_right (hQe_cont.intervalIntegrable _ _)
      hQe_cont.aestronglyMeasurable.stronglyMeasurableAtFilter hQe_cont.continuousAt
  have hQ_cont : Continuous Q := continuous_iff_continuousAt.mpr (fun t => (hQ_d t).continuousAt)
  let η₁ : ℝ → ℝ := fun t => 1 + Real.exp (P t) * Q t
  have hη₁_cont : ContinuousOn η₁ (Set.Icc t₂ t₃) :=
    (continuous_const.add ((Real.continuous_exp.comp hP_cont).mul hQ_cont)).continuousOn
  have hη₁_ge_one : ∀ t ∈ Set.Icc t₂ t₃, 1 ≤ η₁ t := by
    intro t ht
    have hQ_nn : 0 ≤ Q t := intervalIntegral.integral_nonneg ht.1 (fun s hs => by
      have hs_Icc : s ∈ Set.Icc t₂ t₃ := ⟨hs.1, le_trans hs.2 ht.2⟩
      have hc10s : c10e s = c10 s := congr_arg c10 (hclamp_eq s hs_Icc)
      rw [hc10s]
      exact mul_nonneg (le_of_lt (hc10_pos s hs_Icc)) (le_of_lt (Real.exp_pos _)))
    dsimp only [η₁]; nlinarith [Real.exp_pos (P t)]
  have hη₁_d : ∀ t ∈ Set.Ioo t₂ t₃, HasDerivAt η₁ ((c01 t + c10 t) * η₁ t - c01 t) t := by
    intro t ht
    have ht_Icc : t ∈ Set.Icc t₂ t₃ := ⟨le_of_lt ht.1, le_of_lt ht.2⟩
    have h01t : c01e t = c01 t := congr_arg c01 (hclamp_eq t ht_Icc)
    have h10t : c10e t = c10 t := congr_arg c10 (hclamp_eq t ht_Icc)
    have hd : HasDerivAt η₁ (0 + (Real.exp (P t) * (c01e t + c10e t) * Q t +
        Real.exp (P t) * (c10e t * Real.exp (-P t)))) t :=
      (hasDerivAt_const t (1 : ℝ)).add (((hP_d t).exp).mul (hQ_d t))
    refine hd.congr_deriv ?_
    rw [h01t, h10t]
    have hexp_cancel : Real.exp (P t) * Real.exp (-P t) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    dsimp only [η₁]
    calc 0 + (Real.exp (P t) * (c01 t + c10 t) * Q t + Real.exp (P t) * (c10 t * Real.exp (-P t)))
        = (c01 t + c10 t) * (Real.exp (P t) * Q t) + c10 t * (Real.exp (P t) * Real.exp (-P t)) := by ring
      _ = (c01 t + c10 t) * (Real.exp (P t) * Q t) + c10 t * 1 := by rw [hexp_cancel]
      _ = (c01 t + c10 t) * (1 + Real.exp (P t) * Q t) - c01 t := by ring
  have hτ_d : ∀ t ∈ Set.Icc t₂ t₃,
      HasDerivAt (fun s => τ s 0) (g t 0 + c01 t * (τ t 1 - τ t 0)) t ∧
      HasDerivAt (fun s => τ s 1) (g t 1 + c10 t * (τ t 0 - τ t 1)) t := by
    intro t ht
    have hne : ∀ k : Fin 2, G.logitVel ρ α (u t) k ≠ 0 := fun k => ne_of_lt (hz_neg t ht k)
    constructor
    · refine (G.hasDerivAt_clockLag_markov_form (ne_of_gt hρ) hsol23 hy23 ht hne 0).congr_deriv ?_
      rw [Fin.sum_univ_two]; simp only [G.W_diag, zero_mul, zero_add]
      dsimp only [g, c01, udot, τ, β]; ring
    · refine (G.hasDerivAt_clockLag_markov_form (ne_of_gt hρ) hsol23 hy23 ht hne 1).congr_deriv ?_
      rw [Fin.sum_univ_two]; simp only [G.W_diag, zero_mul, add_zero]
      dsimp only [g, c10, udot, τ, β]; ring
  let Φ : ℝ → ℝ := fun t => (1 - η₁ t) * τ t 0 + η₁ t * τ t 1
  have hΦ_cont : ContinuousOn Φ (Set.Icc t₂ t₃) := by
    have hτ0 : ContinuousOn (fun s => τ s 0) (Set.Icc t₂ t₃) :=
      fun t ht => (hτ_d t ht).1.continuousAt.continuousWithinAt
    have hτ1 : ContinuousOn (fun s => τ s 1) (Set.Icc t₂ t₃) :=
      fun t ht => (hτ_d t ht).2.continuousAt.continuousWithinAt
    exact ((continuousOn_const.sub hη₁_cont).mul hτ0).add (hη₁_cont.mul hτ1)
  have hΦ_d : ∀ t ∈ Set.Ioo t₂ t₃,
      HasDerivAt Φ (g t 1 + (η₁ t - 1) * (g t 1 - g t 0)) t := by
    intro t ht
    have ht_Icc : t ∈ Set.Icc t₂ t₃ := ⟨le_of_lt ht.1, le_of_lt ht.2⟩
    have h1 := ((hasDerivAt_const t (1 : ℝ)).sub (hη₁_d t ht)).mul (hτ_d t ht_Icc).1
    have h2 := (hη₁_d t ht).mul (hτ_d t ht_Icc).2
    refine (h1.add h2).congr_deriv ?_
    dsimp only [Pi.sub_apply]; ring
  have hΦ_t2 : Φ t₂ = 0 := by
    dsimp only [Φ, τ]
    have h0 : y t₂ 0 = 0 := congr_fun hy2 0
    have h1 : y t₂ 1 = 0 := congr_fun hy2 1
    rw [h0, h1]; simp
  have hΦ_t3 : Φ t₃ = 0 := by
    dsimp only [Φ, τ]
    have h0 : y t₃ 0 = 0 := congr_fun hy3 0
    have h1 : y t₃ 1 = 0 := congr_fun hy3 1
    rw [h0, h1]; simp
  obtain ⟨ξ, hξ, hslope⟩ := exists_hasDerivAt_eq_slope Φ
    (fun t => g t 1 + (η₁ t - 1) * (g t 1 - g t 0)) h23 hΦ_cont hΦ_d
  have hξ_Icc : ξ ∈ Set.Icc t₂ t₃ := ⟨le_of_lt hξ.1, le_of_lt hξ.2⟩
  have hslope0 : g ξ 1 + (η₁ ξ - 1) * (g ξ 1 - g ξ 0) = 0 := by
    rw [hΦ_t3, hΦ_t2, sub_self, zero_div] at hslope; exact hslope
  have hg1_pos : 0 < g ξ 1 := div_pos (hH1_pos ξ hξ_Icc) (mul_pos hρ (by linarith [hz_neg ξ hξ_Icc 1]))
  have hg_diff_nn : 0 ≤ g ξ 1 - g ξ 0 := by
    have hv0 : 0 < -G.logitVel ρ α (u ξ) 0 := by linarith [hz_neg ξ hξ_Icc 0]
    have hv1 : 0 < -G.logitVel ρ α (u ξ) 1 := by linarith [hz_neg ξ hξ_Icc 1]
    have hz0ne : G.logitVel ρ α (u ξ) 0 ≠ 0 := ne_of_lt (hz_neg ξ hξ_Icc 0)
    have hz1ne : G.logitVel ρ α (u ξ) 1 ≠ 0 := ne_of_lt (hz_neg ξ hξ_Icc 1)
    have hden : 0 < ρ * (-G.logitVel ρ α (u ξ) 1) * (ρ * (-G.logitVel ρ α (u ξ) 0)) :=
      mul_pos (mul_pos hρ hv1) (mul_pos hρ hv0)
    have hsub : g ξ 1 - g ξ 0 =
        (ρ * ((β 1) * (-G.logitVel ρ α (u ξ) 0) - (β 0) * (-G.logitVel ρ α (u ξ) 1))) /
        (ρ * (-G.logitVel ρ α (u ξ) 1) * (ρ * (-G.logitVel ρ α (u ξ) 0))) := by
      dsimp only [g]
      field_simp [ne_of_gt hρ, hz0ne, hz1ne]
      ring
    rw [hsub]
    exact div_nonneg (mul_nonneg (le_of_lt hρ) (sub_nonneg.mpr (hratio ξ hξ_Icc))) (le_of_lt hden)
  have hη_nn : 0 ≤ η₁ ξ - 1 := by linarith [hη₁_ge_one ξ hξ_Icc]
  nlinarith

/-- **Log-Velocity Maximum Principle (All Connected Graphs `G`, Arbitrary `ρ > 0`, `α ≤ 0`)**:
For any FKPP solution `u` on `[t₀, t₁]` with `α_i ≤ 0` for all `i ∈ V`, the log-velocity
`V_i(t) := (1 - u_i(t)) z'_i(t) = u'_i(t) / u_i(t)` satisfies
`V'_i = -α_i u_i V_i + ρ ∑_j W_{ij} (u_j / u_i) (V_j - V_i)`.
Consequently, if `V_i(t₀) ≤ -c` (`c ≥ 0`) for all `i ∈ V`, then `V_i(t) ≤ -c` for all
`t ∈ [t₀, t₁]` and `i ∈ V`, and hence `G.logitVel ρ α (u t) i < -c` whenever `c > 0`! -/
theorem general_graph_logVel_lower_bound_of_nonpos_alpha (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 ≤ ρ) {α : V → ℝ} {u : ℝ → V → ℝ} {t₀ t₁ c : ℝ}
    (h01 : t₀ ≤ t₁) (hc : 0 ≤ c) (hα : ∀ i, α i ≤ 0)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₀ t₁))
    (hinit : ∀ i, (1 - u t₀ i) * G.logitVel ρ α (u t₀) i ≤ -c) :
    ∀ t ∈ Set.Icc t₀ t₁, ∀ i, (1 - u t i) * G.logitVel ρ α (u t) i ≤ -c := by
  let Vvel : ℝ → V → ℝ := fun t i => (1 - u t i) * G.logitVel ρ α (u t) i
  have hV_d : ∀ t ∈ Set.Icc t₀ t₁, ∀ i, HasDerivAt (fun s => Vvel s i)
      (-α i * u t i * Vvel t i + ρ * ∑ j : V, G.W i j * (u t j / u t i) * (Vvel t j - Vvel t i)) t := by
    intro t ht i
    have hdirect := ((hasDerivAt_const t (1 : ℝ)).sub (hsol.2 t ht i)).mul
      (G.hasDerivAt_logitVel_dissipative_form hsol ht i)
    refine hdirect.congr_deriv ?_
    have hui : u t i ≠ 0 := ne_of_gt (hsol.1 t ht i).1
    have h1u : 1 - u t i ≠ 0 := ne_of_gt (sub_pos.mpr (hsol.1 t ht i).2)
    have hfkpp_i : G.fkppRHS ρ α (u t) i = logVar (u t) i * G.logitVel ρ α (u t) i := by
      unfold fkppRHS logitVel diffRatio logVar; field_simp [hui, h1u]; ring
    rw [hfkpp_i]
    have hmain : (0 - logVar (u t) i * G.logitVel ρ α (u t) i) * G.logitVel ρ α (u t) i +
        (1 - u t i) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / logVar (u t) i)) * G.logitVel ρ α (u t) i +
          ρ * ∑ j : V, G.W i j * (logVar (u t) j / logVar (u t) i) *
            (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
        -α i * u t i * Vvel t i + ρ * ∑ j : V, G.W i j * (u t j / u t i) * (Vvel t j - Vvel t i) := by
      -- Substitute `α i = G.logitVel ρ α (u t) i + ρ * G.diffRatio (u t) i`!
      have hα_eq : α i = G.logitVel ρ α (u t) i + ρ * G.diffRatio (u t) i := by
        unfold logitVel; ring
      rw [hα_eq]
      dsimp only [Vvel]; unfold diffRatio lap logVar
      have hsum_id :
          (1 - u t i) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i +
            ρ * ∑ j : V, G.W i j * (u t j * (1 - u t j) / (u t i * (1 - u t i))) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) +
          ρ * ((∑ j : V, G.W i j * (u t i - u t j)) / (u t i * (1 - u t i))) * u t i *
            ((1 - u t i) * G.logitVel ρ α (u t) i) =
          ρ * ∑ j : V, G.W i j * (u t j / u t i) *
            ((1 - u t j) * G.logitVel ρ α (u t) j - (1 - u t i) * G.logitVel ρ α (u t) i) := by
        have h1 : (1 - u t i) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i) =
            ρ * ∑ j : V, -(G.W i j * ((u t i - u t j) ^ 2 / u t i) * G.logitVel ρ α (u t) i) := by
          have h1a : (1 - u t i) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i) =
              ρ * ∑ j : V, -((1 - u t i) * (G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i) := by
            calc
              (1 - u t i) * (-ρ * (∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i)
                  = (-(ρ * (1 - u t i) * G.logitVel ρ α (u t) i)) * ∑ j : V, G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i))) := by ring
              _ = ∑ j : V, (-(ρ * (1 - u t i) * G.logitVel ρ α (u t) i)) * (G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) := Finset.mul_sum _ _ _
              _ = ∑ j : V, ρ * -((1 - u t i) * (G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i) :=
                  Finset.sum_congr rfl (fun j _ => by ring)
              _ = ρ * ∑ j : V, -((1 - u t i) * (G.W i j * ((u t i - u t j) ^ 2 / (u t i * (1 - u t i)))) * G.logitVel ρ α (u t) i) :=
                  (Finset.mul_sum _ _ _).symm
          rw [h1a]; congr 1
          refine Finset.sum_congr rfl (fun j _ => by field_simp [hui, h1u])
        have h2 : (1 - u t i) * (ρ * ∑ j : V, G.W i j * (u t j * (1 - u t j) / (u t i * (1 - u t i))) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i)) =
            ρ * ∑ j : V, G.W i j * (u t j * (1 - u t j) / u t i) *
              (G.logitVel ρ α (u t) j - G.logitVel ρ α (u t) i) := by
          rw [mul_left_comm]; congr 1; rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => by field_simp [hui, h1u])
        have h3 : ρ * ((∑ j : V, G.W i j * (u t i - u t j)) / (u t i * (1 - u t i))) * u t i *
              ((1 - u t i) * G.logitVel ρ α (u t) i) =
            ρ * ∑ j : V, G.W i j * (u t i - u t j) * G.logitVel ρ α (u t) i := by
          have hcancel : ((∑ j : V, G.W i j * (u t i - u t j)) / (u t i * (1 - u t i))) * u t i * (1 - u t i) =
              ∑ j : V, G.W i j * (u t i - u t j) := by field_simp [hui, h1u]
          calc ρ * ((∑ j : V, G.W i j * (u t i - u t j)) / (u t i * (1 - u t i))) * u t i *
                ((1 - u t i) * G.logitVel ρ α (u t) i)
              = ρ * (((∑ j : V, G.W i j * (u t i - u t j)) / (u t i * (1 - u t i))) * u t i * (1 - u t i)) *
                  G.logitVel ρ α (u t) i := by ring
            _ = ρ * (∑ j : V, G.W i j * (u t i - u t j)) * G.logitVel ρ α (u t) i := by rw [hcancel]
            _ = ρ * ∑ j : V, G.W i j * (u t i - u t j) * G.logitVel ρ α (u t) i := by
                rw [mul_assoc, Finset.sum_mul]
        rw [mul_add, h1, h2, h3, ← mul_add, ← mul_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        congr 1
        refine Finset.sum_congr rfl (fun j _ => by field_simp [hui]; ring)
      linear_combination hsum_id
    exact hmain
  -- Apply `general_graph_coop_nonneg` to `q t i := -Vvel t i - c`!
  let q : ℝ → V → ℝ := fun t i => -Vvel t i - c
  let M : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun k => |α k|)
  have hM_ge : ∀ i, |α i| ≤ M := fun i => Finset.le_sup' (f := fun k => |α k|) (Finset.mem_univ i)
  have hq_nn := G.general_graph_coop_nonneg h01
    (a := fun t i j => ρ * (G.W i j * (u t j / u t i)))
    (c := fun t i => α i * u t i)
    (f := fun t i => (-α i) * u t i * c)
    (q := q) (M := M)
    (fun t ht i j => mul_nonneg hρ (mul_nonneg (G.W_nonneg i j)
      (div_nonneg (le_of_lt (hsol.1 t ht j).1) (le_of_lt (hsol.1 t ht i).1))))
    (fun t ht i => by
      have hu := hsol.1 t ht i
      have ha_ge : -M ≤ α i := by linarith [hM_ge i, neg_abs_le (α i)]
      have hα_le : α i ≤ 0 := hα i
      nlinarith [hu.1, hu.2])
    (fun t ht i => mul_nonneg (mul_nonneg (by linarith [hα i]) (le_of_lt (hsol.1 t ht i).1)) hc)
    (fun t ht i => by
      have hd := (hV_d t ht i).neg.sub_const c
      refine hd.congr_deriv ?_
      have hsum_eq : -(ρ * ∑ j : V, G.W i j * (u t j / u t i) * (Vvel t j - Vvel t i)) =
          ∑ j : V, ρ * (G.W i j * (u t j / u t i)) * (q t j - q t i) := by
        rw [← mul_neg, ← Finset.sum_neg_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => by dsimp only [q]; ring)
      dsimp only [q] at hsum_eq ⊢; linear_combination hsum_eq)
    (fun i => by dsimp only [q, Vvel]; linarith [hinit i])
  intro t ht i; linarith [hq_nn t ht i]

/-- **Sharpened Arbitrary-`ρ` Infinitesimal `m = 3` Reduction on `K₂`**:
Combines `k2_infinitesimal_m3_reduction`, `general_graph_logitVel_neg_of_beta_pos`,
`k2_infinitesimal_m3_impossible_of_ratio_order`, and `general_graph_logVel_lower_bound_of_nonpos_alpha`.
In the sole remaining ordered same-sign branch `0 < β₀ < β₁` on `K₂`, any `y(t₁) = y(t₂) = y(t₃) = 0`
MUST simultaneously exhibit:
1. `z'_i(t) < 0` on all of `[t₂, t₃]` for both nodes `i ∈ {0, 1}`,
2. a dominant-coordinate zero `t₀ ∈ (t₂, t₃)` with `y(t₀, 1) = 0`,
3. a strict ratio-order reversal `s_* ∈ (t₂, t₃)` where `β₀ (-z'_1(s_*)) > β₁ (-z'_0(s_*))`
   (stronger than `H₀(s_*) > 0` — forces `W_A` sign reversal!), AND
4. an upward crossing `t_a < t_b` in `[t₂, t₃]` with `H₀(t_a) < 0 < H₀(t_b)`. -/
theorem k2_infinitesimal_m3_sharp_reduction (G : ConnectomeGraph (Fin 2))
    {ρ : ℝ} (hρ : 0 < ρ) {α α' : Fin 2 → ℝ} {u y : ℝ → Fin 2 → ℝ}
    {t₁ t₂ t₃ : ℝ} (h12 : t₁ < t₂) (h23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (hy : ∀ t ∈ Set.Icc t₁ t₃, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t)
    (hnot_unif : ¬ ((∀ i j, u t₁ i = u t₁ j) ∧ (∀ i j, α i = α j)))
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) (hy3 : y t₃ = 0)
    (hβ0 : 0 < ρ * α' 0 - α 0) (hβ01 : ρ * α' 0 - α 0 < ρ * α' 1 - α 1) :
    (∀ t ∈ Set.Icc t₂ t₃, ∀ i : Fin 2, G.logitVel ρ α (u t) i < 0) ∧
    (∃ t₀ ∈ Set.Ioo t₂ t₃, y t₀ 1 = 0) ∧
    (∃ s ∈ Set.Icc t₂ t₃,
      (ρ * α' 1 - α 1) * (-G.logitVel ρ α (u s) 0) < (ρ * α' 0 - α 0) * (-G.logitVel ρ α (u s) 1)) ∧
    (∃ t_a ∈ Set.Icc t₂ t₃, ∃ t_b ∈ Set.Icc t₂ t₃, t_a < t_b ∧
      (ρ * α' 0 - α 0) + G.logitVel ρ α (u t_a) 0 < 0 ∧
      0 < (ρ * α' 0 - α 0) + G.logitVel ρ α (u t_b) 0) := by
  have hβ1 : 0 < ρ * α' 1 - α 1 := lt_trans hβ0 hβ01
  have hβ_nn : ∀ i : Fin 2, 0 ≤ ρ * α' i - α i := fun i => by
    fin_cases i
    · exact le_of_lt hβ0
    · exact le_of_lt hβ1
  have hy12 : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i)
      ((-ρ * G.lap (y t) i + α i * (1 - 2 * u t i) * y t i) +
        (α' i * logVar (u t) i - G.lap (u t) i)) t :=
    fun t ht => hy t (Set.Icc_subset_Icc_right (le_of_lt h23) ht)
  have hneg := G.general_graph_logitVel_neg_of_beta_pos hρ h12 (le_of_lt h23) hsol hy12 hy1 hy2 hβ_nn 1 hβ1
  obtain ⟨ht₀, hcross⟩ := k2_infinitesimal_m3_reduction G hρ h12 h23 hsol hy hnot_unif hy1 hy2 hy3 hβ0 hβ01
  have hrev : ∃ s ∈ Set.Icc t₂ t₃,
      (ρ * α' 1 - α 1) * (-G.logitVel ρ α (u s) 0) < (ρ * α' 0 - α 0) * (-G.logitVel ρ α (u s) 1) := by
    by_contra hno; push Not at hno
    exact k2_infinitesimal_m3_impossible_of_ratio_order G hρ h12 h23 hsol hy hnot_unif hy1 hy2 hy3 hβ0 hβ01 hno
  exact ⟨hneg, ht₀, hrev, hcross⟩

/-! ### Part 4: General-Graph `L¹`-Contraction Uniqueness for Fixed-`ρ` `m = 2` (Gap 3) -/

private lemma smoothAbs_hasDerivAt {ε x : ℝ} (hε : 0 < ε) :
    HasDerivAt (fun r => Real.sqrt (r ^ 2 + ε ^ 2)) (x / Real.sqrt (x ^ 2 + ε ^ 2)) x := by
  have hpos : 0 < x ^ 2 + ε ^ 2 := by positivity
  have h_eq : (fun r => Real.sqrt (r ^ 2 + ε ^ 2)) = (fun r => Real.exp ((1 / 2 : ℝ) * Real.log (r ^ 2 + ε ^ 2))) := by
    ext r
    have hr : 0 < r ^ 2 + ε ^ 2 := by positivity
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hr]; ring_nf
  rw [h_eq]
  have h1 : HasDerivAt (fun r => r ^ 2 + ε ^ 2) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x).add_const (ε ^ 2)
  have h2 := ((h1.log (ne_of_gt hpos)).const_mul (1 / 2 : ℝ)).exp
  refine h2.congr_deriv ?_
  have hsq_eq : Real.exp ((1 / 2 : ℝ) * Real.log (x ^ 2 + ε ^ 2)) = Real.sqrt (x ^ 2 + ε ^ 2) := by
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hpos]; ring_nf
  rw [hsq_eq]
  have hs_pos : 0 < Real.sqrt (x ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr hpos
  have hsq : Real.sqrt (x ^ 2 + ε ^ 2) ^ 2 = x ^ 2 + ε ^ 2 := Real.sq_sqrt (le_of_lt hpos)
  field_simp [ne_of_gt hpos, ne_of_gt hs_pos]
  rw [hsq]

private lemma smoothAbs_deriv_abs_lt_one {ε x : ℝ} (hε : 0 < ε) :
    |x / Real.sqrt (x ^ 2 + ε ^ 2)| < 1 := by
  have hpos : 0 < Real.sqrt (x ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
  rw [abs_div, abs_of_pos hpos, div_lt_one hpos]
  calc |x| = Real.sqrt (x ^ 2) := (Real.sqrt_sq_eq_abs x).symm
    _ < Real.sqrt (x ^ 2 + ε ^ 2) := Real.sqrt_lt_sqrt (sq_nonneg x) (by nlinarith)

private lemma smoothAbs_deriv_mono_pair {ε x y : ℝ} (hε : 0 < ε) :
    0 ≤ (x / Real.sqrt (x ^ 2 + ε ^ 2) - y / Real.sqrt (y ^ 2 + ε ^ 2)) * (x - y) := by
  have hsx : 0 < Real.sqrt (x ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hsy : 0 < Real.sqrt (y ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
  have hdiff : x / Real.sqrt (x ^ 2 + ε ^ 2) - y / Real.sqrt (y ^ 2 + ε ^ 2) =
      (x * Real.sqrt (y ^ 2 + ε ^ 2) - y * Real.sqrt (x ^ 2 + ε ^ 2)) /
      (Real.sqrt (x ^ 2 + ε ^ 2) * Real.sqrt (y ^ 2 + ε ^ 2)) := by
    field_simp [ne_of_gt hsx, ne_of_gt hsy]
  rw [hdiff, div_mul_eq_mul_div]
  refine div_nonneg ?_ (le_of_lt (mul_pos hsx hsy))
  have hmono : ∀ a b : ℝ, a ≤ b → a * Real.sqrt (b ^ 2 + ε ^ 2) ≤ b * Real.sqrt (a ^ 2 + ε ^ 2) := by
    intro a b hab
    have hsa : 0 < Real.sqrt (a ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
    have hsb : 0 < Real.sqrt (b ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
    rcases le_or_gt 0 a with ha | ha
    · have hb : 0 ≤ b := le_trans ha hab
      have hsq : (a * Real.sqrt (b ^ 2 + ε ^ 2)) ^ 2 ≤ (b * Real.sqrt (a ^ 2 + ε ^ 2)) ^ 2 := by
        rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
        have hba : a ^ 2 ≤ b ^ 2 := by nlinarith
        nlinarith [sq_nonneg ε]
      nlinarith [mul_nonneg ha (le_of_lt hsb), mul_nonneg hb (le_of_lt hsa)]
    · rcases le_or_gt 0 b with hb | hb
      · linarith [mul_neg_of_neg_of_pos ha hsb, mul_nonneg hb (le_of_lt hsa)]
      · have hsq : ((-b) * Real.sqrt (a ^ 2 + ε ^ 2)) ^ 2 ≤ ((-a) * Real.sqrt (b ^ 2 + ε ^ 2)) ^ 2 := by
          rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
          have hba : b ^ 2 ≤ a ^ 2 := by nlinarith
          nlinarith [sq_nonneg ε]
        nlinarith [mul_pos (neg_pos.mpr ha) hsb, mul_pos (neg_pos.mpr hb) hsa]
  rcases le_total x y with hxy | hyx
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (hmono x y hxy)) (sub_nonpos.mpr hxy)
  · exact mul_nonneg (sub_nonneg.mpr (hmono y x hyx)) (sub_nonneg.mpr hyx)

/-- **General-Graph `L¹`-Contraction Uniqueness for Fixed-`ρ` `m = 2` (Arbitrary Connected `G`,
Arbitrary `ρ > 0`, `α ≤ 0`, Monotone Positive Forcing `g_i > 0, g'_i ≥ 0`)**:
If `y` solves `y'_i = -ρ (L y)_i + α_i y_i + ξ_i g_i(t)` on `[t₁, t₂]` with `y(t₁) = y(t₂) = 0`,
where `α_i ≤ 0`, `g_i(t) > 0`, and `g'_i(t) ≥ 0` on `[t₁, t₂]`, then `ξ = 0`!
Proved via smooth `L¹`-contraction `E_ε(t) = ∑_i √((y'_i(t))² + ε²)` with explicit edge-dissipation
forcing `ξ` to have a single sign, followed by general-graph cooperative strict positivity. -/
theorem linear_submarkov_monotone_forcing_unique (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α ξ : V → ℝ} {y z g g' : ℝ → V → ℝ} {t₁ t₂ : ℝ} (h12 : t₁ < t₂)
    (hα : ∀ i, α i ≤ 0)
    (hg_pos : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 < g t i)
    (hg_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => g s i) (g' t i) t)
    (hg'_nn : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, 0 ≤ g' t i)
    (hy_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i) (z t i) t)
    (hz_eq : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, z t i = -ρ * G.lap (y t) i + α i * y t i + ξ i * g t i)
    (hz_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => z s i)
      (-ρ * G.lap (z t) i + α i * z t i + ξ i * g' t i) t)
    (hy1 : y t₁ = 0) (hy2 : y t₂ = 0) :
    ξ = 0 := by
  -- Boundary values of `z = y'`: `z(t₁) = ξ ⊙ g(t₁)` and `z(t₂) = ξ ⊙ g(t₂)`!
  have hlap0 : ∀ i, G.lap (0 : V → ℝ) i = 0 := fun i => by unfold lap; simp
  have hz1 : ∀ i, z t₁ i = ξ i * g t₁ i := fun i => by
    rw [hz_eq t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i, hy1, hlap0 i]; simp
  have hz2 : ∀ i, z t₂ i = ξ i * g t₂ i := fun i => by
    rw [hz_eq t₂ (Set.right_mem_Icc.mpr (le_of_lt h12)) i, hy2, hlap0 i]; simp
  -- Step 1: Prove `ξ` has a single sign on connected `G` via smooth `L¹`-contraction!
  -- If `∃ i_+ i_-, ξ i_+ > 0 ∧ ξ i_- < 0`, shrink a nonempty open subinterval `(a, b) ⊆ (t₁, t₂)`
  -- over all vertices `k ∈ V` so that on `[a, b]` EVERY vertex has constant sign (`> 0`, `< 0`, or `≡ 0`).
  -- Walking along connected `G` from `i_+` to `i_-` yields an edge `(i₀, j₀)` with `z i₀ ≥ c > 0`
  -- and `z j₀ ≤ 0` on ALL of `[a, b]`, producing `ε`-independent dissipation `≥ (ρ / 2) * W i₀ j₀ * c * (b - a)`!
  have hsingle_sign : (∀ i, 0 ≤ ξ i) ∨ (∀ i, ξ i ≤ 0) := by
    by_contra hboth; push Not at hboth
    obtain ⟨⟨i_neg, hξ_neg⟩, ⟨i_pos, hξ_pos⟩⟩ := hboth
    have hz_cont : ∀ k : V, ContinuousOn (fun s => z s k) (Set.Icc t₁ t₂) :=
      fun k t ht => (hz_d t ht k).continuousAt.continuousWithinAt
    have hzip : 0 < z t₁ i_pos := by
      rw [hz1 i_pos]; exact mul_pos hξ_pos (hg_pos t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i_pos)
    have hzin : z t₁ i_neg < 0 := by
      rw [hz1 i_neg]; exact mul_neg_of_neg_of_pos hξ_neg (hg_pos t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i_neg)
    -- Initial open interval `(a₀, b₀) ⊆ (t₁, t₂)` on which `z i_pos > 0` and `z i_neg < 0`
    have hcp := (hz_d t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i_pos).continuousAt
    have hcn := (hz_d t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i_neg).continuousAt
    rw [Metric.continuousAt_iff] at hcp hcn
    obtain ⟨δ₁, hδ₁, hn₁⟩ := hcp (z t₁ i_pos / 2) (half_pos hzip)
    obtain ⟨δ₂, hδ₂, hn₂⟩ := hcn (-z t₁ i_neg / 2) (half_pos (neg_pos.mpr hzin))
    let δ₀ : ℝ := min (min (δ₁ / 2) (δ₂ / 2)) ((t₂ - t₁) / 2)
    have hδ₀ : 0 < δ₀ := lt_min (lt_min (half_pos hδ₁) (half_pos hδ₂)) (half_pos (sub_pos.mpr h12))
    have hinit_sub : ∃ a b : ℝ, t₁ < a ∧ a < b ∧ b < t₂ ∧
        (∀ s ∈ Set.Icc a b, 0 < z s i_pos) ∧ (∀ s ∈ Set.Icc a b, z s i_neg < 0) := by
      refine ⟨t₁ + δ₀ / 4, t₁ + δ₀ / 2, by linarith, by linarith,
        by linarith [min_le_right (min (δ₁ / 2) (δ₂ / 2)) ((t₂ - t₁) / 2)], ?_, ?_⟩
      · intro s hs
        have hdist : dist s t₁ < δ₁ := by
          rw [Real.dist_eq, abs_of_nonneg (by linarith [hs.1])]
          linarith [hs.2, min_le_left (min (δ₁ / 2) (δ₂ / 2)) ((t₂ - t₁) / 2), min_le_left (δ₁ / 2) (δ₂ / 2)]
        have := abs_lt.mp (by simpa [Real.dist_eq] using hn₁ hdist); linarith
      · intro s hs
        have hdist : dist s t₁ < δ₂ := by
          rw [Real.dist_eq, abs_of_nonneg (by linarith [hs.1])]
          linarith [hs.2, min_le_left (min (δ₁ / 2) (δ₂ / 2)) ((t₂ - t₁) / 2), min_le_right (δ₁ / 2) (δ₂ / 2)]
        have := abs_lt.mp (by simpa [Real.dist_eq] using hn₂ hdist); linarith
    -- Iteratively shrink `[a, b]` over any finite set `S : Finset V` so every `k ∈ S` is either `> 0` everywhere or `≤ 0` everywhere on `[a, b]`!
    have hshrink : ∀ (S : Finset V), ∃ a b : ℝ, t₁ < a ∧ a < b ∧ b < t₂ ∧
        (∀ s ∈ Set.Icc a b, 0 < z s i_pos) ∧ (∀ s ∈ Set.Icc a b, z s i_neg < 0) ∧
        (∀ k ∈ S, (∀ s ∈ Set.Icc a b, 0 < z s k) ∨ (∀ s ∈ Set.Icc a b, z s k ≤ 0)) := by
      intro S
      induction S using Finset.induction_on with
      | empty =>
        obtain ⟨a, b, h1, h2, h3, hp, hn⟩ := hinit_sub
        exact ⟨a, b, h1, h2, h3, hp, hn, fun _ hk => (Finset.notMem_empty _ hk).elim⟩
      | insert k s hk ih =>
        obtain ⟨a, b, ha1, hab, hb2, hp, hn, hs_sign⟩ := ih
        by_cases hall : ∀ t ∈ Set.Icc a b, z t k ≤ 0
        · refine ⟨a, b, ha1, hab, hb2, hp, hn, fun j hj => ?_⟩
          rcases Finset.mem_insert.mp hj with rfl | hjs
          · exact Or.inr hall
          · exact hs_sign j hjs
        · push Not at hall
          obtain ⟨t₀, ht₀, hzk_pos⟩ := hall
          have hck := (hz_d t₀ ⟨le_trans (le_of_lt ha1) ht₀.1, le_trans ht₀.2 (le_of_lt hb2)⟩ k).continuousAt
          rw [Metric.continuousAt_iff] at hck
          obtain ⟨r, hr, hnear⟩ := hck (z t₀ k / 2) (half_pos hzk_pos)
          let a' := max a (t₀ - r / 2)
          let b' := min b (t₀ + r / 2)
          have ha'b' : a' < b' := by
            rw [lt_min_iff]
            exact ⟨max_lt hab (by linarith [ht₀.2]), max_lt (by linarith [ht₀.1]) (by linarith)⟩
          have hsub : Set.Icc a' b' ⊆ Set.Icc a b :=
            fun s hs => ⟨le_trans (le_max_left _ _) hs.1, le_trans hs.2 (min_le_left _ _)⟩
          refine ⟨a', b', lt_of_lt_of_le ha1 (le_max_left _ _), ha'b',
            lt_of_le_of_lt (min_le_left _ _) hb2,
            fun s hs => hp s (hsub hs), fun s hs => hn s (hsub hs), fun j hj => ?_⟩
          rcases Finset.mem_insert.mp hj with rfl | hjs
          · left; intro s hs
            have hdist : dist s t₀ < r := by
              rw [Real.dist_eq, abs_lt]
              constructor
              · linarith [hs.1, le_max_right a (t₀ - r / 2)]
              · linarith [hs.2, min_le_right b (t₀ + r / 2)]
            have := abs_lt.mp (by simpa [Real.dist_eq] using hnear hdist); linarith
          · rcases hs_sign j hjs with hpos_j | hle_j
            · exact Or.inl (fun s hs => hpos_j s (hsub hs))
            · exact Or.inr (fun s hs => hle_j s (hsub hs))
    obtain ⟨a, b, ha1, hab, hb2, hpos_ip, hneg_in, hall_sign⟩ := hshrink Finset.univ
    -- Along a path in connected `G` from `i_pos` (strictly `> 0`) to `i_neg` (`≤ 0`), find an edge `(i₀, j₀)`!
    have hex_edge : ∃ i₀ j₀ : V, 0 < G.W i₀ j₀ ∧
        (∀ s ∈ Set.Icc a b, 0 < z s i₀) ∧ (∀ s ∈ Set.Icc a b, z s j₀ ≤ 0) := by
      have hwalk : Relation.ReflTransGen (fun u v => 0 < G.W u v) i_pos i_neg := G.connected i_pos i_neg
      have hmid : ∀ x : V, Relation.ReflTransGen (fun u v => 0 < G.W u v) i_pos x →
          (∀ s ∈ Set.Icc a b, z s x ≤ 0) →
          ∃ i₀ j₀ : V, 0 < G.W i₀ j₀ ∧
            (∀ s ∈ Set.Icc a b, 0 < z s i₀) ∧ (∀ s ∈ Set.Icc a b, z s j₀ ≤ 0) := by
        intro x hx
        induction hx with
        | refl =>
          intro hle
          exfalso; linarith [hpos_ip a (Set.left_mem_Icc.mpr (le_of_lt hab)), hle a (Set.left_mem_Icc.mpr (le_of_lt hab))]
        | @tail u v _ huv ih =>
          intro hv_le
          rcases hall_sign u (Finset.mem_univ u) with hu_pos | hu_le
          · exact ⟨u, v, huv, hu_pos, hv_le⟩
          · exact ih hu_le
      exact hmid i_neg hwalk (fun s hs => le_of_lt (hneg_in s hs))
    obtain ⟨i₀, j₀, hWij, hzi_pos_ab, hzj_le_ab⟩ := hex_edge
    have hne_ij : i₀ ≠ j₀ := fun h => by
      subst h; linarith [hzi_pos_ab a (Set.left_mem_Icc.mpr (le_of_lt hab)),
        hzj_le_ab a (Set.left_mem_Icc.mpr (le_of_lt hab))]
    -- Positive lower bound `c > 0` for `z(·, i₀)` on compact `[a, b]`
    have hzi_cont_ab : ContinuousOn (fun s => z s i₀) (Set.Icc a b) :=
      (hz_cont i₀).mono (fun s hs => ⟨le_trans (le_of_lt ha1) hs.1, le_trans hs.2 (le_of_lt hb2)⟩)
    obtain ⟨s_min, hs_min_mem, hs_min_le⟩ :=
      isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr (le_of_lt hab)) hzi_cont_ab
    let c : ℝ := z s_min i₀
    have hc_pos : 0 < c := hzi_pos_ab s_min hs_min_mem
    have hzi_ge_c : ∀ s ∈ Set.Icc a b, c ≤ z s i₀ := fun s hs => hs_min_le hs
    -- Choose `ε > 0` small enough that `N * ε < (ρ / 2) * W i₀ j₀ * c * (b - a)` and `ε ≤ c`!
    let N : ℝ := (Fintype.card V : ℝ)
    have hN_pos : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
    let D : ℝ := (ρ / 2) * G.W i₀ j₀ * c * (b - a)
    have hD_pos : 0 < D := mul_pos (mul_pos (mul_pos (half_pos hρ) hWij) hc_pos) (sub_pos.mpr hab)
    let ε : ℝ := min c (D / (2 * N))
    have hε_pos : 0 < ε := lt_min hc_pos (div_pos hD_pos (mul_pos two_pos hN_pos))
    let φ : ℝ → ℝ := fun r => Real.sqrt (r ^ 2 + ε ^ 2)
    let φ' : ℝ → ℝ := fun r => r / Real.sqrt (r ^ 2 + ε ^ 2)
    let F : ℝ → ℝ := fun t => ∑ i : V, (φ (z t i) - |ξ i| * g t i)
    have hF_d : ∀ t ∈ Set.Icc t₁ t₂, HasDerivAt F
        (∑ i : V, (φ' (z t i) * (-ρ * G.lap (z t) i + α i * z t i + ξ i * g' t i) - |ξ i| * g' t i)) t := by
      intro t ht
      have hterm : ∀ i : V, HasDerivAt (fun s => φ (z s i) - |ξ i| * g s i)
          (φ' (z t i) * (-ρ * G.lap (z t) i + α i * z t i + ξ i * g' t i) - |ξ i| * g' t i) t := fun i =>
        ((smoothAbs_hasDerivAt hε_pos).comp t (hz_d t ht i)).sub ((hg_d t ht i).const_mul |ξ i|)
      simpa only [Finset.sum_apply] using HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => hterm i)
    have hF'_le : ∀ t ∈ Set.Icc t₁ t₂,
        ∑ i : V, (φ' (z t i) * (-ρ * G.lap (z t) i + α i * z t i + ξ i * g' t i) - |ξ i| * g' t i) ≤
        -(ρ / 2) * ∑ i : V, ∑ j : V, G.W i j * (φ' (z t i) - φ' (z t j)) * (z t i - z t j) := by
      intro t ht
      have hsym : ∑ i : V, φ' (z t i) * (-ρ * G.lap (z t) i) =
          -(ρ / 2) * ∑ i : V, ∑ j : V, G.W i j * (φ' (z t i) - φ' (z t j)) * (z t i - z t j) := by
        have h1 : ∑ i : V, φ' (z t i) * G.lap (z t) i =
            ∑ i : V, ∑ j : V, G.W i j * φ' (z t i) * (z t i - z t j) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          unfold lap; rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun j _ => by ring)
        have h2 : ∑ i : V, ∑ j : V, G.W i j * φ' (z t j) * (z t j - z t i) =
            ∑ i : V, ∑ j : V, G.W i j * φ' (z t i) * (z t i - z t j) := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by rw [G.W_symm j i]))
        have h3 : 2 * ∑ i : V, φ' (z t i) * G.lap (z t) i =
            ∑ i : V, ∑ j : V, G.W i j * (φ' (z t i) - φ' (z t j)) * (z t i - z t j) := by
          calc 2 * ∑ i : V, φ' (z t i) * G.lap (z t) i
              = (∑ i : V, ∑ j : V, G.W i j * φ' (z t i) * (z t i - z t j)) +
                (∑ i : V, ∑ j : V, G.W i j * φ' (z t j) * (z t j - z t i)) := by rw [h1, h2]; ring
            _ = ∑ i : V, ∑ j : V, (G.W i j * φ' (z t i) * (z t i - z t j) +
                  G.W i j * φ' (z t j) * (z t j - z t i)) := by
                rw [← Finset.sum_add_distrib]
                refine Finset.sum_congr rfl (fun i _ => by rw [← Finset.sum_add_distrib])
            _ = ∑ i : V, ∑ j : V, G.W i j * (φ' (z t i) - φ' (z t j)) * (z t i - z t j) := by
                refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by ring))
        have h4 : ∑ i : V, φ' (z t i) * (-ρ * G.lap (z t) i) = -ρ * ∑ i : V, φ' (z t i) * G.lap (z t) i := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl (fun i _ => by ring)
        rw [h4, ← h3]; ring
      have hrem_le : ∀ i : V, φ' (z t i) * (α i * z t i + ξ i * g' t i) - |ξ i| * g' t i ≤ 0 := by
        intro i
        have hα_term : φ' (z t i) * (α i * z t i) ≤ 0 := by
          have hsq : 0 ≤ φ' (z t i) * z t i := by
            dsimp only [φ']; rw [div_mul_eq_mul_div, ← sq]
            exact div_nonneg (sq_nonneg _) (le_of_lt (Real.sqrt_pos.mpr (by positivity)))
          have : φ' (z t i) * (α i * z t i) = α i * (φ' (z t i) * z t i) := by ring
          rw [this]; exact mul_nonpos_of_nonpos_of_nonneg (hα i) hsq
        have hg_term : φ' (z t i) * (ξ i * g' t i) - |ξ i| * g' t i ≤ 0 := by
          have h1 : |φ' (z t i)| ≤ 1 := le_of_lt (smoothAbs_deriv_abs_lt_one hε_pos)
          have h2 : φ' (z t i) * ξ i ≤ |ξ i| := by
            calc φ' (z t i) * ξ i ≤ |φ' (z t i) * ξ i| := le_abs_self _
              _ = |φ' (z t i)| * |ξ i| := abs_mul _ _
              _ ≤ 1 * |ξ i| := mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
              _ = |ξ i| := one_mul _
          nlinarith [hg'_nn t ht i]
        linarith
      have hsplit : ∑ i : V, (φ' (z t i) * (-ρ * G.lap (z t) i + α i * z t i + ξ i * g' t i) - |ξ i| * g' t i) =
          (∑ i : V, φ' (z t i) * (-ρ * G.lap (z t) i)) +
          (∑ i : V, (φ' (z t i) * (α i * z t i + ξ i * g' t i) - |ξ i| * g' t i)) := by
        rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hsplit, hsym]; linarith [Finset.sum_nonpos (s := Finset.univ) (fun i _ => hrem_le i)]
    have hedge_nn : ∀ t, ∀ i j : V, 0 ≤ G.W i j * (φ' (z t i) - φ' (z t j)) * (z t i - z t j) := fun t i j => by
      rw [mul_assoc]; exact mul_nonneg (G.W_nonneg i j) (smoothAbs_deriv_mono_pair hε_pos)
    have hF_anti_seg : ∀ u v : ℝ, t₁ ≤ u → u < v → v ≤ t₂ → F v ≤ F u := by
      intro u v hu1 huv hv2
      obtain ⟨s, hs, hms⟩ := exists_hasDerivAt_eq_slope F _ huv
        (fun t ht => (hF_d t ⟨le_trans hu1 ht.1, le_trans ht.2 hv2⟩).continuousAt.continuousWithinAt)
        (fun t ht => hF_d t ⟨le_trans hu1 (le_of_lt ht.1), le_trans (le_of_lt ht.2) hv2⟩)
      have hle0 := hF'_le s ⟨le_trans hu1 (le_of_lt hs.1), le_trans (le_of_lt hs.2) hv2⟩
      have hsum_nn : 0 ≤ ∑ i : V, ∑ j : V, G.W i j * (φ' (z s i) - φ' (z s j)) * (z s i - z s j) :=
        Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => hedge_nn s i j))
      have hslope_le : (F v - F u) / (v - u) ≤ 0 := by rw [← hms]; nlinarith
      have hsub_pos : 0 < v - u := sub_pos.mpr huv
      rw [div_le_iff₀ hsub_pos] at hslope_le; linarith
    have hFa_le : F a ≤ F t₁ := hF_anti_seg t₁ a (le_refl t₁) ha1 (le_of_lt (lt_trans hab hb2))
    have hF2_le : F t₂ ≤ F b := hF_anti_seg b t₂ (le_of_lt (lt_trans ha1 hab)) hb2 (le_refl t₂)
    -- Strict drop `F b ≤ F a - D` on `[a, b]`!
    have hF_drop : F b ≤ F a - D := by
      obtain ⟨s, hs, hms⟩ := exists_hasDerivAt_eq_slope F _ hab
        (fun t ht => (hF_d t ⟨le_trans (le_of_lt ha1) ht.1, le_trans ht.2 (le_of_lt hb2)⟩).continuousAt.continuousWithinAt)
        (fun t ht => hF_d t ⟨le_trans (le_of_lt ha1) (le_of_lt ht.1), le_trans (le_of_lt ht.2) (le_of_lt hb2)⟩)
      have hs_ab : s ∈ Set.Icc a b := ⟨le_of_lt hs.1, le_of_lt hs.2⟩
      have hs_Icc : s ∈ Set.Icc t₁ t₂ := ⟨le_trans (le_of_lt ha1) hs_ab.1, le_trans hs_ab.2 (le_of_lt hb2)⟩
      have hzi_ge := hzi_ge_c s hs_ab
      have hzj_le := hzj_le_ab s hs_ab
      have hterm_ij : G.W i₀ j₀ * (φ' (z s i₀) - φ' (z s j₀)) * (z s i₀ - z s j₀) ≥ G.W i₀ j₀ * (c / 2) := by
        have hε_le_c : ε ≤ c := min_le_left _ _
        have hφi : (1 / 2 : ℝ) ≤ φ' (z s i₀) := by
          have hpos_r : 0 < Real.sqrt (z s i₀ ^ 2 + ε ^ 2) := Real.sqrt_pos.mpr (by positivity)
          dsimp only [φ']; rw [le_div_iff₀ hpos_r]
          have hsq : (Real.sqrt (z s i₀ ^ 2 + ε ^ 2)) ^ 2 ≤ (2 * z s i₀) ^ 2 := by
            rw [Real.sq_sqrt (by positivity)]; nlinarith
          nlinarith [Real.sqrt_nonneg (z s i₀ ^ 2 + ε ^ 2)]
        have hφj : φ' (z s j₀) ≤ 0 :=
          div_nonpos_of_nonpos_of_nonneg hzj_le (Real.sqrt_nonneg _)
        have hdiff_φ : 1 / 2 ≤ φ' (z s i₀) - φ' (z s j₀) := by linarith
        have hdiff_z : c ≤ z s i₀ - z s j₀ := by linarith
        have hprod : c / 2 ≤ (φ' (z s i₀) - φ' (z s j₀)) * (z s i₀ - z s j₀) := by nlinarith
        have hW_mul := mul_le_mul_of_nonneg_left hprod (le_of_lt hWij)
        linarith
      have hterm_ji : G.W j₀ i₀ * (φ' (z s j₀) - φ' (z s i₀)) * (z s j₀ - z s i₀) =
          G.W i₀ j₀ * (φ' (z s i₀) - φ' (z s j₀)) * (z s i₀ - z s j₀) := by
        rw [G.W_symm j₀ i₀]; ring
      have hsum_ge : G.W i₀ j₀ * c ≤
          ∑ i : V, ∑ j : V, G.W i j * (φ' (z s i) - φ' (z s j)) * (z s i - z s j) := by
        have hrow_i : G.W i₀ j₀ * (c / 2) ≤ ∑ j : V, G.W i₀ j * (φ' (z s i₀) - φ' (z s j)) * (z s i₀ - z s j) :=
          le_trans hterm_ij (Finset.single_le_sum (fun j _ => hedge_nn s i₀ j) (Finset.mem_univ j₀))
        have hrow_j : G.W i₀ j₀ * (c / 2) ≤ ∑ j : V, G.W j₀ j * (φ' (z s j₀) - φ' (z s j)) * (z s j₀ - z s j) :=
          le_trans (by rw [hterm_ji]; exact hterm_ij)
            (Finset.single_le_sum (fun j _ => hedge_nn s j₀ j) (Finset.mem_univ i₀))
        have htwo : ∑ i ∈ ({i₀, j₀} : Finset V),
              ∑ j : V, G.W i j * (φ' (z s i) - φ' (z s j)) * (z s i - z s j) ≤
            ∑ i : V, ∑ j : V, G.W i j * (φ' (z s i) - φ' (z s j)) * (z s i - z s j) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
            (fun i _ _ => Finset.sum_nonneg (fun j _ => hedge_nn s i j))
        rw [Finset.sum_pair hne_ij] at htwo
        linarith
      have hle_s := hF'_le s hs_Icc
      have hslope_le : (F b - F a) / (b - a) ≤ -((ρ / 2) * G.W i₀ j₀ * c) := by
        rw [← hms]; nlinarith
      rw [div_le_iff₀ (sub_pos.mpr hab)] at hslope_le
      dsimp only [D]; linarith
    have hF2_nn : 0 ≤ F t₂ := Finset.sum_nonneg (fun i _ => by
      dsimp only [φ]
      have h1 : |z t₂ i| ≤ Real.sqrt (z t₂ i ^ 2 + ε ^ 2) := by
        calc |z t₂ i| = Real.sqrt (z t₂ i ^ 2) := (Real.sqrt_sq_eq_abs _).symm
          _ ≤ Real.sqrt (z t₂ i ^ 2 + ε ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      have h2 : |z t₂ i| = |ξ i| * g t₂ i := by
        rw [hz2 i, abs_mul, abs_of_pos (hg_pos t₂ (Set.right_mem_Icc.mpr (le_of_lt h12)) i)]
      linarith)
    have hF1_le : F t₁ ≤ N * ε := by
      have hterm : ∀ i : V, φ (z t₁ i) - |ξ i| * g t₁ i ≤ ε := fun i => by
        dsimp only [φ]
        have h1 : Real.sqrt (z t₁ i ^ 2 + ε ^ 2) ≤ |z t₁ i| + ε := by
          have hsq : z t₁ i ^ 2 + ε ^ 2 ≤ (|z t₁ i| + ε) ^ 2 := by
            rw [add_sq, sq_abs]; nlinarith [abs_nonneg (z t₁ i)]
          exact Real.sqrt_le_iff.mpr ⟨by linarith [abs_nonneg (z t₁ i)], hsq⟩
        have h2 : |z t₁ i| = |ξ i| * g t₁ i := by
          rw [hz1 i, abs_mul, abs_of_pos (hg_pos t₁ (Set.left_mem_Icc.mpr (le_of_lt h12)) i)]
        linarith
      calc F t₁ ≤ ∑ _i : V, ε := Finset.sum_le_sum (fun i _ => hterm i)
        _ = N * ε := by simp [N]
    have hNε_lt : N * ε < D := by
      have hle : ε ≤ D / (2 * N) := min_le_right _ _
      have h1 : N * ε ≤ N * (D / (2 * N)) := mul_le_mul_of_nonneg_left hle (le_of_lt hN_pos)
      have h2 : N * (D / (2 * N)) = D / 2 := by field_simp [ne_of_gt hN_pos]
      linarith
    linarith
  -- Step 2: Single-sign `ξ` with `y(t₁) = y(t₂) = 0` forces `ξ = 0` by cooperative strict positivity!
  funext k
  by_contra hk_ne
  let M : ℝ := Finset.univ.sup' Finset.univ_nonempty (fun i => |α i|)
  have hM_ge : ∀ i, |α i| ≤ M := fun i => Finset.le_sup' (f := fun j => |α j|) (Finset.mem_univ i)
  have hlap_rewrite : ∀ (v : V → ℝ) (i : V), -ρ * G.lap v i = ∑ j : V, (ρ * G.W i j) * (v j - v i) := by
    intro v i; unfold lap; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rcases hsingle_sign with hξ_nn | hξ_np
  · have hk_pos : 0 < ξ k := lt_of_le_of_ne (hξ_nn k) (Ne.symm hk_ne)
    have hy_pos := G.general_graph_coop_strictPos_of_forcing_pos h12
      (a := fun _ i j => ρ * G.W i j) (c := fun _ i => -α i) (f := fun t i => ξ i * g t i) (q := y) (M := M)
      (fun _ _ i j => mul_nonneg (le_of_lt hρ) (G.W_nonneg i j))
      (fun _ _ i j hW => mul_pos hρ hW)
      (fun _ _ i => by linarith [hα i, hM_ge i, le_abs_self (α i)])
      (fun t ht i => mul_nonneg (hξ_nn i) (le_of_lt (hg_pos t ht i)))
      k (fun t ht => mul_pos hk_pos (hg_pos t ⟨le_of_lt ht.1, ht.2⟩ k))
      (fun t ht i => (hy_d t ht i).congr_deriv (by rw [hz_eq t ht i, hlap_rewrite]; ring))
      (fun i => by rw [hy1]; rfl)
      t₂ ⟨h12, le_refl t₂⟩ k
    have hy2k : y t₂ k = 0 := congr_fun hy2 k
    linarith
  · have hk_neg : ξ k < 0 := lt_of_le_of_ne (hξ_np k) hk_ne
    have hy_pos := G.general_graph_coop_strictPos_of_forcing_pos h12
      (a := fun _ i j => ρ * G.W i j) (c := fun _ i => -α i) (f := fun t i => (-ξ i) * g t i)
      (q := fun t i => -y t i) (M := M)
      (fun _ _ i j => mul_nonneg (le_of_lt hρ) (G.W_nonneg i j))
      (fun _ _ i j hW => mul_pos hρ hW)
      (fun _ _ i => by linarith [hα i, hM_ge i, le_abs_self (α i)])
      (fun t ht i => mul_nonneg (by linarith [hξ_np i]) (le_of_lt (hg_pos t ht i)))
      k (fun t ht => mul_pos (by linarith) (hg_pos t ⟨le_of_lt ht.1, ht.2⟩ k))
      (fun t ht i => (hy_d t ht i).neg.congr_deriv (by
        rw [hz_eq t ht i]
        have h1 : -(-ρ * G.lap (y t) i) = ∑ j : V, (ρ * G.W i j) * (-y t j - -y t i) := by
          unfold lap; rw [neg_mul, neg_neg, Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => by ring)
        linear_combination h1))
      (fun i => by rw [hy1]; simp)
      t₂ ⟨h12, le_refl t₂⟩ k
    have hy2k : y t₂ k = 0 := congr_fun hy2 k
    linarith

/-- **Nonlinear Fixed-`ρ` `m = 2` Uniqueness Against Pure Diffusion on EVERY Connected Graph `G`
(Arbitrary `N`, Arbitrary `ρ > 0`, Arbitrary `t₁ < t₂`)**:
If `u` solves pure diffusion `(ρ, 0)` and `v` solves FKPP `(ρ, α₂)` on `[t₁, t₂]` with
`u(t₁) = v(t₁)`, `u(t₂) = v(t₂)`, and the logistic variance `v_i(t)(1 - v_i(t))` is nondecreasing
for all `i ∈ V` (in particular, ANY growing clinical trajectory below 50% saturation:
`v_i(t) ≤ 1/2` and `v'_i(t) ≥ 0`), then `α₂ = 0`! -/
theorem fkpp_zero_alpha_monotone_var_m2_unique (G : ConnectomeGraph V) [Nonempty V]
    {ρ : ℝ} (hρ : 0 < ρ) {α₂ : V → ℝ} {u v : ℝ → V → ℝ} {t₁ t₂ : ℝ} (h12 : t₁ < t₂)
    (hu : G.IsFKPPSolution ρ 0 u (Set.Icc t₁ t₂))
    (hv : G.IsFKPPSolution ρ α₂ v (Set.Icc t₁ t₂))
    (h1 : u t₁ = v t₁) (h2 : u t₂ = v t₂)
    (hvar_mono : ∀ t ∈ Set.Icc t₁ t₂, ∀ i,
      0 ≤ (1 - 2 * v t i) * (-ρ * G.lap (v t) i + α₂ i * logVar (v t) i)) :
    α₂ = 0 := by
  let y : ℝ → V → ℝ := fun t i => v t i - u t i
  let g : ℝ → V → ℝ := fun t i => logVar (v t) i
  let g' : ℝ → V → ℝ := fun t i => (1 - 2 * v t i) * (-ρ * G.lap (v t) i + α₂ i * logVar (v t) i)
  let z : ℝ → V → ℝ := fun t i => -ρ * G.lap (y t) i + 0 * y t i + α₂ i * g t i
  have hlap_sub : ∀ t i, G.lap (v t) i - G.lap (u t) i = G.lap (y t) i := by
    intro t i; unfold lap; rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => by dsimp only [y]; ring)
  have hy_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => y s i) (z t i) t := by
    intro t ht i
    have hd := (hv.2 t ht i).sub (hu.2 t ht i)
    refine hd.congr_deriv ?_
    dsimp only [z, g]; unfold fkppRHS
    simp only [Pi.zero_apply, zero_mul, add_zero]
    have := hlap_sub t i; linear_combination -ρ * this
  have hg_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => g s i) (g' t i) t := by
    intro t ht i
    have hd := (hv.2 t ht i).mul ((hasDerivAt_const t (1 : ℝ)).sub (hv.2 t ht i))
    refine hd.congr_deriv ?_
    dsimp only [g', Pi.sub_apply]; unfold fkppRHS; ring
  have hz_d : ∀ t ∈ Set.Icc t₁ t₂, ∀ i, HasDerivAt (fun s => z s i)
      (-ρ * G.lap (z t) i + 0 * z t i + α₂ i * g' t i) t := by
    intro t ht i
    have hlap_d : HasDerivAt (fun s => G.lap (y s) i) (G.lap (z t) i) t := by
      unfold lap
      have hterm : ∀ j : V, HasDerivAt (fun s => G.W i j * (y s i - y s j))
          (G.W i j * (z t i - z t j)) t := fun j =>
        ((hy_d t ht i).sub (hy_d t ht j)).const_mul (G.W i j)
      simpa using HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => hterm j)
    have hd := (hlap_d.const_mul (-ρ)).add ((hg_d t ht i).const_mul (α₂ i))
    have heq : (fun s => z s i) = (fun s => -ρ * G.lap (y s) i + α₂ i * g s i) := by
      ext s; dsimp only [z]; ring
    rw [heq]; exact hd.congr_deriv (by ring)
  exact G.linear_submarkov_monotone_forcing_unique hρ h12 (α := 0) (ξ := α₂) (y := y) (z := z)
    (g := g) (g' := g')
    (fun _ => le_refl 0)
    (fun t ht i => logVar_pos (hv.1 t ht) i)
    hg_d hvar_mono hy_d (fun _ _ _ => rfl) hz_d
    (by funext i; dsimp only [y]; rw [congr_fun h1 i, sub_self]; rfl)
    (by funext i; dsimp only [y]; rw [congr_fun h2 i, sub_self]; rfl)

end ConnectomeGraph

end ConnectomeFKPP

