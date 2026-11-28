import ConnectomeFKPP.ContinuousAndM3

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- A balanced 2-block equitable partition `V = A ⊔ B` of a weighted connectome graph `G`:
every node in `A` has total edge weight `d_cross > 0` to `B`, and every node in `B` has identical
total edge weight `d_cross > 0` to `A` (e.g., `K₂`, `K_{a,a}`, even cycles `C_{2k}`, hypercubes
`Q_d`, complete graphs `K_{2k}`). -/
structure BalancedEquitablePartition (G : ConnectomeGraph V) where
  block : V → Bool
  d_cross : ℝ
  hd_cross : 0 < d_cross
  cross_weight : ∀ i : V,
    (∑ j ∈ Finset.univ.filter (fun j => block j ≠ block i), G.W i j) = d_cross
  nonempty_A : ∃ i : V, block i = true
  nonempty_B : ∃ i : V, block i = false

namespace BalancedEquitablePartition

variable {G : ConnectomeGraph V} (P : BalancedEquitablePartition G)

/-- Antisymmetric 2-block state lift: `u_i = x` on block `A`, `u_i = 1 - x` on block `B`. -/
def antiLift (x : ℝ) (i : V) : ℝ := if P.block i then x else 1 - x

/-- Antisymmetric 2-block vulnerability lift: `α_i = a` on block `A`, `α_i = -a` on block `B`. -/
def antiAlpha (a : ℝ) (i : V) : ℝ := if P.block i then a else -a

/-- Antisymmetric sign eigenvector `v_i = +1` on `A`, `v_i = -1` on `B`. -/
def signVec (i : V) : ℝ := if P.block i then 1 else -1

lemma antiLift_mem_Ioo {x : ℝ} (hx : 0 < x ∧ x < 1) (i : V) :
    0 < P.antiLift x i ∧ P.antiLift x i < 1 := by
  unfold antiLift
  cases P.block i
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨sub_pos.mpr hx.2, by linarith [hx.1]⟩
  · simp only [↓reduceIte]
    exact hx

lemma logVar_antiLift (x : ℝ) (i : V) :
    logVar (P.antiLift x) i = x * (1 - x) := by
  unfold logVar antiLift
  cases P.block i
  · simp only [Bool.false_eq_true, ↓reduceIte]; ring
  · simp only [↓reduceIte]

/-- Exact Laplacian action on any antisymmetric 2-block state `P.antiLift x`. -/
lemma lap_antiLift (x : ℝ) (i : V) :
    G.lap (P.antiLift x) i =
      if P.block i then P.d_cross * (2 * x - 1) else -(P.d_cross * (2 * x - 1)) := by
  unfold lap
  have hsplit : ∑ j : V, G.W i j * (P.antiLift x i - P.antiLift x j) =
      (∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ P.block i),
        G.W i j * (P.antiLift x i - P.antiLift x j)) +
      (∑ j ∈ Finset.univ.filter (fun j => ¬ P.block j ≠ P.block i),
        G.W i j * (P.antiLift x i - P.antiLift x j)) := by
    rw [Finset.sum_filter_add_sum_filter_not]
  rw [hsplit]
  have hsame : ∑ j ∈ Finset.univ.filter (fun j => ¬ P.block j ≠ P.block i),
      G.W i j * (P.antiLift x i - P.antiLift x j) = 0 := by
    refine Finset.sum_eq_zero (fun j hj => ?_)
    have hbj : P.block j = P.block i := of_not_not (Finset.mem_filter.mp hj).2
    unfold antiLift
    rw [hbj, sub_self, mul_zero]
  rw [hsame, add_zero]
  have hcw := P.cross_weight i
  cases hbi : P.block i
  · rw [hbi] at hcw
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hterm : ∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ false),
        G.W i j * (P.antiLift x i - P.antiLift x j) =
        (∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ false), G.W i j) * (-(2 * x - 1)) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun j hj => ?_)
      have hne : P.block j ≠ false := (Finset.mem_filter.mp hj).2
      have hbt : P.block j = true := by
        cases hbj : P.block j
        · exact absurd hbj hne
        · rfl
      unfold antiLift
      rw [hbi, hbt]
      simp only [Bool.false_eq_true, ↓reduceIte]
      ring
    rw [hterm, hcw]
    ring
  · rw [hbi] at hcw
    simp only [↓reduceIte]
    have hterm : ∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ true),
        G.W i j * (P.antiLift x i - P.antiLift x j) =
        (∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ true), G.W i j) * (2 * x - 1) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl (fun j hj => ?_)
      have hne : P.block j ≠ true := (Finset.mem_filter.mp hj).2
      have hbf : P.block j = false := by
        cases hbj : P.block j
        · rfl
        · exact absurd hbj hne
      unfold antiLift
      rw [hbi, hbf]
      simp only [↓reduceIte, Bool.false_eq_true]
      ring
    rw [hterm, hcw]

lemma diffRatio_antiLift (x : ℝ) (i : V) :
    G.diffRatio (P.antiLift x) i =
      if P.block i then P.d_cross * (2 * x - 1) / (x * (1 - x))
      else -(P.d_cross * (2 * x - 1) / (x * (1 - x))) := by
  unfold diffRatio
  rw [P.lap_antiLift x i, P.logVar_antiLift x i]
  cases P.block i <;> simp [neg_div]

/-- **Exact `M(u)`-Eigenvector Property on the Antisymmetric Manifold.**
Along `u = P.antiLift x` (`x ∈ (0,1)`), the sign vector `v = P.signVec` is an EXACT eigenvector of
`M(u)` with strictly positive eigenvalue `d_cross * (2 * x^2 - 2 * x + 1) / (x * (1 - x))`. -/
theorem antiLift_signVec_eigenvector {x : ℝ} (hx : 0 < x ∧ x < 1) (i : V) :
    G.mulM (P.antiLift x) P.signVec i =
      (P.d_cross * (2 * x ^ 2 - 2 * x + 1) / (x * (1 - x))) * P.signVec i := by
  have hlap_v : G.lap P.signVec i =
      if P.block i then 2 * P.d_cross else -(2 * P.d_cross) := by
    unfold lap
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun j => P.block j ≠ P.block i)]
    have hsame : ∑ j ∈ Finset.univ.filter (fun j => ¬ P.block j ≠ P.block i),
        G.W i j * (P.signVec i - P.signVec j) = 0 := by
      refine Finset.sum_eq_zero (fun j hj => ?_)
      have hbj : P.block j = P.block i := of_not_not (Finset.mem_filter.mp hj).2
      unfold signVec; rw [hbj, sub_self, mul_zero]
    rw [hsame, add_zero]
    have hcw := P.cross_weight i
    cases hbi : P.block i
    · rw [hbi] at hcw
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hterm : ∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ false),
          G.W i j * (P.signVec i - P.signVec j) =
          (∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ false), G.W i j) * (-2) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j hj => ?_)
        have hne : P.block j ≠ false := (Finset.mem_filter.mp hj).2
        have hbt : P.block j = true := by
          cases hbj : P.block j
          · exact absurd hbj hne
          · rfl
        unfold signVec; rw [hbi, hbt]; simp only [Bool.false_eq_true, ↓reduceIte]; ring
      rw [hterm, hcw]; ring
    · rw [hbi] at hcw
      simp only [↓reduceIte]
      have hterm : ∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ true),
          G.W i j * (P.signVec i - P.signVec j) =
          (∑ j ∈ Finset.univ.filter (fun j => P.block j ≠ true), G.W i j) * 2 := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun j hj => ?_)
        have hne : P.block j ≠ true := (Finset.mem_filter.mp hj).2
        have hbf : P.block j = false := by
          cases hbj : P.block j
          · rfl
          · exact absurd hbj hne
        unfold signVec; rw [hbi, hbf]; simp only [↓reduceIte, Bool.false_eq_true]; ring
      rw [hterm, hcw]; ring
  set p : ℝ := x * (1 - x) with hp_def
  have hp : p ≠ 0 := ne_of_gt (mul_pos hx.1 (sub_pos.mpr hx.2))
  unfold mulM
  rw [hlap_v, P.lap_antiLift x i, P.logVar_antiLift x i, ← hp_def]
  unfold antiLift signVec
  cases hbi : P.block i
  · simp only [Bool.false_eq_true, ↓reduceIte]
    field_simp [hp]
    rw [hp_def]
    ring
  · simp only [↓reduceIte]
    field_simp [hp]
    rw [hp_def]
    ring

/-- **Invariance of the Antisymmetric Manifold.**
Any 1D solution `x(t) ∈ (0,1)` of `x' = -ρ d_cross (2x - 1) + a x(1-x)` lifts to an EXACT
`N`-node connectome Fisher–KPP solution `u_i(t) = P.antiLift (x t) i` with `α = P.antiAlpha a`. -/
theorem antiLift_isFKPPSolution {ρ a : ℝ} {x : ℝ → ℝ} {I : Set ℝ}
    (hx_mem : ∀ t ∈ I, 0 < x t ∧ x t < 1)
    (hx_ode : ∀ t ∈ I, HasDerivAt x (-ρ * P.d_cross * (2 * x t - 1) + a * (x t * (1 - x t))) t) :
    G.IsFKPPSolution ρ (P.antiAlpha a) (fun t => P.antiLift (x t)) I := by
  constructor
  · intro t ht i
    exact P.antiLift_mem_Ioo (hx_mem t ht) i
  · intro t ht i
    have hfkpp : G.fkppRHS ρ (P.antiAlpha a) (P.antiLift (x t)) i =
        if P.block i then -ρ * P.d_cross * (2 * x t - 1) + a * (x t * (1 - x t))
        else -(-ρ * P.d_cross * (2 * x t - 1) + a * (x t * (1 - x t))) := by
      unfold fkppRHS
      rw [P.lap_antiLift (x t) i, P.logVar_antiLift (x t) i]
      unfold antiAlpha
      cases P.block i <;> simp <;> ring
    rw [hfkpp]
    unfold antiLift
    cases hbi : P.block i
    · simp only [hbi, Bool.false_eq_true, ↓reduceIte]
      exact (hx_ode t ht).const_sub (1 : ℝ)
    · simp only [hbi, ↓reduceIte]
      exact hx_ode t ht

/-- **Theorem 6b (Exact ALL-`m` Unknown-Interval Antisymmetric Dual Family).**
For EVERY finite snapshot count `m ≥ 2` and ANY strictly increasing scan times `t : Fin m → ℝ`
along an antisymmetric coupled trajectory `P.antiLift (x t)` with `x` strictly monotone on `I`,
there exists an explicit global **uncoupled** (`ρ' = 0`) solution `v` and strictly increasing
warped scan times `t' : Fin m → ℝ` such that `v (t' k) i = P.antiLift (x (t k)) i` **identically**
for every scan `k : Fin m` and every brain region `i : V`. -/
theorem antisymmetric_all_m_unknown_interval_dual {m : ℕ} (hm : 2 ≤ m)
    {x : ℝ → ℝ} {I : Set ℝ} (hx_mem : ∀ s ∈ I, 0 < x s ∧ x s < 1)
    (hx_mono : StrictMonoOn x I ∨ StrictAntiOn x I)
    {t : Fin m → ℝ} (ht_mem : ∀ k, t k ∈ I) (ht_inc : StrictMono t) :
    let i0 : Fin m := ⟨0, by omega⟩
    let i1 : Fin m := ⟨1, by omega⟩
    let Δz : ℝ := logit (x (t i1)) - logit (x (t i0))
    let α' : V → ℝ := P.antiAlpha Δz
    let t' : Fin m → ℝ := fun k => (logit (x (t k)) - logit (x (t i0))) / Δz
    G.IsFKPPSolution 0 α' (uncoupledTraj (P.antiLift (x (t i0))) α' 0) Set.univ ∧
      StrictMono t' ∧
      (∀ k : Fin m, ∀ i : V,
        uncoupledTraj (P.antiLift (x (t i0))) α' 0 (t' k) i = P.antiLift (x (t k)) i) := by
  intro i0 i1 Δz α' t'
  have hlt01 : t i0 < t i1 := ht_inc (show i0 < i1 by simp [i0, i1])
  have hΔz_ne : Δz ≠ 0 := by
    dsimp only [Δz]
    rcases hx_mono with hinc | hdec
    · have hxlt : x (t i0) < x (t i1) := hinc (ht_mem i0) (ht_mem i1) hlt01
      have hzl := (logit_lt_logit_iff (hx_mem _ (ht_mem i0)) (hx_mem _ (ht_mem i1))).mpr hxlt
      linarith
    · have hxgt : x (t i1) < x (t i0) := hdec (ht_mem i0) (ht_mem i1) hlt01
      have hzl := (logit_lt_logit_iff (hx_mem _ (ht_mem i1)) (hx_mem _ (ht_mem i0))).mpr hxgt
      linarith
  have hlogit_sub : ∀ s ∈ I, logit (1 - x s) = -logit (x s) := by
    intro s hs
    have hx := hx_mem s hs
    unfold logit
    rw [← Real.log_inv, inv_div]
    congr 1
    ring
  refine ⟨G.uncoupledTraj_isFKPPSolution _ α' 0, ?_, ?_⟩
  · -- Strict monotonicity of warped timestamps t'
    intro a b hab
    have htab : t a < t b := ht_inc hab
    dsimp only [t']
    rcases hx_mono with hinc | hdec
    · have hΔz_pos : 0 < Δz := by
        dsimp only [Δz]
        have := (logit_lt_logit_iff (hx_mem _ (ht_mem i0)) (hx_mem _ (ht_mem i1))).mpr
          (hinc (ht_mem i0) (ht_mem i1) hlt01)
        linarith
      have hzab : logit (x (t a)) < logit (x (t b)) :=
        (logit_lt_logit_iff (hx_mem _ (ht_mem a)) (hx_mem _ (ht_mem b))).mpr
          (hinc (ht_mem a) (ht_mem b) htab)
      exact div_lt_div_of_pos_right (by linarith) hΔz_pos
    · have hΔz_neg : 0 < -Δz := by
        dsimp only [Δz]
        have := (logit_lt_logit_iff (hx_mem _ (ht_mem i1)) (hx_mem _ (ht_mem i0))).mpr
          (hdec (ht_mem i0) (ht_mem i1) hlt01)
        linarith
      have hzab : logit (x (t b)) < logit (x (t a)) :=
        (logit_lt_logit_iff (hx_mem _ (ht_mem b)) (hx_mem _ (ht_mem a))).mpr
          (hdec (ht_mem a) (ht_mem b) htab)
      have hflip : ∀ u : ℝ, u / Δz = (-u) / (-Δz) := fun u => by rw [neg_div_neg_eq]
      rw [hflip, hflip]
      exact div_lt_div_of_pos_right (by linarith) hΔz_neg
  · -- Exact snapshot match at EVERY scan k and EVERY region i
    intro k i
    unfold uncoupledTraj
    rw [sub_zero]
    dsimp only [α', t']
    unfold antiAlpha antiLift
    cases hbi : P.block i
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hlogit_sub (t i0) (ht_mem i0)]
      have harg : -logit (x (t i0)) + -Δz * ((logit (x (t k)) - logit (x (t i0))) / Δz) =
          -logit (x (t k)) := by
        field_simp [hΔz_ne]
        ring
      rw [harg, ← hlogit_sub (t k) (ht_mem k)]
      have h1x := P.antiLift_mem_Ioo (hx_mem (t k) (ht_mem k)) i
      unfold antiLift at h1x
      rw [hbi] at h1x
      simp only [Bool.false_eq_true, ↓reduceIte] at h1x
      exact sigmoid_logit h1x.1 h1x.2
    · simp only [↓reduceIte]
      have harg : logit (x (t i0)) + Δz * ((logit (x (t k)) - logit (x (t i0))) / Δz) =
          logit (x (t k)) := by
        field_simp [hΔz_ne]
        ring
      rw [harg]
      exact sigmoid_logit (hx_mem (t k) (ht_mem k)).1 (hx_mem (t k) (ht_mem k)).2

/-- Strict monotonicity of the 1D antisymmetric diffusive-to-logistic ratio
`f_A(x) = d_cross * (2 x - 1) / (x (1 - x))` on `(0, 1)`. -/
lemma strictMono_fA {x y : ℝ} (hx : 0 < x ∧ x < 1) (hy : 0 < y ∧ y < 1) (hxy : x < y) :
    P.d_cross * (2 * x - 1) / (x * (1 - x)) < P.d_cross * (2 * y - 1) / (y * (1 - y)) := by
  have hpx : 0 < x * (1 - x) := mul_pos hx.1 (sub_pos.mpr hx.2)
  have hpy : 0 < y * (1 - y) := mul_pos hy.1 (sub_pos.mpr hy.2)
  rw [div_lt_div_iff₀ hpx hpy]
  have hdiff : P.d_cross * (2 * y - 1) * (x * (1 - x)) - P.d_cross * (2 * x - 1) * (y * (1 - y)) =
      P.d_cross * (y - x) * (x * y + (1 - x) * (1 - y)) := by ring
  have hpos : 0 < P.d_cross * (y - x) * (x * y + (1 - x) * (1 - y)) := by
    apply mul_pos (mul_pos P.hd_cross (sub_pos.mpr hxy))
    exact add_pos (mul_pos hx.1 hy.1) (mul_pos (sub_pos.mpr hx.2) (sub_pos.mpr hy.2))
  linarith

/-- **Corollary 4.3 (Global Finite-Interval `m = 3` Known-Time Uncoupling Impossibility on
Antisymmetric Trajectories).**
In sharp contrast to Theorem 6b (all-`m` unknown-interval mimicry), when scan timestamps
`t₁ < t₂ < t₃` are **known** and `ρ ≠ 0`, NO uncoupled (`ρ' = 0`) trajectory can match any strictly
monotone antisymmetric coupled trajectory `P.antiLift (x t)` at `(t₁, t₂, t₃)` for ANY finite
intervals! -/
theorem antisymmetric_m3_known_time_globally_impossible {ρ a : ℝ} (hρ : ρ ≠ 0)
    {x : ℝ → ℝ} {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hx_mem : ∀ s ∈ Set.Icc t₁ t₃, 0 < x s ∧ x s < 1)
    (hx_ode : ∀ s ∈ Set.Icc t₁ t₃,
      HasDerivAt x (-ρ * P.d_cross * (2 * x s - 1) + a * (x s * (1 - x s))) s)
    (hx_mono : StrictMonoOn x (Set.Icc t₁ t₃) ∨ StrictAntiOn x (Set.Icc t₁ t₃)) :
    ¬ ∃ (α' : V → ℝ) (v : ℝ → V → ℝ),
      G.IsFKPPSolution 0 α' v (Set.Icc t₁ t₃) ∧
      (∀ i, v t₁ i = P.antiLift (x t₁) i) ∧
      (∀ i, v t₂ i = P.antiLift (x t₂) i) ∧
      (∀ i, v t₃ i = P.antiLift (x t₃) i) := by
  rintro ⟨α', v, hv, hv1, hv2, hv3⟩
  obtain ⟨iA, hiA⟩ := P.nonempty_A
  have hsol := P.antiLift_isFKPPSolution hx_mem hx_ode
  -- Along the uncoupled solution v, logit(v t iA) has constant derivative α' iA
  have hv_slope : (logit (P.antiLift (x t₂) iA) - logit (P.antiLift (x t₁) iA)) / (t₂ - t₁) =
      (logit (P.antiLift (x t₃) iA) - logit (P.antiLift (x t₂) iA)) / (t₃ - t₂) := by
    have hftc_v : ∀ {p q : ℝ}, p < q → Set.uIcc p q ⊆ Set.Icc t₁ t₃ →
        (logit (v q iA) - logit (v p iA)) / (q - p) = α' iA := by
      intro p q hpq hsub
      have hderiv_v : ∀ s ∈ Set.uIcc p q, HasDerivAt (fun r => logit (v r iA)) (α' iA) s := by
        intro s hs
        simpa [zero_mul, sub_zero] using G.hasDerivAt_logit_fkpp hv (hsub hs) iA
      have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv_v intervalIntegrable_const
      rw [intervalIntegral.integral_const, smul_eq_mul] at hint
      have hne : q - p ≠ 0 := ne_of_gt (sub_pos.mpr hpq)
      rw [← hint]
      field_simp [hne]
    have hs12 := hftc_v ht12 (by rw [Set.uIcc_of_le (le_of_lt ht12)]; exact Set.Icc_subset_Icc_right (le_of_lt ht23))
    have hs23 := hftc_v ht23 (by rw [Set.uIcc_of_le (le_of_lt ht23)]; exact Set.Icc_subset_Icc_left (le_of_lt ht12))
    rw [← hv1 iA, ← hv2 iA, ← hv3 iA, hs12, hs23]
  -- Continuity of f_iA(u(t)) on [t₁, t₃]
  have hx_cont : ContinuousOn x (Set.Icc t₁ t₃) := fun s hs =>
    (hx_ode s hs).continuousAt.continuousWithinAt
  have hf_eq : ∀ s, G.diffRatio (P.antiLift (x s)) iA =
      P.d_cross * (2 * x s - 1) / (x s * (1 - x s)) := fun s => by
    rw [P.diffRatio_antiLift (x s) iA, hiA]; rfl
  have hf_cont : ContinuousOn (fun s => G.diffRatio (P.antiLift (x s)) iA) (Set.Icc t₁ t₃) := by
    simp_rw [hf_eq]
    refine ContinuousOn.div ?_ ?_ (fun s hs => ne_of_gt (mul_pos (hx_mem s hs).1 (sub_pos.mpr (hx_mem s hs).2)))
    · exact continuousOn_const.mul ((continuousOn_const.mul hx_cont).sub continuousOn_const)
    · exact hx_cont.mul (continuousOn_const.sub hx_cont)
  -- By Corollary 4.3, interval averages of f_iA on [t₁, t₂] and [t₂, t₃] must be equal!
  have havg_eq := (G.m3_known_uncoupling_integral_iff hρ ht12 ht23 hsol iA hf_cont).mp hv_slope
  set f : ℝ → ℝ := fun s => G.diffRatio (P.antiLift (x s)) iA
  have ht1_mem : t₁ ∈ Set.Icc t₁ t₃ := ⟨le_rfl, le_of_lt (ht12.trans ht23)⟩
  have ht2_mem : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have ht3_mem : t₃ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt (ht12.trans ht23), le_rfl⟩
  have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsub23 : Set.Icc t₂ t₃ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt ht12)
  rcases hx_mono with hinc | hdec
  · -- Strictly increasing case: avg(t₁, t₂) < f(t₂) < avg(t₂, t₃)
    have hf_lt : ∀ s ∈ Set.Icc t₁ t₃, ∀ r ∈ Set.Icc t₁ t₃, s < r → f s < f r := by
      intro s hs r hr hsr
      dsimp only [f]; rw [hf_eq s, hf_eq r]
      exact P.strictMono_fA (hx_mem s hs) (hx_mem r hr) (hinc hs hr hsr)
    have hint12 : (∫ s in t₁..t₂, f s) < ∫ _ in t₁..t₂, f t₂ := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht12 (hf_cont.mono hsub12) continuousOn_const ?_ ⟨t₁, ⟨le_rfl, le_of_lt ht12⟩, hf_lt t₁ ht1_mem t₂ ht2_mem ht12⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₁ t₂ := Set.Ioc_subset_Icc_self hs
      rcases eq_or_lt_of_le hs.2 with rfl | hlt
      · exact le_rfl
      · exact le_of_lt (hf_lt s (hsub12 hsIcc) t₂ ht2_mem hlt)
    have hint23 : (∫ _ in t₂..t₃, f t₂) < ∫ s in t₂..t₃, f s := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht23 continuousOn_const (hf_cont.mono hsub23) ?_ ⟨t₃, ⟨le_of_lt ht23, le_rfl⟩, hf_lt t₂ ht2_mem t₃ ht3_mem ht23⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₂ t₃ := Set.Ioc_subset_Icc_self hs
      exact le_of_lt (hf_lt t₂ ht2_mem s (hsub23 hsIcc) hs.1)
    rw [intervalIntegral.integral_const, smul_eq_mul] at hint12 hint23
    have hlt1 : (∫ s in t₁..t₂, f s) / (t₂ - t₁) < f t₂ := (div_lt_iff₀ (sub_pos.mpr ht12)).mpr (by linarith)
    have hlt2 : f t₂ < (∫ s in t₂..t₃, f s) / (t₃ - t₂) := (lt_div_iff₀ (sub_pos.mpr ht23)).mpr (by linarith)
    linarith
  · -- Strictly decreasing case: avg(t₂, t₃) < f(t₂) < avg(t₁, t₂)
    have hf_gt : ∀ s ∈ Set.Icc t₁ t₃, ∀ r ∈ Set.Icc t₁ t₃, s < r → f r < f s := by
      intro s hs r hr hsr
      dsimp only [f]; rw [hf_eq s, hf_eq r]
      exact P.strictMono_fA (hx_mem r hr) (hx_mem s hs) (hdec hs hr hsr)
    have hint12 : (∫ _ in t₁..t₂, f t₂) < ∫ s in t₁..t₂, f s := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht12 continuousOn_const (hf_cont.mono hsub12) ?_ ⟨t₁, ⟨le_rfl, le_of_lt ht12⟩, hf_gt t₁ ht1_mem t₂ ht2_mem ht12⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₁ t₂ := Set.Ioc_subset_Icc_self hs
      rcases eq_or_lt_of_le hs.2 with rfl | hlt
      · exact le_rfl
      · exact le_of_lt (hf_gt s (hsub12 hsIcc) t₂ ht2_mem hlt)
    have hint23 : (∫ s in t₂..t₃, f s) < ∫ _ in t₂..t₃, f t₂ := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht23 (hf_cont.mono hsub23) continuousOn_const ?_ ⟨t₃, ⟨le_of_lt ht23, le_rfl⟩, hf_gt t₂ ht2_mem t₃ ht3_mem ht23⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₂ t₃ := Set.Ioc_subset_Icc_self hs
      exact le_of_lt (hf_gt t₂ ht2_mem s (hsub23 hsIcc) hs.1)
    rw [intervalIntegral.integral_const, smul_eq_mul] at hint12 hint23
    have hgt1 : f t₂ < (∫ s in t₁..t₂, f s) / (t₂ - t₁) := (lt_div_iff₀ (sub_pos.mpr ht12)).mpr (by linarith)
    have hgt2 : (∫ s in t₂..t₃, f s) / (t₃ - t₂) < f t₂ := (div_lt_iff₀ (sub_pos.mpr ht23)).mpr (by linarith)
    linarith

end BalancedEquitablePartition
end ConnectomeGraph
end ConnectomeFKPP
end
