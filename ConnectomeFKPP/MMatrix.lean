import ConnectomeFKPP.Basic

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-- Exact action of `M(u)` on the positive logistic-variance vector `p(u)_i = u_i (1 - u_i)`:
`(M(u) p(u))_i = ∑_j W_{ij} (u_i - u_j)^2 ≥ 0`. -/
theorem mulM_logVar {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) (i : V) :
    G.mulM u (logVar u) i = ∑ j : V, G.W i j * (u i - u j) ^ 2 := by
  have hp : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  unfold mulM lap
  have h1 : (1 - 2 * u i) / logVar u i * (∑ j : V, G.W i j * (u i - u j)) * logVar u i =
      ∑ j : V, G.W i j * ((1 - 2 * u i) * (u i - u j)) := by
    rw [mul_right_comm, div_mul_cancel₀ _ hp, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [h1, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  unfold logVar
  ring

/-- **Theorem 1a (Exact Sum-of-Squares Factorization of `x^T M(u) x`).**
For any weighted undirected graph `G`, any interior state `u ∈ (0,1)^V`, and any `x ∈ ℝ^V`,
writing `y_i = x_i / (u_i (1 - u_i))`:
`x^T M(u) x = ∑_i p_i y_i^2 ∑_j W_{ij} (u_i - u_j)^2 + (1/2) ∑_{i,j} W_{ij} p_i p_j (y_i - y_j)^2`. -/
theorem quadM_eq_sos {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) (x : V → ℝ) :
    let y : V → ℝ := fun i => x i / logVar u i
    G.quadM u x =
      (∑ i : V, logVar u i * (y i) ^ 2 * ∑ j : V, G.W i j * (u i - u j) ^ 2) +
      (1 / 2 : ℝ) * ∑ i : V, ∑ j : V, G.W i j * logVar u i * logVar u j * (y i - y j) ^ 2 := by
  intro y
  have hxy : ∀ i, x i = logVar u i * y i := fun i => by
    dsimp only [y]
    exact (mul_div_cancel₀ (x i) (ne_of_gt (logVar_pos hu i))).symm
  -- Rewrite quadM u x as a double sum over (i, j)
  have hquad : G.quadM u x =
      ∑ i : V, ∑ j : V, G.W i j *
        (x i * (x i - x j) - ((1 - 2 * u i) / logVar u i) * (x i) ^ 2 * (u i - u j)) := by
    unfold quadM mulM lap
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [mul_sub, Finset.mul_sum]
    have hpull : x i * ((1 - 2 * u i) / logVar u i * (∑ j : V, G.W i j * (u i - u j)) * x i) =
        ∑ j : V, G.W i j * (((1 - 2 * u i) / logVar u i) * (x i) ^ 2 * (u i - u j)) := by
      have hfactor : x i * ((1 - 2 * u i) / logVar u i * (∑ j : V, G.W i j * (u i - u j)) * x i) =
          ((1 - 2 * u i) / logVar u i * (x i) ^ 2) * ∑ j : V, G.W i j * (u i - u j) := by ring
      rw [hfactor, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hpull, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  -- Symmetrize the (i, j) double sum using W i j = W j i
  have hsymm : ∀ g : V → V → ℝ,
      ∑ i : V, ∑ j : V, g i j = (1 / 2 : ℝ) * ∑ i : V, ∑ j : V, (g i j + g j i) := by
    intro g
    have hsw : ∑ i : V, ∑ j : V, g j i = ∑ i : V, ∑ j : V, g i j := by
      rw [Finset.sum_comm]
    have hadd : ∑ i : V, ∑ j : V, (g i j + g j i) =
        (∑ i : V, ∑ j : V, g i j) + ∑ i : V, ∑ j : V, g j i := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_add_distrib)
    linarith
  rw [hquad, hsymm]
  -- Expand the RHS also into (1/2) * double sum over (i, j)
  have hrhs1 : ∑ i : V, logVar u i * (y i) ^ 2 * ∑ j : V, G.W i j * (u i - u j) ^ 2 =
      (1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
        (G.W i j * logVar u i * (y i) ^ 2 * (u i - u j) ^ 2 +
         G.W j i * logVar u j * (y j) ^ 2 * (u j - u i) ^ 2) := by
    have hpull : ∑ i : V, logVar u i * (y i) ^ 2 * ∑ j : V, G.W i j * (u i - u j) ^ 2 =
        ∑ i : V, ∑ j : V, G.W i j * logVar u i * (y i) ^ 2 * (u i - u j) ^ 2 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [hpull, hsymm]
  rw [hrhs1, ← mul_add, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  have hpi : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  have hpj : logVar u j ≠ 0 := ne_of_gt (logVar_pos hu j)
  rw [G.W_symm j i, hxy i, hxy j]
  unfold logVar at hpi hpj ⊢
  field_simp [hpi, hpj]
  ring

/-- `M(u)` is positive semidefinite for every `u ∈ (0,1)^V`. -/
theorem quadM_nonneg {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) (x : V → ℝ) :
    0 ≤ G.quadM u x := by
  rw [G.quadM_eq_sos hu x]
  dsimp only
  apply add_nonneg
  · refine Finset.sum_nonneg (fun i _ => ?_)
    refine mul_nonneg (mul_nonneg (le_of_lt (logVar_pos hu i)) (sq_nonneg _)) ?_
    exact Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i j) (sq_nonneg _))
  · refine mul_nonneg (by norm_num) ?_
    refine Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => ?_))
    exact mul_nonneg
      (mul_nonneg (mul_nonneg (G.W_nonneg i j) (le_of_lt (logVar_pos hu i)))
        (le_of_lt (logVar_pos hu j)))
      (sq_nonneg _)

/-- **Theorem 1b (Strict Positive Definiteness of `M(u)` for Non-Uniform States).**
If `u ∈ (0,1)^V` is non-uniform and `x ≠ 0`, then `x^T M(u) x > 0`. -/
theorem quadM_pos_of_nonuniform {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (hnu : ¬ ∀ i j, u i = u j) {x : V → ℝ} (hx : ∃ k, x k ≠ 0) :
    0 < G.quadM u x := by
  have hge := G.quadM_nonneg hu x
  refine lt_of_le_of_ne hge (Ne.symm ?_)
  intro hzero
  rw [G.quadM_eq_sos hu x] at hzero
  dsimp only at hzero
  set y : V → ℝ := fun i => x i / logVar u i
  have hterm1_nn : 0 ≤ ∑ i : V, logVar u i * (y i) ^ 2 * ∑ j : V, G.W i j * (u i - u j) ^ 2 :=
    Finset.sum_nonneg (fun i _ =>
      mul_nonneg (mul_nonneg (le_of_lt (logVar_pos hu i)) (sq_nonneg _))
        (Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i j) (sq_nonneg _))))
  have hterm2_nn : 0 ≤ (1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
      G.W i j * logVar u i * logVar u j * (y i - y j) ^ 2 :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ =>
      mul_nonneg (mul_nonneg (mul_nonneg (G.W_nonneg i j) (le_of_lt (logVar_pos hu i)))
        (le_of_lt (logVar_pos hu j))) (sq_nonneg _))))
  have h1_zero : ∑ i : V, logVar u i * (y i) ^ 2 * ∑ j : V, G.W i j * (u i - u j) ^ 2 = 0 := by
    linarith
  have h2_zero : ∑ i : V, ∑ j : V, G.W i j * logVar u i * logVar u j * (y i - y j) ^ 2 = 0 := by
    linarith
  -- From h2_zero and connectedness, y is globally constant
  have hy_const : ∀ i j, y i = y j := by
    refine G.eq_of_edge_eq (fun i j hW => ?_)
    have hi : ∑ j' : V, G.W i j' * logVar u i * logVar u j' * (y i - y j') ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => Finset.sum_nonneg (fun j' _ =>
        mul_nonneg (mul_nonneg (mul_nonneg (G.W_nonneg i' j') (le_of_lt (logVar_pos hu i')))
          (le_of_lt (logVar_pos hu j'))) (sq_nonneg _)))).mp h2_zero i (Finset.mem_univ i)
    have hij : G.W i j * logVar u i * logVar u j * (y i - y j) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ =>
        mul_nonneg (mul_nonneg (mul_nonneg (G.W_nonneg i j') (le_of_lt (logVar_pos hu i)))
          (le_of_lt (logVar_pos hu j'))) (sq_nonneg _))).mp hi j (Finset.mem_univ j)
    have hcoeff : 0 < G.W i j * logVar u i * logVar u j :=
      mul_pos (mul_pos hW (logVar_pos hu i)) (logVar_pos hu j)
    have hsq : (y i - y j) ^ 2 = 0 := (mul_eq_zero.mp hij).resolve_left (ne_of_gt hcoeff)
    linarith [sq_eq_zero_iff.mp hsq]
  -- Pick an edge (a, b) with W a b > 0 and u a ≠ u b
  obtain ⟨a, b, hWab, huab⟩ := G.exists_edge_ne_of_nonuniform hnu
  have ha0 : logVar u a * (y a) ^ 2 * ∑ j : V, G.W a j * (u a - u j) ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun i _ =>
      mul_nonneg (mul_nonneg (le_of_lt (logVar_pos hu i)) (sq_nonneg _))
        (Finset.sum_nonneg (fun j _ => mul_nonneg (G.W_nonneg i j) (sq_nonneg _))))).mp
      h1_zero a (Finset.mem_univ a)
  have hsum_pos : 0 < ∑ j : V, G.W a j * (u a - u j) ^ 2 := by
    have hterm_pos : 0 < G.W a b * (u a - u b) ^ 2 :=
      mul_pos hWab (sq_pos_of_ne_zero (sub_ne_zero.mpr huab))
    exact lt_of_lt_of_le hterm_pos
      (Finset.single_le_sum (fun j _ => mul_nonneg (G.W_nonneg a j) (sq_nonneg _)) (Finset.mem_univ b))
  have hya2 : logVar u a * (y a) ^ 2 = 0 := (mul_eq_zero.mp ha0).resolve_right (ne_of_gt hsum_pos)
  have hya : y a = 0 := sq_eq_zero_iff.mp ((mul_eq_zero.mp hya2).resolve_left (ne_of_gt (logVar_pos hu a)))
  obtain ⟨k, hxk⟩ := hx
  have hyk : y k = 0 := (hy_const k a).trans hya
  have hxkeq : x k = 0 := by
    have : x k / logVar u k = 0 := hyk
    exact (div_eq_zero_iff.mp this).resolve_right (ne_of_gt (logVar_pos hu k))
  exact hxk hxkeq

/-- **Invertibility of `M(u)` for non-uniform interior states**: `M(u) x = 0 ↔ x = 0`. -/
theorem mulM_eq_zero_iff_of_nonuniform {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (hnu : ¬ ∀ i j, u i = u j) (x : V → ℝ) :
    (∀ i, G.mulM u x i = 0) ↔ (∀ i, x i = 0) := by
  constructor
  · intro hM
    by_contra hx
    push Not at hx
    have hpos := G.quadM_pos_of_nonuniform hu hnu hx
    have hzero : G.quadM u x = 0 := by
      unfold quadM
      exact Finset.sum_eq_zero (fun i _ => by rw [hM i, mul_zero])
    linarith
  · intro hx i
    unfold mulM lap
    simp [hx]

/-- On uniform interior states `u ≡ c`, `M(u) = L`, so `M(u) x = 0` iff `x` is spatially uniform. -/
theorem mulM_eq_lap_of_uniform {u : V → ℝ} (hunif : ∀ i j, u i = u j) (x : V → ℝ) (i : V) :
    G.mulM u x i = G.lap x i := by
  have hL : G.lap u i = 0 := (G.lap_eq_zero_iff_uniform u).mpr hunif i
  simp [mulM, hL]

theorem mulM_eq_zero_iff_of_uniform {u : V → ℝ} (hunif : ∀ i j, u i = u j) (x : V → ℝ) :
    (∀ i, G.mulM u x i = 0) ↔ (∀ i j, x i = x j) := by
  simp_rw [G.mulM_eq_lap_of_uniform hunif x]
  exact G.lap_eq_zero_iff_uniform x

/-- **Theorem 1c (Exact Boundary Instability Identity at `u = 0`).**
For any interior state `u ∈ (0,1)^V` with `c = f(u)`:
`u^T (L - diag(c)) u = -(1/2) ∑_{i,j} W_{ij} (u_i - u_j)^2 (u_i + u_j - u_i u_j) / ((1 - u_i)(1 - u_j))`. -/
theorem boundary_instability_zero_identity {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) :
    ∑ i : V, u i * (G.lap u i - G.diffRatio u i * u i) =
      -(1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
        G.W i j * (u i - u j) ^ 2 * (u i + u j - u i * u j) / ((1 - u i) * (1 - u j)) := by
  have h1 : ∑ i : V, u i * (G.lap u i - G.diffRatio u i * u i) =
      ∑ i : V, ∑ j : V, G.W i j * (u i - u j) * (u i - u i / (1 - u i)) := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    have hui : u i ≠ 0 := ne_of_gt (hu i).1
    have h1ui : 1 - u i ≠ 0 := ne_of_gt (sub_pos.mpr (hu i).2)
    have hcoeff : u i * (G.lap u i - G.diffRatio u i * u i) =
        (u i - u i / (1 - u i)) * G.lap u i := by
      unfold diffRatio logVar
      field_simp [hui, h1ui]
    rw [hcoeff]
    unfold lap
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  have hsymm : ∀ g : V → V → ℝ,
      ∑ i : V, ∑ j : V, g i j = (1 / 2 : ℝ) * ∑ i : V, ∑ j : V, (g i j + g j i) := by
    intro g
    have hsw : ∑ i : V, ∑ j : V, g j i = ∑ i : V, ∑ j : V, g i j := by rw [Finset.sum_comm]
    have hadd : ∑ i : V, ∑ j : V, (g i j + g j i) =
        (∑ i : V, ∑ j : V, g i j) + ∑ i : V, ∑ j : V, g j i := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_add_distrib)
    linarith
  rw [h1, hsymm]
  have hneg : -(1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
      G.W i j * (u i - u j) ^ 2 * (u i + u j - u i * u j) / ((1 - u i) * (1 - u j)) =
      (1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
      -(G.W i j * (u i - u j) ^ 2 * (u i + u j - u i * u j) / ((1 - u i) * (1 - u j))) := by
    simp_rw [Finset.sum_neg_distrib]
    ring
  rw [hneg]
  congr 1
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  have h1ui : 1 - u i ≠ 0 := ne_of_gt (sub_pos.mpr (hu i).2)
  have h1uj : 1 - u j ≠ 0 := ne_of_gt (sub_pos.mpr (hu j).2)
  rw [G.W_symm j i]
  field_simp [h1ui, h1uj]
  ring

/-- Whenever `u ∈ (0,1)^V` is non-uniform, `u^T (L - diag(f(u))) u < 0`, certifying strict
instability of the `u = 0` boundary equilibrium. -/
theorem boundary_instability_zero_neg {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (hnu : ¬ ∀ i j, u i = u j) :
    ∑ i : V, u i * (G.lap u i - G.diffRatio u i * u i) < 0 := by
  rw [G.boundary_instability_zero_identity hu]
  have hterm_nn : ∀ i j, 0 ≤ G.W i j * (u i - u j) ^ 2 * (u i + u j - u i * u j) / ((1 - u i) * (1 - u j)) := by
    intro i j
    have hnum : 0 < u i + u j - u i * u j := by
      have : u i + u j - u i * u j = 1 - (1 - u i) * (1 - u j) := by ring
      rw [this]
      nlinarith [(hu i).1, (hu i).2, (hu j).1, (hu j).2]
    have hden : 0 < (1 - u i) * (1 - u j) := mul_pos (sub_pos.mpr (hu i).2) (sub_pos.mpr (hu j).2)
    exact div_nonneg (mul_nonneg (mul_nonneg (G.W_nonneg i j) (sq_nonneg _)) (le_of_lt hnum)) (le_of_lt hden)
  obtain ⟨a, b, hWab, huab⟩ := G.exists_edge_ne_of_nonuniform hnu
  have hpos_ab : 0 < G.W a b * (u a - u b) ^ 2 * (u a + u b - u a * u b) / ((1 - u a) * (1 - u b)) := by
    have hnum : 0 < u a + u b - u a * u b := by
      have : u a + u b - u a * u b = 1 - (1 - u a) * (1 - u b) := by ring
      rw [this]
      nlinarith [(hu a).1, (hu a).2, (hu b).1, (hu b).2]
    have hden : 0 < (1 - u a) * (1 - u b) := mul_pos (sub_pos.mpr (hu a).2) (sub_pos.mpr (hu b).2)
    exact div_pos (mul_pos (mul_pos hWab (sq_pos_of_ne_zero (sub_ne_zero.mpr huab))) hnum) hden
  have hsum_pos : 0 < ∑ i : V, ∑ j : V,
      G.W i j * (u i - u j) ^ 2 * (u i + u j - u i * u j) / ((1 - u i) * (1 - u j)) := by
    have hinner : 0 < ∑ j : V, G.W a j * (u a - u j) ^ 2 * (u a + u j - u a * u j) / ((1 - u a) * (1 - u j)) :=
      lt_of_lt_of_le hpos_ab (Finset.single_le_sum (fun j _ => hterm_nn a j) (Finset.mem_univ b))
    exact lt_of_lt_of_le hinner (Finset.single_le_sum (fun i _ => Finset.sum_nonneg (fun j _ => hterm_nn i j)) (Finset.mem_univ a))
  linarith

/-- **Theorem 1d (Exact Boundary Instability Identity at `u = 1`).**
For any interior state `u ∈ (0,1)^V` with `c = f(u)`:
`(1 - u)^T (L + diag(c)) (1 - u) = -(1/2) ∑_{i,j} W_{ij} (u_i - u_j)^2 (1 - u_i u_j) / (u_i u_j)`. -/
theorem boundary_instability_one_identity {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) :
    ∑ i : V, (1 - u i) * (G.lap (fun k => 1 - u k) i + G.diffRatio u i * (1 - u i)) =
      -(1 / 2 : ℝ) * ∑ i : V, ∑ j : V,
        G.W i j * (u i - u j) ^ 2 * (1 - u i * u j) / (u i * u j) := by
  have hv : ∀ i, 0 < (1 - u i) ∧ (1 - u i) < 1 := fun i => ⟨sub_pos.mpr (hu i).2, by linarith [(hu i).1]⟩
  have hlap_flip : ∀ i, G.lap (fun k => 1 - u k) i = -G.lap u i := by
    intro i
    unfold lap
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  have hratio_flip : ∀ i, G.diffRatio (fun k => 1 - u k) i = -G.diffRatio u i := by
    intro i
    unfold diffRatio logVar
    rw [hlap_flip i]
    have hprod : (1 - u i) * (1 - (1 - u i)) = u i * (1 - u i) := by ring
    rw [hprod, neg_div]
  have h0 := G.boundary_instability_zero_identity hv
  have hlhs : ∑ i : V, (1 - u i) * (G.lap (fun k => 1 - u k) i - G.diffRatio (fun k => 1 - u k) i * (1 - u i)) =
      ∑ i : V, (1 - u i) * (G.lap (fun k => 1 - u k) i + G.diffRatio u i * (1 - u i)) := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hratio_flip i]
    ring
  rw [← hlhs, h0]
  congr 1
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  have h1 : (1 - u i - (1 - u j)) ^ 2 = (u i - u j) ^ 2 := by ring
  have h2 : (1 - u i) + (1 - u j) - (1 - u i) * (1 - u j) = 1 - u i * u j := by ring
  have h3 : (1 - (1 - u i)) * (1 - (1 - u j)) = u i * u j := by ring
  rw [h1, h2, h3]

/-- Whenever `u ∈ (0,1)^V` is non-uniform, `(1 - u)^T (L + diag(f(u))) (1 - u) < 0`, certifying
strict instability of the `u = 1` boundary equilibrium. -/
theorem boundary_instability_one_neg {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (hnu : ¬ ∀ i j, u i = u j) :
    ∑ i : V, (1 - u i) * (G.lap (fun k => 1 - u k) i + G.diffRatio u i * (1 - u i)) < 0 := by
  have hv : ∀ i, 0 < (1 - u i) ∧ (1 - u i) < 1 := fun i => ⟨sub_pos.mpr (hu i).2, by linarith [(hu i).1]⟩
  have hnu_v : ¬ ∀ i j, (1 - u i) = (1 - u j) := by
    intro h; exact hnu (fun i j => by linarith [h i j])
  have hneg := G.boundary_instability_zero_neg hv hnu_v
  have hratio_flip : ∀ i, G.diffRatio (fun k => 1 - u k) i = -G.diffRatio u i := by
    intro i
    unfold diffRatio logVar lap
    have : ∑ j : V, G.W i j * (1 - u i - (1 - u j)) = -(∑ j : V, G.W i j * (u i - u j)) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    rw [this]
    have hprod : (1 - u i) * (1 - (1 - u i)) = u i * (1 - u i) := by ring
    rw [hprod, neg_div]
  convert hneg using 1
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [hratio_flip i]
  ring

end ConnectomeGraph
end ConnectomeFKPP
end
