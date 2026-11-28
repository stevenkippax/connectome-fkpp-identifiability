import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Logic.Relation

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP

/-- Logistic variance `p(u)_i = u_i (1 - u_i)`. -/
def logVar {V : Type*} (u : V → ℝ) (i : V) : ℝ := u i * (1 - u i)

lemma logVar_pos {V : Type*} {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1) (i : V) :
    0 < logVar u i :=
  mul_pos (hu i).1 (sub_pos.mpr (hu i).2)

/-- Scalar logit function `logit(u) = log(u / (1 - u))`. -/
def logit (x : ℝ) : ℝ := Real.log (x / (1 - x))

/-- Scalar logistic / sigmoid function `σ(z) = (1 + exp(-z))⁻¹`. -/
def sigmoid (z : ℝ) : ℝ := (1 + Real.exp (-z))⁻¹

lemma sigmoid_pos (z : ℝ) : 0 < sigmoid z := by
  unfold sigmoid
  exact inv_pos.mpr (by linarith [Real.exp_pos (-z)])

lemma sigmoid_lt_one (z : ℝ) : sigmoid z < 1 := by
  unfold sigmoid
  have h1 : 1 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  exact inv_lt_one_of_one_lt₀ h1

lemma sigmoid_mem_Ioo (z : ℝ) : 0 < sigmoid z ∧ sigmoid z < 1 :=
  ⟨sigmoid_pos z, sigmoid_lt_one z⟩

lemma one_sub_sigmoid (z : ℝ) : 1 - sigmoid z = Real.exp (-z) / (1 + Real.exp (-z)) := by
  unfold sigmoid
  have hpos : (1 + Real.exp (-z)) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
  field_simp [hpos]
  ring

lemma sigmoid_logit {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) : sigmoid (logit x) = x := by
  unfold sigmoid logit
  have h1x : 0 < 1 - x := sub_pos.mpr hx1
  have hpos : 0 < x / (1 - x) := div_pos hx0 h1x
  rw [Real.exp_neg, Real.exp_log hpos]
  have hxne : x ≠ 0 := ne_of_gt hx0
  have h1xne : 1 - x ≠ 0 := ne_of_gt h1x
  field_simp [hxne, h1xne]
  ring

lemma logit_sigmoid (z : ℝ) : logit (sigmoid z) = z := by
  unfold logit
  have hpos : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  have h1 : sigmoid z / (1 - sigmoid z) = Real.exp z := by
    rw [one_sub_sigmoid]
    unfold sigmoid
    have hne : 1 + Real.exp (-z) ≠ 0 := ne_of_gt hpos
    have hexp : Real.exp (-z) ≠ 0 := ne_of_gt (Real.exp_pos (-z))
    rw [Real.exp_neg] at *
    field_simp [hne, hexp]
  rw [h1, Real.log_exp]

lemma logit_le_logit_iff {x y : ℝ} (hx : 0 < x ∧ x < 1) (hy : 0 < y ∧ y < 1) :
    logit x ≤ logit y ↔ x ≤ y := by
  unfold logit
  have hx' : 0 < x / (1 - x) := div_pos hx.1 (sub_pos.mpr hx.2)
  have hy' : 0 < y / (1 - y) := div_pos hy.1 (sub_pos.mpr hy.2)
  rw [Real.log_le_log_iff hx' hy']
  have h1x : 0 < 1 - x := sub_pos.mpr hx.2
  have h1y : 0 < 1 - y := sub_pos.mpr hy.2
  rw [div_le_div_iff₀ h1x h1y]
  constructor <;> intro h <;> nlinarith

lemma logit_lt_logit_iff {x y : ℝ} (hx : 0 < x ∧ x < 1) (hy : 0 < y ∧ y < 1) :
    logit x < logit y ↔ x < y := by
  unfold logit
  have hx' : 0 < x / (1 - x) := div_pos hx.1 (sub_pos.mpr hx.2)
  have hy' : 0 < y / (1 - y) := div_pos hy.1 (sub_pos.mpr hy.2)
  rw [Real.log_lt_log_iff hx' hy']
  have h1x : 0 < 1 - x := sub_pos.mpr hx.2
  have h1y : 0 < 1 - y := sub_pos.mpr hy.2
  rw [div_lt_div_iff₀ h1x h1y]
  constructor <;> intro h <;> nlinarith

lemma hasDerivAt_sigmoid (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  have he : HasDerivAt (fun w : ℝ => Real.exp (-w)) (-Real.exp (-z)) z := by
    simpa [mul_neg, mul_one] using (hasDerivAt_neg z).exp
  have h1 : HasDerivAt (fun w : ℝ => 1 + Real.exp (-w)) (-Real.exp (-z)) z :=
    he.const_add (1 : ℝ)
  have hne : 1 + Real.exp (-z) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
  have h2 : HasDerivAt (fun w : ℝ => (1 + Real.exp (-w))⁻¹)
      (-(-Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2) z := h1.inv hne
  have hval : -(-Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2 = sigmoid z * (1 - sigmoid z) := by
    rw [one_sub_sigmoid]
    unfold sigmoid
    field_simp [hne]
  rw [hval] at h2
  exact h2

lemma hasDerivAt_logit {x : ℝ} (hx0 : 0 < x) (hx1 : x < 1) :
    HasDerivAt logit (1 / (x * (1 - x))) x := by
  have h1x : 1 - x ≠ 0 := ne_of_gt (sub_pos.mpr hx1)
  have hxne : x ≠ 0 := ne_of_gt hx0
  have hd : HasDerivAt (fun w : ℝ => 1 - w) (-1) x := by
    simpa using (hasDerivAt_id x).const_sub (1 : ℝ)
  have hq : HasDerivAt (fun w : ℝ => w / (1 - w))
      ((1 * (1 - x) - x * (-1)) / (1 - x) ^ 2) x :=
    (hasDerivAt_id x).div hd h1x
  have hqne : x / (1 - x) ≠ 0 := ne_of_gt (div_pos hx0 (sub_pos.mpr hx1))
  have hlog : HasDerivAt (fun w : ℝ => Real.log (w / (1 - w)))
      (((1 * (1 - x) - x * (-1)) / (1 - x) ^ 2) / (x / (1 - x))) x :=
    hq.log hqne
  have hval : ((1 * (1 - x) - x * (-1)) / (1 - x) ^ 2) / (x / (1 - x)) = 1 / (x * (1 - x)) := by
    field_simp [hxne, h1x]
    ring
  rw [hval] at hlog
  exact hlog

/-- A connected, undirected, non-negatively weighted structural connectome graph on a finite
vertex set `V`. -/
structure ConnectomeGraph (V : Type*) [Fintype V] [DecidableEq V] where
  W : V → V → ℝ
  W_nonneg : ∀ i j, 0 ≤ W i j
  W_symm : ∀ i j, W i j = W j i
  W_diag : ∀ i, W i i = 0
  connected : ∀ i j, Relation.ReflTransGen (fun a b => 0 < W a b) i j

namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-- Weighted degree of node `i`. -/
def deg (i : V) : ℝ := ∑ j : V, G.W i j

lemma deg_nonneg (i : V) : 0 ≤ G.deg i :=
  Finset.sum_nonneg (fun j _ => G.W_nonneg i j)

/-- If the graph has at least two distinct vertices, every vertex has strictly positive degree. -/
lemma deg_pos (hN : ∃ a b : V, a ≠ b) (i : V) : 0 < G.deg i := by
  obtain ⟨a, b, hab⟩ := hN
  have hex : ∃ k : V, k ≠ i := by
    by_cases h : a = i
    · exact ⟨b, by intro hb; exact hab (h.trans hb.symm)⟩
    · exact ⟨a, h⟩
  obtain ⟨k, hki⟩ := hex
  have hpath := G.connected i k
  cases hpath using Relation.ReflTransGen.head_induction_on with
  | refl => exact absurd rfl hki
  | @head x y hxy _ _ =>
    have hmem : y ∈ (Finset.univ : Finset V) := Finset.mem_univ y
    unfold deg
    exact lt_of_lt_of_le hxy (Finset.single_le_sum (fun j _ => G.W_nonneg i j) hmem)

/-- Combinatorial graph Laplacian action `(L u)_i = ∑_j W_{ij} (u_i - u_j)`. -/
def lap (u : V → ℝ) (i : V) : ℝ := ∑ j : V, G.W i j * (u i - u j)

lemma lap_eq_deg_sub (u : V → ℝ) (i : V) :
    G.lap u i = G.deg i * u i - ∑ j : V, G.W i j * u j := by
  unfold lap deg
  rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

lemma lap_const (c : ℝ) (i : V) : G.lap (fun _ => c) i = 0 := by
  simp [lap]

lemma lap_add (u v : V → ℝ) (i : V) : G.lap (fun j => u j + v j) i = G.lap u i + G.lap v i := by
  unfold lap
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun j _ => by ring)

lemma lap_smul (c : ℝ) (u : V → ℝ) (i : V) : G.lap (fun j => c * u j) i = c * G.lap u i := by
  unfold lap
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun j _ => by ring)

lemma sum_lap (u : V → ℝ) : ∑ i : V, G.lap u i = 0 := by
  have hswap : ∑ i : V, ∑ j : V, G.W i j * (u i - u j) =
      ∑ i : V, ∑ j : V, G.W i j * (u j - u i) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    rw [G.W_symm j i]
  have hneg : ∑ i : V, ∑ j : V, G.W i j * (u j - u i) =
      -(∑ i : V, ∑ j : V, G.W i j * (u i - u j)) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  unfold lap
  linarith

/-- Symmetric Laplacian Dirichlet form `∑_i u_i (L u)_i = (1/2) ∑_{i,j} W_{ij} (u_i - u_j)^2`. -/
lemma lap_quad_form (u : V → ℝ) :
    ∑ i : V, u i * G.lap u i = (1 / 2 : ℝ) * ∑ i : V, ∑ j : V, G.W i j * (u i - u j) ^ 2 := by
  have h1 : ∑ i : V, u i * G.lap u i = ∑ i : V, ∑ j : V, G.W i j * u i * (u i - u j) := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold lap
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  have h2 : ∑ i : V, ∑ j : V, G.W i j * u i * (u i - u j) =
      ∑ i : V, ∑ j : V, G.W i j * u j * (u j - u i) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
    rw [G.W_symm j i]
  have h3 : (∑ i : V, ∑ j : V, G.W i j * u i * (u i - u j)) +
      (∑ i : V, ∑ j : V, G.W i j * u j * (u j - u i)) =
      ∑ i : V, ∑ j : V, G.W i j * (u i - u j) ^ 2 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  linarith

/-- On a connected weighted graph, a function constant along every positive-weight edge is
globally constant. -/
lemma eq_of_edge_eq {f : V → ℝ} (h : ∀ i j, 0 < G.W i j → f i = f j) :
    ∀ i j, f i = f j := by
  intro i j
  induction G.connected i j with
  | refl => rfl
  | tail _ hbc ih => exact ih.trans (h _ _ hbc)

/-- Connected graph Laplacian kernel: `L u = 0` iff `u` is spatially uniform. -/
lemma lap_eq_zero_iff_uniform (u : V → ℝ) :
    (∀ i, G.lap u i = 0) ↔ (∀ i j, u i = u j) := by
  constructor
  · intro hL
    have hq : ∑ i : V, u i * G.lap u i = 0 := by
      refine Finset.sum_eq_zero (fun i _ => ?_)
      rw [hL i, mul_zero]
    rw [G.lap_quad_form] at hq
    have hsum : ∑ i : V, ∑ j : V, G.W i j * (u i - u j) ^ 2 = 0 := by linarith
    have hterm : ∀ i j, G.W i j * (u i - u j) ^ 2 = 0 := by
      intro i j
      have hi : ∑ j' : V, G.W i j' * (u i - u j') ^ 2 = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ =>
          Finset.sum_nonneg (fun j' _ => mul_nonneg (G.W_nonneg i' j') (sq_nonneg _)))).mp
          hsum i (Finset.mem_univ i)
      exact (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ =>
        mul_nonneg (G.W_nonneg i j') (sq_nonneg _))).mp hi j (Finset.mem_univ j)
    refine G.eq_of_edge_eq (fun i j hW => ?_)
    have h0 := hterm i j
    have hsq : (u i - u j) ^ 2 = 0 := (mul_eq_zero.mp h0).resolve_left (ne_of_gt hW)
    have hsub : u i - u j = 0 := sq_eq_zero_iff.mp hsq
    linarith
  · intro hu i
    unfold lap
    refine Finset.sum_eq_zero (fun j _ => ?_)
    rw [hu i j, sub_self, mul_zero]

/-- Non-uniform states have at least one positive-weight edge with distinct endpoint values. -/
lemma exists_edge_ne_of_nonuniform {u : V → ℝ} (hnu : ¬ ∀ i j, u i = u j) :
    ∃ i j : V, 0 < G.W i j ∧ u i ≠ u j := by
  by_contra h
  push Not at h
  exact hnu (G.eq_of_edge_eq h)

/-- Diffusive-to-logistic ratio `f_i(u) = (L u)_i / (u_i (1 - u_i))`. -/
def diffRatio (u : V → ℝ) (i : V) : ℝ := G.lap u i / logVar u i

/-- Symmetrized Jacobian matrix `M(u) = P(u) J_f(u) = L - diag(((1 - 2u_i) / (u_i(1-u_i))) (L u)_i)`. -/
def matM (u : V → ℝ) (i j : V) : ℝ :=
  if i = j then
    G.deg i - ((1 - 2 * u i) / logVar u i) * G.lap u i
  else
    -G.W i j

lemma matM_symm (u : V → ℝ) (i j : V) : G.matM u i j = G.matM u j i := by
  unfold matM
  by_cases h : i = j
  · subst h; simp
  · have h' : j ≠ i := Ne.symm h
    simp [h, h', G.W_symm i j]

/-- Matrix-vector product `(M(u) x)_i`. -/
def mulM (u x : V → ℝ) (i : V) : ℝ :=
  G.lap x i - ((1 - 2 * u i) / logVar u i) * G.lap u i * x i

lemma mulM_eq_sum_matM (u x : V → ℝ) (i : V) :
    G.mulM u x i = ∑ j : V, G.matM u i j * x j := by
  unfold mulM matM
  rw [G.lap_eq_deg_sub x i]
  have hsplit : ∑ j : V, (if i = j then G.deg i - ((1 - 2 * u i) / logVar u i) * G.lap u i
      else -G.W i j) * x j =
      (G.deg i - ((1 - 2 * u i) / logVar u i) * G.lap u i) * x i +
      ∑ j ∈ Finset.univ.erase i, (-G.W i j) * x j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    simp only [↓reduceIte]
    congr 1
    refine Finset.sum_congr rfl (fun j hj => ?_)
    have hne : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    simp [hne]
  rw [hsplit]
  have herase : ∑ j ∈ Finset.univ.erase i, (-G.W i j) * x j = -(∑ j : V, G.W i j * x j) := by
    have h1 : ∑ j : V, G.W i j * x j = G.W i i * x i + ∑ j ∈ Finset.univ.erase i, G.W i j * x j :=
      (Finset.add_sum_erase _ _ (Finset.mem_univ i)).symm
    rw [h1, G.W_diag i, zero_mul, zero_add, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [herase]
  ring

/-- Quadratic form `x^T M(u) x`. -/
def quadM (u x : V → ℝ) : ℝ := ∑ i : V, x i * G.mulM u x i

/-- Jacobian action `J_f(u) x = P(u)^{-1} M(u) x`. -/
def mulJf (u x : V → ℝ) (i : V) : ℝ := G.mulM u x i / logVar u i

/-- Network Fisher–KPP ODE right-hand side `F_i(u) = -ρ (L u)_i + α_i u_i (1 - u_i)`. -/
def fkppRHS (ρ : ℝ) (α u : V → ℝ) (i : V) : ℝ :=
  -ρ * G.lap u i + α i * logVar u i

end ConnectomeGraph
end ConnectomeFKPP
end
