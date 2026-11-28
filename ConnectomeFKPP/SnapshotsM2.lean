import ConnectomeFKPP.MMatrix
import Mathlib.Analysis.Calculus.MeanValue

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-- A trajectory `u : ℝ → V → ℝ` is a classical interior solution of the connectome Fisher–KPP ODE
on a time set `I ⊆ ℝ` with diffusivity `ρ` and regional vulnerability `α`. -/
def IsFKPPSolution (ρ : ℝ) (α : V → ℝ) (u : ℝ → V → ℝ) (I : Set ℝ) : Prop :=
  (∀ t ∈ I, ∀ i : V, 0 < u t i ∧ u t i < 1) ∧
  (∀ t ∈ I, ∀ i : V, HasDerivAt (fun s => u s i) (G.fkppRHS ρ α (u t) i) t)

/-- Explicit global uncoupled (`ρ = 0`) logistic solution starting at `u₁` at time `t₁`. -/
def uncoupledTraj (u₁ α' : V → ℝ) (t₁ : ℝ) (t : ℝ) (i : V) : ℝ :=
  sigmoid (logit (u₁ i) + α' i * (t - t₁))

/-- The explicit uncoupled logistic trajectory solves the connectome Fisher–KPP ODE with `ρ = 0`
globally on all of `ℝ`. -/
theorem uncoupledTraj_isFKPPSolution (u₁ α' : V → ℝ) (t₁ : ℝ) :
    G.IsFKPPSolution 0 α' (uncoupledTraj u₁ α' t₁) Set.univ := by
  constructor
  · intro t _ i
    exact sigmoid_mem_Ioo _
  · intro t _ i
    have hlin : HasDerivAt (fun s : ℝ => logit (u₁ i) + α' i * (s - t₁)) (α' i) t := by
      have hsub : HasDerivAt (fun s : ℝ => s - t₁) 1 t := (hasDerivAt_id t).sub_const t₁
      have hmul : HasDerivAt (fun s : ℝ => α' i * (s - t₁)) (α' i * 1) t := hsub.const_mul (α' i)
      simpa [mul_one] using hmul.const_add (logit (u₁ i))
    have hcomp := (hasDerivAt_sigmoid (logit (u₁ i) + α' i * (t - t₁))).comp t hlin
    have hval : sigmoid (logit (u₁ i) + α' i * (t - t₁)) *
        (1 - sigmoid (logit (u₁ i) + α' i * (t - t₁))) * α' i =
        G.fkppRHS 0 α' (uncoupledTraj u₁ α' t₁ t) i := by
      unfold fkppRHS logVar uncoupledTraj
      ring
    rw [hval] at hcomp
    exact hcomp

/-- **Theorem 2a (Universal `m = 2` Non-Identifiability for Unrestricted `α ∈ ℝ^V`).**
For any two interior snapshots `u₁, u₂ ∈ (0,1)^V` at `t₁ < t₂`, the explicit uncoupled (`ρ' = 0`)
model with `α'_i = (logit(u₂_i) - logit(u₁_i)) / (t₂ - t₁)` reproduces `(u₁, u₂)` identically. -/
theorem m2_uncoupled_mimic {u₁ u₂ : V → ℝ}
    (hu₁ : ∀ i, 0 < u₁ i ∧ u₁ i < 1) (hu₂ : ∀ i, 0 < u₂ i ∧ u₂ i < 1)
    {t₁ t₂ : ℝ} (ht : t₁ < t₂) :
    let α' : V → ℝ := fun i => (logit (u₂ i) - logit (u₁ i)) / (t₂ - t₁)
    G.IsFKPPSolution 0 α' (uncoupledTraj u₁ α' t₁) Set.univ ∧
      (∀ i, uncoupledTraj u₁ α' t₁ t₁ i = u₁ i) ∧
      (∀ i, uncoupledTraj u₁ α' t₁ t₂ i = u₂ i) := by
  intro α'
  refine ⟨G.uncoupledTraj_isFKPPSolution u₁ α' t₁, ?_, ?_⟩
  · intro i
    unfold uncoupledTraj
    simp [sigmoid_logit (hu₁ i).1 (hu₁ i).2]
  · intro i
    unfold uncoupledTraj
    have hdt : t₂ - t₁ ≠ 0 := ne_of_gt (sub_pos.mpr ht)
    have harg : logit (u₁ i) + α' i * (t₂ - t₁) = logit (u₂ i) := by
      dsimp only [α']
      rw [div_mul_cancel₀ _ hdt]
      ring
    rw [harg]
    exact sigmoid_logit (hu₂ i).1 (hu₂ i).2

/-- **Theorem 2b, Part 1 (`m = 2` Non-Negative Uncoupled Mimicry iff Monotone Snapshots).**
Under the biological non-negativity constraint `α' ≥ 0`, an uncoupled (`ρ' = 0`) trajectory matches
`(u₁, u₂)` at `t₁ < t₂` if and only if `u₁ i ≤ u₂ i` for every region `i`. -/
theorem m2_nonneg_mimic_iff {u₁ u₂ : V → ℝ}
    (hu₁ : ∀ i, 0 < u₁ i ∧ u₁ i < 1) (hu₂ : ∀ i, 0 < u₂ i ∧ u₂ i < 1)
    {t₁ t₂ : ℝ} (ht : t₁ < t₂) :
    (∃ α' : V → ℝ, (∀ i, 0 ≤ α' i) ∧
      ∃ v : ℝ → V → ℝ, G.IsFKPPSolution 0 α' v (Set.Icc t₁ t₂) ∧
        (∀ i, v t₁ i = u₁ i) ∧ (∀ i, v t₂ i = u₂ i)) ↔
    (∀ i, u₁ i ≤ u₂ i) := by
  constructor
  · rintro ⟨α', hα', v, hv, hv1, hv2⟩ i
    have hmono : MonotoneOn (fun s => v s i) (Set.Icc t₁ t₂) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc t₁ t₂) ?_ ?_ ?_
      · intro s hs
        exact (hv.2 s hs i).continuousAt.continuousWithinAt
      · intro s hs
        exact (hv.2 s (interior_subset hs) i).differentiableAt.differentiableWithinAt
      · intro s hs
        have hmem : s ∈ Set.Icc t₁ t₂ := interior_subset hs
        rw [(hv.2 s hmem i).deriv]
        unfold fkppRHS
        have hp : 0 < logVar (v s) i := logVar_pos (hv.1 s hmem) i
        nlinarith [hα' i]
    have hle := hmono (Set.left_mem_Icc.mpr (le_of_lt ht)) (Set.right_mem_Icc.mpr (le_of_lt ht)) (le_of_lt ht)
    dsimp only at hle
    rwa [hv1 i, hv2 i] at hle
  · intro hle
    let α' : V → ℝ := fun i => (logit (u₂ i) - logit (u₁ i)) / (t₂ - t₁)
    refine ⟨α', ?_, uncoupledTraj u₁ α' t₁, ?_, ?_, ?_⟩
    · intro i
      dsimp only [α']
      have hlog : logit (u₁ i) ≤ logit (u₂ i) := (logit_le_logit_iff (hu₁ i) (hu₂ i)).mpr (hle i)
      exact div_nonneg (sub_nonneg.mpr hlog) (le_of_lt (sub_pos.mpr ht))
    · have hglob := G.uncoupledTraj_isFKPPSolution u₁ α' t₁
      exact ⟨fun t _ => hglob.1 t trivial, fun t _ => hglob.2 t trivial⟩
    · exact (G.m2_uncoupled_mimic hu₁ hu₂ ht).2.1
    · exact (G.m2_uncoupled_mimic hu₁ hu₂ ht).2.2

/-- **Grönwall-type exponential decay bound for non-negative `α ≥ 0`.**
Along any connectome Fisher–KPP solution on `[t₁, t₂]` with `ρ ≥ 0` and `α ≥ 0`, every region
satisfies `u_i(t₂) ≥ exp(-ρ d_i (t₂ - t₁)) u_i(t₁)`. -/
theorem m2_nonneg_exp_lower_bound {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ : ℝ}
    (hρ : 0 ≤ ρ) (hα : ∀ i, 0 ≤ α i) (ht : t₁ ≤ t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂)) (i : V) :
    Real.exp (-ρ * G.deg i * (t₂ - t₁)) * u t₁ i ≤ u t₂ i := by
  let c : ℝ := ρ * G.deg i
  let g : ℝ → ℝ := fun s => Real.exp (c * s) * u s i
  have hderiv : ∀ s ∈ Set.Icc t₁ t₂,
      HasDerivAt g (Real.exp (c * s) * (c * u s i + G.fkppRHS ρ α (u s) i)) s := by
    intro s hs
    have hexp : HasDerivAt (fun t => Real.exp (c * t)) (Real.exp (c * s) * c) s := by
      have hlin : HasDerivAt (fun t => c * t) c s := by
        simpa [mul_one] using (hasDerivAt_id s).const_mul c
      simpa using hlin.exp
    have hprod := hexp.mul (hsol.2 s hs i)
    convert hprod using 1
    ring
  have hderiv_nn : ∀ s ∈ Set.Icc t₁ t₂, 0 ≤ Real.exp (c * s) * (c * u s i + G.fkppRHS ρ α (u s) i) := by
    intro s hs
    apply mul_nonneg (le_of_lt (Real.exp_pos _))
    have hrewrite : c * u s i + G.fkppRHS ρ α (u s) i =
        ρ * (∑ j : V, G.W i j * u s j) + α i * logVar (u s) i := by
      dsimp only [c]
      unfold fkppRHS
      rw [G.lap_eq_deg_sub (u s) i]
      ring
    rw [hrewrite]
    apply add_nonneg
    · refine mul_nonneg hρ (Finset.sum_nonneg (fun j _ => ?_))
      exact mul_nonneg (G.W_nonneg i j) (le_of_lt (hsol.1 s hs j).1)
    · exact mul_nonneg (hα i) (le_of_lt (logVar_pos (hsol.1 s hs) i))
  have hmono : MonotoneOn g (Set.Icc t₁ t₂) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc t₁ t₂) ?_ ?_ ?_
    · intro s hs; exact (hderiv s hs).continuousAt.continuousWithinAt
    · intro s hs; exact (hderiv s (interior_subset hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      have hmem : s ∈ Set.Icc t₁ t₂ := interior_subset hs
      rw [(hderiv s hmem).deriv]
      exact hderiv_nn s hmem
  have hgle : g t₁ ≤ g t₂ :=
    hmono (Set.left_mem_Icc.mpr ht) (Set.right_mem_Icc.mpr ht) ht
  have hexp_pos : 0 < Real.exp (-(c * t₂)) := Real.exp_pos _
  have hmul := mul_le_mul_of_nonneg_left hgle (le_of_lt hexp_pos)
  dsimp only [g] at hmul
  have hlhs : Real.exp (-(c * t₂)) * (Real.exp (c * t₁) * u t₁ i) =
      Real.exp (-ρ * G.deg i * (t₂ - t₁)) * u t₁ i := by
    rw [← mul_assoc, ← Real.exp_add]
    congr 2
    dsimp only [c]
    ring
  have hrhs : Real.exp (-(c * t₂)) * (Real.exp (c * t₂) * u t₂ i) = u t₂ i := by
    rw [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul]
  rwa [hlhs, hrhs] at hmul

/-- **Theorem 2b, Part 2 (Closed-Form Nodal Degree Lower Bound on `ρ` Under Seed Efflux).**
Whenever a region `i` exhibits a strict decrease `u_i(t₂) < u_i(t₁)` between two scans under
non-negative `α ≥ 0` on a graph with `d_i > 0`, transport diffusivity `ρ` is strictly positive and
explicitly bounded below by `log(u_i(t₁) / u_i(t₂)) / (d_i (t₂ - t₁))`. -/
theorem m2_nonneg_rho_degree_lower_bound {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ : ℝ}
    (hρ : 0 ≤ ρ) (hα : ∀ i, 0 ≤ α i) (ht : t₁ < t₂)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₂))
    {i : V} (hdeg : 0 < G.deg i) (hdrop : u t₂ i < u t₁ i) :
    0 < Real.log (u t₁ i / u t₂ i) / (G.deg i * (t₂ - t₁)) ∧
    Real.log (u t₁ i / u t₂ i) / (G.deg i * (t₂ - t₁)) ≤ ρ := by
  have hu1 : 0 < u t₁ i := (hsol.1 t₁ (Set.left_mem_Icc.mpr (le_of_lt ht)) i).1
  have hu2 : 0 < u t₂ i := (hsol.1 t₂ (Set.right_mem_Icc.mpr (le_of_lt ht)) i).1
  have hdt : 0 < t₂ - t₁ := sub_pos.mpr ht
  have hden : 0 < G.deg i * (t₂ - t₁) := mul_pos hdeg hdt
  have hratio : 1 < u t₁ i / u t₂ i := (one_lt_div hu2).mpr hdrop
  have hlog_pos : 0 < Real.log (u t₁ i / u t₂ i) := Real.log_pos hratio
  constructor
  · exact div_pos hlog_pos hden
  · have hexp := G.m2_nonneg_exp_lower_bound hρ hα (le_of_lt ht) hsol i
    have h1 : Real.exp (-ρ * G.deg i * (t₂ - t₁)) ≤ u t₂ i / u t₁ i :=
      (le_div_iff₀ hu1).mpr hexp
    have hlog_le : -ρ * G.deg i * (t₂ - t₁) ≤ Real.log (u t₂ i / u t₁ i) := by
      have := Real.log_le_log (Real.exp_pos _) h1
      rwa [Real.log_exp] at this
    have hlog_inv : Real.log (u t₂ i / u t₁ i) = -Real.log (u t₁ i / u t₂ i) := by
      rw [← Real.log_inv, inv_div]
    rw [hlog_inv] at hlog_le
    rw [div_le_iff₀ hden]
    linarith

end ConnectomeGraph
end ConnectomeFKPP
end
