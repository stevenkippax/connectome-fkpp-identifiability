import ConnectomeFKPP.SnapshotsM2
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

/-- Along any connectome Fisher–KPP solution, the logit coordinate satisfies
`d/dt logit(u_i(t)) = α_i - ρ f_i(u(t))`. -/
theorem hasDerivAt_logit_fkpp {ρ : ℝ} {α : V → ℝ} {u : ℝ → V → ℝ} {I : Set ℝ}
    (hsol : G.IsFKPPSolution ρ α u I) {t : ℝ} (ht : t ∈ I) (i : V) :
    HasDerivAt (fun s => logit (u s i)) (α i - ρ * G.diffRatio (u t) i) t := by
  have hu := hsol.1 t ht i
  have hcomp := (hasDerivAt_logit hu.1 hu.2).comp t (hsol.2 t ht i)
  have hval : 1 / (u t i * (1 - u t i)) * G.fkppRHS ρ α (u t) i =
      α i - ρ * G.diffRatio (u t) i := by
    have hp : u t i * (1 - u t i) ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) i)
    unfold fkppRHS diffRatio logVar
    set p : ℝ := u t i * (1 - u t i)
    field_simp [hp]
    ring
  rw [hval] at hcomp
  exact hcomp

/-- Exact time derivative of the diffusive-to-logistic ratio along any differentiable curve:
`d/dt f_i(u(t)) = (J_f(u(t)) u'(t))_i = (M(u(t)) u'(t))_i / (u_i(t)(1 - u_i(t)))`. -/
theorem hasDerivAt_diffRatio {u : ℝ → V → ℝ} {udot : V → ℝ} {t : ℝ}
    (hu : ∀ j, 0 < u t j ∧ u t j < 1)
    (hdu : ∀ j, HasDerivAt (fun s => u s j) (udot j) t) (i : V) :
    HasDerivAt (fun s => G.diffRatio (u s) i) (G.mulJf (u t) udot i) t := by
  have hlap : HasDerivAt (fun s => G.lap (u s) i) (G.lap udot i) t := by
    unfold lap
    have hterm : ∀ j ∈ (Finset.univ : Finset V),
        HasDerivAt (fun s => G.W i j * (u s i - u s j)) (G.W i j * (udot i - udot j)) t := by
      intro j _
      exact ((hdu i).sub (hdu j)).const_mul (G.W i j)
    simpa using HasDerivAt.fun_sum hterm
  have hlogVar : HasDerivAt (fun s => logVar (u s) i) ((1 - 2 * u t i) * udot i) t := by
    unfold logVar
    have h1sub : HasDerivAt (fun s => 1 - u s i) (-udot i) t := by
      simpa using (hdu i).const_sub (1 : ℝ)
    have hprod := (hdu i).mul h1sub
    convert hprod using 1
    ring
  have hp : logVar (u t) i ≠ 0 := ne_of_gt (logVar_pos hu i)
  have hdiv := hlap.div hlogVar hp
  have hval : (G.lap udot i * logVar (u t) i - G.lap (u t) i * ((1 - 2 * u t i) * udot i)) /
      logVar (u t) i ^ 2 = G.mulJf (u t) udot i := by
    unfold mulJf mulM
    field_simp [hp]
  rw [hval] at hdiv
  exact hdiv

/-- **Theorem 3b (Exact Weighted Logit-Curvature Negativity Law).**
Along any state `u ∈ (0,1)^V` with velocity `udot`, logit velocity `zdot_i = udot_i / p_i`, and
logit acceleration `zddot_i = -ρ (J_f(u) udot)_i`:
`∑_i [u_i(1-u_i)]^2 zdot_i zddot_i = -ρ udot^T M(u) udot ≤ 0`,
with strict inequality `< 0` whenever `ρ > 0`, `u` is non-uniform, and `udot ≠ 0`. -/
theorem weighted_logit_curvature_law {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (ρ : ℝ) (udot : V → ℝ) :
    let zdot : V → ℝ := fun i => udot i / logVar u i
    let zddot : V → ℝ := fun i => -ρ * G.mulJf u udot i
    (∑ i : V, (logVar u i) ^ 2 * zdot i * zddot i) = -ρ * G.quadM u udot := by
  intro zdot zddot
  unfold quadM
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  have hp : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  dsimp only [zdot, zddot]
  unfold mulJf
  field_simp [hp]

theorem weighted_logit_curvature_neg {u : V → ℝ} (hu : ∀ i, 0 < u i ∧ u i < 1)
    (hnu : ¬ ∀ i j, u i = u j) {ρ : ℝ} (hρ : 0 < ρ) {udot : V → ℝ} (hud : ∃ i, udot i ≠ 0) :
    let zdot : V → ℝ := fun i => udot i / logVar u i
    let zddot : V → ℝ := fun i => -ρ * G.mulJf u udot i
    (∑ i : V, (logVar u i) ^ 2 * zdot i * zddot i) < 0 := by
  intro zdot zddot
  have heq := G.weighted_logit_curvature_law hu ρ udot
  dsimp only at heq
  change (∑ i : V, (logVar u i) ^ 2 * (udot i / logVar u i) * (-ρ * G.mulJf u udot i)) < 0
  rw [heq]
  have hpos := G.quadM_pos_of_nonuniform hu hnu hud
  nlinarith

/-- **Theorem 3a (Global Continuous-Time Parameter Identifiability).**
If two parameter pairs `(ρ₁, α₁)` and `(ρ₂, α₂)` generate the same interior connectome Fisher–KPP
trajectory `u(t)` on a neighborhood of `t₀`, and `M(u(t₀)) u'(t₀) ≠ 0`, then `ρ₁ = ρ₂` and `α₁ = α₂`. -/
theorem continuous_time_identifiability {ρ₁ ρ₂ : ℝ} {α₁ α₂ : V → ℝ} {u : ℝ → V → ℝ}
    {I : Set ℝ} {t₀ : ℝ} (ht₀ : t₀ ∈ interior I)
    (hsol₁ : G.IsFKPPSolution ρ₁ α₁ u I) (hsol₂ : G.IsFKPPSolution ρ₂ α₂ u I)
    (hnondeg : ∃ i : V, G.mulM (u t₀) (G.fkppRHS ρ₁ α₁ (u t₀)) i ≠ 0) :
    ρ₁ = ρ₂ ∧ α₁ = α₂ := by
  have ht₀I : t₀ ∈ I := interior_subset ht₀
  have hrel : ∀ t ∈ I, ∀ i : V, (ρ₁ - ρ₂) * G.diffRatio (u t) i = α₁ i - α₂ i := by
    intro t ht i
    have hd1 := G.hasDerivAt_logit_fkpp hsol₁ ht i
    have hd2 := G.hasDerivAt_logit_fkpp hsol₂ ht i
    have heq := hd1.unique hd2
    linarith
  obtain ⟨i₀, hi₀⟩ := hnondeg
  have hconst_ev : (fun s => (ρ₁ - ρ₂) * G.diffRatio (u s) i₀) =ᶠ[nhds t₀]
      (fun _ => α₁ i₀ - α₂ i₀) := by
    have hnhds : I ∈ nhds t₀ := mem_interior_iff_mem_nhds.mp ht₀
    filter_upwards [hnhds] with s hs
    exact hrel s hs i₀
  have hd_zero : HasDerivAt (fun s => (ρ₁ - ρ₂) * G.diffRatio (u s) i₀) 0 t₀ :=
    (hasDerivAt_const t₀ (α₁ i₀ - α₂ i₀)).congr_of_eventuallyEq hconst_ev
  have hd_actual : HasDerivAt (fun s => (ρ₁ - ρ₂) * G.diffRatio (u s) i₀)
      ((ρ₁ - ρ₂) * G.mulJf (u t₀) (G.fkppRHS ρ₁ α₁ (u t₀)) i₀) t₀ :=
    (G.hasDerivAt_diffRatio (hsol₁.1 t₀ ht₀I) (hsol₁.2 t₀ ht₀I) i₀).const_mul (ρ₁ - ρ₂)
  have hprod0 : (ρ₁ - ρ₂) * G.mulJf (u t₀) (G.fkppRHS ρ₁ α₁ (u t₀)) i₀ = 0 :=
    hd_actual.unique hd_zero
  have hJf_ne : G.mulJf (u t₀) (G.fkppRHS ρ₁ α₁ (u t₀)) i₀ ≠ 0 := by
    unfold mulJf
    exact div_ne_zero hi₀ (ne_of_gt (logVar_pos (hsol₁.1 t₀ ht₀I) i₀))
  have hρeq : ρ₁ = ρ₂ := sub_eq_zero.mp ((mul_eq_zero.mp hprod0).resolve_right hJf_ne)
  refine ⟨hρeq, ?_⟩
  funext i
  have h := hrel t₀ ht₀I i
  rw [hρeq, sub_self, zero_mul] at h
  linarith

/-- Leading-order Taylor sensitivity operator for `m = 3` **known** scan intervals
(`t₂ = t₁ + h`, `t₃ = t₁ + τ h`), after exact divided-difference normalization:
- Block 1 (`O(h)`): `dα - dρ f(u₀)`
- Block 2 (`O(h^2)`): `dρ (-J_f(u₀) udot₀ + ρ J_f(u₀) P(u₀) f(u₀)) - ρ J_f(u₀) P(u₀) dα`. -/
def taylorMapKnown (ρ : ℝ) (u₀ udot₀ : V → ℝ) (p : ℝ × (V → ℝ)) : (V → ℝ) × (V → ℝ) :=
  let dρ := p.1
  let dα := p.2
  ( fun i => dα i - dρ * G.diffRatio u₀ i,
    fun i => dρ * (-G.mulJf u₀ udot₀ i + ρ * G.mulJf u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i)
              - ρ * G.mulJf u₀ (fun j => logVar u₀ j * dα j) i )

/-- Exact linearity helper for `mulM` in its vector argument. -/
lemma mulM_sub (u x y : V → ℝ) (i : V) :
    G.mulM u (fun j => x j - y j) i = G.mulM u x i - G.mulM u y i := by
  unfold mulM lap
  have h1 : ∑ j : V, G.W i j * (x i - y i - (x j - y j)) =
      (∑ j : V, G.W i j * (x i - x j)) - ∑ j : V, G.W i j * (y i - y j) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [h1]
  ring

lemma mulM_smul (u : V → ℝ) (c : ℝ) (x : V → ℝ) (i : V) :
    G.mulM u (fun j => c * x j) i = c * G.mulM u x i := by
  unfold mulM
  rw [G.lap_smul]
  ring

/-- **Exact `ρ`-Cancellation Lemma for `taylorMapKnown`.**
For EVERY `ρ ∈ ℝ` (including `ρ = 0`!), the `ρ`-terms in Block 2 cancel identically on the
kernel of Block 1. -/
theorem taylorMapKnown_eq_zero_iff (ρ : ℝ) {u₀ : V → ℝ} (hu₀ : ∀ i, 0 < u₀ i ∧ u₀ i < 1)
    (udot₀ : V → ℝ) (dρ : ℝ) (dα : V → ℝ) :
    G.taylorMapKnown ρ u₀ udot₀ (dρ, dα) = (0, 0) ↔
      (∀ i, dα i = dρ * G.diffRatio u₀ i) ∧ (∀ i, dρ * G.mulM u₀ udot₀ i = 0) := by
  constructor
  · intro h
    have h1 : ∀ i, dα i - dρ * G.diffRatio u₀ i = 0 := fun i => congr_fun (congr_arg Prod.fst h) i
    have h2 : ∀ i, dρ * (-G.mulJf u₀ udot₀ i + ρ * G.mulJf u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i)
        - ρ * G.mulJf u₀ (fun j => logVar u₀ j * dα j) i = 0 :=
      fun i => congr_fun (congr_arg Prod.snd h) i
    have hdα : ∀ i, dα i = dρ * G.diffRatio u₀ i := fun i => sub_eq_zero.mp (h1 i)
    refine ⟨hdα, fun i => ?_⟩
    have hsub : (fun j => logVar u₀ j * dα j) = (fun j => dρ * (logVar u₀ j * G.diffRatio u₀ j)) := by
      funext j; rw [hdα j]; ring
    have h2i := h2 i
    rw [hsub] at h2i
    unfold mulJf at h2i
    rw [G.mulM_smul] at h2i
    have hcancel : dρ * (-(G.mulM u₀ udot₀ i / logVar u₀ i) +
        ρ * (G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i)) -
        ρ * (dρ * G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i) =
        -(dρ * G.mulM u₀ udot₀ i) / logVar u₀ i := by ring
    rw [hcancel] at h2i
    have hp : logVar u₀ i ≠ 0 := ne_of_gt (logVar_pos hu₀ i)
    have hnum := (div_eq_zero_iff.mp h2i).resolve_right hp
    linarith
  · rintro ⟨hdα, hM⟩
    apply Prod.ext
    · funext i; simp [taylorMapKnown, hdα i]
    · funext i
      dsimp only [taylorMapKnown]
      have hsub : (fun j => logVar u₀ j * dα j) = (fun j => dρ * (logVar u₀ j * G.diffRatio u₀ j)) := by
        funext j; rw [hdα j]; ring
      rw [hsub]
      unfold mulJf
      rw [G.mulM_smul]
      have hcancel : dρ * (-(G.mulM u₀ udot₀ i / logVar u₀ i) +
          ρ * (G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i)) -
          ρ * (dρ * G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i) =
          -(dρ * G.mulM u₀ udot₀ i) / logVar u₀ i := by ring
      rw [hcancel, hM i]
      simp

/-- **Theorem 4 (Sharp Necessary & Sufficient Local Identifiability at `m = 3` Known Intervals).**
The `m = 3` known-interval sensitivity operator has full column rank `N + 1` (trivial kernel)
**if and only if** `M(u₀) udot₀ ≠ 0`. -/
theorem m3_known_time_full_rank_iff (ρ : ℝ) {u₀ : V → ℝ} (hu₀ : ∀ i, 0 < u₀ i ∧ u₀ i < 1)
    (udot₀ : V → ℝ) :
    (∀ dρ dα, G.taylorMapKnown ρ u₀ udot₀ (dρ, dα) = (0, 0) → dρ = 0 ∧ dα = 0) ↔
      (∃ i : V, G.mulM u₀ udot₀ i ≠ 0) := by
  constructor
  · intro hinj
    by_contra hzero
    push Not at hzero
    have hker : G.taylorMapKnown ρ u₀ udot₀ (1, G.diffRatio u₀) = (0, 0) := by
      rw [G.taylorMapKnown_eq_zero_iff ρ hu₀ udot₀]
      exact ⟨fun i => by simp, fun i => by simp [hzero i]⟩
    have h1 := (hinj 1 (G.diffRatio u₀) hker).1
    norm_num at h1
  · rintro ⟨i₀, hi₀⟩ dρ dα hker
    rw [G.taylorMapKnown_eq_zero_iff ρ hu₀ udot₀] at hker
    have hdρ : dρ = 0 := (mul_eq_zero.mp (hker.2 i₀)).resolve_right hi₀
    refine ⟨hdρ, ?_⟩
    funext i
    rw [hker.1 i, hdρ, zero_mul]
    rfl

/-- **Exact Geometric Characterization of `M(u₀) F(u₀) ≠ 0`.**
For `udot₀ = F(u₀) = -ρ L u₀ + diag(α) u₀(1-u₀)`, we have `M(u₀) udot₀ ≠ 0` if and only if
the trajectory is neither stationary (`udot₀ ≠ 0`) nor permanently spatially uniform
(`¬ (u₀ uniform ∧ α uniform)`). -/
theorem mulM_fkppRHS_ne_zero_iff (ρ : ℝ) (α : V → ℝ) {u₀ : V → ℝ}
    (hu₀ : ∀ i, 0 < u₀ i ∧ u₀ i < 1) :
    (∃ i : V, G.mulM u₀ (G.fkppRHS ρ α u₀) i ≠ 0) ↔
      (∃ i : V, G.fkppRHS ρ α u₀ i ≠ 0) ∧ ¬((∀ i j, u₀ i = u₀ j) ∧ (∀ i j, α i = α j)) := by
  by_cases hunif : ∀ i j, u₀ i = u₀ j
  · have hlap0 : ∀ i, G.lap u₀ i = 0 := (G.lap_eq_zero_iff_uniform u₀).mpr hunif
    have hfkpp : ∀ i, G.fkppRHS ρ α u₀ i = α i * logVar u₀ i := fun i => by
      unfold fkppRHS; rw [hlap0 i]; ring
    have hp_const : ∀ i j, logVar u₀ i = logVar u₀ j := fun i j => by
      unfold logVar; rw [hunif i j]
    have hM_iff : (∃ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i ≠ 0) ↔ ¬ ∀ i j, α i = α j := by
      rw [show (∃ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i ≠ 0) ↔ ¬ ∀ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i = 0 by
        push Not; rfl]
      rw [G.mulM_eq_zero_iff_of_uniform hunif]
      constructor <;> intro h h'
      · apply h
        intro i j
        rw [hfkpp i, hfkpp j, h' i j, hp_const i j]
      · apply h
        intro i j
        have heq := h' i j
        rw [hfkpp i, hfkpp j, hp_const i j] at heq
        exact mul_right_cancel₀ (ne_of_gt (logVar_pos hu₀ j)) heq
    rw [hM_iff]
    constructor
    · intro hna
      refine ⟨?_, fun ⟨_, ha⟩ => hna ha⟩
      by_contra hz
      push Not at hz
      apply hna
      intro i j
      have hi : α i = 0 := (mul_eq_zero.mp (by rw [← hfkpp i]; exact hz i)).resolve_right (ne_of_gt (logVar_pos hu₀ i))
      have hj : α j = 0 := (mul_eq_zero.mp (by rw [← hfkpp j]; exact hz j)).resolve_right (ne_of_gt (logVar_pos hu₀ j))
      rw [hi, hj]
    · rintro ⟨_, hnot⟩ ha
      exact hnot ⟨hunif, ha⟩
  · have hM_iff : (∃ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i ≠ 0) ↔ ∃ i, G.fkppRHS ρ α u₀ i ≠ 0 := by
      rw [show (∃ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i ≠ 0) ↔ ¬ ∀ i, G.mulM u₀ (G.fkppRHS ρ α u₀) i = 0 by
        push Not; rfl]
      rw [G.mulM_eq_zero_iff_of_nonuniform hu₀ hunif]
      push Not; rfl
    rw [hM_iff]
    constructor
    · intro h; exact ⟨h, fun ⟨hu, _⟩ => hunif hu⟩
    · rintro ⟨h, _⟩; exact h

/-- **Corollary 4.1 (Uniform Seed + Heterogeneous Vulnerability IS Identifiable at `m = 3`).** -/
theorem m3_uniform_seed_heterogeneous_alpha_identifiable (ρ : ℝ) (α : V → ℝ) {u₀ : V → ℝ}
    (hu₀ : ∀ i, 0 < u₀ i ∧ u₀ i < 1) (hunif : ∀ i j, u₀ i = u₀ j) :
    (∀ dρ dα, G.taylorMapKnown ρ u₀ (G.fkppRHS ρ α u₀) (dρ, dα) = (0, 0) → dρ = 0 ∧ dα = 0) ↔
      (¬ ∀ i j, α i = α j) := by
  rw [G.m3_known_time_full_rank_iff ρ hu₀, G.mulM_fkppRHS_ne_zero_iff ρ α hu₀]
  constructor
  · rintro ⟨_, hnot⟩ ha; exact hnot ⟨hunif, ha⟩
  · intro hna
    refine ⟨?_, fun ⟨_, ha⟩ => hna ha⟩
    by_contra hz
    push Not at hz
    apply hna
    intro i j
    have hL : ∀ k, G.lap u₀ k = 0 := (G.lap_eq_zero_iff_uniform u₀).mpr hunif
    have hfk : ∀ k, G.fkppRHS ρ α u₀ k = α k * logVar u₀ k := fun k => by unfold fkppRHS; rw [hL k]; ring
    have hi : α i = 0 := (mul_eq_zero.mp (by rw [← hfk i]; exact hz i)).resolve_right (ne_of_gt (logVar_pos hu₀ i))
    have hj : α j = 0 := (mul_eq_zero.mp (by rw [← hfk j]; exact hz j)).resolve_right (ne_of_gt (logVar_pos hu₀ j))
    rw [hi, hj]

/-- **Corollary 4.2a (No Non-Constant Laplacian Eigenvector Is Algebraically Degenerate).**
If `u₀ = c·1 + ε·v` where `L v = λ v` with `λ ≠ 0`, `ε ≠ 0`, `v ≠ 0`, and the trajectory is
non-stationary (`F(u₀) ≠ 0`), then the `m = 3` known-interval sensitivity operator has full rank `N + 1`. -/
theorem m3_laplacian_eigenvector_no_degeneracy (ρ : ℝ) (α : V → ℝ) {c ε lam : ℝ} {v : V → ℝ}
    (hε : ε ≠ 0) (hlam : lam ≠ 0) (hv_ne : ∃ i, v i ≠ 0)
    (heig : ∀ i, G.lap v i = lam * v i)
    (hu₀ : ∀ i, 0 < c + ε * v i ∧ c + ε * v i < 1)
    (hnonstat : ∃ i, G.fkppRHS ρ α (fun j => c + ε * v j) i ≠ 0) :
    ∀ dρ dα, G.taylorMapKnown ρ (fun j => c + ε * v j) (G.fkppRHS ρ α (fun j => c + ε * v j))
      (dρ, dα) = (0, 0) → dρ = 0 ∧ dα = 0 := by
  rw [G.m3_known_time_full_rank_iff ρ hu₀, G.mulM_fkppRHS_ne_zero_iff ρ α hu₀]
  refine ⟨hnonstat, ?_⟩
  rintro ⟨hunif, _⟩
  have hv_unif : ∀ i j, v i = v j := fun i j => by
    have h := hunif i j
    have hmul : ε * v i = ε * v j := by linarith
    exact mul_left_cancel₀ hε hmul
  have hLv0 : ∀ i, G.lap v i = 0 := (G.lap_eq_zero_iff_uniform v).mpr hv_unif
  obtain ⟨i₀, hi₀⟩ := hv_ne
  have h0 : lam * v i₀ = 0 := (heig i₀).symm.trans (hLv0 i₀)
  exact hi₀ ((mul_eq_zero.mp h0).resolve_left hlam)

/-- **Corollary 4.2b (Exact `O(ε)` and `O(ε²)` Spectral Conditioning Expansion).**
For a Laplacian-eigenvector perturbation `u₀ = c·1 + ε·v` (`L v = λ v`) with homogeneous `α ≡ ā`,
the exact leading terms of `M(u₀) F(u₀)` satisfy:
1. Exact algebraic identity for `u₀(1 - u₀) · (M(u₀) F(u₀))_i` isolating the `-ρ λ² ε v_i`
   first-order term (where `ā (1 - 2c) λ ε v_i` cancels identically!) and the exact `O(ε²)` term;
2. The `ρ = 0` `O(ε²)` vector `2 λ v_i² - (L(v²))_i` sums to `2 λ ∑_i v_i² > 0`. -/
theorem laplacian_eigenvector_exact_cancellation (ρ abar c ε lam : ℝ) {v : V → ℝ}
    (heig : ∀ i, G.lap v i = lam * v i)
    (hc : c * (1 - c) ≠ 0)
    (hu₀ : ∀ i, (c + ε * v i) * (1 - (c + ε * v i)) ≠ 0) (i : V) :
    let u₀ : V → ℝ := fun j => c + ε * v j
    let udot₀ : V → ℝ := G.fkppRHS ρ (fun _ => abar) u₀
    G.mulM u₀ udot₀ i =
      ε * (-ρ * lam ^ 2 * v i) +
      ε ^ 2 * (abar * (2 * lam * (v i) ^ 2 - G.lap (fun j => (v j) ^ 2) i) +
        ((1 - 2 * c) / (c * (1 - c))) * ρ * lam ^ 2 * (v i) ^ 2) -
      ε ^ 3 * (ρ * lam ^ 2 * (v i) ^ 3 * (2 * c ^ 2 + 2 * c * ε * v i - 2 * c - ε * v i + 1) /
        (c * (1 - c) * ((c + ε * v i) * (1 - (c + ε * v i))))) := by
  intro u₀ udot₀
  have hLu₀ : ∀ j, G.lap u₀ j = ε * lam * v j := by
    intro j
    dsimp only [u₀]
    rw [G.lap_add, G.lap_const, zero_add, G.lap_smul, heig j]
    ring
  have hudot_eq : ∀ j, udot₀ j =
      abar * c * (1 - c) + ε * (abar * (1 - 2 * c) - ρ * lam) * v j +
      (-ε ^ 2 * abar) * (v j) ^ 2 := by
    intro j
    dsimp only [udot₀, fkppRHS, logVar]
    rw [hLu₀ j]
    dsimp only [u₀]
    ring
  have hLudot : G.lap udot₀ i =
      ε * (abar * (1 - 2 * c) - ρ * lam) * lam * v i -
      ε ^ 2 * abar * G.lap (fun j => (v j) ^ 2) i := by
    have hfun : udot₀ = fun j =>
        (abar * c * (1 - c) + ε * (abar * (1 - 2 * c) - ρ * lam) * v j) +
        (-ε ^ 2 * abar) * (v j) ^ 2 := by
      funext j; exact hudot_eq j
    rw [hfun, G.lap_add, G.lap_add, G.lap_const, zero_add, G.lap_smul, G.lap_smul, heig i]
    ring
  unfold mulM
  rw [hLudot, hLu₀ i, hudot_eq i]
  dsimp only [logVar, u₀]
  have hpi : (c + ε * v i) * (1 - (c + ε * v i)) ≠ 0 := hu₀ i
  set pc : ℝ := c * (1 - c) with hpc_def
  set pu : ℝ := (c + ε * v i) * (1 - (c + ε * v i)) with hpu_def
  have hpc : pc ≠ 0 := hc
  have hpu : pu ≠ 0 := hpi
  field_simp [hpc, hpu]
  rw [hpc_def, hpu_def]
  ring

theorem laplacian_eigenvector_second_order_sum (lam : ℝ) (v : V → ℝ) :
    ∑ i : V, (2 * lam * (v i) ^ 2 - G.lap (fun j => (v j) ^ 2) i) =
      2 * lam * ∑ i : V, (v i) ^ 2 := by
  rw [Finset.sum_sub_distrib, G.sum_lap, sub_zero, ← Finset.mul_sum]

/-- Leading-order Taylor sensitivity operator for `m = 3` **unknown** scan interval ratio
`τ = (t₃ - t₁) / (t₂ - t₁)` (fixing global scale `t₂ - t₁ = 1`): appends the scaled `τ`-column
`(0, P(u₀)^{-1} udot₀)`. -/
def taylorMapUnknown (ρ : ℝ) (u₀ udot₀ : V → ℝ) (q : ℝ × (V → ℝ) × ℝ) : (V → ℝ) × (V → ℝ) :=
  let dρ := q.1
  let dα := q.2.1
  let dτ := q.2.2
  let k := G.taylorMapKnown ρ u₀ udot₀ (dρ, dα)
  (k.1, fun i => k.2 i + dτ * (udot₀ i / logVar u₀ i))

/-- **Theorem 5 (Sharp Necessary & Sufficient Local Identifiability at `m = 3` Unknown Intervals).**
The `m = 3` unknown-interval sensitivity operator has full column rank `N + 2` (trivial kernel)
**if and only if** `M(u₀) udot₀` and `udot₀` are linearly independent (equivalently, `udot₀ ≠ 0`
and `udot₀` is NOT an eigenvector of `M(u₀)`). -/
theorem m3_unknown_tau_full_rank_iff (ρ : ℝ) {u₀ : V → ℝ} (hu₀ : ∀ i, 0 < u₀ i ∧ u₀ i < 1)
    (udot₀ : V → ℝ) :
    (∀ dρ dα dτ, G.taylorMapUnknown ρ u₀ udot₀ (dρ, dα, dτ) = (0, 0) →
      dρ = 0 ∧ dα = 0 ∧ dτ = 0) ↔
    (∀ a b : ℝ, (∀ i : V, a * G.mulM u₀ udot₀ i + b * udot₀ i = 0) → a = 0 ∧ b = 0) := by
  have hker_iff : ∀ dρ dα dτ,
      G.taylorMapUnknown ρ u₀ udot₀ (dρ, dα, dτ) = (0, 0) ↔
      (∀ i, dα i = dρ * G.diffRatio u₀ i) ∧
      (∀ i, (-dρ) * G.mulM u₀ udot₀ i + dτ * udot₀ i = 0) := by
    intro dρ dα dτ
    constructor
    · intro h
      have h1 : ∀ i, dα i - dρ * G.diffRatio u₀ i = 0 :=
        fun i => congr_fun (congr_arg Prod.fst h) i
      have hdα : ∀ i, dα i = dρ * G.diffRatio u₀ i := fun i => sub_eq_zero.mp (h1 i)
      refine ⟨hdα, fun i => ?_⟩
      have h2i : (G.taylorMapUnknown ρ u₀ udot₀ (dρ, dα, dτ)).2 i = 0 :=
        congr_fun (congr_arg Prod.snd h) i
      dsimp only [taylorMapUnknown, taylorMapKnown] at h2i
      have hsub : (fun j => logVar u₀ j * dα j) = (fun j => dρ * (logVar u₀ j * G.diffRatio u₀ j)) := by
        funext j; rw [hdα j]; ring
      rw [hsub] at h2i
      unfold mulJf at h2i
      rw [G.mulM_smul] at h2i
      have hp : logVar u₀ i ≠ 0 := ne_of_gt (logVar_pos hu₀ i)
      have hcancel : dρ * (-(G.mulM u₀ udot₀ i / logVar u₀ i) +
          ρ * (G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i)) -
          ρ * (dρ * G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i) +
          dτ * (udot₀ i / logVar u₀ i) =
          ((-dρ) * G.mulM u₀ udot₀ i + dτ * udot₀ i) / logVar u₀ i := by ring
      rw [hcancel] at h2i
      exact (div_eq_zero_iff.mp h2i).resolve_right hp
    · rintro ⟨hdα, hlin⟩
      apply Prod.ext
      · funext i; simp [taylorMapUnknown, taylorMapKnown, hdα i]
      · funext i
        dsimp only [taylorMapUnknown, taylorMapKnown]
        have hsub : (fun j => logVar u₀ j * dα j) = (fun j => dρ * (logVar u₀ j * G.diffRatio u₀ j)) := by
          funext j; rw [hdα j]; ring
        rw [hsub]
        unfold mulJf
        rw [G.mulM_smul]
        have hcancel : dρ * (-(G.mulM u₀ udot₀ i / logVar u₀ i) +
            ρ * (G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i)) -
            ρ * (dρ * G.mulM u₀ (fun j => logVar u₀ j * G.diffRatio u₀ j) i / logVar u₀ i) +
            dτ * (udot₀ i / logVar u₀ i) =
            ((-dρ) * G.mulM u₀ udot₀ i + dτ * udot₀ i) / logVar u₀ i := by ring
        rw [hcancel, hlin i, zero_div]
        rfl
  constructor
  · intro hinj a b hab
    have hker : G.taylorMapUnknown ρ u₀ udot₀ (-a, fun i => (-a) * G.diffRatio u₀ i, b) = (0, 0) := by
      rw [hker_iff]
      exact ⟨fun _ => rfl, fun i => by simpa [neg_neg] using hab i⟩
    have hres := hinj (-a) (fun i => (-a) * G.diffRatio u₀ i) b hker
    exact ⟨by linarith [hres.1], hres.2.2⟩
  · intro hli dρ dα dτ hker
    rw [hker_iff] at hker
    have hab := hli (-dρ) dτ hker.2
    have hdρ : dρ = 0 := by linarith [hab.1]
    refine ⟨hdρ, ?_, hab.2⟩
    funext i
    rw [hker.1 i, hdρ, zero_mul]
    rfl

/-- **Corollary 4.3 (Exact Integral Uncoupling Criterion at `m = 3` Known Intervals).**
For any connectome Fisher–KPP solution with `ρ ≠ 0` on `[t₁, t₃]` (`t₁ < t₂ < t₃`) with continuous
`t ↦ f_i(u(t))`, the discrete average logit slopes on `[t₁, t₂]` and `[t₂, t₃]` coincide (i.e., an
uncoupled `ρ' = 0` model matches at `t₁, t₂, t₃`) **if and only if** the interval averages of
`f_i(u(t))` coincide on `[t₁, t₂]` and `[t₂, t₃]`. -/
theorem m3_known_uncoupling_integral_iff {ρ : ℝ} (hρ : ρ ≠ 0) {α : V → ℝ} {u : ℝ → V → ℝ}
    {t₁ t₂ t₃ : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃)) (i : V)
    (hcont : ContinuousOn (fun t => G.diffRatio (u t) i) (Set.Icc t₁ t₃)) :
    (logit (u t₂ i) - logit (u t₁ i)) / (t₂ - t₁) =
      (logit (u t₃ i) - logit (u t₂ i)) / (t₃ - t₂) ↔
    (∫ t in t₁..t₂, G.diffRatio (u t) i) / (t₂ - t₁) =
      (∫ t in t₂..t₃, G.diffRatio (u t) i) / (t₃ - t₂) := by
  have hsub12 : Set.uIcc t₁ t₂ ⊆ Set.Icc t₁ t₃ := by
    rw [Set.uIcc_of_le (le_of_lt ht12)]
    exact Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsub23 : Set.uIcc t₂ t₃ ⊆ Set.Icc t₁ t₃ := by
    rw [Set.uIcc_of_le (le_of_lt ht23)]
    exact Set.Icc_subset_Icc_left (le_of_lt ht12)
  have hint_sub : ∀ {a b : ℝ}, a ≤ b → Set.uIcc a b ⊆ Set.Icc t₁ t₃ →
      logit (u b i) - logit (u a i) =
        α i * (b - a) - ρ * ∫ t in a..b, G.diffRatio (u t) i := by
    intro a b hab hsub
    have hint_f : IntervalIntegrable (fun t => G.diffRatio (u t) i) MeasureTheory.volume a b :=
      (hcont.mono hsub).intervalIntegrable
    have hint_rhs : IntervalIntegrable (fun t => α i - ρ * G.diffRatio (u t) i) MeasureTheory.volume a b :=
      intervalIntegrable_const.sub (hint_f.const_mul ρ)
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f := fun s => logit (u s i)) (f' := fun s => α i - ρ * G.diffRatio (u s) i)
      (fun s hs => G.hasDerivAt_logit_fkpp hsol (hsub hs) i) hint_rhs
    rw [intervalIntegral.integral_sub intervalIntegrable_const (hint_f.const_mul ρ),
      intervalIntegral.integral_const, smul_eq_mul, intervalIntegral.integral_const_mul] at hftc
    linarith
  have h12 := hint_sub (le_of_lt ht12) hsub12
  have h23 := hint_sub (le_of_lt ht23) hsub23
  have hd12 : t₂ - t₁ ≠ 0 := ne_of_gt (sub_pos.mpr ht12)
  have hd23 : t₃ - t₂ ≠ 0 := ne_of_gt (sub_pos.mpr ht23)
  rw [h12, h23]
  have hsimp12 : (α i * (t₂ - t₁) - ρ * ∫ t in t₁..t₂, G.diffRatio (u t) i) / (t₂ - t₁) =
      α i - ρ * ((∫ t in t₁..t₂, G.diffRatio (u t) i) / (t₂ - t₁)) := by
    field_simp [hd12]
  have hsimp23 : (α i * (t₃ - t₂) - ρ * ∫ t in t₂..t₃, G.diffRatio (u t) i) / (t₃ - t₂) =
      α i - ρ * ((∫ t in t₂..t₃, G.diffRatio (u t) i) / (t₃ - t₂)) := by
    field_simp [hd23]
  rw [hsimp12, hsimp23]
  constructor
  · intro h
    have hmul : ρ * ((∫ t in t₁..t₂, G.diffRatio (u t) i) / (t₂ - t₁)) =
        ρ * ((∫ t in t₂..t₃, G.diffRatio (u t) i) / (t₃ - t₂)) := by linarith
    exact mul_left_cancel₀ hρ hmul
  · intro h; rw [h]

end ConnectomeGraph
end ConnectomeFKPP
end
