import ConnectomeFKPP.ContinuousAndM3

open scoped BigOperators
open Finset

noncomputable section

namespace ConnectomeFKPP
namespace ConnectomeGraph

variable {V : Type*} [Fintype V] [DecidableEq V] (G : ConnectomeGraph V)

lemma sigmoid_le_sigmoid_iff {a b : ℝ} : sigmoid a ≤ sigmoid b ↔ a ≤ b := by
  have h := logit_le_logit_iff (sigmoid_mem_Ioo a) (sigmoid_mem_Ioo b)
  rw [logit_sigmoid, logit_sigmoid] at h
  exact h.symm

lemma sigmoid_injective {a b : ℝ} (h : sigmoid a = sigmoid b) : a = b := by
  have := congr_arg logit h
  rwa [logit_sigmoid, logit_sigmoid] at this

lemma continuousOn_finset_sum_univ {α : Type*} [Fintype α] [DecidableEq α] {s : Set ℝ} {f : α → ℝ → ℝ}
    (hf : ∀ a : α, ContinuousOn (f a) s) :
    ContinuousOn (fun t => ∑ a : α, f a t) s := by
  have hfin : ∀ S : Finset α, ContinuousOn (fun t => ∑ a ∈ S, f a t) s := by
    intro S
    induction S using Finset.induction_on with
    | empty => simpa using continuousOn_const
    | insert a t ha ih =>
      have heq : (fun x => ∑ b ∈ insert a t, f b x) = fun x => f a x + ∑ b ∈ t, f b x := by
        funext x; exact Finset.sum_insert ha
      rw [heq]
      exact (hf a).add ih
  exact hfin Finset.univ

/-!
## 1. Exact Logit-Velocity Drift Derivative Identity

Along ANY differentiable curve `u(t) ∈ (0, 1)^V` with logit velocity `zdot_j = u'_j / (u_j(1 - u_j))`,
the time derivative of the diffusive-to-logistic ratio `f_i(u) = (L u)_i / (u_i(1 - u_i))` satisfies:
  `d/dt f_i(u(t)) = (1 / p_i(u)) * ∑_j W_{ij} [ zdot_i (u_i - u_j)^2 + (zdot_i - zdot_j) p_j(u) ]`.
This exact identity drives BOTH:
- Global Lipschitz bounds for `f_i` in logit coordinates on any compact interior box `[δ, 1 - δ]^V`, and
- Global strict monotonicity of `f_{i*}(u^(0)(t))` at an extremal vertex `i*` on EVERY connected graph!
-/

lemma mulM_logit_vel {u : V → ℝ} (hu : ∀ j, 0 < u j ∧ u j < 1) (zdot : V → ℝ) (i : V) :
    G.mulM u (fun j => zdot j * logVar u j) i =
      ∑ j : V, G.W i j * (zdot i * (u i - u j) ^ 2 + (zdot i - zdot j) * logVar u j) := by
  have hpi : logVar u i ≠ 0 := ne_of_gt (logVar_pos hu i)
  unfold mulM lap
  have hcancel :
      (1 - 2 * u i) / logVar u i * (∑ j : V, G.W i j * (u i - u j)) * (zdot i * logVar u i) =
      ∑ j : V, G.W i j * ((1 - 2 * u i) * zdot i * (u i - u j)) := by
    have h1 : (1 - 2 * u i) / logVar u i * (∑ j : V, G.W i j * (u i - u j)) * (zdot i * logVar u i) =
        ((1 - 2 * u i) * zdot i) * ∑ j : V, G.W i j * (u i - u j) := by
      field_simp [hpi]
    rw [h1, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  rw [hcancel, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  unfold logVar
  ring

theorem hasDerivAt_diffRatio_logit_vel {u : ℝ → V → ℝ} {zdot : V → ℝ} {t : ℝ}
    (hu : ∀ j, 0 < u t j ∧ u t j < 1)
    (hdu : ∀ j, HasDerivAt (fun s => u s j) (zdot j * logVar (u t) j) t) (i : V) :
    HasDerivAt (fun s => G.diffRatio (u s) i)
      ((∑ j : V, G.W i j * (zdot i * (u t i - u t j) ^ 2 + (zdot i - zdot j) * logVar (u t) j))
        / logVar (u t) i) t := by
  have hd := G.hasDerivAt_diffRatio hu hdu i
  unfold mulJf at hd
  rw [G.mulM_logit_vel hu zdot i] at hd
  exact hd

/-!
## 2. Connected Graph Extremal-Boundary Edge Lemmas
-/

/-- On a connected weighted graph, any non-constant function `a : V → ℝ` has a global maximizer `i*`
adjacent by a positive-weight edge to a strictly smaller neighbor `j₀` (`a j₀ < a i*`). -/
lemma exists_edge_max_gt [Nonempty V] {a : V → ℝ} (hnc : ¬ ∀ i j, a i = a j) :
    ∃ i₀ j₀ : V, (∀ k, a k ≤ a i₀) ∧ 0 < G.W i₀ j₀ ∧ a j₀ < a i₀ := by
  obtain ⟨i_max, _, hi_max⟩ := Finset.exists_max_image Finset.univ a Finset.univ_nonempty
  set M := a i_max
  have hmax : ∀ k, a k ≤ M := fun k => hi_max k (Finset.mem_univ k)
  -- There exists some vertex `v_lt` with `a v_lt < M`
  have hex_lt : ∃ v : V, a v < M := by
    by_contra h
    push Not at h
    apply hnc
    intro i j
    have hi : a i = M := le_antisymm (hmax i) (h i)
    have hj : a j = M := le_antisymm (hmax j) (h j)
    rw [hi, hj]
  obtain ⟨v_lt, hv_lt⟩ := hex_lt
  -- Walk along a connected path from `i_max` (where `a = M`) to `v_lt` (where `a < M`)
  have hwalk : ∀ x y : V, Relation.ReflTransGen (fun p q => 0 < G.W p q) x y →
      a x = M → a y < M → ∃ i₀ j₀ : V, a i₀ = M ∧ 0 < G.W i₀ j₀ ∧ a j₀ < M := by
    intro x y hpath
    induction hpath with
    | refl => intro hx hy; linarith
    | @tail b c _ hbc ih =>
      intro hx hc
      by_cases hb : a b = M
      · exact ⟨b, c, hb, hbc, hc⟩
      · exact ih hx (lt_of_le_of_ne (hmax b) hb)
  obtain ⟨i₀, j₀, hi₀M, hW, hj₀⟩ := hwalk i_max v_lt (G.connected i_max v_lt) rfl hv_lt
  exact ⟨i₀, j₀, fun k => hi₀M.symm ▸ hmax k, hW, hi₀M.symm ▸ hj₀⟩

/-- Symmetric version for a global minimizer `i*` adjacent to a strictly larger neighbor `j₀`. -/
lemma exists_edge_min_lt [Nonempty V] {a : V → ℝ} (hnc : ¬ ∀ i j, a i = a j) :
    ∃ i₀ j₀ : V, (∀ k, a i₀ ≤ a k) ∧ 0 < G.W i₀ j₀ ∧ a i₀ < a j₀ := by
  have hnc_neg : ¬ ∀ i j, (-a i) = (-a j) := fun h => hnc (fun i j => by linarith [h i j])
  obtain ⟨i₀, j₀, hmax, hW, hlt⟩ := G.exists_edge_max_gt (a := fun k => -a k) hnc_neg
  exact ⟨i₀, j₀, fun k => by linarith [hmax k], hW, by linarith⟩

/-!
## 3. Uniform Bound and Exact Global Logit-Lipschitz Bound on `[δ, 1 - δ]^V`
-/

lemma logVar_ge_of_box {δ x : ℝ} (hlo : δ ≤ x) (hhi : x ≤ 1 - δ) :
    δ * (1 - δ) ≤ x * (1 - x) := by
  have : x * (1 - x) - δ * (1 - δ) = (x - δ) * (1 - δ - x) := by ring
  nlinarith

lemma logVar_le_quarter (x : ℝ) : x * (1 - x) ≤ 1 / 4 := by
  have : 1 / 4 - x * (1 - x) = (x - 1 / 2) ^ 2 := by ring
  nlinarith [sq_nonneg (x - 1 / 2)]

/-- Uniform bound on `|f_i(u)|` inside the compact interior box `[δ, 1 - δ]^V`. -/
lemma diffRatio_abs_le_of_box {δ : ℝ} (hδ0 : 0 < δ) (hδ1 : δ ≤ 1 / 2) {u : V → ℝ}
    (hbox : ∀ j, δ ≤ u j ∧ u j ≤ 1 - δ) (i : V) :
    |G.diffRatio u i| ≤ G.deg i / (δ * (1 - δ)) := by
  have hδp : 0 < δ * (1 - δ) := mul_pos hδ0 (by linarith)
  have hp_ge : δ * (1 - δ) ≤ logVar u i := logVar_ge_of_box (hbox i).1 (hbox i).2
  have hp_pos : 0 < logVar u i := lt_of_lt_of_le hδp hp_ge
  unfold diffRatio
  rw [abs_div, abs_of_pos hp_pos]
  have hlap_le : |G.lap u i| ≤ G.deg i := by
    unfold lap deg
    calc |∑ j : V, G.W i j * (u i - u j)|
        ≤ ∑ j : V, |G.W i j * (u i - u j)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j : V, G.W i j := by
          refine Finset.sum_le_sum (fun j _ => ?_)
          rw [abs_mul, abs_of_nonneg (G.W_nonneg i j)]
          have hdiff : |u i - u j| ≤ 1 := by
            rw [abs_le]
            constructor <;> linarith [(hbox i).1, (hbox i).2, (hbox j).1, (hbox j).2]
          nlinarith [G.W_nonneg i j]
  calc |G.lap u i| / logVar u i
      ≤ G.deg i / logVar u i := div_le_div_of_nonneg_right hlap_le (le_of_lt hp_pos)
    _ ≤ G.deg i / (δ * (1 - δ)) := by
        exact div_le_div_of_nonneg_left (G.deg_nonneg i) hδp hp_ge

/-- Exact global Lipschitz bound for `f_i` in logit coordinates on `[δ, 1 - δ]^V`:
if `∀ k, |logit (u k) - logit (v k)| ≤ B` (`B ≥ 0`), then
`|f_i(u) - f_i(v)| ≤ (3 * d_i / (2 * δ * (1 - δ))) * B`. -/
theorem diffRatio_sub_abs_le_of_box {δ B : ℝ} (hδ0 : 0 < δ) (hδ1 : δ ≤ 1 / 2) (hB : 0 ≤ B)
    {u v : V → ℝ}
    (hu_box : ∀ j, δ ≤ u j ∧ u j ≤ 1 - δ) (hv_box : ∀ j, δ ≤ v j ∧ v j ≤ 1 - δ)
    (hdist : ∀ k, |logit (u k) - logit (v k)| ≤ B) (i : V) :
    |G.diffRatio u i - G.diffRatio v i| ≤ (3 * G.deg i / (2 * δ * (1 - δ))) * B := by
  have hδp : 0 < δ * (1 - δ) := mul_pos hδ0 (by linarith)
  have hu_mem : ∀ j, 0 < u j ∧ u j < 1 := fun j => ⟨lt_of_lt_of_le hδ0 (hu_box j).1,
    lt_of_le_of_lt (hu_box j).2 (by linarith)⟩
  have hv_mem : ∀ j, 0 < v j ∧ v j < 1 := fun j => ⟨lt_of_lt_of_le hδ0 (hv_box j).1,
    lt_of_le_of_lt (hv_box j).2 (by linarith)⟩
  -- Straight-line interpolation in logit space: `γ θ k = sigmoid ((1 - θ) * logit (v k) + θ * logit (u k))`
  let zdot : V → ℝ := fun k => logit (u k) - logit (v k)
  let γ : ℝ → V → ℝ := fun θ k => sigmoid (logit (v k) + θ * zdot k)
  have hγ0 : γ 0 = v := by
    funext k; simp [γ, sigmoid_logit (hv_mem k).1 (hv_mem k).2]
  have hγ1 : γ 1 = u := by
    funext k; dsimp only [γ, zdot]
    have : logit (v k) + 1 * (logit (u k) - logit (v k)) = logit (u k) := by ring
    rw [this, sigmoid_logit (hu_mem k).1 (hu_mem k).2]
  -- For `θ ∈ [0, 1]`, `γ θ k ∈ [δ, 1 - δ]` by monotonicity of `sigmoid`
  have hγ_box : ∀ θ ∈ Set.Icc (0 : ℝ) 1, ∀ k, δ ≤ γ θ k ∧ γ θ k ≤ 1 - δ := by
    intro θ hθ k
    have hz_ge : min (logit (v k)) (logit (u k)) ≤ logit (v k) + θ * zdot k := by
      dsimp only [zdot]
      rcases le_total (logit (v k)) (logit (u k)) with hle | hle
      · rw [min_eq_left hle]; nlinarith [hθ.1]
      · rw [min_eq_right hle]; nlinarith [hθ.2]
    have hz_le : logit (v k) + θ * zdot k ≤ max (logit (v k)) (logit (u k)) := by
      dsimp only [zdot]
      rcases le_total (logit (v k)) (logit (u k)) with hle | hle
      · rw [max_eq_right hle]; nlinarith [hθ.2]
      · rw [max_eq_left hle]; nlinarith [hθ.1]
    have hsig_mono : ∀ a b, a ≤ b → sigmoid a ≤ sigmoid b := fun a b hab =>
      sigmoid_le_sigmoid_iff.mpr hab
    constructor
    · calc δ ≤ min (v k) (u k) := le_min (hv_box k).1 (hu_box k).1
        _ = sigmoid (min (logit (v k)) (logit (u k))) := by
            rcases le_total (v k) (u k) with hle | hle
            · have hzl : logit (v k) ≤ logit (u k) :=
                (logit_le_logit_iff (hv_mem k) (hu_mem k)).mpr hle
              rw [min_eq_left hle, min_eq_left hzl, sigmoid_logit (hv_mem k).1 (hv_mem k).2]
            · have hzl : logit (u k) ≤ logit (v k) :=
                (logit_le_logit_iff (hu_mem k) (hv_mem k)).mpr hle
              rw [min_eq_right hle, min_eq_right hzl, sigmoid_logit (hu_mem k).1 (hu_mem k).2]
        _ ≤ γ θ k := hsig_mono _ _ hz_ge
    · calc γ θ k ≤ sigmoid (max (logit (v k)) (logit (u k))) := hsig_mono _ _ hz_le
        _ = max (v k) (u k) := by
            rcases le_total (v k) (u k) with hle | hle
            · have hzl : logit (v k) ≤ logit (u k) :=
                (logit_le_logit_iff (hv_mem k) (hu_mem k)).mpr hle
              rw [max_eq_right hle, max_eq_right hzl, sigmoid_logit (hu_mem k).1 (hu_mem k).2]
            · have hzl : logit (u k) ≤ logit (v k) :=
                (logit_le_logit_iff (hu_mem k) (hv_mem k)).mpr hle
              rw [max_eq_left hle, max_eq_left hzl, sigmoid_logit (hv_mem k).1 (hv_mem k).2]
        _ ≤ 1 - δ := max_le (hv_box k).2 (hu_box k).2
  -- Derivative of `θ ↦ diffRatio (γ θ) i`
  let φ : ℝ → ℝ := fun θ => G.diffRatio (γ θ) i
  let φ' : ℝ → ℝ := fun θ =>
    (∑ j : V, G.W i j * (zdot i * (γ θ i - γ θ j) ^ 2 + (zdot i - zdot j) * logVar (γ θ) j))
      / logVar (γ θ) i
  have hφ_deriv : ∀ θ : ℝ, HasDerivAt φ (φ' θ) θ := by
    intro θ
    have hγ_mem : ∀ k, 0 < γ θ k ∧ γ θ k < 1 := fun k => sigmoid_mem_Ioo _
    have hγ_d : ∀ k, HasDerivAt (fun s => γ s k) (zdot k * logVar (γ θ) k) θ := by
      intro k
      have hlin : HasDerivAt (fun s => logit (v k) + s * zdot k) (zdot k) θ := by
        simpa using ((hasDerivAt_id θ).mul_const (zdot k)).const_add (logit (v k))
      have hcomp := (hasDerivAt_sigmoid (logit (v k) + θ * zdot k)).comp θ hlin
      have hfun : (sigmoid ∘ fun s => logit (v k) + s * zdot k) = fun s => γ s k := rfl
      have hval : sigmoid (logit (v k) + θ * zdot k) * (1 - sigmoid (logit (v k) + θ * zdot k)) * zdot k =
          zdot k * logVar (γ θ) k := by
        unfold logVar γ; ring
      rw [hfun, hval] at hcomp
      exact hcomp
    exact G.hasDerivAt_diffRatio_logit_vel hγ_mem hγ_d i
  -- Apply Lagrange MVT on `[0, 1]`
  have hcont : ContinuousOn φ (Set.Icc 0 1) := fun θ _ => (hφ_deriv θ).continuousAt.continuousWithinAt
  obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope φ φ' (by norm_num : (0 : ℝ) < 1) hcont
    (fun θ _ => hφ_deriv θ)
  have hdiff_eq : G.diffRatio u i - G.diffRatio v i = φ' c := by
    dsimp only [φ] at hslope
    rw [hγ1, hγ0, sub_zero, div_one] at hslope
    exact hslope.symm
  rw [hdiff_eq]
  have hc_box := hγ_box c (Set.Ioo_subset_Icc_self hc)
  have hpc_ge : δ * (1 - δ) ≤ logVar (γ c) i := logVar_ge_of_box (hc_box i).1 (hc_box i).2
  have hpc_pos : 0 < logVar (γ c) i := lt_of_lt_of_le hδp hpc_ge
  dsimp only [φ']
  rw [abs_div, abs_of_pos hpc_pos]
  -- Bound the numerator by `(3 / 2) * G.deg i * B`
  have hnum_le : |∑ j : V, G.W i j * (zdot i * (γ c i - γ c j) ^ 2 + (zdot i - zdot j) * logVar (γ c) j)|
      ≤ (3 / 2 : ℝ) * G.deg i * B := by
    calc |∑ j : V, G.W i j * (zdot i * (γ c i - γ c j) ^ 2 + (zdot i - zdot j) * logVar (γ c) j)|
        ≤ ∑ j : V, |G.W i j * (zdot i * (γ c i - γ c j) ^ 2 + (zdot i - zdot j) * logVar (γ c) j)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j : V, G.W i j * ((3 / 2 : ℝ) * B) := by
          refine Finset.sum_le_sum (fun j _ => ?_)
          rw [abs_mul, abs_of_nonneg (G.W_nonneg i j)]
          refine mul_le_mul_of_nonneg_left ?_ (G.W_nonneg i j)
          have hzi : |zdot i| ≤ B := hdist i
          have hzj : |zdot j| ≤ B := hdist j
          have hsq : (γ c i - γ c j) ^ 2 ≤ 1 := by
            have hab : |γ c i - γ c j| ≤ 1 := by
              rw [abs_le]
              constructor <;> linarith [(hc_box i).1, (hc_box i).2, (hc_box j).1, (hc_box j).2]
            nlinarith [sq_abs (γ c i - γ c j), abs_nonneg (γ c i - γ c j)]
          have hpj_pos : 0 ≤ logVar (γ c) j := le_of_lt (logVar_pos (fun k => sigmoid_mem_Ioo _) j)
          have hpj_le : logVar (γ c) j ≤ 1 / 4 := logVar_le_quarter (γ c j)
          calc |zdot i * (γ c i - γ c j) ^ 2 + (zdot i - zdot j) * logVar (γ c) j|
              ≤ |zdot i * (γ c i - γ c j) ^ 2| + |(zdot i - zdot j) * logVar (γ c) j| := abs_add_le _ _
            _ = |zdot i| * (γ c i - γ c j) ^ 2 + |zdot i - zdot j| * logVar (γ c) j := by
                rw [abs_mul, abs_of_nonneg (sq_nonneg (γ c i - γ c j)), abs_mul, abs_of_nonneg hpj_pos]
            _ ≤ B * 1 + (2 * B) * (1 / 4) := by
                have hsub : |zdot i - zdot j| ≤ 2 * B := by
                  calc |zdot i - zdot j| ≤ |zdot i| + |zdot j| := abs_sub _ _
                    _ ≤ B + B := add_le_add hzi hzj
                    _ = 2 * B := by ring
                have t1 : |zdot i| * (γ c i - γ c j) ^ 2 ≤ B * 1 := by
                  nlinarith [abs_nonneg (zdot i), sq_nonneg (γ c i - γ c j)]
                have t2 : |zdot i - zdot j| * logVar (γ c) j ≤ (2 * B) * (1 / 4) := by
                  nlinarith [abs_nonneg (zdot i - zdot j)]
                linarith
            _ = (3 / 2 : ℝ) * B := by ring
      _ = (3 / 2 : ℝ) * G.deg i * B := by
          unfold deg; rw [← Finset.sum_mul]; ring
  have hnum_nn : 0 ≤ (3 / 2 : ℝ) * G.deg i * B := mul_nonneg (mul_nonneg (by norm_num) (G.deg_nonneg i)) hB
  calc |∑ j : V, G.W i j * (zdot i * (γ c i - γ c j) ^ 2 + (zdot i - zdot j) * logVar (γ c) j)| / logVar (γ c) i
      ≤ ((3 / 2 : ℝ) * G.deg i * B) / logVar (γ c) i := div_le_div_of_nonneg_right hnum_le (le_of_lt hpc_pos)
    _ ≤ ((3 / 2 : ℝ) * G.deg i * B) / (δ * (1 - δ)) := div_le_div_of_nonneg_left hnum_nn hδp hpc_ge
    _ = (3 * G.deg i / (2 * δ * (1 - δ))) * B := by
        have hδne : δ ≠ 0 := ne_of_gt hδ0
        have h1δne : 1 - δ ≠ 0 := ne_of_gt (by linarith)
        field_simp [hδne, h1δne]

/-!
## 4. Global Monotonicity Helper: Strict Separation of Interval Averages
-/

lemma interval_avg_ne_of_strictMono {f : ℝ → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hcont : ContinuousOn f (Set.Icc t₁ t₃))
    (hmono : StrictMonoOn f (Set.Icc t₁ t₃) ∨ StrictAntiOn f (Set.Icc t₁ t₃)) :
    (∫ s in t₂..t₃, f s) / (t₃ - t₂) ≠ (∫ s in t₁..t₂, f s) / (t₂ - t₁) := by
  have ht1_mem : t₁ ∈ Set.Icc t₁ t₃ := ⟨le_rfl, le_of_lt (ht12.trans ht23)⟩
  have ht2_mem : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have ht3_mem : t₃ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt (ht12.trans ht23), le_rfl⟩
  have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsub23 : Set.Icc t₂ t₃ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt ht12)
  rcases hmono with hinc | hdec
  · have hint12 : (∫ s in t₁..t₂, f s) < ∫ _ in t₁..t₂, f t₂ := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht12 (hcont.mono hsub12) continuousOn_const ?_ ⟨t₁, ⟨le_rfl, le_of_lt ht12⟩, hinc ht1_mem ht2_mem ht12⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₁ t₂ := Set.Ioc_subset_Icc_self hs
      rcases eq_or_lt_of_le hs.2 with rfl | hlt
      · exact le_rfl
      · exact le_of_lt (hinc (hsub12 hsIcc) ht2_mem hlt)
    have hint23 : (∫ _ in t₂..t₃, f t₂) < ∫ s in t₂..t₃, f s := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht23 continuousOn_const (hcont.mono hsub23) ?_ ⟨t₃, ⟨le_of_lt ht23, le_rfl⟩, hinc ht2_mem ht3_mem ht23⟩
      intro s hs
      exact le_of_lt (hinc ht2_mem (hsub23 (Set.Ioc_subset_Icc_self hs)) hs.1)
    rw [intervalIntegral.integral_const, smul_eq_mul] at hint12 hint23
    have hlt1 : (∫ s in t₁..t₂, f s) / (t₂ - t₁) < f t₂ := (div_lt_iff₀ (sub_pos.mpr ht12)).mpr (by linarith)
    have hlt2 : f t₂ < (∫ s in t₂..t₃, f s) / (t₃ - t₂) := (lt_div_iff₀ (sub_pos.mpr ht23)).mpr (by linarith)
    linarith
  · have hint12 : (∫ _ in t₁..t₂, f t₂) < ∫ s in t₁..t₂, f s := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht12 continuousOn_const (hcont.mono hsub12) ?_ ⟨t₁, ⟨le_rfl, le_of_lt ht12⟩, hdec ht1_mem ht2_mem ht12⟩
      intro s hs
      have hsIcc : s ∈ Set.Icc t₁ t₂ := Set.Ioc_subset_Icc_self hs
      rcases eq_or_lt_of_le hs.2 with rfl | hlt
      · exact le_rfl
      · exact le_of_lt (hdec (hsub12 hsIcc) ht2_mem hlt)
    have hint23 : (∫ s in t₂..t₃, f s) < ∫ _ in t₂..t₃, f t₂ := by
      refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        ht23 (hcont.mono hsub23) continuousOn_const ?_ ⟨t₃, ⟨le_of_lt ht23, le_rfl⟩, hdec ht2_mem ht3_mem ht23⟩
      intro s hs
      exact le_of_lt (hdec ht2_mem (hsub23 (Set.Ioc_subset_Icc_self hs)) hs.1)
    rw [intervalIntegral.integral_const, smul_eq_mul] at hint12 hint23
    have hgt1 : f t₂ < (∫ s in t₁..t₂, f s) / (t₂ - t₁) := (lt_div_iff₀ (sub_pos.mpr ht12)).mpr (by linarith)
    have hgt2 : (∫ s in t₂..t₃, f s) / (t₃ - t₂) < f t₂ := (div_lt_iff₀ (sub_pos.mpr ht23)).mpr (by linarith)
    linarith

/-!
## 5. Theorem A: Global Strict Reference Curvature at the Extremal Vertex on Every Connected Graph
-/

/-- The explicit uncoupled (`ρ = 0`) logistic reference curve interpolating `(u₁, u₂)` at `(t₁, t₂)`. -/
def uncoupledRef (u₁ u₂ : V → ℝ) (t₁ t₂ : ℝ) (t : ℝ) (i : V) : ℝ :=
  sigmoid (logit (u₁ i) + ((logit (u₂ i) - logit (u₁ i)) / (t₂ - t₁)) * (t - t₁))

/-- **Theorem (Global Strict Monotonicity of the Uncoupled Reference Drift on Every Connected Graph).**
For ANY connected graph `G`, ANY finite scan times `t₁ < t₂ < t₃`, and ANY interior snapshots
`u₁, u₂ ∈ (0, 1)^V` that are non-stationary (`∃ i, u₁ i ≠ u₂ i`) and not both spatially uniform,
there exists an extremal vertex `i* : V` such that `t ↦ f_{i*}(u^(0)(t))` is strictly monotone on
`[t₁, t₃]`, and consequently its finite-interval average jump
`g_{i*} = avg_{[t₂, t₃]} f_{i*}(u^(0)) - avg_{[t₁, t₂]} f_{i*}(u^(0))` is strictly nonzero! -/
theorem uncoupled_ref_strict_jump_exists {u₁ u₂ : V → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hu₁ : ∀ i, 0 < u₁ i ∧ u₁ i < 1) (hu₂ : ∀ i, 0 < u₂ i ∧ u₂ i < 1)
    (hne12 : ∃ i, u₁ i ≠ u₂ i)
    (hnotboth : ¬((∀ i j, u₁ i = u₁ j) ∧ (∀ i j, u₂ i = u₂ j))) :
    ∃ i₀ : V,
      (∫ s in t₂..t₃, G.diffRatio (uncoupledRef u₁ u₂ t₁ t₂ s) i₀) / (t₃ - t₂) ≠
      (∫ s in t₁..t₂, G.diffRatio (uncoupledRef u₁ u₂ t₁ t₂ s) i₀) / (t₂ - t₁) := by
  have : Nonempty V := let ⟨k, _⟩ := hne12; ⟨k⟩
  let abar : V → ℝ := fun k => (logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁)
  let u0 : ℝ → V → ℝ := uncoupledRef u₁ u₂ t₁ t₂
  have hdt12 : 0 < t₂ - t₁ := sub_pos.mpr ht12
  -- Derivative of `t ↦ diffRatio (u0 t) i`
  have hd_f : ∀ i t, HasDerivAt (fun s => G.diffRatio (u0 s) i)
      ((∑ j : V, G.W i j * (abar i * (u0 t i - u0 t j) ^ 2 + (abar i - abar j) * logVar (u0 t) j))
        / logVar (u0 t) i) t := by
    intro i t
    have hu_mem : ∀ j, 0 < u0 t j ∧ u0 t j < 1 := fun j => sigmoid_mem_Ioo _
    have hdu : ∀ j, HasDerivAt (fun s => u0 s j) (abar j * logVar (u0 t) j) t := by
      intro j
      have hlin : HasDerivAt (fun s => logit (u₁ j) + abar j * (s - t₁)) (abar j) t := by
        simpa using (((hasDerivAt_id t).sub_const t₁).const_mul (abar j)).const_add (logit (u₁ j))
      have hcomp := (hasDerivAt_sigmoid (logit (u₁ j) + abar j * (t - t₁))).comp t hlin
      have hfun : (sigmoid ∘ fun s => logit (u₁ j) + abar j * (s - t₁)) = fun s => u0 s j := rfl
      have hval : sigmoid (logit (u₁ j) + abar j * (t - t₁)) *
          (1 - sigmoid (logit (u₁ j) + abar j * (t - t₁))) * abar j = abar j * logVar (u0 t) j := by
        unfold logVar u0 uncoupledRef abar; ring
      rw [hfun, hval] at hcomp
      exact hcomp
    exact G.hasDerivAt_diffRatio_logit_vel hu_mem hdu i
  -- `abar` is not identically zero (since `u₁ ≠ u₂`)
  have habar_ne0 : ∃ k, abar k ≠ 0 := by
    obtain ⟨k, hk⟩ := hne12
    refine ⟨k, div_ne_zero (sub_ne_zero.mpr ?_) (ne_of_gt hdt12)⟩
    intro heq
    apply hk
    have hsig := congr_arg sigmoid heq
    rw [sigmoid_logit (hu₂ k).1 (hu₂ k).2, sigmoid_logit (hu₁ k).1 (hu₁ k).2] at hsig
    exact hsig.symm
  -- Helper: positive derivative everywhere on `ℝ` gives `StrictMonoOn`, negative gives `StrictAntiOn`
  have finish_pos : ∀ i₀ : V,
      (∀ t : ℝ, 0 < (∑ j : V, G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
        (abar i₀ - abar j) * logVar (u0 t) j)) / logVar (u0 t) i₀) →
      ∃ i : V,
        (∫ s in t₂..t₃, G.diffRatio (u0 s) i) / (t₃ - t₂) ≠
        (∫ s in t₁..t₂, G.diffRatio (u0 s) i) / (t₂ - t₁) := by
    intro i₀ hpos
    refine ⟨i₀, interval_avg_ne_of_strictMono ht12 ht23
      (fun t _ => (hd_f i₀ t).continuousAt.continuousWithinAt) (Or.inl ?_)⟩
    exact strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃)
      (fun t _ => (hd_f i₀ t).continuousAt.continuousWithinAt)
      (fun t _ => by rw [(hd_f i₀ t).deriv]; exact hpos t)
  have finish_neg : ∀ i₀ : V,
      (∀ t : ℝ, (∑ j : V, G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
        (abar i₀ - abar j) * logVar (u0 t) j)) / logVar (u0 t) i₀ < 0) →
      ∃ i : V,
        (∫ s in t₂..t₃, G.diffRatio (u0 s) i) / (t₃ - t₂) ≠
        (∫ s in t₁..t₂, G.diffRatio (u0 s) i) / (t₂ - t₁) := by
    intro i₀ hneg
    refine ⟨i₀, interval_avg_ne_of_strictMono ht12 ht23
      (fun t _ => (hd_f i₀ t).continuousAt.continuousWithinAt) (Or.inr ?_)⟩
    exact strictAntiOn_of_deriv_neg (convex_Icc t₁ t₃)
      (fun t _ => (hd_f i₀ t).continuousAt.continuousWithinAt)
      (fun t _ => by rw [(hd_f i₀ t).deriv]; exact hneg t)
  -- Split into `∃ k, 0 < abar k` vs `∀ k, abar k ≤ 0`
  by_cases hpos_ex : ∃ k, 0 < abar k
  · by_cases habar_const : ∀ i j, abar i = abar j
    · -- Constant positive `abar ≡ c > 0`: then `u₁` MUST be non-uniform!
      obtain ⟨k₀, hk₀⟩ := hpos_ex
      have hnu1 : ¬ ∀ i j, u₁ i = u₁ j := by
        intro hunif1
        apply hnotboth
        refine ⟨hunif1, fun i j => ?_⟩
        have ha_eq : abar i = abar j := habar_const i j
        dsimp only [abar] at ha_eq
        have hl1 : logit (u₁ i) = logit (u₁ j) := by rw [hunif1 i j]
        have hl2 : logit (u₂ i) = logit (u₂ j) := by
          have hmul := (div_left_inj₀ (ne_of_gt hdt12)).mp ha_eq
          linarith
        have := congr_arg sigmoid hl2
        rwa [sigmoid_logit (hu₂ i).1 (hu₂ i).2, sigmoid_logit (hu₂ j).1 (hu₂ j).2] at this
      obtain ⟨i₀, j₀, hW, hne_u1⟩ := G.exists_edge_ne_of_nonuniform hnu1
      refine finish_pos i₀ (fun t => ?_)
      have hpi : 0 < logVar (u0 t) i₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) i₀
      refine div_pos ?_ hpi
      have hne_ut : u0 t i₀ ≠ u0 t j₀ := by
        intro heq
        apply hne_u1
        have hlin_eq : logit (u₁ i₀) + abar i₀ * (t - t₁) = logit (u₁ j₀) + abar j₀ * (t - t₁) :=
          sigmoid_injective heq
        rw [habar_const i₀ j₀] at hlin_eq
        have hl_eq : logit (u₁ i₀) = logit (u₁ j₀) := by linarith
        have := congr_arg sigmoid hl_eq
        rwa [sigmoid_logit (hu₁ i₀).1 (hu₁ i₀).2, sigmoid_logit (hu₁ j₀).1 (hu₁ j₀).2] at this
      have hterm_pos : 0 < G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
          (abar i₀ - abar j₀) * logVar (u0 t) j₀) := by
        rw [habar_const i₀ j₀, sub_self, zero_mul, add_zero]
        have hai : 0 < abar j₀ := by rw [← habar_const k₀ j₀]; exact hk₀
        exact mul_pos hW (mul_pos hai (sq_pos_of_ne_zero (sub_ne_zero.mpr hne_ut)))
      have hle_sum : G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
            (abar i₀ - abar j₀) * logVar (u0 t) j₀) ≤
          ∑ j : V, G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j) :=
        Finset.single_le_sum (f := fun j => G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j)) (fun j _ => by
          rw [habar_const i₀ j, sub_self, zero_mul, add_zero]
          have hai : 0 < abar j := by rw [← habar_const k₀ j]; exact hk₀
          exact mul_nonneg (G.W_nonneg i₀ j) (mul_nonneg (le_of_lt hai) (sq_nonneg _)))
          (Finset.mem_univ j₀)
      exact lt_of_lt_of_le hterm_pos hle_sum
    · -- Non-constant `abar` with positive max: pick maximizer `i₀` adjacent to `j₀` with `abar j₀ < abar i₀`
      obtain ⟨i₀, j₀, hmax, hW, hlt⟩ := G.exists_edge_max_gt habar_const
      obtain ⟨k₀, hk₀⟩ := hpos_ex
      have hai_pos : 0 < abar i₀ := lt_of_lt_of_le hk₀ (hmax k₀)
      refine finish_pos i₀ (fun t => ?_)
      have hpi : 0 < logVar (u0 t) i₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) i₀
      refine div_pos ?_ hpi
      have hpj0 : 0 < logVar (u0 t) j₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) j₀
      have hterm_pos : 0 < G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
          (abar i₀ - abar j₀) * logVar (u0 t) j₀) := by
        refine mul_pos hW ?_
        have h1 : 0 ≤ abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 := mul_nonneg (le_of_lt hai_pos) (sq_nonneg _)
        have h2 : 0 < (abar i₀ - abar j₀) * logVar (u0 t) j₀ := mul_pos (sub_pos.mpr hlt) hpj0
        linarith
      have hle_sum : G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
            (abar i₀ - abar j₀) * logVar (u0 t) j₀) ≤
          ∑ j : V, G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j) :=
        Finset.single_le_sum (f := fun j => G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j)) (fun j _ => by
          have hpj : 0 ≤ logVar (u0 t) j := le_of_lt (logVar_pos (fun k => sigmoid_mem_Ioo _) j)
          exact mul_nonneg (G.W_nonneg i₀ j)
            (add_nonneg (mul_nonneg (le_of_lt hai_pos) (sq_nonneg _))
              (mul_nonneg (sub_nonneg.mpr (hmax j)) hpj)))
          (Finset.mem_univ j₀)
      exact lt_of_lt_of_le hterm_pos hle_sum
  · -- Case B: `∀ k, abar k ≤ 0`, so `∃ k, abar k < 0`
    push Not at hpos_ex
    obtain ⟨k₀, hk₀_ne⟩ := habar_ne0
    have hk₀_neg : abar k₀ < 0 := lt_of_le_of_ne (hpos_ex k₀) hk₀_ne
    by_cases habar_const : ∀ i j, abar i = abar j
    · have hnu1 : ¬ ∀ i j, u₁ i = u₁ j := by
        intro hunif1
        apply hnotboth
        refine ⟨hunif1, fun i j => ?_⟩
        have ha_eq : abar i = abar j := habar_const i j
        dsimp only [abar] at ha_eq
        have hl1 : logit (u₁ i) = logit (u₁ j) := by rw [hunif1 i j]
        have hl2 : logit (u₂ i) = logit (u₂ j) := by
          have hmul := (div_left_inj₀ (ne_of_gt hdt12)).mp ha_eq
          linarith
        have := congr_arg sigmoid hl2
        rwa [sigmoid_logit (hu₂ i).1 (hu₂ i).2, sigmoid_logit (hu₂ j).1 (hu₂ j).2] at this
      obtain ⟨i₀, j₀, hW, hne_u1⟩ := G.exists_edge_ne_of_nonuniform hnu1
      refine finish_neg i₀ (fun t => ?_)
      have hpi : 0 < logVar (u0 t) i₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) i₀
      refine div_neg_of_neg_of_pos ?_ hpi
      have hne_ut : u0 t i₀ ≠ u0 t j₀ := by
        intro heq
        apply hne_u1
        have hlin_eq : logit (u₁ i₀) + abar i₀ * (t - t₁) = logit (u₁ j₀) + abar j₀ * (t - t₁) :=
          sigmoid_injective heq
        rw [habar_const i₀ j₀] at hlin_eq
        have hl_eq : logit (u₁ i₀) = logit (u₁ j₀) := by linarith
        have := congr_arg sigmoid hl_eq
        rwa [sigmoid_logit (hu₁ i₀).1 (hu₁ i₀).2, sigmoid_logit (hu₁ j₀).1 (hu₁ j₀).2] at this
      have hterm_neg : G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
          (abar i₀ - abar j₀) * logVar (u0 t) j₀) < 0 := by
        rw [habar_const i₀ j₀, sub_self, zero_mul, add_zero]
        have hai : abar j₀ < 0 := by rw [← habar_const k₀ j₀]; exact hk₀_neg
        have hsq : 0 < (u0 t i₀ - u0 t j₀) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne_ut)
        exact mul_neg_of_pos_of_neg hW (mul_neg_of_neg_of_pos hai hsq)
      have hpos_le : -(G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
            (abar i₀ - abar j₀) * logVar (u0 t) j₀)) ≤
          ∑ j : V, -(G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j)) :=
        Finset.single_le_sum (f := fun j => -(G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j))) (fun j _ => by
          rw [habar_const i₀ j, sub_self, zero_mul, add_zero]
          have hai : abar j < 0 := by rw [← habar_const k₀ j]; exact hk₀_neg
          have h1 : G.W i₀ j * (abar j * (u0 t i₀ - u0 t j) ^ 2) ≤ 0 :=
            mul_nonpos_of_nonneg_of_nonpos (G.W_nonneg i₀ j)
              (mul_nonpos_of_nonpos_of_nonneg (le_of_lt hai) (sq_nonneg _))
          linarith) (Finset.mem_univ j₀)
      rw [Finset.sum_neg_distrib] at hpos_le
      linarith
    · obtain ⟨i₀, j₀, hmin, hW, hlt⟩ := G.exists_edge_min_lt habar_const
      have hai_neg : abar i₀ < 0 := lt_of_le_of_lt (hmin k₀) hk₀_neg
      refine finish_neg i₀ (fun t => ?_)
      have hpi : 0 < logVar (u0 t) i₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) i₀
      refine div_neg_of_neg_of_pos ?_ hpi
      have hpj0 : 0 < logVar (u0 t) j₀ := logVar_pos (fun k => sigmoid_mem_Ioo _) j₀
      have hterm_neg : G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
          (abar i₀ - abar j₀) * logVar (u0 t) j₀) < 0 := by
        have h1 : abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 ≤ 0 :=
          mul_nonpos_of_nonpos_of_nonneg (le_of_lt hai_neg) (sq_nonneg _)
        have h2 : (abar i₀ - abar j₀) * logVar (u0 t) j₀ < 0 :=
          mul_neg_of_neg_of_pos (sub_neg.mpr hlt) hpj0
        exact mul_neg_of_pos_of_neg hW (by linarith)
      have hpos_le : -(G.W i₀ j₀ * (abar i₀ * (u0 t i₀ - u0 t j₀) ^ 2 +
            (abar i₀ - abar j₀) * logVar (u0 t) j₀)) ≤
          ∑ j : V, -(G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j)) :=
        Finset.single_le_sum (f := fun j => -(G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 +
            (abar i₀ - abar j) * logVar (u0 t) j))) (fun j _ => by
          have hpj : 0 ≤ logVar (u0 t) j := le_of_lt (logVar_pos (fun k => sigmoid_mem_Ioo _) j)
          have h1 : abar i₀ * (u0 t i₀ - u0 t j) ^ 2 ≤ 0 :=
            mul_nonpos_of_nonpos_of_nonneg (le_of_lt hai_neg) (sq_nonneg _)
          have h2 : (abar i₀ - abar j) * logVar (u0 t) j ≤ 0 :=
            mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (hmin j)) hpj
          have h3 : G.W i₀ j * (abar i₀ * (u0 t i₀ - u0 t j) ^ 2 + (abar i₀ - abar j) * logVar (u0 t) j) ≤ 0 :=
            mul_nonpos_of_nonneg_of_nonpos (G.W_nonneg i₀ j) (by linarith)
          linarith) (Finset.mem_univ j₀)
      rw [Finset.sum_neg_distrib] at hpos_le
      linarith

/-!
## 6. Theorem B (Arbitrary `ρ > 0`): Global Finite-Interval Uncoupling Impossibility Under a Dominant Node
-/

/-- **Theorem (Global Finite-Interval `m = 3` Uncoupling Impossibility for Arbitrary `ρ > 0`
Under a Dominant Logit-Velocity Node).**
On ANY connected graph `G`, for ANY finite known timestamps `t₁ < t₂ < t₃` and ANY `ρ ≠ 0`,
if a region `i₀` maintains non-negative dominant logit velocity (`z'_i₀(t) ≥ max(0, max_j z'_j(t))`)
across `[t₁, t₃]` and has a neighbor `j₀` (`W_{i₀ j₀} > 0`) with strictly smaller logit velocity
(`z'_j₀(t) < z'_i₀(t)` for all `t ∈ [t₁, t₃]`), then NO uncoupled (`ρ' = 0`) trajectory can match
`u` at `(t₁, t₂, t₃)`. -/
theorem finite_interval_m3_uncoupling_impossible_of_dominant_node
    {ρ : ℝ} (hρ : ρ ≠ 0) {α : V → ℝ} {u : ℝ → V → ℝ} {t₁ t₂ t₃ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hsol : G.IsFKPPSolution ρ α u (Set.Icc t₁ t₃))
    (i₀ j₀ : V) (hW : 0 < G.W i₀ j₀)
    (hdom_nonneg : ∀ t ∈ Set.Icc t₁ t₃, 0 ≤ α i₀ - ρ * G.diffRatio (u t) i₀)
    (hdom_ge : ∀ t ∈ Set.Icc t₁ t₃, ∀ j, α j - ρ * G.diffRatio (u t) j ≤ α i₀ - ρ * G.diffRatio (u t) i₀)
    (hdom_strict : ∀ t ∈ Set.Icc t₁ t₃, α j₀ - ρ * G.diffRatio (u t) j₀ < α i₀ - ρ * G.diffRatio (u t) i₀) :
    ¬ ∃ (α' : V → ℝ) (v : ℝ → V → ℝ),
      G.IsFKPPSolution 0 α' v (Set.Icc t₁ t₃) ∧
      (∀ i, v t₁ i = u t₁ i) ∧ (∀ i, v t₂ i = u t₂ i) ∧ (∀ i, v t₃ i = u t₃ i) := by
  rintro ⟨α', v, hv, hv1, hv2, hv3⟩
  -- Uncoupled `v` forces equal discrete logit slopes on `[t₁, t₂]` and `[t₂, t₃]`
  have hslope_eq : (logit (u t₂ i₀) - logit (u t₁ i₀)) / (t₂ - t₁) =
      (logit (u t₃ i₀) - logit (u t₂ i₀)) / (t₃ - t₂) := by
    have hftc_v : ∀ {p q : ℝ}, p < q → Set.uIcc p q ⊆ Set.Icc t₁ t₃ →
        (logit (v q i₀) - logit (v p i₀)) / (q - p) = α' i₀ := by
      intro p q hpq hsub
      have hderiv_v : ∀ s ∈ Set.uIcc p q, HasDerivAt (fun r => logit (v r i₀)) (α' i₀) s := by
        intro s hs
        simpa [zero_mul, sub_zero] using G.hasDerivAt_logit_fkpp hv (hsub hs) i₀
      have hint := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv_v intervalIntegrable_const
      rw [intervalIntegral.integral_const, smul_eq_mul] at hint
      have hne : q - p ≠ 0 := ne_of_gt (sub_pos.mpr hpq)
      rw [← hint]; field_simp [hne]
    have hs12 := hftc_v ht12 (by rw [Set.uIcc_of_le (le_of_lt ht12)]; exact Set.Icc_subset_Icc_right (le_of_lt ht23))
    have hs23 := hftc_v ht23 (by rw [Set.uIcc_of_le (le_of_lt ht23)]; exact Set.Icc_subset_Icc_left (le_of_lt ht12))
    rw [← hv1 i₀, ← hv2 i₀, ← hv3 i₀, hs12, hs23]
  -- Derivative of `t ↦ f_{i₀}(u(t))` is strictly positive on `[t₁, t₃]`
  have hd_f : ∀ t ∈ Set.Icc t₁ t₃,
      HasDerivAt (fun s => G.diffRatio (u s) i₀)
        ((∑ j : V, G.W i₀ j * ((α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j) ^ 2 +
          ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j - ρ * G.diffRatio (u t) j)) * logVar (u t) j))
          / logVar (u t) i₀) t := by
    intro t ht
    have hdu : ∀ j, HasDerivAt (fun s => u s j)
        ((α j - ρ * G.diffRatio (u t) j) * logVar (u t) j) t := by
      intro j
      have hp : logVar (u t) j ≠ 0 := ne_of_gt (logVar_pos (hsol.1 t ht) j)
      have hrew : (α j - ρ * G.diffRatio (u t) j) * logVar (u t) j = G.fkppRHS ρ α (u t) j := by
        unfold diffRatio fkppRHS; field_simp [hp]; ring
      rw [hrew]
      exact hsol.2 t ht j
    exact G.hasDerivAt_diffRatio_logit_vel (hsol.1 t ht) hdu i₀
  have hcont : ContinuousOn (fun s => G.diffRatio (u s) i₀) (Set.Icc t₁ t₃) := fun t ht =>
    (hd_f t ht).continuousAt.continuousWithinAt
  have havg_eq := (G.m3_known_uncoupling_integral_iff hρ ht12 ht23 hsol i₀ hcont).mp hslope_eq
  have hmono : StrictMonoOn (fun s => G.diffRatio (u s) i₀) (Set.Icc t₁ t₃) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc t₁ t₃) hcont (fun t ht => ?_)
    have htI : t ∈ Set.Icc t₁ t₃ := interior_subset ht
    rw [(hd_f t htI).deriv]
    have hpi : 0 < logVar (u t) i₀ := logVar_pos (hsol.1 t htI) i₀
    refine div_pos ?_ hpi
    have hpj0 : 0 < logVar (u t) j₀ := logVar_pos (hsol.1 t htI) j₀
    have hterm_pos : 0 < G.W i₀ j₀ * ((α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j₀) ^ 2 +
        ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j₀ - ρ * G.diffRatio (u t) j₀)) * logVar (u t) j₀) := by
      refine mul_pos hW ?_
      have h1 : 0 ≤ (α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j₀) ^ 2 :=
        mul_nonneg (hdom_nonneg t htI) (sq_nonneg _)
      have h2 : 0 < ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j₀ - ρ * G.diffRatio (u t) j₀)) * logVar (u t) j₀ :=
        mul_pos (sub_pos.mpr (hdom_strict t htI)) hpj0
      linarith
    have hle_sum : G.W i₀ j₀ * ((α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j₀) ^ 2 +
          ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j₀ - ρ * G.diffRatio (u t) j₀)) * logVar (u t) j₀) ≤
        ∑ j : V, G.W i₀ j * ((α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j) ^ 2 +
          ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j - ρ * G.diffRatio (u t) j)) * logVar (u t) j) :=
      Finset.single_le_sum (f := fun j => G.W i₀ j * ((α i₀ - ρ * G.diffRatio (u t) i₀) * (u t i₀ - u t j) ^ 2 +
          ((α i₀ - ρ * G.diffRatio (u t) i₀) - (α j - ρ * G.diffRatio (u t) j)) * logVar (u t) j))
        (fun j _ => by
          have hpj : 0 ≤ logVar (u t) j := le_of_lt (logVar_pos (hsol.1 t htI) j)
          exact mul_nonneg (G.W_nonneg i₀ j)
            (add_nonneg (mul_nonneg (hdom_nonneg t htI) (sq_nonneg _))
              (mul_nonneg (sub_nonneg.mpr (hdom_ge t htI j)) hpj)))
        (Finset.mem_univ j₀)
    exact lt_of_lt_of_le hterm_pos hle_sum
  exact interval_avg_ne_of_strictMono ht12 ht23 hcont (Or.inl hmono) havg_eq.symm

/-!
## 7. Flagship Theorem C: Global Finite-Interval `m = 3` Uniqueness for Small `ρ` on Arbitrary Connected Graphs
-/

/-- Helper: FTC integral bound on `|∫ t in a..b, h t| ≤ M * (b - a)` when `|h t| ≤ M` on `[a, b]`. -/
lemma abs_integral_le_of_abs_le {h : ℝ → ℝ} {a b M : ℝ} (hab : a ≤ b)
    (hcont : ContinuousOn h (Set.Icc a b)) (hM : ∀ t ∈ Set.Icc a b, |h t| ≤ M) :
    |∫ t in a..b, h t| ≤ M * (b - a) := by
  have hint_abs : IntervalIntegrable (fun t => |h t|) MeasureTheory.volume a b :=
    (hcont.abs.mono (by rw [Set.uIcc_of_le hab])).intervalIntegrable
  have h1 := intervalIntegral.abs_integral_le_integral_abs (μ := MeasureTheory.volume) (f := h) hab
  have h2 : (∫ t in a..b, |h t|) ≤ ∫ _ in a..b, M :=
    intervalIntegral.integral_mono_on hab hint_abs intervalIntegrable_const hM
  rw [intervalIntegral.integral_const, smul_eq_mul] at h2
  linarith

/-- Helper: Average-difference bound from pointwise `|h t| ≤ C` on `[t₁, t₃]`. -/
lemma abs_avg_diff_le {h : ℝ → ℝ} {t₁ t₂ t₃ C : ℝ} (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hcont : ContinuousOn h (Set.Icc t₁ t₃)) (hC : ∀ t ∈ Set.Icc t₁ t₃, |h t| ≤ C) :
    |(∫ s in t₂..t₃, h s) / (t₃ - t₂) - (∫ s in t₁..t₂, h s) / (t₂ - t₁)| ≤ 2 * C := by
  have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsub23 : Set.Icc t₂ t₃ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_left (le_of_lt ht12)
  have b12 : |(∫ s in t₁..t₂, h s) / (t₂ - t₁)| ≤ C := by
    rw [abs_div, abs_of_pos (sub_pos.mpr ht12), div_le_iff₀ (sub_pos.mpr ht12)]
    exact abs_integral_le_of_abs_le (le_of_lt ht12) (hcont.mono hsub12) (fun s hs => hC s (hsub12 hs))
  have b23 : |(∫ s in t₂..t₃, h s) / (t₃ - t₂)| ≤ C := by
    rw [abs_div, abs_of_pos (sub_pos.mpr ht23), div_le_iff₀ (sub_pos.mpr ht23)]
    exact abs_integral_le_of_abs_le (le_of_lt ht23) (hcont.mono hsub23) (fun s hs => hC s (hsub23 hs))
  calc |(∫ s in t₂..t₃, h s) / (t₃ - t₂) - (∫ s in t₁..t₂, h s) / (t₂ - t₁)|
      ≤ |(∫ s in t₂..t₃, h s) / (t₃ - t₂)| + |(∫ s in t₁..t₂, h s) / (t₂ - t₁)| := abs_sub _ _
    _ ≤ C + C := add_le_add b23 b12
    _ = 2 * C := by ring

private lemma diffRatio_continuousOn_of_continuousOn {t₁ t₃ : ℝ} {w : ℝ → V → ℝ}
    (hw_mem : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, 0 < w s k ∧ w s k < 1)
    (hw_cont : ∀ k, ContinuousOn (fun s => w s k) (Set.Icc t₁ t₃)) (k : V) :
    ContinuousOn (fun s => G.diffRatio (w s) k) (Set.Icc t₁ t₃) := by
  unfold diffRatio
  refine ContinuousOn.div ?_ ?_ (fun s hs => ne_of_gt (logVar_pos (hw_mem s hs) k))
  · exact continuousOn_finset_sum_univ (fun j => continuousOn_const.mul ((hw_cont k).sub (hw_cont j)))
  · exact (hw_cont k).mul (continuousOn_const.sub (hw_cont k))

private lemma fkpp_logit_ftc_Icc {ρ : ℝ} {α : V → ℝ} {w : ℝ → V → ℝ} {t₁ t₃ : ℝ}
    (hw : G.IsFKPPSolution ρ α w (Set.Icc t₁ t₃))
    (hfw : ∀ k, ContinuousOn (fun s => G.diffRatio (w s) k) (Set.Icc t₁ t₃))
    {a b : ℝ} (hab : a ≤ b) (ha : a ∈ Set.Icc t₁ t₃) (hb : b ∈ Set.Icc t₁ t₃) (k : V) :
    logit (w b k) - logit (w a k) = α k * (b - a) - ρ * ∫ s in a..b, G.diffRatio (w s) k := by
  have hsub : Set.uIcc a b ⊆ Set.Icc t₁ t₃ := by
    rw [Set.uIcc_of_le hab]
    exact fun x hx => ⟨le_trans ha.1 hx.1, le_trans hx.2 hb.2⟩
  have hint_f : IntervalIntegrable (fun s => G.diffRatio (w s) k) MeasureTheory.volume a b :=
    ((hfw k).mono hsub).intervalIntegrable
  have hint_rhs : IntervalIntegrable (fun s => α k - ρ * G.diffRatio (w s) k) MeasureTheory.volume a b :=
    intervalIntegrable_const.sub (hint_f.const_mul ρ)
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (f := fun s => logit (w s k)) (f' := fun s => α k - ρ * G.diffRatio (w s) k)
    (fun s hs => G.hasDerivAt_logit_fkpp hw (hsub hs) k) hint_rhs
  rw [intervalIntegral.integral_sub intervalIntegrable_const (hint_f.const_mul ρ),
    intervalIntegral.integral_const, smul_eq_mul, intervalIntegral.integral_const_mul] at hftc
  linarith only [hftc]

omit [DecidableEq V] in
private lemma uncoupledRef_box_margin [Nonempty V] {u₁ u₂ : V → ℝ} {t₁ t₂ t₃ δ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃) (hδ0 : 0 < δ) :
    (∀ k, ContinuousOn (fun s => uncoupledRef u₁ u₂ t₁ t₂ s k) (Set.Icc t₁ t₃)) ∧
    ∃ δ₀ : ℝ, 0 < δ₀ ∧ δ₀ ≤ δ ∧
      ∀ s ∈ Set.Icc t₁ t₃, ∀ k, δ₀ ≤ uncoupledRef u₁ u₂ t₁ t₂ s k ∧ uncoupledRef u₁ u₂ t₁ t₂ s k ≤ 1 - δ₀ := by
  have hu0_cont : ∀ k, ContinuousOn (fun s => uncoupledRef u₁ u₂ t₁ t₂ s k) (Set.Icc t₁ t₃) := fun k => by
    unfold uncoupledRef
    have hlin : Continuous (fun s => logit (u₁ k) + ((logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁)) * (s - t₁)) := by fun_prop
    have hsig : Continuous sigmoid := by
      unfold sigmoid
      refine (continuous_const.add (Real.continuous_exp.comp continuous_neg)).inv₀ (fun x => by
        change (1 : ℝ) + Real.exp (-x) ≠ 0
        linarith [Real.exp_pos (-x)])
    exact (hsig.comp hlin).continuousOn
  refine ⟨hu0_cont, ?_⟩
  have hcomp_Icc : IsCompact (Set.Icc t₁ t₃) := isCompact_Icc
  have hne_Icc : (Set.Icc t₁ t₃).Nonempty := ⟨t₁, le_rfl, le_of_lt (ht12.trans ht23)⟩
  have hper_k : ∀ k : V, ∃ m : ℝ, 0 < m ∧
      ∀ s ∈ Set.Icc t₁ t₃, m ≤ uncoupledRef u₁ u₂ t₁ t₂ s k ∧ uncoupledRef u₁ u₂ t₁ t₂ s k ≤ 1 - m := by
    intro k
    have hmin_cont : ContinuousOn (fun s => min (uncoupledRef u₁ u₂ t₁ t₂ s k) (1 - uncoupledRef u₁ u₂ t₁ t₂ s k)) (Set.Icc t₁ t₃) :=
      continuous_min.comp_continuousOn ((hu0_cont k).prodMk (continuousOn_const.sub (hu0_cont k)))
    obtain ⟨s_min, hs_min, hle⟩ := hcomp_Icc.exists_isMinOn hne_Icc hmin_cont
    refine ⟨min (uncoupledRef u₁ u₂ t₁ t₂ s_min k) (1 - uncoupledRef u₁ u₂ t₁ t₂ s_min k), ?_, fun s hs => ?_⟩
    · have hm := sigmoid_mem_Ioo (logit (u₁ k) + ((logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁)) * (s_min - t₁))
      exact lt_min hm.1 (sub_pos.mpr hm.2)
    · have hle_s := isMinOn_iff.mp hle s hs
      exact ⟨le_trans hle_s (min_le_left _ _), by linarith [le_trans hle_s (min_le_right _ _)]⟩
  choose m hm_pos hm_box using hper_k
  let δ₀ : ℝ := min δ (Finset.univ.inf' Finset.univ_nonempty m)
  refine ⟨δ₀, lt_min hδ0 ((Finset.lt_inf'_iff Finset.univ_nonempty).mpr (fun k _ => hm_pos k)),
    min_le_left _ _, fun s hs k => ?_⟩
  have hle_mk : δ₀ ≤ m k := le_trans (min_le_right _ _) (Finset.inf'_le m (Finset.mem_univ k))
  have hbk := hm_box k s hs
  exact ⟨le_trans hle_mk hbk.1, by linarith [hbk.2]⟩

private lemma sup_logit_diff_bound [Nonempty V] {ρ₁ ρ₂ : ℝ} {α₁ α₂ u₁ u₂ : V → ℝ}
    {u v : ℝ → V → ℝ} {t₁ t₂ t₃ δ₀ Mf Lf : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃)
    (hδ₀_pos : 0 < δ₀) (hδ₀_half : δ₀ ≤ 1 / 2)
    (hMf_pos : 0 < Mf) (hLf_pos : 0 < Lf)
    (hρ₂0 : 0 ≤ ρ₂) (hρ₂_small : ρ₂ * (2 * (t₃ - t₁) * Lf) ≤ 1 / 2)
    (hsol_u : G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₃))
    (hsol_v : G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₃))
    (hu_box0 : ∀ t ∈ Set.Icc t₁ t₃, ∀ k, δ₀ ≤ u t k ∧ u t k ≤ 1 - δ₀)
    (hv_box0 : ∀ t ∈ Set.Icc t₁ t₃, ∀ k, δ₀ ≤ v t k ∧ v t k ≤ 1 - δ₀)
    (hfu_cont : ∀ k, ContinuousOn (fun s => G.diffRatio (u s) k) (Set.Icc t₁ t₃))
    (hfv_cont : ∀ k, ContinuousOn (fun s => G.diffRatio (v s) k) (Set.Icc t₁ t₃))
    (hfu_le : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, |G.diffRatio (u s) k| ≤ Mf)
    (hcoeff : ∀ k, 3 * G.deg k / (2 * δ₀ * (1 - δ₀)) ≤ Lf)
    (hu1 : ∀ k, u t₁ k = u₁ k) (hv1 : ∀ k, v t₁ k = u₁ k)
    (hα₁_eq : ∀ k, α₁ k = (logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁) +
      ρ₁ * ((∫ s in t₁..t₂, G.diffRatio (u s) k) / (t₂ - t₁)))
    (hα₂_eq : ∀ k, α₂ k = (logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁) +
      ρ₂ * ((∫ s in t₁..t₂, G.diffRatio (v s) k) / (t₂ - t₁))) :
    ∃ D : ℝ, 0 ≤ D ∧
      (∀ s ∈ Set.Icc t₁ t₃, ∀ k, |logit (u s k) - logit (v s k)| ≤ D) ∧
      D ≤ 4 * (t₃ - t₁) * Mf * |ρ₁ - ρ₂| := by
  set T : ℝ := t₃ - t₁
  have ht1_mem : t₁ ∈ Set.Icc t₁ t₃ := ⟨le_rfl, le_of_lt (ht12.trans ht23)⟩
  have hcomp_Icc : IsCompact (Set.Icc t₁ t₃) := isCompact_Icc
  have hne_Icc : (Set.Icc t₁ t₃).Nonempty := ⟨t₁, le_rfl, le_of_lt (ht12.trans ht23)⟩
  have hcont_d : ∀ k, ContinuousOn (fun s => |logit (u s k) - logit (v s k)|) (Set.Icc t₁ t₃) := by
    intro k
    have hlu : ContinuousOn (fun s => logit (u s k)) (Set.Icc t₁ t₃) := fun s hs =>
      (G.hasDerivAt_logit_fkpp hsol_u hs k).continuousAt.continuousWithinAt
    have hlv : ContinuousOn (fun s => logit (v s k)) (Set.Icc t₁ t₃) := fun s hs =>
      (G.hasDerivAt_logit_fkpp hsol_v hs k).continuousAt.continuousWithinAt
    exact (hlu.sub hlv).abs
  have hper_k : ∀ k : V, ∃ s_k ∈ Set.Icc t₁ t₃,
      ∀ s ∈ Set.Icc t₁ t₃, |logit (u s k) - logit (v s k)| ≤ |logit (u s_k k) - logit (v s_k k)| :=
    fun k => hcomp_Icc.exists_isMaxOn hne_Icc (hcont_d k)
  choose s_k hs_k hmax_k using hper_k
  obtain ⟨k_max, _, hk_max⟩ := Finset.exists_max_image Finset.univ
    (fun k => |logit (u (s_k k) k) - logit (v (s_k k) k)|) Finset.univ_nonempty
  set s_max : ℝ := s_k k_max
  have hs_max : s_max ∈ Set.Icc t₁ t₃ := hs_k k_max
  set D : ℝ := |logit (u s_max k_max) - logit (v s_max k_max)| with hD_def
  have hD0 : 0 ≤ D := abs_nonneg _
  have hD_le : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, |logit (u s k) - logit (v s k)| ≤ D :=
    fun s hs k => le_trans (hmax_k k s hs) (hk_max k (Finset.mem_univ k))
  have hlip_uv : ∀ r ∈ Set.Icc t₁ t₃, ∀ k, |G.diffRatio (u r) k - G.diffRatio (v r) k| ≤ Lf * D := fun r hr k =>
    le_trans (G.diffRatio_sub_abs_le_of_box hδ₀_pos hδ₀_half hD0 (hu_box0 r hr) (hv_box0 r hr) (hD_le r hr) k)
      (mul_le_mul_of_nonneg_right (hcoeff k) hD0)
  have hftc_u := G.fkpp_logit_ftc_Icc hsol_u hfu_cont hs_max.1 ht1_mem hs_max k_max
  have hftc_v := G.fkpp_logit_ftc_Icc hsol_v hfv_cont hs_max.1 ht1_mem hs_max k_max
  rw [hu1 k_max] at hftc_u
  rw [hv1 k_max] at hftc_v
  have hrew : logit (u s_max k_max) - logit (v s_max k_max) =
      (ρ₁ - ρ₂) * (((∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)) * (s_max - t₁) -
        (∫ r in t₁..s_max, G.diffRatio (u r) k_max)) +
      ρ₂ * (((∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)) *
          (s_max - t₁) -
        (∫ r in t₁..s_max, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max))) := by
    have hsub12 : Set.uIcc t₁ t₂ ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht12)]; exact Set.Icc_subset_Icc_right (le_of_lt ht23)
    have hsubs : Set.uIcc t₁ s_max ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le hs_max.1]; exact Set.Icc_subset_Icc_right hs_max.2
    have h_int12 := intervalIntegral.integral_sub (μ := MeasureTheory.volume)
      ((hfu_cont k_max).mono hsub12).intervalIntegrable
      ((hfv_cont k_max).mono hsub12).intervalIntegrable
    have h_ints := intervalIntegral.integral_sub (μ := MeasureTheory.volume)
      ((hfu_cont k_max).mono hsubs).intervalIntegrable
      ((hfv_cont k_max).mono hsubs).intervalIntegrable
    rw [h_int12, h_ints]
    have hdiff_l : logit (u s_max k_max) - logit (v s_max k_max) =
        (α₁ k_max - α₂ k_max) * (s_max - t₁) -
        (ρ₁ * (∫ r in t₁..s_max, G.diffRatio (u r) k_max) -
         ρ₂ * (∫ r in t₁..s_max, G.diffRatio (v r) k_max)) := by linarith only [hftc_u, hftc_v]
    rw [hdiff_l, hα₁_eq k_max, hα₂_eq k_max]
    ring
  have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
  have hsubs : Set.Icc t₁ s_max ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right hs_max.2
  have hst : 0 ≤ s_max - t₁ := sub_nonneg.mpr hs_max.1
  have hst_le : s_max - t₁ ≤ T := sub_le_sub_right hs_max.2 t₁
  have hb1 : |((∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)) * (s_max - t₁) -
      (∫ r in t₁..s_max, G.diffRatio (u r) k_max)| ≤ 2 * T * Mf := by
    have ha12 : |(∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)| ≤ Mf := by
      rw [abs_div, abs_of_pos (sub_pos.mpr ht12), div_le_iff₀ (sub_pos.mpr ht12)]
      exact abs_integral_le_of_abs_le (le_of_lt ht12) ((hfu_cont k_max).mono hsub12)
        (fun r hr => hfu_le r (hsub12 hr) k_max)
    have has := abs_integral_le_of_abs_le hs_max.1 ((hfu_cont k_max).mono hsubs)
      (fun r hr => hfu_le r (hsubs hr) k_max)
    have hmt := mul_le_mul_of_nonneg_left hst_le (le_of_lt hMf_pos)
    calc _ ≤ |((∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)) * (s_max - t₁)| +
            |∫ r in t₁..s_max, G.diffRatio (u r) k_max| := abs_sub _ _
      _ ≤ Mf * (s_max - t₁) + Mf * (s_max - t₁) := by
          refine add_le_add ?_ has
          rw [abs_mul, abs_of_nonneg hst]; exact mul_le_mul_of_nonneg_right ha12 hst
      _ ≤ 2 * T * Mf := by linarith only [hmt]
  have hb2 : |((∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)) *
      (s_max - t₁) -
      (∫ r in t₁..s_max, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max))| ≤ 2 * T * Lf * D := by
    have hcd := (hfu_cont k_max).sub (hfv_cont k_max)
    have ha12 : |(∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)| ≤ Lf * D := by
      rw [abs_div, abs_of_pos (sub_pos.mpr ht12), div_le_iff₀ (sub_pos.mpr ht12)]
      exact abs_integral_le_of_abs_le (le_of_lt ht12) (hcd.mono hsub12)
        (fun r hr => hlip_uv r (hsub12 hr) k_max)
    have has := abs_integral_le_of_abs_le hs_max.1 (hcd.mono hsubs)
      (fun r hr => hlip_uv r (hsubs hr) k_max)
    have hlt := mul_le_mul_of_nonneg_left hst_le (mul_nonneg (le_of_lt hLf_pos) hD0)
    calc _ ≤ |((∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)) * (s_max - t₁)| +
            |∫ r in t₁..s_max, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)| := abs_sub _ _
      _ ≤ (Lf * D) * (s_max - t₁) + (Lf * D) * (s_max - t₁) := by
          refine add_le_add ?_ has
          rw [abs_mul, abs_of_nonneg hst]; exact mul_le_mul_of_nonneg_right ha12 hst
      _ ≤ 2 * T * Lf * D := by linarith only [hlt]
  have hD_contr : D ≤ |ρ₁ - ρ₂| * (2 * T * Mf) + ρ₂ * (2 * T * Lf) * D := by
    calc D = |logit (u s_max k_max) - logit (v s_max k_max)| := hD_def
      _ = _ := by rw [hrew]
      _ ≤ |(ρ₁ - ρ₂) * (((∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)) * (s_max - t₁) -
              (∫ r in t₁..s_max, G.diffRatio (u r) k_max))| +
          |ρ₂ * (((∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)) *
                (s_max - t₁) -
              (∫ r in t₁..s_max, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)))| := abs_add_le _ _
      _ = |ρ₁ - ρ₂| * |((∫ r in t₁..t₂, G.diffRatio (u r) k_max) / (t₂ - t₁)) * (s_max - t₁) -
              (∫ r in t₁..s_max, G.diffRatio (u r) k_max)| +
          ρ₂ * |((∫ r in t₁..t₂, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max)) / (t₂ - t₁)) *
                (s_max - t₁) -
              (∫ r in t₁..s_max, (G.diffRatio (u r) k_max - G.diffRatio (v r) k_max))| := by
            rw [abs_mul, abs_mul, abs_of_nonneg hρ₂0]
      _ ≤ |ρ₁ - ρ₂| * (2 * T * Mf) + ρ₂ * (2 * T * Lf * D) :=
          add_le_add (mul_le_mul_of_nonneg_left hb1 (abs_nonneg _)) (mul_le_mul_of_nonneg_left hb2 hρ₂0)
      _ = |ρ₁ - ρ₂| * (2 * T * Mf) + ρ₂ * (2 * T * Lf) * D := by ring
  have hmulD : ρ₂ * (2 * T * Lf) * D ≤ (1 / 2 : ℝ) * D := mul_le_mul_of_nonneg_right hρ₂_small hD0
  exact ⟨D, hD0, hD_le, by linarith only [hD_contr, hmulD]⟩

/-- **Flagship Theorem (Global Finite-Interval `m = 3` Identifiability for Small Diffusivity `ρ`
on Arbitrary Connected Graphs).**
Fix ANY connected weighted connectome `G`, ANY finite known clinical scan times `t₁ < t₂ < t₃`,
ANY compact interior box `[δ, 1 - δ]^V` (`0 < δ ≤ 1/2`), and ANY three snapshots `(u₁, u₂, u₃)`
with `u₁ ≠ u₂` and not both `u₁, u₂` spatially uniform.
Then there exists an **explicit positive threshold `ρ* > 0`** (depending only on `G, u₁, u₂, t₁, t₂, t₃, δ`,
NOT infinitesimal in `Δt`!) such that ANY two connectome Fisher–KPP solutions `(ρ₁, α₁, u)` and
`(ρ₂, α₂, v)` on `[t₁, t₃]` remaining in `[δ, 1 - δ]^V` with `0 ≤ ρ₁ < ρ*`, `0 ≤ ρ₂ < ρ*` and
matching identically at `(t₁, t₂, t₃)` MUST satisfy `ρ₁ = ρ₂` and `α₁ = α₂`! -/
theorem finite_interval_m3_unique_small_rho
    {u₁ u₂ u₃ : V → ℝ} {t₁ t₂ t₃ δ : ℝ}
    (ht12 : t₁ < t₂) (ht23 : t₂ < t₃) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1 / 2)
    (hu₁_box : ∀ i, δ ≤ u₁ i ∧ u₁ i ≤ 1 - δ)
    (hu₂_box : ∀ i, δ ≤ u₂ i ∧ u₂ i ≤ 1 - δ)
    (hne12 : ∃ i, u₁ i ≠ u₂ i)
    (hnotboth : ¬((∀ i j, u₁ i = u₁ j) ∧ (∀ i j, u₂ i = u₂ j))) :
    ∃ ρstar : ℝ, 0 < ρstar ∧
      ∀ {ρ₁ ρ₂ : ℝ} {α₁ α₂ : V → ℝ} {u v : ℝ → V → ℝ},
        0 ≤ ρ₁ → ρ₁ < ρstar → 0 ≤ ρ₂ → ρ₂ < ρstar →
        G.IsFKPPSolution ρ₁ α₁ u (Set.Icc t₁ t₃) →
        G.IsFKPPSolution ρ₂ α₂ v (Set.Icc t₁ t₃) →
        (∀ t ∈ Set.Icc t₁ t₃, ∀ i, δ ≤ u t i ∧ u t i ≤ 1 - δ) →
        (∀ t ∈ Set.Icc t₁ t₃, ∀ i, δ ≤ v t i ∧ v t i ≤ 1 - δ) →
        (∀ i, u t₁ i = u₁ i) → (∀ i, u t₂ i = u₂ i) → (∀ i, u t₃ i = u₃ i) →
        (∀ i, v t₁ i = u₁ i) → (∀ i, v t₂ i = u₂ i) → (∀ i, v t₃ i = u₃ i) →
        ρ₁ = ρ₂ ∧ α₁ = α₂ := by
  have : Nonempty V := let ⟨k, _⟩ := hne12; ⟨k⟩
  have hu₁ : ∀ i, 0 < u₁ i ∧ u₁ i < 1 := fun i => ⟨lt_of_lt_of_le hδ0 (hu₁_box i).1,
    lt_of_le_of_lt (hu₁_box i).2 (by linarith)⟩
  have hu₂ : ∀ i, 0 < u₂ i ∧ u₂ i < 1 := fun i => ⟨lt_of_lt_of_le hδ0 (hu₂_box i).1,
    lt_of_le_of_lt (hu₂_box i).2 (by linarith)⟩
  -- Pick extremal vertex `i₀` where the uncoupled reference jump `g₀ ≠ 0`
  obtain ⟨i₀, hg_ne⟩ := G.uncoupled_ref_strict_jump_exists ht12 ht23 hu₁ hu₂ hne12 hnotboth
  let u0 : ℝ → V → ℝ := uncoupledRef u₁ u₂ t₁ t₂
  set g₀ : ℝ :=
    (∫ s in t₂..t₃, G.diffRatio (u0 s) i₀) / (t₃ - t₂) -
    (∫ s in t₁..t₂, G.diffRatio (u0 s) i₀) / (t₂ - t₁) with hg₀_def
  have hg₀_pos : 0 < |g₀| := abs_pos.mpr (sub_ne_zero.mpr hg_ne)
  obtain ⟨hu0_cont, δ₀, hδ₀_pos, hδ₀_le, hu0_box⟩ := uncoupledRef_box_margin (V := V) ht12 ht23 hδ0
  have hδ₀_half : δ₀ ≤ 1 / 2 := le_trans hδ₀_le hδ1
  have hδ₀p : 0 < δ₀ * (1 - δ₀) := mul_pos hδ₀_pos (by linarith)
  have hex_ne : ∃ a b : V, a ≠ b := by
    by_contra h; push Not at h
    exact hnotboth ⟨fun i j => by rw [h i j], fun i j => by rw [h i j]⟩
  obtain ⟨v_a, v_b, hne_ab⟩ := hex_ne
  set dmax : ℝ := Finset.univ.sup' Finset.univ_nonempty G.deg with hdmax_def
  have hdmax_pos : 0 < dmax := lt_of_lt_of_le (G.deg_pos ⟨v_a, v_b, hne_ab⟩ v_a)
    (Finset.le_sup' G.deg (Finset.mem_univ v_a))
  have hd_le : ∀ k, G.deg k ≤ dmax := fun k => Finset.le_sup' G.deg (Finset.mem_univ k)
  set T : ℝ := t₃ - t₁ with hT_def
  have hT_pos : 0 < T := sub_pos.mpr (ht12.trans ht23)
  set Mf : ℝ := dmax / (δ₀ * (1 - δ₀)) with hMf_def
  set Lf : ℝ := 3 * dmax / (2 * δ₀ * (1 - δ₀)) with hLf_def
  have hMf_pos : 0 < Mf := div_pos hdmax_pos hδ₀p
  have hLf_pos : 0 < Lf := div_pos (by linarith) (by linarith)
  set ρstar : ℝ := min (1 / (4 * T * Lf)) (|g₀| / (12 * T * Mf * Lf)) with hρstar_def
  have hρstar_pos : 0 < ρstar := lt_min (by positivity) (by positivity)
  refine ⟨ρstar, hρstar_pos, ?_⟩
  intro ρ₁ ρ₂ α₁ α₂ u v hρ₁0 hρ₁_lt hρ₂0 hρ₂_lt hsol_u hsol_v hu_box hv_box
    hu1 hu2 hu3 hv1 hv2 hv3
  have hu_box0 : ∀ t ∈ Set.Icc t₁ t₃, ∀ k, δ₀ ≤ u t k ∧ u t k ≤ 1 - δ₀ := fun t ht k =>
    ⟨le_trans hδ₀_le (hu_box t ht k).1, by linarith only [hδ₀_le, (hu_box t ht k).2]⟩
  have hv_box0 : ∀ t ∈ Set.Icc t₁ t₃, ∀ k, δ₀ ≤ v t k ∧ v t k ≤ 1 - δ₀ := fun t ht k =>
    ⟨le_trans hδ₀_le (hv_box t ht k).1, by linarith only [hδ₀_le, (hv_box t ht k).2]⟩
  have hfu_cont := G.diffRatio_continuousOn_of_continuousOn (fun s hs => hsol_u.1 s hs)
    (fun k s hs => (hsol_u.2 s hs k).continuousAt.continuousWithinAt)
  have hfv_cont := G.diffRatio_continuousOn_of_continuousOn (fun s hs => hsol_v.1 s hs)
    (fun k s hs => (hsol_v.2 s hs k).continuousAt.continuousWithinAt)
  have hfu0_cont := G.diffRatio_continuousOn_of_continuousOn (fun s _ k => sigmoid_mem_Ioo _) hu0_cont
  have ht1_mem : t₁ ∈ Set.Icc t₁ t₃ := ⟨le_rfl, le_of_lt (ht12.trans ht23)⟩
  have ht2_mem : t₂ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt ht12, le_of_lt ht23⟩
  have ht3_mem : t₃ ∈ Set.Icc t₁ t₃ := ⟨le_of_lt (ht12.trans ht23), le_rfl⟩
  have hdt12 : t₂ - t₁ ≠ 0 := ne_of_gt (sub_pos.mpr ht12)
  have hdt23 : t₃ - t₂ ≠ 0 := ne_of_gt (sub_pos.mpr ht23)
  let abar : V → ℝ := fun k => (logit (u₂ k) - logit (u₁ k)) / (t₂ - t₁)
  have hα₁_eq : ∀ k, α₁ k = abar k + ρ₁ * ((∫ s in t₁..t₂, G.diffRatio (u s) k) / (t₂ - t₁)) := fun k => by
    have h12 := G.fkpp_logit_ftc_Icc hsol_u hfu_cont (le_of_lt ht12) ht1_mem ht2_mem k
    rw [hu1 k, hu2 k] at h12
    dsimp only [abar]; field_simp [hdt12] at h12 ⊢; linarith only [h12]
  have hα₂_eq : ∀ k, α₂ k = abar k + ρ₂ * ((∫ s in t₁..t₂, G.diffRatio (v s) k) / (t₂ - t₁)) := fun k => by
    have h12 := G.fkpp_logit_ftc_Icc hsol_v hfv_cont (le_of_lt ht12) ht1_mem ht2_mem k
    rw [hv1 k, hv2 k] at h12
    dsimp only [abar]; field_simp [hdt12] at h12 ⊢; linarith only [h12]
  have hfu_le : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, |G.diffRatio (u s) k| ≤ Mf := fun s hs k =>
    le_trans (G.diffRatio_abs_le_of_box hδ₀_pos hδ₀_half (hu_box0 s hs) k)
      (div_le_div_of_nonneg_right (hd_le k) (le_of_lt hδ₀p))
  have hcoeff : ∀ k, 3 * G.deg k / (2 * δ₀ * (1 - δ₀)) ≤ Lf := fun k => by
    dsimp only [Lf]
    exact div_le_div_of_nonneg_right (by linarith only [hd_le k]) (le_of_lt (by linarith only [hδ₀p]))
  -- Step 1: Bound `|logit(u s k) - logit(u0 s k)| ≤ 2 * ρ₁ * T * Mf`
  have hdist_u_u0 : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, |logit (u s k) - logit (u0 s k)| ≤ 2 * ρ₁ * T * Mf := fun s hs k => by
    have hftc_s := G.fkpp_logit_ftc_Icc hsol_u hfu_cont hs.1 ht1_mem hs k
    rw [hu1 k] at hftc_s
    have hz0 : logit (u0 s k) = logit (u₁ k) + abar k * (s - t₁) := by
      dsimp only [u0, uncoupledRef, abar]; exact logit_sigmoid _
    have hsub12 : Set.Icc t₁ t₂ ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right (le_of_lt ht23)
    have hsubs : Set.Icc t₁ s ⊆ Set.Icc t₁ t₃ := Set.Icc_subset_Icc_right hs.2
    have havg12 : |(∫ r in t₁..t₂, G.diffRatio (u r) k) / (t₂ - t₁)| ≤ Mf := by
      rw [abs_div, abs_of_pos (sub_pos.mpr ht12), div_le_iff₀ (sub_pos.mpr ht12)]
      exact abs_integral_le_of_abs_le (le_of_lt ht12) ((hfu_cont k).mono hsub12)
        (fun r hr => hfu_le r (hsub12 hr) k)
    have hint_s := abs_integral_le_of_abs_le hs.1 ((hfu_cont k).mono hsubs) (fun r hr => hfu_le r (hsubs hr) k)
    have hrew : logit (u s k) - logit (u0 s k) =
        ρ₁ * (((∫ r in t₁..t₂, G.diffRatio (u r) k) / (t₂ - t₁)) * (s - t₁) -
          (∫ r in t₁..s, G.diffRatio (u r) k)) := by
      rw [hα₁_eq k] at hftc_s; rw [hz0]; linarith only [hftc_s]
    rw [hrew, abs_mul, abs_of_nonneg hρ₁0]
    have hst : 0 ≤ s - t₁ := sub_nonneg.mpr hs.1
    have hst_le : s - t₁ ≤ T := sub_le_sub_right hs.2 t₁
    have hmt := mul_le_mul_of_nonneg_left hst_le (le_of_lt hMf_pos)
    calc ρ₁ * |((∫ r in t₁..t₂, G.diffRatio (u r) k) / (t₂ - t₁)) * (s - t₁) -
            (∫ r in t₁..s, G.diffRatio (u r) k)|
        ≤ ρ₁ * (|((∫ r in t₁..t₂, G.diffRatio (u r) k) / (t₂ - t₁)) * (s - t₁)| +
            |∫ r in t₁..s, G.diffRatio (u r) k|) :=
          mul_le_mul_of_nonneg_left (abs_sub _ _) hρ₁0
      _ ≤ ρ₁ * (Mf * (s - t₁) + Mf * (s - t₁)) := by
          refine mul_le_mul_of_nonneg_left (add_le_add ?_ hint_s) hρ₁0
          rw [abs_mul, abs_of_nonneg hst]; exact mul_le_mul_of_nonneg_right havg12 hst
      _ ≤ ρ₁ * (Mf * T + Mf * T) := mul_le_mul_of_nonneg_left (by linarith only [hmt]) hρ₁0
      _ = 2 * ρ₁ * T * Mf := by ring
  -- Step 2: Sup-norm contraction bound `D ≤ 4 * T * Mf * |ρ₁ - ρ₂|`
  have hρ₂_small : ρ₂ * (2 * T * Lf) ≤ 1 / 2 := by
    have hlt1 : ρ₂ < 1 / (4 * T * Lf) := lt_of_lt_of_le hρ₂_lt (min_le_left _ _)
    have hmul := (lt_div_iff₀ (show 0 < 4 * T * Lf by positivity)).mp hlt1
    linarith only [hmul]
  obtain ⟨D, hD0, hD_le, hD_bound⟩ := G.sup_logit_diff_bound ht12 ht23 hδ₀_pos hδ₀_half
    hMf_pos hLf_pos hρ₂0 hρ₂_small hsol_u hsol_v hu_box0 hv_box0 hfu_cont hfv_cont hfu_le hcoeff
    hu1 hv1 hα₁_eq hα₂_eq
  have hlip_uv : ∀ r ∈ Set.Icc t₁ t₃, ∀ k, |G.diffRatio (u r) k - G.diffRatio (v r) k| ≤ Lf * D := fun r hr k =>
    le_trans (G.diffRatio_sub_abs_le_of_box hδ₀_pos hδ₀_half hD0 (hu_box0 r hr) (hv_box0 r hr) (hD_le r hr) k)
      (mul_le_mul_of_nonneg_right (hcoeff k) hD0)
  -- Step 3: Compare the `m = 3` discrete logit-slope jump at the extremal node `i₀`!
  let gu : ℝ := (∫ s in t₂..t₃, G.diffRatio (u s) i₀) / (t₃ - t₂) -
    (∫ s in t₁..t₂, G.diffRatio (u s) i₀) / (t₂ - t₁)
  let gv : ℝ := (∫ s in t₂..t₃, G.diffRatio (v s) i₀) / (t₃ - t₂) -
    (∫ s in t₁..t₂, G.diffRatio (v s) i₀) / (t₂ - t₁)
  have hm3_eq : ρ₁ * gu = ρ₂ * gv := by
    have hu23 := G.fkpp_logit_ftc_Icc hsol_u hfu_cont (le_of_lt ht23) ht2_mem ht3_mem i₀
    have hv23 := G.fkpp_logit_ftc_Icc hsol_v hfv_cont (le_of_lt ht23) ht2_mem ht3_mem i₀
    rw [hu2 i₀, hu3 i₀, hα₁_eq i₀] at hu23
    rw [hv2 i₀, hv3 i₀, hα₂_eq i₀] at hv23
    dsimp only [gu, gv]
    have heq_u : (logit (u₃ i₀) - logit (u₂ i₀)) / (t₃ - t₂) - abar i₀ = -ρ₁ * gu := by
      dsimp only [gu]; field_simp [hdt23] at hu23 ⊢; linarith only [hu23]
    have heq_v : (logit (u₃ i₀) - logit (u₂ i₀)) / (t₃ - t₂) - abar i₀ = -ρ₂ * gv := by
      dsimp only [gv]; field_simp [hdt23] at hv23 ⊢; linarith only [hv23]
    linarith only [heq_u, heq_v]
  have hm3_diff : (ρ₁ - ρ₂) * gu = ρ₂ * (gv - gu) := by linarith only [hm3_eq]
  -- Lower bound `|gu| ≥ |g₀| - 4 * ρ₁ * T * Mf * Lf`
  have hgu_diff : |gu - g₀| ≤ 4 * ρ₁ * T * Mf * Lf := by
    have hsub12 : Set.uIcc t₁ t₂ ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht12)]; exact Set.Icc_subset_Icc_right (le_of_lt ht23)
    have hsub23 : Set.uIcc t₂ t₃ ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht23)]; exact Set.Icc_subset_Icc_left (le_of_lt ht12)
    have hrew : gu - g₀ =
        (∫ s in t₂..t₃, (G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀)) / (t₃ - t₂) -
        (∫ s in t₁..t₂, (G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀)) / (t₂ - t₁) := by
      have hi23 : (∫ s in t₂..t₃, (G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀)) =
          (∫ s in t₂..t₃, G.diffRatio (u s) i₀) - (∫ s in t₂..t₃, G.diffRatio (u0 s) i₀) :=
        intervalIntegral.integral_sub ((hfu_cont i₀).mono hsub23).intervalIntegrable
          ((hfu0_cont i₀).mono hsub23).intervalIntegrable
      have hi12 : (∫ s in t₁..t₂, (G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀)) =
          (∫ s in t₁..t₂, G.diffRatio (u s) i₀) - (∫ s in t₁..t₂, G.diffRatio (u0 s) i₀) :=
        intervalIntegral.integral_sub ((hfu_cont i₀).mono hsub12).intervalIntegrable
          ((hfu0_cont i₀).mono hsub12).intervalIntegrable
      rw [hi23, hi12]
      dsimp only [gu, g₀]
      ring
    rw [hrew]
    have hlip_u0 : ∀ s ∈ Set.Icc t₁ t₃,
        |G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀| ≤ Lf * (2 * ρ₁ * T * Mf) := by
      intro s hs
      have hB : 0 ≤ 2 * ρ₁ * T * Mf := by positivity
      have h1 := G.diffRatio_sub_abs_le_of_box hδ₀_pos hδ₀_half hB (hu_box0 s hs) (hu0_box s hs)
        (hdist_u_u0 s hs) i₀
      have hcoeff : 3 * G.deg i₀ / (2 * δ₀ * (1 - δ₀)) ≤ Lf := by
        dsimp only [Lf]
        have h2d : 0 < 2 * δ₀ * (1 - δ₀) := by linarith only [hδ₀p]
        exact div_le_div_of_nonneg_right (by linarith only [hd_le i₀]) (le_of_lt h2d)
      exact le_trans h1 (mul_le_mul_of_nonneg_right hcoeff hB)
    have hcont_uu0 : ContinuousOn (fun s => G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀) (Set.Icc t₁ t₃) :=
      (hfu_cont i₀).sub (hfu0_cont i₀)
    have hb := abs_avg_diff_le (h := fun s => G.diffRatio (u s) i₀ - G.diffRatio (u0 s) i₀)
      ht12 ht23 hcont_uu0 hlip_u0
    linarith only [hb]
  have hgu_lb : |g₀| - 4 * ρ₁ * T * Mf * Lf ≤ |gu| := by
    have hab := abs_sub_abs_le_abs_sub g₀ gu
    rw [abs_sub_comm g₀ gu] at hab
    linarith only [hab, hgu_diff]
  -- Upper bound `|gv - gu| ≤ 2 * Lf * D ≤ 8 * T * Mf * Lf * |ρ₁ - ρ₂|`
  have hgv_diff : |gv - gu| ≤ 8 * T * Mf * Lf * |ρ₁ - ρ₂| := by
    have hsub12 : Set.uIcc t₁ t₂ ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht12)]; exact Set.Icc_subset_Icc_right (le_of_lt ht23)
    have hsub23 : Set.uIcc t₂ t₃ ⊆ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht23)]; exact Set.Icc_subset_Icc_left (le_of_lt ht12)
    have hrew : gv - gu =
        (∫ s in t₂..t₃, (G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀)) / (t₃ - t₂) -
        (∫ s in t₁..t₂, (G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀)) / (t₂ - t₁) := by
      have hi23 : (∫ s in t₂..t₃, (G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀)) =
          (∫ s in t₂..t₃, G.diffRatio (v s) i₀) - (∫ s in t₂..t₃, G.diffRatio (u s) i₀) :=
        intervalIntegral.integral_sub ((hfv_cont i₀).mono hsub23).intervalIntegrable
          ((hfu_cont i₀).mono hsub23).intervalIntegrable
      have hi12 : (∫ s in t₁..t₂, (G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀)) =
          (∫ s in t₁..t₂, G.diffRatio (v s) i₀) - (∫ s in t₁..t₂, G.diffRatio (u s) i₀) :=
        intervalIntegral.integral_sub ((hfv_cont i₀).mono hsub12).intervalIntegrable
          ((hfu_cont i₀).mono hsub12).intervalIntegrable
      rw [hi23, hi12]
      dsimp only [gu, gv]
      ring
    rw [hrew]
    have hcont_vu : ContinuousOn (fun s => G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀) (Set.Icc t₁ t₃) :=
      (hfv_cont i₀).sub (hfu_cont i₀)
    have hlip_vu : ∀ s ∈ Set.Icc t₁ t₃, |G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀| ≤ Lf * D := fun s hs => by
      rw [abs_sub_comm]; exact hlip_uv s hs i₀
    have hb := abs_avg_diff_le (h := fun s => G.diffRatio (v s) i₀ - G.diffRatio (u s) i₀)
      ht12 ht23 hcont_vu hlip_vu
    have h2 : 2 * (Lf * D) ≤ 2 * (Lf * (4 * T * Mf * |ρ₁ - ρ₂|)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hD_bound (le_of_lt hLf_pos)) (by norm_num)
    linarith only [hb, h2]
  -- Deduce `ρ₁ = ρ₂`!
  have hρ_eq : ρ₁ = ρ₂ := by
    by_contra hne
    have hdiff_pos : 0 < |ρ₁ - ρ₂| := abs_pos.mpr (sub_ne_zero.mpr hne)
    have hlt1 : ρ₁ < |g₀| / (12 * T * Mf * Lf) := lt_of_lt_of_le hρ₁_lt (min_le_right _ _)
    have hlt2 : ρ₂ < |g₀| / (12 * T * Mf * Lf) := lt_of_lt_of_le hρ₂_lt (min_le_right _ _)
    have hden_pos : 0 < 12 * T * Mf * Lf := by positivity
    have h1 : 12 * ρ₁ * T * Mf * Lf < |g₀| := by
      have hm := (lt_div_iff₀ hden_pos).mp hlt1; linarith only [hm]
    have h2 : 12 * ρ₂ * T * Mf * Lf < |g₀| := by
      have hm := (lt_div_iff₀ hden_pos).mp hlt2; linarith only [hm]
    have hstrict : 8 * ρ₂ * T * Mf * Lf < |g₀| - 4 * ρ₁ * T * Mf * Lf := by linarith only [h1, h2]
    have heq_abs : |ρ₁ - ρ₂| * |gu| = ρ₂ * |gv - gu| := by
      have := congr_arg abs hm3_diff
      rwa [abs_mul, abs_mul, abs_of_nonneg hρ₂0] at this
    have hleft : (|g₀| - 4 * ρ₁ * T * Mf * Lf) * |ρ₁ - ρ₂| ≤ |ρ₁ - ρ₂| * |gu| := by
      rw [mul_comm |ρ₁ - ρ₂| |gu|]
      exact mul_le_mul_of_nonneg_right hgu_lb (le_of_lt hdiff_pos)
    have hright : ρ₂ * |gv - gu| ≤ (8 * ρ₂ * T * Mf * Lf) * |ρ₁ - ρ₂| := by
      have hm := mul_le_mul_of_nonneg_left hgv_diff hρ₂0
      linarith only [hm]
    have hlt_prod : (8 * ρ₂ * T * Mf * Lf) * |ρ₁ - ρ₂| < (|g₀| - 4 * ρ₁ * T * Mf * Lf) * |ρ₁ - ρ₂| :=
      mul_lt_mul_of_pos_right hstrict hdiff_pos
    linarith only [heq_abs, hleft, hright, hlt_prod]
  -- Step 4: `ρ₁ = ρ₂` forces `D = 0`, hence `u = v` on `[t₁, t₃]`, hence `α₁ = α₂`!
  refine ⟨hρ_eq, ?_⟩
  have hD_zero : D = 0 := by
    have hle0 : D ≤ 0 := by rw [hρ_eq, sub_self, abs_zero, mul_zero] at hD_bound; exact hD_bound
    exact le_antisymm hle0 hD0
  have huv_eq : ∀ s ∈ Set.Icc t₁ t₃, ∀ k, u s k = v s k := by
    intro s hs k
    have h0 : |logit (u s k) - logit (v s k)| = 0 :=
      le_antisymm (hD_zero ▸ hD_le s hs k) (abs_nonneg _)
    have hl : logit (u s k) = logit (v s k) := sub_eq_zero.mp (abs_eq_zero.mp h0)
    have := congr_arg sigmoid hl
    rwa [sigmoid_logit (hsol_u.1 s hs k).1 (hsol_u.1 s hs k).2,
         sigmoid_logit (hsol_v.1 s hs k).1 (hsol_v.1 s hs k).2] at this
  funext k
  rw [hα₁_eq k, hα₂_eq k, hρ_eq]
  have hint_eq : (∫ s in t₁..t₂, G.diffRatio (u s) k) = ∫ s in t₁..t₂, G.diffRatio (v s) k := by
    refine intervalIntegral.integral_congr (fun s hs => ?_)
    have hsI : s ∈ Set.Icc t₁ t₃ := by
      rw [Set.uIcc_of_le (le_of_lt ht12)] at hs
      exact Set.Icc_subset_Icc_right (le_of_lt ht23) hs
    have hfun : u s = v s := funext (huv_eq s hsI)
    rw [hfun]
  rw [hint_eq]

end ConnectomeGraph
end ConnectomeFKPP
end
