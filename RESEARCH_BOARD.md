# Dual-Agent Research Board — Option B (Prover vs. Falsifier)

**Repository:** `stevenkippax/connectome-fkpp-identifiability`  
**Active Sprint Target:** Arbitrary-$\rho$ Global Finite-Interval $m = 3$ Injectivity on $K_2$ (`0 < ρ₁ < ρ₂`)  
**Protocol:** Option B — **Prover + Lean 4 Formalizer (Antigravity)** vs. **Adversarial Falsifier + Invariant Explorer (Codex)**

---

## 1. Exact Mathematical Target

Consider the connectome Fisher–KPP ODE on a connected two-node graph $K_2$ with positive edge weight $w = W_{01} = W_{10} > 0$ (WLOG $w = 1$ by rescaling $\rho \mapsto w\rho$):
$$\dot{u}_0 = -\rho (u_0 - u_1) + \alpha_0 u_0 (1 - u_0), \qquad \dot{u}_1 = -\rho (u_1 - u_0) + \alpha_1 u_1 (1 - u_1),$$
with $u(t) = (u_0(t), u_1(t)) \in (0, 1)^2$ on a finite interval $[t_1, t_3]$, $t_1 < t_2 < t_3$.

In logit coordinates $z_i = \ln\!\bigl(\frac{u_i}{1 - u_i}\bigr)$, let $p_i(u) = u_i(1 - u_i)$ and $f_i(u) = \frac{(L u)_i}{p_i(u)}$, so on $K_2$ (with $w=1$):
$$f_0(u) = \frac{u_0 - u_1}{u_0(1 - u_0)}, \qquad f_1(u) = \frac{u_1 - u_0}{u_1(1 - u_1)}, \qquad \dot{z}_i = \alpha_i - \rho f_i(u).$$

### Already Proved on `main` (Lean 4, `0 sorry`)
1. **Fixed-$\rho$ $m = 2$ uniqueness on $K_2$** (`LargeRhoGlobal.lean:933`, `fixed_rho_m2_unique_K2`):  
   For any $\rho \ge 0$ and $t_1 < t_2$, if $u_{\rho,\alpha_1}(t_k) = u_{\rho,\alpha_2}(t_k)$ for $k \in \{1,2\}$, then $\alpha_1 = \alpha_2$.  
   *Consequence:* For fixed $(u(t_1), u(t_2))$, the matching branch $\rho \mapsto \alpha(\rho)$ is **globally single-valued** wherever it exists.
2. **Coupled vs. uncoupled ($\rho_1 = 0 < \rho_2$) $m = 3$ impossibility on $K_2$** (`SnapshotMonotonicity.lean:1266`, `finite_interval_m3_uncoupling_impossible_K2`):  
   Unconditional for all $\rho_2 > 0$, all $\alpha \in \mathbb{R}^2$, all finite $t_1 < t_2 < t_3$, assuming only non-stationarity ($\dot{u}(t_1) \ne 0$) and non-uniform-homogeneity ($\neg(u_0(t_1) = u_1(t_1) \land \alpha_0 = \alpha_1)$).
3. **Small-$\rho$ finite-interval $m = 3$ uniqueness** (`FiniteIntervalM3.lean`, `finite_interval_m3_unique_small_rho`):  
   Holds on all connected $G$ for $\rho_1, \rho_2 < \rho_*$ (conservative bound).
4. **Global strict decay of logit velocity bounds** (`LargeRhoGlobal.lean`):  
   $M_+(t) = \max(0, \max_i \dot{z}_i(t))$, $M_-(t) = \min(0, \min_i \dot{z}_i(t))$, and $\|\dot{z}(t)\|_\infty$ are strictly monotone along every non-stationary, non-uniform-homogeneous trajectory for all $\rho > 0$.

### Target Theorem to Prove or Falsify (`C0`)
**Target (`finite_interval_m3_unique_K2`):**  
Suppose $0 < \rho_1 < \rho_2$, $\alpha_1, \alpha_2 \in \mathbb{R}^2$, $t_1 < t_2 < t_3$, and $u, v : [t_1, t_3] \to (0, 1)^2$ solve $K_2$ connectome FKPP for $(\rho_1, \alpha_1)$ and $(\rho_2, \alpha_2)$ respectively, with
$$u(t_1) = v(t_1), \qquad u(t_2) = v(t_2), \qquad u(t_3) = v(t_3).$$
Assume $u$ is **non-stationary** ($\dot{u}(t_1) \ne 0$) and **non-uniform-homogeneous** ($\neg(u_0(t_1)=u_1(t_1) \land \alpha_{1,0}=\alpha_{1,1})$).  
**Claim `C0`:** No such pair $(u, v)$ exists.

*(Note: By rescaling time $t \mapsto (t - t_1)/(t_2 - t_1)$ and edge weight $w = 1$, WLOG $t_1 = 0$, $t_2 = 1$, and $t_3 = 1 + \tau$ with $\tau > 0$.)*

---

## 2. Role Split & Strict File Ownership (Zero Conflict / Zero Duplication)

| Role | Agent | Branch | Owned Files | Prohibited |
| :--- | :--- | :--- | :--- | :--- |
| **Prover + Lean Formalizer** | Antigravity | `track-a/k2-two-rho-prover` | `ConnectomeFKPP/TwoRhoK2.lean`, `scripts/prover_k2_symbolic.py`, `## Antigravity Prover Log` below | Do not touch `scripts/falsify_*.py` or Codex's log section |
| **Adversarial Falsifier + Explorer** | Codex | `track-b/k2-two-rho-falsifier` | `scripts/falsify_k2_two_rho.py` (and `scripts/falsify_*.py`), `## Codex Falsifier Log` below | Do not write Lean proofs or modify `ConnectomeFKPP/*.lean` or `paper/*` |

**Handoff rhythm:**
1. Antigravity posts candidate intermediate lemmas (`C1`–`C5` below, and new ones as derived).
2. Codex tries ruthlessly to **break** them numerically/symbolically (extreme parameters, global optimizers, boundary limits, stiff $\rho$, skewed $\tau = (t_3-t_2)/(t_2-t_1)$) and reports **exact worst-case margins & witnesses**.
3. Any falsified lemma goes immediately into **Section 4 (Dead Ends)** so Antigravity never wastes a minute trying to formalize it in Lean.
4. Any lemma that survives extreme adversarial attack gets elevated for symbolic proof + Lean 4 formalization on `track-a/k2-two-rho-prover`.

---

## 3. Active Candidate Lemmas to Attack (`C0`–`C5`)

Codex should stress-test these in priority order (all on $K_2$ with $w=1$, $t_1=0, t_2=1, t_3=1+\tau$, excluding stationary equilibria $\|\dot{u}(0)\| < 10^{-8}$ and uniform-homogeneous states $|u_0(0)-u_1(0)| + |\alpha_0-\alpha_1| < 10^{-8}$):

### `C0` — Direct Two-$\rho$ $m = 3$ Counterexample Search on $K_2$
Given $(\rho_1, \alpha_1, u(0), \tau)$ and $\rho_2 > \rho_1$: solve for the unique $\alpha_2$ matching $u(0)$ and $u(1)$ (via 2D root-finding / shooting), then minimize the normalized scan-3 residual
$$R_3 = \frac{\|v(1+\tau) - u(1+\tau)\|_2}{\max(\|\dot{u}(0)\|_2,\, 10^{-6}) \cdot \min(1, \tau) \cdot |\rho_2 - \rho_1|}.$$
- **Regimes to hammer:** $\rho_1, \rho_2 \in [10^{-3}, 10^3]$; $|\alpha_i| \le 50$ (especially **mixed signs** $\alpha_0 > 0 > \alpha_1$ and **rank-reversing/rebounding** trajectories where $u_0 - u_1$ changes sign); boundary-hugging $u_i(0) \in [10^{-5}, 1 - 10^{-5}]$; highly asymmetric $\tau \in [10^{-3}, 10^3]$; near-equilibria; near-uniform initial states with $\alpha_0 \ne \alpha_1$.

### `C1` — Infinitesimal Schur-Shifted Pairing Sign (Continuation Invariant)
Along a solution $u(t)$ at $(\rho, \alpha)$, let $\alpha'(\rho) \in \mathbb{R}^2$ be the unique derivative of the $m = 2$ matching branch so the constrained sensitivity $y(t) = \partial_\rho u_{\rho,\alpha(\rho)}(t)$ satisfies $y(0) = 0$, $y(1) = 0$, and
$$\dot{y}(t) = J_{\rho,\alpha}(u(t))\, y(t) + p(u(t)) \odot \bigl(\alpha'(\rho) - f(u(t))\bigr).$$
**Candidate Lemma `C1`:** For every non-stationary, non-uniform-homogeneous $K_2$ trajectory and every $\tau > 0$,
$$I_1(\tau) := \bigl\langle y(1+\tau),\, \alpha'(\rho) - f(u(1+\tau)) \bigr\rangle > 0.$$
*(Prior quick check: positive on 911/911 random $K_2$ trials + 10 extreme rebound trials. Can adversarial optimization make $I_1(\tau) \le 0$? Especially check large $\tau$, small $\tau$, stiff $\rho \gg 1$, and trajectories where $u_0 - u_1$ changes sign on $(0, 1+\tau)$!)*

### `C2` — Finite-Difference Pairing Sign (Non-Infinitesimal Version of `C1`)
For two distinct trajectories $u$ at $(\rho_1, \alpha_1)$ and $v$ at $(\rho_2, \alpha_2)$ with $0 < \rho_1 < \rho_2$ and $u(0)=v(0), u(1)=v(1)$, test both:
$$I_{2a}(\tau) := \bigl\langle v(1+\tau) - u(1+\tau),\, (\alpha_2 - \alpha_1) - (\rho_2 - \rho_1) f(v(1+\tau)) \bigr\rangle > 0,$$
$$I_{2b}(\tau) := \bigl\langle v(1+\tau) - u(1+\tau),\, (\alpha_2 - \alpha_1) - (\rho_2 - \rho_1) f(u(1+\tau)) \bigr\rangle > 0.$$
*(Note: If EITHER $I_{2a}$ or $I_{2b}$ is ALWAYS strictly positive, it immediately implies $v(1+\tau) \ne u(1+\tau)$ — i.e., `C0` directly without even needing continuation! Check whether $I_{2a}$ or $I_{2b}$ can flip sign even if `C1` holds.)*

### `C3` — Transversality / Velocity-Jump Non-Degeneracy at $t_2 = 1$
At $t_2 = 1$ where $u(1) = v(1) = \bar{u}$, the velocity difference is
$$\Delta \dot{u}(1) := \dot{v}(1) - \dot{u}(1) = p(\bar{u}) \odot \bigl((\alpha_2 - \alpha_1) - (\rho_2 - \rho_1) f(\bar{u})\bigr).$$
**Candidate Lemma `C3a`:** Can $\dot{v}(1) = \dot{u}(1)$ EVER happen when $\rho_1 < \rho_2$ and $u(0)=v(0), u(1)=v(1)$ (non-stationary, non-uniform-homogeneous)?  
**Candidate Lemma `C3b` (Infinitesimal):** Can $\dot{y}(1) = 0$ (equivalently $\alpha'(\rho) = f(u(1))$) EVER happen?  
*(Notice: If $\dot{y}(1) = 0$ is impossible, then $y(1+\tau)$ leaves $0$ linearly with nonzero velocity $\dot{y}(1)$ at $t = 1^+$!)*

### `C4` — Zero-Number / Sign-Change Bound on $\Delta u(t) = v(t) - u(t)$ and $y(t)$
For $\Delta u(t) = v(t) - u(t)$ (and infinitesimally for $y(t)$) on $[0, 1+\tau]$ with $\Delta u(0) = \Delta u(1) = 0$:
- **Candidate Lemma `C4a`:** How many interior zeros can $\Delta u_0(t)$ and $\Delta u_1(t)$ have on $(0, 1)$ and on $(1, 1+\tau)$? Can $y_0(t)$ or $y_1(t)$ vanish on $(0, 1)$? Can BOTH vanish at the same time on $(1, \infty)$?
- **Candidate Lemma `C4b` (Cones / Cooperativity):** Because $K_2$ is cooperative (off-diagonal Jacobian entry $+\rho > 0$), does the forcing $g(t) := \alpha'(\rho) - f(u(t))$ on $[0, 1+\tau]$ satisfy a **monotonicity or single-sign-change property** in each coordinate (or in $g_0 - g_1$)? Specifically, check the maximum number of sign changes of $g_0(t)$ and $g_1(t)$ on $[0, \infty)$!

### `C5` — Relative Logit-Velocity Crossing Obstruction (Generalizing `SnapshotMonotonicity.lean`)
In `SnapshotMonotonicity.lean`, $\rho_1 = 0$ was killed because $\dot{z}^{(2)} - \dot{z}^{(1)} = \dot{z}^{(2)} - \alpha_1$ had a forced triple crossing at an extremal node, while along $\dot{z}_0 = c$ the acceleration $\ddot{z}_0$ was quadratic in $u_0$.  
For $0 < \rho_1 < \rho_2$, test:
- **Candidate Lemma `C5a`:** At the three matching times $t_1 < t_2 < t_3$, does the difference of logit velocities $\Delta \dot{z}(t) = \dot{z}^{(2)}(t) - \dot{z}^{(1)}(t)$ always satisfy some strict monotonicity / sign-order constraint across $t_1, t_2$?
- **Candidate Lemma `C5b` (Energy / Spread Comparison):** Along matching $u, v$ on $[0, 1]$ with $0 < \rho_1 < \rho_2$, compare the trajectory spread $\int_0^1 (u_0 - u_1)^2\,dt$ vs. $\int_0^1 (v_0 - v_1)^2\,dt$, or the area between curves $\int_0^1 (v_i - u_i)\,dt$. Does any simple integral functional have a universal sign?

---

## 4. Known Dead Ends & Obstructions (Do NOT Rediscover)

1. **Stationary equilibria ($\dot{u}(t_1) = 0$):** Genuinely non-identifiable for all $m$ ($\alpha'_i = \rho' f_i(u^*)$ fixes $u^*$ for every $\rho' \ge 0$). Always exclude $\|\dot{u}(0)\| \approx 0$.
2. **Uniform-homogeneous solutions ($u_0(0) = u_1(0)$ and $\alpha_0 = \alpha_1$):** Genuinely non-identifiable for all $m$ because $L u(t) \equiv 0$. Always exclude.
3. **Unknown scan times:** Genuine non-identifiable duals exist even on $K_2$ (`equitable_dual` with $u_1 = 1 - u_0, \alpha_1 = -\alpha_0$). Known timestamps $t_1 < t_2 < t_3$ are essential.
4. **Gronwall / small-$\rho$ contraction:** Already formalized (`FiniteIntervalM3.lean`), gives $\rho_* \sim 10^{-6}$; cannot reach large $\rho$.
5. **Generic linear Metzler $N \ge 3$ fixed-$\rho$ monotonicity:** Already numerically falsified on $P_3$ ($\det K = -1.05 \times 10^4 < 0$, see `scripts/verify_noise_and_finite_m3.py`, Check 5D). (Note: on $K_2$, fixed-$\rho$ $m=2$ uniqueness IS unconditionally true and already proved in Lean.)

---

## 5. Antigravity Prover Log

- **2026-11-28 (Init):** Created Option B Prover-vs-Falsifier board targeting `C0` (`finite_interval_m3_unique_K2` for $0 < \rho_1 < \rho_2$) and candidate intermediate lemmas `C1`–`C5`. Next on `track-a/k2-two-rho-prover`: symbolic/analytical investigation of the $K_2$ Schur sensitivity ODE (`C1`, `C3b`, `C4b`) and phase-plane / Sturm comparison for $\Delta u = v - u$ while awaiting Codex's falsification report on `C0`–`C5`.
- **2026-11-28 (Prover Pass 1 — `ConnectomeFKPP/TwoRhoK2.lean`):** Discovered and formalized five major structural theorems on `track-a/k2-two-rho-prover`:
  1. **`timeScale_isFKPPSolution`** (all graphs $G$): Exact time-scaling reduction $\tilde{v}(t) = v(t_1 + \lambda(t-t_1))$, $\lambda = \rho_1/\rho_2 > 0$, mapping $(\rho_2, \alpha_2)$ to $(\rho_1, \lambda \alpha_2)$ with identical $\rho_1$ and identical time ratio $\tau$.
  2. **`BalancedEquitablePartition.antisymmetric_two_rho_m3_unique`** (all balanced 2-block equitable graphs, including $K_2$): **Unconditional arbitrary-$\rho$ two-$\rho$ ($\rho_1 < \rho_2$) finite-interval $m = 3$ uniqueness** on the entire antisymmetric invariant manifold (zero-integral proof via unique root of $h(z) = (a_2 - a_1)z(1-z) - (\rho_2 - \rho_1) d_{\mathrm{cross}}(2z-1)$).
  3. **`coop2_no_Q1_to_Q2_return`** (all 2D cooperative systems): For any 2D cooperative return $w(a) = w(b) = 0$ with $H \not\equiv 0$, $H$ cannot stay in any single closed quadrant AND cannot execute any diagonal-to-anti-diagonal single-crossing transition ($Q_1 \to Q_2, Q_1 \to Q_4, Q_3 \to Q_2, Q_3 \to Q_4$).
  4. **`logistic_scaled_drift_sub_jac_eq_rho_mulM`, `adjoint_sensitivity_second_deriv` (all graphs $G$), and `k2_infinitesimal_m3_impossible_of_opposite_beta` ($K_2$)**: Exact universal identity $v' - J(u)v = \rho M(u)v$ for $v = \beta \odot p(u)$ ($\beta = \rho \alpha' - \alpha$), yielding $F''(t) = \rho \langle \psi(t), M(u(t))(\beta \odot p(u(t))) \rangle$ for $F(t) = \rho \langle \psi(t), y(t) \rangle$. Initializing $\psi(t_1) = (1, -1)$ gives strict convexity $F'' > 0$ on $[t_1, t_3]$, **unconditionally proving infinitesimal $m = 3$ injectivity on $K_2$ for ALL opposite-sign $\beta$ ($\beta_0 \beta_1 \le 0$)**!
  5. **`K2_mulM_logVar_eq_sq`, `k2_logit_sensitivity_bounds`, and `k2_infinitesimal_m3_impossible_of_equal_beta_pos` ($K_2$)**: Exact identity $(M(u) p(u))_i = W_{01}(u_0 - u_1)^2 \ge 0$, implying the logit-sensitivity contraction bound $0 < W_i(t) < t - t_1$ for all $\rho > 0$, unconditionally proving **$H_1(t) > 0$ on ALL of $[t_2, t_3]$ whenever $0 < \beta_0 \le \beta_1$**, and **unconditionally proving infinitesimal $m = 3$ injectivity on $K_2$ whenever $\beta_0 = \beta_1 \ne 0$**.
- **2026-11-28 (Key Prover Warnings / New Sharp Sub-Targets for Codex):**
  - *Caution on `C1`:* SymPy shows $\operatorname{sym}(P(u^*)^{-1} M(u^*))$ has a negative eigenvalue near small-magnitude interior equilibria like $u^* = (0.01, 0.02)$ (since $4 m_0 m_1 p_0 p_1 - (p_0+p_1)^2 = -(u_0-u_1)^2(u_0^2+10u_0 u_1-6u_0+u_1^2-6u_1+1) < 0$), whereas **$\langle y(t_3), H(t_3) \rangle = \langle y(t_3), P(u(t_3)) g(t_3) \rangle$** has exact positive-definite equilibrium limit $\rho\, y(\infty)^T M(u^*) y(\infty) > 0$. Codex should test BOTH `C1` ($\langle y, g \rangle$) and `C1'` ($\langle y, H \rangle$)!
  - *Exact remaining infinitesimal subcase on $K_2$:* With $\beta_0 \beta_1 \le 0$ and $\beta_0 = \beta_1 \ne 0$ now **100% proved**, the **ONLY** remaining infinitesimal subcase on $K_2$ (WLOG by particle-hole + node swap) is **$0 < \beta_0 < \beta_1$ with $H_1(t) > 0$ everywhere on $[t_2, t_3]$ and $H_0(t)$ crossing $- \to +$ on $(t_2, t_3)$ ($Q_2 \to Q_1$)**! (Note: $Y_1(t)$ CAN dip slightly negative when $H$ stays in $Q_2$, e.g. `rho=0.270, alpha=[-2.15, -2.783], u0=[0.27, 0.695], tau=5.191`, though that case is already killed by `coop2_no_Q1_to_Q2_return`!)
  - *Curve geometry note:* Tracing $\gamma(\rho) = u_{\rho,\alpha(\rho)}(1+\tau)$ for $\rho \in [0, 30]$ shows no single coordinate ($u_0, u_1, u_0 \pm u_1, z_0 - z_1$) is monotone in $\rho$ (e.g. `u0=[0.2,0.6], u1=[0.7,0.5], tau=4.0` turns $152.9^\circ$ and has 2 reversals in $u_0$), and $\gamma(\rho) \to u(t_2)$ as $\rho \to \infty$.
- **2026-11-28 (Prover Pass 2 — `ConnectomeFKPP/GlobalContraction.lean` pushed at `e509b2e`, 0 sorry, standard axioms only):**
  1. **`diffRatio_logitShift_sub_eq`** (all graphs $G$): Exact closed-form logit-shift identity
     $$f_i(\sigma(z + \delta\mathbf{1})) - f_i(u) = \frac{e^\delta - 1}{u_i(1 - u_i)} \sum_j W_{ij} \frac{(u_i - u_j)^2}{1 - u_j + e^\delta u_j} \ge 0.$$
  2. **`logit_shift_comparison_le` & `logit_shift_comparison_strict`** (all connected graphs $G$, arbitrary $\rho > 0$): Global strict $L^\infty$ logit contraction and shifted supersolution comparison $\operatorname{logit}(v_i(b)) < \operatorname{logit}(u_i(b)) + \delta_0 + c(b - a)$.
  3. **`hasDerivAt_logitSensitivity_of_uSensitivity` & `hasDerivAt_logitVel_dissipative_form`** (all graphs $G$): Exact dissipative-cooperative sub-Markov logit-sensitivity ODE $\dot{w} = (\alpha' - f(u)) + \mathcal{L}_t w$ and $\ddot{z} = \mathcal{L}_t \dot{z}$, where $(\mathcal{L}_t \phi)_i = -\rho c_i(t)\phi_i + \rho \sum_j W_{ij}(p_j/p_i)(\phi_j - \phi_i)$ with $c_i(t) = \sum_j W_{ij}(u_i - u_j)^2/p_i$.
  4. **`general_graph_logitVel_lt_beta_linf` & `general_graph_infinitesimal_transversality_C3b`** (all connected graphs $G$, arbitrary $\rho > 0$): **PROVES `C3b` UNCONDITIONALLY ON EVERY CONNECTED GRAPH $G$!** Specifically $\|\dot{z}(t_2)\|_\infty < \|\rho\alpha' - \alpha\|_\infty$ strictly, hence $\dot{y}(t_2) \ne 0$ for all non-stationary, non-uniform-homogeneous trajectories at arbitrary $\rho > 0$.
- **2026-11-28 (Exact Universal Operator Formulation & New High-Priority Falsification Targets `C9`–`C12` for Codex):**
  Let $U(t, s)$ be the propagator of $\dot{\phi} = \mathcal{L}_t \phi$ ($U(s,s)=I$), $K(t_1, t_2) := \int_{t_1}^{t_2} U(t_2, r)\,dr$ (which equals the fixed-$\rho$ logit Jacobian $\partial_\alpha z(t_2)$!), and
  $$A(t_1, t_2, t_3) := \frac{1}{t_3 - t_2}\int_{t_2}^{t_3} U(t_3, r)\,dr - \frac{1}{t_2 - t_1}\int_{t_1}^{t_2} U(t_3, r)\,dr = \int_{t_1}^{t_3} \kappa(r)\,U(t_3, r)(-\mathcal{L}_r)\,dr,$$
  where $\kappa(r) > 0$ is the triangle kernel on $[t_1, t_3]$. Infinitesimal $m=3$ vanishing $w(t_1) = w(t_2) = w(t_3) = 0$ is **100% equivalent** to $K(t_1, t_2)\beta = -(t_2 - t_1)\dot{z}(t_2)$ and **$A(t_1, t_2, t_3)\beta = 0$**! Notice also that for finite differences ($\rho_1 < \rho_2$), defining $\beta_{\mathrm{fin}} := (\rho_1 \alpha_2 - \rho_2 \alpha_1)/(\rho_2 - \rho_1)$, BOTH finite-difference forcings share $\beta_{\mathrm{fin}}$: $D^{\mathrm{logit}}(u) = \frac{\rho_2 - \rho_1}{\rho_1}(\beta_{\mathrm{fin}} + \dot{z}_u)$ and $D^{\mathrm{logit}}(v) = \frac{\rho_2 - \rho_1}{\rho_2}(\beta_{\mathrm{fin}} + \dot{z}_v)$.
  - **Target `C9` (Gap 3 — Fixed-$\rho$ $m=2$ on $N \ge 3$):** Is $K(t_1, t_2) = \partial_\alpha z_{\rho,\alpha}(t_2)$ ALWAYS a **$P$-matrix** (all $2^N - 1$ principal minors strictly positive!) for Connectome-FKPP on $P_3, K_3, C_4, K_4$? (Track A found 0/750 failures across $K_2, P_3, K_3, C_4, K_4$ + adversarial DE on $C_4$ kept $\det K > 0$, even though arbitrary non-FKPP reversible $p(t)$ on $C_4$ CAN violate $\det K > 0$! If `C9` is true, Gale–Nikaido (1965) gives global fixed-$\rho$ $m=2$ uniqueness on all of $\mathbb{R}^V$!)
  - **Target `C10` (Spectral Positivity of $A$ on ALL Connected Graphs):** For Connectome-FKPP on $K_2, P_3, K_3, C_4$, do we ALWAYS have $\det A(t_1, t_2, t_3) > 0$ and $\operatorname{Re}\lambda(A(t_1, t_2, t_3)) > 0$? (Track A ran adversarial DE on $K_2, P_3, K_3$ with 0 failures! Note: arbitrary non-FKPP sub-Markov $\mathcal{L}(t)$ CAN violate $\det A > 0$, so any proof must use FKPP dynamics of $u(t)$.)
  - **Target `C11` (Exact Last Infinitesimal Subcase on $K_2$):** In the ONLY remaining infinitesimal subcase on $K_2$ ($0 < \beta_0 < \beta_1$, $H_0(t_2) < 0$, $H_0(t_3) > 0$, i.e. $Q_2 \to Q_1$), is **$w_1(t) > 0$ strictly for ALL $t > t_2$** (or at least for all $t \ge t_H$ where $H_0$ crosses $0$)? Track A exact overflow-free logit DE found 0 violations (`min_w1_after_H = +4.7e-4` normalized). If true, proving `C11` completes 100% of arbitrary-$\rho$ infinitesimal $m=3$ injectivity on $K_2$!
  - **Target `C12` (Finite-Difference $\beta_{\mathrm{fin}}$ Bound & General-$G$ `C6a`/`C6b`):**
    - `C12a`: For any two-scan match ($0 < \rho_1 < \rho_2$), do $\|\dot{z}_u(t_2)\|_\infty < \|\beta_{\mathrm{fin}}\|_\infty$ AND $\|\dot{z}_v(t_2)\|_\infty < \|\beta_{\mathrm{fin}}\|_\infty$ hold on $K_2, P_3, K_3$? (0/240 failures in Track A; also $\max_i |(z_i(b)-z_i(a))/(b-a)| > \|\dot{z}(b)\|_\infty$ for any single FKPP trajectory on $[a,b]$ implies `C3a` directly via our already-proved `logit_shift_comparison_strict`!)
    - `C12b`: Do Codex's surviving `C6a` and `C6b` (at $u$, at $v$, and disjunction) also hold on $P_3$ and $K_3$? (Track A tested 500/500 `C6a` on $P_3, K_3$ and 240/240 `C6b` on $K_2, P_3$ with 0 failures and large margins `+0.02` to `+0.17`!)
- **2026-11-28 (Prover Pass 3 — `ConnectomeFKPP/TwoRhoGlobalBounds.lean`, 1,210 lines, `5,665` jobs, 0 errors, 0 warnings, 0 sorry, standard axioms `[propext, Classical.choice, Quot.sound]` only):**
  1. **`general_graph_two_rho_chord_lower`, `general_graph_two_rho_chord_upper`, `general_graph_two_rho_chord_abs_lt`** (all connected graphs $G$, arbitrary $0 < \rho_1 < \rho_2$, unrestricted $\alpha_1, \alpha_2 \in \mathbb{R}^V$): Exact global finite-difference chord bound via `timeScale_isFKPPSolution` + `logit_shift_comparison_strict` across lag $\Delta\tau = \frac{\rho_2 - \rho_1}{\rho_2}(t_2 - t_1)$:
     $$\forall i \in V, \qquad \left|\frac{\operatorname{logit}(v_i(t_2)) - \operatorname{logit}(v_i(t_2 - \Delta\tau))}{\Delta\tau}\right| < \|\beta_{\mathrm{fin}}\|_\infty.$$
  2. **`general_graph_two_rho_m2_proportional_impossible`, `general_graph_two_rho_m2_nonneg_alpha_beta_sign`, `general_graph_two_rho_m2_nonpos_alpha_beta_sign`** (all connected graphs $G$, arbitrary $0 < \rho_1 < \rho_2$):
     - Proportional growth rates $\rho_1 \alpha_2 = \rho_2 \alpha_1$ ($\beta_{\mathrm{fin}} = 0$) cannot match even at $m = 2$ scans on any non-equilibrium trajectory.
     - In the clinical nonnegative regime $\alpha_2 \ge 0$, two-scan matching with $0 < \rho_1 < \rho_2$ forces $\exists j,\; \rho_1 \alpha_{2,j} < \rho_2 \alpha_{1,j}$ ($\beta_{\mathrm{fin}}$ cannot be everywhere $\ge 0$); symmetrically for $\alpha_2 \le 0$.
  3. **`bipartite_independent_fixed_rho_m2_unique`** (all connected graphs $G$, arbitrary $\rho \ge 0$): Generalizes `fixed_rho_m2_unique_K2` to every graph $G$ whenever the strict-sign difference sets $P = \{i : \alpha_{1,i} > \alpha_{2,i}\}$ and $M = \{i : \alpha_{1,i} < \alpha_{2,i}\}$ are independent sets covering $V$ (all alternating perturbations on all bipartite graphs: paths, trees, stars, grids, even cycles, hypercubes).
  4. **`k2_infinitesimal_m3_impossible_of_no_upward_crossing`, `k2_infinitesimal_m3_impossible_of_dom_pos`, `k2_infinitesimal_m3_reduction`** ($K_2$, arbitrary $\rho > 0$): Combines `general_graph_logitVel_lt_beta_linf` + `coop2_no_Q1_to_Q2_return` + `coop2_strictPos_of_nonneg_forcing` + `coop2_backward_Q2_strict_of_zero_end` to eliminate all `Q₁`-forever, `Q₂`-forever, `Q₁ → Q₂` (no return), and `y₁ > 0` regimes on $K_2$, reducing the entire remaining arbitrary-$\rho$ infinitesimal $m = 3$ problem on $K_2$ (`0 < β₀ < β₁`) to the single explicit event $\big(\exists t_0 \in (t_2, t_3),\; y_1(t_0) = 0\big) \wedge \big(\exists t_a < t_b \in [t_2, t_3],\; H_0(t_a) < 0 < H_0(t_b)\big)$.
- **2026-11-28 (Track A Diagnostic Notes & Falsifications of Candidate Proof Routes):**
  - *Falsified on general $G$:* Single-trajectory chord-vs-velocity $\|\frac{z(b)-z(a)}{b-a}\|_\infty \ge \|\dot{z}(b)\|_\infty$ is **FALSIFIED at $N = 5$** on symmetric $P_5$ in the linear limit (`||avg||_inf = 1.000098 < 1.002413 = ||zdT||_inf`, from power-series sign change of $c_m(x) = \sum_{k\ge 1} k^{m-1} e^{-kx}(m-kx)$ at $m \ge 4$), though `C12a` STILL held there (`+0.0998`) and $N \le 4$ (including $K_2$) still has 0 violations.
  - *Falsified candidate proofs on $K_2$:* (a) Forward adjoint $\psi(t_2)=(0,1)$ having $F'' > 0$ in `Q2 -> Q1` fails on wide boxes with opposite-sign $\alpha$ (e.g. $\alpha=(15, -3.36), \rho=0.001$); (b) single-direction Peano convex hull of $U(T,r)(-\mathcal{L}_r\beta)$ exceeds $180^\circ$ (`253°`, 14/250); (c) Wronskian $D(t) = w_0 \dot{z}_1 - w_1 \dot{z}_0$ vanishes after $t_2$ in 395/1000 trials (4/12 in `Q2 -> Q1`).
  - *Falsified relaxed Gap 3 operators:* Constant symmetric Metzler $A$ + arbitrary positive diagonal $D(t)$ fails $\det K > 0$ even on $P_3$ (`-1.98e-3`); constant $W$ + arbitrary piecewise $w(t)$ in $\dot{\phi} = \xi + \mathcal{G}_t\phi$ fails on $C_4$ (`-2.83e-7`) and star $S_4$ (`-2.42e-6`); 6-permutation symmetrized determinant of time-varying propagators fails on $P_3$ and $K_3$ (`-0.90`).
  - *New Sharp Surviving Targets:*
    - **`C11'` (Spectral Threshold for $w_1 > 0$ on $K_2$):** Across 37/37 random `w₁ ≤ 0` hits (`0 < β₀ < β₁`), BOTH $\pi^T H(\infty) = \pi_0\beta_0 + \pi_1\beta_1 + \lambda_{\max}(-\rho L + \operatorname{diag}(\alpha)) < 0$ AND $\max(z_0(t_0), z_1(t_0)) \le -3.86 < 0$; DE targeting `pi^T H(inf) ≥ 0` (both unrestricted $\alpha$ and $\alpha < 0$) found 0 violations (`min w₁/‖w‖ = +1.83e-5`).
    - **`C6a` on $P_3, K_3, C_4$ AND Exact Linear Limit:** `C6a` survived 35-gen DE on $K_2$ (`+7.43e-3`) and $P_3$ (`+9.64e-6`), AND had 0/574 failures on $K_2, P_3, K_3, C_4$ even in the exact linear limit $\dot{u} = (-\rho L + \operatorname{diag}(\alpha)) u$ (for non-eigenvector trajectories)!
    - **Gap 3 Equivalence:** By Hadamard's global IFT + 3-line coercivity of $\alpha \mapsto z_{\rho,\alpha}(t_2)$, global fixed-$\rho$ $m = 2$ uniqueness on every connected graph $G$ is 100% equivalent to $\det K(t_1, t_2) \ne 0$ (and by Fiedler–Pták, the $P$-matrix property `C9` is literally the constant-forcing version of `C6a`: $\max_i \xi_i (K\xi)_i > 0$).
- **2026-11-28 (Prover Pass 4 — `ConnectomeFKPP/ClockLagAndLinearGap3.lean`, 1,304 lines, `5,667` jobs, 0 errors, 0 warnings, 0 sorry, standard axioms `[propext, Classical.choice, Quot.sound]` only):**
  1. **General-graph cooperative comparison toolkit** (`general_graph_coop_nonneg`, `general_graph_coop_strictPos_of_pos_init`, `general_graph_coop_strictPos_of_forcing_pos`): Reusable strict positivity and comparison theorems for arbitrary connected graphs $G$ with nonnegative time-varying jump rates $a_{ij}(t) \ge 0$ and bounded damping $c_i(t)$.
  2. **`general_graph_logitVel_neg_of_beta_pos`** (all connected graphs $G$, arbitrary $\rho > 0$): Whenever $y(t_1) = y(t_2) = 0$ and $\beta = \rho \alpha' - \alpha \ge 0$ ($\beta \not\equiv 0$), the logit velocity satisfies **$\dot{z}_i(t) < 0$ strictly at EVERY node $i \in V$ for ALL $t \in [t_2, t_3]$**.
  3. **`hasDerivAt_clockLag_markov_form`** (all connected graphs $G$, arbitrary $\rho > 0$): Exact damping-free reversible Markov ODE for the nodal clock lag $\tau_i(t) := -w_i(t) / \dot{z}_i(t)$:
     $$\dot{\tau}_i = \frac{\beta_i + \dot{z}_i}{\rho(-\dot{z}_i)} + \rho \sum_j W_{ij} \frac{\dot{u}_j}{\dot{u}_i} (\tau_j - \tau_i).$$
  4. **`k2_infinitesimal_m3_impossible_of_ratio_order`** ($K_2$, arbitrary $\rho > 0$): Explicit closed-form scalar integrating factor $\eta_1(t) = 1 + e^{P(t)} \int_{t_2}^t c_{10}(s) e^{-P(s)}\,ds \ge 1$ unconditionally eliminates the entire sector $\beta_1 (-\dot{z}_0(t)) \ge \beta_0 (-\dot{z}_1(t))$ ($W_A(t) \le 0$) on $[t_2, t_3]$.
  5. **`general_graph_logVel_lower_bound_of_nonpos_alpha`** (all connected graphs $G$, arbitrary $\rho \ge 0$, $\alpha \le 0$): Exact log-velocity maximum principle for $V_i(t) = (1 - u_i(t))\dot{z}_i(t) = \dot{u}_i(t)/u_i(t)$, proving $V_i(t_0) \le -c \implies V_i(t) \le -c$ for all $t \ge t_0$.
  6. **`k2_infinitesimal_m3_sharp_reduction`** ($K_2$, arbitrary $\rho > 0$): Sharpens the sole remaining infinitesimal $m = 3$ branch (`0 < β₀ < β₁`) on $K_2$ to require simultaneously: global $\dot{z}_0, \dot{z}_1 < 0$ on $[t_2, t_3]$, a zero $y(t_0, 1) = 0$ in $(t_2, t_3)$, a strict ratio reversal $\beta_0(-\dot{z}_1(s_*)) > \beta_1(-\dot{z}_0(s_*))$ ($W_A > 0$), AND an upward crossing $H_0(t_a) < 0 < H_0(t_b)$.
  7. **`linear_submarkov_monotone_forcing_unique` & `fkpp_zero_alpha_monotone_var_m2_unique`** (all connected graphs $G$, arbitrary $N$, arbitrary $\rho > 0$ — **First Nonlinear General-$N$ Arbitrary-$\rho$ Gap 3 Theorem!**): Smooth $L^1$-contraction proof ($\varphi_\varepsilon(x) = \sqrt{x^2 + \varepsilon^2}$ applied to $\dot{y}$ with finite-set constant-sign interval shrinking + edge dissipation) proving $\dot{y} = (-\rho L + \operatorname{diag}(\alpha)) y + \xi \odot g$ with $\alpha \le 0$, $g_i > 0$, $\dot{g}_i \ge 0$, $y(t_1) = y(t_2) = 0 \implies \xi = 0$. Corollary: on EVERY connected graph $G$ (arbitrary $N$, arbitrary $\rho > 0$), if $u$ solves pure diffusion $(\rho, 0)$ and $v$ solves $(\rho, \alpha_2)$ with $u(t_1) = v(t_1)$, $u(t_2) = v(t_2)$, and logistic variance $v_i(t)(1 - v_i(t))$ nondecreasing (e.g. growing below 50% saturation), then $\alpha_2 = 0$.
- **2026-11-28 (New High-Leverage Targets `C13`–`C15` for Codex & Track A):**
  - **`C13` (Backward-Pulled Sensitivity Maximum Principle — ALL Graphs $G$):** Define $\tilde{w}(t) := \rho \Phi(t_2, t) w(t) = (t - t_2) \overline{B}(t_1, t_2, t) \beta$, where $\overline{B} = \frac{1}{\tau}\int_{t_2}^{t_3}\Phi(t_2, s)\,ds - \frac{1}{h}\int_{t_1}^{t_2}\Phi(t_2, s)\,ds = \Phi(t_3, t_2)^{-1} C(t_1, t_2, t_3)$. Whenever $w(t_1) = w(t_2) = 0$ and $\max_j \beta_j = \|\beta\|_\infty > 0$, does **$\max_i \tilde{w}_i(t) > 0$** (and $\max_i \beta_i \tilde{w}_i(t) > 0$) hold for all $t > t_2$? Track A saw **0/600 failures** on $K_2, P_3, K_3, C_4$ (`min >= +6.55e-3`) + 25-gen DE on nonlinear $K_2$ (`+7.29e-5`) + 60-gen DE in the exact linear limit on $n = 2, 3$ (`+1.67e-5`, `+2.45e-5`). Note: in the exact linear limit on $K_2$, `C13` has a 2-line proof ($\tilde{w}_1 > 0$).
  - **`C14` ($\overline{B}$ is an $M$-Matrix / $\det C(t_1, t_2, t_3) > 0$ on $K_2$ & $N \ge 3$):** On $K_2$, $\overline{B}$ is **unconditionally a $Z$-matrix** ($B_{00}, B_{11} > 0$, $B_{01}, B_{10} < 0$). Track A saw **$\det C > 0$** on **750/750** trials ($K_2, P_3, K_3$), 45-gen wide-box DE on $K_2$ (`+1.47e-10`), and $100{,}000\times$ $p_1/p_0$ flip trajectories (`+0.439`, `+0.028`). (Note: arbitrary non-FKPP 3-block sub-Markov $\mathcal{L}(t)$ CAN falsify $\det C > 0$ (`-0.980`), so FKPP dynamics of $u(t)$ are essential; also all 16 tested static positive witness vectors $x > 0$ for $\overline{B} x > 0$ fail.)
  - **`C15` (Pure Linear-Algebra SPD Trajectory-Weighted Power-Sum $P$-Matrix Conjecture — Gap 3):** For ANY symmetric positive definite $P \succ 0$ and $u_0$ with $P^m u_0 > 0$ ($0 \le m < k$), is $N_k(P, u_0) := \sum_{m=0}^{k-1} P^{k-1-m}\operatorname{diag}(P^m u_0)$ ALWAYS a **$P$-matrix** (and nonsingular)? Proved in 2 lines for $k = 2$ ($\operatorname{diag}(u_0) N_2 \succ 0$) AND for every midpoint pair $X\operatorname{diag}(X^{-1}u) + X^{-1}\operatorname{diag}(Xu)$ ($\operatorname{diag}(X^{-1}u) X M \succ 0$)! Survived thousands of trials + 100-gen Cholesky DE on $n = 3, k = 3$ (`+2.23e-10`). Proving `C15` for all $k$ solves linear-limit Gap 3 on EVERY connected graph $G$ via $P = e^{(T/k)A}$, $k \to \infty$!
- **2026-11-29 (Prover Analysis Pass 5 — Universal Infinitesimal-to-Global Bridge, SymPy-Verified $K_2$ Cascade, & Gap 3 `K_col(K)` Targets `C16`–`C18`):**
  1. **Exact 4-Line Infinitesimal-to-Global Bridge Theorem (ALL Connected Graphs $G$, ALL $0 < \rho_1 < \rho_2$):**
     Along any smooth two-scan continuation curve $\rho \mapsto \alpha(\rho)$ on $[\rho_1, \rho_2]$ matching $z_\rho(a) = z^a, z_\rho(b) = z^b$ (already guaranteed globally on $K_2$ by Lean-proved `fixed_rho_m2_unique_K2` + elementary properness of $\alpha \mapsto z_{\rho,\alpha}(b)$), $w(t) = \partial_\rho z_\rho(t)$ vanishes at $t = a, b$, giving the exact endpoint derivative $\rho \dot{w}_i(t^*) = \beta_i(\rho) + \dot{z}_{\rho,i}(t^*)$ ($t^* \in \{a, b\}$, $\beta(\rho) = \rho \alpha'(\rho) - \alpha(\rho)$), AND $\beta_{\mathrm{fin}} = \frac{\rho_2 \alpha_1 - \rho_1 \alpha_2}{\rho_2 - \rho_1} = -\int_{\rho_1}^{\rho_2} \beta(\rho)\,\mu(d\rho)$ with exact probability measure $\mu(d\rho) = \frac{\rho_1 \rho_2}{\rho_2 - \rho_1}\frac{d\rho}{\rho^2}$.
     - **Corollary (4-line proof):** Whenever **Infinitesimal `C16`** ($\|\dot{z}_\rho(a)\|_\infty > \|\beta(\rho)\|_\infty$) holds on $[\rho_1, \rho_2]$:
       (i) $\frac{d}{d\rho}\|\dot{z}_\rho(a)\|_\infty \ge \frac{\|\dot{z}_\rho(a)\|_\infty - \|\beta(\rho)\|_\infty}{\rho} > 0$, so $\rho \mapsto \|\dot{z}_\rho(a)\|_\infty$ is **strictly increasing**; and
       (ii) **Global `C16_fin`** holds unconditionally: $\|\beta_{\mathrm{fin}}\|_\infty \le \int \|\beta(\rho)\|_\infty\,\mu(d\rho) < \|\dot{z}_{\rho_2}(a)\|_\infty$!
     - **Immediate Full Global Gap 1 ($K_2$) Reduction:** Combining (ii) on $[t_2, t_3]$ with Lean-proved `general_graph_two_rho_chord_abs_lt` on $[t_1, t_2]$ ($\|(z(t_2)-z(t_1))/(t_2-t_1)\|_\infty < \|\beta_{\mathrm{fin}}\|_\infty$) and EITHER single-trajectory $K_2$ chord-vs-velocity $\|\dot{z}(T)\|_\infty \le \|(z(T)-z(0))/T\|_\infty$ (40-gen DE on $K_2$: min `+4.86e-9`; forced-swap 50-gen DE: `+7.96e-6`) OR $K_2$ right-endpoint monotonicity $d_{\mathrm{right}} < 0$ (40-gen DE on $K_2$: max `-5.81e-8`; note $d_{\mathrm{right}} < 0$ is **FALSIFIED on $P_3$** 2/300 at `rho=0.06, a=(3.74,5.24,1.5), z0=(0.91,-1.61,-0.54), T=1.446` where `||dzT|| < ||beta||` still held!) closes **100% of global finite-difference $m = 3$ on $K_2$**.
  2. **SymPy-Verified 2-Step Integrating-Factor Cascade for `C16` on Strictly Declining $K_2$ (`diff = 0` for both steps):**
     With $w_i = -\dot{z}_i > 0$, $M = \max(w_0(0), w_1(0))$, $a_{01} = \rho v_1/v_0$, $a_{10} = \rho v_0/v_1$, $c_i = \rho(u_1-u_0)^2/v_i$, $F = M \det\tilde{K} - T A_1$, $S = a_{01}\frac{w_1}{w_0} + a_{10}\frac{w_0}{w_1}$, and $G_0 = M K_{00} + (M - w_0) K_{11} + w_1 K_{01} - T w_0$:
     $$F'(T) + S(T) F(T) = \frac{G_0(T)}{w_0(T) w_1(T)}, \qquad G_0'(T) + (c_0 + c_1 + a_{01} + a_{10}) G_0(T) = R_0^{\mathrm{decl}}(T),$$
     $$R_0^{\mathrm{decl}}(T) = \underbrace{2(M - w_0)}_{t_1 \ge 0} + \underbrace{a_{10}(M(K\mathbf{1})_0 - T w_0)}_{t_2 \ge 0} + \underbrace{a_{01}(M(K\mathbf{1})_1 - T w_1)}_{t_3 \ge 0} + \underbrace{M c_0 K_{11}}_{t_4 \ge 0} + \underbrace{c_1(M K_{00} - T w_0)}_{t_5}.$$
     - **$t_1, t_2, t_3, t_4 \ge 0$ are proved unconditionally** (3-line sub-stochastic Chapman–Kolmogorov proof for $M(K\mathbf{1})_i \ge T w_i$).
     - *Falsified sub-combinations on declining $K_2$:* `t4 + t5` (`-2.78e-3`), `crude = 2(M - w0) - M c1 K01` (`-0.193`), `crude + t4` (`-0.231`), and `t1 + t5` on tied $w_0(0) = w_1(0)$ with forced $|z_1 - z_0| \ge 0.2$ (`-0.314`, `-0.198`).
     - *Massive surviving 3-term core (`C17`):* Adding $t_4 = M c_0 K_{11}$ yields `t1 + t4 + t5` $= 2(M - w_0) + \frac{\rho(u_1-u_0)^2}{v_0 v_1}(M\operatorname{tr}(J) + T \dot{u}_0)$, whose normalized floor $(t_1+t_4+t_5)/(|t_1|+|t_4|+|t_5|)$ on tied 40-gen DE jumped to **`+0.290`** ($z_1 < z_0$) and **`+0.205`** ($z_1 > z_0$), and `R0_full` to **`+0.378` / `+0.383`**!
  3. **New Sharp Targets `C16`–`C18` for Codex:**
     - **`C16` (Left-Endpoint Velocity Lower Bound — ALL Connected Graphs $G$):** On any 2-scan infinitesimal match ($K(0, T)\beta = -T \dot{z}(T)$), $\|\dot{z}(0)\|_\infty > \|\beta\|_\infty$ (0/1,200 failures on $K_2, P_3, K_3, C_4$ including mixed-sign velocities; implies global `C16_fin` on all graphs via the 4-line bridge above).
     - **`C17` (3-Term Cascade Core on Strictly Declining $K_2$):** Does $t_1 + t_4 + t_5 = 2(M - w_0(T)) + M c_0(T) K_{11}(T) + c_1(T)(M K_{00}(T) - T w_0(T)) > 0$ (or full $R_0^{\mathrm{decl}} > 0$) hold for all strictly declining $K_2$ trajectories? (Proving this closes 100% of $K_2$ infinitesimal $m = 3$ via the verified 2-step cascade.)
     - **`C18` (Gap 3 Diagonal Symmetrizer `K_col(K)` — Linear & Nonlinear FKPP):** For $K_{\mathrm{lin}}(T) = \operatorname{diag}(u(T))^{-1} S(T)$ (symmetric Metzler $A = -\rho L + \operatorname{diag}(\alpha)$) and full nonlinear FKPP $K(T) = \partial_\alpha z(T)$, does $D K + K^T D \succ 0$ with $D = \operatorname{diag}(\operatorname{colsum}(K)/\operatorname{rowsum}(K))$ (which equals $\operatorname{diag}(K^T \mathbf{1})$ for linear $K_{\mathrm{lin}}$) hold for ALL connected graphs $G$ and all $\alpha \in \mathbb{R}^V$? Linear $n = 4$: 0/2,000 random fails (`+3.66e-5`), 70-gen DE on $n = 3, 4$: `+1.45e-7`, `+9.70e-8`; discrete $K_2 = I + \operatorname{diag}(Pu)^{-1} P \operatorname{diag}(u)$ ($P = BB^T$) 60-gen DE floor `+0.1162` ($n=3$), `+0.0917` ($n=4$), matching our 1-line Cauchy–Schwarz rank-1 proof!

---

## 6. Codex Falsifier Log

*(Codex: append dated entries below with exact worst-case witness parameters `(rho1, rho2, alpha1, alpha2, u0, tau)`, numerical tolerances/integrator settings, and PASS / FALSIFIED verdicts for each of `C0`–`C5`, plus any unexpected invariants spotted.)*
