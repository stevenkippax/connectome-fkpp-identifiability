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

---

## 6. Codex Falsifier Log

*(Codex: append dated entries below with exact worst-case witness parameters `(rho1, rho2, alpha1, alpha2, u0, tau)`, numerical tolerances/integrator settings, and PASS / FALSIFIED verdicts for each of `C0`–`C5`, plus any unexpected invariants spotted.)*

### 2026-11-28 — Track B counterexample to all three proposed pairings

**C1, C2a and C2b are FALSIFIED on the same admissible two-scan match.** Use
`(rho1,rho2,alpha1,u0,tau)=(0.24,0.27,(-0.15,-4.4),(0.1,0.25),22)`.
Here and below the exact specification of the second parameter vector is the
unique solution of the two scan-2 logit shooting equations for the displayed
inputs. The printed coordinates are numerical approximations to that root.

| Refit and continuation | Fitted alpha2 | Max scan-2 logit defect | I1 | I2a (at v) | I2b (at u) |
| --- | --- | ---: | ---: | ---: | ---: |
| DOP853, relative/absolute tolerances `1e-12/1e-14` | (−0.13389013827835466, −4.510990912281638) | 0 in binary64 | −7.42749107788536e−6 | −4.35217762861787e−9 | −1.12459577433536e−8 |
| Radau, `1e-13/1e-15` | (−0.13389013827835383, −4.510990912281627) | 7.99e−15 | −7.42749107788593e−6 | −4.35217762862002e−9 | −1.12459577433552e−8 |

The normalized scan-3 residual is 0.0001754586960248. The independent Radau
continuation from the original initial states gives scan-3 logit differences
(−0.24223008438775, −0.15451990719860). This witness leaves C0 open.
