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

### 2026-11-28 — Full falsification run

**PASS** means the specified search found no counterexample. The zero-count
statements below concern sign-bracketed crossings. Tangencies, crossings
between mesh points and behavior beyond the last integration time remain open.

| Candidate | Verdict | Reproducible margin or obstruction |
| --- | --- | --- |
| C0, three-scan injectivity | **PASS** | `boundary-saturation` gave the smallest resolved $R_3$. Its base-10 logarithm was −21722.01876561534 and −21722.01876561550 on independent refits. Both scan-3 logit differences were positive, approximately (0.0182975924, 0.0205200759). |
| C1, $I_1>0$ | **FALSIFIED** | `pairing` gave −7.42749108e−6. The two-method results appear above. |
| C2a, $I_{2a}>0$ | **FALSIFIED** | `pairing` gave −4.35217763e−9 using $f(v)$. |
| C2b, $I_{2b}>0$ | **FALSIFIED** | `pairing` gave −1.12459577e−8 using $f(u)$. There is also a finite pair with opposite signs for $I_{2a}$ and $I_{2b}$, recorded below. |
| C3a, nonzero scan-2 velocity jump | **PASS** | The smallest resolved norm was $2.91647412\times10^{-869}$ on the stiff complementary match. |
| C3b, nonzero constrained velocity derivative at scan 2 | **PASS** | The same match gave $2.91939010\times10^{-866}$. |
| C4a, exclusion of interior coordinate zeros | **FALSIFIED** | On `triple-forcing`, $v_1-u_1$ and $y_1$ each cross twice inside $(0,1)$. On `pairing`, they cross again after scan 2 at separate times. Their post-scan vector-zero searches **PASS**. |
| C4b, monotone or at-most-one-change forcing | **FALSIFIED** | Three sign changes in $g_1$ on `triple-forcing`, three in $g_0$ after swapping nodes, and two in $g_0-g_1$ on `forcing-contrast`. These were also the largest counts observed when every forcing was followed to $t=1001$. |
| C5a, fixed coordinate ordering or obligatory coordinatewise reversal at the first two matches | **FALSIFIED** | Both jumps decrease on `parallel-jump` and increase on its reflection. On `asymmetric` the second coordinate stays negative at both scans. The projected jump below stayed strictly negative. The literal conditional involving three exact matches had no qualifying witness. |
| C5b, one fixed sign for the spread difference or either signed node area | **FALSIFIED** | The spread changes sign across `asymmetric` and `parallel-jump`. Both node areas change sign under reflection. A different signed integral was strictly positive in every matched run. |

#### Witness parameters

The cases use $w=1$ and scan times $(0,1,1+\tau)$. Pass a selector to `replay --only` to refit its second rate vector. Values below are tightened fits unless the arbitrary-precision check is specified. The exact root convention from the pairing table applies throughout.

| Selector | $(\rho_1,\rho_2)$ | $\alpha_1$ | $\alpha_2$ | $u(0)$ | $\tau$ |
| --- | --- | --- | --- | --- | ---: |
| `pairing` | (0.24, 0.27) | (−0.15, −4.4) | (−0.13389013827835383, −4.510990912281627) | (0.1, 0.25) | 22 |
| `opt-best-I2b` (DE finalists) | (0.03511403391037206, 0.9573640390954575) | (−0.27135385707212945, −3.9819110480068565) | (0.16377016804494204, −5.625767460362127) | (0.2938388857747444, 0.7106296168222452) | 11.125911078866638 |
| `boundary-saturation` | (0.1, 0.101) | (49.95, 49.99) | (49.949655278290635, 49.99051321090476) | (0.3, 0.4) | 1000 |
| `symmetric` mode, stiff case | (999.999, 1000) | (0, 0) | $(b,-b)$, $b=-8.2531652076284215026911521371998925\times10^{-869}$ | (0.3, 0.7) | 1 |
| `triple-forcing` | (0.0025, 0.0035) | (11.2, 6.7) | (11.25610966233128, 6.699005538259422) | (0.8, 0.575) | 0.34 |
| `triple-forcing-swapped` | (0.0025, 0.0035) | (6.7, 11.2) | (6.699005538259415, 11.256109662331284) | (0.575, 0.8) | 0.34 |
| `forcing-contrast` | (100, 100.1) | (38, −44) | (38.0381601457794, −44.04384026782024) | (0.22, 0.65) | 0.001 |
| `asymmetric` | (0.31, 1.07) | (2.2, −0.7) | (5.284655523211965, −3.355539892742306) | (0.64, 0.19) | 0.65 |
| `parallel-jump` | (0.2, 0.5) | (0.75, −0.28) | (1.5073323842454218, −1.1288146173694547) | (0.7, 0.2) | 0.7 |
| `parallel-reflected` | (0.2, 0.5) | (−0.75, 0.28) | (−1.5073323842454263, 1.1288146173694644) | (0.3, 0.8) | 0.7 |
| `near-exclusion-uniform` | (0.31, 0.311) | (0.6, 0.6) | (0.5999999999653556, 0.6000000000346442) | (0.5, 0.500000012) | 0.001 |

On `opt-best-I2b`, the DOP853 and Radau fits had scan-2 logit defects of $4.45\times10^{-16}$ and $6.22\times10^{-15}$ or less. In the same order, $I_{2b}$ was −0.001374947514501171 and −0.001374947514501205. Both replays gave $I_1=+0.297020674138$ and $I_{2a}=+0.00315944017791$. The sign of one finite pairing can therefore differ from the other at the same state pair and time.

#### Third-scan and transversality near-misses

On `boundary-saturation`, $R_3\simeq9.5771\times10^{-21723}$. Directly subtracting binary64 occupancies gives zero. The first method used DOP853 for the shot and Radau for the long tail at `1e-12/1e-14`. The second used Radau throughout at `1e-13/1e-15`. Their scan-2 logit defects were $2.14\times10^{-14}$ and $7.82\times10^{-14}$ or less. Independent continuations from the original initial conditions reproduced both scan-3 logit differences within $7\times10^{-12}$ of the paired restart.

The stiff complementary witness relaxes toward an interior state and has initial speed $\sqrt{2}\,(0.4)(999.999)$. Refitting the scalar response $d(t)=d(0)e^{-2\rho t}+a q(t)$, where $d=u_0-1/2$, gives the following positive distances. The signed first-coordinate scan-3 residual is $-1.03164565095355\times10^{-872}$.

| Check | $R_3$ | $\lVert\Delta\dot u(1)\rVert_2$ | $\lVert\dot y(1)\rVert_2$ |
| --- | ---: | ---: | ---: |
| Scaled DOP853, `1e-12/1e-14` | 2.57911670321343e−872 | 2.91647411186417e−869 | 2.91939010188143e−866 |
| Scaled Radau, `1e-13/1e-15` | 2.57911670650059e−872 | 2.91647411555873e−869 | 2.91939010189235e−866 |
| Closed complementary flow, 1800 and 2000 decimal digits | 2.57911670650059e−872 | 2.91647411555873e−869 | 2.91939010189235e−866 |

The scalar ODE retains the exponential scale in arbitrary precision outside its double-precision $q$ solve. The term lost to rate underflow inside that solve is bounded by $4.13\times10^{-873}$. The independent closed-form shots agreed to 45 reported digits.

#### Crossing and integral measurements

- **C4a.** On `triple-forcing`, the two $Δu_1$ crossings occur at approximately 0.227399 and 0.632117. The two $y_1$ crossings occur at 0.244447 and 0.537974. At times (0.18, 0.38, 0.75), both integrators give $Δu_1=(-1.00384\times10^{-7},+3.79651\times10^{-8},-9.6838\times10^{-10})$ and $y_1=(-1.18450\times10^{-4},+2.35640\times10^{-5},-1.93554\times10^{-6})$ to the precision shown. On `pairing` the post-scan crossings are 8.740311 and 8.977511, respectively, in both replays. The largest observed per-coordinate counts were **2 before and 1 after** scan 2 for each kind of difference. Neither joint vector met the local root-search criterion in the guarded interior.
- **C4b.** On `triple-forcing`, $g_1$ has signs $(−,+,−,+)$ at $t=(0.03,0.18,0.50,0.95)$ with values $(−0.0346196,+0.0101370,−0.00560220,+0.00247785)$ in both replays. The crossing times are 0.081840, 0.300241 and 0.794794. Swapping the nodes gives the same signs in $g_0$. On `forcing-contrast`, $g_0-g_1$ at $t=(0.04,0.15,0.9)$ takes values $(+1.307912\times10^{-3},-1.448836\times10^{-5},+2.552254\times10^{-6})$ in both replays. The two crossings are near 0.061213 and 0.627492.
- **C5a.** Write $J_k=\Delta\dot z(t_k)$. On `parallel-jump`, $J_1=(0.04304667,0.08868538)$ and $J_2=(-0.03781880,-0.05392761)$. Reflection negates both vectors. On `asymmetric`, $J_1=(1.600281,-0.433318)$ and $J_2=(-0.551118,-0.153823)$. The cross-scan dot product is −0.815288533 in both replays, versus +6.61183e−6 and +6.61184e−6 on `forcing-contrast`.
- **C5b.** All quantities use $v-u$ orientation. The two independent replays, with separate adaptive quadratures, gave the following values to the digits shown.

| Match | $\int[(v_0-v_1)^2-(u_0-u_1)^2]\,dt$ | $\int(v_0-u_0)\,dt$ | $\int(v_1-u_1)\,dt$ |
| --- | ---: | ---: | ---: |
| `asymmetric` | +0.0309470535870 | +0.0295514157039 | +0.0019235538572 |
| `parallel-jump` | −0.0006287549396 | +0.0013550535082 | +0.0019843968479 |
| `parallel-reflected` | −0.0006287549396 | −0.0013550535082 | −0.0019843968479 |

#### Quantities that kept a strict sign

Write $F_j(x)=-\rho_j Lx+\alpha_j\odot p(x)$ and $D=F_2-F_1$. A signed integral involving both trajectories was **positive on all 96 accepted two-scan matches**. With all integrals taken from 0 to 1, its two evaluations were

$$
B=\int [D(u)\cdot F_2(u)-D(v)\cdot F_1(v)]\,dt
=\int [\|D(u)\|_2^2+\|D(v)\|_2^2]\,dt .
$$

The equality uses the common endpoints and the fact that $D$ is a gradient, so its line integral is the same on both paths. This yields nonnegativity directly and strict positivity whenever either path visits a point with $D\ne0$. On `pairing`, both expressions give $1.75228197995\times10^{-4}$. The smallest value was on `near-exclusion-uniform`, where the direct integral was $1.00412781\times10^{-23}$ with DOP853 and $1.00412860\times10^{-23}$ with Radau. The largest relative disagreement between the signed integral and the squared expression in the 96-pair sweep was $1.26\times10^{-6}$, on that smallest case. The functional uses the first two scans.

A second strict sign uses only matched endpoints. Put $\Delta f=f(u(1))-f(u(0))$. The independently computed jump differences gave
$(J_2-J_1)\cdot\Delta f<0$ on all 96 matches. At common states the equation gives the identity
$(J_2-J_1)\cdot\Delta f=-(\rho_2-\rho_1)\|\Delta f\|_2^2$.
The closest measured projection to zero was $-9.83783225405\times10^{-19}$ with both solvers on `near-exclusion-uniform`. The right-hand side was $-9.83786538355\times10^{-19}$.

For a single admissible trajectory there is also an exact strict sign. The potential
$V(x)=\rho(x_0-x_1)^2/2-\sum_i\alpha_i(x_i^2/2-x_i^3/3)$ satisfies
$\dot V=-\|F(x)\|_2^2$. At the initial state this derivative was strictly negative on all 132 paths. The same sign follows from the measured initial speed for every accepted optimizer evaluation. The closest value to zero was $-4.84826436\times10^{-14}$. This diagnostic also covers the base trajectories whose bounded second shot failed.

#### Search coverage and reproduction

- Seed **20261128**. The main differential-evolution search ran two independent populations for each of six objectives in a moderate state-coordinate chart. It scored 3,087 of 3,780 evaluations using DOP853 at `1e-12/1e-14`. Its objectives were the three angular pairing margins, normalized $R_3$, and both normalized jump norms. A small-state linear model supplied additional long-tail seeds for nonlinear replay.
- A separate least-squares search used six starts for each of the vector residuals $\Delta u(1+\tau)$, $\Delta\dot u(1)$, $\dot y(1)$ and $y(1+\tau)$. It made 2,285 objective evaluations across those 24 searches, including finite-difference steps. In this supplemental search the initial speed was at least 0.025, the initial heterogeneity measure at least 0.12, and the observed scan-2 and scan-3 wall distance at least 0.02 for a point to qualify. The smallest admissible **raw vector norms** were $1.25420\times10^{-4}$, $3.50271\times10^{-4}$, $2.71473\times10^{-4}$ and $9.88566\times10^{-5}$, respectively. No admissible vector reached the $10^{-8}$ replay threshold.
- The full-box sweep followed **132 base trajectories** covering 47 fixed cases, 60 stratified samples, nine targeted witnesses or corners and 16 optimizer finalists. There were **96 accepted finite matches**, with 58 detected base-trajectory rank reversals across the 132 cases. The remaining 36 bounded shooting attempts reached a rate boundary with a scan-2 defect above tolerance. They contribute single-trajectory data only. The sweep included the $10^{-3}$ diffusion gap near both ends of the box, ratios $10^3$ and $10^6$, $\alpha$ components of both signs up to magnitude 50, initial occupancy boundaries $10^{-5}$ and $1-10^{-5}$, and $\tau$ from $10^{-3}$ to $10^3$. All cases passed both requested initial exclusion filters. A separate forcing survey extended every case to $t=1001$.
- The logit solver keeps the within-trajectory logit gap as a state. It differentiates the scan-2 shooting equations and restarts constrained sensitivities and paired differences from the matched scan. Witness replays also integrate both original initial-value problems to scan 3. A raw floating-point zero at an occupancy wall, a fitted parameter at its bound with a missed second scan, or a small product near cancellation was never sufficient for a falsification. For example, on the single-trajectory complementary low-wall corner the forcing was at the cancellation floor under the two solvers. Its pairing magnitude was unresolved.
- The broad runs used the public branch in an ephemeral Binder CPU runtime with Python 3.10.22, NumPy 2.2.2 and SciPy 1.15.3. Independent local replays used SciPy 1.15.3 and NumPy 2.1.3. Install NumPy, SciPy and mpmath to reproduce. From the repository root, run the following commands. JSONL includes both solver defects and signed measurements. Add repeated `--only` selectors from the witness table for further replays.

```sh
python scripts/falsify_k2_two_rho.py search --generations 8 --population 5 > /tmp/k2-de.jsonl
python scripts/falsify_k2_two_rho.py roots
python scripts/falsify_k2_two_rho.py sweep --finalists /tmp/k2-de.jsonl
python scripts/falsify_k2_two_rho.py horizons --finalists /tmp/k2-de.jsonl
python scripts/falsify_k2_two_rho.py replay --only pairing --only triple-forcing --method DOP853
python scripts/falsify_k2_two_rho.py replay --only pairing --only triple-forcing --method Radau --rtol 1e-13 --atol 1e-15
python scripts/falsify_k2_two_rho.py symmetric
```

### 2026-11-28 — Signed work on two consecutive intervals

**FALSIFIED** for the proposed obstruction “a genuine match at scans 1 and 2 forces the signed-work equality to fail on every later interval $[1,1+\tau]$.” The same pair satisfies the equality again at two different later times. **C0 remains open.** The state vectors differ at both times.

Let $\Delta\rho=\rho_2-\rho_1$, $\Delta\alpha=\alpha_2-\alpha_1$ and
$$
H(x)=-\tfrac12\Delta\rho(x_0-x_1)^2
+\sum_{i=0}^1\Delta\alpha_i(x_i^2/2-x_i^3/3),\qquad
Q(t)=H(v(t))-H(u(t)).
$$
Write $B$ for the signed work and $S$ for the sum of squares defined above. On *any* interval $[a,b]$, the chain rule gives $S-B=Q(b)-Q(a)$. The first two scans match in both coordinates, so $Q(0)=Q(1)=0$. The second equality asks for $Q(1+\tau)=0$. At a genuine state match $Q'=\|F_2-F_1\|^2\ge0$, so the upward crossing below also tests the version that adds the necessary slope sign.

**Reproducible pair.** Set $(\rho_1,\rho_2,\alpha_1,u(0))=(0.0025,0.0077,(6,0.32),(0.05,0.18))$. Define $\alpha_2$ by the unique scan-2 shot. Its first 31 decimal places are $(6.0143296242714136000905755774001,\ 0.3107430171756265377496465219260)$, and the shared scan-2 state is approximately $(0.954728161161060,0.232912352538527)$. Initial speed is $0.289155014264$ and initial heterogeneity is $5.81$. For each row, define $\tau$ by the sign-bracketed root of $Q(1+\tau)$ in the indicated elapsed-time bracket. All state differences use $v-u$.

| Crossing | Elapsed bracket and $Q$ at its ends | $\tau$ | $Q'(1+\tau)$ | $v(1+\tau)-u(1+\tau)$ | State-gap norm |
| --- | --- | ---: | ---: | --- | ---: |
| Downward | $[4.5,5.3]$, $(+6.22222659014\,10^{-7},-5.49100873318\,10^{-7})$ | 4.8689029342407055321 | $-1.498293379996\,10^{-6}$ | $(-0.0003514129120821,+0.0049824265775673)$ | 0.00499480386357930 |
| Upward | $[11.8,13.2]$, $(-7.60232735141\,10^{-9},+3.08057310494\,10^{-8})$ | 11.947607909568582023 | $+4.780302921082\,10^{-8}$ | $(-0.0000577529785402,+0.0000862259963412)$ | 0.000103780195486910 |

**Two independent refits and quadratures.** All first-interval evaluations gave $B_{01},S_{01}=1.20503321128\,10^{-5}$ to the digits shown. Each row below gives the separately integrated second-interval values and the integrated signed defects on both intervals. Neither quadrature uses $H$.

| Solver, relative/absolute tolerance | Crossing | $\tau$ | $B_{12}$ | $S_{12}$ | $(B-S)_{01}$ | $(B-S)_{12}$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DOP853, `1e-12/1e-14` | Down | 4.86890293424165 | 0.000105822858869456 | 0.000105822858869453 | $-1.55\,10^{-18}$ | $+3.18\,10^{-18}$ |
| Radau, `1e-13/1e-15` | Down | 4.86890293424288 | 0.000105822858869475 | 0.000105822858869474 | $-4.60\,10^{-18}$ | $+1.08\,10^{-18}$ |
| DOP853, `1e-12/1e-14` | Up | 11.94760790957393 | 0.000125680296166194 | 0.000125680296166200 | $-1.55\,10^{-18}$ | $-5.94\,10^{-18}$ |
| Radau, `1e-13/1e-15` | Up | 11.94760790958259 | 0.000125680296166210 | 0.000125680296166209 | $-4.60\,10^{-18}$ | $+8.20\,10^{-19}$ |

The largest scan-2 logit shooting defect was $1.78\,10^{-15}$. Reintegrating each original initial-value problem to scan 3 independently reproduced both roots within $1.6\,10^{-11}$ of the physical-coordinate Taylor calculations. The independent Taylor solver refitted the rates using decimal inputs, measured a scan-2 occupancy defect below $5\,10^{-55}$, and reproduced the endpoint gaps and signed brackets. The opposite signs at the bracket endpoints provide the continuity check for each scalar crossing.

The original 96 accepted shots had no resolved post-match sign reversal on their sampled grids. A separate four-population differential-evolution search scored 6,990 of 10,836 evaluations. It minimized $Q/(\|\overline D\|\,\|v-u\|)$, where $\overline D$ is the average of $\nabla H$ on the straight segment between the terminal states. Population 3 reached $-0.3552640$. Rounding its input diffusion, growth and occupancy parameters produced the pair above. The upward crossing leaves a signed transverse displacement of $-0.000103780195486910$ in the orientation $\det(\overline D,v-u)/\|\overline D\|$. A genuine third match would also have to eliminate that displacement.

```sh
python scripts/falsify_k2_two_interval.py optimize --seed 4032026 --generations 42 --population 9
python scripts/falsify_k2_two_interval.py replay --only level-return --bracket 4.5 5.3 --method DOP853
python scripts/falsify_k2_two_interval.py replay --only level-return --bracket 11.8 13.2 --method Radau --rtol 1e-13 --atol 1e-15
python scripts/falsify_k2_level_precision.py --witness post --bracket 4.5 5.3 --dps 65
python scripts/falsify_k2_level_precision.py --witness post --bracket 11.8 13.2 --dps 40
```

### 2026-11-28 — Track A’s weighted infinitesimal pairing

**C1′ is FALSIFIED**, including in the remaining ordered-positive-$\beta$ case identified by Track A. Put $h=\alpha'(\rho)$, $p_i=u_i(1-u_i)$ and $H_{\rm force}=\operatorname{diag}(p)(h-f(u))$. This uses the vector forcing of the sensitivity equation. The scalar potential in the preceding entry is a different function.

Use $\rho=0.0025$, $\alpha=(6,0.32)$, $u(0)=(0.05,0.18)$ and $\tau=6$, so the tested time is $t=7$. For a finite comparison use $\rho_2=0.0077$ and the unique $\alpha_2$ from the preceding entry. At $t=7$, the tightened physical solve gives $h=(2.73682927236112,-1.76886875482922)$, $y=(-0.05446764329238,0.84961158166594)$ and $H_{\rm force}=(-0.31714588550908,-0.06588375619976)$.

| Solver | Physical sensitivities from $t=0$, $\langle y,H_{\rm force}\rangle$ | Logit sensitivities restarted at the scan-2 match |
| --- | ---: | ---: |
| DOP853, `1e-12/1e-14` | −0.0387014133474185 | −0.0387014133474176 |
| Radau, `1e-13/1e-15` | −0.0387014133474171 | −0.0387014133474072 |

An independent 43-digit physical-coordinate Taylor calculation refitted $\alpha(\rho\pm h_\rho)$ to the original scan-2 target for each step. The centered differences at $h_\rho=10^{-4},10^{-5},10^{-6},10^{-7}$ gave −0.0387014399276, −0.0387014136132, −0.0387014133501 and −0.0387014133474. The largest scan-2 occupancy defect was $2.25\,10^{-44}$ or less.

Under particle-hole reflection and node exchange the pairing is unchanged. Now $\alpha=(-0.32,-6)$, $u(0)=(0.82,0.95)$, and $\beta=\rho h-\alpha=(0.3244221718871,5.9931579268191)$. The first forcing component crosses upward at absolute time $t=5.44849235226505$. Its values at 5.44 and 5.45 are $-5.2181053\,10^{-4}$ and $+9.2447099\,10^{-5}$. The second component stayed positive on the 601-point grid on $[1,7]$, with sampled minimum 0.317145885509. At the later upward crossing of $y_0$, DOP853 gives $t=13.7383647834534$, $y_1=+0.00878989030723808$, and Radau gives $t=13.7383647834554$, $y_1=+0.00878989030724120$. These data rule out the weighted pairing as a global sign argument. The nonvanishing of the joint sensitivity and finite C0 remain open in this case.

Run `python scripts/falsify_k2_weighted_pairing.py` from the repository root to reproduce the two sensitivity calculations, both ordered-case event searches and the Taylor differences. The precise conjecture appears in [Track A’s first prover pass](https://github.com/stevenkippax/connectome-fkpp-identifiability/blob/713d4cc6774c0e0e5353c4a2b2ec0612417b2510/RESEARCH_BOARD.md#5-antigravity-prover-log).

### 2026-11-28 — Phase intersections and the third-scan residual

**FALSIFIED** for the stronger geometric claim that the paths cannot meet again in the phase plane. Both pairs below start together and match at $t=1$. Each later intersection occurs at *different* elapsed times $t_u,t_v$ after scan 2. DOP853 and Radau independently refitted and located both crossings. The nonzero clock lags preserve the distinction from C0.

| $(\rho_1,\rho_2)$ | $\alpha_1$ | Fitted $\alpha_2$ | $u(0)$ | $(t_u,t_v)$ | $t_v-t_u$ | Shared state |
| --- | --- | --- | --- | --- | ---: | --- |
| $(0.035,0.13)$ | $(0.65,-0.9)$ | $(0.558132899919,-0.813195381039)$ | $(0.28,0.69)$ | $(2.17842628821,4.08906619645)$ | $+1.91063990824$ | $(0.739511247534,0.126708283023)$ |
| $(0.02,0.06)$ | $(0.6,-0.4)$ | $(0.521376531092,-0.318719266105)$ | $(0.24,0.76)$ | $(5.01803532996,8.78229944444)$ | $+3.76426411449$ | $(0.907437596878,0.236273560586)$ |

In the 36-case search to elapsed time 24, 33 cases gave accepted scan-2 shots with both integrators. The scaled tangent determinants at the two later intersections were $+0.286573$ and $-0.352386$. For the smaller lag, the two independent estimates were $1.91063990823184$ and $1.91063990823997$. Both fall inside the local numerical lag bracket $[1.9106398286,1.9106399879]$. This finite mesh filters nearly parallel paths and can miss tangencies. A separate planar winding search made 3,957 boundary evaluations over 66 two-parameter rectangles for the synchronous residual $v(1+\tau)-u(1+\tau)$. It returned zero sampled winding on 61 and rejected five boundaries. Zero winding is compatible with zeros of opposite index.

```sh
python scripts/falsify_k2_async_intersections.py --seed 20261128 --samples 144 --horizon 24 --random-count 9 --method both
python scripts/falsify_k2_degree.py --random-slices 60 --edge-samples 8 --refine-levels 2
```

### 2026-11-28 — Following the upward crossing and testing fixed-scan projections

On the `level-return` family, 253 one-parameter shooting studies produced 185 resolved upward potential crossings. All had negative transverse displacement $W=\det(\overline D,v-u)/\|\overline D\|$. The closest observed approach had $\alpha_{1,0}=5.25$ (all other inputs as in `level-return`), $\tau=22.28916622306$ and $Q'=+2.6450\,10^{-11}$. Independent DOP853 and Radau runs from the original initial state gave $W=-6.687456497326\,10^{-6}$ and $-6.687456497281\,10^{-6}$. A separate fold at $u_0(0)\approx0.112723554035$, $\tau\approx3.876648751869$ had $Q=Q'=0$ numerically and retained an occupancy gap of 0.00126309. Five nearly saturated upward events were excluded from the signed count. These continuations leave C0 open.

A direct search for self-intersections of $\gamma(\rho)=z_{\rho,\alpha(\rho)}(1+\tau)$ covered 148 fixed pairs of scan states, 5,599 accepted scan-2 shots and 1,184 sampled prediction curves. No disjoint chords crossed in the sampled curves. **FALSIFIED** for the stronger proposal that some fixed linear projection of terminal logits orders the whole curve, even when its direction may depend on the two snapshots and $\tau$.

For that witness fix $u(0)=(0.94,0.05)$, $u(1)=(0.033,0.16)$ and $\tau=50$. All growth rates below come from refitting these same two observations. For each pair take the secant $\gamma(\rho_2)-\gamma(\rho_1)$.

| $(\rho_1,\rho_2)$ | $\alpha(\rho_1)$ | $\alpha(\rho_2)$ | Secant from the original initial states | Angle |
| --- | --- | --- | --- | ---: |
| $(0.48,0.55)$ | $(-5.533457478,0.004242692)$ | $(-5.531062423,-0.052041644)$ | $(-5.4840790963,-5.6283663104)$ | −134.256096785° |
| $(0.10,0.12)$ | $(-5.906971433,0.804165521)$ | $(-5.869864744,0.728816952)$ | $(+0.1441679992,-0.3226581292)$ | −65.924264754° |
| $(10.5,12)$ | $(-42.198898322,9.475036663)$ | $(-48.107119286,10.959415857)$ | $(+0.0996909654,+0.1062581857)$ | +46.826404971° |

The minimum arc containing all three secant directions was 181.082501756004° with DOP853 (`1e-12/1e-14`) and 181.082501755999° with Radau (`1e-13/1e-15`). A monotone linear projection would put all three in one closed semicircle. This rules out a linear ordering in logit coordinates for these data. An injective plane curve can have these three directions.

```sh
python scripts/falsify_k2_level_continuation.py --steps 16 --horizon 24 --samples 192
python scripts/falsify_k2_scan_curve.py --count 145 --rho-count 42 --rho-max 18 --taus .05 .2 .6 1 2 4 8 16
python scripts/falsify_k2_scan_curve.py --projection-witness
```

### 2026-11-28 — Antigravity handoff on the coordinatewise and collinearity tests

**C6a and C6b PASS the present search.** Let $d=\operatorname{diag}(p)(\alpha'-f)$ and $D=F_2-F_1$. C6a asks whether $\max_i y_i d_i>0$. C6b asks whether at least one product $(v_i-u_i)D_i(x)$ is positive, testing $x=u$, $x=v$ and the disjunction of both endpoint tests. Each of the three finite versions survived. A proof of the finite disjunction would exclude a third match directly. C6a alone would establish local regularity of the prediction curve.

The 133 base trajectories in the time-grid search included 97 accepted finite matches. The independent global searches scored 2,536 of 3,528 evaluations. Four additional time-trace sweeps scored 1,750 of 1,800 cases in fast/slow growth, mixed growth with rank reversal, and comparable-rate regimes. Of those 1,750, 1,436 reversed node rank and 573 reversed the ordering of the two logit velocities. The physical time-trace search stops at a $10^{-8}$ wall layer. The logit sweep retains boundary cases.

The closest resolved **angular** approach in the switch sweeps used $(\rho_1,\rho_2)=(0.004913307809560119,0.005913307809560119)$, $\alpha_1=(17.49924015171119,0.1149698623276687)$, $u(0)=(0.000010129990980873921,0.09102461716273302)$ and $\tau=11.974249002871142$. The unique fitted $\alpha_2$ is approximately $(17.43869593610399,0.11101306373098)$. The two unreset infinitesimal products were $(+0.02247966575824,-0.82771861085523)$, so the negative sum from C1′ coexists with a strictly positive maximum. Each angular score divides a component product by the two corresponding vector norms.

| Solver | C6a angular maximum | Raw C6a maximum | Raw C6b at $u$ | Raw C6b at $v$ |
| --- | ---: | ---: | ---: | ---: |
| DOP853, `1e-12/1e-14` | 0.01149384412113 | 0.0224796657582400 | $2.234993934699\,10^{-8}$ | $2.233520316893\,10^{-8}$ |
| Radau, `1e-13/1e-15` | 0.01149384412115 | 0.0224796657582404 | $2.234993934695\,10^{-8}$ | $2.233520316888\,10^{-8}$ |

One apparent C6a failure on the stiff complementary trajectory was a numerical artifact. At $\rho=40$, $\alpha=(39,-39)$, $u(0)=(0.12,0.88)$ and $\tau=2.077230769230769$, the floating-point sweep gave $-8.79\,10^{-27}$. The scalar Riccati solution differentiated at 95 and 150 decimal digits gave $y_0=-3.135779420704\,10^{-39}$, $d_0=-2.790843684426\,10^{-37}$ and **both** products $+8.751470192026\,10^{-76}$. All 213 times on that trajectory tested positive at both working precisions. The finite $\rho_2=90$ shot for this corner exceeded the campaign’s rate bound and contributes no finite verdict.

**C7a is FALSIFIED in the strict same-sign rescaled-rate regime.** Put $\delta=(\rho_1/\rho_2)\alpha_2-\alpha_1$ and $W_{\rm col}=\delta_1\dot z^{(1)}_0-\delta_0\dot z^{(1)}_1$. The `parallel-jump` witness has $(\rho_1,\rho_2,\alpha_1,u(0))=(0.2,0.5,(0.75,-0.28),(0.7,0.2))$, $\alpha_2\approx(1.50733238424543,-1.12881461736947)$ and $\delta\approx(-0.147067046301829,-0.171525846947786)$. The base logit velocity at scan 2 is $(0.219899208372,0.249924669351)$. From the original initial conditions, $W_{\rm col}$ at elapsed times 2 and 4 is $-0.000518309340683$ and $+0.000668491485092$ with DOP853, and $-0.000518309340689$ and $+0.000668491485086$ with Radau. The respective roots are $\tau=2.66728764744213$ and $2.66728764741702$. The terminal logit gap there is approximately $(-0.197384,-0.235283)$. A collinearity crossing on the base orbit therefore occurs even while both terminal states are distinctly separated. C7b’s geometric and travel-time questions require separate tests.

```sh
python scripts/falsify_k2_max_pairing.py sweep --finalists /tmp/k2-de.jsonl
python scripts/falsify_k2_max_pairing.py optimize --seed 450228 --generations 20 --population 6
for seed in 20261129 20261130 20261131 20261132; do python scripts/falsify_k2_max_pairing.py switches --seed "$seed" --random-count 450; done
python scripts/falsify_k2_max_pairing.py stiff
python scripts/falsify_k2_collinearity.py
```

### 2026-11-28 — Monotone phase intersections and comparison at known times

**C7b geometric separation is FALSIFIED even in strict Regime A.** Take $\rho_1=0.17547888270240236$, $\rho_2=0.610846949612748$, $\alpha_1=(-0.8200660799064746,0.22245347319900513)$ and $u(0)=(0.4118196202660086,0.8596866209374964)$. The scan-2 shot gives $\alpha_2=(-1.740476492567676,1.705637267698548)$ and $\delta=(0.320076891978,0.267527400441)$. The two physical velocities at scan 2 are $(-0.08717294450,-0.05291804964)$ and $(-0.06602836480,-0.03912626180)$. Both trajectories decrease strictly in both coordinates after scan 2.

Both reach the interior point $(0.259493903283,0.774089653364)$. The normalized crossing determinant is 0.02182272079. The times in the table are measured **after** scan 2.

| Independent scan-2 shot and event solve | Time on $u$ | Time on $v$ | Clock lag | Scan-2 logit defect |
| --- | ---: | ---: | ---: | ---: |
| DOP853, `1e-13/1e-15` | 0.628307330467 | 1.247653280189 | +0.619345949721 | $2.23\,10^{-16}$ |
| Radau, `1e-13/1e-15` | 0.628307330450 | 1.247653280130 | +0.619345949681 | $6.67\,10^{-16}$ |

The scout found one such crossing among 75 fitted monotone cases. Reflection $u\mapsto1-u$, $\alpha\mapsto-\alpha$ gives an increasing pair with the same lag. In 54 continuation checkpoints around the original crossing the lag stayed positive. The smallest resolved lag was 0.00477599, at elapsed times 0.01402755 and 0.01880354, approaching the shared scan. The proposed **nonzero clock lag** and C0 both survive this search.

Two separate searches targeted a genuine same-time match. On 283 pairs of scan states, 9,537 fitted rates gave 5,518 samples in 225 stable branches at the all-zero or all-one equilibrium. No nonadjacent chords crossed in the plane of the dominant linearized eigenvalue and the log ratio of its eigenvector components. These quantities describe the asymptotic approach to a boundary. An independent search compared the winding of the finite-time residual around two nested rectangles in the growth parameters. Of 75 slices, 21 resolved both contours and returned zero net winding on the annulus. Eight contours were unresolved, 44 did not pass the bounded-shooting check and two near-uniform slices were excluded. Zero net winding allows zeros of opposite index.

```sh
python scripts/falsify_k2_async_intersections.py --case '{"name":"regime-a-15","rho1":0.17547888270240236,"rho2":0.610846949612748,"alpha1":[-0.8200660799064746,0.22245347319900513],"u0":[0.4118196202660086,0.8596866209374964],"tau":18}' --regime-a --samples 256 --horizon 12 --method both --rtol 1e-13 --atol 1e-15 --state-atol 1e-12
python scripts/falsify_k2_perron_tail.py --count 280 --rho-count 36
python scripts/falsify_k2_equilibrium_winding.py --count 75 --per-edge 8 --depth 3
```

### 2026-11-28 — A stiff third-scan contrast match breaks the signed mean rule

**C8 is FALSIFIED.** Write $A=(\alpha_{1,0}+\alpha_{1,1})/2$, $b=(\alpha_{1,0}-\alpha_{1,1})/2$ and $A_{\rm eq}=\rho_1(f_0(u(0))+f_1(u(0)))/2$. Let $m=(z_0+z_1)/2$ and $c=z_0-z_1$, with $\Delta$ denoting the second trajectory minus the first. The proposal was that at every post-match $\Delta c=0$, the product $(A-A_{\rm eq})\Delta m$ is strictly negative. It survived 37 ordinary and 22 targeted contrast roots before the following positive result.

Take $(\rho_1,\rho_2,u(0),\tau)=(7,7.1,(0.22,0.65),0.01)$, $A=-1$ and $b=2.852640211702494507612778629585866\ldots$. Define $b$ by the contrast root in $[2,3]$ and $\alpha_2$ by the unique scan-2 shot. The contrast brackets have opposite signs, $-2.78353\,10^{-8}$ and $+8.30319\,10^{-9}$, with slope $+5.23642\,10^{-8}$ at the root. Thus $\alpha_1=(A+b,A-b)$, $\alpha_2=(1.8905111106418969866,-3.8963031680432452592)$ and $A-A_{\rm eq}=1.155011655011655\ldots$. The initial physical speed is 5.11661004.

| Independent refit | $b$ | $\Delta m$ | $(A-A_{\rm eq})\Delta m$ | Max scan-2 defect |
| --- | ---: | ---: | ---: | ---: |
| DOP853, `1e-12/1e-14` | 2.852640214598 | $+1.2128636691\,10^{-5}$ | $+1.4008716737\,10^{-5}$ | $5.56\,10^{-15}$ in logits |
| Radau, `1e-13/1e-15` | 2.852640211837 | $+1.2128636675\,10^{-5}$ | $+1.4008716719\,10^{-5}$ | $3.34\,10^{-15}$ in logits |
| Physical Taylor, 67 and 83 working digits | 2.852640211702494508 | $+1.2128636674081\,10^{-5}$ | $+1.4008716717966\,10^{-5}$ | $<1.56\,10^{-63}$ in occupancies |

The scan-3 states are $(0.286979011033982,0.211992836265222)$ and $(0.286981492826994,0.211994862383781)$, a distance of $3.20381850\,10^{-6}$. Unreset integrations from $t=0$ gave absolute contrast defects $4.00\,10^{-15}$ and $2.23\,10^{-16}$ with the two SciPy solvers.

The nonstationary contrast root persists through $A=A_{\rm eq}=-2.155011655011655\ldots$. Here $b=2.1216915972992903591$, $\alpha_2=(-0.00550232763376887,-4.309531438738325)$, the initial speed is 4.98894805, and $\Delta m=+1.17613058585\,10^{-5}$. At offsets $A-A_{\rm eq}=-0.004,+0.004$ the corresponding products are $-4.69990245\,10^{-8}$ and $+4.70914369\,10^{-8}$ on the same branch. The mean gap stays positive across the nine sampled offsets. C0 survives all of these matched-contrast events.

```sh
python scripts/falsify_k2_contrast_slice.py --stiff-lead
python scripts/falsify_k2_contrast_slice.py --stiff-precision 55
python scripts/falsify_k2_contrast_slice.py --stiff-equilibrium-mean --mean-epsilon .004
python scripts/falsify_k2_contrast_slice.py --stiff-precision 55 --stiff-mean-offset=0
```

### 2026-11-28 — Matching the terminal logit mean instead of its contrast

**The dual C8 sign test passes this search.** At a later equality of logit means, let $\Delta c/2$ be the terminal half-contrast gap and $b_{\rm eq}=\rho_1(f_0(u(0))-f_1(u(0)))/2$. All 36 temporal mean crossings on 96 accepted pairs had $(b-b_{\rm eq})\Delta c/2<0$. A separate search used 637 scan-2 fits on 49 fixed-$b$ slices in seven families. All 42 nonstationary mean roots had a negative product. On the seven $b=b_{\rm eq}$ slices only the excluded stationary roots were located within the sampled growth interval. A global argument would also have to cover that exceptional slice.

For an ordinary time root take $(\rho_1,\rho_2,\alpha_1,u(0))=(0.02,0.06,(0.6,-0.4),(0.24,0.76))$, $\alpha_2=(0.521376531091647,-0.318719266105058)$. DOP853 at `1e-12/1e-14` and Radau at `1e-13/1e-15` gave $\tau=0.3494801303214,0.3494801303223$ and products $-0.00691386662346,-0.00691386662348$. This pair also had two further mean matches at elapsed times 3.46503 and 8.29001. Its contrast gap was nonzero at all three.

The two least resolved near-stationary cases in the seven-family sweep used $(\rho_1,\rho_2,u(0),\tau)=(4.5,4.9,(0.02,0.11),0.16)$. The following are independent 36-digit refits from the original initial states. Each pair $(A,b)$ represents $\alpha=(A+b,A-b)$.

| $b-b_{\rm eq}$ | $(A_1,b_1)$ | $(A_2,b_2)$ | $\Delta c/2$ | Sign product |
| ---: | --- | --- | ---: | ---: |
| −0.02 | (−8.281745227111487, −12.420069833857956) | (−9.017900358410304, −13.524076041311772) | $+7.98422984791\,10^{-15}$ | $-1.59684596958\,10^{-16}$ |
| +0.02 | (−8.244650097901771, −12.380069833857956) | (−8.977507884381908, −13.480520485756681) | $-8.58646563491\,10^{-15}$ | $-1.71729312698\,10^{-16}$ |

The scan-2 occupancy defects were below $2.44\,10^{-38}$ and the scan-3 mean defects below $3.38\,10^{-37}$. An even stiffer near-miss had $(\rho_1,\rho_2,u(0),\tau)=(24,24.1,(0.22,0.65),0.001)$, $(A_1,b_1)=(-0.0001688943319870572761,-0.25)$ and $(A_2,b_2)=(-0.0001695980583703366646,-0.25104166666666666668)$. Its apparent double-precision zero resolved to $\Delta c/2=-1.03158672803881\,10^{-23}$, with scan-2 occupancy defect $1.69\,10^{-39}$ and scan-3 mean defect below $5.03\,10^{-40}$.

```sh
python scripts/falsify_k2_contrast_time.py --match mean --only rank-reversal-after-match --bracket .3418409090909091 .35366648056805
python scripts/falsify_k2_stiff_match.py --c8 --eta .02 .15 .8 --A-samples 9 --A-span 6 --verify 4
python scripts/falsify_k2_stiff_match.py --c8 --only both-low --eta .02 --verify 2 --taylor 36
python scripts/falsify_k2_stiff_match.py --rho 24 --tau .001 --b=-.25 --taylor 36
```

### 2026-11-28 — The dual signed contrast and the finite matrix determinant both fail

**The expanded search FALSIFIES dual C8.** Of 950 attempted time traces, 886 passed the input bounds, 753 gave accepted shots and 211 terminal mean crossings were resolved. Nine had a positive sign product. The earlier local and seven-family results still describe their sampled regimes. Independent replays of two rounded examples follow. Each pair starts together, matches at time 1, and later matches in logit mean.

| $(\rho_1,\rho_2)$ | $\alpha_1$ | Fitted $\alpha_2$ | $u(0)$ | $\tau$ | $(b-b_{\rm eq})\Delta c/2$, DOP853 / Radau |
| --- | --- | --- | --- | ---: | ---: |
| $(0.016,0.155)$ | $(4.8,2.88)$ | $(24.929249508553,2.686490249157)$ | $(0.9945,0.444)$ | 1.522603246968 | +0.011118328071689 / +0.011118328071690 |
| $(0.0021,0.02)$ | $(−3,−3.68)$ | $(−2.859342855841,−23.687614345990)$ | $(0.9575,0.00355)$ | 4.6161489584 | +0.018042788172919 / +0.018042788172809 |

For the first pair, the mean gaps at elapsed times 1.1 and 2.0 are $+0.01427155$ and $-0.02165654$. The two initial logit velocities are 3.18968874263 and 2.91567956446. The unreset terminal logit gaps are $(+0.08115296099,-0.08115296099)$ with DOP853 and $(+0.08115296098,-0.08115296098)$ with Radau. The second pair has full contrast gap $+1.1197563548$. Both solvers refit the original initial states with tolerances $10^{-12}/10^{-14}$ and $10^{-13}/10^{-15}$, respectively. These are failures of the signed contrast rule. The state gaps stay nonzero.

**Antigravity’s finite determinant obstruction is FALSIFIED on actual FKPP trajectories.** Set $\kappa=\rho_1/\rho_2$ and $\delta=\kappa\alpha_2-\alpha_1$. Write $M_1,M_2$ for the mean forcing-response matrices of the time-rescaled logit difference on the first and second legs. Let $P=\Psi_2(1,\kappa)$, let $U$ average $\Psi_2(t,\kappa)$ over $[\kappa,1]$, and let $C$ average $\Psi_2(t,1)$ over $[1+\kappa\tau,1+\tau]$. The forward computation gives $L_{\rm fin}=M_2-CP U^{-1}M_1$ and $\Delta z(1+\tau)=\tau L_{\rm fin}\delta$.

Take $\rho_1=0.3$, $\rho_2=0.375$, $\alpha_1=(-1.08,1.55)$, $u(0)=(0.006,0.000027)$ and $\alpha_2=(-1.04956251009989,1.3250670907457)$ from scan 2. The initial physical speed is 0.00843476456. At $\tau=7.25$, $\det L_{\rm fin}$ is **−0.0105934449326581** with DOP853 and **−0.0105934449326827** with Radau. The smaller singular value is 0.03614035. The corresponding forward block determinants are −0.00983285547569 and −0.00983285547571. The direct terminal logit gap $(-0.22408409,-0.91212846)$ agrees with $\tau L_{\rm fin}\delta$ within $4.1\,10^{-13}$.

Keeping **all parameters and the scan-2 fit fixed**, the determinants at $\tau=1,2,8,10$ are $+0.000238543729366$, $-0.000314102620695$, $-0.00485848248679$, and $+0.00304661625764$. Thus the matrix becomes singular in both disjoint time brackets. The two roots are near 1.6700155655 and 8.9910736257. Their logit gaps are approximately $(-0.12877986,-0.44378543)$ and $(+0.02711075,-0.55252833)$. The fitted $\delta=(+0.24034999,-0.48994633)$ does not point along either null direction. In the 120 independently fitted double-crossing trajectories, nine finite determinants were negative. All nine had mixed-sign $\delta$. C0 survives.

**The infinitesimal determinant is a different test.** For $L=K_{\rm late}/\tau-\Psi(1+\tau,1)K_{\rm early}$, the 132-path time sweeps and 650 trajectories crossing both $u_0=u_1$ and $u_0+u_1=1$ gave no resolved negative determinants. A separate 2,300-case physical search accepted 2,109 paths without a resolved negative actual determinant. In the nearly uniform case $\rho_1=0.31$, $\alpha_1=(0.6,0.6)$, $u(0)=(0.5,0.500000012)$, $\tau=0.031538699874895236$, an apparent negative determinant became $+1.04092141680148\,10^{-17}$ under independent 50- and 72-digit physical Taylor differences. For $\rho_2=0.311$ and $\tau=0.001$, stable row-sum calculations at three tolerances gave $\det L_{\rm fin}=+1.010553850732\,10^{-17}$. The 50-digit refit gave $\alpha_2=(0.5999999999653557189171,0.6000000000346442812283)$ with scan-2 logit defect below $6.11\,10^{-54}$.

A stronger *relaxation* of the infinitesimal conjecture is FALSIFIED. Take $\rho=2$ and prescribe states $(0.003,0.00003)$ for one time unit, $(0.02,0.019)$ for 1.08 and $(0.85,0.03)$ for 0.12. Both coordinates increase across these blocks, while $u_0-u_1>0$ and $u_0+u_1<1$ throughout. The actual FKPP Jacobian evaluated at each of these three fixed states produces $\det L=-0.00060828541336270726$ by 70-digit matrix exponentiation and $-0.0006082854133627885$ by direct DOP853. The matrix condition number is 21.49. These independently prescribed blocks do not follow a single FKPP flow.

```sh
python scripts/falsify_k2_contrast_time.py --mean-stress 950 --horizon 15
python scripts/falsify_k2_contrast_time.py --case '{"name":"dual-turn","rho1":0.016,"rho2":0.155,"alpha1":[4.8,2.88],"u0":[0.9945,0.444],"tau":1.5}' --match mean --bracket 1.1 2
python scripts/falsify_k2_finite_kernel.py --turning-witness --replay --order 12
python scripts/falsify_k2_finite_kernel.py --double-flip 120
python scripts/falsify_k2_kernel_corners.py --count 2300
python scripts/falsify_k2_kernel_corners.py --double-flip --count 650
python scripts/falsify_k2_kernel.py --digits 50 --only near-exclusion-uniform --tau .031538699874895236
python scripts/falsify_k2_kernel_deficit.py
python scripts/falsify_k2_kernel_switch.py --witness same-sector
```

### 2026-11-28 — Signs of the fitted rates and two independent singular transfers

**The finite determinant fails in the strict same-sign regime too.** Keep $(\rho_1,\rho_2,u(0))=(0.3,0.375,(0.006,0.000027))$ and change $\alpha_1$ to $(0.45,1.55)$. The scan-2 shot is $\alpha_2=(0.50205336996846,1.2524644101686)$, so $\delta=(-0.0483573040252,-0.548028471865)$. At scan 2 the base logit velocities are $(0.3083152240,1.8157766890)$ and the second velocities are $(0.3249474000,1.5846852715)$. Reflection and node exchange give the convention $\delta_0\ge\delta_1>0$ with decreasing paths. At $\tau=4.8$, the two independent determinants are $-0.0148573470598214$ and $-0.0148573470598540$, with logit gap $(-0.48934946537,-1.11568712753)$. DOP853 used `1e-12/1e-14` and Radau used `1e-13/1e-15`. The largest scan-2 logit defect was $2.92\,10^{-13}$. A two-parameter growth sweep located 181 determinant roots on 151 fitted pairs. It found 58 pairs with strictly same-sign $\delta$ and a negative determinant.

All nine mixed-sign negative determinants in the previous 120-case survey occur with opposite scan-2 velocities on both paths. In the rounded $(-1.08,1.55)$ example these velocities are $(-0.97306720,1.47108231)$ and $(-0.91589651,1.22641998)$. The first coordinate turns upward at **absolute** times 1.64333891317 and 1.64784248086. The two determinant roots were reproduced at elapsed times 1.670015565484 / 1.670015565485 and 8.991073625717 / 8.991073625718 with DOP853 / Radau. The angles between the actual $\delta$ and the null lines are 71.2143° and 61.3577°.

**The alternative physical-coordinate determinant is FALSIFIED independently.** For $D=v-u$, the exact secant matrix is $H=-\rho_2L+\operatorname{diag}(\alpha_2(1-u-v))$. On each interval integrate $K'=HK+\operatorname{diag}(p(u))$, $J'=HJ+V$, and $V'=DF_1(u)V$, starting at $(K,J,V)=(0,0,I)$. Eliminating the fitted parameter difference gives $D(1+\tau)=(\rho_2/\rho_1-1)M\dot u(0)$, with $M=J_{\rm late}V_{\rm early}-K_{\rm late}K_{\rm early}^{-1}J_{\rm early}$ at an exact scan-2 match.

For the physical witness take $(\rho_1,\rho_2)=(0.5498745759742517,0.6873432199678147)$, $\alpha_1=(-8.984213743209413,12.282688951518093)$, $u(0)=(0.006631044840832465,0.000043234008864593514)$ and fitted $\alpha_2=(-12.087877508731843,12.670428345947757)$.

| Solver | $\det M$ at $\tau=0.138748521494594$ | $\det M$ at $\tau=0.160406860450694$ | Determinant zero |
| --- | ---: | ---: | ---: |
| DOP853, `1e-12/1e-14` | $-2.71154101437\,10^{-5}$ | $+3.87378557784\,10^{-5}$ | 0.148008579502 |
| Radau, `1e-13/1e-15` | $-2.71154101393\,10^{-5}$ | $+3.87378557838\,10^{-5}$ | 0.148008579498 |

At the root $\dot u(0)=(-0.0628021512112,0.00415347661229)$ lies 2.29027° from the null line. The scan-3 occupancy gap is $(-0.002626087456,-0.007210408257)$. The transfer identity defect is $3.05\,10^{-15}$ with the residual of the unreset scan-2 shot included. Of 2,400 elapsed-time probes on 120 actual paths, two paths had such a sign transition. In 53 nearby resolved crossings the smallest angle was 1.73255°, with physical state gap $(-0.00372448,-0.00978281)$. The physical determinant stayed positive on the ten tested times of the rounded logit-determinant counterexample.

```sh
python scripts/falsify_k2_finite_kernel.py --case '{"name":"same-sign","rho1":0.3,"rho2":0.375,"alpha1":[0.45,1.55],"u0":[0.006,0.000027],"tau":4.8}' --replay --order 12
python scripts/falsify_k2_physical_transfer.py --physical-det-witness
python scripts/falsify_k2_physical_transfer.py --double-flip 120 --scan-all
```

A separate finite speed inequality survived 1,693 valid same-sign fits out of 2,800 attempts. It asks whether $(1-\kappa)\|\dot z^{(2)}(1)\|_\infty<\|\delta\|_\infty$. Another 125 valid fits had mixed-sign $\delta$ and also satisfied it. For the closest same-sign case set $(\rho_1,\rho_2)=(17.176857659656648,17.178746854870212)$, $\alpha_1=(1.3028860270914988,1.6001026197907446)$, $u(0)=(0.001082507161971571,0.0009050907098237571)$, $\alpha_2=(1.30286961202099,1.60011889406144)$ and $\tau=1$. The margin $\|\delta\|_\infty-(1-\kappa)\|\dot z^{(2)}(1)\|_\infty$ is $2.95130\,10^{-10}$ and $2.95147\,10^{-10}$ in independent DOP853 and Radau refits. An independent inverse search fixed the scan-2 state and velocity and traced the implied initial state with $\rho$. Across 94 charts, 2,565 accepted backward integrations gave no transverse self-intersection of that curve.

The clock-lag search found 34 transverse phase intersections among 220 fitted pairs. All lags were positive. Twenty-nine intersecting pairs also reversed node rank. The smallest lag used $(\rho_1,\rho_2)=(0.06261202924179192,0.8966794900401263)$, $\alpha_1=(0.24752973041247267,-0.19306081150062523)$, $u(0)=(0.6452906787879181,0.5218466498766894)$ and $\alpha_2=(0.9271569305969004,-0.7877617135440677)$. The common state is reached at elapsed times 0.01503079687 and 0.04528737751. Their difference is +0.03025658064 and +0.03025658056 in the independent solves. Of 58 aligned increasing pairs approaching the stable upper wall, none had a resolved transverse return. Clock equality and C0 remain open in this numerical work.

```sh
python scripts/falsify_k2_scan_speed.py --count 2800
python scripts/falsify_k2_reverse_jump.py --count 90 --rho-count 30
python scripts/falsify_k2_clock_lag.py --count 220
```

### 2026-11-28 — Speed chords, infinitesimal eigenvalues, and finite null directions

**C12a, single-trajectory speed chord: numerical PASS on K₂.** For a time window of width $h$ ending at scan 2, write $q=(z(1)-z(1-h))/h$ and $v=\dot z(1)$. The smallest observed relative margin $\|q\|_\infty/\|v\|_\infty-1$ was positive. The sweep used 39 widths from 0.005 to 1 on 1,584 trajectories, including 92 with opposite-sign endpoint velocities. Both strict initial exclusions were imposed. With $\rho=12.359237505494745$, $\alpha=(-14.096756664107101,-15.005449299189507)$, $u(0)=(0.0017219170843497482,0.16210706813836284)$ and $h=0.005$, DOP853 and Radau both gave $+4.0394\,10^{-12}$. Independent physical Taylor integration at 40 and 55 digits gave $+4.03002499220403\,10^{-12}$, or $+5.86076642347908\,10^{-11}$ in unscaled logit speed. This is a single-flow test. The two-flow finite speed test is reported immediately above.

To attack a possible change of fastest coordinate inside the window, we prescribed $|\dot z_0|=|\dot z_1|$ at an interior time, recovered the initial state backwards, and integrated forwards. Of 3,500 designs 1,801 were admissible. In 1,651 the fastest coordinate differed between the endpoints. The chord inequality survived all 1,801. We also formed the *operator* $P U^{-1}$ mapping the mean velocity to the endpoint, where $P$ is the endpoint velocity propagator and $U$ is its time average. Its largest observed $\ell^\infty$ norm was below one by $6.64668\,10^{-11}$ (DOP853) and $6.64675\,10^{-11}$ (Radau). That case had $\rho=0.3557769876035516$, $\alpha=(0.030967111372649948,0.03136820212314922)$, $u(0)=(0.0011530737077661752,0.0011537231086977931)$ and $h=1$. These solver tolerances are $10^{-12}/10^{-14}$ and $10^{-13}/10^{-15}$ respectively.

**C10, infinitesimal matrix on K₂: numerical PASS for positive determinant and positive real eigenvalue parts.** A new 3,500-case physical-coordinate search accepted 3,233 cases and flagged one negative eigenvalue. For $\rho=0.49182370959293165$, $\alpha=(-6.480997713587567,-6.201405310174794)$, $u(0)=(0.00004856279740037164,0.00004045560900141932)$ and $\tau=0.5806618443499334$, the physical scout gave $-1.41086\,10^{-7}$. Direct logit reintegration gave **positive** minimum real parts $4.75920112\,10^{-9}$ and $4.75920148\,10^{-9}$. Independent 48- and 67-digit physical Taylor differences both gave $4.75920092852\,10^{-9}$, with determinant $1.91505344384\,10^{-9}$. In the near-exclusion uniform case reported above, the 50- and 72-digit matrices gave the smaller eigenvalue $+4.01177435379\,10^{-17}$. The infinitesimal matrix needs only $(\rho,\alpha,u(0),\tau)$.

**Finite null alignment and C6.** Across two parameter searches on the finite singular-matrix family, 181 and 116 bracketed determinant roots were located. All 297 null directions had components of like sign. On the extension the closest angle to the actual $\delta$ was 20.49924066°. At $(\rho_1,\rho_2)=(0.3,0.375)$, $\alpha_1=(2.249191839694979,3.2804015401601836)$, $u(0)=(0.006,0.000027)$ and $\alpha_2=(2.30222693265571,2.97882229538102)$, DOP853 and Radau placed the root at $\tau=2.052975030285$ and $2.052975030341$. The unreset logit gap was $(-0.001473897,-0.439276768)$ in both. A second test covered 228 pairs with opposite scan-2 velocities on both paths followed by an exit into like-sign velocities. The infinitesimal maximum-component pairing and both finite endpoint versions stayed positive in all sampled windows. For $\rho_1=0.03679002317546362$, $\rho_2=0.045987528969329526$, $\alpha_1=(-1.247013136115594,1.8614314465532766)$, $\alpha_2=(-1.2397243218788503,1.8264180474298743)$, $u(0)=(0.3361580714349831,0.02173543954088846)$ and $\tau=3.7644415772656856$, the closest normalized $v$ pairing was $+0.498385167379$ under both solvers. The raw maxima were $+5.82102552659340\,10^{-5}$ and $+5.82102552659333\,10^{-5}$.

**Continuation through terminal mean matches.** Following elapsed time along 24 branches gave 200 accepted mean zeros and 10 sign changes of the dual C8 product. Fixing each seed's positive time and refitting a growth rate on 24 branches gave 117 accepted mean zeros and 12 product sign changes. The actual terminal contrast did not change sign on any traced branch. The closest fixed-time case used $(\rho_1,\rho_2)=(0.0021,0.02)$, $\alpha_1=(-2.7204568334816983,-3.68)$, $u(0)=(0.9216385950567964,0.00355)$, $\alpha_2=(-2.631867414469864,-22.201332267730546)$ and $\tau=0.1879610700253145$. The terminal logit half-contrast gaps were $+0.011262772653417$ and $+0.011262772653424$. Allowing elapsed time to vary gave the smallest gap near scan 2, $+5.862113\,10^{-5}$ at $\tau\simeq0.0010574244$, $\alpha_1=(-3,-3.68)$, $u(0)=(0.9223700463238311,0.00355)$ and $\alpha_2=(-2.91622468706190,-20.6341503000354)$ at those same diffusion rates.

Equal initial node logit speeds can also have a nonstationary terminal mean return. For $(\rho_1,\rho_2,u(0),\tau)=(0.5,0.55,(0.05,0.50),0.01)$, take $\alpha_1=(A+b,A-b)$ with $b=b_{\rm eq}=-2.818421052631578$ and $A\simeq-25.9996664960$. The second fit gave $\alpha_2=(-29.33928718071251,-23.13371319864813)$. Unreset DOP853/Radau mean defects were below $3.6\,10^{-15}$ and the remaining half-contrast was $-1.92378720\,10^{-5}$ in both. The initial physical speed was 6.1280.

```sh
python scripts/falsify_k2_scan_speed.py --secant --count 1800
python scripts/falsify_k2_secant_operator.py --design tie --count 3500
python scripts/falsify_k2_kernel_corners.py --seed 20261130 --count 3500
python scripts/falsify_k2_kernel_alignment.py --extension
python scripts/falsify_k2_finite_kernel.py --double-flip 240 > /tmp/k2-finite-events.jsonl
python scripts/falsify_k2_max_pairing.py sweep --b2-input /tmp/k2-finite-events.jsonl
python scripts/falsify_k2_mean_continuation.py
python scripts/falsify_k2_mean_continuation.py --fixed-time --steps 5
python scripts/falsify_k2_stiff_match.py --c8 --only equal-initial-logit-speeds --eta .005 --A-span 30 --A-samples 33 --verify 3
```

### 2026-11-28 — Common states at diffusion ratio 1,000 and the infinitesimal switching test

**Geometric returns persist at large rate ratios.** A 74-pair search in the strict same-sign regime found three transverse returns and 22 zeros of a single-coordinate clock gap in 12,662 probes. Four directed examples at ratios 18, 30, 100 and 1,000 all reached a common later state at unequal elapsed times. Their Radau lags $t_v-t_u$ were $+7.77517262$, $+48.7036425$, $+2.92121335$ and $+0.54302883$. In each comparison both original trajectories match at absolute times 0 and 1.

The ratio-1,000 case used $(\rho_1,\rho_2)=(0.001,1)$, $\alpha_1=(-0.004673303518220132,0.0012901478313133482)$, $\alpha_2=(-2.3431531690049474,3.202462479129451)$ and $u(0)=(0.30837509244712935,0.8072339605974098)$. Both flows decrease past scan 2. The common state was $(0.3077588636,0.8068645113)$. DOP853 at $10^{-12}/10^{-14}$ returned elapsed times $(0.239431732012,0.782460508950)$ and Radau at $10^{-13}/10^{-15}$ returned $(0.239431744412,0.782460579227)$. A local numerical elapsed-time enclosure from the Radau solve gave $[0.533507,0.552551]$ for their difference under the checker's $10^{-11}$ state-error budget. This is a well-separated unequal-clock return despite the small angle between path tangents.

**Pointwise ordering of clock times in a fixed coordinate is FALSIFIED.** With $(\rho_1,\rho_2)=(0.005,5)$ and shared scan-2 state $(0.499,0.501)$, prescribe $F_1(u(1))/\rho_1=(-0.7,-0.1)$ and reconstruct the time-zero state backwards. At elapsed time 393.72250448 the two first coordinates agree at 0.04241516864. The ordering of the two clocks for that coordinate changes sign there. The second coordinates differ by $-0.06994271844$. Changing the prescribed velocity ratio to $(-0.399,-0.401)$ gives a clock crossing in the opposite direction at 48.85054494, with second-coordinate gap $+0.00037235494$. The two solvers agree within $4\,10^{-9}$ in elapsed time for both examples. Continuing the velocity tilt sent the first root towards the long-time boundary and the second towards scan 2. No same-time state match appeared on either branch.

**C11 on K₂: initial numerical PASS under the specified upward-crossing hypothesis.** Among 772 infinitesimal studies, 42 had $0<\beta_0<\beta_1$, a strictly negative $H_0(1)$ and a later resolved upward zero of $H_0$. The larger-$\beta$ coordinate $w_1$ stayed positive throughout the sampled pre- and post-crossing times on all 42. For $\rho=0.0022601679280890323$, $\alpha=(31.352704346061962,-0.8013954294278254)$ and $u(0)=(0.000010129990980873921,0.5172267385823088)$, $H_0$ crossed at $\tau=0.04037452415$. At $\tau=0.27882497948$, the smaller post-crossing normalized margin in this campaign was $w_1/\|w\|_2=+0.47555658$, with $w_1=+0.24258480$. DOP853 and Radau independently integrated the original sensitivities. Removing the crossing hypothesis would admit the previously reported negative ordered-pair example.

```sh
python scripts/falsify_k2_ratio_clock.py --directed --samples 86
python scripts/falsify_k2_ratio_clock.py --wall-cases --samples 78
python scripts/falsify_k2_c11.py --seed 20261130 --random-count 320 --local-count 220 --horizon 48 --samples 112 --generations 6
```

### 2026-11-28 — Exact work slopes and tests requested by Track A

**The signed-work equality can recur with positive slope. The exact slope equality survives this restricted attack.** A true common third state would satisfy both $J_u=Q'-\|F_2(u)-F_1(u)\|^2=0$ and $J_v=Q'-\|F_2(v)-F_1(v)\|^2=0$. Across the 185 upward level returns in the earlier continuation, both defects were strictly negative. For each event we checked the sign using the segment gradient and a bound on the Hessian of $H$. The closest relative case was also reintegrated from the original initial states.

Set $(\rho_1,\rho_2,\alpha_1,u(0))=(0.0025,0.0077,(6,0.32),(0.05,0.1175))$ and take the scan-2 fit $\alpha_2=(6.017476197799256,0.30416595188710)$. DOP853 and Radau found the upward root of $Q$ at $\tau=6.848279829827$ and $6.848279829819$. At this root $Q'=+2.93922752658\,10^{-6}$, $J_u=-3.78252387613\,10^{-6}$ and $J_v=-3.75511709968\,10^{-6}$. The slope divided by the mean of the two squared field gaps is 0.4381643543. The unreset occupancy gap was $(-0.000324175668,+0.000344724864)$. In the smallest absolute case ($\alpha_{1,0}=5.25$, all other inputs as in the original level-return pair), $J_u=-1.58332736\,10^{-10}$ and $J_v=-1.56733562\,10^{-10}$ at $\tau=22.28916622$. Whether an exact slope condition can rule out a third match on other families remains open.

**Finite normalized-growth tests.** In the normalization $\delta_0\ge\delta_1>0$, let $g=\delta+(1-\kappa)\dot z_v$ and $d=\delta_0/\delta_1$. Of 244 designs, 199 fitted pairs met the strict decreasing-regime hypotheses, 94 had $g_0(1)>0>g_1(1)$, and 63 of these had an upward $g_1$ crossing. No target pair had a resolved negative big-$\delta$ coordinate gap. Neither finite maximum-component pairing became negative. Forty-nine pairs reached $p_0>p_1$ and $(d-1)(p_1^2+d p_0^2)<d(u_0-u_1)^2(p_0-p_1)$ somewhere on the base path. Two upward-crossing pairs entered this set later. For $(\rho_1,\rho_2)=(0.20698085790874357,0.43624475269900187)$, $\alpha_1=(-1.6924339242616044,2.163859997355937)$, $\alpha_2=(-1.9671955262176788,5.235836277551601)$, $u(0)=(0.8880293188187148,0.973394772619053)$, DOP853 and Radau located the upward crossing at $\tau=0.680909711972$. The corresponding $\Delta z=(+0.077212376395,-0.001095901853)$ persists in both original IVPs. In the elapsed interval $[0.0001,8]$ the $v$ pairing stayed positive on the sampled times at both integration settings.

**C11, stronger search.** An extension using winner-seeded differential evolution and longer horizons yielded 125 qualifying upward crossings among 905 evaluations, with zero resolved negative $w_1$ before or after the crossing. In the requested $\tau\ge0.001$ box, the smallest pre-crossing $w_1/\|w\|_2$ was $+4.28570\,10^{-6}$. At $\rho=0.0016399724899601171$, $\alpha=(11.692514163129472,-1.1980871626470577)$, $u(0)=(0.9999794692009853,0.999691239218328)$ and $\tau=0.001$, the two unreset solvers gave $w_1=+5.14397801\,10^{-7}$ and $+5.14397465\,10^{-7}$. The smallest post-crossing normalized margin was $+0.00255684080$. Its parameters were $\rho=0.0015897806049940347$, $\alpha=(10.825301858581115,-5.573793336373809)$, $u(0)=(0.9996336307439043,0.9996882044788707)$ and $\tau=0.3587940832942539$. The crossing occurred at 0.08210028463, and the two unreset $w_1$ values were $+0.08945914102785$ and $+0.08945914103128$.

**Pure chord operator.** Track A suggested $\rho=2$, $u(0)=(0.95,0.0001)$ and a window of two physical time units. With $\alpha=(-50,-50)$, the two solvers gave $\|P U^{-1}\|_\infty=0.988774223107$, and the realized chord exceeded terminal speed by 1.31368247%. With $\alpha=(-40,-40)$ they gave 0.985079364645 and 1.77401468%. On the proposed two prescribed blocks $(0.85,0.03)$ for 0.12 then $(0.02,0.019)$ for 1.08 at $\rho=2$, direct exponentiation gave 0.751955651914. A different three-block prescribed-state example **does** exceed one: $(0.9798550516405294,0.030320031269061205)$, $(0.9998949587047652,0.8534931451235297)$, $(0.5476135577041297,0.000011476044531365987)$ for durations $0.001239249142393462$, $0.004327503782817982$, $0.7162779859021816$ respectively, at $\rho=1$. The operator norms from DOP853, Radau and the matrix exponential were 1.345694693951. These states were prescribed independently. The remaining question concerns one trajectory with fixed growth rates.

For two fitted rates we also tested the full first-interval speed operator $P U^{-1}M_1$ on 319 distinct fitted pairs. No norm exceeded one beyond roundoff. The nearly uniform example's ordinary matrix rounded to norm one. A direct row-deficit integration at three settings resolved the deficit as $+3.95056579427\,10^{-17}$, with all four matrix entries positive. The 50-digit scan-2 refit is recorded above.

```sh
python scripts/falsify_k2_work_slope.py --case '{"name":"slope","rho1":0.0025,"rho2":0.0077,"alpha1":[6,0.32],"u0":[0.05,0.1175],"tau":6.8}' --bracket 6.6 7.1
python scripts/falsify_k2_regime_a.py --count 192 --seed 20261129 --samples 224 --horizon 36 --c7b-neighborhood
python scripts/falsify_k2_c11.py --seed 20261130 --random-count 320 --local-count 220 --horizon 48 --samples 112 --generations 6 --targeted --late 12
python scripts/falsify_k2_secant_operator.py --case '{"name":"collapse","rho1":2,"rho2":2.001,"alpha1":[-50,-50],"u0":[0.95,0.0001],"tau":1}' --duration 2
python scripts/falsify_k2_chord_switch.py --count 128 --blocks 3
python scripts/falsify_k2_kernel_deficit.py --only near
```

### 2026-11-28 — Independent slope search, collapsing paths, and an earlier-scan search

The independent work-slope search tried 182 additional pairs seeded from the two geometric/mean-return families and a mixed-growth, rank-reversing family. There were 143 accepted scan-2 fits. None gave a resolved upward $Q$ return by elapsed time 24, so this run supplies no additional exact-slope sign observations. In the 244-pair Regime A geometry run, none of the 63 upward $g_1$ crossings crossed back down by the sampled horizon of 36. Ten further tuned pairs had upward crossings without a downward return through 24.

A separate long-time control establishes the event ordering when both paths descend through $u_0+u_1=1$ towards stable interior equilibria. For $(\rho_1,\rho_2)=(0.225,0.55)$, $\alpha_1=(0.13447062500000007,-0.3121038839848676)$, $u(0)=(0.6667415852077839,0.4076283183085584)$ and $\alpha_2\simeq(0.497428607150653,-0.655231940055553)$, the shared scan-2 state is $(0.64,0.39)$. Elapsed anti-diagonal crossing times were $0.705911033835$ and $0.766993283643$. The upward $g_1$ crossing followed at $0.789065273333$ with $\Delta z_0=+0.0111416856143$, $M_u=+1.51901622685\,10^{-5}$ and $M_v=+1.23755691719\,10^{-5}$. Independent unreset DOP853/Radau runs found no downward re-cross through 720.

The pure chord-operator and realized-speed tests also passed 1,500 off-diagonal collapse paths, 600 paths chosen to cross both diagonals, and 1,817 accepted paths from 2,300 free-parameter designs. Prescribing both coordinates to increase across blocks still allows a counterexample to the *relaxed* operator claim. At $\rho=1$, take $(0.6,0.0001)$ for 0.001, $(0.95,0.05)$ for 0.005, then $(0.999,0.8)$ for 0.7. The operator norm is $1.04058775481018$ (DOP853), $1.04058775481023$ (Radau) and $1.04058775481024$ (block exponentiation). Both coordinates increase and the node ordering stays fixed across the prescribed states.

For a genuine finite collapse match, fix $\rho_2=2$, $\alpha_2=(-40,-40)$, $u(0)=(0.95,0.0001)$ and shoot backwards in the **rate parameter** to $\rho_1=1.2$. The fitted $\alpha_1=(-40.37680033272255,-39.89634733321173)$. Both solvers give $\|P U^{-1}\|_\infty=0.99999999999998$ on the early velocity window $[0.6,1]$ and $\|P U^{-1}M_1\|_\infty=0.98596747576052$ including the first-interval forcing response. The realized relative speed margin is $+0.0208401256508$ under both solvers.

**Earlier-scan search for C0.** Anchoring the middle and last scans first and integrating both original physical IVPs backwards avoids forward saturation. With $(\rho_1,\rho_2)=(0.053849732830049755,0.058423724625059154)$, $\alpha_1=(-2.5659582386881064,-4.161374245986693)$, $\alpha_2=(-2.5527977398672257,-4.184585198093787)$ and the common middle state $(0.9175446080465675,0.6233820149016777)$, the first coordinates agree at backwards elapsed time $0.570070742043$. The other occupancy gap is $+0.0005617382383$. Taking the base predecessor as a common initial state, rescaling its first interval to one, and refitting the middle state yields a final logit gap $(+0.00126507947,+0.01588644518)$ in both integrators. Across 46 resolved continuations of this crossing the other occupancy gap remained positive, with smallest $+0.000179453386$.

```sh
python scripts/falsify_k2_work_slope.py --broad --count 60 --seed 20261128 --horizon 24 --samples 96
python scripts/falsify_k2_regime_a.py --tune-pocket --horizon 24 --samples 180
python scripts/falsify_k2_secant_operator.py --case '{"name":"high","rho1":2,"rho2":2.001,"alpha1":[-40,-40],"u0":[0.95,0.0001],"tau":1}' --fit-rho 1.2
python scripts/falsify_k2_chord_switch.py
python scripts/falsify_k2_predecessor.py --only backward-0003 --random-count 4 --continue-count 2
```

### 2026-11-28 — Mixed-growth work and the backward C0 campaign

For strict same-sign $\delta$ with mixed local growth and stable interior equilibria on both paths, the 244-design collection contained 86 eligible fitted pairs. No sampled post-scan $Q$ was negative. Three differential-evolution populations attempted 588 additional points in this sector, of which 373 passed the filters. None produced a resolved negative $Q$. Thus these particular searches contributed no upward level returns at which to measure $J_u,J_v$. Their scope is narrower than the original signed-work counterexample with two positive growth rates.

The smallest optimizer value of $Q/(\|\overline D\|\,\|v-u\|)$ was $+0.52247333837$, with $Q=+0.00290246988924$. Its parameters were $(\rho_1,\rho_2)=(0.10718455326763413,0.2833246558895723)$, $\alpha_1=(-1.8018358907910426,0.1453858883752644)$, $\alpha_2=(-2.168553069422844,0.4637775821193819)$, $u(0)=(0.5007959274028416,0.6818614780571374)$ and $\tau=26.932619445186663$.

The backward C0 campaign performed 416 shooting and continuation evaluations. Of 414 accepted evaluations, 183 had a resolved earlier single-coordinate crossing. Opposite signs of the other discrepancy occurred on different charts. The four attempted connections did not preserve a single crossing branch between opposite signs. The smallest normalized other-coordinate defect was 0.222157914. Each proposed initial state from the four finalists was refitted forward to scan 2 and checked in both original IVPs. None gave a third match.

```sh
python scripts/falsify_k2_regime_a.py --count 192 --seed 20261129 --samples 224 --horizon 36 --c7b-neighborhood > /tmp/k2-regime-a.jsonl
python scripts/falsify_k2_work_slope.py --regime-input /tmp/k2-regime-a.jsonl --horizon 36 --samples 144 --de-generations 6 --de-seeds 3 --de-popsize 4
python scripts/falsify_k2_predecessor.py --seed 20261130 --random-count 220 --horizon 22 --samples 110 --continue-count 5 --connect-count 4
```

### 2026-11-28 — Signed work also returns with mixed growth and two stable interior equilibria

**FALSIFIED** for the narrower conjecture that $Q(t)>0$ after scan 2 when both flows have stable interior equilibria, both components of $\delta=(\rho_1/\rho_2)\alpha_2-\alpha_1$ have the same strict sign, and both scan-2 logit velocities point against $\delta$ coordinatewise. The first negative return occurs well beyond the previous search horizon of 36.

Take $\rho_1=0.0025$, $\rho_2=0.0077$, $u(0)=(0.05,0.18)$ and $\alpha_1=(6,-1.001(6\rho_1)/(6+\rho_1))$. Fit $\alpha_2$ to match scan 2 exactly. DOP853 gives $(6.015528072033338,-0.014176509058965508)$ and Radau gives $(6.015528072033342,-0.014176509058965643)$. The normalized growth differences are $(-4.04690647012,-0.002101304956)$. The largest physical Jacobian eigenvalues at the two interior equilibria are $-2.498958\,10^{-6}$ and $-0.00648634197$. At elapsed time $312.65287321$, $Q=-3.942035263\,10^{-6}$ and $Q/(\|\overline D\|\,\|v-u\|)=-0.1093786437$.

| Later signed-work equality | $\tau$, DOP853 | $\tau$, Radau | $Q$ at bracket endpoints | $Q'$ | $\|v-u\|_2$ |
| --- | ---: | ---: | --- | ---: | ---: |
| Downward | 199.3702906894899 | 199.37029068947865 | $(+2.78718645\,10^{-7},-1.45682905\,10^{-6})$ | $-2.54836972\,10^{-7}$ | 0.0613723814 |
| Upward | 339.47894199973393 | 339.4789419998356 | $(-2.07562957\,10^{-6},+7.11012303\,10^{-7})$ | $+1.68094166\,10^{-7}$ | 0.002561590317 |

The elapsed-time brackets are $[198.28839491270713,205.45454545454547]$ and $[326.3636363636364,343.6363636363636]$. At the minimum of the sampled and refined normalized work, $\tau=312.65287321008753$, the two original-IVP checks give raw $Q$ values $-3.942035262979908\,10^{-6}$ and $-3.942035262983287\,10^{-6}$.

Both solvers integrated each original initial-value problem to the later scan using independently refitted growth rates. Relative/absolute tolerances were $10^{-12}/10^{-14}$ and $10^{-13}/10^{-15}$, respectively. Their scan-2 logit defects were $3.97\,10^{-13}$ and $5.33\,10^{-14}$. The upward occupancy gap is $(-0.000413884230,+0.002527932910)$. Here $J_u=-6.2956359851\,10^{-6}$ and $J_v=-6.1987266106\,10^{-6}$, so the exact slope test survives this witness. Let $\nabla\Phi_j=F_j$ and $E_j=\Phi_j(v)-\Phi_j(u)$. Both separate potential gaps are $+9.514417696\,10^{-7}$ at the upward return. **C0 remains open.**

The original positive-growth witness also reproduces the full alternation of signed level crossings expected of three transverse matches. DOP853 and Radau give a downward crossing *within the first scan interval* at $t=0.639301760635$, with $Q'=-2.7642753985\,10^{-5}$ and physical gap $0.0018449193182$. The slopes at the common states $t=0,1$ are $+6.0116331752\,10^{-6}$ and $+1.4230589481\,10^{-5}$. Together with the previously reported later downward and upward crossings, this gives five alternating crossings on the same pair, counting the starting level with its outward slope.

```sh
python scripts/falsify_k2_work_threshold.py --count 1 --horizon 1000 --samples 112 --verify 1
python scripts/falsify_k2_two_interval.py split --only level-return --bracket 0.001 0.999 --method DOP853
python scripts/falsify_k2_two_interval.py split --only level-return --bracket 0.001 0.999 --method Radau --rtol 1e-13 --atol 1e-15
```

### 2026-11-28 — Test of Antigravity's predicted mixed-growth example

Track A proposed $r=0.01$, $s=0.02$, $\alpha_1=(0.03,-15)$ and $u(0)=(0.93,1-e^{-10})$. Its predicted negative sign occurs earlier than the proposed time. The scan-2 fit is $\alpha_2=(0.08564862642604618,-14.803285520806103)$ with DOP853 and $(0.08564862642603259,-14.803285520806106)$ with Radau. Here $\delta=(0.0128243132130,7.59835723960)$, both equilibria are stable and interior, and both components of both scan-2 logit velocities are negative.

| Measurement on original IVPs | DOP853, $10^{-12}/10^{-14}$ | Radau, $10^{-13}/10^{-15}$ |
| --- | ---: | ---: |
| Downward $Q=0$, elapsed $\tau$ | 19.492653259102237 | 19.492653259113144 |
| Raw minimum $Q$ near $\tau=24.535920114$ | $-6.038729411337064\,10^{-6}$ | $-6.038729411324417\,10^{-6}$ |
| Upward $Q=0$, elapsed $\tau$ | 30.064493480481463 | 30.064493480495052 |
| $Q$ at the proposed clock $t=71$ ($\tau=70$) | $+0.000169502744522425$ | $+0.000169502744522245$ |

The two root brackets in elapsed time were $[19.27019219,19.52044144]$ and $[30.03090991,30.09201223]$. At the upward return, $Q'=+2.06210024\,10^{-6}$, $J_u=-6.36425894\,10^{-5}$, $J_v=-6.51461625\,10^{-5}$ and $E_1=E_2=+6.24222782\,10^{-6}$. The two models are $0.003004492765$ apart. The original-IVP scan-2 logit defects were $9.59\,10^{-14}$ and $4.44\,10^{-14}$. The sign of the oriented transverse gap $W$ flips under relabeling the nodes. Its opposite raw signs in this example and the near-threshold example do not provide a bracket for a third match on a continuous branch.

```sh
python scripts/falsify_k2_work_threshold.py --prover-plunge --count 1 --horizon 250 --samples 500 --verify 1
```

### 2026-11-28 — Optimizing the exact slope at an upward signed-work return

Two differential-evolution populations on the positive-growth family evaluated 140 parameter sets each. One maximized the larger of $J_u,J_v$ relative to the mean of the two squared field gaps. The other minimized the larger of their absolute values on the same scale. They resolved 83 and 86 upward $Q=0$ events, respectively. Both $J$ values were negative and both individual potential gaps were positive at every resolved event. The remaining evaluations supplied no resolved upward root.

The closest joint slope equality has $(\rho_1,\rho_2)=(0.0016766393861537754,0.006661494001399283)$, $\alpha_1=(4.912280961353627,0.3713715205144437)$, $\alpha_2=(4.919179592638253,0.35311339071462083)$ and $u(0)=(0.03523398274983809,0.06458687059147913)$. Original-IVP DOP853 and Radau refits locate the upward crossing at elapsed $\tau=8.845553657268$ and $8.845553657273$. At the crossing, $Q'=4.83772445349\,10^{-6}$, $J_u=-1.75706331523\,10^{-6}$ and $J_v=-1.74987374627\,10^{-6}$. The slope divided by the mean squared field gap is $0.7339679577$, the relative joint defect is $0.2665774344$, and the physical state gap is $0.0003212242462$. This tests an additional necessary equality beyond the falsified signed-work equality and upward slope sign.

For comparison, the earlier 36-unit mixed-growth optimizer's reported positive minimum at $\tau=26.932619445186663$ replays at $Q/(\|\overline D\|\,\|v-u\|)=0.52247333836804$ and $0.52247333836854$. The long-horizon negative witnesses above use different parameters.

```sh
python scripts/falsify_k2_work_slope.py --conditional --horizon 28 --de-generations 4 --de-popsize 4 --replay 2 --seed 20261128
```

### 2026-11-28 — Frequency of mixed-growth returns and separate field potentials

Of 128 designs near loss of stability of the all-one state, 77 met the two stable-interior and strict same-sign hypotheses. All 77 had aligned velocities at scan 2. Across 27,211 resolved measurements through elapsed time 1000, **31 pairs had negative $Q$**. Each gave both a downward and an upward sign-bracketed level return. Five independently refitted finalists reproduced negative $Q$ in both original IVPs.

The most negative normalized result was at $r=0.0017$, $s=1.2r$, $\alpha_1=(8,-0.001716635215016809)$, $\alpha_2=(8.00353639141585,-0.003146136403558852)$, $u(0)=(0.03,0.12)$, $\tau=187.89052241659954$. Original DOP853/Radau values were $Q=-5.77984922541\,10^{-8}$ and $-5.77984922685\,10^{-8}$, with normalized values $-0.27182677128030$ and $-0.27182677128191$. At all 31 upward events, $J_u,J_v<0$ and $E_1,E_2>0$.

Two separate populations starting on the long mixed-growth return resolved 27 and 25 upward events in 84 evaluations. Both defects remained negative. The closest individual potential to an orthogonal displacement had $r=0.0013590607071906203$, $s=0.010858342902598057$, $\alpha_1=(5.833784817532832,-0.001359102079701621)$, $\alpha_2=(5.873065074167744,-0.020346586295994225)$ and $u(0)=(0.08097189696610024,0.22770548769750698)$. At elapsed $\tau=569.0025715661$ and $569.0025715717$, the separate unreset solvers gave $E_1/(\|\overline F_1\|\|v-u\|)=+0.089468882484$ and $+0.089468882493$. The physical gap is $0.01538540033$ and both individual potentials differ between terminal states by approximately $+3.06181754\,10^{-6}$. On the positive-growth family, another 168 evaluations optimized this angle in both directions and all 100 resolved upward returns had $E_1>0$. Counts refer to evaluations and can include repeated seeds.

```sh
python scripts/falsify_k2_work_threshold.py --seed 20261130 --count 128 --horizon 1000 --samples 176 --verify 5
python scripts/falsify_k2_work_slope.py --conditional --conditional-family interior-threshold --conditional-objectives one-sided E1-min --require-interior-same-sign both --require-aligned --horizon 1000 --de-generations 2 --de-popsize 2 --replay 1 --seed 20261130 --threshold-epsilon-log-span 7.6
python scripts/falsify_k2_work_slope.py --conditional-e1 both --horizon 28 --de-generations 3 --de-popsize 3 --replay 1 --seed 20261128
```

### 2026-11-28 — Backward search from a flat signed-work contact

We prescribed a common terminal state $x_*$ and equal physical velocity there by setting $\alpha_2=\alpha_1+(s-r)f(x_*)$. Backward integration then asks whether an earlier point is common to the two clocks. Of 244 trials, 243 had a nonempty time window after imposing the canonical rate and initial-state bounds. We found 37 earlier individual-coordinate crossings in 36 cases. Eleven independently replayed crossings left a resolved gap in the other coordinate. No common predecessor was verified.

The closest independently verified case had $x_*=(0.04389403433284119,0.02371321788723171)$, $r=0.0959467265415663$, $s=0.30062224465686627$ and $\alpha_1=(0.9066882937295531,0.7908962150562401)$ in the clock before rescaling. At backwards elapsed $0.12760323263$, the first coordinates agree. The other-coordinate gaps were $-1.44177691989\,10^{-6}$ and $-1.44177692170\,10^{-6}$ on the independent DOP853/Radau integrations. An earlier crossing sets the canonical first interval to one by multiplying both rates and both growth vectors by its elapsed time. A smaller raw gap of $3.85\,10^{-7}$ failed the crossing-time resolution check.

A strict contact diagnostic held for all 203 nonuniform and 41 uniform-heterogeneous prescribed states. If $F_*=F_1(x_*)=F_2(x_*)$ and $D'=\nabla(F_2-F_1)(x_*)$, then $F_*^T D'F_*<0$ in all 244. In the named mixed contact the two eigenvalues of $D'$ were $-1.14374249,-0.30137352$ and the quadratic form was $-0.51592731$. In the uniform-heterogeneous control they were $-0.84,0$ and the quadratic form was $-0.35459212$. These contacts were imposed; the missing earlier full state match remains essential to C3a.

```sh
python scripts/falsify_k2_tangent_predecessor.py --count 240 --seed 20261130 --horizon 20 --samples 100 --verify-count 8
```

### 2026-11-28 — A terminal contrast match below double precision

For $r=7$, $s=7.1$, $u(0)=(0.22,0.65)$ and $\tau=0.01$, write $\alpha_1=(A+b,A-b)$ and $\alpha_2=(A_2+b_2,A_2-b_2)$. We fitted scan 2 and the half-contrast of the terminal logits. Continuing in $b$ took the fit around the fold in $A$. The terminal half-mean gap stayed positive. At $b=8$ the original DOP853/Radau refits gave $+2.52780324804\,10^{-7}$ and $+2.52780327323\,10^{-7}$. At $b=10.76576280399$, $A$ crosses its initial-equilibrium mean value, but $b$ exceeds its equilibrium value by 26.1515 and the initial speed is 7.45217. The fitted path continues through this point. At $b=20$ the double-precision mean is at the numerical floor. A 48-digit refit in physical coordinates gives $+1.04790125962237\,10^{-14}$.

The same physical Taylor continuation through $b=28$ gave $A=-18.64706422614186882238$, $A_2=-18.91345085794389551929$, $b_2=28.40000000000000000000679$. Define these values by satisfying both scan-2 equations and the scan-3 logit half-contrast equation on the continued branch. The scan-2 physical residual was below $3.2\,10^{-56}$ at 48 digits. The initial speed is 14.3827 and all four growth rates are inside the box. The scan-3 half-mean gap was $+3.84756089934313069715357\,10^{-21}$ at both 48 and 68 digits. The two physical coordinate differences were $+8.79307243982\,10^{-22}$ and $+1.76304861086\,10^{-22}$. **C0 remains open.**

On a different continuation, fixing $A=-1$ and moving the initial logit half-contrast toward zero took 44 accepted steps without a change of the terminal mean sign. At initial logit half-contrast $-0.002$, the branch from the original witness has $b=1.90332016727$. Its original-IVP terminal mean gaps were $+6.32353524410\,10^{-6}$ and $+6.32353519536\,10^{-6}$. The small-contrast root with $b\approx-0.0279983$ belongs to a different branch in this slice.

```sh
python scripts/falsify_k2_uniform_continuation.py --mode inward --stationarity-only --verify
python scripts/falsify_k2_uniform_continuation.py --mode inverse --stationarity-only --verify --b-target 4.5 --b-target 5 --b-target 6 --b-target 8 --b-target 12 --b-target 20
python scripts/falsify_k2_uniform_continuation.py --taylor-point 25 -15.60856279744170627652722198222357726954497354142424 -15.83154226597658764186248248361889285580782253494412 25.35714285714285714491407306806585584497019787717793 --taylor 48 --taylor-check-digits 68 --taylor-b-step .5 --taylor-target 26 --taylor-target 28
```

### 2026-11-28 — A return within 0.26% of the exact third-match slope

At a common state, the signed-work return must have $Q'=\|D(u)\|^2=\|D(v)\|^2$, where $D=F_2-F_1$. Define $M_{\min}=Q'/\min(\|D(u)\|^2,\|D(v)\|^2)$ and $M_{\rm mean}=2Q'/(\|D(u)\|^2+\|D(v)\|^2)$. **Numerical PASS** for $M_{\min}<1$ at the resolved upward returns in these populations. Five rounds of recentered differential evolution resolved 389 upward returns in 420 evaluations, with both slope defects negative and both separate potential gaps positive. An additional projection search resolved 145 upward returns in 168 evaluations. Counts are of evaluations, including reused starting points.

The closest independently refitted case had $(r,s)=(0.001069720550249709,0.0015759934073562804)$, $\alpha_1=(4.2650020747431725,0.5699625672043714)$, $u(0)=(0.003022511796278246,0.0013503346967332483)$ and $\alpha_2=(4.265472436462476,0.5594886447125259)$ from the scan-2 shot. The upward return is the root of $Q(1+\tau)$ on $[16.99,17.77]$. Both independent original-IVP refits give $M_{\min}=0.997403302569$, $M_{\rm mean}=0.997402679787$ and a physical gap of $1.3984562900\,10^{-6}$.

| Original-IVP measurement | DOP853, $10^{-12}/10^{-14}$ | Radau, $10^{-13}/10^{-15}$ |
| --- | ---: | ---: |
| Elapsed $\tau$ | 17.682588608696925 | 17.682588608700065 |
| $Q'$ | $1.03255110518054\,10^{-8}$ | $1.03255110517618\,10^{-8}$ |
| $J_u$ | $-2.68949606710\,10^{-11}$ | $-2.68949606719\,10^{-11}$ |
| $J_v$ | $-2.68820325312\,10^{-11}$ | $-2.68820325322\,10^{-11}$ |
| Scan-2 logit mismatch | $2.74\,10^{-13}$ | $1.16\,10^{-13}$ |

We also tested $G_j=1-M_{\rm mean}-[E_j/(\|\overline F_j\|\,\|v-u\|)]^2$, where $E_j=\Phi_j(v)-\Phi_j(u)$ and $\overline F_j$ is the segment-average physical field. **FALSIFIED** for $G_2>0$ on upward returns. On the pair above $G_2=-0.00003855845676$ and $-0.00003855845599$. The $G_1$ version survived these 145 upward returns. Its closest replay gave $+0.00005261326302$ and $+0.00005261326377$. Both potentials remained positive in this example. A separate first search for returns with base growth magnitude ratio 1.5–6 and both physical speeds appreciable on both paths resolved 65 upward events in 84 evaluations. None met the physical-speed filter, so that search gives no sign verdict in the doubly moving sector.

Exact single-case reproduction, including independent scan-2 fits and root refinement:

```sh
python scripts/falsify_k2_work_slope.py --case '{"name":"sharp-projection","rho1":0.001069720550249709,"rho2":0.0015759934073562804,"alpha1":[4.2650020747431725,0.5699625672043714],"u0":[0.003022511796278246,0.0013503346967332483],"tau":17.6825886087}' --bracket 16.99 17.77
```

### 2026-11-28 — Testing two potential equalities where the Prover’s velocities straddle

Set $W_A(x)=\delta_1\dot z_{1,0}(x)-\delta_0\dot z_{1,1}(x)$ and $\widetilde Q=\sum_i\delta_i[\psi(v_i)-\psi(u_i)]=\kappa E_2-E_1$, with $\psi(x)=x^2/2-x^3/3$. A common state gives $Q=\widetilde Q=0$. We targeted the sector $W_A(u)W_A(v)<0$ on strict same-sign, aligned decreasing paths, especially after the smaller-$\delta$ forcing crosses upward. Among 246 fitted designs through elapsed time 36, 201 qualified, 65 had an upward forcing crossing, and 47 entered the straddling sector. Six designs entered that sector after the forcing crossing. The 2,322 usable samples inside straddling windows included 350 after the forcing crossing. **Numerical PASS** for exclusion of a simultaneous return in this search. Neither scalar had an individually sign-bracketed zero inside an observed straddling window. Sampling can miss a tangency or a short window.

For a joint distance, take the maximum of the absolute segment-normalized $Q$ and $\widetilde Q$. Replaying 14 selected times from the six post-crossing designs confirmed two distinct cases after identifying node and particle-hole reflections. The smallest verified distance was **0.999854314787915**. At $(r,s)=(0.20698085790874357,0.43624475269900187)$, $\alpha_1=(-1.6924339242616044,2.163859997355937)$, $\alpha_2=(-1.9671955262176795,5.235836277551701)$ and $u(0)=(0.8880293188187148,0.973394772619053)$, the forcing crosses at $\tau=0.68090971197$. At $\tau=5.014839986759411$ the two normalized values are $+0.998741745764$ and $+0.999854314788$. Both original methods retain $W_A(u)\simeq+3.43\,10^{-8}$, $W_A(v)\simeq-1.23781\,10^{-4}$ and a state gap of 0.09433168. A smaller preliminary distance of 0.931732 failed the independent Radau straddling check.

A second pair gave 0.999999221234137 at $\tau=7.459153347524828$, for $r=0.035760910204478226$, $s=0.13795766429942094$, $\alpha_1=(-1.6375967601875545,4.605405271772547)$, $\alpha_2=(-1.9336679659270448,17.95618448787879)$ and $u(0)=(0.5630607795047189,0.9645968414007916)$. The two methods retained the opposite $W_A$ signs at this interior window time. Separate runs use DOP853 at $10^{-12}/10^{-14}$ and Radau at $10^{-13}/10^{-15}$.

```sh
python scripts/falsify_k2_regime_a.py --count 192 --seed 20261129 --samples 224 --horizon 36 --c7b-neighborhood > /tmp/k2-regime-a.jsonl
python scripts/falsify_k2_work_straddle.py --input /tmp/k2-regime-a.jsonl --horizon 36 --samples 192 --replay 2 --sweep 1 > /tmp/k2-straddle.jsonl
python scripts/falsify_k2_work_straddle.py --replay-scout /tmp/k2-straddle.jsonl --horizon 36 --samples 192 --replay 2
```

### 2026-11-28 — The closest monotone orbit with a genuine velocity switch

**Numerical PASS for the C12a chord bound on this search.** Of 3,500 tied-speed designs, 1,801 were accepted, 1,651 changed the dominant speed coordinate, and 1,096 combined that change with coordinatewise strict monotonicity. The tightest switching monotone orbit gave $\|\dot z(1)\|_\infty /\|z(1)-z(0)\|_\infty=0.99999999992897770891878285182245$. The unscaled chord exceeds the terminal speed by $1.79802322678868\,10^{-10}$. For this single-flow test, one may reflect the recorded decreasing orbit to obtain the increasing representative below.

Use $r=0.004120355245370179$, $\alpha=(2.531593436850118,2.531671434867502)$, $x(0)=(0.998277542663168167,0.9982937408205084062)$ and interval $[0,1]$. The interior tie is at $t_*=0.580088625727733193785992225030$, with $x(t_*)=(0.99960287031308908328,0.99960660987100682802)$ and both logit speeds $2.53163225144675229855$. The final state is $(0.99986279698189168289,0.99986408928213712610)$. The signed difference of absolute logit speeds changes from $-4.60708156537\,10^{-12}$ initially to $+9.01489459181\,10^{-13}$ finally. DOP853 and Radau gave ratios 0.9999999999289777 and 0.9999999999289756. Because subtracting those nearly equal speeds loses precision, 40- and 60-digit physical Taylor integrations independently refined the tie in $[0.57,0.60]$ and reproduced the quoted ratio. This is a true within-interval switch, distinct from the earlier tight short chord whose switch preceded its measurement window.

```sh
python scripts/falsify_k2_secant_operator.py --design tie --seed 20261130 --count 3500
python scripts/falsify_k2_speed_precision.py --dps 40 60
```

### 2026-11-28 — The two field norms can agree at a false third match

**FALSIFIED** for the strengthened scalar test that combines both interval signed-work equalities with positive slope and $\|D(u)\|^2=\|D(v)\|^2$ at scan 3. We followed a single upward $Q=0$ event while varying the fitted pair, then solved the sign-bracketed equation $(D(v)-D(u))\cdot(D(v)+D(u))=0$ on that branch. Each solver refitted scan 2, followed the event, solved for the balance and replayed the other solver’s resulting parameter. The common slope defect $J=Q'-\|D(u)\|^2$ remained negative. The full vector still differs at both balances.

| Elapsed root, DOP853 / Radau | Common $\|D\|^2$ | $Q'/\|D\|^2$ | Common $J$ | Physical state gap |
| --- | ---: | ---: | ---: | ---: |
| 14.50280977411562 / 14.50280977504733 | $4.39839125\,10^{-6}$ | 0.996768455910 | $-1.42135953\,10^{-8}$ | $3.71364309\,10^{-5}$ |
| 15.83911992935676 / 15.83911992990040 | $4.08206592\,10^{-6}$ | 0.990913133049 | $-3.70931899\,10^{-8}$ | $4.92644727\,10^{-5}$ |

For the first row $(r,s)=(0.001063754186009015,0.002279532018807257)$, $\alpha_1=(3.6155304291387362,0.5161882084983136)$, $\alpha_2=(3.616720827608118,0.4910732736352019)$ and $u(0)=(0.007044117132538892,0.0020002282907717345)$. For the second, $(r,s)=(0.0012117974002672537,0.0024805289577671634)$, $\alpha_1=(4.189896535530241,0.39213656451123996)$, $\alpha_2=(4.191112954999439,0.3749068587275165)$ and $u(0)=(0.008621885334747167,0.005492650297596402)$. These are printed approximations to the continuous balance roots along the two fixed parameter paths in the script. The raw field-square differences at opposite ends of the path brackets were $+1.51665\,10^{-12},-7.88561\,10^{-13}$ and $-3.24010\,10^{-12},+7.92851\,10^{-12}$, respectively. The relative imbalance at the roots was below $2.5\,10^{-15}$ under DOP853 ($10^{-12}/10^{-14}$) and Radau ($10^{-13}/10^{-15}$).

```sh
python scripts/falsify_k2_work_balance.py --edge projection
python scripts/falsify_k2_work_balance.py --edge sharp
```

### 2026-11-28 — Upward returns while both physical coordinates are moving

Optimizing the smaller node-speed fraction across the two original flows produced a verified upward return above 5% on both flows. Set $(r,s)=(0.005814974893409488,0.008368559083935972)$, $\alpha_1=(0.3939146528397208,0.19328469412721064)$, $u(0)=(0.010476902852837155,0.0012405417675484024)$ and use the scan-2 fit $\alpha_2=(0.3962164955799781,0.17257716796004796)$. The upward return in $[24.02749,24.57045]$ occurred at elapsed $\tau=24.040661195925$ and $24.040661195792$. The DOP853 and Radau state gaps were 0.004372586267857 and 0.004372586267922. At the return the physical velocity pairs were $(0.00273249801,0.05038893570)$ and $(0.00293584719,0.04677604317)$, with slower/faster fractions 5.423% and 6.276%. The minimum across the two paths had been 0.788% in the first optimization round. Here $E_1=E_2=+6.476223145\,10^{-5}$, $J_u=-3.083964782\,10^{-6}$ and $J_v=-3.159818059\,10^{-6}$.

Starting from this pair, six populations optimizing either the slope or the first potential angle resolved 232 upward returns in 504 evaluations. Of these, 23 met the base growth ratio, speed floor and two 5% fractions. All 23 had positive $E_1$ and both $J$ negative. Among the independently replayed eligible finalists, the largest $M_{\min}$ was 0.8097097743, with $(r,s)=(0.003578759538843401,0.005280466768428053)$, $\alpha_1=(0.27682898401312017,0.18002781812811128)$, $\alpha_2=(0.2782559141150906,0.17195508709074606)$ and $u(0)=(0.013600535978905646,0.0024630501369893943)$ at $\tau=33.11021245496$ and $33.11021245499$.

The smallest verified $E_1/(\|\overline F_1\|\|v-u\|)$ was $+0.21894278094$ on both solvers, for $r=0.005487147925807516$, $s=0.007820885243722904$, $\alpha_1=(0.387777560822164,0.25126295625542017)$, $\alpha_2=(0.38985893345564815,0.23445765614815925)$ and $u(0)=(0.012990399635368017,0.0016590852141200375)$. At elapsed $\tau=17.455778351050$ and $17.455778350921$, the physical velocities were $(0.02190423586,0.05471098825)$ and $(0.02189865594,0.05301676345)$. **Numerical PASS** for the strict slope defect and separate potential on these eligible events. This subset has genuine two-coordinate motion.

```sh
python scripts/falsify_k2_work_slope.py --conditional --conditional-objectives motion --seed 20261130 --horizon 30 --de-generations 1 --de-popsize 2 --conditional-rounds 2 --replay 1
python scripts/falsify_k2_work_slope.py --conditional --conditional-moderate-motion --conditional-objectives one-sided E1-min --conditional-anchor '{"name":"moving-seed","rho1":0.005814974893409488,"rho2":0.008368559083935972,"alpha1":[0.3939146528397208,0.19328469412721064],"u0":[0.010476902852837155,0.0012405417675484024],"tau":24.0406611958}' --horizon 50 --de-generations 3 --de-popsize 3 --conditional-rounds 3 --seed 20261203 --replay 1
```

In Track A’s C12a convention the terminal fastest component is labeled 1. Swapping the two labels on the increasing high-precision speed-tie orbit reported above puts it in **Branch II**, with $\alpha_0=2.531671434867502>\alpha_1=2.531593436850118$ and $x_0(t_*)>x_1(t_*)$.

### 2026-11-28 — Orientation of the two known decreasing geometric returns

We checked the sign convention in Track A’s clock-lag identity on the two named decreasing paths. In the normalized chart $\delta_0>\delta_1>0$, set $q=x_1$ and $y(q)=v_0(q)-u_0(q)$ at equal values of $q$, allowing the clocks to differ. **Both examples have $W_A<0$ at scan 2 and $y<0$ inside the loop.** They therefore lie outside the proposed $W_A>0$, $y>0$ hypothesis. Their positive clock lags come from $D_1(u)$ outweighing the negative coupling contribution $s y$ in the numerator $s y+D_1(u)$.

| $(r,s)$ | $W_A$ at scan 2 | Sampled interior $y$ | Sampled $s y+D_1(u)$ | $t_v-t_u$, DOP853 / Radau |
| --- | ---: | ---: | ---: | ---: |
| $(0.17547888270240236,0.610846949612748)$ | $-7.2118813964\,10^{-4}$ | $[-4.0713\,10^{-4},-4.1120\,10^{-6}]$ | $[0.01379179,0.03533301]$ | $+0.619345949871$ / $+0.619345949682$ |
| $(0.001,1)$ | $-2.537277\,10^{-13}$ | $[-3.9709\,10^{-9},-4.3140\,10^{-11}]$ | $[0.0001527713,0.0002454968]$ | $+0.543028902558$ / $+0.543028816494$ |

For the first case $\alpha_1=(-0.8200660799064746,0.22245347319900513)$, $\alpha_2=(-1.740476492567676,1.7056372676985352)$ and $u(0)=(0.4118196202660086,0.8596866209374964)$. Radau found the return at elapsed times $(t_u,t_v)=(0.6283073304501,1.247653280132)$ and state $(0.2594939032842,0.7740896533645)$. For the second, $\alpha_1=(-0.004673303518220132,0.0012901478313133482)$, $\alpha_2=(-2.3431531690049483,3.2024624791294474)$ and $u(0)=(0.30837509244712935,0.8072339605974098)$. Its Radau times were $(0.2394317404840,0.7824605569776)$ and state $(0.3077588635920,0.8068645112870)$. One return was sign-bracketed in each 480-point phase audit. An earlier unresolved tangency is possible.

The two solvers used original unreset IVPs at $10^{-12}/10^{-14}$ and $10^{-13}/10^{-15}$. On each, all 320 interior phase probes had $y<0$. All 322 probes of the complete direct and logit integration-by-parts integrands were positive. In the Radau runs the first and second integrated logit terms were $(+0.627290850632,-0.007944900951)$ and $(+0.543046626173,-0.000017809700)$. Independent quadrature of each identity reproduced the observed lag within $10^{-10}$ on the same solver. The lag sign in the opposite orientation requires a separate test.

```sh
python scripts/falsify_k2_clock_work.py --samples 320
```

### 2026-11-28 — A genuine positive-orientation return in the remaining geometric case

**FALSIFIED** for the proposed geometric exclusion that $W_A(x_2)>0$, $g_{\rm small}(x_2)<0$ and $p_0(x_2)>p_1(x_2)$ prevent the decreasing paths from meeting again. They meet at **different** known times. In the normalized chart take $r=0.20698085790874357$, $s=0.43624475269900187$, $\alpha_1=(-1.6924339242616044,2.163859997355937)$, $\alpha_2=(-1.9671955262176781,5.2358362775516225)$ from the scan-2 shot and $u(0)=(0.8880293188187148,0.973394772619053)$. At scan 2, $\delta=(0.75907755683,0.32033695376)$, $g=(+0.0545215123,-0.1921465268)$, $(p_0,p_1)=(0.22764036,0.02296425)$ and $W_A=+0.14744573546$. The small forcing crosses upward after 0.680909712.

The two original IVPs reach $(0.21950903556,0.93680359209)$ at the elapsed times below. The normalized transverse determinant at the return is $-0.0215595$ and $W_A=-0.00350200737$. The 320 interior matched-$x_1$ probes gave $0.0001544764\le v_0(x_1)-u_0(x_1)\le0.01958370$. The shared scan itself was excluded by requiring a return after elapsed 0.001 on both clocks and a phase departure beyond the independent scan-2 fitting error.

| Original-IVP clock | $t_u$ | $t_v$ | $t_v-t_u$ |
| --- | ---: | ---: | ---: |
| DOP853, $10^{-12}/10^{-14}$ | 1.61195647792840 | 2.66604968986623 | $+1.05409321193783$ |
| Radau, $10^{-13}/10^{-15}$ | 1.61195647783866 | 2.66604968933743 | $+1.05409321149877$ |

The direct clock numerator $s y+D_1(u)$ **changes sign**, from $-0.004412500618$ at the shared scan to positive values as large as $+0.01741930657$. It vanishes at $x_1=0.969237322876$ on both solvers. The complete logit integration-by-parts integrand was positive on all 322 probes, spanning $[2.26171635,239.07946374]$. Its two integrated terms were $+0.92224803837$ and $+0.13184517313$ in Radau. Independent quadrature recovered that solver’s observed lag to $3.8\,10^{-13}$ for the direct identity and $9.7\,10^{-14}$ for the logit identity. This witness leaves the sign of the **total** lag in the general pocket open.

A new screen of 244 fitted records found 169 ordered, aligned pairs with positive initial $W_A$, including 63 saved small-forcing upward crossings. Through elapsed 100, a resolved negative $W_A$ occurred on the base path in 19 designs, on the other path in three and on both in three. Only the named pair produced a sign-bracketed first return in the targeted orientation. Eight diffusion-gap continuations of this pair gave three qualifying positive lags. With $s=0.5279503106151052$ and the same normalized base inputs, $\alpha_2=(-2.078068988798411,6.550289760803361)$ and the closest lag in that continuation was $+0.825140261177$ and $+0.825140261261$ at Radau elapsed times $(1.350498103421,2.175638364682)$.

```sh
python scripts/falsify_k2_regime_a.py --count 192 --seed 20261129 --samples 224 --horizon 36 --c7b-neighborhood > /tmp/k2-regime-a.jsonl
python scripts/falsify_k2_lag_sign.py --geometry /tmp/k2-regime-a.jsonl --geometry-horizon 100 --samples 96 --verify 2
python scripts/falsify_k2_clock_work.py --case upward-pocket --samples 320
```

### 2026-11-28 — The terminal-fast coordinate can lose to its own chord

For C12a, the simpler claim that the terminal-fast node's **own** chord exceeds its terminal speed is **FALSIFIED** in both monotone branches. Orient the flow to increasing logits and label the terminal-fast node 1. Write $v_*=\dot z_1(h)$ and $c_i=(z_i(h)-z_i(0))/h$. In 1,096 monotone switching orbits, 16 had $c_1<v_*<c_0$ (5 of 503 Branch I and 11 of 593 Branch II). No orbit had both chords below $v_*$. All six selected winners replayed with an original logit DOP853 solve and a separate physical Radau solve.

| Branch, $h=1$ | $r$ | $\alpha$ | $x(0)$ | $v_*$ | $(c_0-v_*,c_1-v_*)$ |
| --- | ---: | --- | --- | ---: | --- |
| I | 0.47979030924531707 | $(-8.584781631886266,0.5030720731102218)$ | $(0.0037451857348501935,0.08599710484008127)$ | 0.00579820487346 | $(+0.198759803974,-0.000433989844)$ |
| II | 0.9667389883454423 | $(9.234803261048743,1.6799788746982567)$ | $(0.10479445006468638,0.390497154170659)$ | 2.6497690379751 | $(+3.577506453598,-0.305198409469)$ |

The two methods reproduced the Branch II speed switch at $t=0.88727362250$ and both chord margins within $3\,10^{-13}$. Splitting the chord at the tie gives node-1 excess $A_1=0.002160123633$ and deficit $D_1=0.307358533102$. The other node covers that deficit. Native Track A subsequently supplied an analytical argument for the full two-node maximum-chord inequality and finite C3a. The official Pass 3 at `7ffef3c` records the general-graph two-rate chord bound and a reduction of the infinitesimal K₂ problem. The full finite C0 is open.

```sh
python scripts/falsify_k2_chord_deficits.py --seed 20261130 --count 3500 --replay 3
```

### 2026-11-28 — Calibrating independent clocks at a geometric intersection

A direct C0 search now evolves two uncalibrated flows from the same initial state and tracks two further transverse geometric intersections. Let the original arrival times be $(T_{u,1},T_{v,1})$ and $(T_{u,2},T_{v,2})$. Multiplying each model’s diffusion and growth parameters by its own first arrival time synchronizes its first two scans at 0 and 1. The second intersection would be a third match if $L=T_{v,2}/T_{v,1}-T_{u,2}/T_{u,1}=0$. The search enforces separated interior events, ordered distinct canonical diffusivities, bounded canonical growth and the initial-state exclusions. It compares full state vectors again at equal canonical times. An event can leave its tracking window as parameters vary.

Three families with 26 continuation directions each produced 230, 405 and 339 connected parameter checkpoints. All three kept $L>0$ on their tracked arcs. The closest independently replayed values in the three expanded sweeps were $+0.0237090271$, $+0.0188111636$ and $+0.0165134062$. For the last one, the canonical parameters from DOP853 were $(r,s)=(0.07839447764241984,0.24077201885505975)$, $\alpha_1=(2.5946989919428134,-1.810754215518615)$, $\alpha_2=(2.6392133714921835,-1.8259767243844254)$ and $x(0)=(0.24,0.76)$. The two elapsed times after scan 2 were 0.06130519817 and 0.07781860437. At the base time the simultaneous physical mismatch was $(-0.00420193727,+0.00453183976)$. DOP853 and Radau returned $L=+0.016513406203$ and $+0.016513406160$. These finite continuations leave C0 open.

```sh
python scripts/falsify_k2_phase_clock.py --family c7b --span .62 --steps 12 --random-directions 20 --seed 20261130
python scripts/falsify_k2_phase_clock.py --family mixed035 --span .62 --steps 12 --random-directions 20 --seed 20261130
python scripts/falsify_k2_phase_clock.py --family mixed020 --span .62 --steps 12 --random-directions 20 --seed 20261130
```

### 2026-11-28 — Both forcing-order shortcuts fail at the first synchronous node return

**FALSIFIED** for both proposed time orderings in the remaining decreasing $K_2$ case. Let $t_1$ here denote elapsed time from scan 2 to the first later zero of $v_1(t)-u_1(t)$. Write $g^u=D_1(u)/p_1(u)$ and $g^v=D_1(v)/p_1(v)$, using the same physical field difference $D=F_2-F_1$ on the two orbits. Let $t_g^u,t_g^v$ be their first upward zeros. A positive rescaling of either forcing preserves its zero and sign. Each pair below starts in the normalized positive-orientation sector with $g_1<0$ and both coordinates decreasing.

| Case | $t_g^v$ | $t_1$ | $t_g^u$ | $(g^u,g^v)$ at $t_1$ | $v_0(t_1)-u_0(t_1)$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 066 | 0.6809097120 | 0.6911773525 | 0.9341515206 | $(−0.11285045,+0.00295352)$ | +0.019433704 |
| 066, diffusion gap $\times1.4$ | 0.5155190733 | 0.5343831350 | 0.8046477975 | $(−0.16224662,+0.00672258)$ | +0.018191328 |
| 066, diffusion gap $\times0.85$, base $\alpha_0+0.035$ | 0.8230326767 | 0.8112592430 | 1.0702062665 | $(−0.10015925,−0.00286813)$ | +0.020267490 |
| Second component below | 0.2742679815 | 0.3337767974 | 0.3044182178 | $(+0.00390990,+0.00657852)$ | +0.000162169 |

For the third row, retain $r=0.20698085790874357$ and $x(0)=(0.8880293188187148,0.973394772619053)$ from 066. Set $s=r+0.85(0.43624475269900187-r)$, $\alpha_1=(-1.6924339242616044+0.035,2.163859997355937)$. The scan-2 shot gives $\alpha_2=(-1.8894057308991088,4.724749542262967)$. The logit forcing on the rival at $t_1$ was $-0.00286812564097$ in DOP853 and $-0.00286812563998$ in Radau. The physical derivative of the node-1 gap was positive, $+0.004078548570$. At the same diffusion gap, changing the base growth offset from 0 to 0.035 takes $g^v(t_1)$ from $+0.00093912537$ to $-0.00286812564$. The independent offset roots were 0.008828462264 and 0.008828462164. Even at equality, the node-0 gap was $+0.01970638$. All four rows retained a resolved node-0 gap at the first node-1 return. No node-0 downward crossing was resolved through elapsed time 12. These orderings give no C0 counterexample.

```sh
python -B scripts/falsify_k2_pocket_clock_zero.py --factors 1 1.4 --samples 320
python -B scripts/falsify_k2_pocket_clock_zero.py --factors .85 --alpha0-offset .035 --samples 320
python -B scripts/falsify_k2_pocket_clock_zero.py --case second-pocket --samples 320
```

### 2026-11-28 — A second geometric component with near-equal positive growth offsets

**FALSIFIED** for excluding the geometric return or a negative endpoint $W_A$ when $1.01\le\delta_0/\delta_1\le1.2$. The same admissible pair exhibits both phenomena. Set $(r,s)=(0.1312650517428685,0.1785491357164557)$, $\alpha_1=(-4.676307636654071,2.1290599034980984)$ and $x(0)=(0.0012727163835445131,0.011617056788524831)$. The original scan-2 shot gives $\alpha_2=(-6.999521190536936,2.1771315723500066)$. The coordinates below use the decreasing chart obtained by interchanging the nodes and replacing $x$ with $1-x$. There $\delta=(0.52848487216,0.46957283801)$, $\delta_0/\delta_1=1.12545877738$, $(p_0,p_1)=(0.07335581,0.00157492)$, the raw scan-2 logit forcing is $(+0.00229107,-0.02255028)$, and $W_A=+0.03607063$.

| Independent original IVP | Base arrival | Rival arrival | Rival minus base | $W_A$ at intersection |
| --- | ---: | ---: | ---: | ---: |
| DOP853, $10^{-12}/10^{-14}$ | 0.439005071177864 | 0.440042229115552 | +0.001037157937689 | −0.0189485457911 |
| Radau, $10^{-13}/10^{-15}$ | 0.439005071172030 | 0.440042229109711 | +0.001037157937681 | −0.0189485457899 |

The intersection is at $(0.82862522016,0.99654096727)$ in the decreasing chart and has signed tangent determinant divided by the product of the two speeds $-0.00016115344$. The return bracket under both original fits gives the numerical lag interval $[0.00103534,0.00103897]$. The common node-1 clock returns earlier at 0.333776797420 with a positive node-0 mismatch.

For the independent endpoint test define $\psi(x)=x^2/2-x^3/3$, $\Psi(x)=\sum_i\delta_i\psi(x_i)$ and let $U(c)$ be the point on the base trajectory with $\Psi=c$. The two stable interior equilibria are $u^*=(0.05992633912,0.97365742288)$ and $v^*=(0.07992353730,0.97657888144)$, with largest Jacobian eigenvalues $-1.9984280,-2.0010982$. At $c_*=\Psi(v^*)=0.0797333428331$, the base reaches $U(c_*)=(0.08047263049,0.97466226609)$ at elapsed $3.09069145513$. The two solvers give $W_A(U(c_*))=-0.214431466481,-0.214431466444$ and $v^*_0-U_0(c_*)=-0.0005490931883$. Of 432 optimization evaluations, 256 had an eligible section and 92 also met the specified ratio band. All 92 had negative endpoint $W_A$. Counts include repeat evaluations. The later geometric intersection above was measured directly with separate clocks.

In the earlier 066 family, 440 clock-continuation checkpoints all gave positive lag. The closest of 411 checkpoints meeting the ordered growth, signed forcing, variance and orientation conditions had $(r,s)=(0.27369705624332413,0.5387911221277814)$, $\alpha_1=(-2.1888513426321237,2.8122323148916766)$, $\alpha_2=(-2.5305189125626315,6.567506422966286)$ and $x(0)=(0.8880293188187149,0.973394772619053)$. Original-IVP lag was $+0.049691016494$ and $+0.049691016503$. The overall minimum in the 440-point run, $+0.0023290245$, had positive small forcing at scan 2.

```sh
python -B scripts/falsify_k2_equilibrium_section.py --horizon 14 --seed 20261130 --de-generations 7 --de-rounds 3 --de-popsize 3 --verify 2
python -B scripts/falsify_k2_lag_sign.py --case '{"name":"second-pocket","rho1":0.1312650517428685,"rho2":0.1785491357164557,"alpha1":[-4.676307636654071,2.1290599034980984],"u0":[0.0012727163835445131,0.011617056788524831],"tau":14}' --samples 160 --verify 1
python -B scripts/falsify_k2_phase_clock.py --family upward-pocket --span .62 --steps 12 --random-directions 20 --seed 20261130
```

### 2026-11-28 — Testing the sign of the clock density itself

In the 066 component, 164 of 246 designs produced a qualifying positive-gap first geometric loop. **Numerical PASS** for positivity of the full logit integration-by-parts density on 12,136 sampled points there. With $(r,s)=(0.17704901928086442,0.29169571822911944)$, $\alpha_1=(-1.9520649998273327,2.126557489066577)$, $\alpha_2=(-2.091344139997027,3.88936061987229)$ and $x(0)=(0.9023303793057291,0.9754341116147821)$ the smallest replayed normalized density was $+0.747613569903$ and $+0.747613569901$. At $q=x_1=0.96489336637$ the two terms were $+2.35512132,+0.82819969$ and their combined scale was 4.25797649. The geometric lag was $+0.9835013670$ and $+0.9835013689$.

The relevant extremum for the Prover's ratio test is the maximum of $Y(q)=\operatorname{logit}v_0(q)-\operatorname{logit}u_0(q)$ at a common $q$. At that maximum $W_A(v)/[\kappa W_A(u)]$, with $\kappa=r/s$, was 0.860056098 on 066, 0.828080705 on its $\times1.4$ sibling and between 0.90325 and 0.90861 on four density finalists. All six had a positive first density term and positive scan-2 logit accelerations in both rival coordinates. The second component above comes closer. At $q=0.997778204901$ its peak ratio was 0.997959094061, and the two density terms were $+0.50991913,+0.00575693$. These are finite-search results on separate components.

```sh
python -B scripts/falsify_k2_clock_density.py --count 156 --tune 88 --samples 56 --finalists 4 --seed 20261210
```

### 2026-11-28 — C11′ occupancy threshold and spectral sign

**FALSIFIED** for interpreting Track A's empirical cutoff $\max_i z_i\le-3.86$ as necessary for a negative $w_1$ when $0<\beta_0<\beta_1$. Take $\rho=0.6494497778223819$, $\alpha=(-0.8658664353962865,-2.71851285412865)$, $x(0)=(0.12279051705100864,0.899026434151871)$ and elapsed $\tau=1.8031864638088342$. Then $\beta=(0.15630286762,3.42728460160)$, $w_1=-0.03843330035374$ (DOP853) and $-0.03843330035387$ (Radau), while $\max_i z_i=-3.764639735109$. Each solver independently refitted the constrained sensitivity and was replayed at both $10^{-12}/10^{-14}$ and $10^{-13}/10^{-15}$.

**Numerical PASS** for the separate spectral necessity $S=\lambda_{\max}(-\rho L+\operatorname{diag}\alpha)+\pi\cdot\beta<0$, where $\pi_i$ is the square of the normalized positive Perron eigenvector coordinate. This witness has $S=-0.857687647113$. In two searches (287 and 319 distinct ordered cases within their respective searches), all 144 and 162 cases with a resolved negative $w_1$ had $S<0$ and a stable low-wall linearization. Distinct counts across the two searches can overlap.

In an independent C12a check, 620 designs in each of the two proposed nonmonotone branches produced no orbit meeting all branch hypotheses. Targeted backward tie designs produced seven NM1 and 44 NM2 controls with the requested speed switch, all with the wrong terminal contrast. These counts give no test of the chord ratio inside either empty sampled subset.

```sh
python -B scripts/falsify_k2_c11_spectral.py --sweep 13 --de-generations 4 --de-popsize 3 --horizon 100 --samples 100 --replay 2 --seed 20261130
python -B scripts/falsify_k2_nonmonotone_chord.py --count 1240 --tune 0 --seed 20261208
```

### 2026-11-28 — Clock lag, density and the remaining node-order question

**Numerical PASS** for a strictly positive arrival lag at the resolved geometric returns in these runs. Of the 92 near-equal-$\delta$ sections above, 90 yielded a resolved first later positive-gap intersection. All 90 had positive lag. The other two gave no qualifying intersection. A separate search around the second component resolved 300 loops in 305 designs. All 24,600 interior samples and 600 endpoint evaluations of the full logit clock density were positive. Six selected loops survived independent original-IVP refits. The two searches can overlap.

| Target | Reproducible original inputs $(r,s,\alpha_1,x(0))$ | Independent result |
| --- | --- | --- |
| Smallest lag in the 300-loop search | $(0.12570876573758372,0.15621567069074693,(-5.061577069286062,2.302777784559599),(0.0007018781885015276,0.012293057645769597))$ | $\alpha_2=(-6.773959106121921,2.3340895493003337)$. $t_u=0.05686841285$, $t_v=0.05692499170$. $t_v-t_u=+0.0000565788504624$ / $+0.0000565788503980$. Radau's local numerical lag interval was $[0.0000325195383,0.0000806381626]$. Extending the integration horizon from 8 to 14 recovered the same event. |
| Highest $W_A(v)/[\kappa W_A(u)]$ at a true logit-gap peak | $(0.14406087447288562,0.16379643426080703,(-4.3804048508413755,2.043709465769097),(0.0008102505442303656,0.0069052279526325205))$ | $\alpha_2=(-5.205084835799043,2.063377660022651)$. The ratio was 0.99928083795797 / 0.99928083795782. At $q=0.998043240175$, the first density term was $+0.20848049$ and the full density was $+0.21502952$. |

In the independently clock-calibrated search on this component, 335 connected checkpoints yielded positive lag. At the closest one, canonical DOP853 parameters were $(r,s)=(0.13969726596199222,0.20232087751791794)$, $\alpha_1=(-4.935652484340431,2.306878765241744)$, $\alpha_2=(-8.027587908811912,2.3708294916112163)$ and $x(0)=(0.0012727163835445131,0.011617056788524831)$. The two replays gave lags $+0.000477620491$ and $+0.000477620503$ with elapsed base time 0.19536544. At the base arrival time the actual simultaneous state gap was $(-2.45810\,10^{-6},-1.19430\,10^{-4})$.

In two searches for a node-0 downcrossing before the first synchronous node-1 return, 28/34 and 15/15 designs qualified. All 43 qualifying evaluations had a node-1 return and positive node-0 gap there. The closest tested pre-return direction had the second component's original $r,s,\alpha_1$ and $x(0)=(0.0012727163835445131,0.00832943126290768)$. Its fitted growth in decreasing coordinates was $(-2.176622295385047,6.989036358753674)$. At elapsed $0.00561927872$, $\Delta z=(+9.43977\,10^{-6},-2.17192\,10^{-4})$ and $\Delta z_0/\|\Delta z\|=+0.043421734$ in both solvers. At $t_1=0.56192787198$, $\Delta z_0=+0.00227060349$ and $\Delta x_0=+0.00030368010$. A separate large-diffusion-ratio control did cross downward in the large-$\delta$ coordinate while the other gap was negative. It had equal scan-2 variances, and the small forcing stayed negative on both paths through elapsed 1,000. Among 12 perturbations, three kept that downcross and seven developed a small-forcing upward crossing, with no overlap.

```sh
python -B scripts/falsify_k2_section_lag.py --catalog
python -B scripts/falsify_k2_clock_density.py --seed 20261214 --samples 64 --width 1.75 --count 168 --tune 136 --finalists 2 --anchor '{"name":"near-equal-delta-original","rho1":0.1312650517428685,"rho2":0.1785491357164557,"alpha1":[-4.676307636654071,2.1290599034980984],"u0":[0.0012727163835445131,0.011617056788524831],"tau":8}'
python -B scripts/falsify_k2_phase_clock.py --family near-equal-pocket --span .25 --steps 10 --random-directions 16 --seed 20261212
python -B scripts/falsify_k2_pocket_clock_zero.py --synchronous-order-search --case second-pocket --horizon 12 --samples 104 --order-radius 2.4 --order-random 4 --order-replay 1
python -B scripts/falsify_k2_reverse_order.py --count 4 --samples 148
```

### 2026-11-28 — Following the exact slope while both scalar balances hold

At each checkpoint we refitted scan 2, solved $Q(1+\tau)=0$ on the same upward crossing and independently adjusted one growth/diffusion parameter direction until $\|D(v)\|^2-\|D(u)\|^2=0$. Thus only the common defect $J=Q'-\|D(u)\|^2$ remains to test. **Numerical PASS for $J<0$ on the tracked events.** The fixed-step search found 41 balances on 20 continuation arcs. A second, adaptive search found 64 balances on 14 arcs. No resolved $J$ sign reversal occurred in either. A parameter arc ends if its signed norm-difference or upward work bracket can no longer be followed.

The closest event across both searches had $Q'/\|D(u)\|^2=0.99760998722$. One root specification uses the projection edge in the script at height $-0.29828125000000005$ along seeded direction 6 of the adaptive run. On the DOP853 root use $(r,s)=(0.001,0.002250046315746529)$, $\alpha_1=(3.7803728534517362,0.4748456142883185)$, $u(0)=(0.004897422870352031,0.001457735630228775)$ and $\alpha_2=(3.781580625344012,0.445552601771896)$ from its scan-2 shot. Replaying **this fixed input** in the other solver produced the second row.

| Original-IVP measurement | $\tau$ | \(Q'\) | Common squared norm | \(J\) | State-gap norm |
| --- | ---: | ---: | ---: | ---: | ---: |
| DOP853, $10^{-12}/10^{-14}$ | 16.5327429130954 | $4.73174814944\,10^{-6}$ | $4.74308418126\,10^{-6}$ | $-1.13360318115\,10^{-8}$ | $3.13309605874\,10^{-5}$ |
| Radau, $10^{-13}/10^{-15}$ | 16.5327429130907 | $4.73174814946\,10^{-6}$ | $4.74308418127\,10^{-6}$ | $-1.13360318111\,10^{-8}$ | $3.13309605875\,10^{-5}$ |

Both solvers also independently determined the balance parameter and replayed each other's result. All four relative norm-square imbalances were below $3.4\,10^{-15}$. A finite nonzero slope defect remains even when the signed-work and field-norm tests both balance.

```sh
python -B scripts/falsify_k2_work_balance.py --profile --edge projection --width .4 --steps 6 --random-directions 4
python -B scripts/falsify_k2_work_balance.py --profile --adaptive --edge projection --width .46 --steps 4 --random-directions 1 --seed 20261215
```

### 2026-11-28 — Separating two nearly tangent arrival times in extended precision

Three consecutive designs in the second component retained a later positive-gap return whose lag was too small for the binary64 checker's conservative timing bounds. We independently refitted scan 2 in physical coordinates at 32 and 48 reported decimal digits, located the two arrival times using their velocity Jacobian, reintegrated from time zero, and bracketed the phase intersection at fixed node-1 occupancy. The two clock intervals were disjoint at each point. For the parameterization $s=r+(0.1785491357164557-r)\exp(-5.5\lambda)$, $\alpha_1=(-4.676307636654071\exp(\lambda),2.1290599034980984)$, keep $r=0.1312650517428685$ and $x(0)=(0.0012727163835445131,0.011617056788524831)$.

| Design | Base arrival | Rival arrival | Rival minus base |
| --- | ---: | ---: | ---: |
| Stored decimal endpoint, $s=0.13417680748488295$, $\alpha_{1,0}=-7.7625587368187405$ | 0.081414885684207 | 0.081421525554020 | $+6.63986981275\,10^{-6}$ |
| $\lambda=0.520$ | 0.068765711102813 | 0.068770815614210 | $+5.10451139718\,10^{-6}$ |
| $\lambda=0.535$ | 0.054495513309157 | 0.054499148374658 | $+3.63506550074\,10^{-6}$ |

At $\lambda=0.535$, the fitted original growth is $\alpha_2=(-8.17148143620829016755,2.13161269711777680409)$. The geometric return is $(0.9120837700247044,0.9988398906508586)$ in the decreasing chart, at distance 0.00830695809 in the maximum norm from scan 2. The physical phase gap at the two bracket ends had opposite signs, $+2.14076609\,10^{-12},-2.14078266\,10^{-12}$. The latest base arrival in that bracket preceded the earliest rival arrival by $3.18071232\,10^{-6}$. The original-IVP mismatch at their separate arrival times was below $8\,10^{-62}$ at the higher precision. The normalized tangent determinant was $-7.92646\,10^{-7}$. On this ray the negative small-forcing condition at scan 2 changes sign near $\lambda=0.53991303$ while the base clock is still about 0.04985. The three positive lags leave C0 open.

```sh
python -B scripts/falsify_k2_section_lag.py --continue --horizon 8 --lag-horizon 5 --samples 85 --continuation-steps 12
python -B scripts/falsify_k2_clock_precision.py --fractions endpoint .520 .535 --digits 32 48
```

### 2026-11-28 — Infinitesimal signed-work slope and two finite refits

For $\rho_2=\rho+\epsilon$ write $h=d\alpha/d\rho$ along the scan-2 fit, $K=\operatorname{diag}(p)h-Lx$ and $y=\partial_\rho x$. The limiting work is $P=K\cdot y$ after division by $\epsilon^2$. The slope defect of interest is $j=P'-\|K\|^2=y\cdot(J_FK+J_KF)$ with $J_K=\operatorname{diag}((1-2x)h)-L$. **Numerical PASS** for $j<0$ on 115 resolved upward $P=0$ events from 240 parameter evaluations. Of these, 91 events came from same-sign growth and 24 from mixed growth. DOP853 and Radau independently propagated the original constrained sensitivity at the three closest same-sign and closest mixed-growth cases.

The closest case uses $\rho=0.001$, $\alpha=(4.888796108827335,0.6853644524341288)$ and $x(0)=(0.002911714100970225,0.0009094591206428285)$. Here $h=(1.003304267482286,-41.65124027850747)$. At elapsed $10.407925176526$, both methods give $P'/\|K\|^2=0.998995511663$, $j=-0.04266612154$ and $\|K\|^2=42.47547729$. At the bracket endpoints 10.344272727273 and 10.700981532219, $P=-2.84240868$ and $+9.67871307$. The scan-2 sensitivity defects were $5.68\,10^{-12}$ and $7.60\,10^{-13}$.

| Finite diffusion increment | Independently fitted $\alpha_2$ (Radau) | Upward $\tau$, DOP853 / Radau | $(J_u,J_v)/\epsilon^2$ |
| ---: | --- | --- | --- |
| 0.001 | $(4.8897999740869365,0.6432402967004014)$ | 9.085620940849 / 9.085620940841 | $(−0.16223011,−0.16316196)$ |
| 0.0001 | $(4.888896444837886,0.6811946549639984)$ | 10.248861617730 / 10.248861617671 | $(−0.05091611,−0.05093188)$ |

The finite work changes sign on both brackets. In the smaller-increment case the endpoint work values were approximately $-2.81\,10^{-8}$ and $+6.80\,10^{-9}$. Original-IVP scan-2 logit mismatches were at most $1.40\,10^{-13}$. The limit and both finite settings leave an explicit deficit in the exact third-match slope.

```sh
python -B scripts/falsify_k2_work_sensitivity.py --count 84 --horizon 64 --samples 100 --verify 3 --de-generations 4 --de-popsize 3 --finite
```

### 2026-11-28 — Both time-change lower bounds can be negative on a positive-lag return

**FALSIFIED** for the shortcut $\max(\diamondsuit_u,\diamondsuit_v)>0$ on every positive-orientation first return. These are Track A's proposed lower bounds on $T_v-T_u$. On each decreasing path we used $i=1$ when $W_A>0$ and $i=0$ otherwise. In the path's own time the two integrands are $-D_i/F_{2,i}$ on $u$ and $-D_i/F_{1,i}$ on $v$. The integrals were split at orientation and forcing zeros. Each smooth piece was integrated with 16- and 32-point Gauss quadrature with subdivision if needed.

| Matched pair from the entries above | $\diamondsuit_u$, DOP853 / Radau | $\diamondsuit_v$, DOP853 / Radau | Geometric lag |
| --- | --- | --- | ---: |
| 066 | +0.496333753 / +0.496333755 | +0.839457793 / +0.839457795 | +1.05409321 |
| Diffusion gap $\times0.85$, base $\alpha_0+0.035$ | +4.79818901 / +4.79818895 | +6.39797820 / +6.39797811 | +6.66469704 |
| Second component, $\delta_0/\delta_1=1.12545878$ | −0.00199727152354 / −0.00199727152356 | −0.00138848184838 / −0.00138848184842 | +0.00103715794 |

Both bounds were negative in 260 of the 300 second-component designs. In the 164 designs around 066, the rival bound stayed positive throughout and the base bound was negative twice. In these two sets no computed lower bound exceeded the observed lag by $10^{-8}$. The simultaneous negative signs defeat positivity of the bounds as a stand-alone argument. The proposed lower-bound inequalities themselves survived.

Starting the integrals at the first later synchronous node-1 crossing gives stronger results on the three named pairs. The other node was strictly ordered at that time. The restarted Radau bounds $(u,v)$ were $(+0.63753114,+0.93278371)$, $(+4.96462252,+6.51914126)$ and $(+0.000364465988,+0.000371422086)$, respectively. We also tested the exact reduced numerator $D_1(v)+r(v_0-u_0)$ over the common-$x_1$ segment between that crossing and the geometric return. All 11 dual-method replays had positive minima. The closest, the 0.00005657885 lag witness above, gave $+2.22793731\,10^{-7}$ in DOP853 and $+2.22793638\,10^{-7}$ in Radau. Its reduced quadrature gave $+0.0000565788503781$, within $1.7\,10^{-14}$ of the Radau arrival-time difference.

```sh
python -B scripts/falsify_k2_clock_warp.py --samples 144
python -B scripts/falsify_k2_pocket_clock_zero.py --reduced-clock --samples 212 --horizon 12
```

The separate constant-weight identity from Track A uses the node logit velocities $a_i=\dot z_i^{(1)}(u)$ and $b_i=\dot z_i^{(2)}(v)$ at the same $q=x_1$. Its numerator is $N=g_0(v)(b_1-a_1)+(1-\kappa)(-b_1)(b_0-a_0)$. **Numerical PASS for $N>0$** on 38,048 sampled interior points and 928 endpoints of the 464 requalified loops. The integral of $N/[\delta_0p(q)a_1b_1]$ reproduced the observed lag on the independently replayed cases. The closest expanded-scale value was $+0.00010306214544$ at scan 2 on $r=0.13904937936568854$, $s=0.16233259281897972$, $\alpha_1=(-4.316494467150777,1.9452694124138543)$, $\alpha_2=(-5.295130506864784,1.968446018443617)$ and $x(0)=(0.0008298928567732345,0.0068911656584722735)$. At $q=0.99907598245452$ the two numerator terms were $-0.0000152475322,+0.0001356881323$. Their sum was $+0.0001204406001$ and the complete density was $+0.1718564994$. The measured lag was $+0.00175183575425$ with integration defect below $3.2\,10^{-14}$.

The peak and acceleration tests used a fixed raw node order on a continuation toward $\delta_0=\delta_1$. At the closest independently confirmed positive-gap loop, $r=0.6831044248514999$, $s=0.7036593995542084$, $\alpha_1=(-6.554423704818607,1.0550485914774417)$ and $x(0)=(0.0005466557653124246,0.004399172227298792)$. The ordered offset difference was $+0.000336305522$, the initial rival logit-speed ratio was 1.007438447874, the node-0 logit acceleration was $+0.00190359737$, and both solvers found lag $+0.00256924583$. Continuing the raw ray produced an acceleration zero and an offset tie after the signs defining the proposed sector had been lost.

```sh
python -B scripts/falsify_k2_clock_density.py --named-t17 --samples 76 --finalists 3
python -B scripts/falsify_k2_peak_boundary.py --seed peak --mode ray
```

The two time-change integrals were also recomputed after the first synchronous node-1 crossing on **all 464 loops**. Every loop had a positive node-0 gap at that crossing. Both restarted bounds were positive in every case, including all 260 where both full-interval bounds were negative. The smallest maximum of the two restarted bounds was on the 0.00005657885 lag witness. At elapsed $t_1=0.0032386735$ / $0.0032386754$, the other physical node differed by $+5.65855\,10^{-7}$. The DOP853 restarted bounds were $(+0.00004116406757,+0.00004165810809)$ and Radau gave $(+0.00004116406743,+0.00004165810794)$. Positivity here is a numerical result conditioned on reaching this ordered synchronous crossing before the geometric return. The existing node-0-first and no-node-1-return questions still matter.

### 2026-11-28 — A small field jump can precede a finite-time geometric return

**FALSIFIED for the original unrestricted near-contact scaling (T18B).** Let $D=F_2-F_1$, $x_2=u(1)=v(1)$ and $L=T_v-T_u$ at a later common point reached at elapsed times $T_u,T_v$. The scan-2 field difference can tend to zero while the time to the common point stays bounded away from zero. In this family the lag is positive and first order in the diffusion gap. Antigravity acknowledged that a short-return or suitable nondegeneracy hypothesis is needed for the proposed local expansion.

Use $r=0.1312650517428685$, $s=r+c(0.1785491357164557-r)$, $\alpha_1=(-4.676307636654071,2.1290599034980984)$, $u(0)=(0.0012727163835445131,0.011617056788524831)$ and the unique scan-2 shot for $\alpha_2$. Times below are elapsed from scan 2. Each fit and each pair of arrival times were independently recomputed at 32 and 48 decimal digits in the physical ODE.

| $c$ | $\|D(x_2)\|_2$ | $T_u$ | $L$ | $L/(s-r)$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | $1.95064118\,10^{-6}$ | 0.721768963779 | $+2.63353527\,10^{-5}$ | 0.0556960197 |
| 0.001 | $1.95546010\,10^{-7}$ | 0.725412501586 | $+2.66150223\,10^{-6}$ | 0.0562874863 |
| 0.0001 | $1.95594651\,10^{-8}$ | 0.725778134396 | $+2.66432116\,10^{-7}$ | 0.0563471032 |
| 0.00001 | $1.95599519\,10^{-9}$ | 0.725814710487 | $+2.66460328\,10^{-8}$ | 0.0563530696 |

At the last point $\alpha_2=(-4.67633048202668123327,2.12906038392632012907)$, both limiting scan-2 velocities in the decreasing chart are approximately $(-0.14592291,-0.00289117)$, and the maximum-norm distance from scan 2 to the common point is 0.18680. The interval for the rival clock begins $2.33153\,10^{-8}$ after the interval for the base clock ends. The largest difference in $L$ between precisions across the four rows was $2.51\,10^{-37}$. The signed transverse determinant $\det(F_1,D'F_1)$ at scan 2 shrank from $2.83586\,10^{-7}$ to $2.86324\,10^{-10}$ across these rows.

The independent scan-constrained first variation $y=\partial_s v|_{s=r}$ gives a second test of the limit. In the original node order $\det(F_1,y)$ changes sign on $[0.70,0.75]$ from $-2.91938\,10^{-5}$ to $+3.21374\,10^{-5}$. DOP853 and Radau place its zero at 0.72581877464146 and 0.72581877464138, with derivative $+0.001230328818$. At that zero both give $-F_1\cdot y/\|F_1\|^2=+0.05635373259525$, consistent with the finite lag ratios. Original-IVP DOP853 and Radau also resolve the finite geometric returns at $c=0.1,0.02,0.01$.

### 2026-11-28 — Both forcing-sum signs at an exactly diagonal second scan

**FALSIFIED for the T19 auxiliary identity $g_0(x_2)+g_1(x_2)=0$ at every $x_2=(q,q)$.** Take $r=0.05$, $s=0.15$ and $\alpha_1=r(-0.62,-0.34)/(q(1-q))$. Define the initial state exactly by integrating the base trajectory back one time unit from $(q,q)$ and define $\alpha_2$ by its one-unit shot to that same target. Since $f(q,q)=0$, each $g_i$ at this scan is just $\alpha_{2,i}-\alpha_{1,i}$. Both fitted pairs have $\delta_0/\delta_1$ in $(1.88,1.89)$, $W_A(x_2)>0$, $g_0>0>g_1$, nonuniform initial states and nonzero initial speeds.

| Exact target $q$ | $u(0)$ | Fitted $\alpha_2$ | $g_0+g_1$, DOP853 / Radau / physical Taylor |
| ---: | --- | --- | --- |
| 0.15 | $(0.18411771224133736,0.16739817815234673)$ | $(-0.23787709602752906,-0.13885881449522128)$ | $-0.000265322287460$ / $-0.000265322287454$ / $-0.000265322287456215$ |
| 0.72 | $(0.75026907237595753,0.73633616487342775)$ | $(-0.15032237552519206,-0.08769649551073396)$ | $+0.000076367059313$ / $+0.000076367059310$ / $+0.0000763670593120803$ |

Both original forward trajectories returned to the prescribed diagonal point within $9.5\,10^{-16}$ in binary64 and $2\,10^{-62}$ in the higher-precision replay. These are boundary cases with $p_0=p_1$. They disprove the diagonal identity and leave the strict $p_0>p_1$ downcross question open. DOP853 used relative/absolute tolerances $10^{-12}/10^{-14}$ and Radau used $10^{-13}/10^{-15}$ throughout these two diagnostics.

```sh
python -B scripts/falsify_k2_clock_precision.py --gap-factors .01 .001 .0001 .00001 --digits 32 48
python -B scripts/falsify_k2_scan_contacts.py
```

### 2026-11-28 — Targeted attacks on the two remaining signed clock tests

**Numerical PASS for the constant-weight numerator on the sampled first positive-gap loops.** At equal node-1 occupancy $q$, let $y=v_0-u_0>0$, $b_1=\dot z^{(2)}_1(v)$, $\kappa=r/s$ and $p(q)=q(1-q)$. Set
$$
A=\frac{(1-\kappa)(-b_1)r[f_0(v)-f_0(u)]}{g_0(v)[\delta_1+r y/p(q)]}.
$$
The reported denominator is positive, and $N=g_0(v)[\delta_1+r y/p(q)](1-A)$. In the 464-loop catalog and the 182 qualifying loops from a further 304 skew-weight designs, all 52,244 usable interior evaluations had $A<1$. Endpoints have $y=0$ and give $A=0$. The largest independently verified $A$ was 0.319802079746 / 0.319802079748 (DOP853 / Radau) at $q=0.9803407401$ on $(r,s)=(0.07889434918264862,0.13714445879544124)$, $\alpha_1=(-2.192977545324142,1.9593562355882719)$, $u(0)=(0.8915629533516908,0.9821489120168054)$, $\alpha_2=(-2.27263074724822,3.71619646836224)$. The positive and subtracted terms were 0.026984112705 and 0.008629575363, giving $N=+0.018354537342$. The two elapsed arrival times were 1.710624043 and 3.450357413. A separate loop with a weight factor of 688.677 had a diffusion factor of $5.14113\,10^{-6}$ at that point and gave $A=0.00354058$ there.

**Numerical PASS for positivity of the larger restarted lower bound** on the 207 qualifying returns in 246 optimizer evaluations. On 130 both full-interval bounds were negative, on 28 the active rival forcing was negative at restart, and on 76 at least one restarted integrand had a negative contribution. The smallest ratio of the larger restarted bound to the lag was 0.265932963877 under both methods, for $(r,s)=(0.09627167029777922,0.12115969465435131)$, $\alpha_1=(-4.834114541846349,2.237568486718676)$, $\alpha_2=(-6.544242519370471,2.263355881946941)$, $u(0)=(0.0018422595691484117,0.014505548168245652)$. The restart occurred at 0.3944694553 with a node-0 gap of $+0.0002420741$. The geometric clocks were 0.4718726387 and 0.4727692666. The full bounds were $(-0.0031998775,-0.0025790699)$, the restarted bounds $(+0.0002366363,+0.0002384429)$, and the actual lag was $+0.0008966279$. A true third scan would require the two arrival times to coincide.

```sh
python -B scripts/falsify_k2_clock_density.py --objective ratio --samples 60 --finalists 1 --case '{"name":"density-tune-0112","rho1":0.07889434918264862,"rho2":0.13714445879544124,"alpha1":[-2.192977545324142,1.9593562355882719],"u0":[0.8915629533516908,0.9821489120168054],"tau":4.0}'
python -B scripts/falsify_k2_warp_search.py --probes 22 --generations 3 --population 2 --samples 64 --finalists 2
```

### 2026-11-28 — A node-0 downcross near the zero equilibrium

**FALSIFIED for strict node-0 ordering from the scan-2 sign conditions alone.** Set $(r,s)=(0.36847519407008855,2.573450291306491)$, $\alpha_1=(-5.206529328056697,-3.6597358784799816)$ and $u(0)=(0.999978908007635,0.9996514116829913)$. The fitted $\alpha_2=(-4.17432839620712,-4.0413785598348815)$. At scan 2 the ordered offset ratio is 1.49585156, $p_0=0.01096007>p_1=0.01079768$, $W_A=+0.86871109$, and the logit-field jump is $(+1.06560551,-0.41554964)$. DOP853 and Radau gave scan-2 node-0 acceleration differences of $-0.419509384564155$ and $-0.419509384563804$.

At elapsed $9.31337969136$, $\Delta z_0$ crosses down while $\Delta z_1=-1.46118633868$. The two endpoint values of $\Delta z_0$ on $[9.25139664804,9.31843575419]$ are $+0.01004598$ and $-0.00081947$. The common node-0 occupancy is approximately $2.17\,10^{-15}$, so the crossing is resolved in logits. Both node-1 forcings stayed negative in the original-IVP audit through elapsed 1000. Their independently computed low-wall limits are $-2.08819092141$ on the base path and $-0.43786399461$ on the rival. This pair therefore does not supply the conjunction of a downcross and a subsequent upward forcing crossing in the hard sector.

Holding both rates, both initial occupancies and $\alpha_{1,0}$ fixed, add $h$ to $\alpha_{1,1}$ and refit $\alpha_2$. The dominant low-wall eigenvalues coincide at $h=0.850981737046$, and the rival's limiting node-1 forcing reaches zero at $h=0.972218620814$. At $h=0.8489817370463817$, the two ODE methods locate a downcross at 507.7457872055 and 507.7457872045 with $\Delta z_1=-1.31791151$. At $h=0.9742186208142013$, they locate an upward rival-forcing crossing at 3.27944012890 and 3.27944012886. The latter case had no resolved node-0 downcross through 1000.

The separate scan-2 threshold tested was $M_\star=(1+\kappa)\theta-1-\kappa\delta_1/\delta_0-(x_0-x_1)^2/p_1$, with $\theta=(\delta_1-g_1)/\delta_0$. Of 132 distinct qualifying designs none achieved $M_\star>0$. The closest had $(r,s)=(0.450777890808568,2.4737137108566616)$, $\alpha_1=(-0.6284439239315199,0.7584335824664129)$, $\alpha_2=(-2.0304857834648686,5.200638540609342)$ and $u(0)=(0.9917547979338845,0.9969898179576614)$. Both methods gave $M_\star=-0.010961842533$, $g_0/\delta_0=0.03181845$ and $\Delta\ddot z_0(1)=-0.00546901819$. Both node-1 forcings subsequently crossed upward, with the rival first at 6.0721017091. No node-0 downcross was resolved through 12. Neither finite example supplies a third vector match.

```sh
python -B scripts/falsify_k2_scan_gateway.py --count 64 --generations 5 --popsize 2 --plane-refits 4 --horizon 12 --samples 180 --replay 2
python -B scripts/falsify_k2_scan_gateway.py --wall-follow --wall-horizon 1000 --slow-threshold-bracket .8 1.2 --slow-shifts .88 .95 1.02 1.12 --samples 420
```

### 2026-11-28 — Signed clock density at a negative boundary derivative

**Numerical PASS for $N>0$ on the verified positive-gap loops in the targeted search.** Track A's boundary derivative tests the sign at $g_0(x_2)=0$. Its dimensionless bracket is
$$
B_\partial=\rho_A\frac{(1-\kappa)\beta^2+2\kappa\beta\theta-\kappa\theta^2}{\theta[\kappa\theta+(1-\kappa)\beta]}-\beta,\qquad
\beta=\delta_1/\delta_0,\quad \rho_A=1+(x_0-x_1)^2/p_1.
$$
Of 390 designs, 89 qualifying positive-gap returns were resolved in the large-$\delta_0/\delta_1$ sector, including 81 with $B_\partial<0$ and 27 with $0<g_0(x_2)/\delta_0<0.005$. All 9,701 sampled numerators were positive, including 2,047 points near scan 2. These are fitted pairs at finite positive $g_0(x_2)$.

The largest $A$ was 0.42192762555 in both DOP853 and Radau. Use $(r,s)=(0.019171253225805113,0.03332597550169855)$, $\alpha_1=(-2.4428400238882215,1.9192865301813447)$, $\alpha_2=(-2.462633036119056,3.635330523179904)$ and $u(0)=(0.9114424654659051,0.9952366433391764)$. Here $B_\partial=-17.58411$ and $g_0/\delta_0=0.00932483$. At $q=0.9945521690$, the numerator was $+0.00584253275$. The elapsed return clocks were $(1.384276925773,1.460607625060)$ and $(1.384276925791,1.460607625081)$ in the two methods. Across 11 additional loops at fixed $(r,s)=(0.07889434918264862,0.13714445879544124)$ the boundary bracket stayed negative. The closest fixed-rate pair had $g_0/\delta_0=0.003363586$ and $A=0.25170939294$, at $\alpha_1=(-1.175546896473844,2.9728435697598368)$ and $u(0)=(0.9822296930062318,0.9974890176443374)$. The two clocks differed by $+0.987743896$. In the near-diagonal controls, a fit with $\theta=0.98878418$ and nonuniform scan-1 history gave $B_\partial=+0.01187003$ and no verified return through 10. The sign on untested paths and at the actual $g_0=0$ limit remains open.

```sh
python -B scripts/falsify_k2_density_boundary.py --seed 20261223 --count 268 --tune 118 --samples 68 --finalists 1 --horizon 10
python -B scripts/falsify_k2_density_boundary.py --directed-only --samples 76 --finalists 1 --horizon 10
```

### 2026-11-28 — Negative signed clock density on a genuine positive-gap loop

**FALSIFIED for the pointwise inequality $N>0$ proposed as a route to C0 (T17/T20).** This supersedes the earlier finite-search PASS for the sign of the constant-weight numerator. The weighted integral over the entire loop was positive. The signed-work equality on the two original scan intervals was independently falsified as an obstruction in the earlier “Signed work on two consecutive intervals” entry.

Use the exact decimals $(r,s)=(0.012,0.013)$, $\alpha_1=(-1.95,1.95)$ and $u(0)=(0.86,0.99684)$. The unique scan-2 shot is $\alpha_2=(-1.95148870562471116272869103476614,2.11976463175522819489805560655247)$ to the displayed precision. In the original node order the shared scan-2 state is $(0.47081273159405,0.99758419517964)$, $\delta=(0.148625810193,0.006705813928)$, $g(x_2)=(+0.0006255848574,-0.0488155771753)$, $p_0-p_1=+0.24673813$ and $W_A(x_2)=+0.0871133972$. Both trajectories decrease after scan 2. At common node-1 occupancy $q=0.9951$ the rival lies strictly to the right of the base. Its node-0 displacement is $y=+0.00513967698883429$. The same coordinate is reached at different elapsed times $1.25216251554446$ and $1.21601635865659$.

| Original integrations at fixed $q=0.9951$ | $A$ | Signed numerator $N$ | Full-loop lag $T_v-T_u$ |
| --- | ---: | ---: | ---: |
| DOP853, $10^{-12}/10^{-14}$ | 1.126637752799 | $-0.00002579581422736$ | +0.363831168252 |
| Radau, $10^{-13}/10^{-15}$ | 1.126637752909 | $-0.00002579581425417$ | +0.363831168778 |
| Physical Taylor, 32 and 48 decimal digits | 1.126637752908 | $-0.00002579581425403$ | +0.363831168775 |

At this fixed coordinate $g_0(v)=+0.0105244232218427$. The two terms in $N$ are $+0.000203697662519233$ and $-0.000229493476773261$. Direct substitution of the four logit velocities reproduces their sum. The original physical trajectories later reach the same state $(0.00711076128107757,0.99392603261213673)$ at **different clocks**, $T_u=3.49657920379950$ and $T_v=3.86041037257469$. On the two sides of this geometric intersection the physical node-0 phase gaps are $+9.65652\,10^{-6}$ and $-8.54039\,10^{-6}$. These numbers use elapsed times from scan 2.

Radau brackets two numerator zeros, $q=0.99456504868910$ and $q=0.99608309351384$, within the loop. Integrating the signed density on the negative interval gives $-0.00037347343345$. The positive intervals contribute $+0.36420464221$ in total. The resulting signed integral reproduces the measured arrival-time difference within $1.3\,10^{-12}$. **C0 remains open.** Any argument using this identity now has to control the integral or use another quantity.

**FALSIFIED also for pointwise positivity of the limiting numerator $\widehat N$ (T22).** Keep $\alpha_1$ and $u(0)$ above, change the base diffusion to $r=0.0126$ and let $s\downarrow r$ along the scan-2 fit. The constrained sensitivity has a positive-gap return at elapsed 3.336749699239 / 3.336749699242. Near $q=0.9949597359$ the two original variational solves give $\widehat A=1.08930213405$ and $\widehat N=-19.20610$. The signed integral and the independent projection $-F\cdot y/\|F\|^2$ both give a positive lag coefficient of 190.44044211. The four seeded optimizer populations initially peaked at $\widehat A=0.9944991473$ on 168 qualifying evaluations. Perturbing the growth and diffusion and then rounding produced the two counterexamples above. A separate small finite increment $10^{-5}$ also gave $A=1.001956379989$ and $N=-3.92012767095\,10^{-11}$ on the physical Taylor checker's default input.

```sh
python -B scripts/falsify_k2_transverse_density.py --generations 5 --samples 88 --replay 3
python -B scripts/falsify_k2_transverse_density.py --case '{"rho1":0.012,"alpha1":[-1.95,1.95],"u0":[0.86,0.99684],"tau":10}' --eta .001 --q .9951 --samples 168
python -B scripts/falsify_k2_transverse_density.py --case '{"rho1":0.0126,"alpha1":[-1.95,1.95],"u0":[0.86,0.99684],"tau":10}' --eta .0001 .00001 --q .99496 --samples 132
python -B scripts/falsify_k2_density_precision.py --case '{"rho1":0.012,"rho2":0.013,"alpha1":[-1.95,1.95],"u0":[0.86,0.99684]}' --q .9951 --clocks 3.4965792033 3.86041037156 --digits 32 48
```

### 2026-11-28 — Two successive geometric returns on one decreasing matched pair

**FALSIFIED for at most one later geometric reintersection.** At fixed $r=0.7$, $s=1.4$, let $z(0)=\operatorname{logit}(0.8)(1,1)+(d/2,-d/2)$ and $\alpha_1=-1.5(1,1)+r f(u(0))-0.045d^3(1,-1)$. Fit $\alpha_2$ to the common scan at time 1. The two paths then pass through two more common points. The first loop has $v_0-u_0>0$ at equal node-1 occupancy and the second has $v_0-u_0<0$. In each loop the rival takes longer to traverse the interval between common points. These examples have both scan-2 forcings positive.

| $d$ | First common point $(T_u,T_v)$ | Second common point $(T_u,T_v)$ | First / second incremental lag |
| ---: | --- | --- | --- |
| 0.2 | $(0.401313338470,0.403189847137)$ | $(4.722525615915,4.772564671304)$ | $+0.001876508667$, $+0.048162546721$ |
| 0.08 | $(0.400492430432,0.400790546920)$ | $(4.714637484330,4.722510790083)$ | $+0.000298116488$, $+0.007575189265$ |
| 0.02 | $(0.400349103167,0.400367712069)$ | $(4.713510084196,4.714000748808)$ | $+0.000018608901$, $+0.000472055711$ |
| 0.005 | $(0.400340178009,0.400341340975)$ | $(4.713442465923,4.713473126967)$ | $+0.000001162965$, $+0.000029498079$ |

Times are elapsed from scan 2. Each row was independently refitted at 32 and 48 decimal digits. At $d=0.2$, $u(0)=(0.81552142488786449,0.78351931094752989)$ and $\alpha_2=(-1.20718258928730964,-1.76772798081985433)$. The scan-2 forcings are $(+0.00493146,+0.00485797)$. DOP853 and Radau also resolve both events. In the full 110-case parameter search, 23 cases had two verified later returns, all in the same orientation sequence. A separate cubic-contrast variation suggested 1,582 double-return profiles on 222 base designs. These are leading-order predictions. Its strongest lead was independently refitted in both nonlinear ODEs, giving incremental lags $+0.0126204714$ and $+0.0438876386$ with $(r,s)=(0.04148036419903125,0.1580588082854847)$, $\alpha_1=(-0.25656510520461306,-0.27332594832748197)$ and $u(0)=(0.97770585075235,0.9729036120134756)$. None of the resolved double returns supplied a later positive-phase elementary loop or a third same-time state match.

```sh
python -B scripts/falsify_k2_clock_precision.py --uniform-gaps .2 .08 .02 .005 --digits 32 48
python -B scripts/falsify_k2_multiloop.py --near-uniform --count 104 --horizon 14 --samples 86 --verify 1
python -B scripts/falsify_k2_contrast_limit.py --count 220
```

### 2026-11-28 — Interior downcrosses after a low diagonal scan

For Track A's nonlinear Schur diagnostic, set $S=g_0+[p_1^2/(p_0(p_0+(x_0-x_1)^2))]g_1$ at scan 2. It reduces to $g_0+g_1$ on the diagonal. Of 242 high-diffusion designs, 234 had successful fits and 56 met the negative-$S$, decreasing, straddling and below-midpoint history filters. A node-0 downcross occurred on 51. No resolved upward rival node-1 forcing crossing appeared in those 56 trajectories through elapsed time 20.

The earliest verified event uses $(r,s)=(2.6223557564737976,4.383244622063718)$, $\alpha_1=(-0.21357193115903664,-0.16174152336034867)$, $u(0)=(0.13514569247254687,0.010032516251607908)$ and the scan-2 shot $\alpha_2=(-0.1922636463720174,-0.1897248463137424)$. The target scan was $(q,q)$ with $q=0.060764284218361074$. The maximum sum of the two occupancies on each simulated prehistory was 0.14517821. DOP853 and Radau gave $S=-0.00667503816638$ and crossing times 1.398007107306 and 1.398007107312. There $\Delta z_1=-0.00958621077$ and $g_1(v)=-0.02849321$. The initial damping time was 0.38133651 and the proposed approximate crossing time was 1.40798370. A separate exact-diagonal $r=1,s=3.5,q=0.08$ fit crossed at 1.74985889239 with $\Delta z_1=-0.28388067$. The preserved second-coordinate gap in each example rules out a same-time vector match at the crossing.

```sh
python -B scripts/falsify_k2_schur_gateway.py --seed 20261224 --count 242 --samples 112 --horizon 20 --finalists 2
```

### 2026-11-28 — Testing whether the negative clock density can cancel the whole integral

**Numerical PASS for positive integrated delay on the independently resolved finalists.** The full-interval pointwise sign remains falsified. An optimizer maximized the absolute negative contribution divided by the positive contribution, including designs that moved the return toward the interval of negative density. Of 275 distinct designs, 154 had a qualifying return and 57 had resolved negative mass. All 154 measured lags were positive. The numerical time enclosures for 12 of them included zero. Those 12 do not establish strict positivity.

The highest verified negative-to-positive ratio was 0.003393037707 / 0.003393037712. Use $(r,s)=(0.01061192326376566,0.010693486595593877)$, $\alpha_1=(-2.0728833166885483,1.9387445739068263)$, $u(0)=(0.8790031026504136,0.997419027032005)$ and $\alpha_2=(-2.073001498829475,1.954546852182691)$. In order of increasing common occupancy $q$, the DOP853 signed integrals were $+0.010156097050$ on $[0.994629221838,0.995216705641]$, $-0.00003446990243$ on $[0.995216705641,0.996712561262]$ and $+0.00000291248858$ on $[0.996712561262,0.997966507278]$. The independent clock differences were $+0.0101245396343$ and $+0.0101245396326$. Both numerical time enclosures were contained in $[0.01006008,0.01018900]$.

On the simple negative-$N$ witness $(r,s)=(0.012,0.013)$ above, the node-1 clocks synchronize at $q=0.994048169186$ after the negative-density interval has been traversed. At that point $(g_1(u),g_1(v))=(+0.00364269,+0.00372550)$. The reduced physical numerator $D_1(v)+r(v_0-u_0)$ had a sampled minimum of $+0.0000279209$ from restart to return, and the reduced integral gave $+0.363831168762$. The two restarted lower bounds were $+0.3091137703$ and $+0.3161024863$.

A search of 85 additional designs found 55 qualifying ordered restarts, nine with negative active rival forcing at restart. None put the negative full density after restart or gave a negative reduced numerator there. The closest design used $(r,s)=(0.010127484948960989,0.010558965360876445)$, $\alpha_1=(-1.9524069675062852,1.8267351184164347)$ and $u(0)=(0.8453858954181442,0.9971769044819528)$. Radau placed the lower zero of $N$ at $q=0.995005590759$ and restart at $q=0.994628474095$ with elapsed time 2.68603673. DOP853 and Radau gave $q_{\rm sync}-q_{\rm low}=-0.000377116663$ and a positive endpoint lag of $0.162319643$.

```sh
python -B scripts/falsify_k2_signed_lag_mass.py --seed 20261225 --count 164 --tune 110 --samples 62 --horizon 12 --finalists 2
python -B scripts/falsify_k2_restart_density.py --random 4 --local-steps 1 --horizon 12 --samples 104 --replay 1
```

### 2026-11-28 — Known-time replay of three consecutive common states

The nearly homogeneous double-return controls above give a direct three-scan test with a new initial state. Start both fields at the old scan 2. Multiply $(r,\alpha_1)$ and $(s,\alpha_2)$ by their respective times to the first geometric return. The next two spatially common points would now give a counterexample exactly if the second arrivals also agree in normalized time. Reintegrating the two normalized fields from the same start gave unequal third-scan states at all four tested contrasts.

At $d=0.005$, the new rates are $(0.2802381246066370,0.5604778773645926)$, the initial state is $(0.4722278698253745,0.4709819025895576)$ and the growth vectors are $(-0.5991069738189767,-0.6019093566330448)$ and $(-0.5977064838941484,-0.6033112660810899)$. At $\tau=10.7735933709141$ the physical gap is $(+1.933199725\,10^{-8},+1.923572469\,10^{-8})$. With initial speed 0.21162657 and heterogeneity 0.00404835, the normalized $R_3$ was $4.5984388267\,10^{-7}$ under DOP853, $4.5984388279\,10^{-7}$ under Radau, and $4.5984388280\,10^{-7}$ under physical Taylor at 32 and 48 digits. The normalized clocks differed by $+0.000042385741712$. The same test gave $R_3=0.0008216677710$ at $d=0.2$. The exact parameter construction and fixed-clock replays are in the `calibrated` output of `falsify_k2_clock_precision.py --uniform-gaps .2 .08 .02 .005 --digits 32 48`.

### 2026-11-28 — Splitting the signed clock integral at the first synchronous return

**Numerical PASS for T23 on the finite and transverse negative-density witnesses.** On the genuine fitted histories above with $\alpha_1=(-1.95,1.95)$ and $u(0)=(0.86,0.99684)$, node 1 was the first coordinate to meet again at a common time. Write $q_*$ for the node-1 occupancy there. The two methods separately evaluated the signed density above and below $q_*$, the capture term from the node-0 logit gap, the reduced physical clock integral below $q_*$, and the actual arrival clocks. In the transverse column all times and densities use the constrained sensitivity at fixed scan 2. The last three values in that column are coefficients per unit diffusion increment.

| Quantity | Finite $r=0.012,s=0.013$ | Transverse $r=0.0126$, $s\downarrow r$ |
| --- | ---: | ---: |
| First synchronous elapsed time and $q_*$ | $2.652230049$, $0.994048169186$ | $2.583691015$, $0.993772429117$ |
| Node-0 logit gap or sensitivity at restart | $+0.04329876077$ | $+40.38636757$ |
| Upper segment integral, DOP853 / Radau | $+0.0224097947602$ / $+0.0224097947818$ | $+20.91203200469$ / $+20.91203200355$ |
| Independently evaluated capture, DOP853 / Radau | $+0.0224097947825$ / $+0.0224097947819$ | $+20.91203200363$ / $+20.91203200354$ |
| Negative mass on the upper segment | $-0.0003734734334$ | $-0.2093748060$ |
| Lower segment integral, DOP853 / Radau | $+0.341421373418$ / $+0.341421373982$ | $+169.52841010476$ / $+169.52841010739$ |
| Reduced physical clock integral, DOP853 / Radau | $+0.363831168201$ / $+0.363831168764$ | $+190.44044210764$ / $+190.44044211089$ |
| Independently measured total delay, DOP853 / Radau | $+0.363831168251$ / $+0.363831168762$ | $+190.44044210991$ / $+190.44044211175$ |

Both methods placed the two sign-bracketed zeros of the finite numerator at $q=0.994565048689,0.996083093514$, and of the transverse numerator at $q=0.994434273585,0.995833998169$. Occupancy decreases with time. Thus the observed negative density lies entirely before synchronization in both histories. The quadratures resolved zero negative mass after synchronization. Neither reference produced a further sign-bracketed signed-work return through elapsed 10. Whether an ordered synchronous return always occurs early enough, and whether the remaining integral is always positive, remain open. Reproduce with `python -B scripts/falsify_k2_sync_capture.py --samples 300` using DOP853 ($10^{-12}/10^{-14}$) and Radau ($10^{-13}/10^{-15}$).

### 2026-11-28 — Retiming one trajectory on a spatial loop

These controls start from one shared state without imposing an earlier fitted scan. For $(r,s)=(0.5,1)$, $x=(0.70,0.99)$, $\alpha_u=(-8.69042857,10.44646465)$ and $\alpha_v=(-9.38085714,22.89292929)$, the two paths meet again at elapsed times $0.441661249300$ and $0.714066541007$. Their clocks differ by $+0.272405291707$. Both methods found $N<0$ on $(0.989033808565,0.989997774127)$, with negative integrated contribution $-0.00000256372522$. The full integral is $+0.272405291710$ / $+0.272405291707$. The node-0 forcing stayed positive on both graphs under the monotone-box check.

Multiplying the rival's diffusion and both growth rates by $c$ preserves its spatial path and changes its arrival time to $T_v/c$. We compared the scale $c_{\rm eq}=T_v/T_u$ needed to synchronize the return with the largest scale compatible with the sampled $g_0>0$ constraints. Of 246 designs, 187 had an eligible first loop with positive measured lag, including 14 with negative sampled $N$. In all 187 a sampled forcing constraint already cut off $c$ before equality. The closest upper bound divided by $c_{\rm eq}$ was $0.999626220573$ / $0.999626220567$. Use the same start, rates and rival as above, changing the base growth to $(-8.69042857,8.262464643542678)$. The common start imposes $c\le1.00000595263039$, while the two ODE fits give $c_{\rm eq}=1.000379874047$ / $1.000379874052$. The original return speeds are $1.69915$ and $1.69786$.

Four additional standalone designs had two later spatial returns on the same trajectories. For example, $(r,s)=(0.24024180127503122,0.695774549505889)$, $x=(0.765189874657396,0.9882938181664718)$, $\alpha_u=(-14.424078865305317,-5.388440892489948)$ and $\alpha_v=(-14.964641838945528,1.4209299699260267)$ give $(T_{u1},T_{v1})=(0.252522414244,0.276440902713)$ and $(T_{u2},T_{v2})=(0.313564169353,0.397468392657)$. After making the first return occur at time 1, the second normalized clocks differ by $+0.196077947638$ / $+0.196077947641$. These tests supply no simultaneous third match. Reproduce using `python -B scripts/falsify_k2_standalone_clock.py --wide --count 246 --horizon 2 --samples 76`, with the same two method/tolerance pairs as above.

### 2026-11-28 — Searching for a reversal of the synchronous crossing order

For the ordering assumption in T23, the target is a trajectory on which the node-0 logit gap crosses downward with the node-1 gap negative, followed by an upward node-1 crossing while node 0 is still negative. Of 41 growth, diffusion and initial-state perturbations, 22 had the strict fitted departure, 13 entered the quadrant with both gaps negative, and nine had an upward node-1 crossing. No qualifying path displayed the requested sequence. Five added forward controls included two histories crossing $x_0+x_1=1$ and three fitted rival trajectories with stable interior equilibria. All five had a node-1 upcross with a positive node-0 gap. The original-IVP checks reached elapsed 180. A further 15 nearby straddling fits also gave the upward crossing without a preceding entry into the negative quadrant.

**FALSIFIED for an auxiliary requirement that either node-1 forcing must be positive at its synchronous upcross.** Use $(r,s)=(2.6223557564737976,4.383244622063718)$, $\alpha_1=(-0.24,-0.084)$, $x(0)=(0.57,0.475)$ and the scan-2 shot $\alpha_2=(-0.28312051867611665,-0.040800968829509524)$. At elapsed $5.973714633923$ / $5.973714633926$, DOP853 / Radau give $\Delta z_0=+0.00210232936878$, $g_1(u)=-0.00880599117565$, $g_1(v)=-0.00515429763748$. The node-1 logit gap changes from $-4.88410\,10^{-7}$ to $+4.87421\,10^{-6}$ across $[5.971994031575,5.990867605023]$. This is an interior one-coordinate match at occupancy $0.264489645711$. The nonzero companion gap excludes a third vector match at this time.

```sh
python -B scripts/falsify_k2_quadrant_exit.py --samples 105 --horizon 36 --replay-horizon 90 --random 2 --steps 1 --replay 1
python -B scripts/falsify_k2_quadrant_exit.py --bridges --only-seeds --samples 150 --horizon 48 --replay-horizon 180
```

### 2026-11-28 — Interpreting a small calibrated clock gap near uniform growth

On two distinct fitted families the normalized clock gap approached a positive coefficient as the initial logit contrast $d$ shrank. Let $A$ be the common limiting logit drift, $q$ the initial homogeneous occupancy and $h(T)$ the mean of $\sigma(\operatorname{logit}(q)+A(1+t))$ for $0\le t\le T$, where $\sigma$ is the logistic function. Let $T_1<T_2$ be the two measured base arrival times from the fitted scan 2. Compare the original nonlinear value $[T_{v2}/T_{v1}-T_2/T_1]/[(s-r)d^2]$ with the mean-logit prediction $(T_2/T_1)[h(T_2)-h(T_1)]/A$.

| $d$ | Reference family, measured / predicted | Late-return family, measured / predicted |
| ---: | ---: | ---: |
| 0.2 | 2.4764041 / 2.4208046 | 0.8595300 / 0.8479712 |
| 0.08 | 2.4303798 / 2.4216703 | 0.8517065 / 0.8498779 |
| 0.02 | 2.4225294 / 2.4219871 | 0.8503586 / 0.8502446 |
| 0.005 | 2.4220424 / 2.4220085 | 0.8502749 / 0.8502678 |

Each twin return and the known-time replays were separately refitted with 32- and 48-digit physical Taylor integration. The two families are specified by $(r,s,q,A,k)$ with $z(0)=\operatorname{logit}(q)(1,1)+(d/2,-d/2)$ and $\alpha_1=A(1,1)+r f(x(0))+kd^3(1,-1)$. The reference has $(0.7,1.4,0.8,-1.5,-0.045)$. The late-return control has $(0.04148036419903125,0.1580588082854847,0.975418790076384,-0.26573679158323227,0.0041160149395750205)$. At $d=0.005$ their calibrated third-clock differences were $+0.0000423857417120$ and $+0.00000247809310257$, respectively. Both are resolved finite gaps. This diagnostic concerns this small-contrast family.

```sh
python -B scripts/falsify_k2_clock_precision.py --uniform-family reference --uniform-gaps .2 .08 .02 .005 --digits 32 48
python -B scripts/falsify_k2_clock_precision.py --uniform-family late --uniform-gaps .2 .08 .02 .005 --digits 32 48
```

### 2026-11-28 — Continuing the calibrated third clock across two spatial returns

**Numerical PASS for exclusion of a third known-time match on these continuations.** At three consecutive common states define $C=T_{v2}/T_{v1}-T_{u2}/T_{u1}$ and the calibrated diffusion gap $K=s T_{v1}-r T_{u1}$. A zero of $C$ with $K\ne0$ would give three known-time matches after rescaling each entire vector field. The first search followed 660 two-return pairs, 551 of which passed the additional separation and speed filters. None reversed the sign of $C$ after putting the calibrated diffusion rates in increasing order. An independent 156-design search included 56 mixed or turning starts. Its three resolved double returns all came from decreasing pairs.

On the late-return family a connected variation of the rival growth gave $C=+0.000435806521450$ / $+0.000435806670316$, $K=1.09141$, and a distance of $0.08028$ between the two return states. Farther along the same branch both ODE methods resolved $C=+0.00007529597$ / $+0.00007529638$ with $K=1.12883$. The numerical time interval still bounded $C$ below by $0.00002319$. The two crossings then coalesced. The maximum interior phase gap went from $+4.83\,10^{-9}$ to $-1.85\,10^{-9}$ between rival growth offsets $-0.0175$ and $-0.0177$, while both endpoint gaps stayed negative. The data therefore distinguish the loss of two spatial crossings from the clock equality sought.

A different branch approached within $3.49\,10^{-8}$ of the rival's stable interior equilibrium, with terminal rival speed $7.04\,10^{-8}$. Use calibrated $(r,s)=(0.192092803595459,0.371897966229013)$, $x(0)=(0.8025464444125244,0.9863109431889602)$, $\alpha_1=(-3.170783665746748,0.388145459832034)$ and $\alpha_2=(-3.580195425344447,2.3423052407531704)$. Its two normalized third times were $1.533894023$ and $8.527118925$ in DOP853, and $1.533894023$ and $8.527118484$ in Radau. Approaching that equilibrium increased the timing mismatch. The exact chart and continuation below regenerate the closer coalescing branch with both tolerances.

```sh
python -B scripts/falsify_k2_clock_ratio_continuation.py --case '{"parameters":[-6.406047506014546,0.000755902440749523,-1.980076880483746,0.00018573641745867064,3.4151533365939577,0.10003210803129292],"clocks":[[0.4842080059740879,1.569488490398909],[0.5425876005593476,1.7595245006308116]]}' --vector 0 0 -1 0 0 0 --span .026 --steps 13
python -B scripts/falsify_k2_clock_ratio_continuation.py --steps 0 --discover 156 --mixed-discovery --samples 104
```

### 2026-11-28 — A mean-diffusion check on the clock ratio

Let $P_j$ denote the time-average of $\bar f=(f_0+f_1)/2$ from the common start to the first return minus its time-average to the second return on trajectory $j$. With $m=(z_0+z_1)/2$ and $\Delta m_2$ its change from the start to the second return, the independently integrated mean flux satisfied
$$sT_{v1}P_v-rT_{u1}P_u = \Delta m_2\left(\frac{T_{v1}}{T_{v2}}-\frac{T_{u1}}{T_{u2}}\right).$$
The largest defect on the original references and independently replayed finalists was $1.29\,10^{-11}$. Positive $P_u,P_v$ occurred on all 149 resolved two-return scouts in 314 proposals, including five with $x_0+x_1<1$ throughout. A separately targeted loop stayed above $x_0+x_1=1$ by at least $0.02382956$ through both returns. Its weighted mean-flux difference was $+0.001410372$.

**FALSIFIED for $P_v\ge P_u$ or positive weighted difference based only on raw $r<s$.** Use $(r,s)=(1.0673604510800239,1.5121277635917487)$, $x=(0.8022926807704096,0.9868087149078862)$, $\alpha_u=(-8.5178055813927,6.70263966779112)$ and $\alpha_v=(-16.363544564865503,6.89782732378577)$. Both solvers reproduced the two returns at elapsed pairs $(0.44718263543,0.21012251365)$ and $(1.19927206271,0.32054762467)$. They gave $P_v-P_u=-1.329262979$ and $sT_{v1}P_v-rT_{u1}P_u=-0.849940679$. Here $rT_{u1}>sT_{v1}$. Imposing time 1 at the first return reverses the diffusion ordering, so this example leaves the canonically ordered three-scan test open. Reproduce with `python -B scripts/falsify_k2_mean_diffusion_clock.py --case '{"name":"fast-reversed","rates":[1.0673604510800239,1.5121277635917487],"growth":[[-8.5178055813927,6.70263966779112],[-16.363544564865503,6.89782732378577]],"start":[0.8022926807704096,0.9868087149078862],"clock_seeds":[[0.44718263543,0.21012251365],[1.19927206271,0.32054762467]]}'`.

### 2026-11-28 — Shooting the initial speed bound on a complete transit

**Numerical PASS for T24's proposed initial bound.** Fit the base growth to the rival's endpoint at time 1 from the same start $b$. For the normalized, strictly declining positive-offset sector put $\kappa=r/s$, $\delta=\kappa\alpha_v-\alpha_u$, $M_v=\max_i(-\dot z_{v,i}(0))$. The dimensionless ratio tested on the entire transit is $R_{\max}(b)/R_{\rm transit}=\kappa+\max_i\delta_i/M_v$. For a genuine earlier geometric return we separately use its own two elapsed clocks. The broad search had 758 fitted transits, 175 with positive phase departure. A second search admitted 137 cases with absolute occupancy displacement at least 0.05, both endpoints at least 0.025 from a wall, and positive departure sine at least 0.005. Neither population returned a ratio above one.

The closest broad fit uses $(r,s)=(0.011280879245163722,0.013003010277313426)$, $x(0)=(0.00869757203518883,0.008499274773801252)$ and $\alpha_v=(-0.04720787287646225,-0.047812906400352684)$. Define $\alpha_u$ by the one-unit shot to the recorded rival's endpoint. It is $(-0.04724748030893831800855420600277,-0.04777238261400018125084344102550)$. DOP853 and Radau gave $0.999999996133202$, and physical Taylor refits at 32 and 48 decimal digits gave $0.999999996133177272$. The largest sampled phase gap was below the binary64 event checker's threshold. The independent Taylor evaluations at five interior node-1 levels gave positive gaps between $3.79\,10^{-15}$ and $8.77\,10^{-15}$. This is a narrow spatial separation. In the interior search, the larger-contrast final case $(r,s)=(0.018501855254555912,0.02614706877858595)$, $x(0)=(0.7147349739911726,0.036484192113780435)$, $\alpha_u=(-0.30886127161827476,-0.6514757680971134)$, $\alpha_v=(-0.28631532566725576,-0.811547727275955)$ gave $R_{\max}/R_{\rm transit}=0.992267795657$ and an interior phase gap up to $0.00067078$.

An independent set of fixed-endpoint continuation tests compared all 136 ordered rate pairs on each of 117 grids, including four stiff controls. For $w_i(r)=-\dot z_i^{(r)}(0)$, the stricter score $\max_i[w_i(r)-(r/s)w_i(s)]/[(1-r/s)\max_i w_i(s)]$ reached $0.999933915196044$ / $0.999933915196027$ across 15,912 comparisons. Its common initial and final occupancies are $(0.9994386797198261,0.9220924399149152)$ and $(0.9991931686712051,0.883420215477973)$, with $(r,s)=(0.0010299985811279087,0.0013394467152898376)$ and both growth vectors fixed by their one-unit shots. On the 113 main grids, no sampled intermediate rate left the declining cone or decreased $\max_i w_i$ across consecutive fits. Eight trials changed the index of the faster initial coordinate. One further family had an unresolved numerical fit. The observations give no guarantee between sampled rates.

```sh
python -B scripts/falsify_k2_leg_ratio.py --count 420 --generations 6 --starts 4
python -B scripts/falsify_k2_leg_ratio.py --interior --count 360 --generations 5 --starts 3 --seed 20261230
python -B scripts/falsify_k2_clock_precision.py --leg-case '{"rho1":0.011280879245163722,"rho2":0.013003010277313426,"u0":[0.00869757203518883,0.008499274773801252],"alpha2":[-0.04720787287646225,-0.047812906400352684]}' --digits 32 48
python -B scripts/falsify_k2_fixed_endpoint_cone.py --count 126 --samples 17
```

### 2026-11-28 — Spatial and time-averaged mean flux can have opposite signs

**FALSIFIED for inferring the sign of the separate trajectory time averages from the equal-occupancy derivative.** At $x(0)=(0.05,0.96)$, $(r,s)=(0.075,0.15)$ choose $\alpha_v=(-3.2979482792382444,3.342555465644032)$ and fit $\alpha_u=(-1.698934517728526,1.647107122753067)$ to the same one-unit endpoint. Before that endpoint the paths have an elementary positive-gap return at $(T_u,T_v)=(0.36543105082,0.24347506252)$ / $(0.36543105665,0.24347506680)$. Actual arrival times differ. Both paths cross $W_A=0$ inside T25's anti-diagonal region with ordered offset ratio $2.06699$. At fixed node-1 occupancy, the sampled $\partial\bar f/\partial x_0$ ranges from $+179.14$ to $+208.52$, and the unweighted equal-occupancy mean-flux difference is positive. Separate time quadratures give $\langle\bar f\rangle_v-\langle\bar f\rangle_u=-0.01517532808$ / $-0.01517532859$. The signed chord action is $+8.55509\,10^{-6}$. On this return the gauge-invariant ratio $R_{\rm loop}=s T_v/(rT_u)=1.33253626$ exceeds the proposed lower bound $R_{\max}(b)=1.23551548$.

Of 421 targeted designs, 147 had a qualifying positive-gap first loop, 131 crossed the $W_A=0$ curve in the target region on both trajectories, and 74 also had an offset ratio between two and four. All 147 had positive measured chord action and none had a positive inferred difference of the two time averages. The highest measured $R_{\max}(b)/R_{\rm loop}$ was $0.998974639955$ / $0.998974639989$. Its conservative binary64 time enclosure included one. The exact positive-derivative witness and the campaign are reproducible below.

```sh
python -B scripts/falsify_k2_leg_ratio.py --antidiagonal --corner .15 .5 .05 .04 .3 2 --samples 88
python -B scripts/falsify_k2_leg_ratio.py --antidiagonal --count 172 --generations 4 --starts 3 --samples 76
```

### 2026-11-28 — Initial velocity operator and a failed inverse-flow shortcut

For fixed scan endpoints write $H_i=-\alpha_i(r)+r\alpha_i'(r)$, $w_i=-\dot z_i(0)$ and $M=\max_i w_i$. Let $U(t,0)$ be the logit variational propagator, $K=\partial z(1)/\partial\alpha$ and $B=K^{-1}U(1,0)$, so $H=Bw$. This $B$ is a matrix. Here the numerical target is $\max_i H_i\le M$ and the stronger sufficient condition is entrywise nonnegative $B$ with row sums at most one. In the 57-path pilot and a separate multistart of 156 evaluations plus 24 controls, neither target had a verified violation. The multistart included 129 declining and 51 mixed starts, 60 fastest-coordinate switches and 65 midpoint crossings. Among substantially nonuniform declining paths with initial speed at least 0.02, initial contrast at least 0.025 and wall margin at least 0.01, the largest row-sum excess was $-4.41\,10^{-5}$ and the largest $\max_i H_i/M-1$ was $-8.48\,10^{-4}$.

**FALSIFIED for componentwise positivity of the inverse propagator applied to the all-ones vector, including its time integral.** At $r=0.3$, $\alpha=(-12,-0.4)$ and $x(0)=(0.5,0.6)$ both coordinates strictly decrease. The second component of $U(t,0)^{-1}\mathbf 1$ changes sign in $(0.685185185,0.703703704)$. Its integral over $[0,1]$ is the second component of $B^{-1}\mathbf 1$, which was $-1.79144544$ with DOP853 and Radau, including an independent physical-coordinate variational check. The actual $B$ row sums are $0.54900591$ and $0.89357993$. Here $H=(0.67280175,0.97338552)$ and $M=11.88$. This shortcut fails even while the desired initial-speed inequality holds.

**FALSIFIED for deducing the row-sum bound solely from the instantaneous FKPP matrices along a prescribed decreasing curve.** Use $r=0.8$, $x_A=(0.95,0.995)$, $x_B=(0.04,0.74)$. Freezing the variational generator first at $x_A$ for time $0.79$ and then at $x_B$ for $0.21$ gives a second row sum of $1.3047569381$. A smooth interpolation $x(t)=x_A+(x_B-x_A)h(t)$ with $h(t)=[\sigma((t-0.79)/0.025)-\sigma(-0.79/0.025)]/[\sigma(0.21/0.025)-\sigma(-0.79/0.025)]$ still gives $1.035865147429$ in both integrators. Following this prescribed curve requires time-varying growth. The *constant-growth* orbit between those same endpoints has $\alpha=(-14.8118970076665,2.2084521954036)$, row sums $0.0525792602141,0.1581688223304$ and $\max_i H_i/M-1=-0.847106609074$. Its independently checked endpoint defects were below $2.3\,10^{-16}$. The proposed row inequality on actual autonomous FKPP histories remains open.

```sh
python -B scripts/falsify_k2_initial_clock_operator.py --case '{"name":"inverse-shortcut","rho1":0.3,"rho2":0.301,"alpha1":[-12,-0.4],"u0":[0.5,0.6],"tau":1}' --replay 1
python -B scripts/falsify_k2_initial_clock_operator.py --two-phase-control
python -B scripts/falsify_k2_initial_clock_operator.py --count 0 --ties 0 --optimize --optimize-starts 2 --optimize-steps 12 --replay 1
```

### 2026-11-28 — Resolving the closest anti-diagonal clock and its flux cancellation

On the closest anti-diagonal design, the geometric event has a common node-1 occupancy. Enforcing that shared occupancy when propagating the two clock windows gives numerical bounds $[0.9989586399583,0.9989906404652]$ and $[0.9989586401258,0.9989906403637]$ for $R_{\max}(b)/R_{\rm loop}$ in DOP853 and Radau. Both lie below one. The calculation uses the same $10^{-11}$ dense-output state allowance as the event checker and a physical acceleration bound on the occupancy box. Use $(r,s)=(0.16539629113955842,0.3054970053518067)$, $x(0)=(0.054361750666755616,0.9666467954840668)$, $\alpha_v=(-7.304403101218741,8.157582119387381)$ and the one-unit shot $\alpha_u=(-3.985477581090468,4.40861313956293)$. The ordered offset ratio is $3.90372$.

On the separate $(0.05,0.96)$ witness above, write the difference between the two time averages as a sum of a spatial term and a term due to unequal time spent at each occupancy. The spatial term was $+0.000657929126$ / $+0.000657929120$, and the time-weight term was $-0.015833257328$ / $-0.015833257714$. Their sum reproduced the separate time integrals to $1.3\,10^{-10}$ and $1.1\,10^{-12}$. This accounts for the reversal despite the positive equal-occupancy derivative.

```sh
python -B scripts/falsify_k2_leg_ratio.py --antidiagonal --corner .3054970053518067 .5414006953982742 .054361750666755616 .033353204515933155 .957356426975882 3.8682186126039895
```

### 2026-11-28 — Both signs of a term in the initial-velocity test

**FALSIFIED for the proposed universal negative sign of the second integral in T26's test of $H_0\le M$.** Let $w(t)=-\dot z(t)$ and write $\det K(M-H_0)=I_0+I_1$, with $I_1=\int_0^1[K_{11}U_{01}(1,t)-K_{01}U_{11}(1,t)](M-w_1(t))\,dt$. At $r=0.1$, $\alpha=(-2,-0.1)$ and $x(0)=(0.45,0.55)$ both occupancies decline. The slower node's logit speed $w_1$ rises from $0.140404040404$ to $0.252611418175$. Separate original physical and reverse terminal-variational integrations gave $I_1=+0.001098375204748$ with DOP853 and Radau. The companion $I_0=+0.116769446898$, and their sum $+0.117867822102$ agrees with $\det K(M-H_0)$ within $6.3\,10^{-15}$. Swapping the nodes and evaluating the corresponding test of the other component gives an off-diagonal contribution of $-0.00163460834733$. The total inequality survived both cases.

Four independent variance-swap controls prescribed equal initial logit decline speeds and shot one coordinate to $0.5$ at time 1. At $r=0.05$, $x(0)=(0.999,0.85)$ and $\alpha=(-5.02214181599426,-12.538030646000728)$, the trajectory ended at $(0.5,0.00239376421733)$. Here the initial and final variance ratios $p_0(0)/p_1(0)$ and $p_1(1)/p_0(1)$ were $0.00783529$ and $0.00955214$. The row sums of $B$ were $0.52656262$ and $0.23570459$. This genuinely reversed the variance order with both initial speeds tied, while preserving the single-trajectory bound.

**FALSIFIED also for bounding $\max_i H_i$ by the largest separate harmonic mean of the two logit speeds.** At $r=0.5$, $\alpha=(-2,-12)$ and $x(0)=(0.999,0.98)$ the two harmonic means on $[0,1]$ are $(5.400345736730,4.428995967833)$, while $H=(5.833949205687,3.593625490187)$. DOP853 and Radau gave excess $+0.433603468969$ / $+0.433603468957$. An independent reconstruction using the physical-speed ratio gave $H_0/H_1=1.62341602418410$. The true initial speed maximum is $M=11.515306122449$, leaving $\max_i H_i-M=-5.681356916762$. Neither scalar shortcut settles C0.

```sh
python -B scripts/falsify_k2_initial_clock_operator.py --terminal-decomposition
python -B scripts/falsify_k2_initial_clock_operator.py --variance-swap-controls
python -B scripts/falsify_k2_harmonic_clock.py --case '{"name":"rounded-variance-swap","rho1":0.5,"rho2":0.501,"alpha1":[-2,-12],"u0":[0.999,0.98],"tau":1}'
```

### 2026-11-28 — The local clock maximum can rise while its global bound holds

**FALSIFIED for two stronger versions of the single-orbit inequality.** Let $K(t)=\partial z(t)/\partial\alpha$, $w(t)=-\dot z(t)$ and $h(t)=tK(t)^{-1}w(t)$. The first proposed shortcut requires $tK(t)^{-1}\mathbf1\ge\mathbf1$ componentwise. The second requires $\max_i h_i(t)$ to decrease with the observation horizon. Both fail in the same strictly declining original IVP.

Take $r=0.2$, $\alpha=(-25,-4)$, $x(0)=(0.9997,0.91)$. The second row sum of $tK(t)^{-1}$ drops below one between $t=0.62371498999$ and $0.76636125979$, reaching an excess of $-0.008523777570$ near $0.683291598$. The active component of $h$ switches at $t=0.711513899949$ with both components $4.582284090398$ and one-sided active slopes $-32.60288072$ and $+0.04618251$. At the fixed time $0.713636363636$ the second component is strictly active: $h=(4.51455954927,4.58235864098)$ and $h_1'=+0.0242097504$. Changing only $r$ to $0.02$ gives a second example. At $t=0.8902692714$ it has $h=(4.040147336,4.050268485)$ and active derivative $+0.000587679571$. Original physical and logit variational solves under DOP853 and Radau verified both effects. The observed maxima through elapsed 2 remained the initial values, $84.81794538$ and $30.98179454$. These examples leave the weaker required inequality $\max_i h_i(t)\le\max_i w_i(0)$ open.

```sh
python -B scripts/falsify_k2_initial_clock_operator.py --growth-rows --growth-horizon 2 --case '{"name":"horizon-rebound","rho1":0.2,"rho2":0.201,"alpha1":[-25,-4],"u0":[0.9997,0.91],"tau":1}' --replay 1
```

Restarting the two rebound orbits near their instantaneous velocity ties also gave no violation of the bound relative to the new start. There were 32 starts per orbit and 1,683 / 1,673 evaluated intervals. On intervals of length at least 0.1 the largest normalized excesses were $-0.00386364838$ and $-0.000223906928$. On intervals straddling the original rebound they were $-0.000248661174$ and $-0.000133895947$. The optimizer's two closest overall restarts were $[0.746513899949,0.751513899949]$ at $r=0.2$ and $[0.924769271406,0.974769271406]$ at $r=0.02$. Reproduce with `python -B scripts/falsify_k2_initial_clock_operator.py --growth-restarts`.

### 2026-11-28 — An adjoint factor above one on genuinely variance-reversing declines

**FALSIFIED for the separate bound $\Lambda_i\le1$. Numerical PASS for $\max_i H_i/M\le1$ in this campaign.** On a strictly declining trajectory put $w=-\dot z$, $M=\max w(0)$, $K=\partial_{\alpha}z(1)$ and $U(1,t)=\partial z(1)/\partial z(t)$. At the root $t_i^*$ of the off-diagonal entry of row $i$ of $\operatorname{adj}(K)U(1,t)$, define $\Lambda_i$ as that row's sum divided by $\det K$. The tested identity is $H_i/M=\Lambda_i w_i(t_i^*)/M$.

Among 256 admissible high-occupancy designs, 141 crossed $x_0=1/2$ and reversed the order of $p_i=x_i(1-x_i)$ on $[0,1]$. Of those, 71 started with tied logit speeds, 70 with unequal speeds, and **92 had $\max\Lambda_i>1$**. No design exceeded $H_i/M=1$. DOP853 $(10^{-12},10^{-14})$ and Radau $(10^{-13},10^{-15})$ agreed on all five finalists. Forward propagation from each adjoint zero and a separate physical-coordinate sensitivity solve checked the backward calculation.

- Largest amplification. $r=0.9093681432957165$, $\alpha=(-15.13480614981772,14.357632130780372)$, $x(0)=(0.9996647327247125,0.9999898194435491)$, $T=1$. The variance difference changes sign at $0.983768858233$. The two zeros are $t^*=(0.931865590022,0.853295506385)$, with $\Lambda=(3.99081900094,1.79899956086)$ and $w_i(t_i^*)/M=(0.0778560512204,0.0558798293309)$. Their products give $H/M=(0.310709408549,0.100527788427)$. The two independent estimates of $U(1,t_i^*)$ differed by less than $10^{-14}$.
- Tied speeds also falsify the shortcut. $r=1.4$, $\alpha=(-18.069714215137804,4.864519681011036)$, $x(0)=(0.9998354967089782,0.9999899949987998)$, $T=1$. Here $\max\Lambda_i=3.53425324522$ and $\max H_i/M=0.27868779077$.
- Closest single-trajectory bound among the 141 reversals. $r=0.0015000000000000007$, $\alpha=(-9.023454925382604,-8.995415605647876)$, $x(0)=(0.9997026353970307,0.9998909739537403)$, $T=1$. At the variance reversal $t=0.956926436210$ the trajectory was still declining. Both solvers gave $\max H_i/M=0.999985901374879$ at $T=1$. These are single-orbit tests of a proposed sufficient condition for finite C0.

```sh
python -B scripts/falsify_k2_adjoint_clock.py --count 142 --tune 54 --seed 20261231
python -B scripts/falsify_k2_adjoint_clock.py --point 8.000247184072713 3.4947735224834533 .9093681432957165 .5449494847471241 -.02958434611278901
```

### 2026-11-28 — Independent clocks at the closest anti-diagonal return

**Numerical PASS for the loop bound on the closest of the 147 first returns** in the anti-diagonal sweep above. Independent physical-coordinate Taylor shooting at 32 and 48 digits gave $R_{\max}/R_{\rm loop}=0.99897463999049493719$, inside both binary64 time enclosures. For $(r,s)=(0.16539629113955842,0.3054970053518067)$, $x(0)=(0.054361750666755616,0.9666467954840668)$ and $\alpha_v=(-7.304403101218741,8.157582119387381)$, the one-unit endpoint shot gives $\alpha_u=(-3.98547758109047434121,4.40861313956292319037)$. The earlier common state has clocks $T_u=0.02384010271784752217$, $T_v=0.01331153529848322072$. The physical state defect was below $8\,10^{-38}$ at both precisions. On either side of the return the equal-occupancy gaps were $+3.2923127651\,10^{-10}$ and $-3.2988700624\,10^{-10}$. This is a genuine spatial crossing at distinct elapsed times.

```sh
python -B scripts/falsify_k2_clock_precision.py --leg-case '{"rho1":0.16539629113955842,"rho2":0.3054970053518067,"u0":[0.054361750666755616,0.9666467954840668],"alpha2":[-7.304403101218741,8.157582119387381],"clocks":[0.0238401028,0.0133115353]}' --digits 32 48
```

### 2026-11-28 — Testing the initial-speed barrier during an actual rebound

For a declining path let $M=\max w(0)$, $h(T)=T K(T)^{-1}w(T)$ and $j=1-i$. Use $P_i=K_{ij}/w_i(T)$ and $A_j=K_{jj}/w_j(T)-K_{ij}/w_i(T)$. The proposed outward derivative test evaluates
$$\Gamma_i=\frac{P_i}{A_j}\left(\frac{h_j}{M w_j}-\frac1{w_i}\right)-\left(\frac1{w_i}-\frac1M\right).$$
Positive $\Gamma_i$ would point outward at a hypothetical contact $h_i=M$. We measured $\Gamma_i$ and $h_i/M$ at the same elapsed times and reconstructed $A,P$ from independent scalar integrals.

**Numerical PASS for $\Gamma_i\le0$ at the active coordinate on these four controls.** DOP853 and Radau each evaluated 391 horizon times per trajectory. On the two published rebound examples the active $h_i'$ was positive, yet $\Gamma_i=-0.249713529523$ at $r=0.2$, $T=0.713636363636$, and $-0.220260672423$ at $r=0.02$, $T=0.8902692714$. The true variance reversal with $\Lambda_0=3.990819$ had $\max_{T\ge0.05}\Gamma_{\rm active}=-0.002062958336$ among the sampled times. On the $r=0.0015$ near-contact control the active coordinate reached $h_i/M=0.99999995508$ at $T=0.0527340958$ with $\Gamma_i=-1.006462665\,10^{-8}$. At $T=1$ the ratio was $0.999985901375$ and $\Gamma_i=-1.012046383\,10^{-5}$. The original ODE parameters for both variance reversals are in the adjoint entry above. Finite C0 remains open.

```sh
python -B scripts/falsify_k2_initial_clock_operator.py --frozen-barrier
python -B scripts/falsify_k2_initial_clock_operator.py --frozen-barrier --case '{"name":"near-contact","rho1":0.0015000000000000007,"rho2":0.0025000000000000005,"alpha1":[-9.023454925382604,-8.995415605647876],"u0":[0.9997026353970307,0.9998909739537403],"tau":1}'
```

### 2026-11-28 — C13 backward-pulled sensitivity after a fitted second scan

**Numerical PASS on $K_2$ for both C13 inequalities in Prover Pass 4.** With $r$ fixed at the reference rate, shoot $\alpha'(r)$ so the logit sensitivity $y$ vanishes at time 1. For $T=1+\tau$, set $\beta=r\alpha'-\alpha$ and $v=r\,\Phi(1,T)y(T)$. Both $\max_i v_i$ and $\max_i\beta_i v_i$ were strictly positive at all **13,983 resolved** times. The main campaign had 88 eligible trajectories and 9,620 resolved samples. The signal or occupancy cutoff excluded 119 further times. The 58-case follow-up contributed 4,363 resolved samples. Across the two campaigns 92 histories qualified in their original orientation and 54 used their physical reflection $(x,\alpha)\mapsto(1-x,-\alpha)$ to satisfy $\max\beta=\|\beta\|_\infty>0$. The main sample included 47 histories with post-scan sensitivity crossings and 24 with forcing sign changes. This tests the derivative along an endpoint-fitted branch. Finite two-rate C0 remains open.

The smallest margin after normalization by the integrated absolute terms was $6.94\,10^{-10}$. Its original inputs are $r=0.2264026603868824$, $\alpha=(-12.135457788397439,-0.36704575894814107)$, $x(0)=(0.5250102146774422,0.4328334619840731)$, $\tau=1.9946252586930324$. Here $\det\Phi(T,1)=5.8702636672292821\,10^{-11}$. DOP853 $(10^{-12},10^{-14})$ and Radau $(10^{-13},10^{-15})$ gave unscaled positive components $0.15996528$ and $0.15996628$. Independent physical Taylor replays at 36 and 48 decimal digits gave $v=(-1.02793025651095,\,0.159966278961571)$ and $\beta\odot v=(-0.656863165978153,\,0.114045350306710)$. Reconstructing $v$ separately from the two interval growth-response matrices gave an absolute difference of $1.03\,10^{-21}$ at 48 digits. One coordinate can be substantially negative while both C13 maxima stay positive.

```sh
python -B scripts/falsify_k2_pulled_sensitivity.py --count 70 --samples 72 --horizon 6 --seed 20261231
python -B scripts/falsify_k2_pulled_sensitivity.py --nearby
python -B scripts/falsify_k2_pulled_sensitivity.py --case '{"name":"pulled-inverse-shortcut-016-n19","rho1":0.2264026603868824,"rho2":0.2274026603868824,"alpha1":[-12.135457788397439,-0.36704575894814107],"u0":[0.5250102146774422,0.4328334619840731],"tau":1.9946252586930324}' --digits 36 48
```

### 2026-11-28 — Resolving the initial-speed bound near the homogeneous family

To approach the excluded homogeneous orbit through strictly admissible declining paths, set $z(0)=(L+d/2,L-d/2)$, $x=\sigma(z)$ and $\alpha_i=r(x_i-x_j)/[x_i(1-x_i)]-M$. The two initial logit speeds then equal $M$. At $T=1$ measure $D_i=(1-H_i/M)/d^2$ independently by shooting and by integrating the scaled variance forcing. The candidate limiting coefficient is $C=r\int_0^1(1-t)\sigma'(L-Mt)\,dt$.

**Numerical PASS for a positive quadratic deficit on these three families. FALSIFIED for using $C$ as a lower bound at finite $d$.** In each family, at $d=0.04,0.02,0.01,0.005,0.0025$, one $D_i$ was below $C$ and one above it. The largest DOP853 versus Radau difference on the directly integrated coefficients was $2.64\,10^{-14}$.

| $(r,L,M)$ | $C$ | $(D_0,D_1)$ at $d=0.04$ | $(D_0,D_1)$ at $d=0.0025$ |
| --- | ---: | --- | --- |
| $(0.4,0.35,1.1)$ | $0.0491795661174$ | $(0.0491538899,0.0492067967)$ | $(0.0491779155,0.0491812228)$ |
| $(0.94,7.5,10.4)$ | $0.0256141391467$ | $(0.0257304813,0.0255093166)$ | $(0.0256210731,0.0256072502)$ |
| $(1.2,-2.5,1.75)$ | $0.0266549045588$ | $(0.0264061772,0.0269002599)$ | $(0.0266394520,0.0266703440)$ |

On the high-occupancy example with $d=0.04$, $x(0)=(0.9994581611826227,0.9994360607913078)$ and $\alpha=(-10.36163872053682,-10.43685874223106)$. Independent physical Taylor solves at 36 and 48 digits gave $D_1-C=-0.0001048225521336637352$. Both node deficits stayed positive as the measured initial-speed ratio approached one. Reproduce with `python -B scripts/falsify_k2_adjoint_clock.py --tied-uniform-limit --uniform-precision`.

### 2026-11-28 — Barrier sign with one node almost stopped

**Numerical PASS for the active-coordinate $\Gamma_i\le0$ test** over 19,650 sampled times on 150 strictly declining trajectories. There were 55 mixed-growth histories and 26 variance reversals meeting the script's two-sided threshold. In 43 histories the slower partner had $w_j/M\le0.01$ while the active node still had $w_i/M\ge0.1$ at a sampled time after $0.05$. The eight selected cases were replayed at their original fixed times with DOP853, Radau and the physical-coordinate variational equation.

- Closest sampled interior margin for $T\ge0.05$. At $r=0.052823006335080545$, $\alpha=(-28.386968830443635,-28.337930992747424)$, $x(0)=(0.9999336389031496,0.9999523941775945)$, $T=0.05274997063702617$, the active coordinate gave $h_0/M=0.99999951916$ and $\Gamma_0=-3.41843\,10^{-8}$.
- Closest slow-partner margin for $T\ge0.05$. At $r=0.011249234046605177$, $\alpha=(-40.965082384833565,-0.18367944974075054)$, $x(0)=(0.5663109445729985,0.32736980596560045)$ and the same $T$, the speeds were $w_0/M=0.99926335$ and $w_1/M=0.00472585$. The active value was $h_0/M=0.999683481784$ with $\Gamma_0=-1.79930301\,10^{-5}$.

Run `python -B scripts/falsify_k2_initial_clock_operator.py --search-frozen-barrier --count 150 --seed 20261231`.

### 2026-11-28 — The physical source of the initial-speed deficit changes sign

Let $K_x=\partial_\alpha x(1)$ and let $U_x(1,t)$ be the physical variational propagator. In the single-orbit clock calculation we independently evaluated
$$\mathbf1-B\mathbf1=\int_0^1 r(1-t)(x_0-x_1)^2\,K_x^{-1}U_x(1,t)\mathbf1\,dt.$$
For tied initial logit speeds this gives both components of $\mathbf1-H/M$. The nonnegative scalar weight is common to both nodes.

**FALSIFIED for componentwise nonnegativity of the integrand. Numerical PASS for positive full integrals on 34 controls.** Ten controls started with tied speeds and later reversed their variance ordering. Six node integrals had a resolved negative contribution. On $r=0.5$, $\alpha=(-17.224312657099077,-9.03351483704592)$, $x(0)=(0.9998354967089782,0.9999899949987998)$, both initial speeds equal $16.75464512485534$. The variance flips between $0.625$ and $0.6328125$. The second source component changes sign near $t=0.74579274859$. DOP853 gave positive and negative masses $+0.228656016086$ and $-0.039854390210$. Radau gave $+0.228656016104$ and $-0.039854390195$. The largest negative-to-positive mass ratio in the controls was $0.1742984545$. The net integrals were $+0.3028128322$ and $+0.1888016259$. Independent logit sensitivities reproduced them within $3.9\,10^{-11}$ and $1.7\,10^{-13}$ for the two methods. Concentration of negative mass relative to positive mass is a direct test of this proposed bound on tied starts.

```sh
python -B scripts/falsify_k2_adjoint_clock.py --physical-source --source-tied-count 30
python -B scripts/falsify_k2_adjoint_clock.py --physical-source --point 8.712415464924778 2.8 .5 .52 0
```

A seven-start search maximized the actual negative-to-positive mass ratio with the initial speeds tied. Of 240 proposals, 227 passed the domain and conditioning checks, 147 had resolved negative mass, and none had a negative total. The largest ratio was $0.238431550853$ / $0.238431550840$ at $r=0.24397271729653103$, $\alpha=(-16.08527186765988,-6.512717872248405)$, $x(0)=(0.9995732592550447,0.9999891306164195)$, $M=15.847411800578456$. Node 1's source crossed zero at $t=0.7713944620$. Its masses $+0.3516866617$ and $-0.0838531962$ leave a deficit of $+0.2678334656$ and $H_1/M=0.7321665344$. This tests the full weighted sign on the surviving designs. Reproduce with `python -B scripts/falsify_k2_adjoint_clock.py --physical-source --source-optimize 240 --seed 20261231`.

### 2026-11-28 — Searching for a transverse crossing of the two horizon responses

For a single declining trajectory, let $K(a,b)=\partial_\alpha z(b)$ with $z(a)$ fixed and $w=-\dot z$. At two positive horizons from time zero, the response is $h(T)=T K(0,T)^{-1}w(T)$. Antigravity's T29 criterion looks for two distinct times returning **both** components of this response. A transverse crossing would supply a candidate to continue to two finite diffusion rates. The tests also compare responses on either side of an interior time $c$ by using only chronological integrations, $(c-a)K(a,c)^{-1}w(c)$ and $(b-c)K(c,b)^{-1}w(b)$.

**Numerical PASS for absence of a transverse crossing in these searches.** The positive-horizon search retained 90 strictly declining histories from 95 attempts. Both $h_i$ were nonmonotone on 34 histories. It refined 100 nonlocal near approaches and found no two-component crossing. A separate small-rate search at $r=0.001$, $\alpha=(-25,-4)$, $x(0)=(0.9997,0.91)$ matched $h_0$ at horizons $1.0826931697969142$ and $1.529011456284879$. DOP853 and physical-coordinate Radau gave an $h_1$ gap of $0.000350564955123$ and $0.000350564955075$ across an intervening excursion of $0.271506$. Physical state displacement was $0.095509$. The first interval rescales to $\rho=0.00108269317$ and $\tau=0.41222971$.

**FALSIFIED for monotone decrease of the fixed projection $\sum p_i(0)^2 h_i(T)$,** where $p_i=x_i(1-x_i)$. It rose on 67 of the 90 histories. At $r=0.1874952871921122$, $\alpha=(-25.887060279443432,-35.30734468058663)$, $x(0)=(0.9769539813283803,0.0824076458149496)$, the two methods gave derivatives $-0.25967975113$ at $T=0.00533346738990$ and $+0.267009241695$ at $T=0.25679401592968$.

The earlier/later arc campaign retained 815 candidate horizon pairs on 31 histories, including 24 perturbations around the rebound. At 112 exact matches of the first component's shift of $+0.2$, the second-component residual stayed between $+0.000819772145$ and $+0.231175246$. The closest full-vector case used $r=0.010291486541304587$, $\alpha=(-22.380401096204263,-4.746784390096043)$, $x(0)=(0.9998491323833448,0.917089694029031)$ and $c=1.0436842105263158$. Radau refined $(a,b)=(0.9032594713022233,1.4277100944047574)$. Independent physical restarts gave vector gaps $0.000768814119$ / $0.000768813970$. At equal first-component shift the same history gave a resolved $+0.000819772145$ gap. No elapsed-time pair in either search supplies a three-scan counterexample.

```sh
python -B scripts/falsify_k2_horizon_intersections.py --count 90 --samples 132 --horizon 3 --seed 20270104
python -B scripts/falsify_k2_horizon_two_sides.py --centers 18 --samples 27 --center-window .55 1.22 --projection-level .2 --rebound-variants 24 --seed 20261231
```

### 2026-11-28 — Constant growth through the proposed variance-switch anchor

At $r=0.8$, $\alpha=(-15,2)$, $z(0)=(7,10.06)$ the initial decline speeds are $14.23684748482$ and $14.24792484070$. Both original solvers locate the true variance flip at $T=0.678084094094$, with $x=(0.1074584691,0.8925415309)$. The second row sum of $T K(T)^{-1} U(T,0)$ was $0.598391491$ at $T=0.65$, $0.566315018$ at the flip and $0.384022686$ at $T=1$. The corresponding $h_1/M$ values were $0.597927680$, $0.565876016$ and $0.383724845$. Both responses decreased at all 141 sampled horizons. The separate adjoint factor rose to $1.261496865$ at the last horizon. The exact tied control uses $\alpha=(-15,2.0110773558801274)$ and flips at $0.678187374189$. Initial shifts through the largest admissible first logit, $8.452915464924779$, also kept the two responses below one. Run `python -B scripts/falsify_k2_adjoint_clock.py --constant-growth-anchor --anchor-shifts --anchor-tie-control`.

### 2026-11-28 — Direct finite-rate fits at two different horizons

Fix a true model $(r,\alpha,x(0))$ and a distinct rival diffusion $s$. Let $b_s(T)$ be the rival growth pair that fits the true endpoint at elapsed $T$. A self-intersection $b_s(A)=b_s(B)$ with $0<A<B$ gives the same two finite-rate models at $0,A,B$. This is an exact finite-rate test wherever the two endpoint fits exist. It also gives a check on a near encounter of Antigravity's infinitesimal horizon curve.

For the rebound $r=0.02$, $\alpha=(-25,-4)$, $x(0)=(0.9997,0.91)$, use $A=0.9026962743453675$ and $B=1.3889127557091538$. The first component of the base orbit’s infinitesimal horizon response agrees at the two times to numerical precision. At $s=0.021$ the finite fits have $r[b_s(B)-b_s(A)]/(s-r)=(+0.284608845948,-0.0104193818535)$. With the same rival growth fitted at $A$, the normalized tuple is $(\rho_1,\rho_2)=(0.01805392548690735,0.0189566217612527175)$, $\alpha_1=(-22.5674068586341875,-3.61078509738147)$, $\alpha_2=(-23.5360180248966967133,-3.6084739238145168668)$, $\tau=0.5386268839055406134$. Independent physical Taylor refits at 32 and 48 digits gave a nonzero third-state difference $(+3.36696070396\,10^{-10},+2.47423056477\,10^{-5})$.

A slower rival can make one fitted **growth coefficient** equal at the two horizons. The scaled node-1 difference changes from $+0.004660858739$ at $s=0.010$ to $-0.001525352873$ at $s=0.015$. DOP853 and Radau independently placed its root at $0.0142434994702907$ and $0.0142434994703385$. Here both node-1 coefficients are $-4.01090545832$, while the two node-0 coefficients are $-20.6211217222$ and $-18.9024577020$. With the lower-rate model ordered first, the third-state difference for the first fit is $(+3.59558904\,10^{-6},+7.66620648\,10^{-5})$. The rate bracket and the nonzero companion gap distinguish this from a finite three-time match.

A second high-precision test starts at the earlier state of a different two-sided close approach, $x(0)=(0.00007100827507887237,0.10235458831322918)$. With $(r,s)=(0.014711821433303317,0.024711821433303317)$, $\alpha=(-27.809883724857077,-5.694225447161046)$, $A=0.09686681965903102$, $B=0.49626013414134265$, the canonical rates are $(0.001425087353636,0.002393755550226)$, the canonical growth vectors are $(-2.693854991514,-0.551581509488)$ and $(-4.158164437292,-0.550528701493)$, and $\tau=4.123117863146$. The two Taylor precisions reproduced the signed third-state difference $(-5.35470896517\,10^{-9},+1.63128027021\,10^{-6})$.

```sh
python -B scripts/falsify_k2_clock_precision.py --finite-horizon-case '{"rho1":0.02,"rho2":0.021,"alpha1":[-25,-4],"u0":[0.9997,0.91],"times":[0.9026962743453675,1.3889127557091538]}' --digits 32 48
python -B scripts/falsify_k2_clock_precision.py --finite-horizon-case '{"rho1":0.02,"rho2":0.01424349947032,"alpha1":[-25,-4],"u0":[0.9997,0.91],"times":[0.9026962743453675,1.3889127557091538]}' --digits 32 48
python -B scripts/falsify_k2_clock_precision.py --finite-horizon-case '{"rho1":0.014711821433303317,"rho2":0.024711821433303317,"alpha1":[-27.809883724857077,-5.694225447161046],"u0":[0.00007100827507887237,0.10235458831322918],"times":[0.09686681965903102,0.49626013414134265]}' --digits 32 48
```

### 2026-11-28 — Finite-rate search with one fitted growth coefficient held equal

**C0 passes this numerical search. The general finite two-rate problem remains open.** For each fixed true model and rival diffusion, we solved for the rival growth vector $b_s(T)$ at a range of horizons. On intervals where one coefficient turned, we solved $b_{s,i}(A)=b_{s,i}(B)$ and looked for a zero of the other coefficient’s difference. The search also tested intersections of the two-dimensional curves directly. For comparison across diffusion gaps, write $\beta(T)=r[b_s(T)-\alpha]/(s-r)$.

The survey resolved 42 of 44 profiles, with 1,477 accepted one-coordinate equalities and 26 equalities at preselected first horizons. Neither the companion-coordinate tests nor the direct curve search found an intersection. The survey used both faster and slower rivals and required $\tau>0.09$ and base-orbit displacement above $0.0005$ on each interval to separate its candidates from coincident scans. The two unresolved profiles had $r=0.001$, $s-r=0.005,0.01$. At their fixed first horizon $A=1.0826931697969142$, separate rate continuations and Radau refits located the required canonical node-0 growth at $-143.6852820103$ and $-260.2522268703$, respectively, both beyond the allowed magnitude 50. Both methods reproduced these values with maximum scan-2 logit defect below $10^{-13}$. The other horizons on these two profiles remain unclassified.

The smallest companion gap in this survey was on the restarted trajectory with $x(0)=(0.00007100827507887237,0.10235458831322918)$. Take $r=0.014711821433303317$, $s=r+0.01$, $\alpha=(-27.809883724857077,-5.694225447161046)$, $A=0.15959903093343253$ and the later root of $b_{s,0}(B)=b_{s,0}(A)$ near $0.1778438273$. In scan units the rates are $(0.002347992444020912,0.003943982753355237)$, the two growth vectors are $(-4.4384304928586265,-0.90879286328339446)$ and $(-6.865479905354564,-0.90707858696036832)$, and $\tau=0.11431646071572324$. The base moved $0.00416390$ on the last interval. Reintegrating both original initial-value problems gave the following signed differences, rival minus base.

| Method, relative/absolute tolerance | $\Delta\beta_0$ | $\Delta\beta_1$ | Max scan-2 state defect | Scan-3 state difference |
| --- | ---: | ---: | ---: | --- |
| DOP853, `1e-12/1e-14` | $+4.3\,10^{-14}$ | $-0.0000471993461131$ | $2.0\,10^{-14}$ | $(+1.20851\,10^{-10},+2.17310694\,10^{-7})$ |
| Radau, `1e-13/1e-15` | $+7.5\,10^{-14}$ | $-0.0000471993459851$ | $4.1\,10^{-16}$ | $(+1.20852\,10^{-10},+2.17310692\,10^{-7})$ |

An independent physical Taylor refit bracketed the first growth difference between $-1.25778782\,10^{-9}$ and $+2.19606139\,10^{-9}$ at $B=0.17784382,0.17784384$. Its root was $B=0.17784382728340176794795915383316675$. On that root, 32- and 48-digit replays both gave $\Delta\beta_1=-0.0000471993459473764024$ and third-state distance $2.17310726093747\,10^{-7}$. The 48-digit fit gave $|\Delta\beta_0|<5\,10^{-52}$.

```sh
python -B scripts/falsify_k2_finite_horizon_shooting.py --slower
python -B scripts/falsify_k2_finite_horizon_shooting.py --low-rate-anchor
python -B scripts/falsify_k2_finite_horizon_shooting.py --pair two-sided-restart .01 .15959903093343253 .1778438273 --match-coordinate 0
python -B scripts/falsify_k2_clock_precision.py --finite-horizon-case '{"rho1":0.014711821433303317,"rho2":0.024711821433303317,"alpha1":[-27.809883724857077,-5.694225447161046],"u0":[0.00007100827507887237,0.10235458831322918],"times":[0.15959903093343253,0.17784382728340176794795915383316675480563772052503]}' --digits 32 48
```

#### Following an equal first coefficient down to the minimum scan spacing

We separately fixed $r=0.02$, $\alpha=(-25,-4)$, $x(0)=(0.9997,0.91)$ and $A=0.9026962743453675$. At each requested $\tau$ we set $B=A(1+\tau)$ and varied the rival rate to retain $b_{s,0}(A)=b_{s,0}(B)$. This removes the survey's $\tau>0.09$ cut. The companion secant $[\beta_1(B)-\beta_1(A)]/(B-A)$ stayed negative at all six sampled spacings $0.3,0.18,0.06,0.012,0.003,0.001$, ranging from $-0.02387298$ to $-0.03433270$. Using a secant keeps the missing coefficient measurable as the horizons approach one another.

| $\tau$ | Rival increment $s-r$, DOP853 / Radau | Companion secant, DOP853 / Radau | Scan-3 second-node difference, DOP853 / Radau |
| ---: | --- | --- | --- |
| .18 | .00196940447599 / .00196940447546 | −.0265309558432 / −.0265309558469 | $+4.8237483173\,10^{-5}$ / $+4.8237483144\,10^{-5}$ |
| .001 | .00991912137408 / .00991912130226 | −.0343327000384 / −.0343326999526 | $+2.2813917216\,10^{-6}$ / $+2.2813915873\,10^{-6}$ |

At $\tau=0.001$, the node-0 secant changed sign across $s-r\in[0.00991908133872612,0.00991916133872612]$. The two endpoint slopes of $\beta_0$ were $-0.0285629$ and $+0.0283544$, confirming an interior turn. The base state moved $0.000605716727454$. The Radau canonical tuple is $(0.01805392548690735,0.02700787933123818,(-22.567406858634186,-3.61078509738147),(-32.36687092117456,-3.5857412673188254),(0.9997,0.91),0.0010000000000001152)$. Both original physical IVPs matched scan 2 within $1.15\,10^{-13}$. Independently averaging the companion derivative along the interval gave $-0.0343327000273$ and $-0.0343326999765$ in the two methods. Run `python -B scripts/falsify_k2_finite_horizon_shooting.py --fold-branch`.

### 2026-11-28 — Terminal speed ordering for two finite rates

For a pair fitted at $T=1$, write $w_r=-\dot z_r(1)$, $w_s=-\dot z_s(1)$ for the terminal logit decline speeds, and $\hat h=r(\alpha_2-\alpha_1)/(s-r)-\alpha_1$. Antigravity's finite-rate proposal predicts $\max\hat h>\max w_r>\max w_s$ on declining fits with both components of $\hat h$ positive.

**Numerical PASS for both strict inequalities on 3,015 qualified pairs in 163 families.** The fastest terminal node switched between the two models on 194 pairs. On 383 pairs the two terminal speeds of at least one model lay within 1% of each other. Both models passed the physical initial-speed and heterogeneity exclusions. Both start and end logit decline speeds and both components of $\hat h$ exceeded $2\,10^{-8}$. Eight selected pairs also had positive physical-coordinate decline speeds at all 201 replay samples. These tests concern the first two scans. Both witnesses below admit $\tau=1$.

| Tightest inequality | $(r,s)$ and $x(0)$ | $(\alpha_1,\alpha_2)$ | Positive margin, DOP853 / Radau |
| --- | --- | --- | --- |
| $\max w_r-\max w_s$ | $(0.012714298356099414,0.01284144133966041)$, $(0.021898310356780235,0.5153017639098558)$ | $(-25.291276919655044,0.02272450016669533)$, $(-25.544172816059323,0.02298645267942449)$ | $2.3283792942\,10^{-7}$ / $2.3283792959\,10^{-7}$ from physical endpoints |
| $\max\hat h-\max w_r$ | $(0.2137125175968928,0.6659832201729965)$, $(0.9891418200047637,0.6946576585646249)$ | $(5.847854391766441,-0.29691694086417103)$, $(18.223846023522302,-0.9248107998498246)$ | $9.1895125766\,10^{-6}$ / $9.1895125753\,10^{-6}$ |

The active component of $w_r-\hat h$ stayed negative on this sample. Its closest value to zero was $-9.1895125753\,10^{-6}$ on the second witness. At the single-rate limit, 19 of 162 local profiles had positive diffusion derivative of an individual terminal speed within 5% of the maximum. The maximizing component's derivative stayed nonpositive on all 162. Reproduce with `python -B scripts/falsify_k2_endpoint_speed.py --count 150 --ties 48 --archive 34 --samples 14 --seed 20261231`. The replay tolerances were `1e-12/1e-14` for DOP853 and `1e-13/1e-15` for Radau.

### 2026-11-28 — Signed integral for the second fitted growth coefficient

The earlier two-interval signed-work equality admits two false returns on one fitted pair. The new test starts with an equality of the first **fitted growth coefficient** at horizons $A<B$. Its full signed integral equals the scaled difference in the second fitted growth coefficient. [Earlier signed-work witnesses](#2026-11-28--signed-work-on-two-consecutive-intervals)

Let $K_s(T)=\partial_{b} z_s(T;b_s(T))$ denote the terminal logit growth Jacobian, $m=K_{s,00}/K_{s,01}$ and $\hat h=\beta-\alpha$. On a pair with $\hat h_0(A)=\hat h_0(B)$ we measured the two terms independently of the endpoint difference,

$$R=\int_A^B m'(T)[\hat h_0(T)-\hat h_0(A)]\,dT,\qquad D=\int_A^B\frac{\hat h_0(T)-w_{r,0}(T)}{K_{s,01}(T)}\,dT,\qquad \Delta\hat h_1=R-D.$$

**Numerical PASS for $R-D<0$ on four valleys and one peak.** All five started at $x(0)=(0.9997,0.91)$ with $\alpha=(-25,-4)$. A valley or peak describes the first fitted coefficient between its two equal endpoint values. The DOP853 results below use separately integrated sensitivities and Gauss–Legendre quadrature. Columns $R,D$ and the directly refitted $\Delta\hat h_1$ are in the original time units.

| Shape | $r$ | $s-r$ | $A$ | $B$ | $R$ | $D$ | Direct $\Delta\hat h_1$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Valley | .02 | .0001 | .9026962743453675 | 1.34756486400 | +.010211793 | +.019460515 | −.009248722 |
| Valley | .02 | .001 | .9026962743453675 | 1.15396257624 | +.004045133 | +.010149901 | −.006104768 |
| Valley | .02 | .005 | .855 | 1.10352034091 | +.004299897 | +.011311097 | −.007011200 |
| Valley | .02 | .01 | .83 | 1.08208010041 | +.004221370 | +.012159209 | −.007937839 |
| Peak | .2 | .001 | 1.73 | 2.25179775933 | −.000043334 | +.039257274 | −.039300607 |

**FALSIFIED for pointwise positive drag on arbitrary equal-coordinate intervals.** On the first valley $\hat h_0-w_{r,0}$ changed from positive to negative near $T=1.00535721$. Each valley exhibited the same reversal. Node 1 had larger $\hat h$ throughout the sampled valleys, which places them outside the proposed sufficient condition that node 0 stay maximal. The peak had $m'<0$ and $\hat h_0-w_{r,0}>0$ at every sampled time. A crossing in an untested family would still require the signed integral to vanish.

The first valley had the largest sampled cancellation ratio, $R/D=0.52474422$. A separate Radau integration and Newton fit in original occupancy coordinates gave $B=1.347564865460129$, $R=0.0102117927175$, $D=0.0194605150497$ and $\Delta\hat h_1=-0.0092487222129$. The zero of the drag density was at $T=1.00535720920$. Its canonical two-rate witness is $(0.01805392548690735,0.018144195114341885)$, $\alpha_1=(-22.567406858634186,-3.61078509738147)$, $\alpha_2=(-22.66315574581588,-3.610557892641792)$, $x(0)=(0.9997,0.91)$, $\tau\simeq0.49282201$. The worst sampled endpoint-fit defect in the Radau replay was $2.28\,10^{-15}$.

For the peak, the independent physical Radau fit gave $B=2.251797757347624$, $R=-0.0000433337729071$, $D=0.0392572735366$ and $\Delta\hat h_1=-0.0393006073071$. Here the difference between direct gap and integrated $R-D$ was $2.42\,10^{-12}$. The normalized rates were $(0.346,0.34773)$ with $\alpha_1=(-43.25,-6.92)$, $\alpha_2=(-43.4288963482,-6.91686349775)$ and $\tau\simeq0.30161720$. These replays used DOP853 at `1e-12/1e-14` and Radau at `1e-13/1e-15`.

```sh
python -B scripts/falsify_k2_horizon_rotation.py --reference-set --solver DOP853 --order 8 --samples 17
python -B scripts/falsify_k2_horizon_rotation.py --solver Radau --gaps .0001 --order 8 --samples 17
python -B scripts/falsify_k2_horizon_rotation.py --peak --solver Radau --gaps .001 --order 8 --samples 17
```

### 2026-11-29 — Opposite companion signs across a stationary control

**FALSIFIED for a universal negative companion integral on finite node-0 valleys.** The positive witness lies in the strictly rising sector. The sign restriction on strictly declining trajectories survives this test. Both fixed models start at the same occupancy and are fitted to a common second scan.

Set `(r,s,a0,x1(0),A,B)=(0.014711821433303317,0.024711821433303317,-27.809883724857077,0.10235458831322918,0.15959903093343253,0.17784382728340177)`. Vary the base model's second growth coefficient $a_1$ and solve for $x_0(0)$ so the rival model requires the same first growth coefficient at $A$ and $B$. In normalized scan units both witnesses use $(\rho_1,\rho_2)=(0.002347992444020912,0.003943982753355237)$ and $\tau=0.11431646071572325$. The table gives the normalized growth vectors. The exact witness uses the bracketed fit rather than rounded occupancies or growths.

| Raw $a_1$ | $x_0(0)$ | $\alpha_1$ | $\alpha_2$ | $\Delta\hat h_1$ | Third-state distance |
| ---: | ---: | --- | --- | ---: | ---: |
| $-0.5$ | $0.00005511020992992389525$ | $(-4.438430492858627,-0.07979951546671627)$ | $(-7.404676957513408,-0.07802979066195038)$ | $-7.45365876053\,10^{-6}$ | $7.68792342522\,10^{-8}$ |
| $+0.5$ | $0.00005336475168859833360$ | $(-4.438430492858627,+0.07979951546671627)$ | $(-7.502080995314232,+0.08158376739188440)$ | $+7.81171916193\,10^{-6}$ | $9.28144965029\,10^{-8}$ |

The reported growth gaps use independent physical Taylor fits with 36 reported digits. Both first-coefficient differences had magnitude below $2\,10^{-43}$. The slopes of $\hat h_0$ at $(A,B)$ were approximately $(-0.00577,+0.00495)$ and $(-0.00612,+0.00524)$, respectively. DOP853 at `1e-12/1e-14` and Radau at `1e-13/1e-15` each reproduced the two signs. Their initial physical velocity vectors have both entries negative on the first witness and both positive on the second.

The two sign witnesses straddle the exact stationary solution. Its first occupancy is the interior root of $a_0x_0(1-x_0)+r(x_1-x_0)=0$, about $0.00005412132162187301$. Then $a_1^*=r(x_1-x_0)/(x_1(1-x_1))\simeq0.016380680137923712$, and the rival stationary growth is $s/r$ times the base growth. At that excluded point the fitted growth agrees at all horizons. In 65 admissible sampled equality pairs, 37 had negative gap and 28 had positive gap. The quotient $\Delta\hat h_1/(a_1-a_1^*)$ stayed positive at every resolved pair, between $3.15\,10^{-6}$ and $6.97\,10^{-5}$. These are sampled signs. The opposite signs do not bracket an admissible three-scan match.

At the stationary control, the two physical Jacobians are proportional. Differentiating the fixed-endpoint fits in the two true growth coefficients predicts the $2\times2$ Jacobian of $b_s(B)-b_s(A)$ at fixed start. Its singular values are $0.00985422$ and $7.74069\,10^{-6}$, with determinant $+7.62785\,10^{-8}$. Centered finite differences at step $0.001$ agree entrywise within $8.28\,10^{-8}$. This gives a local diagnostic for distinguishing an isolated stationary root from a finite crossing away from it.

Antigravity's analytical calculation gives two positive eigenvalues of that derivative at each interior nonuniform equilibrium for fixed $0<r<s$ and $0<A<B$. In the physical Jacobian modes $-\theta_k<0$, the two eigenvalues are $\psi(\theta_k B)-\psi(\theta_k A)$ with $\psi(y)=(s/r)(1-e^{-y})/(1-e^{-(s/r)y})$. The resulting local isolation argument is unformalized. The global derivative test below has a sign reversal.

### 2026-11-29 — Joint perturbations on the declining two-sided restart

**Numerical PASS on 152 admissible equality pairs in 51 valleys.** The sweep integrated 91 designs, perturbing both base growth coefficients, both starting logits and the diffusion gap. On the nearest case, $(r,s)=(0.014711821433303317,0.029868139252079158)$, the base growth was $(-31.612914293963417,-1.3337983506749547)$ and $x(0)=(0.00011375354379550181,0.061917297974549326)$. At $A=0.3145428736772775$ the DOP853 and Radau replays solved the later equality at $B=0.4875370519564214$ and $0.4875370503496441$. The respective companion secants were $-0.000460824972547$ and $-0.000460824973118$. Both physical replays gave a nonzero third-scan gap of about $(+6.0\,10^{-10},+1.279586\,10^{-6})$. In normalized scan units the Radau witness is $(0.004627498590658189,0.00939481035174207,(-9.943616907336736,-0.4195367661273134),(-19.765844082761955,-0.41451548685747797),(0.00011375354379550181,0.061917297974549326),0.5499859992)$.

```sh
python -B scripts/falsify_k2_fixed_clocks_slice.py
python -B scripts/falsify_k2_fixed_clocks_slice.py --precision-controls
python -B scripts/falsify_k2_fixed_clocks_slice.py --equilibrium-response
python -B scripts/falsify_k2_horizon_family.py --count 80
```

### 2026-11-29 — The two-horizon growth Jacobian loses rank away from a match

**FALSIFIED for global nonsingularity or a fixed positive determinant of the growth derivative.** At fixed $(r,s,x(0),A,B)$, let $G(a)=b_s(B;a)-b_s(A;a)$. From the two separate endpoint fits, the growth derivative is
$$
G'(a)=K_s(B)^{-1}K_r(B)-K_s(A)^{-1}K_r(A).
$$
Here each $K$ differentiates the corresponding model's endpoint in its growth vector. The terminal change from occupancies to logits cancels in the ratio.

Fix $(r,s)=(0.5766259807145465,1.699869290246371)$, $x(0)=(0.9477961523021041,0.5125672965840684)$ and $(A,B)=(1,1.8250840105942796)$. Interpolate the true growth between the stationary value $a^*=r(x(0)-x(0)^{\mathrm{swap}})/p(x(0))$ and $a=(-3.8779578817704667,5.4389991415564225)$. The determinant is approximately $+0.006436002855$ at interpolation fraction $0.01$ and $-1.326724794$ at fraction $1$. Both are inside the requested box, including the nonstationarity exclusions. DOP853 and Radau locate a determinant zero at fractions $0.64345353841517$ and $0.64345353841549$, with residual magnitude below $4.2\,10^{-12}$ and scaled two-coefficient gap about $(-0.31881846,+2.10034121)$. The singularity is resolved by a sign bracket and occurs far from a third match.

At the negative-determinant endpoint the fitted normalized rival growth is $(-5.805323173100194,18.113146278471632)$ and $\tau=0.8250840105942796$. DOP853 returned determinant $-1.3267247939912903$ at `1e-12/1e-14`. Radau returned $-1.3267247939847842$ at `1e-13/1e-15`. Reproduce with `python -B scripts/falsify_k2_fixed_clocks_slice.py --growth-jacobian`.

### 2026-11-29 — Low-occupancy control with one initial speed near zero

The proposed declining anchor used $x(0)=(0.98,0.06)$, $\alpha=(-30,-4)$ and $r\simeq0.20$. It produced a peak of the **second** fitted coefficient at $T\simeq0.709880$ for $s-r=0.0005$. The first coefficient had no resolved turn on $0.08\le T\le1.55$. At $(A,B)=(0.6646234927552133,0.7882061484373304)$, the two scaled growth differences were $(-0.609555800465,-5.33\,10^{-13})$. This anchor exercises the near-zero initial-speed regime and supplies a one-coordinate return on a different branch from the proposed first-coordinate valley.

The sweep varied the low starting occupancy over $0.06,0.10,0.18,0.26,0.40$, the diffusion fraction of the zero-speed boundary over $0.815,0.93,0.995$, and $s-r$ over $0.0005,0.004,0.015$. The 45 profiles supplied 2,013 accepted one-coordinate pairs under the separated-scan cuts. Each profile's closest recorded pair occurred on a peak, 32 on the first coefficient and 13 on the second. Reproduce with `python -B scripts/falsify_k2_horizon_family.py --declining-wall`.

### 2026-11-29 — Integrating the second row on finite equal-coefficient intervals

On $\hat h_0(A)=\hat h_0(B)$, Antigravity proposed using the second row of $K_s\hat h'=w_r-\hat h$ with
$$
n=K_{s,10}/K_{s,11},\qquad R_1=\int_A^B n'(T)[\hat h_0(T)-\hat h_0(A)]\,dT,\qquad
D_1=\int_A^B\frac{\hat h_1(T)-w_{r,1}(T)}{K_{s,11}(T)}\,dT .
$$
The direct gap $\Delta\hat h_1$ checked the quadrature of $R_1-D_1$. The remaining sign question in the sampled declining valleys is whether $R_1$ can reach $D_1$ while node 1 stays maximal and $D_1>0$.

The rising sign witness above gives $R_1$ near $-7.27\,10^{-14}$ and $D_1$ near $-7.81\,10^{-6}$. DOP853 and Radau independently gave positive direct differences $7.81171977\,10^{-6}$ and $7.81172470\,10^{-6}$ at their refitted later horizons. Second-row closure errors were below $8.5\,10^{-14}$. Both initial base logit velocities are positive, and node 1 is submaximal throughout the sampled horizon interval. The positive gap comes from negative $D_1$ on this witness.

On the earlier declining valley with $(r,s)=(0.02,0.0201)$, $\alpha=(-25,-4)$, $x(0)=(0.9997,0.91)$ and $(A,B)\simeq(0.902696274345,1.347564864)$, DOP853 and Radau gave $R_1=0.000129556779$ and $D_1=0.009378278974$ / $0.009378279000$. The ratio $R_1/D_1=0.0138145580$ leaves a direct gap near $-0.0092487222$. Quadrature and direct refits agreed within $1.8\,10^{-12}$. Node 1 stayed maximal and every sampled refitted rival started with both decline speeds positive. The smallest sampled $\hat h_1-w_{r,1}$ was $0.0202130$. The ratio derivative $n'$ stayed negative on the samples, so the rotation term acts against the positive drag on this valley.

For comparison the near-wall peak at $(r,s)=(0.3334090909090909,0.3484090909090909)$, $x(0)=(0.98,0.1)$, $\alpha=(-30,-4)$ and $A=0.935$ has $B\simeq1.0378471194$. The normalized tuple is $(0.3117375,0.3257625,(-28.05,-3.74),(-29.12792294169031,-3.72345453986926),(0.98,0.1),0.10999691915422)$. DOP853 and Radau give $R_1\simeq-1.624814\,10^{-7}$, $D_1=0.0064555741$ / $0.0064555722$ and direct gap $-0.0064557366$ / $-0.0064557347$. Node 1 stays maximal on the samples, with minimum $\hat h_1-w_{r,1}$ of $0.057089$. The sampled refitted rivals all start strictly declining. All two-row replays used DOP853 at `1e-12/1e-14` and independent physical Radau at `1e-13/1e-15`.

```sh
python -B scripts/falsify_k2_horizon_rotation.py --allow-nondeclining --case '{"name":"rising-control","rho1":0.014711821433303317,"rho2":0.024711821433303317,"alpha1":[-27.809883724857077,0.5],"u0":[0.00005336475168859833,0.10235458831322918],"tau":1}' --gaps .01 --first .15959903093343253 --later .17784382728340177 --window .1742 .182 --order 6 --samples 13
python -B scripts/falsify_k2_horizon_rotation.py --gaps .0001 --order 7 --samples 13
python -B scripts/falsify_k2_horizon_rotation.py --case '{"name":"near-wall-peak","rho1":0.3334090909090909,"rho2":0.3484090909090909,"alpha1":[-30,-4],"u0":[0.98,0.1],"tau":1}' --gaps .015 --first .935 --later 1.047 --window 1.025 1.074 --order 6 --samples 13
```
