# ConnectomeFKPP: Discrete-Snapshot Structural and Practical Identifiability of Heterogeneous Connectome Fisher–KPP Models

[![Verify Lean 4 Proof and Numerical Suite](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml/badge.svg)](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml)

Machine-checked **Lean 4 + Mathlib** formalization (`0 sorry`, default `maxHeartbeats`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only), symbolic/numerical verification suites, and preprint manuscript studying when discrete longitudinal neuroimaging snapshots ($m = 2$ vs. $m = 3$ tau-PET scans) separate axonal trans-synaptic prion-like spread ($\rho \ge 0$) from spatially heterogeneous cell-autonomous regional vulnerability ($\alpha \in \mathbb{R}^N$) in the network Fisher–KPP ODE:

$$\frac{du_i}{dt} = -\rho \sum_{j \in V} L_{ij} u_j + \alpha_i u_i (1 - u_i), \qquad u_i(t) \in (0, 1).$$

- **Preprint manuscript (LaTeX & compiled PDF):** [`paper/main.tex`](./paper/main.tex), [`paper/main.pdf`](./paper/main.pdf), [`paper/fig_crlb.pdf`](./paper/fig_crlb.pdf), [`paper/references.bib`](./paper/references.bib)
- **Archived problem dossier:** [`alzh.ai/unsolved/connectome-tau-fkpp-identifiability`](https://alzh.ai/unsolved/connectome-tau-fkpp-identifiability)
- **Open large-$\rho$ finite-interval follow-up:** [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity)

## Main Results (10 Lean 4 Modules, 50 CI Axiom-Checked Constants)

| Result | Scope | Lean 4 Theorem | Module |
| :--- | :--- | :--- | :--- |
| Edgewise SOS positivity of symmetrized logit-Jacobian $M(u) = P(u) J_f(u)$ on every non-uniform $u \in (0,1)^V$ | Global on all connected $G$ | `quadM_eq_sos`, `quadM_pos_of_nonuniform` | [`MMatrix.lean`](./ConnectomeFKPP/MMatrix.lean) |
| Universal $m = 2$ uncoupled ($\rho' = 0$) mimicry for unrestricted $\alpha \in \mathbb{R}^V$, $\alpha \ge 0$ iff criterion, and seed-efflux lower bound $\rho \ge \frac{\log(u_i(t_1)/u_i(t_2))}{d_i(t_2-t_1)}$ | Global ($m = 2$, finite $\Delta t > 0$) | `m2_uncoupled_mimic`, `m2_nonneg_mimic_iff`, `m2_nonneg_rho_degree_lower_bound` | [`SnapshotsM2.lean`](./ConnectomeFKPP/SnapshotsM2.lean) |
| Continuous-time identifiability, local $m = 3$ known-time rank $N+1$ & unknown-$\tau$ rank $N+2$ conditions, and FTC integral uncoupling criterion | Continuous-time & local ($\Delta t \to 0$) | `continuous_time_identifiability`, `m3_known_time_full_rank_iff`, `m3_laplacian_eigenvector_no_degeneracy`, `m3_unknown_tau_full_rank_iff`, `m3_known_uncoupling_integral_iff` | [`ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| End-to-end convergence of ODE parametric sensitivities (`IsLogitSensitivity` hypothesis) to `taylorMapKnown` / `taylorMapUnknown`, plus $u$-space Schur-shift curvature $\ddot{c}(t_0) = -M(u_0)\dot{u}_0$ | Exact ODE $\to$ Taylor bridge | `true_snapshot_divided_diff_tendsto_taylorMapKnown`, `true_snapshot_divided_diff_tendsto_taylorMapUnknown`, `u_space_schur_shift_second_deriv` | [`VariationalBridge.lean`](./ConnectomeFKPP/VariationalBridge.lean) |
| **Universal snapshot-velocity monotonicity law, forced triple level-crossing, and unconditional arbitrary-$\rho$ $m = 3$ uncoupling impossibility on $K_2$ and all 2-block equitable partitions** (arbitrary positive cross-degrees $d_{AB}, d_{BA} > 0$, unrestricted $\alpha_A, \alpha_B \in \mathbb{R}$, covering $K_2$, all stars $S_k$, and all $K_{p,q}$). Rules out the uncoupled ($\rho' = 0$) alternative. | **Arbitrary $\rho > 0$**, finite $\Delta t > 0$ | `no_two_uniform_snapshots`, `snapshot_logitVel_strictAnti_of_uncoupling`, `m3_uncoupling_forces_triple_crossing`, `finite_interval_m3_uncoupling_impossible_two_block_equitable`, `finite_interval_m3_uncoupling_impossible_K2` | [`SnapshotMonotonicity.lean`](./ConnectomeFKPP/SnapshotMonotonicity.lean) |
| Exact all-$m$ ($m \ge 2$) unknown-interval $\rho > 0$ vs. $\rho' = 0$ duals on balanced 2-block equitable partitions (with antisymmetric $\alpha_B = -a$), vs. $m = 3$ known-time impossibility | Global on balanced 2-block equitable $G$ | `antisymmetric_all_m_unknown_interval_dual`, `antisymmetric_m3_known_time_globally_impossible` | [`EquitableDuals.lean`](./ConnectomeFKPP/EquitableDuals.lean) |
| Exact logit-velocity drift derivative identity, global logit-space Lipschitz bound $L_f = \frac{3 d_{\max}}{2\delta(1-\delta)}$, dominant-node impossibility, and finite-interval ($\Delta t > 0$) $m = 3$ uniqueness in a conservative small-$\rho$ regime ($0 \le \rho_1, \rho_2 < \rho_*$) | Finite-interval ($\Delta t > 0$) on all connected $G$ | `hasDerivAt_diffRatio_logit_vel`, `diffRatio_sub_abs_le_of_box`, `uncoupled_ref_strict_jump_exists`, `finite_interval_m3_uncoupling_impossible_of_dominant_node`, `finite_interval_m3_unique_small_rho` | [`FiniteIntervalM3.lean`](./ConnectomeFKPP/FiniteIntervalM3.lean) |
| **Arbitrary-$\rho$ global dynamical invariants**: gradient-flow dissipation & no-return; exact $M(u)$-pairing monotonicity identity yielding global injectivity of $f$ & unique non-uniform interior equilibria; strict decay of $\|\dot{z}(t)\|_\infty$; Kamke–Müller cooperative comparison & unconditional $K_2$ fixed-$\rho$ $m=2$ uniqueness; and one-sided first-interval dominance & specialized $K_2$ impossibility results. The gradient-flow structure and Kamke–Müller comparison are classical and formalized here rather than claimed as new. | **Arbitrary $\rho > 0$**, global | `fkpp_no_return`, `diffRatio_monotone_pairing_eq_quadM_sum`, `interior_equilibrium_unique_of_nonuniform`, `logitSpeedLinf_strictAnti`, `fixed_rho_m2_unique_K2`, `finite_interval_m3_uncoupling_impossible_first_interval_max`, `finite_interval_m3_uncoupling_impossible_K2_uniform_alpha`, `finite_interval_m3_uncoupling_impossible_K2_rank_reversal` | [`LargeRhoGlobal.lean`](./ConnectomeFKPP/LargeRhoGlobal.lean) |
| Noise-robust worst-case $m = 2$ seed-efflux bound, algebraic Schur-complement quadratic minimizations for short-interval $m = 3$ Cramér–Rao lower bounds ($\propto \sigma / h^2 \|M(u_0)\dot{u}_0\|_2$), and unique small-$T$ midpoint optimality ($s^* = 1/2$) | Noise stability & clinical trial design | `m2_noisy_rho_lower_bound`, `crlb_schur_fixed_u0`, `crlb_schur_noisy_u0`, `crlb_noisy_u0_optimal_midpoint` | [`NoiseBounds.lean`](./ConnectomeFKPP/NoiseBounds.lean) |

## Practical Identifiability Summary (HCP Connectome, ADNI / BioFINDER-2 Parameter Regime)

[`verify_noise_and_finite_m3.py`](./verify_noise_and_finite_m3.py) evaluates practical identifiability under realistic tau-PET noise without making unverified empirical claims on patient scans.
- **What it computes:** the exact Fisher Information Matrix Cramér–Rao Lower Bound (CRLB).
- **Networks:**
  - the real $N = 68$ Human Connectome Project Desikan–Killiany group structural connectome (ENIGMA Toolbox; see [`data/connectomes/hcp_dk68/SOURCE.md`](./data/connectomes/hcp_dk68/SOURCE.md));
  - a hand-built $N = 10$ Braak network.
- **Parameters:** published tau-PET scales ($\rho = 0.25\,\mathrm{yr}^{-1}$, $\sigma_{\mathrm{PET}} = 0.05$, all 3 scans noisy). On the HCP connectome, baseline tau and vulnerability follow each region's Braak stage.

Results:
- **A U-shaped window.** Because $\rho$ enters curvature only at $O(\Delta t^2)$, the single-subject CRLB scales as $\operatorname{SD}(\hat{\rho}) \sim \frac{2\sqrt{2(\tau^2-\tau+1)}}{\tau(\tau-1)} \frac{\sigma}{\Delta t^2 \|M(u_0)\dot{u}_0\|_2}$ at short gaps. It rises again at very long gaps because of logistic saturation, producing a **U-shaped practical identifiability window** ([`paper/fig_crlb.pdf`](./paper/fig_crlb.pdf)).
- **Typical spacing is noise-dominated.** At typical ADNI / BioFINDER-2 scan spacing ($\Delta t = 1.5\,\mathrm{yr}$, total duration $3\,\mathrm{yr}$), unregularized single-subject recovery has $\mathrm{CV} \approx 344\%$. Reaching $\mathrm{CV} \le 20\%$ takes $K \approx 297$ pooled subjects ($237$–$387$ across 20 jitter seeds). Doubling scan spacing to $\Delta t = 3.0\,\mathrm{yr}$ cuts the required cohort size by $\approx 7\times$ ($K \approx 40$; $6.7$–$8.1\times$ across seeds).
- **Middle-scan placement.** For fixed total duration $T$, placing the middle scan at the midpoint $s^* = 1/2$ is uniquely optimal in the small-$T$ asymptotic regime. Numerically, $s^* \approx 0.48$ at $T = 3\,\mathrm{yr}$ on the HCP connectome.

*(Note: the connectome is empirical, but the tau trajectories are simulated with published parameter ranges; validation on individual longitudinal patient scans remains future work.)*

## Reproducing Locally

```bash
# 1. Verify all 10 Lean 4 modules (toolchain: leanprover/lean4:v4.36.0)
lake exe cache get
lake build

# 2. Run core symbolic + DOP853 numerical verification suite
python3 verify_all_theorems.py

# 3. Run variational bridge, finite-interval, large-rho global, and HCP CRLB suite (regenerates paper/fig_crlb.pdf)
python3 verify_noise_and_finite_m3.py
```

## Remaining Open Problem

With `FiniteIntervalM3.lean` proving finite-interval ($\Delta t > 0$) $m = 3$ uniqueness in a conservative small-$\rho$ regime on all connected graphs, `LargeRhoGlobal.lean` proving arbitrary-$\rho$ global invariants and unconditional $K_2$ fixed-$\rho$ $m = 2$ uniqueness, and `SnapshotMonotonicity.lean` proving **unconditional arbitrary-$\rho$ finite-interval $m = 3$ uncoupling impossibility on $K_2$ and all 2-block equitable partitions** (plus the universal snapshot-velocity monotonicity and triple-crossing laws on all connected graphs), two sharp questions remain open (tracked at [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity)):
1. **Fixed-$\rho$ $m = 2$ uniqueness for $N \ge 3$** (an explicit $3 \times 3$ piecewise-constant symmetric Metzler test on $P_3$ achieves $\det(K) = -1.05 \times 10^4 < 0$, verified in `verify_noise_and_finite_m3.py` Check 5D, showing numerically that any proof for $N \ge 3$ must exploit FKPP's nonlinear coupling).
2. **Unrestricted arbitrary-$\rho$ global finite-interval $m = 3$ injectivity** for two distinct positive diffusivities $\rho_1 \ne \rho_2 > 0$ (even on $K_2$) and for general connected graphs $G$ ($N \ge 3$) without equitable symmetry.

## License

MIT License (see [`LICENSE`](./LICENSE)).
