# ConnectomeFKPP: Discrete-Snapshot Structural and Practical Identifiability of Heterogeneous Connectome Fisher–KPP Models

[![Verify Lean 4 Proof and Numerical Suite](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml/badge.svg)](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml)

Machine-checked **Lean 4 + Mathlib** formalization (`0 sorry`, default `maxHeartbeats`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only), symbolic/numerical verification suites, and preprint manuscript studying when discrete longitudinal neuroimaging snapshots ($m = 2$ vs. $m = 3$ tau-PET scans) separate axonal trans-synaptic prion-like spread ($\rho \ge 0$) from spatially heterogeneous cell-autonomous regional vulnerability ($\alpha \in \mathbb{R}^N$) in the network Fisher–KPP ODE:

$$\frac{du_i}{dt} = -\rho \sum_{j \in V} L_{ij} u_j + \alpha_i u_i (1 - u_i), \qquad u_i(t) \in (0, 1).$$

- **Preprint manuscript (LaTeX & compiled PDF):** [`paper/main.tex`](./paper/main.tex), [`paper/main.pdf`](./paper/main.pdf), [`paper/fig_crlb.pdf`](./paper/fig_crlb.pdf), [`paper/references.bib`](./paper/references.bib)
- **Archived problem dossier:** [`alzh.ai/unsolved/connectome-tau-fkpp-identifiability`](https://alzh.ai/unsolved/connectome-tau-fkpp-identifiability)
- **Open large-$\rho$ finite-interval follow-up:** [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity)

## Main Results (8 Lean 4 Modules, All Machine-Checked)

| Result | Scope | Lean 4 Theorem | Module |
| :--- | :--- | :--- | :--- |
| Edgewise SOS positivity of symmetrized logit-Jacobian $M(u) = P(u) J_f(u)$ on every non-uniform $u \in (0,1)^V$ | Global on all connected $G$ | `quadM_eq_sos`, `quadM_pos_of_nonuniform` | [`MMatrix.lean`](./ConnectomeFKPP/MMatrix.lean) |
| Universal $m = 2$ uncoupled ($\rho' = 0$) mimicry for unrestricted $\alpha \in \mathbb{R}^V$, $\alpha \ge 0$ iff criterion, and seed-efflux lower bound $\rho \ge \frac{\log(u_i(t_1)/u_i(t_2))}{d_i(t_2-t_1)}$ | Global ($m = 2$, finite $\Delta t > 0$) | `m2_uncoupled_mimic`, `m2_nonneg_mimic_iff`, `m2_nonneg_rho_degree_lower_bound` | [`SnapshotsM2.lean`](./ConnectomeFKPP/SnapshotsM2.lean) |
| Continuous-time identifiability, local $m = 3$ known-time rank $N+1$ & unknown-$\tau$ rank $N+2$ conditions, and FTC integral uncoupling criterion | Continuous-time & local ($\Delta t \to 0$) | `continuous_time_identifiability`, `m3_known_time_full_rank_iff`, `m3_laplacian_eigenvector_no_degeneracy`, `m3_unknown_tau_full_rank_iff`, `m3_known_uncoupling_integral_iff` | [`ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| End-to-end convergence of true ODE parametric sensitivities `IsLogitSensitivity` to `taylorMapKnown` / `taylorMapUnknown`, plus $u$-space Schur-shift curvature $\ddot{c}(t_0) = -M(u_0)\dot{u}_0$ | Exact ODE $\to$ Taylor bridge | `true_snapshot_divided_diff_tendsto_taylorMapKnown`, `true_snapshot_divided_diff_tendsto_taylorMapUnknown`, `u_space_schur_shift_second_deriv` | [`VariationalBridge.lean`](./ConnectomeFKPP/VariationalBridge.lean) |
| Exact all-$m$ ($m \ge 2$) unknown-interval $\rho > 0$ vs. $\rho' = 0$ duals on balanced 2-block equitable partitions (with antisymmetric $\alpha_B = -a$), vs. $m = 3$ known-time impossibility | Global on balanced 2-block equitable $G$ | `antisymmetric_all_m_unknown_interval_dual`, `antisymmetric_m3_known_time_globally_impossible` | [`EquitableDuals.lean`](./ConnectomeFKPP/EquitableDuals.lean) |
| Exact logit-velocity drift derivative identity, global logit-space Lipschitz bound $L_f = \frac{3 d_{\max}}{2\delta(1-\delta)}$, arbitrary-$\rho$ dominant-node impossibility, and **global finite-interval ($\Delta t > 0$) $m = 3$ uniqueness for small $\rho < \rho_*$** | Global finite-interval ($\Delta t > 0$) on all connected $G$ | `hasDerivAt_diffRatio_logit_vel`, `diffRatio_sub_abs_le_of_box`, `uncoupled_ref_strict_jump_exists`, `finite_interval_m3_uncoupling_impossible_of_dominant_node`, `finite_interval_m3_unique_small_rho` | [`FiniteIntervalM3.lean`](./ConnectomeFKPP/FiniteIntervalM3.lean) |
| Noise-robust worst-case $m = 2$ seed-efflux bound, closed-form Schur-complement $m = 3$ Cramér–Rao lower bounds ($\propto \sigma / h^2 \|M(u_0)\dot{u}_0\|_2$) for fixed and noisy $u_0$, and optimal middle-scan midpoint theorem ($s^* = 1/2$) | Noise stability & clinical trial design | `m2_noisy_rho_lower_bound`, `crlb_schur_fixed_u0`, `crlb_schur_noisy_u0`, `crlb_noisy_u0_optimal_midpoint` | [`NoiseBounds.lean`](./ConnectomeFKPP/NoiseBounds.lean) |

## Practical Identifiability Summary (Synthetic ADNI / BioFINDER-2 Parameter Regime)

To evaluate practical identifiability under realistic tau-PET noise without making unverified empirical claims on patient scans, [`verify_noise_and_finite_m3.py`](./verify_noise_and_finite_m3.py) evaluates the exact Fisher Information Matrix Cramér–Rao Lower Bound (CRLB) on synthetic $N = 10$ Braak and $N = 68$ cortical connectomes calibrated to published tau-PET scales ($\rho = 0.25\,\mathrm{yr}^{-1}$, $\sigma_{\mathrm{PET}} = 0.05$, all 3 scans noisy):

- Because $\rho$ enters curvature only at $O(\Delta t^2)$, the single-subject CRLB scales as $\operatorname{SD}(\hat{\rho}) \sim \frac{2\sqrt{2(\tau^2-\tau+1)}}{\tau(\tau-1)} \frac{\sigma}{\Delta t^2 \|M(u_0)\dot{u}_0\|_2}$ at short gaps and rises again at very long gaps due to logistic saturation, producing a **U-shaped practical identifiability window** ([`paper/fig_crlb.pdf`](./paper/fig_crlb.pdf)).
- At typical ADNI / BioFINDER-2 scan spacing ($\Delta t = 1.5\,\mathrm{yr}$, total duration $3\,\mathrm{yr}$), unregularized single-subject recovery is noise-dominated ($\mathrm{CV} \approx 556\%$, requiring $K \approx 772$ pooled subjects for $\mathrm{CV} \le 20\%$); doubling scan spacing to $\Delta t = 3.0\,\mathrm{yr}$ cuts required cohort size by $\approx 9\times$ ($K \approx 84$).
- For fixed total duration $T$, placing the middle scan at the midpoint $s^* = 1/2$ is uniquely optimal in the small-$T$ asymptotic regime (and $s^* \approx 0.45$ numerically at $T = 3\,\mathrm{yr}$).

*(Note: All ADNI/BioFINDER-2 numbers above are synthetic calibrations using published parameter ranges; empirical validation on individual longitudinal patient scans remains future work.)*

## Reproducing Locally

```bash
# 1. Verify all 8 Lean 4 modules (toolchain: leanprover/lean4:v4.36.0)
lake exe cache get
lake build

# 2. Run core symbolic + DOP853 numerical verification suite
python3 verify_all_theorems.py

# 3. Run variational bridge, finite-interval small-rho, and synthetic CRLB suite (regenerates paper/fig_crlb.pdf)
python3 verify_noise_and_finite_m3.py
```

## Remaining Open Problem

With `finite_interval_m3_unique_small_rho` establishing global finite-interval ($\Delta t > 0$) $m = 3$ uniqueness in the small-$\rho$ regime on arbitrary connected graphs and `finite_interval_m3_uncoupling_impossible_of_dominant_node` ruling out uncoupled mimicry at arbitrary $\rho$ under a persistent dominant-velocity vertex, the remaining open question is **arbitrary / large-$\rho$ global finite-interval injectivity** at $m = 3$ known timestamps on general connected graphs, tracked at [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity).

## License

MIT License (see [`LICENSE`](./LICENSE)).
