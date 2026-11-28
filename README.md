# ConnectomeFKPP: Discrete-Snapshot Identifiability of Heterogeneous Connectome Fisher–KPP Models

[![Verify Lean 4 Proof and Numerical Suite](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml/badge.svg)](https://github.com/stevenkippax/connectome-fkpp-identifiability/actions/workflows/verify.yml)

Machine-checked **Lean 4 + Mathlib** formalization (`0 sorry`, standard Lean axioms `[propext, Classical.choice, Quot.sound]` only), symbolic/numerical verification suite, and preprint manuscript characterizing when longitudinal neuroimaging snapshots (e.g., $m = 2$ vs. $m = 3$ tau-PET scans) uniquely separate axonal trans-synaptic prion transport ($\rho \ge 0$) from heterogeneous cell-autonomous regional vulnerability ($\alpha \in \mathbb{R}^N$) in the network Fisher–KPP equation:

$$\frac{du_i}{dt} = -\rho \sum_{j \in V} L_{ij} u_j + \alpha_i u_i (1 - u_i), \qquad u_i(t) \in (0, 1).$$

- **Graduated problem dossier:** [`alzh.ai/unsolved/connectome-tau-fkpp-identifiability`](https://alzh.ai/unsolved/connectome-tau-fkpp-identifiability)
- **Open finite-step follow-up:** [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity)
- **Preprint manuscript (LaTeX):** [`paper/main.tex`](./paper/main.tex) and [`paper/references.bib`](./paper/references.bib)

## Main Results (All Machine-Checked in Lean 4)

| Result | Lean 4 Theorem | Module |
| :--- | :--- | :--- |
| Edgewise SOS positivity of symmetrized logit-Jacobian $M(u) = P(u) J_f(u)$ on every non-uniform $u \in (0,1)^V$ | `quadM_eq_sos`, `quadM_pos_of_nonuniform` | [`ConnectomeFKPP/MMatrix.lean`](./ConnectomeFKPP/MMatrix.lean) |
| Universal $m = 2$ non-identifiability via exact uncoupled ($\rho' = 0$) trajectories for unrestricted $\alpha \in \mathbb{R}^V$ | `m2_uncoupled_mimic` | [`ConnectomeFKPP/SnapshotsM2.lean`](./ConnectomeFKPP/SnapshotsM2.lean) |
| Exact $\alpha \ge 0$ mimicry criterion at $m = 2$ and seed-efflux diffusivity lower bound $\rho \ge \frac{\log(u_i(t_1)/u_i(t_2))}{d_i(t_2-t_1)}$ | `m2_nonneg_mimic_iff`, `m2_nonneg_rho_degree_lower_bound` | [`ConnectomeFKPP/SnapshotsM2.lean`](./ConnectomeFKPP/SnapshotsM2.lean) |
| Continuous-time global identifiability iff $M(u(t_0))\dot{u}(t_0) \ne 0$ | `continuous_time_identifiability` | [`ConnectomeFKPP/ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| Sharp $m = 3$ known-time Taylor sensitivity rank $N+1$ (ruling out Laplacian-eigenvector seed degeneracy) | `m3_known_time_full_rank_iff`, `m3_laplacian_eigenvector_no_degeneracy` | [`ConnectomeFKPP/ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| Sharp $m = 3$ unknown-interval ratio $\tau$ sensitivity rank $N+2$ ($M(u_0)$-eigenvector degeneracy) | `m3_unknown_tau_full_rank_iff` | [`ConnectomeFKPP/ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| Exact FTC integral criterion for finite-interval $m = 3$ known-time $\rho' = 0$ mimicry | `m3_known_uncoupling_integral_iff` | [`ConnectomeFKPP/ContinuousAndM3.lean`](./ConnectomeFKPP/ContinuousAndM3.lean) |
| Exact global **all-$m$** ($m \ge 2$) unknown-interval $\rho > 0$ vs. $\rho' = 0$ dual trajectories on balanced 2-block equitable partitions | `antisymmetric_all_m_unknown_interval_dual` | [`ConnectomeFKPP/EquitableDuals.lean`](./ConnectomeFKPP/EquitableDuals.lean) |
| Global finite-interval $m = 3$ **known-time** uncoupling impossibility on monotone antisymmetric equitable trajectories | `antisymmetric_m3_known_time_globally_impossible` | [`ConnectomeFKPP/EquitableDuals.lean`](./ConnectomeFKPP/EquitableDuals.lean) |

## Reproducing Locally

```bash
# 1. Verify the Lean 4 formalization (toolchain: leanprover/lean4:v4.28.0)
lake exe cache get
lake build

# 2. Run the 5-suite SymPy + SciPy DOP853 numerical verification suite
python3 verify_all_theorems.py
```

## Open Problem

Upgrading infinitesimal ($\Delta t \to 0$) $m = 3$ known-time rank (`m3_known_time_full_rank_iff`) and antisymmetric equitable impossibility (`antisymmetric_m3_known_time_globally_impossible`) to **global finite-interval ($\Delta t_1, \Delta t_2 > 0$) injectivity** on general connected graphs remains open and is tracked at [`alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity`](https://alzh.ai/unsolved/connectome-tau-fkpp-global-m3-injectivity).

## License

MIT License (see [`LICENSE`](./LICENSE)).
