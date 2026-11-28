import ConnectomeFKPP.Basic
import ConnectomeFKPP.MMatrix
import ConnectomeFKPP.SnapshotsM2
import ConnectomeFKPP.ContinuousAndM3
import ConnectomeFKPP.EquitableDuals
import ConnectomeFKPP.VariationalBridge
import ConnectomeFKPP.FiniteIntervalM3
import ConnectomeFKPP.NoiseBounds
import ConnectomeFKPP.LargeRhoGlobal
import ConnectomeFKPP.SnapshotMonotonicity

/-!
# Connectome Fisher–KPP Identifiability (`connectome-tau-fkpp-identifiability`)

Complete machine-checked Lean 4 formalization of the core algebraic, spectral, and dynamical
theorems resolving trans-synaptic diffusivity `ρ` vs. regional vulnerability `α_i` identifiability
in connectome Fisher–KPP models on arbitrary connected weighted graphs `G = (V, E, W)`:

* `ConnectomeFKPP.Basic`: Connected weighted connectome graph `ConnectomeGraph`, Laplacian kernel
  (`lap_eq_zero_iff_uniform`), logit/sigmoid calculus (`hasDerivAt_logit`, `hasDerivAt_sigmoid`).
* `ConnectomeFKPP.MMatrix` (**Theorem 1**): Exact sum-of-squares M-matrix factorization
  (`quadM_eq_sos`), strict positive definiteness & invertibility of `M(u) = P(u) J_f(u)` for
  non-uniform states (`quadM_pos_of_nonuniform`, `mulM_eq_zero_iff_of_nonuniform`), and exact
  boundary instability identities at `u = 0` and `u = 1` (`boundary_instability_zero_neg`,
  `boundary_instability_one_neg`).
* `ConnectomeFKPP.SnapshotsM2` (**Theorem 2**): Universal `m = 2` non-identifiability for
  unrestricted `α ∈ ℝ^V` (`m2_uncoupled_mimic`), exact non-negative `α ≥ 0` characterization
  (`m2_nonneg_mimic_iff`), and Grönwall-based closed-form nodal degree lower bound on `ρ` under
  focal seed efflux (`m2_nonneg_rho_degree_lower_bound`).
* `ConnectomeFKPP.ContinuousAndM3` (**Theorems 3, 4, 5 & Corollaries 4.1–4.3**): Weighted
  logit-curvature negativity law (`weighted_logit_curvature_neg`), global continuous-time
  identifiability (`continuous_time_identifiability`), sharp `m = 3` known-interval full-rank
  criterion (`m3_known_time_full_rank_iff`, `mulM_fkppRHS_ne_zero_iff`), uniform-seed
  heterogeneous-`α` identifiability (`m3_uniform_seed_heterogeneous_alpha_identifiable`), no
  Laplacian-eigenvector algebraic degeneracy (`m3_laplacian_eigenvector_no_degeneracy`), exact
  `O(ε)` `-ρ λ² v` & `O(ε²)` spectral conditioning cancellation
  (`laplacian_eigenvector_exact_cancellation`, `laplacian_eigenvector_second_order_sum`), sharp
  `m = 3` unknown-interval `M(u₀)`-eigenvector criterion (`m3_unknown_tau_full_rank_iff`), and
  exact FTC integral uncoupling criterion (`m3_known_uncoupling_integral_iff`).
* `ConnectomeFKPP.EquitableDuals` (**Theorem 6b & Corollary 4.3**): Balanced 2-block equitable
  antisymmetric invariance (`antiLift_isFKPPSolution`), exact `M(u)`-eigenvector property
  (`antiLift_signVec_eigenvector`), exact ALL-`m` unknown-interval uncoupled dual family
  (`antisymmetric_all_m_unknown_interval_dual`), and exact global finite-interval `m = 3`
  known-time uncoupling impossibility (`antisymmetric_m3_known_time_globally_impossible`).
* `ConnectomeFKPP.VariationalBridge`: End-to-end ODE variational convergence of finite-`h`
  snapshot divided differences to `taylorMapKnown` and `taylorMapUnknown`, plus exact `u`-space
  Schur-shifted curvature (`u_space_schur_shift_second_deriv`).
* `ConnectomeFKPP.FiniteIntervalM3`: Exact logit-velocity drift derivative
  (`hasDerivAt_diffRatio_logit_vel`), global box Lipschitz bound (`diffRatio_sub_abs_le_of_box`),
  dominant-node impossibility, and explicit small-`ρ` finite-interval `m = 3` uniqueness
  (`finite_interval_m3_unique_small_rho`).
* `ConnectomeFKPP.NoiseBounds`: Deterministic worst-case `ε`-noise `m = 2` bound
  (`m2_noisy_rho_lower_bound`), exact algebraic Schur-complement quadratic minimizations for
  short-interval `m = 3` CRLB (`crlb_schur_fixed_u0`, `crlb_schur_noisy_u0`), and unique small-`T`
  midpoint optimality (`crlb_noisy_u0_optimal_midpoint`).
* `ConnectomeFKPP.LargeRhoGlobal`: Arbitrary-`ρ` global theorems — exact cubic gradient-flow
  dissipation and no-return (`fkpp_no_return`), exact global monotonicity pairing and interior
  equilibrium uniqueness (`diffRatio_monotone_pairing_eq_quadM_sum`,
  `interior_equilibrium_unique_of_nonuniform`), global strict `ℓ_∞` logit-speed decay
  (`logitSpeedLinf_strictAnti`), global ODE uniqueness, Kamke–Müller comparison, and unconditional
  `K₂` fixed-`ρ` `m = 2` uniqueness (`fixed_rho_m2_unique_K2`), plus one-sided first-interval
  dominant-node impossibility on arbitrary connected graphs and uniform-`α` and snapshot-checkable
  rank-reversal `m = 3` uncoupling impossibility on `K₂`.
* `ConnectomeFKPP.SnapshotMonotonicity`: No two uniform snapshots (`no_two_uniform_snapshots`),
  the universal snapshot-velocity monotonicity law (`snapshot_logitVel_strictAnti_of_uncoupling`)
  and forced triple level-crossing theorem (`m3_uncoupling_forces_triple_crossing`) on every
  connected graph `G` at arbitrary `ρ > 0`, and **unconditional arbitrary-`ρ` finite-interval
  `m = 3` uncoupling impossibility on all 2-block equitable partitions and on `K₂`**
  (`finite_interval_m3_uncoupling_impossible_two_block_equitable`,
  `finite_interval_m3_uncoupling_impossible_K2`).
-/
