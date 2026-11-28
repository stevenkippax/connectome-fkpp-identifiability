"""Test the two-interval matrix kernel from the time-rescaled infinitesimal equations."""

import argparse
import json
import numpy as np
from scipy.integrate import solve_ivp

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_flow import (
    NumericalError,
    SolverSettings,
    branch_derivative,
    f_and_jacobian,
    initial_velocity,
    logit,
    solve_flow,
)
from falsify_k2_two_rho import emit, extra_cases, finalists
from falsify_k2_two_interval import LEVEL_RETURN


def kernel(case, settings, *, horizon=20.0, verify=False):
    r, a, z0 = case.rho1, np.asarray(case.alpha1), logit(case.u0)
    if (np.linalg.norm(initial_velocity(r, a, z0)) < 1e-8 or
            abs(case.u0[1]-case.u0[0]) + abs(a[1]-a[0]) < 1e-8):
        raise NumericalError("excluded initial condition")
    first = solve_flow(r, a, z0, 1.0, settings, sensitivities=True)
    K1 = first.sensitivity[:, 1:]
    beta = r * branch_derivative(first) - a
    times = (
        np.array([case.tau])
        if verify
        else np.unique(np.r_[case.tau, np.geomspace(0.001, max(case.tau, horizon), 67)])
    )
    end = times[-1]
    total = solve_flow(r, a, z0, 1 + end, settings, sensitivities=True, dense_output=True)
    post = solve_flow(r, a, first.z, end, settings, sensitivities=True, dense_output=True)
    raw = (1 + 1 / times) * post.sensitivity_at(times)[:, 1:, :] - total.sensitivity_at(1 + times)[
        :, 1:, :
    ]
    matrices = np.moveaxis(raw, -1, 0)
    singulars = np.linalg.svd(matrices, compute_uv=False)
    signed_ratio = (
        np.sign(np.linalg.det(matrices)) * singulars[:, 1] / np.maximum(singulars[:, 0], 1e-300)
    )
    eig = np.linalg.eigvals(matrices).real.min(axis=1)
    spectral_score = eig / np.maximum(singulars[:, 0], 1e-300)
    j = int(np.argmin(spectral_score))
    i = int(np.argmin(signed_ratio))
    row = dict(
        case=case._asdict(),
        beta=beta,
        method=settings.method,
        tau=times[i],
        L=matrices[i],
        signed_ratio=signed_ratio[i],
        singular_values=singulars[i],
        ratio_at_requested_tau=signed_ratio[np.flatnonzero(times == case.tau)[0]],
        negative_resolved_samples=np.sum((signed_ratio < -1e-6) & (singulars[:, 1] > 1e-9)),
        minimum_real_part=eig[j], spectral_ratio=spectral_score[j], spectral_tau=times[j],
        trace_at_spectral_minimum=np.trace(matrices[j]),
        negative_spectral_samples=np.count_nonzero((spectral_score < -1e-6) & (eig < -1e-9)),
    )
    if verify:
        # Independent single forced IVP, started with -K1 so no subtraction of the
        # original and restarted sensitivities is used at the terminal time.
        def rhs(t, state):
            f, jac = f_and_jacobian(state[:2])
            matrix = state[2:].reshape(2, 2)
            return np.r_[a - r * f, (-r * jac @ matrix + np.eye(2) / case.tau).ravel()]

        sol = solve_ivp(
            rhs,
            (0.0, case.tau),
            np.r_[first.z, -K1.ravel()],
            method=settings.method,
            rtol=settings.rtol,
            atol=settings.atol,
        )
        if not sol.success:
            raise NumericalError(sol.message)
        force = sol.y[2:, -1].reshape((2, 2))
        # rho*w(T)=tau*L*beta by the kernel identity and the scan-2 fit.
        w = total.sensitivity[:, 0] + total.sensitivity[:, 1:] @ branch_derivative(first)
        row.update(
            direct_L=force,
            direct_determinant=np.linalg.det(force),
            determinant=np.linalg.det(matrices[i]),
            direct_matrix_gap=np.max(abs(force - matrices[i])),
            sensitivity_identity_defect=np.max(abs(r * w - case.tau * force @ beta)),
        )
    return row


def precision_kernel(case, digits):
    """Differentiate the physical Taylor flow at fixed initial states."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(digits + 14):
        rho, tau = map(lambda v: mp.mpf(str(v)), (case.rho1, case.tau))
        start = tuple(mp.mpf(str(v)) for v in case.u0)
        rates = tuple(mp.mpf(str(v)) for v in case.alpha1)
        matched = taylor_flow(start, rho, rates, 1)
        h = mp.power(10, -digits // 3)

        def response(state, duration):
            matrix = mp.matrix(2, 2)
            for col in range(2):
                minus, plus = list(rates), list(rates)
                minus[col] -= h
                plus[col] += h
                x = taylor_flow(state, rho, minus, duration)
                y = taylor_flow(state, rho, plus, duration)
                for row in range(2):
                    matrix[row, col] = (mp.log(y[row] / (1 - y[row]))
                                        - mp.log(x[row] / (1 - x[row]))) / (2 * h)
            return matrix

        matrix = (1 + 1 / tau) * response(matched, tau) - response(start, 1 + tau)
        return dict(case=case._asdict(), digits=digits, h=mp.nstr(h, 5),
                    determinant=mp.nstr(mp.det(matrix), digits),
                    matrix=[[mp.nstr(matrix[i, j], digits) for j in range(2)] for i in range(2)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append")
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--random-count", type=int, default=60)
    p.add_argument("--horizon", type=float, default=20.0)
    p.add_argument("--finalists")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--tau", type=float)
    p.add_argument("--digits", type=int, help="check a selected case by physical Taylor differences")
    args = p.parse_args()
    if args.digits is not None and (args.digits < 35 or not (args.case or args.only)):
        p.error("select a case and at least 35 digits for the Taylor check")
    cases = (
        [AttackCase(**json.loads(x)) for x in args.case]
        if args.case
        else [LEVEL_RETURN, *iter_cases(20261128, args.random_count), *extra_cases(), *finalists(args.finalists)]
    )
    for case in cases:
        if args.only and case.name not in args.only:
            continue
        if args.tau is not None:
            case = case._replace(tau=args.tau)
        if args.digits is not None:
            emit(precision_kernel(case, args.digits))
            continue
        for s in (
            (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
            if args.replay
            else (SolverSettings(),)
        ):
            try:
                emit(kernel(case, s, horizon=args.horizon, verify=args.replay))
            except (NumericalError, FloatingPointError, np.linalg.LinAlgError) as exc:
                emit(dict(case=case._asdict(), method=s.method, error=str(exc)))


if __name__ == "__main__":
    main()
