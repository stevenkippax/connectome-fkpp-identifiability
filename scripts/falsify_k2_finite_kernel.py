"""Test the finite two-interval kernel on actual matched K2 trajectories.

All velocity propagators run forwards. U is the average propagation from
kappa to the pre-scan velocity window, P its endpoint, and C the corresponding
post-scan average from scan 2. With the notation of the Track A handoff,
B = U P^{-1}. Avoiding P^{-1} retains the contracting transverse mode.
"""

import argparse
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_flow import (
    NumericalError, SolverSettings, f_and_jacobian, logit, sigmoid_difference, sigmoid_prime, solve_flow,
)
from falsify_k2_two_interval import LEVEL_RETURN, shoot
from falsify_k2_two_rho import emit, extra_cases, finalists


EYE = np.eye(2)
ZERO = np.zeros((2, 2))
FINITE_TURN = AttackCase("finite-turn", .3, .375, (-1.08, 1.55), (.006, .000027), 7.25)


def integrate(rhs, matrices, duration, settings, stiffness):
    if duration == 0:
        return np.asarray(matrices)
    method = settings.method
    if method == "auto":
        method = "Radau" if stiffness * duration > 500 else "DOP853"
    ivp = solve_ivp(rhs, (0., duration), np.ravel(matrices), method=method,
                    rtol=settings.rtol, atol=settings.atol)
    if not ivp.success:
        raise NumericalError(ivp.message)
    return ivp.y[:, -1].reshape(-1, 2, 2)


def response(base, other, kappa, duration, r, nodes, weights, settings):
    """Mean response to a constant forcing in the time-rescaled secant ODE."""
    rules = {1: (nodes, weights)}
    def rhs(t, state):
        z = base.at(t)
        w = other.at(kappa * t)
        pieces = max(1, int(np.ceil(np.max(abs(w-z)) / 2)))
        if pieces not in rules:
            rules[pieces] = ((np.arange(pieces)[:, None] + nodes).ravel() / pieces,
                             np.tile(weights, pieces) / pieces)
        theta, weight = rules[pieces]
        cols = z[:, None] + (w - z)[:, None] * theta
        p = sigmoid_prime(cols)
        if np.min(p) < 1e-60:
            raise NumericalError("logit secant outside the stable chart")
        d = sigmoid_difference(cols[0], cols[1])
        off01 = weight @ (p[1] / p[0])
        off10 = weight @ (p[0] / p[1])
        jac = np.array([[weight @ (d*d / p[0]) + off01, -off01],
                        [-off10, weight @ (d*d / p[1]) + off10]])
        return (EYE / duration - r * jac @ state.reshape(2, 2)).ravel()

    return integrate(rhs, [ZERO], duration, settings, 2*r)[0]


def velocity_window(flow, low, width, s, settings):
    """Propagate to the window start and integrate its forward matrix average."""
    def generator(t):
        return -s * f_and_jacobian(flow.at(t))[1]

    def homogeneous(t, state):
        return (generator(t) @ state.reshape(2, 2)).ravel()

    begin = integrate(homogeneous, [EYE], low, settings, 2*s)[0]

    def averaged(t, state):
        P = state[:4].reshape(2, 2)
        return np.r_[(generator(low + t) @ P).ravel(), P.ravel() / width]

    return integrate(averaged, [begin, ZERO], width, settings, 2*s)


def run(case, settings, order):
    r, s, tau = case.rho1, case.rho2, case.tau
    k = r / s
    pre_u, shot, speed, heterogeneity = shoot(case, settings, True)
    if np.max(abs(shot.alpha)) > 50:
        raise NumericalError("fitted alpha outside the rate box")
    z0 = logit(case.u0)
    pre_v = solve_flow(s, shot.alpha, z0, 1., settings, dense_output=True)
    post_u = solve_flow(r, case.alpha1, pre_u.z, tau, settings, dense_output=True)
    post_v = solve_flow(s, shot.alpha, pre_u.z, tau, settings, dense_output=True)
    nodes, weights = leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    m1 = response(pre_u, pre_v, k, 1., r, nodes, weights, settings)
    m2 = response(post_u, post_v, k, tau, r, nodes, weights, settings)

    # The early window begins at kappa; start its propagator at identity there.
    class EarlyWindow:
        @staticmethod
        def at(t):
            return pre_v.at(k + t)

    P, U = velocity_window(EarlyWindow, 0., 1. - k, s, settings)
    _, C = velocity_window(post_v, k*tau, (1.-k)*tau, s, settings)
    if np.linalg.cond(U) > 1e11:
        raise NumericalError("ill-conditioned early average")
    fitted = np.linalg.solve(U, m1)
    finite = m2 - C @ P @ fitted
    speed_operator = P @ fitted
    jump = EYE - speed_operator
    delta = k * shot.alpha - np.asarray(case.alpha1)
    gap = post_v.z - post_u.z
    jump_actual = shot.alpha - np.asarray(case.alpha1) - (s-r)*f_and_jacobian(pre_u.z)[0]
    block = np.block([[U, m1], [C @ P, m2]])
    cp = C @ P
    adj_cp = np.array([[cp[1,1], -cp[0,1]], [-cp[1,0], cp[0,0]]])
    rows = U @ adj_cp @ m2 - np.linalg.det(cp)*m1
    norm2 = np.sum(rows*rows, axis=1)
    row_score = -rows[:,0]*rows[:,1] / np.maximum(1e-300, norm2)
    vel_u1 = np.asarray(case.alpha1) - r*f_and_jacobian(pre_u.z)[0]
    vel_v1 = shot.alpha - s*f_and_jacobian(pre_v.z)[0]
    vel_u3 = np.asarray(case.alpha1) - r*f_and_jacobian(post_u.z)[0]
    vel_v_short = shot.alpha - s*f_and_jacobian(post_v.at((1-k)*tau))[0]
    row = dict(case=case._asdict(), alpha2=shot.alpha, method=settings.method, quadrature_order=order,
               speed=speed, heterogeneity=heterogeneity, delta=delta, finite=finite, jump=jump,
               finite_det=np.linalg.det(finite), jump_det=np.linalg.det(jump),
               speed_operator_inf=float(np.linalg.norm(speed_operator,ord=np.inf)),
               finite_singular_values=np.linalg.svd(finite, compute_uv=False),
               jump_singular_values=np.linalg.svd(jump, compute_uv=False),
               forward_block_det=np.linalg.det(block), U_det=np.linalg.det(U),
               preconditioned_rows=rows, row_sign_margin=np.max(row_score),
               u_velocity_at_match=vel_u1, v_velocity_at_match=vel_v1, u_terminal_velocity=vel_u3,
               v_opposed_at_short_time=bool(np.prod(vel_v_short)<0),
               opposite_then_exit=bool(np.prod(delta)<0 and np.all(delta*vel_u1<0) and
                                       np.all(delta*vel_v1<0) and np.prod(vel_u3)>0),
               speed_margin=np.max(abs(delta))-(1-k)*np.max(abs(vel_v1)),
               scan2_logit_defect=np.max(abs(pre_v.z - pre_u.z)),
               scan3_logit_gap=gap, finite_identity_defect=np.max(abs(gap - tau*finite @ delta)),
               jump_identity_defect=np.max(abs(jump_actual - jump @ delta)))
    if np.linalg.cond(P) < 1e7:
        # Actual finite C3a determinant and all four substochastic extremal rows.
        B = np.linalg.solve(P.T, U.T).T
        row["c3a_raw_det"] = np.linalg.det(B - m1)
        row["c3a_corner_dets"] = [np.linalg.det(B - np.array([[1-i, i], [j, 1-j]]))
                                  for i, j in ((0,0), (1,0), (0,1), (1,1))]
    return row


def turning_witness(control, order):
    samples = {}
    def sample(tau):
        if tau not in samples:
            samples[tau] = run(FINITE_TURN._replace(tau=float(tau)), control, order)
        return samples[tau]

    for interval in ((1., 2.), (8., 10.)):
        left, right = interval
        root = brentq(lambda t: sample(t)["finite_det"], left, right, xtol=2e-11)
        data = sample(root)
        _, _, vh = np.linalg.svd(data["finite"])
        line = vh[-1]
        delta = data["delta"]
        data.update(bracket=interval, bracket_dets=[sample(left)["finite_det"], sample(right)["finite_det"]],
                    normalized_null_direction=line, delta_null_sine=float(
                        abs(line[0]*delta[1] - line[1]*delta[0]) / np.linalg.norm(delta)))
        emit(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--case", action="append")
    p.add_argument("--finalists")
    p.add_argument("--random-count", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--tau", type=float)
    p.add_argument("--order", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--double-flip", type=int, metavar="COUNT", help="fit pairs around both physical crossings")
    p.add_argument("--turning-witness", action="store_true", help="refine both determinant zeros of a matched pair")
    args = p.parse_args()
    if args.order < 2 or args.order > 96:
        p.error("choose a Gauss order from 2 to 96")
    cases = ([AttackCase(**json.loads(x)) for x in args.case] if args.case else
             [LEVEL_RETURN, *iter_cases(args.seed, args.random_count), *extra_cases(), *finalists(args.finalists)])
    if args.double_flip is not None:
        if args.case or args.double_flip < 1:
            p.error("use a positive --double-flip count without --case")
        from falsify_k2_kernel_corners import double_flip
        cases = double_flip(args.seed, args.double_flip)
    settings = ((SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
                if args.replay else (SolverSettings(),))
    if args.turning_witness:
        for i, control in enumerate(settings):
            turning_witness(control, args.order * (2 if i else 1))
        return
    for case in cases:
        if args.only and case.name not in args.only:
            continue
        if args.tau is not None:
            case = case._replace(tau=args.tau)
        for i, control in enumerate(settings):
            try:
                emit(run(case, control, args.order * (2 if i else 1)))
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                emit(dict(case=case._asdict(), method=control.method, error=str(exc)))


if __name__ == "__main__":
    main()
