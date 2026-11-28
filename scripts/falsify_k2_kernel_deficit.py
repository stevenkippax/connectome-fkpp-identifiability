"""Replay the finite K2 kernel with a separately integrated row deficit.

Actual trajectories use physical mean and half-difference for well-resolved
near-uniform contrast. The row deficits come from exact generator row sums,
even when the rounded matrix diagonal loses those sums.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.special import expit

from falsify_k2_cases import AttackCase
from falsify_k2_finite_kernel import run as ordinary_run
from falsify_k2_flow import NumericalError, SolverSettings, sigmoid_prime
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit

EYE = np.eye(2)
NEAR = AttackCase("near-exclusion-uniform", .31, .311, (.6, .6), (.5, .500000012), .001)
REFERENCE = AttackCase("asymmetric", .31, 1.07, (2.2, -.7), (.64, .19), .65)


@dataclass(frozen=True)
class Matrices:
    entries: np.ndarray
    deficit: np.ndarray


def mean_contrast(values):
    return (values[0]+values[1])/2, (values[0]-values[1])/2


def _logit_coordinates(state):
    mean, half_gap = state
    if not 0. < mean < 1.:
        raise NumericalError("trajectory left the physical chart")
    p, q = half_gap/mean, half_gap/(1-mean)
    if max(abs(p), abs(q)) >= 1.:
        raise NumericalError("trajectory left the physical chart")
    mid = np.log(mean)-np.log1p(-mean) + (np.log1p(-p*p)-np.log1p(-q*q))/2
    contrast = np.arctanh(p)+np.arctanh(q)
    return np.array([mid, contrast])


def trajectory(rho, rates, initial, duration, settings):
    A, b = rates
    state_scale = min(1., max(1e-90, abs(initial[1]), abs(b)))

    def rhs(_t, state):
        m, d = state
        p = m*(1-m)-d*d
        c = (1-2*m)*d
        return [A*p+b*c, -2*rho*d+b*p+A*c]

    sol = solve_ivp(rhs, (0., duration), initial, dense_output=True, method=settings.method,
                    rtol=settings.rtol, atol=settings.atol*np.array([1., state_scale]))
    if not sol.success:
        raise NumericalError(sol.message)
    return sol.sol


def generator(logit_mean, logit_contrast, weight=None):
    """Return Df and Df*1, preserving the latter via the exact row sums."""
    c = abs(logit_contrast)
    abs_gap = -np.expm1(-2*c) * expit(logit_mean+c) * expit(-logit_mean+c)
    p0 = sigmoid_prime(logit_mean+logit_contrast)
    p1 = sigmoid_prime(logit_mean-logit_contrast)
    if min(np.min(p0), np.min(p1)) < 1e-60:
        raise NumericalError("logit secant outside the stable chart")
    rows0, rows1 = abs_gap**2/p0, abs_gap**2/p1
    ratio, reciprocal = p1/p0, p0/p1
    if weight is not None:
        rows0, rows1, ratio, reciprocal = (weight @ q for q in (rows0, rows1, ratio, reciprocal))
    return np.array([[ratio+rows0, -ratio], [-reciprocal, reciprocal+rows1]]), np.array([rows0, rows1])


def _integrate(rhs, initial, duration, limit, settings, copies=1):
    if duration == 0.:
        return np.asarray(initial)
    atol = np.tile(settings.atol*np.r_[np.ones(4), np.full(2, min(1., max(1e-280, limit)))], copies)
    sol = solve_ivp(rhs, (0., duration), initial, method=settings.method,
                    rtol=settings.rtol, atol=atol)
    if not sol.success:
        raise NumericalError(sol.message)
    return sol.y[:, -1]


def _decode(values):
    return Matrices(values[:4].reshape(2, 2), values[4:6])


def response(base, other, kappa, duration, r, nodes, weights, settings):
    """Response M(t) and deficit (t/h)1−M(t)1 from the rescaled secant."""
    rules = {1: (nodes, weights)}

    def secant(t):
        z, w = _logit_coordinates(base(t)), _logit_coordinates(other(kappa*t))
        dm, dc = w-z
        pieces = max(1, int(np.ceil(max(abs(dm+dc), abs(dm-dc))/2)))
        if pieces not in rules:
            rules[pieces] = ((np.arange(pieces)[:, None]+nodes).ravel()/pieces,
                             np.tile(weights, pieces)/pieces)
        theta, weight = rules[pieces]
        return generator(z[0]+theta*dm, z[1]+theta*dc, weight)

    def rhs(t, state):
        jac, row_sum = secant(t)
        m = _decode(state)
        d_entries = EYE/duration-r*jac @ m.entries
        d_deficit = -r*jac @ m.deficit + (r*t/duration)*row_sum
        return np.r_[d_entries.ravel(), d_deficit]

    scale = min(1., r*duration)*max(np.max(secant(t)[1]) for t in (0., duration/2, duration))
    return _decode(_integrate(rhs, np.zeros(6), duration, scale, settings))


def velocity_window(flow, low, width, s, settings):
    """Return the propagator endpoint and its average over [low, low+width]."""
    def instantaneous(t):
        return generator(*_logit_coordinates(flow(t)))

    def h(t, state):
        jac, row_sum = instantaneous(t)
        p = _decode(state)
        return np.r_[(-s*jac @ p.entries).ravel(), s*(row_sum-jac @ p.deficit)]

    scale = min(1., s*(low+width))*max(np.max(instantaneous(t)[1]) for t in (0., low, low+width))
    before = _integrate(h, np.r_[EYE.ravel(), 0., 0.], low, scale, settings)

    def averaged(t, state):
        p = state[:6]
        return np.r_[h(low+t, p), p/width]

    final = _integrate(averaged, np.r_[before, np.zeros(6)], width, scale, settings, copies=2)
    return _decode(final[:6]), _decode(final[6:])


def det_with_sum(first_column, rows):
    return float(first_column[0]*rows[1]-first_column[1]*rows[0])


def replay(case, initial, alpha1, alpha2, matched, settings, order):
    rho, s, tau = case.rho1, case.rho2, case.tau
    kappa = rho/s
    pre_u = trajectory(rho, alpha1, initial, 1., settings)
    pre_v = trajectory(s, alpha2, initial, 1., settings)
    scan2 = pre_u(1.) if matched is None else matched
    post_u = trajectory(rho, alpha1, scan2, tau, settings)
    post_v = trajectory(s, alpha2, scan2, tau, settings)

    nodes, weights = leggauss(order)
    nodes, weights = (nodes+1)/2, weights/2
    m1 = response(pre_u, pre_v, kappa, 1., rho, nodes, weights, settings)
    m2 = response(post_u, post_v, kappa, tau, rho, nodes, weights, settings)
    P, U = velocity_window(lambda t: pre_v(kappa+t), 0., 1-kappa, s, settings)
    _, C = velocity_window(post_v, kappa*tau, (1-kappa)*tau, s, settings)

    fitted = np.linalg.solve(U.entries, m1.entries)
    jump = EYE-P.entries @ fitted
    finite = m2.entries-C.entries @ P.entries @ fitted
    jump_sum = P.deficit-P.entries @ np.linalg.solve(U.entries, U.deficit-m1.deficit)
    finite_sum = C.deficit-m2.deficit+C.entries @ jump_sum
    B = np.linalg.solve(P.entries.T, U.entries.T).T
    row_shift = B @ P.deficit-U.deficit
    l_sum = m1.deficit+row_shift
    c3a = B-m1.entries
    corner_columns = [np.array([1-i, j]) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))]
    det_finite = det_with_sum(finite[:, 0], finite_sum)
    det_jump = det_with_sum(jump[:, 0], jump_sum)
    det_c3a = det_with_sum(c3a[:, 0], l_sum)
    early_defect = _logit_coordinates(pre_v(1.))-_logit_coordinates(pre_u(1.))
    return {
        "case": case._asdict(), "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
        "quadrature_order": order, "scan2_logit_mean_contrast_defect": early_defect,
        "finite_det": det_finite, "jump_det": det_jump, "c3a_raw_det": det_c3a,
        "c3a_corner_dets": [det_with_sum(B[:, 0]-corner, row_shift) for corner in corner_columns],
        "forward_block_det": float(np.linalg.det(U.entries)*det_finite),
        "row_sums": {"L": l_sum, "jump": jump_sum, "finite": finite_sum, "corners": row_shift},
        "deficits": {"M1": m1.deficit, "M2": m2.deficit, "P": P.deficit,
                     "U": U.deficit, "C": C.deficit},
    }


def exact_decimal_shot(case, dps=50):
    """Fit the exact-decimal state problem independently in physical coordinates."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(dps+14):
        number = lambda value: mp.mpf(str(value))
        r, s, tau = map(number, (case.rho1, case.rho2, case.tau))
        start = tuple(map(number, case.u0))
        alpha1 = tuple(map(number, case.alpha1))
        target = taylor_flow(start, r, alpha1, 1)

        def end(a):
            return mp.matrix(taylor_flow(start, s, tuple(a), 1))

        guess = mp.matrix(alpha1)
        end0 = end(guess)
        target = mp.matrix(target)
        h = mp.mpf("1e-10")
        jac = mp.matrix(2, 2)
        for j in range(2):
            perturbed = guess.copy()
            perturbed[j] += h
            column = (end(perturbed)-end0)/h
            for i in range(2):
                jac[i, j] = column[i]
        for _ in range(10):
            defect = end(guess)-target
            if max(map(abs, defect)) < mp.power(10, -dps):
                break
            guess -= mp.lu_solve(jac, defect)
        else:
            raise NumericalError("physical Taylor shooting did not converge")
        final_u = taylor_flow(start, r, alpha1, 1+tau)
        final_v = taylor_flow(start, s, tuple(guess), 1+tau)
        logit_gap = lambda x, d: mp.log1p(d/x)-mp.log1p(-d/(1-x))
        raw_logit_defect = [logit_gap(x, d) for x, d in zip(target, defect)]
        raw_logit_gap = [logit_gap(x, y-x) for x, y in zip(final_u, final_v)]
        info = {"kind": "physical Taylor shot", "case": case._asdict(), "dps": dps,
                "alpha2": [mp.nstr(x, dps) for x in guess],
                "scan2_state_defect": [mp.nstr(x, dps) for x in defect],
                "scan2_logit_defect": [mp.nstr(x, dps) for x in raw_logit_defect],
                "unreset_scan3_logit_gap": [mp.nstr(x, dps) for x in raw_logit_gap]}
        inputs = [tuple(map(float, mean_contrast(values))) for values in (start, alpha1, guess, target)]
        return info, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("reference", "near"))
    args = parser.parse_args()
    dop = SolverSettings(1e-12, 1e-14, "DOP853")
    if args.only != "near":
        _, shot, *_ = shoot(REFERENCE, dop, False)
        reference = replay(REFERENCE, mean_contrast(REFERENCE.u0), mean_contrast(REFERENCE.alpha1),
                           mean_contrast(shot.alpha), None, dop, 8)
        raw = ordinary_run(REFERENCE, dop, 8)
        keys = ("finite_det", "jump_det", "c3a_raw_det", "c3a_corner_dets", "forward_block_det")
        reference["ordinary_comparison"] = {key: raw[key] for key in keys}
        emit(reference)
    if args.only != "reference":
        info, inputs = exact_decimal_shot(NEAR)
        emit(info)
        for settings, order in (
            (dop, 12), (SolverSettings(1e-13, 1e-15, "Radau"), 20),
            (SolverSettings(3e-14, 3e-16, "DOP853"), 32),
        ):
            emit(replay(NEAR, *inputs, settings, order))


if __name__ == "__main__":
    main()
