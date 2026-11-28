"""Search actual FKPP paths for negative two-interval determinants and their four substochastic corners."""

import argparse
import json

import numpy as np
from scipy.integrate import solve_ivp

from falsify_k2_cases import AttackCase
from falsify_k2_flow import SolverSettings, f_and_jacobian, initial_velocity, logit, solve_flow
from falsify_k2_search import ScoutFailure, evolve, solve_to_match
from falsify_k2_two_rho import emit


CORNERS = np.array([[[1-i, i], [j, 1-j]] for i, j in ((0,0), (1,0), (0,1), (1,1))])


def logit_replay(case, control):
    """Integrate each corner's forced response directly in logit coordinates."""
    r, a, tau = case.rho1, np.array(case.alpha1), case.tau
    first = solve_flow(r, a, logit(case.u0), 1., control, sensitivities=True)
    early = first.sensitivity[:, 1:]
    def rhs(t, state):
        f, jac = f_and_jacobian(state[:2])
        matrices = state[2:].reshape(-1, 2, 2)
        return np.r_[a-r*f, (np.eye(2)/tau - r*jac @ matrices).ravel()]
    initial = np.r_[first.z, -np.concatenate(([early], CORNERS)).ravel()]
    sol = solve_ivp(rhs, (0., tau), initial, method=control.method, rtol=control.rtol, atol=control.atol)
    if not sol.success:
        raise ArithmeticError(sol.message)
    matrices = sol.y[2:, -1].reshape(-1, 2, 2)
    return dict(case=case._asdict(), method=control.method, dets=np.linalg.det(matrices),
                logit_end=sol.y[:2, -1], singulars=np.linalg.svd(matrices, compute_uv=False))


def diagnostics(case):
    rho, alpha, start, tau = case.rho1, np.array(case.alpha1), np.array(case.u0), case.tau
    a, b = alpha
    if (np.linalg.norm(initial_velocity(rho, alpha, logit(start))) < 1e-8
            or abs(start[0]-start[1]) + abs(a-b) < 1e-8):
        raise ScoutFailure("excluded initial condition")
    middle, _, early = solve_to_match(rho, alpha, start)
    p, q = middle*(1-middle)
    if min(p, q) < 1e-9:
        raise ScoutFailure("scan 2 on accuracy wall")

    def rhs(t, e):
        x, y, k00, k10, k01, k11, p00, p10, p01, p11 = e
        px, py, d = x*(1-x), y*(1-y), rho*(x-y)
        j, l = a*(1-2*x)-rho, b*(1-2*y)-rho
        return (a*px-d, b*py+d,
                j*k00+rho*k10+px, rho*k00+l*k10, j*k01+rho*k11, rho*k01+l*k11+py,
                j*p00+rho*p10, rho*p00+l*p10, j*p01+rho*p11, rho*p01+l*p11)

    end = evolve(rhs, (*middle, 0., 0., 0., 0., p, 0., 0., q), tau)
    terminal = end[:2]
    if np.min(terminal*(1-terminal)) < 1e-9:
        raise ScoutFailure("scan 3 on accuracy wall")
    force = end[2:6].reshape(2,2).T / tau
    propagator = end[6:].reshape(2,2).T
    matrices = force - propagator @ np.concatenate(([early / np.array([[p], [q]])], CORNERS))
    matrices /= (terminal*(1-terminal))[:, None]
    dets = np.linalg.det(matrices)
    singulars = np.linalg.svd(matrices, compute_uv=False)
    ratios = np.sign(dets)*singulars[:, 1] / np.maximum(singulars[:, 0], 1e-200)
    return dict(case=case._asdict(), middle=middle, terminal=terminal,
                dets=dets, ratios=ratios, singulars=singulars, matrices=matrices)


def cases(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        rho = 10**rng.uniform(-2.5, 1.35)
        tau = 10**rng.uniform(-2.5, 1.05)
        x, y = rng.uniform(-10.8, 5.5, 2)
        a, b = rng.uniform(-15, 20, 2)
        if i % 3 == 0:
            x, y = sorted((x, y), reverse=True)
            a, b = sorted((a, b))
        if i % 3 == 1:
            a, b = -rng.uniform(0., 8.), rng.uniform(2., 42.)
            y = rng.uniform(-11., -5.)
        start = tuple(1/(1+np.exp(-np.array([x, y]))))
        yield AttackCase(f"scout-{seed}-{i}", rho, min(rho + .1, 1000.), (a,b), start, tau)


def double_flip(seed, count):
    """Locate both transverse crossings, then place known scan times around them."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        rho = 10**rng.uniform(-1., np.log10(5))
        fast = rng.uniform(5., 40.)
        alpha = np.array([-fast, fast+rng.uniform(.15, 10.)])
        x = 10**rng.uniform(-2.45, -.45)
        start = np.array([x, 10**rng.uniform(-4.95, np.log10(x)-1)])
        def rhs(t, state):
            return alpha*state*(1-state) + rho*(state[::-1]-state)
        def rank(t, state):
            return state[0]-state[1]
        def half_sum(t, state):
            return state.sum()-1
        half_sum.terminal = True
        half_sum.direction = 1
        sol = solve_ivp(rhs, (0., 8.), start, method="DOP853", rtol=1e-12, atol=1e-14,
                        events=(rank,half_sum))
        if not sol.success or any(len(events) < 1 for events in sol.t_events):
            continue
        diagonal, anti = (events[0] for events in sol.t_events)
        if not 0 < diagonal < anti:
            continue
        # Include the raw unit scan when both events straddle it. Otherwise
        # time-scale the ODE so that the first crossing is close to scan 2.
        scale = 1. if i % 2 == 0 and diagonal < 1 < anti else diagonal*rng.uniform(.8, 1.2)
        tau = anti*rng.uniform(1.001, 1.18)/scale - 1.
        r = rho * scale
        rates = alpha * scale
        if (not .001 <= tau <= 1000 or r < .001 or max(abs(rates)) > 50):
            continue
        yield AttackCase(f"two-rank-events-{seed}-{i}", r, r*1.25, tuple(rates), tuple(start), tau)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--count", type=int, default=1500)
    parser.add_argument("--case", action="append")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--double-flip", action="store_true")
    args = parser.parse_args()
    if args.case:
        for raw in args.case:
            case = AttackCase(**json.loads(raw))
            if args.replay:
                for ctrl in (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau")):
                    emit(logit_replay(case, ctrl))
            else:
                emit(diagnostics(case))
        return
    accepted = generated = 0
    by_sign = np.zeros(5, dtype=int)
    best = [None]*5
    spectral_best = None
    spectral_negative = 0
    generator = double_flip if args.double_flip else cases
    for case in generator(args.seed, args.count):
        generated += 1
        try:
            row = diagnostics(case)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        accepted += 1
        eig = float(np.linalg.eigvals(row["matrices"][0]).real.min())
        ratio = eig / max(row["singulars"][0,0], 1e-200)
        spectral_negative += eig < -1e-8 and ratio < -1e-7
        if row["singulars"][0,-1] > 1e-8 and (spectral_best is None or ratio < spectral_best["ratio"]):
            spectral_best = dict(ratio=ratio, real_part=eig, case=row["case"])
        for j, (ratio, singular) in enumerate(zip(row["ratios"], row["singulars"])):
            if singular[-1] <= 1e-8 or not np.isfinite(ratio):
                continue
            by_sign[j] += ratio < 0
            if best[j] is None or ratio < best[j][0]:
                best[j] = (ratio, row)
    emit(dict(seed=args.seed, attempted=args.count, generated=generated, accepted=accepted, negative_counts=by_sign,
              spectral_negative=spectral_negative, spectral_minimum=spectral_best,
              most_negative=[dict(index=i, **value[1]) for i,value in enumerate(best) if value is not None]))


if __name__ == "__main__":
    main()
