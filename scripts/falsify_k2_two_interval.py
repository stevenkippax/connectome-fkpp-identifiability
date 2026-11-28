"""Attack the two-interval signed-work test on the Track B two-scan branch.

Q(t) = H(v(t))-H(u(t)), with grad H = F2-F1. On [1,t], S-B = Q(t).
The independent integrals B and S never use H. Times in brackets below are
elapsed times tau measured from scan 2. Output is JSONL on stdout.
"""

import argparse
import json
import math

import numpy as np
from scipy.optimize import brentq, differential_evolution

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_flow import (
    NumericalError,
    SolverSettings,
    branch_derivative,
    initial_velocity,
    logit,
    shoot_alpha,
    sigmoid,
    sigmoid_difference,
    sigmoid_prime,
    solve_flow,
    solve_pair_tail,
)
from falsify_k2_search import BOUNDS, ScoutFailure, as_case, score
from falsify_k2_two_rho import emit, extra_cases, finalists, interval_work


LEVEL_RETURN = AttackCase("level-return", 0.0025, 0.0077, (6.0, 0.32), (0.05, 0.18), 11.0)


def averaged_field(dr, da, lu0, p0, one_minus_twice_u, delta):
    """Exact straight-segment average of the quadratic polynomial D."""
    g = lu0 + (delta[0] - delta[1]) / 2
    average_p = p0 + delta * (one_minus_twice_u / 2 - delta / 3)
    return da * average_p - dr * np.stack((g, -g))


def level(z, delta, dr, da):
    da = np.asarray(da).reshape((2,) + (1,) * (np.ndim(z) - 1))
    gap = sigmoid_difference(z[0], z[1])
    average = averaged_field(dr, da, gap, sigmoid_prime(z), -np.tanh(z / 2), delta)
    return np.sum(delta * average, axis=0)


def scout_level(case):
    out = score(case).scores
    u = np.array([out["u3_0"], out["u3_1"]])
    delta = np.array([out["du0"], out["du1"]])
    da = np.array([out["alpha20"], out["alpha21"]]) - case.alpha1
    avg = averaged_field(case.rho2 - case.rho1, da, u[0] - u[1], u * (1 - u), 1 - 2 * u, delta)
    size = math.hypot(*delta) * math.hypot(*avg)
    if size < 1e-20 or math.hypot(*delta) < 1e-9:
        raise ScoutFailure("level or state separation below scout resolution")
    return float(delta @ avg), size


def optimize(seed, generations, population):
    ranges = [*BOUNDS[:6], (-2.0, 1.5)]
    for restart in range(4):
        best = {}
        valid = 0

        def objective(x):
            nonlocal valid
            case = as_case(x, f"level-de-{restart}")
            try:
                q, scale = scout_level(case)
            except (ScoutFailure, np.linalg.LinAlgError, FloatingPointError, OverflowError):
                return 10.0
            valid += 1
            angle = q / scale
            for key, val in (("Q", q), ("angle", angle)):
                if key not in best or val < best[key][0]:
                    best[key] = (val, case._asdict())
            return angle

        result = differential_evolution(
            objective,
            ranges,
            seed=seed + restart,
            popsize=population,
            maxiter=generations,
            polish=False,
            atol=0.0,
            tol=0.0,
        )
        emit({"restart": restart, "evaluated": result.nfev, "valid": valid, "best": best})


def shoot(case, settings, dense):
    r, s, a, start = case.rho1, case.rho2, np.asarray(case.alpha1), np.asarray(case.u0)
    if not (
        0.001 <= r < s <= 1000
        and 0.001 <= case.tau <= 1000
        and np.max(abs(a)) <= 50
        and np.all((start >= 1e-5) & (start <= 1 - 1e-5))
    ):
        raise ValueError("outside parameter box")
    z0 = logit(start)
    speed = math.hypot(*initial_velocity(r, a, z0))
    heterogeneity = abs(start[0] - start[1]) + abs(a[0] - a[1])
    if min(speed, heterogeneity) < 1e-8:
        raise NumericalError("excluded initial condition")
    first = solve_flow(r, a, z0, 1.0, settings, sensitivities=True, dense_output=dense)
    second = shoot_alpha(s, z0, first.z, a + (s - r) * branch_derivative(first), settings)
    return first, second, speed, heterogeneity


def paired_sample(pair, t):
    z = pair.base_at(t)
    return z, z + pair.logit_difference_at(t), pair.difference_at(t)


def interval_controls(case, settings, split=None):
    """Compare B and S without using their endpoint formula in the quadrature."""
    first, shot, speed, heterogeneity = shoot(case, settings, True)
    r, s, a, b = case.rho1, case.rho2, np.asarray(case.alpha1), shot.alpha
    other = solve_flow(s, b, logit(case.u0), 1.0, settings, dense_output=True)

    def pre(t):
        z, zv = first.at(t), other.at(t)
        return z, zv, sigmoid_difference(zv, z)

    def q(sample, t):
        z, _, delta = sample(t)
        return level(z, delta, s - r, b - a)

    def block(sample, left, right):
        data = interval_work(lambda t: sample(t + left), right - left, r, s, a, b)
        data["endpoints"] = [left, right]
        data["Q_change"] = q(sample, right) - q(sample, left)
        data["balance_error"] = data["B_minus_S"] + data["Q_change"]
        return data

    pre_defect = float(np.max(np.abs(other.z - first.z)))
    row = {
        "case": case._asdict(),
        "alpha2": b,
        "scan2_logit_mismatch": pre_defect,
        "speed": speed,
        "heterogeneity": heterogeneity,
    }
    if split is not None:
        left, right = split
        if not 0 < left < right < 1:
            raise ValueError("the pre-match level bracket must be inside (0,1)")
        tstar = brentq(lambda t: q(pre, t), left, right, xtol=5e-15, rtol=9e-16)
        z, zv, d = pre(tstar)
        row.update(
            level_time=tstar,
            bracket=split,
            Q_bracket=[q(pre, left), q(pre, right)],
            u_middle=sigmoid(z),
            v_middle=sigmoid(zv),
            delta_middle=d,
            state_gap=math.hypot(*d),
            normalized_tau=1 / tstar - 1,
            first=block(pre, 0.0, tstar),
            second=block(pre, tstar, 1.0),
        )
    else:
        pair = solve_pair_tail(r, a, s, b, first.z, case.tau, settings, dense_output=True)
        tail = lambda t: paired_sample(pair, t)
        q3 = q(tail, case.tau)
        z, zv, d = tail(case.tau)
        row.update(
            first=block(pre, 0.0, 1.0),
            second=block(tail, 0.0, case.tau),
            Q3=q3,
            u3=sigmoid(z),
            v3=sigmoid(zv),
            delta=d,
            state_gap=math.hypot(*d),
        )
    return row


def inspect_case(case, settings, horizon, bracket=None, verify=False):
    first, shot, speed, heterogeneity = shoot(case, settings, verify)
    r, s, a, b = case.rho1, case.rho2, np.asarray(case.alpha1), shot.alpha
    if bracket is not None:
        if not 0.001 <= bracket[0] < bracket[1] <= 1000.0:
            raise ValueError("tau bracket must lie in [.001,1000]")
        span = bracket[1]
    else:
        span = max(case.tau, horizon)
    pair = solve_pair_tail(r, a, s, b, first.z, span, settings, dense_output=True)

    def q(t):
        return level(pair.base_at(t), pair.difference_at(t), s - r, b - a)

    timeline = np.unique(
        np.concatenate(
            (
                np.geomspace(0.001, span, 101),
                np.linspace(0.001, min(span, 3.0), 29),
                [case.tau] if case.tau <= span else [],
            )
        )
    )
    values = q(timeline)
    # A resolved signed reversal, not an unbracketed sampled zero, nominates a root.
    qualifying = np.flatnonzero(np.abs(values) > 1e-16)
    changes = [
        (float(timeline[i]), float(timeline[j]))
        for i, j in zip(qualifying, qualifying[1:])
        if np.sign(values[i]) != np.sign(values[j])
    ]
    low_idx = int(np.argmin(values))
    result = {
        "case": case._asdict(),
        "alpha2": b,
        "speed": speed,
        "heterogeneity": heterogeneity,
        "scan2_logit_mismatch": float(np.max(np.abs(shot.residual))),
        "examined_tau_max": span,
        "minimum_Q": float(values[low_idx]),
        "minimum_tau": float(timeline[low_idx]),
        "maximum_Q": float(np.max(values)),
        "sign_brackets": changes,
    }
    if bracket is None and not changes:
        return result
    use = bracket if bracket is not None else changes[0]
    qleft, qright = map(float, q(np.array(use)))
    if not ((qleft < 0 < qright) or (qright < 0 < qleft)):
        raise NumericalError("the supplied endpoints do not bracket a strict sign change")
    tau = brentq(q, *use, xtol=5e-15, rtol=9e-16)
    z3, zv3, delta = paired_sample(pair, tau)
    dlog = pair.logit_difference_at(tau)

    def h_velocity(z, rho, alpha):
        difference = initial_velocity(s - r, b - a, z)
        return difference @ initial_velocity(rho, alpha, z)

    slope = h_velocity(zv3, s, b) - h_velocity(z3, r, a)
    result.update(
        level_slope=slope,
        bracket=use,
        sign_margins=[qleft, qright],
        root_tau=tau,
        t3=1 + tau,
        Q_at_root=q(tau),
        u3=sigmoid(z3),
        v3=sigmoid(zv3),
        delta=delta,
        logit_delta=dlog,
        state_gap=math.hypot(*delta),
        R3=math.hypot(*delta) / (max(speed, 1e-6) * min(tau, 1.0) * (s - r)),
    )
    if verify:
        z0 = logit(case.u0)
        other = solve_flow(s, b, z0, 1.0, settings, dense_output=True)

        def pre(t):
            zu, zv = first.at(t), other.at(t)
            return zu, zv, sigmoid_difference(zv, zu)

        result["interval_01"] = interval_work(pre, 1.0, r, s, a, b)
        result["interval_12"] = interval_work(lambda t: paired_sample(pair, t), tau, r, s, a, b)

        def unreset(t):
            zu = solve_flow(r, a, z0, 1 + t, settings).z
            zv = solve_flow(s, b, z0, 1 + t, settings).z
            displacement = sigmoid_difference(zv, zu)
            return float(level(zu, displacement, s - r, b - a)), displacement

        independent_tau = brentq(lambda t: unreset(t)[0], *use, xtol=2e-13)
        result["unreset_root_tau"] = independent_tau
        result["unreset_delta_at_paired_tau"] = unreset(tau)[1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sweep", "replay", "optimize", "measure", "split"))
    parser.add_argument("--case", action="append", help="JSON AttackCase")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--finalists", help="finalists from original two-rho DE")
    parser.add_argument(
        "--horizon", type=float, default=30.0, help="minimum elapsed time covered per sweep"
    )
    parser.add_argument("--random-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=5)
    parser.add_argument("--bracket", type=float, nargs=2)
    parser.add_argument("--method", choices=("auto", "DOP853", "Radau"), default="auto")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--atol", type=float, default=1e-14)
    args = parser.parse_args()
    if args.mode == "optimize":
        optimize(args.seed, args.generations, args.population)
        return
    if not (0 < args.rtol <= 1e-12 and 0 < args.atol <= 1e-14 and 0.001 <= args.horizon <= 1000):
        parser.error("tolerances or horizon outside search range")
    settings = SolverSettings(args.rtol, args.atol, args.method)
    cases = (
        [AttackCase(**json.loads(c)) for c in args.case]
        if args.case
        else [
            LEVEL_RETURN,
            *iter_cases(20261128, args.random_count),
            *extra_cases(),
            *finalists(args.finalists),
        ]
    )
    if args.only:
        unknown = set(args.only) - {case.name for case in cases}
        if unknown:
            parser.error("unknown selectors: " + ", ".join(sorted(unknown)))
        cases = [c for c in cases if c.name in args.only]
    for case in cases:
        try:
            if args.mode == "split":
                if args.bracket is None:
                    parser.error("split needs a --bracket inside (0,1)")
                emit(interval_controls(case, settings, args.bracket))
            elif args.mode == "measure":
                emit(interval_controls(case, settings))
            else:
                emit(
                    inspect_case(case, settings, args.horizon, args.bracket, args.mode == "replay")
                )
        except NumericalError as exc:
            emit({"case": case._asdict(), "error": str(exc)})


if __name__ == "__main__":
    main()
