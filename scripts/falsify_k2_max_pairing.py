"""Attack Antigravity's C6 coordinatewise max pairings after a two-scan match."""

import argparse
import json

import numpy as np
from scipy.optimize import differential_evolution

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_flow import (
    NumericalError,
    SolverSettings,
    branch_derivative,
    initial_velocity,
    logit,
    shoot_alpha,
    sigmoid_difference,
    sigmoid_prime,
    solve_constrained,
    solve_flow,
    solve_pair_tail,
)
from falsify_k2_search import BOUNDS, ScoutFailure, as_case, score
from falsify_k2_two_interval import LEVEL_RETURN
from falsify_k2_two_rho import emit, extra_cases, finalists


OLD_PAIR = AttackCase("ordered-beta", 0.27, 0.31, (-2.15, -2.783), (0.27, 0.695), 5.191)


def products(displacement, field):
    # Scale before multiplying, since genuine occupancies can lie below 1e-300.
    length = np.hypot(*displacement)
    size = np.hypot(*field)
    good = (length > 1e-290) & (size > 1e-290)
    a = np.divide(displacement, length, where=good, out=np.zeros_like(displacement))
    b = np.divide(field, size, where=good, out=np.zeros_like(field))
    angular = np.where(good, np.max(a*b, axis=0), np.inf)
    return np.max(displacement * field, axis=0), angular


def field_in_state(alpha, dr, state):
    return alpha * state * (1 - state) - dr * (state - state[::-1])


def scout_metrics(case):
    out = score(case).scores
    u = np.array([out["u3_0"], out["u3_1"]])
    h = np.array([out["branch0"], out["branch1"]])
    y = np.array([out["y0"], out["y1"]])
    delta = np.array([out["du0"], out["du1"]])
    da = np.array([out["alpha20"], out["alpha21"]]) - case.alpha1
    dr = case.rho2 - case.rho1
    H = field_in_state(h, 1.0, u)
    Du = field_in_state(da, dr, u)
    Dv = field_in_state(da, dr, u + delta)
    tests = {
        name: products(x, f) for name, x, f in (("inf", y, H), ("u", delta, Du), ("v", delta, Dv))
    }
    tests["either"] = tuple(map(max, zip(tests["u"], tests["v"])))
    return tests


def optimize(seed, generations, population):
    charts = {
        "general": BOUNDS,
        "mixed": [
            (-1.3, 1.5),
            (-2.5, 1.2),
            (1.0, 40.0),
            (-40.0, -0.5),
            (0.001, 0.95),
            (0.05, 0.999),
            (-1.3, 1.48),
        ],
    }
    for name, bounds in charts.items():
        for i, objective in enumerate(("inf", "either")):
            best = {}
            valid = 0

            def attack(x):
                nonlocal valid
                case = as_case(x, "c6-" + name + "-" + objective)
                if name == "mixed" and case.u0[0] >= case.u0[1]:
                    return 2.0
                try:
                    tests = scout_metrics(case)
                except (ScoutFailure, np.linalg.LinAlgError, OverflowError, FloatingPointError):
                    return 2.0
                valid += 1
                for key, (raw, angle) in tests.items():
                    if key not in best or angle < best[key]["angle"]:
                        best[key] = {"angle": angle, "margin": raw, "case": case._asdict()}
                return tests[objective][1]

            de = differential_evolution(
                attack,
                bounds,
                seed=seed + i + 2 * (name == "mixed"),
                popsize=population,
                maxiter=generations,
                polish=False,
                tol=0,
                atol=0,
            )
            emit(dict(chart=name, objective=objective, attempts=de.nfev, accepted=valid, best=best))


def zfield(rate, gap, z):
    # A two-node Laplacian and p(z), evaluated without subtracting two expits.
    u_gap = sigmoid_difference(z[0], z[1])
    return np.asarray(rate).reshape((2,) + (1,) * (z.ndim - 1)) * sigmoid_prime(z) - gap * np.stack(
        (u_gap, -u_gap)
    )


def diagnose(case, settings, dense=False, unreset=False, horizon=30.0, samples=160):
    r, s, a, z0 = case.rho1, case.rho2, np.array(case.alpha1), logit(case.u0)
    start = np.array(case.u0)
    if not (
        0.001 <= r < s <= 1000
        and 0.001 <= case.tau <= 1000
        and np.max(np.abs(a)) <= 50
        and np.all((start >= 1e-5) & (start <= 1 - 1e-5))
    ):
        raise ValueError("outside campaign parameter box")
    speed = np.hypot(*initial_velocity(r, a, z0))
    heterogeneity = abs(start[0] - start[1]) + abs(a[0] - a[1])
    if min(speed, heterogeneity) < 1e-8:
        raise NumericalError("initial degeneracy")
    timeline = np.array([case.tau])
    if dense:
        span = max(case.tau, horizon)
        timeline = np.unique(
            np.r_[
                np.geomspace(0.001, span, samples),
                np.linspace(0.001, min(3.0, span), samples // 3),
                case.tau,
            ]
        )
    first = solve_flow(r, a, z0, 1.0, settings, sensitivities=True)
    h = branch_derivative(first)
    report = dict(
        case=case._asdict(),
        method=settings.method,
        rtol=settings.rtol,
        atol=settings.atol,
        speed=speed,
        heterogeneity=heterogeneity,
        alpha_prime=h,
        beta=r * h - a,
        metrics={},
    )
    cond = solve_constrained(r, a, first.z, h, timeline[-1], settings, dense_output=True)
    z = cond.at(timeline)
    y = sigmoid_prime(z) * cond.sensitivity_at(timeline)[:, 0, :]
    H = zfield(h, 1.0, z)

    def record(name, x, fields):
        raw, angular = zip(*(products(x, field) for field in fields))
        raw = np.max(raw, axis=0)
        angular = np.max(angular, axis=0)
        if not np.any(np.isfinite(angular)):
            report["metrics"][name] = dict(error="all product directions unresolved")
            return
        i = int(np.argmin(angular))
        report["metrics"][name] = dict(
            tau=timeline[i],
            angle=angular[i],
            margin=raw[i],
            displacement=x[:, i],
            fields=[field[:, i] for field in fields],
            component_products=[(x * field)[:, i] for field in fields],
            strict_negative_samples=int(np.count_nonzero((angular < -1e-9) & (raw < 0))),
        )

    record("inf", y, [H])
    if unreset:
        traj = solve_flow(r, a, z0, 1 + case.tau, settings, sensitivities=True)
        independent_y = sigmoid_prime(traj.z) * (
            traj.sensitivity[:, 0] + traj.sensitivity[:, 1:] @ h
        )
        report["independent_inf_products"] = independent_y * zfield(h, 1.0, traj.z)
    try:
        shot = shoot_alpha(s, z0, first.z, a + (s - r) * h, settings)
    except NumericalError as exc:
        report["shoot_error"] = str(exc)
        return report
    pair = solve_pair_tail(r, a, s, shot.alpha, first.z, timeline[-1], settings, dense_output=True)
    z = pair.base_at(timeline)
    zv = z + pair.logit_difference_at(timeline)
    delta = pair.difference_at(timeline)
    Du = zfield(shot.alpha - a, s - r, z)
    Dv = zfield(shot.alpha - a, s - r, zv)
    report["alpha2"] = shot.alpha
    report["scan2_logit_defect"] = float(np.max(abs(shot.residual)))
    for name, fields in (("u", [Du]), ("v", [Dv]), ("either", [Du, Dv])):
        record(name, delta, fields)
    if unreset:
        other = solve_flow(s, shot.alpha, z0, 1 + case.tau, settings)
        physical = sigmoid_difference(other.z, traj.z)
        report["independent_finite_products"] = [
            physical * zfield(shot.alpha - a, s - r, zz) for zz in (traj.z, other.z)
        ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sweep", "replay", "optimize"))
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--case", action="append", help="AttackCase in JSON")
    parser.add_argument("--finalists")
    parser.add_argument("--random-count", type=int, default=60)
    parser.add_argument("--horizon", type=float, default=30.0)
    parser.add_argument(
        "--tau", type=float, help="override the selected case's elapsed scan spacing"
    )
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=5)
    args = parser.parse_args()
    if args.mode == "optimize":
        optimize(args.seed, args.generations, args.population)
        return
    cases = (
        [AttackCase(**json.loads(c)) for c in args.case]
        if args.case
        else [
            LEVEL_RETURN,
            OLD_PAIR,
            *extra_cases(),
            *iter_cases(20261128, args.random_count),
            *finalists(args.finalists),
        ]
    )
    if args.only:
        if missing := set(args.only) - {c.name for c in cases}:
            parser.error("unknown selectors " + str(sorted(missing)))
        cases = [c for c in cases if c.name in args.only]
    if args.tau is not None:
        cases = [c._replace(tau=args.tau) for c in cases]
    settings = [SolverSettings(1e-12, 1e-14, "auto")]
    if args.mode == "replay":
        settings = [SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau")]
    for case in cases:
        for setting in settings:
            try:
                emit(
                    diagnose(
                        case, setting, args.mode == "sweep", args.mode == "replay", args.horizon
                    )
                )
            except NumericalError as exc:
                emit(dict(case=case._asdict(), method=setting.method, error=str(exc)))


if __name__ == "__main__":
    main()
