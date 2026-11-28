"""Follow post-scan logit-contrast crossings in time and measure the common gap."""

import argparse
import json
import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_flow import NumericalError, SolverSettings, f, logit, sigmoid, solve_flow, solve_pair_tail
from falsify_k2_two_interval import LEVEL_RETURN, shoot
from falsify_k2_two_rho import emit, extra_cases, finalists


def trace(case, settings, horizon, bracket=None, match="contrast"):
    first, shot, speed, hetero = shoot(case, settings, False)
    z0 = logit(case.u0)
    initial_vel = np.asarray(case.alpha1) - case.rho1 * f(z0)
    mean_velocity = float(np.mean(initial_vel))
    upper = max(case.tau, horizon) if bracket is None else bracket[1]
    pair = solve_pair_tail(
        case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, upper, settings, dense_output=True
    )

    def level(t):
        if match == "contrast":
            return pair.contrast_difference_at(t)
        return np.mean(pair.logit_difference_at(t), axis=0)

    if bracket is None:
        times = np.unique(
            np.r_[
                np.geomspace(0.001, upper, 178), np.linspace(0.001, min(5.0, upper), 45), case.tau
            ]
        )
        values = level(times)
        ids = np.flatnonzero(np.abs(values) > 2e-13)
        brackets = [
            (times[i], times[j])
            for i, j in zip(ids, ids[1:])
            if np.signbit(values[i]) != np.signbit(values[j])
        ]
    else:
        brackets = [bracket]
    events = []
    for left, right in brackets:
        c0, c1 = level(left), level(right)
        if not (min(c0, c1) < 0 < max(c0, c1)):
            raise NumericalError("no sign reversal inside the supplied bracket")
        tau = brentq(level, left, right, xtol=2e-14)
        d = pair.logit_difference_at(tau)
        row = dict(
            tau=tau,
            bracket=[left, right],
            level=match,
            bracket_levels=[c0, c1],
            logit_mean_gap=np.mean(d),
            contrast_gap=pair.contrast_difference_at(tau),
            product=(
                mean_velocity * np.mean(d)
                if match == "contrast"
                else (initial_vel[0] - initial_vel[1]) * pair.contrast_difference_at(tau) / 4
            ),
            occupancy_gap=pair.difference_at(tau),
        )
        if bracket is not None:
            u = solve_flow(case.rho1, case.alpha1, z0, 1 + right, settings, dense_output=True)
            v = solve_flow(case.rho2, shot.alpha, z0, 1 + right, settings, dense_output=True)

            def direct(t):
                shift = v.at(1 + t) - u.at(1 + t)
                return shift[0] - shift[1] if match == "contrast" else np.mean(shift)

            if min(direct(left), direct(right)) < 0 < max(direct(left), direct(right)):
                root = brentq(direct, left, right, xtol=2e-13)
                row.update(unreset_tau=root, unreset_logit_gap=v.at(1 + root) - u.at(1 + root))
            else:
                row["unreset_error"] = "direct endpoints did not preserve the bracket"
        events.append(row)
    return dict(
        case=case._asdict(),
        method=settings.method,
        alpha2=shot.alpha,
        speed=speed,
        heterogeneity=hetero,
        initial_logit_velocity=initial_vel,
        mean_velocity=mean_velocity,
        scan2_logit_defect=float(np.max(abs(shot.residual))),
        events=events,
    )


def mean_stress(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        r, gap = 10**rng.uniform(-2.8, 1.0), 10**rng.uniform(-3., .45)
        start = sigmoid(rng.uniform(-9.0, 6.0, 2))
        if i % 4 == 0:
            # Force nontrivial contrast drift near an initially common logit velocity.
            stat = r*f(logit(start))
            eta = rng.choice([-1,1])*10**rng.uniform(-2.4, .4)
            alpha = stat + rng.uniform(-7,7) + np.array([eta, -eta])
        elif i % 4 == 1:
            alpha = np.array([rng.uniform(2,30), rng.uniform(-16,2)])
            start = np.sort(start)
        elif i % 4 == 2:
            start = sigmoid(rng.uniform(-10., -2., 2))
            alpha = rng.uniform(-2., 20., 2)
        else:
            start = rng.uniform(.04, .96, 2)
            alpha = rng.uniform(-5., 7., 2)
        if np.max(abs(alpha)) <= 50:
            yield AttackCase(f"mean-stress-{seed}-{i}", r, r+gap, tuple(alpha), tuple(start), 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--case", action="append")
    parser.add_argument("--finalists")
    parser.add_argument("--random-count", type=int, default=60)
    parser.add_argument("--horizon", type=float, default=40.0)
    parser.add_argument("--bracket", nargs=2, type=float)
    parser.add_argument("--match", choices=("contrast", "mean"), default="contrast")
    parser.add_argument("--mean-stress", type=int, metavar="COUNT")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if (
        not 0.001 <= args.horizon <= 1000
        or args.bracket
        and not 0.001 <= args.bracket[0] < args.bracket[1] <= 1000
    ):
        parser.error("elapsed times must belong to [.001,1000]")
    cases = (
        [AttackCase(**json.loads(x)) for x in args.case]
        if args.case
        else [
            LEVEL_RETURN,
            *iter_cases(20261128, args.random_count),
            *extra_cases(),
            *finalists(args.finalists),
        ]
    )
    if args.only:
        cases = [c for c in cases if c.name in args.only]
    if args.mean_stress is not None:
        if args.case or args.only or args.bracket or args.mean_stress < 1:
            parser.error("select --mean-stress independently with a positive count")
        cases = mean_stress(args.seed, args.mean_stress)
        args.match = "mean"
    for c in cases:
        for s in (
            (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
            if args.bracket
            else (SolverSettings(),)
        ):
            try:
                emit(trace(c, s, args.horizon, args.bracket, args.match))
            except NumericalError as exc:
                emit(dict(case=c._asdict(), method=s.method, error=str(exc)))


if __name__ == "__main__":
    main()
