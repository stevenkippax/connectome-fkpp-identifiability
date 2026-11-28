"""Track two geometric crossings before normalizing the two clocks at the first one."""

import argparse
from dataclasses import dataclass
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

from falsify_k2_async_intersections import _cross
from falsify_k2_flow import NumericalError, logit, sigmoid
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_rho import native
from falsify_k2_work_slope import SETTINGS


RATES = (.17547888270240236, .610846949612748)
BASE = (-.8200660799064746, .22245347319900513)
OTHER = (-1.740476492567676, 1.7056372676985352)
START = (.4118196202660086, .8596866209374964)
CROSSINGS = ((1., 1.), (1.6283073304500615, 2.247653280131657))
FAILURES = (ValueError, ArithmeticError, NumericalError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Intrinsic:
    rho: tuple
    alpha: tuple
    u0: tuple


SEED = Intrinsic(RATES, (BASE, OTHER), START)
# Store the original Radau scan-2 shots at full precision. Only the seed is fitted.
FAMILIES = {
    "c7b": (SEED, CROSSINGS),
    "upward-pocket": (
        Intrinsic((UPWARD_POCKET.rho1, UPWARD_POCKET.rho2),
                  (UPWARD_POCKET.alpha1, (-1.9671955262176781, 5.2358362775516225)), UPWARD_POCKET.u0),
        ((1., 1.), (2.61195647784, 3.66604968934)),
    ),
    "near-equal-pocket": (
        Intrinsic((.1312650517428685, .1785491357164557),
                  ((-4.676307636654071, 2.1290599034980984), (-6.999521190536899, 2.177131572350001)),
                  (.0012727163835445131, .011617056788524831)),
        ((1., 1.), (1.43900507117203, 1.4400422291097111)),
    ),
    "mixed035": (
        Intrinsic((.035, .13), ((.65, -.9), (.5581328999186598, -.8131953810390645)), (.28, .69)),
        ((1., 1.), (3.17842628821, 5.08906619645)),
    ),
    "mixed020": (
        Intrinsic((.02, .06), ((.6, -.4), (.5213765310916465, -.318719266105059)), (.24, .76)),
        ((1., 1.), (6.01803532996, 9.78229944444)),
    ),
}
DIRECTIONS = {
    "joint-mean": (.25, .25, .55, .55, 0., 0.),
    "joint-contrast": (.25, -.25, .55, -.55, 0., 0.),
    "opposed-mean": (.25, .25, -.55, -.55, 0., 0.),
    "opposed-contrast": (.25, -.25, -.55, .55, 0., 0.),
    "initial-mean": (0., 0., 0., 0., .4, .4),
    "initial-contrast": (0., 0., 0., 0., .4, -.4),
}


def _candidate(seed, direction, parameter):
    shift = np.asarray(direction)*parameter
    alpha = (np.array(seed.alpha) + shift[:4].reshape(2, 2)).tolist()
    start = sigmoid(logit(seed.u0) + shift[4:]).tolist()
    return Intrinsic(seed.rho, tuple(tuple(pair) for pair in alpha), tuple(start))


def _solve(rho, alpha, start, duration, settings, *, dense=True):
    alpha = np.array(alpha)

    def velocity(x):
        return alpha*x*(1-x) + rho*(x[::-1]-x)

    def jacobian(_, x):
        d = alpha*(1-2*x) - rho
        return np.array([[d[0], rho], [rho, d[1]]])

    options = {"jac": jacobian} if settings.method == "Radau" else {}
    solution = solve_ivp(lambda _, x: velocity(x), (0., duration), start, method=settings.method,
                         rtol=settings.rtol, atol=settings.atol, dense_output=dense, **options)
    if not solution.success:
        raise NumericalError(solution.message)
    return solution, velocity


def _guard_windows(previous):
    times = np.asarray(previous)
    spacing = times[1]-times[0]
    if np.min(spacing) < .005 or np.min(times[0]) < .005:
        raise ValueError("geometric crossings have approached one another or time zero")
    widths = np.minimum(.42*spacing, .45*times)
    return times-widths, times+widths


def crossings(case, previous, settings=SETTINGS[0], *, prediction=None, canonical_replay=False):
    """Track two local intersections in disjoint windows on both physical clocks."""
    lower, upper = _guard_windows(previous)
    predictions = np.asarray(previous if prediction is None else prediction)
    paths = [_solve(rho, alpha, case.u0, end, settings)
             for rho, alpha, end in zip(case.rho, case.alpha, upper[1])]
    solutions, fields = zip(*paths)

    def states(times):
        return [flow.sol(t) for flow, t in zip(solutions, times)]

    def difference(times):
        u, v = states(times)
        return u-v

    def jacobian(times):
        u, v = states(times)
        return np.column_stack((fields[0](u), -fields[1](v)))

    events = []
    for lo, hi, guess in zip(lower, upper, predictions):
        margin = (hi-lo)*.025
        fit = least_squares(difference, np.clip(guess, lo+margin, hi-margin), jac=jacobian,
                            bounds=(lo, hi), xtol=2e-13, ftol=None, gtol=None, max_nfev=40)
        t = fit.x
        if np.any(t <= lo+margin) or np.any(t >= hi-margin):
            raise ValueError("intersection leaves the interior of its tracking window")
        u, v = states(t)
        mismatch = np.linalg.norm(u-v, ord=np.inf)
        if not np.isfinite(mismatch) or mismatch > 1e-12:
            raise ValueError("physical intersection residual exceeds tolerance")
        F, G = fields[0](u), fields[1](v)
        speeds = [np.linalg.norm(F), np.linalg.norm(G)]
        if min(speeds) < 1e-7:
            raise ValueError("geometric crossing speed below resolution")
        angle = float(_cross(F, G)/np.prod(speeds))
        if abs(angle) < 1e-4:
            raise ValueError("geometric crossing is nearly tangent")
        state = (u+v)/2
        if np.min(np.minimum(state, 1-state)) < 1e-5:
            raise ValueError("geometric crossing is near a wall")
        events.append({"times": t.tolist(), "state": state.tolist(), "mismatch_inf": float(mismatch),
                       "tangent_sine": angle, "time_window": [lo.tolist(), hi.tolist()]})

    t1, t2 = (np.array(event["times"]) for event in events)
    x1, x2 = (np.array(event["state"]) for event in events)
    separations = [np.linalg.norm(x1-case.u0), np.linalg.norm(x2-x1), np.linalg.norm(x2-case.u0)]
    if min(separations) < 1e-4 or np.min(t2-t1) < .005:
        raise ValueError("initial and geometric events are insufficiently separated")
    rho = np.asarray(case.rho)*t1
    alpha = np.asarray(case.alpha)*t1[:, None]
    common_times = t2/t1
    tau = common_times-1
    if not (.001 <= rho[0] < rho[1] <= 1000 and rho[1]-rho[0] >= 1e-6
            and np.max(np.abs(alpha)) <= 50 and np.all((tau >= .001) & (tau <= 1000))
            and np.all((np.array(case.u0) >= 1e-5) & (np.array(case.u0) <= 1-1e-5))):
        raise ValueError("canonical parameters outside the separated study box")
    initial = np.asarray(case.u0)
    intrinsic_speed = np.array([np.linalg.norm(field(initial)) for field in fields])
    canonical_speed = t1*intrinsic_speed
    if np.min(intrinsic_speed) < 1e-6:
        raise ValueError("excluded nearly stationary initial condition")
    if np.min(canonical_speed) < 1e-8:
        raise ValueError("canonical initial physical speed below study threshold")
    if min(abs(case.u0[0]-case.u0[1])+abs(rate[0]-rate[1]) for rate in alpha) < 1e-6:
        raise ValueError("excluded nearly homogeneous orbit")

    report = {
        "intrinsic": {"rho": case.rho, "alpha": case.alpha, "u0": case.u0}, "method": settings.method,
        "rtol": settings.rtol, "atol": settings.atol, "events": events, "state_separations": list(map(float, separations)),
        "L": float(common_times[1]-common_times[0]), "intrinsic_initial_physical_speeds": intrinsic_speed.tolist(),
        "canonical": {"rho": rho.tolist(), "alpha": alpha.tolist(), "u0": case.u0,
                      "third_times": common_times.tolist(), "elapsed": tau.tolist(),
                      "initial_physical_speeds": canonical_speed.tolist()},
    }
    if canonical_replay:
        scaled = [_solve(rate, growth, case.u0, max(common_times), settings)[0]
                  for rate, growth in zip(rho, alpha)]
        report["canonical_scan2_gap"] = (scaled[1].sol(1.)-scaled[0].sol(1.)).tolist()
        report["canonical_simultaneous_gaps"] = [
            (scaled[1].sol(t)-scaled[0].sol(t)).tolist() for t in common_times
        ]
    return report


def _times(row):
    return np.array([event["times"] for event in row["events"]])


def _orientation(row):
    return np.sign([event["tangent_sine"] for event in row["events"]])


def _require_same_branch(row, previous):
    if not np.array_equal(_orientation(row), _orientation(previous)):
        raise ValueError("geometric crossing orientation changed")
    return row


def trace(seed, direction, extent, steps, reference):
    current = {**reference, "parameter": 0.}
    rows = [current]
    nominal_step = extent/steps
    step = nominal_step
    last_error = None
    while abs(current["parameter"]) < abs(extent)-1e-13:
        target = current["parameter"]+step
        if abs(target) > abs(extent):
            target = extent
        previous = _times(current)
        prediction = previous
        if len(rows) >= 2:
            prior = rows[-2]
            ratio = (target-current["parameter"])/(current["parameter"]-prior["parameter"])
            prediction = previous + ratio*(previous-_times(prior))
        try:
            new = crossings(_candidate(seed, direction, target), previous, prediction=prediction)
            _require_same_branch(new, current)
        except FAILURES as error:
            last_error = str(error)
            step /= 2
            if abs(step) < abs(nominal_step)/32:
                break
            continue
        current = {**new, "parameter": target}
        rows.append(current)
        step = np.copysign(min(abs(nominal_step), 1.5*abs(step)), nominal_step)
    complete = abs(current["parameter"]-extent) <= 1e-13
    return rows, None if complete else last_error


def _replay(seed, direction, row):
    case = _candidate(seed, direction, row["parameter"])
    reports = []
    for settings in SETTINGS:
        try:
            verify = crossings(case, _times(row), settings, canonical_replay=True)
            reports.append(_require_same_branch(verify, row))
        except FAILURES as error:
            reports.append({"method": settings.method, "error": str(error)})
    return reports


def _verify_bracket(seed, direction, left, right):
    if left["parameter"] > right["parameter"]:
        left, right = right, left
    span = left["parameter"], right["parameter"]
    result = []
    for settings in SETTINGS:
        def actual(parameter, canonical=False):
            fraction = (parameter-span[0])/(span[1]-span[0])
            prediction = _times(left) + fraction*(_times(right)-_times(left))
            case = _candidate(seed, direction, parameter)
            return _require_same_branch(crossings(case, prediction, settings, canonical_replay=canonical), left)

        try:
            endpoints = [actual(x, True) for x in span]
            signs = [row["L"] for row in endpoints]
            if signs[0]*signs[1] >= 0. or min(map(abs, signs)) <= 1e-8:
                raise ValueError("independent solve does not resolve the same strict lag bracket")
            root = brentq(lambda parameter: actual(parameter)["L"], *span, xtol=1e-12)
            result.append({"method": settings.method, "parameter": root, "lags": signs,
                           "endpoints": endpoints, "root": actual(root, True)})
        except FAILURES as error:
            result.append({"method": settings.method, "error": str(error)})
    verified = (all("error" not in row for row in result) and result[0]["lags"][0]*result[1]["lags"][0] > 0.
                and abs(result[0]["parameter"]-result[1]["parameter"]) < 1e-6
                and all(abs(row["root"]["L"]) < 1e-8
                        and np.max(np.abs(row["root"]["canonical_scan2_gap"])) < 1e-10
                        and np.max(np.abs(row["root"]["canonical_simultaneous_gaps"])) < 1e-9 for row in result))
    return {"parameter_bracket": span, "independent_replays": result, "verified": bool(verified)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, default="c7b")
    parser.add_argument("--direction", choices=DIRECTIONS, action="append")
    parser.add_argument("--vector", type=float, nargs=6, metavar=("A0", "A1", "B0", "B1", "Z0", "Z1"))
    parser.add_argument("--span", type=float, default=.18)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--random-directions", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.span <= 4 or args.random_directions < 0:
        parser.error("invalid continuation budget")
    if args.vector is not None and (not np.all(np.isfinite(args.vector)) or not np.any(args.vector)):
        parser.error("custom vector must be finite and nonzero")

    def emit(row):
        print(json.dumps({"family": args.family, **row}, default=native, allow_nan=False), flush=True)

    seed, clocks = FAMILIES[args.family]
    reference = crossings(seed, clocks, canonical_replay=True)
    emit({"stage": "seed", "scout": reference, "replays": _replay(seed, np.zeros(6), {**reference, "parameter": 0.})})
    directions = {key: DIRECTIONS[key] for key in (args.direction or (() if args.vector else DIRECTIONS))}
    if args.vector:
        directions["custom"] = args.vector
    rng = np.random.default_rng(args.seed)
    for index in range(args.random_directions):
        directions[f"random-{index:03d}"] = rng.uniform(-1., 1., 6)*np.array([.25, .25, .55, .55, .4, .4])

    all_rows = []
    for name, direction in directions.items():
        for sign in (-1., 1.):
            rows, stopped = trace(seed, direction, sign*args.span, args.steps, reference)
            emit({"stage": "branch", "direction": name, "vector": list(direction),
                  "target": sign*args.span, "rows": rows, "stopped": stopped})
            all_rows.extend((name, direction, row) for row in rows[1:])
            for left, right in zip(rows, rows[1:]):
                if left["L"]*right["L"] < 0.:
                    emit({"stage": "lag-bracket", "direction": name, "vector": list(direction),
                          **_verify_bracket(seed, direction, left, right)})
    nearest = min(all_rows, key=lambda item: abs(item[2]["L"]), default=None)
    emit({"stage": "summary", "total_continuation_points": len(all_rows),
          "lag_range": [min(row[2]["L"] for row in all_rows), max(row[2]["L"] for row in all_rows)] if all_rows else None,
          "closest": {"direction": nearest[0], "vector": list(nearest[1]), "scout": nearest[2],
                      "replays": _replay(seed, nearest[1], nearest[2])} if nearest else None})


if __name__ == "__main__":
    main()
