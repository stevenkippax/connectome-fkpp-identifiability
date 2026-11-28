"""Continue simple post-scan Q=0 crossings along one input parameter at a time.

Every reported W uses det(Dbar, v-u)/||Dbar||, with Dbar the exact segment
mean of F2-F1. At Q=0 its absolute value equals the state separation. Numerical
continuation and root replays detect candidates but do not certify an exact zero.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, logit, sigmoid, sigmoid_difference, sigmoid_prime,
    solve_flow, solve_pair_tail,
)
from falsify_k2_two_interval import averaged_field, paired_sample, shoot

SEED_CASE = AttackCase("two-post-roots", .0025, .0077, (6., .32), (.05, .18), 13.2)
DEFAULT_RANGES = {
    "rho1": (.001, .0068), "rho2": (.003, .025), "gap": (.0007, .020),
    "alpha0": (3., 8.), "alpha1": (.08, .7), "x0": (.015, .15), "x1": (.08, .36),
}
Q_FLOOR = 1e-17
Q_SLOPE_FLOOR = 1e-14
W_FLOOR = 5e-11
WALL_FLOOR = 1e-6
NUMERICAL_FAILURES = (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError)


def _measure(case, alpha2, z, zv, delta):
    """Vectorized Q, W and analytic Q' for either paired or unreset flows."""
    rho1, rho2 = case.rho1, case.rho2
    dr = rho2 - rho1
    b = np.asarray(alpha2)
    da = b - case.alpha1
    shape = (2,) + (1,) * (np.ndim(z) - 1)
    b, da = b.reshape(shape), da.reshape(shape)
    gap = sigmoid_difference(z[0], z[1])
    spread = np.stack((gap, -gap))
    delta_gap = delta[0] - delta[1]
    delta_spread = np.stack((delta_gap, -delta_gap))
    p = sigmoid_prime(z)
    dp = (sigmoid(-z) - sigmoid(zv)) * delta
    segment = averaged_field(dr, da, gap, p, -np.tanh(z/2), delta)
    field_norm = np.linalg.norm(segment, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (segment[0]*delta[1] - segment[1]*delta[0]) / field_norm

    # D(u)·(F2(v)-F1(u)) + (D(v)-D(u))·F2(v), with the small differences
    # evaluated directly instead of subtracting their full field values.
    d_u = da*p - dr*spread
    d_change = da*dp - dr*delta_spread
    f_change = d_u + b*dp - rho2*delta_spread
    f2 = b*(p+dp) - rho2*(spread+delta_spread)
    q_slope = np.sum(d_u*f_change+d_change*f2, axis=0)
    min_wall = np.minimum(np.min(sigmoid(-np.abs(z)), axis=0), np.min(sigmoid(-np.abs(zv)), axis=0))
    return {
        "Q": np.sum(delta*segment, axis=0), "Q_slope": q_slope, "W": w,
        "Dbar_norm": field_norm, "gap": np.linalg.norm(delta, axis=0), "wall_distance": min_wall,
    }


def _sign_brackets(times, values, floor):
    usable = np.flatnonzero(np.isfinite(values) & (np.abs(values) > floor))
    return [(float(times[a]), float(times[b])) for a, b in zip(usable, usable[1:])
            if np.signbit(values[a]) != np.signbit(values[b])]


def _event(case, measure, bracket):
    q = lambda t: float(measure(t)["Q"])
    margins = [q(t) for t in bracket]
    if not (margins[0] < 0 < margins[1] or margins[1] < 0 < margins[0]):
        raise NumericalError("Q endpoints do not bracket a strict sign reversal")
    tau = brentq(q, *bracket, xtol=5e-13)
    data = {key: float(value) for key, value in measure(tau).items()}
    sign = 1 if data["Q_slope"] > 0 else -1
    issues = []
    if not all(map(math.isfinite, data.values())):
        issues.append("nonfinite event")
        data = {key: value if math.isfinite(value) else None for key, value in data.items()}
    if abs(data["Q_slope"] or 0.) < Q_SLOPE_FLOOR or sign != (1 if margins[1] > 0 else -1):
        issues.append("unresolved slope or near fold")
    if (data["Dbar_norm"] or 0.) < max(1e-11, 1e-7 * (case.rho2-case.rho1)):
        issues.append("segment field near zero")
    if (data["wall_distance"] or 0.) < WALL_FLOOR:
        issues.append("near occupancy wall")
    return {**data, "tau": tau, "bracket": bracket, "Q_bracket": margins,
            "direction": "up" if sign > 0 else "down", "resolved": not issues, "issues": issues}


def study_case(case, horizon=18., settings=SolverSettings(), samples=144):
    """Shoot once, integrate one dense paired tail, and bracket post-scan Q zeros."""
    if not .002 <= horizon <= 1000 or samples < 12:
        raise ValueError("expected horizon in [.002, 1000] and at least 12 samples")
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(speed, heterogeneity) < 1e-6:
        raise NumericalError("near stationary or homogeneous initial condition")
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, horizon, settings,
                           dense_output=True)
    measure = lambda t: _measure(case, shot.alpha, *paired_sample(pair, t))
    grid = np.unique(np.r_[np.linspace(.001, horizon, samples), np.geomspace(.001, horizon, samples//3)])
    values = measure(grid)
    # Sampling extrema of Q as well as regular times helps retain nearby roots
    # of opposite orientation. This is sign-bracketed, so exact tangencies are
    # recorded as possible folds rather than asserted as roots.
    turns = [brentq(lambda t: float(measure(t)["Q_slope"]), *bound, xtol=5e-12)
             for bound in _sign_brackets(grid, values["Q_slope"], Q_SLOPE_FLOOR / 10)]
    grid = np.unique(np.r_[grid, turns])
    q_grid = measure(grid)["Q"]
    brackets = _sign_brackets(grid, q_grid, Q_FLOOR)
    events = [_event(case, measure, bracket) for bracket in brackets]
    critical = []
    for t in turns:
        point = measure(t)
        norm = float(point["Dbar_norm"]*point["gap"])
        ratio = float(point["Q"])/norm if norm > 0 else None
        critical.append({"tau": float(t), "Q": float(point["Q"]), "relative_Q": ratio,
                         "wall_distance": float(point["wall_distance"]),
                         "possible_fold": bool(ratio is not None and abs(ratio) < .02
                                               and point["wall_distance"] >= WALL_FLOOR)})
    return {
        "case": case._asdict(), "alpha2": shot.alpha.tolist(),
        "scan2_logit_mismatch": float(np.max(np.abs(shot.residual))),
        "initial_speed": speed, "heterogeneity": heterogeneity, "horizon": horizon,
        "pair_rhs_calls": pair.nfev, "events": events, "critical_points": critical,
    }


def replay_original(case, event, methods=("DOP853", "Radau")):
    """Refit each method and find the level root on the two original IVPs."""
    replays = []
    for method in methods:
        settings = SolverSettings(1e-13, 1e-15, method)
        try:
            _, shot, _, _ = shoot(case, settings, False)
            bracket = event["bracket"]
            start = logit(case.u0)
            base = solve_flow(case.rho1, case.alpha1, start, 1+bracket[1], settings, dense_output=True)
            other = solve_flow(case.rho2, shot.alpha, start, 1+bracket[1], settings, dense_output=True)

            def measure(t):
                z, zv = base.at(1+t), other.at(1+t)
                return _measure(case, shot.alpha, z, zv, sigmoid_difference(zv, z))

            original = _event(case, measure, bracket)
            original["alpha2"] = shot.alpha.tolist()
            original["scan2_logit_mismatch"] = float(np.max(np.abs(other.at(1.)-base.at(1.))))
            original["tau_difference"] = original["tau"] - event["tau"]
            original["W_difference"] = original["W"] - event["W"] if original["W"] is not None else None
            original["same_direction"] = original["direction"] == event["direction"]
            replays.append({"method": method, **original})
        except NUMERICAL_FAILURES as error:
            replays.append({"method": method, "error": str(error), "resolved": False})
    return replays


def _set_parameter(case, axis, value):
    if axis == "gap":
        return case._replace(rho2=case.rho1+value)
    if axis in ("rho1", "rho2"):
        return case._replace(**{axis: value})
    field = "alpha1" if axis.startswith("alpha") else "u0"
    values = list(getattr(case, field))
    values[int(axis[-1])] = value
    return case._replace(**{field: tuple(values)})


def _get_parameter(case, axis):
    if axis == "gap":
        return case.rho2-case.rho1
    if axis in ("rho1", "rho2"):
        return getattr(case, axis)
    return (case.alpha1 if axis.startswith("alpha") else case.u0)[int(axis[-1])]


def _matching_branches(old, new):
    # Require a matching ordered crossing roster. Do not bridge through a
    # birth, loss, reversal, or jump comparable to separation of nearby roots.
    a, b = old.get("events"), new.get("events")
    if a is None or b is None or len(a) != len(b):
        return False
    for i, (left, right) in enumerate(zip(a, b)):
        if (left["direction"], left["resolved"]) != (right["direction"], right["resolved"]):
            return False
        limit = max(.45, .22*left["tau"])
        spacings = [abs(series[i]["tau"]-series[j]["tau"]) for series in (a, b)
                    for j in (i-1, i+1) if 0 <= j < len(series)]
        if spacings:
            limit = min(limit, .45*min(spacings))
        if abs(left["tau"]-right["tau"]) > limit:
            return False
    return True


def _bridges(get_study, left_x, right_x, depth):
    left, right = get_study(left_x), get_study(right_x)
    if _matching_branches(left, right):
        return [(right_x, True)]
    if not depth or "error" in left or "error" in right:
        return [(right_x, False)]
    center = (left_x+right_x)/2
    return _bridges(get_study, left_x, center, depth-1) + _bridges(get_study, center, right_x, depth-1)


def _refine_sign_change(get_study, axis, index, a, b):
    a, b = sorted((a, b))
    initial_endpoints = (a, b)
    pa, pb = get_study(a), get_study(b)
    best = min(((a, pa["events"][index]), (b, pb["events"][index])), key=lambda pair: abs(pair[1]["W"]))
    for _ in range(26):
        center = (a+b)/2
        middle = get_study(center)
        if not (_matching_branches(pa, middle) and _matching_branches(middle, pb)):
            return {"axis": axis, "initial_parameter_bracket": initial_endpoints,
                    "verdict": "W signs separated by unresolved continuation"}
        mid = middle["events"][index]
        if not mid["resolved"]:
            return {"axis": axis, "initial_parameter_bracket": initial_endpoints,
                    "verdict": "W signs separated by unresolved event"}
        if abs(mid["W"]) < abs(best[1]["W"]):
            best = center, mid
        if abs(mid["W"]) <= W_FLOOR:
            break
        if np.signbit(mid["W"]) == np.signbit(pa["events"][index]["W"]):
            a, pa = center, middle
        else:
            b, pb = center, middle

    point, event = best
    center = get_study(point)
    endpoints = [(a, pa), (b, pb)]
    checked = []
    for coordinate, study in (*endpoints, (point, center)):
        event_row = study["events"][index]
        case = AttackCase(**study["case"])
        checked.append({"parameter": coordinate, "event": event_row,
                        "original_replays": replay_original(case, event_row)})
    ready = all(replay["resolved"] and replay["same_direction"] for item in checked
                for replay in item["original_replays"])
    signs_confirmed = ready and all(
        sign == np.signbit(replay["W"]) and abs(replay["W"]) > W_FLOOR
        for item in checked[:2] for sign in [np.signbit(item["event"]["W"])]
        for replay in item["original_replays"]
    )
    return {
        "axis": axis, "initial_parameter_bracket": initial_endpoints,
        "final_parameter_bracket": [a, b], "best_parameter": point, "best_event": event,
        "verdict": "upward W sign-change candidate" if signs_confirmed else "W sign change unverified",
        "replays": checked,
    }


def _strong_up_crossings(study):
    return [(index, event) for index, event in enumerate(study.get("events", ()))
            if event["resolved"] and event["direction"] == "up" and abs(event["W"]) > W_FLOOR]


def sweep(
    case=SEED_CASE, *, axes=tuple(DEFAULT_RANGES), ranges=None, steps=8, horizon=18.,
    settings=SolverSettings(), samples=144, transition_depth=2, emit=None,
):
    """Sample a seeded 1D continuation, recording branch changes and minima."""
    limits = {**DEFAULT_RANGES, **(ranges or {})}
    axes = tuple(axes)
    if steps < 1 or transition_depth < 0 or any(axis not in DEFAULT_RANGES for axis in axes):
        raise ValueError("invalid continuation steps, depth or axis")
    seed = study_case(case, horizon, settings, samples)
    seed["kind"] = "seed"
    for event in seed["events"]:
        if event["resolved"]:
            event["original_replays"] = replay_original(case, event)
    rows = [seed]
    if emit is not None:
        emit(seed)

    for axis in axes:
        origin = _get_parameter(case, axis)
        low, high = limits[axis]
        if not low <= origin <= high or not low < high:
            raise ValueError(f"{axis} range must contain seed value {origin:g}")
        cache = {origin: seed}

        def get_study(value):
            if value not in cache:
                current = _set_parameter(case, axis, value)
                try:
                    cache[value] = study_case(current, horizon, settings, samples)
                except NUMERICAL_FAILURES as error:
                    cache[value] = {"case": current._asdict(), "error": str(error)}
            return cache[value]

        changes, candidates, minima, paths = [], [], {}, []
        for side, bound in (("lower", low), ("upper", high)):
            if bound == origin:
                continue
            previous_x = origin
            previous = seed
            segment = 0
            path = []
            last_signed = {index: (origin, event) for index, event in _strong_up_crossings(seed)}
            for target in np.linspace(origin, bound, steps+1)[1:]:
                for value, linked in _bridges(get_study, previous_x, float(target), transition_depth):
                    now = get_study(value)
                    prior_events, events = previous.get("events", ()), now.get("events", ())
                    if not linked:
                        segment += 1
                        last_signed.clear()
                        changes.append({
                            "parameter_bracket": [previous_x, value], "side": side,
                            "before": [(event["tau"], event["direction"]) for event in prior_events],
                            "after": [(event["tau"], event["direction"]) for event in events],
                            "before_error": previous.get("error"), "after_error": now.get("error"),
                            "possible_fold_or_horizon_loss": abs(len(prior_events)-len(events)) >= 1,
                        })
                    for index, after in _strong_up_crossings(now):
                        signed = last_signed.get(index)
                        if signed is not None:
                            signed_x, before = signed
                            if np.signbit(before["W"]) != np.signbit(after["W"]):
                                candidates.append(_refine_sign_change(get_study, axis, index, signed_x, value))
                        last_signed[index] = value, after
                    path.append({"parameter": value, "segment": segment, **now})
                    previous_x, previous = value, now
            paths.append({"side": side, "points": path})

        for value, study in cache.items():
            for event in study.get("events", ()):
                direction = event["direction"]
                if event["resolved"] and (direction not in minima or event["gap"] < minima[direction]["event"]["gap"]):
                    minima[direction] = {"parameter": value, "event": event, "case": study["case"]}
        for hit in minima.values():
            hit["original_replays"] = replay_original(AttackCase(**hit["case"]), hit["event"])
        report = {"kind": "axis", "axis": axis, "seed_parameter": origin, "range": [low, high],
                  "studies": len(cache), "paths": paths, "branch_changes": changes,
                  "minimum_resolved_gap": minima, "upward_W_sign_changes": candidates}
        rows.append(report)
        if emit is not None:
            emit(report)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="JSON AttackCase, default is the two-root witness")
    parser.add_argument("--axis", choices=tuple(DEFAULT_RANGES), action="append")
    parser.add_argument("--range", dest="ranges", nargs=3, metavar=("AXIS", "LOW", "HIGH"), action="append")
    parser.add_argument("--steps", type=int, default=8, help="steps on each side of the seed")
    parser.add_argument("--horizon", type=float, default=18.)
    parser.add_argument("--samples", type=int, default=144)
    parser.add_argument("--transition-depth", type=int, default=2)
    parser.add_argument("--study", action="store_true", help="only study and replay the input case")
    args = parser.parse_args()
    case = AttackCase(**json.loads(args.case)) if args.case else SEED_CASE
    axes = [] if args.study else args.axis or tuple(DEFAULT_RANGES)
    ranges = {axis: (float(lo), float(hi)) for axis, lo, hi in args.ranges or []}
    if any(axis not in DEFAULT_RANGES for axis in ranges):
        parser.error("range axis must be one of " + ", ".join(DEFAULT_RANGES))
    sweep(case, axes=axes, ranges=ranges, steps=args.steps, horizon=args.horizon, samples=args.samples,
          transition_depth=args.transition_depth,
          emit=lambda row: print(json.dumps(row, allow_nan=False), flush=True))


if __name__ == "__main__":
    main()
