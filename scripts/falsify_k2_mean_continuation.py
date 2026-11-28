"""Track the signed half-contrast at nearby temporal logit-mean roots."""

import argparse
from collections import Counter
import json
import math

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, SolverSettings, f, logit, sigmoid, sigmoid_difference, solve_flow, solve_pair_tail
from falsify_k2_two_interval import shoot


_SEEDS = {
    "dual-turn": (AttackCase("dual-turn", .016, .155, (4.8, 2.88), (.9945, .444), 1.5), (1.1, 2.)),
    "dual-twice-early": (AttackCase("dual-twice-early", .0021, .02, (-3., -3.68), (.9575, .00355), .18), (.1, .26)),
    "dual-twice-late": (AttackCase("dual-twice-late", .0021, .02, (-3., -3.68), (.9575, .00355), 4.7), (4.1, 5.4)),
}
_WIDTHS = {"alpha0": 1.5, "alpha1": 1.15, "start0": .65, "start1": .9}
_TAU_FLOOR = .001
_GAP_FLOOR = 2e-10


def _parameter(case, axis, value=None):
    node = int(axis[-1])
    physical_start = axis.startswith("start")
    vector = logit(case.u0) if physical_start else np.array(case.alpha1, dtype=float)
    if value is None:
        return float(vector[node])
    vector[node] = value
    key = "u0" if physical_start else "alpha1"
    return case._replace(**{key: tuple(map(float, sigmoid(vector) if physical_start else vector))})


def _sample(case, settings, horizon, unreset):
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    a = np.asarray(case.alpha1)
    z0 = logit(case.u0)
    r, s = case.rho1, case.rho2
    if unreset:
        u = solve_flow(r, a, z0, 1.+horizon, settings, dense_output=True)
        v = solve_flow(s, shot.alpha, z0, 1.+horizon, settings, dense_output=True)

        def curves(t):
            zu, zv = u.at(1.+t), v.at(1.+t)
            return zu, zv-zu

        true_match_defect = float(np.max(np.abs(v.at(1.)-u.at(1.))))
    else:
        pair = solve_pair_tail(r, a, s, shot.alpha, first.z, horizon, settings, dense_output=True)

        def curves(t):
            return pair.base_at(t), pair.logit_difference_at(t)

        true_match_defect = float(np.max(np.abs(shot.residual)))
    initial_velocity = a-r*f(z0)
    return curves, {"alpha2": shot.alpha.tolist(), "speed": float(speed), "heterogeneity": float(heterogeneity),
                    "scan2_logit_defect": true_match_defect,
                    "initial_contrast_velocity": float((initial_velocity[0]-initial_velocity[1])/2.)}


def _record(case, curves, facts, endpoints, value, left_level, right_level):
    z, gap = curves(value)
    zv = z+gap
    a, b = np.asarray(case.alpha1), np.asarray(facts["alpha2"])
    diff_velocity = (b-case.rho2*f(zv))-(a-case.rho1*f(z))
    half_contrast = float((gap[0]-gap[1])/2.)
    wall = float(np.min(sigmoid(-np.abs(np.r_[z, zv]))))
    return {
        **facts, "case": case._asdict(), "tau": float(value), "mean_half_gap": float(np.mean(gap)),
        "half_contrast_gap": half_contrast, "logit_gap": gap.tolist(),
        "occupancy_gap": sigmoid_difference(zv, z).tolist(), "minimum_wall_distance": wall,
        "near_wall": wall < 1e-8, "mean_slope": float(np.mean(diff_velocity)),
        "mean_bracket": [float(x) for x in endpoints], "mean_bracket_values": [float(left_level), float(right_level)],
        "product": facts["initial_contrast_velocity"]*half_contrast,
    }


def _fit_roots(case, settings, interval, *, unreset=False, slices=17):
    left, right = interval
    curves, facts = _sample(case, settings, right, unreset)

    def mean_gap(t):
        _, gap = curves(t)
        return np.mean(gap, axis=0)

    times = np.geomspace(left, right, slices)
    values = mean_gap(times)
    trusted = np.flatnonzero(np.abs(values) > 5e-13)
    roots = []
    for i, j in zip(trusted[:-1], trusted[1:]):
        if values[i]*values[j] >= 0.:
            continue
        bracket = times[i], times[j]
        tau = brentq(mean_gap, *bracket, xtol=4e-14, rtol=9e-16)
        event = _record(case, curves, facts, bracket, tau, values[i], values[j])
        if abs(event["mean_slope"]) > 1e-9:
            roots.append(event)
    return roots


def _select(roots, tau, orientation=None):
    admissible = [root for root in roots if orientation is None or orientation*root["mean_slope"] > 0.]
    return min(admissible, key=lambda root: abs(math.log(root["tau"]/tau)), default=None)


def _advance(case, settings, previous, horizon, *, unreset=False, width=1.65):
    tau = previous["tau"]
    left, right = max(_TAU_FLOOR, tau/width), min(horizon, width*tau)
    if not left < right:
        return None
    return _select(_fit_roots(case, settings, (left, right), unreset=unreset),
                   tau, previous["mean_slope"])


def _fixed_root(case, settings, previous, corrector, *, unreset=False):
    tau = previous["tau"]
    center = _parameter(AttackCase(**previous["case"]), corrector)
    cache = {}

    def at(knob):
        if knob not in cache:
            trial = _parameter(case, corrector, knob)
            curves, facts = _sample(trial, settings, tau, unreset)
            cache[knob] = float(np.mean(curves(tau)[1])), curves, facts, trial
        return cache[knob][0]

    sign_reference = previous.get("corrector_slope", 0.)
    center_value = at(center)
    for radius in (.015, .035, .075, .15, .30, .60):
        endpoints = []
        for knob in (center-radius, center+radius):
            try:
                endpoints.append((knob, at(knob)))
            except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError):
                continue
        endpoints.append((center, center_value))
        endpoints.sort()
        for (left, fl), (right, fr) in zip(endpoints[:-1], endpoints[1:]):
            slope = (fr-fl)/(right-left)
            if fl*fr > 0. or abs(slope) <= 1e-8 or slope*sign_reference < 0.:
                continue
            knob = brentq(at, left, right, xtol=5e-13, rtol=9e-16)
            residual, curves, facts, trial = cache[knob]
            event = _record(trial, curves, facts, (tau, tau), tau, residual, residual)
            return {**event, "corrector": corrector, "corrector_bracket": [left, right], "corrector_slope": slope}
    return None


def _strong_sign(value):
    return 1 if value > _GAP_FLOOR else -1 if value < -_GAP_FLOOR else 0


def _replay_best(point, horizon):
    if point is None:
        return {}
    case = AttackCase(**point["case"])
    rows = {}
    for method in ("DOP853", "Radau"):
        try:
            settings = SolverSettings(1e-13, 1e-15, method)
            rows[method] = (_fixed_root(case, settings, point, point["corrector"], unreset=True)
                            if "corrector" in point else _advance(case, settings, point, horizon,
                                                                 unreset=True, width=1.16))
        except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rows[method] = {"error": str(exc)}
    return rows


def _verify_bracket(axis, left, right, horizon, corrector):
    result = []
    for method in ("DOP853", "Radau"):
        settings = SolverSettings(1e-13, 1e-15, method)

        def advance(case, point):
            return (_fixed_root(case, settings, point, corrector, unreset=True) if corrector else
                    _advance(case, settings, point, horizon, unreset=True, width=1.16))

        replay = []
        for endpoint in (left, right):
            case = AttackCase(**endpoint["case"])
            root = advance(case, endpoint)
            if root is None or abs(math.log(root["tau"]/endpoint["tau"])) > .015:
                return None
            replay.append(root)
        if _strong_sign(replay[0]["half_contrast_gap"])*_strong_sign(replay[1]["half_contrast_gap"]) != -1:
            return None
        values = [_parameter(AttackCase(**point["case"]), axis) for point in replay]
        by_value = dict(zip(values, replay))
        bracket = sorted(values)
        trial_case = AttackCase(**left["case"])

        def contrast(knob):
            if knob not in by_value:
                varied = _parameter(trial_case, axis, knob)
                neighbor = min(by_value, key=lambda known: abs(known-knob))
                item = advance(varied, by_value[neighbor])
                if item is None:
                    raise NumericalError("lost temporal root during independent contrast refinement")
                by_value[knob] = item
            return by_value[knob]["half_contrast_gap"]

        zero = brentq(contrast, *bracket, xtol=5e-13, rtol=9e-16)
        contrast(zero)
        result.append({"method": method, "axis": axis, "bracket": bracket, "endpoint_replays": replay,
                       "zero_parameter": zero, "zero_candidate": by_value[zero]})
    return result


def follow(case, seed_root, axis, displacement, steps, horizon, settings, emit, *, corrector=None):
    current = initial = _parameter(case, axis)
    target = initial+displacement
    nominal = displacement/steps
    step = nominal
    attempts = Counter()
    previous = seed_root
    best = seed_root
    product_flips = 0
    contrast_flips = 0
    last_signed = seed_root
    for _ in range(8*steps+16):
        if abs(target-current) <= 1e-13:
            break
        knob = target if abs(target-current) < abs(step) else current+step
        varied = _parameter(case, axis, knob)
        try:
            root = (_fixed_root(varied, settings, previous, corrector) if corrector else
                    _advance(varied, settings, previous, horizon))
        except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError):
            root = None
            attempts["numerical_failure"] += 1
        if root is None:
            attempts["lost_or_unresolved"] += 1
            step /= 2.
            if abs(step) < abs(nominal)/96.:
                break
            continue
        root["parameter"] = knob
        attempts["accepted"] += 1
        if abs(root["half_contrast_gap"]) < abs(best["half_contrast_gap"]):
            best = root
        if _strong_sign(previous["product"])*_strong_sign(root["product"]) == -1:
            product_flips += 1
        sign = _strong_sign(root["half_contrast_gap"])
        if sign:
            if _strong_sign(last_signed["half_contrast_gap"])*sign == -1:
                contrast_flips += 1
                replays = None
                error = None
                try:
                    replays = _verify_bracket(axis, last_signed, root, horizon, corrector)
                except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    error = str(exc)
                emit({"kind": "contrast_sign_bracket", "seed": case.name, "axis": axis,
                      "endpoints": [last_signed, root], "independent_replays": replays,
                      "replay_error": error})
            last_signed = root
        emit({"kind": "point", "seed": case.name, "axis": axis, "target": target, **root})
        current, previous = knob, root
        step = math.copysign(min(abs(nominal), 1.35*abs(step)), nominal)
    return {"kind": "branch_summary", "seed": case.name, "axis": axis, "target": target, "corrector": corrector,
            "start": initial, "last": current, "reached_target": abs(target-current) <= 1e-13,
            "attempts": dict(attempts), "contrast_sign_flips": contrast_flips, "product_sign_flips": product_flips,
            "best": best, "last_event": previous}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", choices=tuple(_SEEDS), help="repeatable branch selector")
    parser.add_argument("--axis", action="append", choices=tuple(_WIDTHS), help="repeatable continuation axis")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--width-scale", type=float, default=1.)
    parser.add_argument("--horizon", type=float, default=16.)
    parser.add_argument("--fixed-time", action="store_true", help="hold the seed's elapsed time and refit a rate")
    args = parser.parse_args()
    seed_names = args.seed or tuple(_SEEDS)
    seed_horizon = max(_SEEDS[name][1][1] for name in seed_names)
    if args.steps < 1 or not 0.<args.width_scale<math.inf or not seed_horizon <= args.horizon < math.inf:
        parser.error("use a positive step count and width scale, and a finite horizon covering the selected seeds")

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    settings = SolverSettings(1e-12, 1e-14, "DOP853")
    summaries = []
    for name in seed_names:
        case, interval = _SEEDS[name]
        root = _select(_fit_roots(case, settings, interval), case.tau)
        if root is None:
            emit({"kind": "seed_failed", "seed": name, "bracket": interval})
            continue
        emit({"kind": "seed", "seed": name, **root})
        for axis in args.axis or _WIDTHS:
            corrector = ("alpha1" if axis == "alpha0" else "alpha0") if args.fixed_time else None
            for sign in (-1., 1.):
                item = follow(case, root, axis, sign*_WIDTHS[axis]*args.width_scale,
                              args.steps, args.horizon, settings, emit, corrector=corrector)
                summaries.append(item)
                emit(item)
    best = min((row["best"] for row in summaries), key=lambda root: abs(root["half_contrast_gap"]), default=None)
    emit({"kind": "summary", "branches": len(summaries),
          "accepted_points": sum(row["attempts"].get("accepted", 0) for row in summaries),
          "contrast_sign_flips": sum(row["contrast_sign_flips"] for row in summaries),
          "product_sign_flips": sum(row["product_sign_flips"] for row in summaries),
          "best": best, "best_independent_replays": _replay_best(best, args.horizon)})


if __name__ == "__main__":
    main()
