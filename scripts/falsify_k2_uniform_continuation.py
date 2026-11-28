"""Continue genuine terminal contrast roots in the named stiff K2 chart."""

import argparse
import json
import math

import numpy as np
from scipy.optimize import brentq

from falsify_k2_flow import NumericalError, SolverSettings, f, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_stiff_match import shoot_and_compare


_R, _S, _TAU = 7., 7.1, .01
_START = (.22, .65)
_LOGITS = logit(_START)
_MEAN = float(np.mean(_LOGITS))
_C0 = float((_LOGITS[0]-_LOGITS[1])/2.)
_LEVELS = (-1., 0., .3, 1., 2.)
_ROOT_FLOOR = 2e-15
_MEAN_FLOOR = 3e-14


def _start(c):
    return _START if c == _C0 else tuple(sigmoid([_MEAN+c, _MEAN-c]).tolist())


def _a_equilibrium(c):
    return float(_R*np.mean(f(logit(_start(c)))))


def _sign(value, floor):
    return 1 if value > floor else -1 if value < -floor else 0


def roots(A, c, center, radius, *, method="DOP853", rtol=1e-12, slope_sign=None, samples=5):
    cache = {}

    def at(b):
        if b not in cache:
            cache[b] = shoot_and_compare(_R, _S, A, b, _TAU, start=_start(c), rtol=rtol, method=method)
        return cache[b]

    def contrast(b):
        return at(b)["scan3_contrast_gap"]

    result = []
    last = None
    for b in np.linspace(center-radius, center+radius, samples).tolist():
        try:
            value = contrast(b)
        except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            last = None
            continue
        if not _sign(value, _ROOT_FLOOR):
            continue
        if last is not None and value*last[1] < 0.:
            try:
                root = brentq(contrast, last[0], b, xtol=8e-13, rtol=9e-16)
                row = at(root)
                step = min(.0003, max(2e-6, .025*(b-last[0])))
                slope = (contrast(root+step)-contrast(root-step))/(2.*step)
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError):
                last = b, value
                continue
            if (slope_sign is None or slope*slope_sign > 0.) and abs(slope) > 1e-12:
                result.append({**row, "c": c, "m0": _MEAN, "b_bracket": [last[0], b],
                               "contrast_bracket_values": [last[1], value], "contrast_slope_b": slope,
                               "A_offset": A-row["stationary_A"], "b_offset": root-row["stationary_b"],
                               "mean_sign": _sign(row["scan3_mean_gap"], _MEAN_FLOOR),
                               "stationary": bool(row["initial_speed"] <= 1e-8)})
        last = b, value
    return sorted(result, key=lambda row: abs(row["b"]-center))


def _nearby(A, c, previous, predicted=None, *, method="DOP853", rtol=1e-12):
    b = previous["b"] if predicted is None else predicted
    radius = max(.004, .23*abs(previous["b"]), 1.5*abs(b-previous["b"]))
    items = roots(A, c, b, radius, method=method, rtol=rtol,
                  slope_sign=previous["contrast_slope_b"])
    return items[0] if items else None


def _ordinary_replay(point, method):
    settings = SolverSettings(1e-13, 1e-15, method)
    z0 = logit(point["start"])
    A, b = point["A"], point["b"]
    a = np.array([A+b, A-b])
    a2, b2 = point["A2"], point["b2"]
    scan2 = solve_flow(_R, a, z0, 1., settings)
    shot = shoot_alpha(_S, z0, scan2.z, [a2+b2, a2-b2], settings)
    first = solve_flow(_R, a, z0, 1.+_TAU, settings).z
    second = solve_flow(_S, shot.alpha, z0, 1.+_TAU, settings).z
    diff = second-first
    return {"method": method, "scan2_logit_residual": float(np.max(np.abs(shot.residual))),
            "mean_gap": float(np.mean(diff)), "contrast_gap": float((diff[0]-diff[1])/2.),
            "alpha2": shot.alpha.tolist()}


def _independent_refit(point, method):
    A, c = point["A"], point["c"]
    width = max(1e-5, abs(point["b"])*.003)
    items = roots(A, c, point["b"], width, method=method, rtol=1e-13,
                  slope_sign=point["contrast_slope_b"])
    if not items:
        raise NumericalError("independent contrast bracket did not resolve")
    chosen = items[0]
    return {**chosen, "verification_method": method, "ordinary_unreset": _ordinary_replay(chosen, method)}


def _refine_lead(mapping, left, right, emit):
    controls = []
    for method in ("DOP853", "Radau"):
        try:
            p0, p1 = (_independent_refit(point, method) for point in (left, right))
            if p0["mean_sign"]*p1["mean_sign"] != -1:
                controls.append({"method": method, "error": "independent endpoints did not preserve mean signs"})
                continue
            by_parameter = {left["parameter"]: p0, right["parameter"]: p1}

            def objective(param):
                if param not in by_parameter:
                    anchor = by_parameter[min(by_parameter, key=lambda value: abs(value-param))]
                    A, c = mapping(param)
                    chosen = _nearby(A, c, anchor, method=method, rtol=1e-13)
                    if chosen is None or chosen["stationary"]:
                        raise NumericalError("lost nonstationary contrast root while refining mean")
                    by_parameter[param] = chosen
                return by_parameter[param]["scan3_mean_gap"]

            zero = brentq(objective, *sorted(by_parameter), xtol=1e-11, rtol=9e-16)
            objective(zero)
            candidate = by_parameter[zero]
            controls.append({"method": method, "same_branch_signs": [p0, p1],
                             "parameter": zero, "candidate": candidate,
                             "ordinary_unreset": _ordinary_replay(candidate, method)})
        except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            controls.append({"method": method, "error": str(exc)})
    return controls


def follow(label, seed, start_parameter, target, mapping, emit, *, advance_size, safety, verify):
    parameter = start_parameter
    initial = {**seed, "parameter": parameter}
    point = initial
    last_signed = initial if initial["mean_sign"] else None
    secant = None
    direction = -1. if target < parameter else 1.
    step = min(advance_size, abs(target-parameter))
    accepted = failures = sign_flips = 0
    stop = "target"
    for _ in range(340):
        if abs(target-parameter) <= 1e-12:
            break
        proposed = parameter+direction*min(step, abs(target-parameter))
        A, c = mapping(proposed)
        offset = A-_a_equilibrium(c)
        if abs(offset) < safety or offset*initial["A_offset"] <= 0.:
            stop = "A_minus_Aeq_guard"
            step /= 2.
            if step < advance_size/512.:
                break
            continue
        predicted = point["b"] if secant is None else point["b"]+secant*(proposed-parameter)
        trial = _nearby(A, c, point, predicted)
        if trial is None or trial["stationary"]:
            failures += 1
            stop = "stationary" if trial is not None else "contrast_root_lost_or_fold"
            step /= 2.
            if step < advance_size/512.:
                break
            continue
        trial["parameter"] = proposed
        accepted += 1
        if trial["mean_sign"]:
            if last_signed is not None and last_signed["mean_sign"]*trial["mean_sign"] < 0:
                sign_flips += 1
                emit({"kind": "mean_sign_bracket", "branch": label, "ends": [last_signed, trial],
                      "independent_refinement": _refine_lead(mapping, last_signed, trial, emit)})
            last_signed = trial
        emit({"kind": "point", "branch": label, **trial})
        secant = (trial["b"]-point["b"])/(proposed-parameter)
        point, parameter = trial, proposed
        stop = "target"
        step = min(advance_size, 1.35*step)
    else:
        stop = "step_budget"

    final = {"kind": "branch_summary", "branch": label, "target": target, "last_parameter": parameter,
             "status": stop, "accepted": accepted, "failed_brackets": failures, "mean_sign_flips": sign_flips,
             "initial": initial, "last": point}
    if verify and accepted:
        replays = []
        for method in ("DOP853", "Radau"):
            try:
                replays.append(_independent_refit(point, method))
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                replays.append({"method": method, "error": str(exc)})
        final["independent_replays"] = replays
    emit(final)
    return point, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("windows", "full"), default="windows")
    parser.add_argument("--near-c", type=float, default=.002)
    parser.add_argument("--A-guard", type=float, default=.005)
    parser.add_argument("--verify", action="store_true", help="tight independent anchored and unreset branch endpoint replays")
    args = parser.parse_args()
    if not 1e-5 <= args.near_c < abs(_C0) or not 0 < args.A_guard < .1:
        parser.error("use near-c between 1e-5 and the named contrast, and a positive A guard below 0.1")

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    items = roots(-1., _C0, 2.5, .5)
    if not items:
        raise NumericalError("unable to reproduce named contrast root")
    named = current = items[0]
    emit({"kind": "seed", "branch": "named", **named})
    named_anchors = [named]
    for A in _LEVELS[1:]:
        current, status = follow(f"named-A-{A:g}", current, current["A"], A, lambda parameter: (parameter, _C0),
                                 emit, advance_size=.20, safety=args.A_guard, verify=args.verify)
        if status != "target":
            break
        named_anchors.append(current)

    uniform_anchors = []
    for A in _LEVELS:
        c = -args.near_c
        if abs(A-_a_equilibrium(c)) < args.A_guard:
            emit({"kind": "uniform_seed_guard", "A": A, "c": c, "stationary_A": _a_equilibrium(c)})
            continue
        center = 2.*_R*c
        local = roots(A, c, center, abs(center)*.5, samples=7)
        if not local:
            emit({"kind": "uniform_seed_lost", "A": A, "c": c, "b_center": center})
            continue
        point = local[0]
        uniform_anchors.append(point)
        emit({"kind": "seed", "branch": "near-uniform", **point})

    if args.mode == "full":
        log_initial, log_small = math.log(abs(_C0)), math.log(args.near_c)
        for point in named_anchors:
            A = point["A"]
            follow(f"named-inward-A-{A:g}", point, log_initial, log_small, lambda parameter: (A, -math.exp(parameter)),
                   emit, advance_size=.22, safety=args.A_guard, verify=args.verify)
        for point in uniform_anchors:
            A = point["A"]
            follow(f"uniform-outward-A-{A:g}", point, log_small, log_initial, lambda parameter: (A, -math.exp(parameter)),
                   emit, advance_size=.22, safety=args.A_guard, verify=args.verify)

        def protected(parameter):
            c = -math.exp(parameter)
            return _a_equilibrium(c)+named["A_offset"], c

        follow("named-protected-A-offset", named, log_initial, log_small, protected,
               emit, advance_size=.22, safety=args.A_guard, verify=args.verify)
    emit({"kind": "summary", "mode": args.mode, "m0": _MEAN, "named_anchor_As": [p["A"] for p in named_anchors],
          "uniform_anchor_As": [p["A"] for p in uniform_anchors]})


if __name__ == "__main__":
    main()
