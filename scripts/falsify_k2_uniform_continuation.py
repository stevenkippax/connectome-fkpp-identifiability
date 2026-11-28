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
_SPEED_MARGIN = 1e-6


def _start(c):
    return _START if c == _C0 else tuple(sigmoid([_MEAN+c, _MEAN-c]).tolist())


def _a_equilibrium(c):
    return float(_R*np.mean(f(logit(_start(c)))))


def _sign(value, floor):
    return 1 if value > floor else -1 if value < -floor else 0


def _resolved_nonstationary(point, origin):
    b_floor = 1e-6*max(1., abs(point["b"]), abs(point["stationary_b"]))
    return (point["initial_speed"] > _SPEED_MARGIN and abs(point["b_offset"]) > b_floor
            and point["b_offset"]*origin["b_offset"] > 0.)


def _root_window(evaluate, c, center, radius, parameter, slope_sign, samples):
    cache = {}

    def at(knob):
        if knob not in cache:
            cache[knob] = evaluate(knob)
        return cache[knob]

    def contrast(knob):
        return at(knob)["scan3_contrast_gap"]

    result = []
    last = None
    for knob in np.linspace(center-radius, center+radius, samples).tolist():
        try:
            value = contrast(knob)
        except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            last = None
            continue
        if not _sign(value, _ROOT_FLOOR):
            continue
        if last is not None and value*last[1] < 0.:
            try:
                root = brentq(contrast, last[0], knob, xtol=8e-13, rtol=9e-16)
                row = at(root)
                step = min(.0003, max(2e-6, .025*(knob-last[0])))
                slope = (contrast(root+step)-contrast(root-step))/(2.*step)
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError):
                last = knob, value
                continue
            if (slope_sign is None or slope*slope_sign > 0.) and abs(slope) > 1e-12:
                result.append({**row, "c": c, "m0": _MEAN, f"{parameter}_bracket": [last[0], knob],
                               "contrast_bracket_values": [last[1], value], f"contrast_slope_{parameter}": slope,
                               "A_offset": row["A"]-row["stationary_A"], "b_offset": row["b"]-row["stationary_b"],
                               "mean_sign": _sign(row["scan3_mean_gap"], _MEAN_FLOOR),
                               "stationary": bool(row["initial_speed"] <= 1e-8)})
        last = knob, value
    return sorted(result, key=lambda row: abs(row[parameter]-center))


def roots(A, c, center, radius, *, method="DOP853", rtol=1e-12, slope_sign=None, samples=5):
    def evaluate(b):
        return shoot_and_compare(_R, _S, A, b, _TAU, start=_start(c), rtol=rtol, method=method)

    return _root_window(evaluate, c, center, radius, "b", slope_sign, samples)


def inverse_roots(b, center, radius, *, method="DOP853", rtol=1e-12, slope_sign=None, samples=5):
    def evaluate(A):
        return shoot_and_compare(_R, _S, A, b, _TAU, start=_START, rtol=rtol, method=method)

    return _root_window(evaluate, _C0, center, radius, "A", slope_sign, samples)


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
    for radius in (width, 4*width):
        items = roots(A, c, point["b"], radius, method=method, rtol=1e-13,
                      slope_sign=point["contrast_slope_b"])
        if items:
            chosen = items[0]
            if abs(chosen["b"]-point["b"]) <= width:
                return {**chosen, "verification_method": method, "ordinary_unreset": _ordinary_replay(chosen, method)}
    raise NumericalError("independent contrast bracket did not resolve near the original root")


def _inverse_at(b, anchor, *, method="DOP853", rtol=1e-12, guess=None, width=.25):
    center = anchor["A"] if guess is None else guess
    choices = inverse_roots(b, center, width, method=method, rtol=rtol,
                            slope_sign=anchor.get("contrast_slope_A"))
    return choices[0] if choices else None


def _inverse_replay(point, method):
    close = _inverse_at(point["b"], point, method=method, rtol=1e-13, width=.009)
    if close is None:
        raise NumericalError("independent A root did not resolve")
    return {**close, "method": method, "ordinary_unreset": _ordinary_replay(close, method)}


def _taylor_inverse(point, digits, *, joint=False):
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(digits+14):
        r, s, tau = map(mp.mpf, ("7", "7.1", ".01"))
        x = tuple(map(mp.mpf, (".22", ".65")))
        fixed_b = mp.mpf(str(point["b"]))
        goal = mp.power(10, -digits)

        def flow_cache(rho):
            cache = {}

            def endpoint(A, b):
                key = A, b
                if key not in cache:
                    alpha = A+b, A-b
                    scan2 = taylor_flow(x, rho, alpha, 1)
                    cache[key] = scan2, taylor_flow(scan2, rho, alpha, tau)
                return cache[key]

            return endpoint

        base, shot = flow_cache(r), flow_cache(s)

        def measurements(A, b, A2, b2):
            u1, u3 = base(A, b)
            v1, v3 = shot(A2, b2)
            deltas = tuple(v-u for u, v in zip(u3, v3))
            logits = tuple(mp.log1p(d/u)-mp.log1p(-d/(1-u)) for u, d in zip(u3, deltas))
            return (*tuple(v-u for u, v in zip(u1, v1)), (logits[0]-logits[1])/2,
                    (logits[0]+logits[1])/2)

        guess = tuple(mp.mpf(str(point[key])) for key in ("A", "b", "A2", "b2"))
        solver_options = {"tol": goal/1000, "maxsteps": 20, "verify": False}
        if joint:
            exact = tuple(mp.findroot(measurements, guess, **solver_options))
        else:
            def equations(A, A2, b2):
                return measurements(A, fixed_b, A2, b2)[:3]

            A, A2, b2 = mp.findroot(equations, (guess[0], guess[2], guess[3]), **solver_options)
            exact = (A, fixed_b, A2, b2)
        residual = measurements(*exact)
        defect = max(map(abs, residual if joint else residual[:3]))
        if defect > goal:
            raise NumericalError(f"physical Taylor residual {mp.nstr(defect, 7)} exceeded {mp.nstr(goal, 2)}")
        A, b, A2, b2 = exact
        p0, p1 = (value*(1-value) for value in x)
        spread = x[0]-x[1]
        stationary_mean = r*spread*(1/p0-1/p1)/2
        stationary_contrast = r*spread*(1/p0+1/p1)/2
        speed = mp.hypot((A+b)*p0-r*spread, (A-b)*p1+r*spread)
        u1, u3 = base(A, b)
        v1, v3 = shot(A2, b2)
        growth_margin = 50-max(abs(A+b), abs(A-b), abs(A2+b2), abs(A2-b2))
        wall_margin = min(min(t, 1-t) for node in (u1, v1, u3, v3) for t in node)
        return {"digits": digits, "joint": joint, "A": mp.nstr(exact[0], digits), "b": mp.nstr(exact[1], digits),
                "A2": mp.nstr(exact[2], digits), "b2": mp.nstr(exact[3], digits),
                "initial_speed": mp.nstr(speed, digits), "A_offset": mp.nstr(A-stationary_mean, digits),
                "b_offset": mp.nstr(b-stationary_contrast, digits), "growth_margin": mp.nstr(growth_margin, digits),
                "scan_wall_distance": mp.nstr(wall_margin, digits),
                "scan2_residual": [mp.nstr(value, digits) for value in residual[:2]],
                "scan3_physical_gap": [mp.nstr(v-u, digits) for u, v in zip(u3, v3)],
                "contrast_gap": mp.nstr(residual[2], digits), "mean_gap": mp.nstr(residual[3], digits)}


def taylor_path(anchor, targets, digits, check_digits, step, emit):
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = max(digits, check_digits)+12
        number = lambda x: Decimal(str(x))

        def qualify(point, predicted, radius):
            if (number(point["growth_margin"]) < 0 or number(point["initial_speed"]) <= number("1e-6")
                    or abs(number(point["b_offset"])) <= number("1e-6")
                    or number(point["scan_wall_distance"]) <= 0 or
                    abs(number(point["A"])-number(predicted["A"])) > radius):
                raise NumericalError("Taylor root left the trust radius or admissible growth/speed box")
            return point

        first = qualify(_taylor_inverse(anchor, digits), anchor, number(".01"))
        emit({"kind": "taylor_fixed_b", "requested": True, **first})
        current = closest = last_signed = first
        previous = None
        bracket = None
        status = "target"
        floor = number(10)**(-digits+5)
        advance = number(step)
        minimum_advance = advance/16
        try:
            for target in targets:
                target = number(target)
                if target <= number(current["b"]):
                    raise ValueError("Taylor-only b targets must increase beyond the anchor")
                while number(current["b"]) < target:
                    old_b = number(current["b"])
                    next_b = min(target, old_b+advance)
                    change = next_b-old_b
                    guess = {"b": next_b}
                    for key, late_slope in (("A", "-1"), ("A2", "-1.014"), ("b2", "1.014")):
                        slope = (number(current[key])-number(previous[key]))/(old_b-number(previous["b"])) if previous else number(late_slope)
                        guess[key] = number(current[key])+change*slope
                    try:
                        solved = qualify(_taylor_inverse(guess, digits), guess, max(number(".02"), change/3))
                    except (NumericalError, ArithmeticError, ValueError) as exc:
                        if change/2 < minimum_advance:
                            raise
                        emit({"kind": "taylor_path_retry", "from_b": str(old_b), "attempted_b": str(next_b),
                              "reason": str(exc), "reduced_b_step": str(change/2)})
                        advance = change/2
                        continue
                    previous, current = current, solved
                    advance = min(number(step), advance*number("1.5"))
                    emit({"kind": "taylor_fixed_b", "requested": next_b == target,
                          "A_predictor_error": str(number(current["A"])-guess["A"]), **current})
                    mean = number(current["mean_gap"])
                    if abs(mean) < abs(number(closest["mean_gap"])):
                        closest = current
                    if abs(mean) > floor:
                        last_mean = number(last_signed["mean_gap"])
                        if abs(last_mean) > floor and mean*last_mean < 0:
                            bracket = last_signed, current
                            status = "mean_sign_bracket"
                            break
                        last_signed = current
                if bracket:
                    break
        except (NumericalError, ArithmeticError, ValueError) as exc:
            emit({"kind": "taylor_path_stop", "reason": str(exc), "last": current})
            status = "root_or_box_guard"
        result = {"kind": "taylor_path_summary", "status": status, "last": current, "closest": closest,
                  "bracket": bracket}
        try:
            if check_digits and bracket:
                check = [qualify(_taylor_inverse(end, check_digits), end, number(".001")) for end in bracket]
                resolved = all(number(old["mean_gap"])*number(new["mean_gap"]) > 0 for old, new in zip(bracket, check))
                result.update(bracket_refinement=check, bracket_verified=resolved)
                if resolved:
                    initial = {key: (number(check[0][key])+number(check[1][key]))/2 for key in ("A", "b", "A2", "b2")}
                    joint = qualify(_taylor_inverse(initial, check_digits, joint=True), initial, number(".5"))
                    result.update(joint=joint,
                                  joint_in_bracket=number(check[0]["b"]) < number(joint["b"]) < number(check[1]["b"]))
            elif check_digits:
                check = qualify(_taylor_inverse(closest, check_digits), closest, number(".001"))
                result.update(closest_refinement=check,
                              closest_sign_agreement=number(check["mean_gap"])*number(closest["mean_gap"]) > 0)
        except (NumericalError, ArithmeticError, ValueError) as exc:
            result["check_error"] = str(exc)
        emit(result)


def _inverse_lead(left, right, safety, taylor_digits, stationarity_only):
    replays = []
    for method in ("DOP853", "Radau"):
        try:
            ends = [_inverse_replay(point, method) for point in (left, right)]
            if ends[0]["mean_sign"]*ends[1]["mean_sign"] != -1:
                raise NumericalError("independent endpoint signs disagreed")
            cache = {point["b"]: point for point in ends}

            def gap(b):
                if b not in cache:
                    nearest = min(cache, key=lambda value: abs(value-b))
                    point = _inverse_at(b, cache[nearest], method=method, rtol=1e-13)
                    if point is None:
                        raise NumericalError("lost the oriented A root while refining mean")
                    valid = (_resolved_nonstationary(point, left) if stationarity_only else
                             not point["stationary"] and abs(point["A_offset"]) >= safety
                             and point["A_offset"]*left["A_offset"] > 0.)
                    if not valid:
                        raise NumericalError("left the verified nonstationary A branch")
                    cache[b] = point
                return cache[b]["scan3_mean_gap"]

            zero = brentq(gap, *sorted(cache), xtol=1e-11, rtol=9e-16)
            gap(zero)
            result = {"method": method, "ends": ends, "candidate": cache[zero],
                      "ordinary_unreset": _ordinary_replay(cache[zero], method)}
            if taylor_digits and method == "Radau":
                try:
                    result["physical_taylor_endpoints"] = [_taylor_inverse(end, taylor_digits) for end in ends]
                    exact = _taylor_inverse(cache[zero], taylor_digits, joint=True)
                    result["physical_taylor_joint"] = exact
                    bound = sorted(end["b"] for end in ends)
                    result["physical_taylor_joint_in_bracket"] = (
                        bound[0] < float(exact["b"]) < bound[1] and float(exact["initial_speed"]) > 1e-8
                    )
                except (NumericalError, ValueError, ArithmeticError) as exc:
                    result["physical_taylor_error"] = str(exc)
            replays.append(result)
        except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            replays.append({"method": method, "error": str(exc)})
    return replays


def follow_inverse(seed, target, emit, *, verify, safety, taylor_digits, stationarity_only):
    point = seed
    origin_b = seed["b"]
    oriented = seed if seed["mean_sign"] else None
    direction = 1. if target > origin_b else -1.
    nominal = .18
    step = min(nominal, abs(target-origin_b))
    secant = None
    accepted = failed = sign_flips = 0
    stop = "target"
    for _ in range(340):
        if abs(target-point["b"]) <= 1e-12:
            break
        proposed = point["b"]+direction*min(step, abs(target-point["b"]))
        center = point["A"] if secant is None else point["A"]+secant*(proposed-point["b"])
        radius = max(.08, min(.40, .12+2.*abs(center-point["A"])))
        trial = _inverse_at(proposed, point, guess=center, width=radius)
        at_guard = (trial is not None and (not _resolved_nonstationary(trial, seed) if stationarity_only else
                    abs(trial["A_offset"]) < safety or trial["A_offset"]*seed["A_offset"] <= 0.))
        if trial is None or trial["stationary"] or at_guard:
            failed += 1
            if trial is None:
                stop = "A_bracket_lost"
            else:
                stop = ("physical_speed_or_b_minus_beq_guard" if stationarity_only else
                        "stationary" if trial["stationary"] else "A_minus_Aeq_guard")
            step /= 2.
            if step < nominal/512.:
                break
            continue
        accepted += 1
        if trial["mean_sign"]:
            if oriented is not None and oriented["mean_sign"]*trial["mean_sign"] < 0:
                sign_flips += 1
                emit({"kind": "inverse_mean_sign_bracket", "ends": [oriented, trial],
                      "independent_refinement": _inverse_lead(oriented, trial, safety, taylor_digits,
                                                              stationarity_only)})
            oriented = trial
        if stationarity_only and trial["A_offset"]*point["A_offset"] < 0.:
            def offset(b):
                anchor = point if abs(b-point["b"]) <= abs(b-trial["b"]) else trial
                result = _inverse_at(b, anchor, width=.06)
                if result is None or not _resolved_nonstationary(result, seed):
                    raise NumericalError("lost nonstationary inverse root while isolating A=Aeq")
                return result["A_offset"]

            try:
                cross = brentq(offset, *sorted([point["b"], trial["b"]]), xtol=1e-10)
                root = _inverse_at(cross, point, width=.06)
                if root is None:
                    raise NumericalError("inverse root did not re-resolve at A=Aeq")
                replays = [_inverse_replay(root, method) for method in ("DOP853", "Radau")]
                emit({"kind": "inverse_equilibrium_mean_crossing", "root": root, "replays": replays})
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                emit({"kind": "inverse_equilibrium_mean_crossing_unresolved", "error": str(exc),
                      "ends": [point, trial]})
        secant = (trial["A"]-point["A"])/(trial["b"]-point["b"])
        emit({"kind": "inverse_point", "target": target, "A_secant_per_b": secant, **trial})
        point = trial
        stop = "target"
        step = min(nominal, 1.35*step)
    else:
        stop = "step_budget"
    row = {"kind": "inverse_summary", "target": target, "accepted": accepted, "failed": failed,
           "status": stop, "mean_sign_flips": sign_flips, "initial": seed, "last": point}
    if verify:
        row["independent_replays"] = []
        for method in ("DOP853", "Radau"):
            try:
                row["independent_replays"].append(_inverse_replay(point, method))
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                row["independent_replays"].append({"method": method, "error": str(exc)})
    emit(row)
    return point, stop


def _refine_lead(mapping, left, right):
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


def follow(label, seed, start_parameter, target, mapping, emit, *, advance_size, safety, verify,
           stationarity_only=False):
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
        if not stationarity_only and (abs(offset) < safety or offset*initial["A_offset"] <= 0.):
            stop = "A_minus_Aeq_guard"
            step /= 2.
            if step < advance_size/512.:
                break
            continue
        predicted = point["b"] if secant is None else point["b"]+secant*(proposed-parameter)
        trial = _nearby(A, c, point, predicted)
        if trial is None or trial["stationary"] or (stationarity_only and not _resolved_nonstationary(trial, initial)):
            failures += 1
            stop = ("physical_speed_or_b_minus_beq_guard" if trial is not None and stationarity_only else
                    "stationary" if trial is not None else "contrast_root_lost_or_fold")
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
                      "independent_refinement": _refine_lead(mapping, last_signed, trial)})
            last_signed = trial
        if stationarity_only and trial["A_offset"]*point["A_offset"] < 0.:
            def offset(knob):
                a_value, c_value = mapping(knob)
                return a_value-_a_equilibrium(c_value)

            try:
                crossing = brentq(offset, *sorted([parameter, proposed]), xtol=1e-12)
                a_value, c_value = mapping(crossing)
                event = _nearby(a_value, c_value, point, predicted)
                if event is None or not _resolved_nonstationary(event, initial):
                    raise NumericalError("contrast root did not re-resolve at A=Aeq")
                replays = []
                for method in ("DOP853", "Radau"):
                    try:
                        replays.append(_independent_refit(event, method))
                    except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        replays.append({"verification_method": method, "error": str(exc)})
                emit({"kind": "equilibrium_mean_crossing", "branch": label, "parameter": crossing,
                      "point": event, "replays": replays})
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                emit({"kind": "equilibrium_mean_crossing_unresolved", "branch": label, "error": str(exc),
                      "ends": [point, trial]})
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
    parser.add_argument("--mode", choices=("windows", "full", "inverse", "inward"), default="windows")
    parser.add_argument("--near-c", type=float, default=.002)
    parser.add_argument("--A-guard", type=float, default=.005)
    parser.add_argument("--verify", action="store_true", help="tight independent anchored and unreset branch endpoint replays")
    parser.add_argument("--b-target", type=float, action="append", help="inverse continuation target, repeatable")
    parser.add_argument("--stationarity-only", action="store_true",
                        help="allow A=Aeq crossings while the physical speed and b−beq stay resolved")
    parser.add_argument("--taylor", type=int, default=0, metavar="DIGITS",
                        help="physical-coordinate Taylor replays on inverse mean brackets or a fixed b window")
    parser.add_argument("--point", type=float, nargs=4, metavar=("A", "C", "B", "RADIUS"),
                        help="scan one fixed (A, c) window for terminal contrast roots")
    parser.add_argument("--inverse-point", type=float, nargs=3, metavar=("B", "A", "RADIUS"),
                        help="scan a fixed b window in the original start and re-root A")
    parser.add_argument("--taylor-point", nargs=4, metavar=("B", "A", "A2", "B2"),
                        help="solve directly by physical Taylor propagation from one late inverse-chart seed")
    parser.add_argument("--taylor-target", action="append", metavar="B",
                        help="continue the same physical Taylor root to an increasing b target, repeatable")
    parser.add_argument("--taylor-check-digits", type=int, default=68,
                        help="precision for the closest mean gap or signed endpoints in direct Taylor mode; zero disables")
    parser.add_argument("--taylor-b-step", type=float, default=1., help="maximum b increment between Taylor roots")
    args = parser.parse_args()
    if not 1e-5 <= args.near_c < abs(_C0) or not 0 < args.A_guard < .1:
        parser.error("use near-c between 1e-5 and the named contrast, and a positive A guard below 0.1")
    if args.taylor and args.taylor < 25:
        parser.error("use at least 25 digits for physical Taylor verification")

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    if args.taylor_point:
        from decimal import Decimal, InvalidOperation

        anchor = dict(zip(("b", "A", "A2", "b2"), args.taylor_point))
        targets = args.taylor_target or ()
        digits = args.taylor or 48
        check = args.taylor_check_digits
        try:
            timeline = [Decimal(anchor["b"]), *map(Decimal, targets)]
            valid = (all(Decimal(value).is_finite() for value in anchor.values())
                     and all(value.is_finite() for value in timeline)
                     and all(left < right for left, right in zip(timeline, timeline[1:])))
        except InvalidOperation:
            valid = False
        if not valid or not (check == 0 or check > digits) or not 0 < args.taylor_b_step <= 2:
            parser.error("use finite increasing b targets, a b step in (0,2], and higher check precision or zero")
        taylor_path(anchor, targets, digits, check, args.taylor_b_step, emit)
        return

    if args.inverse_point:
        b, center, radius = args.inverse_point
        if not all(map(math.isfinite, args.inverse_point)) or radius <= 0.:
            parser.error("the inverse point window must be finite with positive radius")
        local = inverse_roots(b, center, radius, samples=9)
        if not local:
            emit({"kind": "inverse_point_window", "b": b, "A_center": center, "roots": []})
        for row in local:
            answer = {"kind": "inverse_point_window_root", **row}
            if args.verify:
                answer["independent_replays"] = [_inverse_replay(row, method) for method in ("DOP853", "Radau")]
            if args.taylor:
                answer["physical_taylor"] = _taylor_inverse(row, args.taylor)
            emit(answer)
        return

    if args.point:
        A, c, center, radius = args.point
        if not all(map(math.isfinite, args.point)) or radius <= 0.:
            parser.error("the point window must be finite with positive radius")
        local = roots(A, c, center, radius, samples=9)
        if not local:
            emit({"kind": "point_window", "A": A, "c": c, "b_center": center, "roots": []})
        for row in local:
            replays = []
            if args.verify:
                for method in ("DOP853", "Radau"):
                    try:
                        replays.append(_independent_refit(row, method))
                    except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        replays.append({"method": method, "error": str(exc)})
            emit({"kind": "point_window_root", **row, "independent_replays": replays})
        return

    items = roots(-1., _C0, 2.5, .5)
    if not items:
        raise NumericalError("unable to reproduce named contrast root")
    named = current = items[0]
    emit({"kind": "seed", "branch": "named", **named})
    if args.mode == "inward":
        final, status = follow("named-inward-A--1", named, math.log(abs(_C0)), math.log(args.near_c),
                               lambda parameter: (-1., -math.exp(parameter)), emit, advance_size=.14,
                               safety=args.A_guard, verify=args.verify, stationarity_only=args.stationarity_only)
        emit({"kind": "summary", "mode": "inward", "status": status, "last": final})
        return
    if args.mode == "inverse":
        inverse = inverse_roots(named["b"], named["A"], .06)
        if not inverse:
            raise NumericalError("unable to anchor the original root in the inverse chart")
        current = inverse[0]
        emit({"kind": "seed", "branch": "inverse", **current})
        for target in args.b_target or (4.5, 5., 6., 8., 12., 20.):
            current, status = follow_inverse(current, target, emit, verify=args.verify, safety=args.A_guard,
                                             taylor_digits=args.taylor, stationarity_only=args.stationarity_only)
            if status != "target":
                break
        emit({"kind": "summary", "mode": "inverse", "last": current})
        return
    named_anchors = [named]
    for A in _LEVELS[1:]:
        current, status = follow(f"named-A-{A:g}", current, current["A"], A, lambda parameter: (parameter, _C0),
                                 emit, advance_size=.20, safety=args.A_guard, verify=args.verify,
                                 stationarity_only=args.stationarity_only)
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
                   emit, advance_size=.22, safety=args.A_guard, verify=args.verify,
                   stationarity_only=args.stationarity_only)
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
