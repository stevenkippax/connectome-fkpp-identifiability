"""Search W_A-straddling Regime A paths for simultaneous work-level returns."""

import argparse
from collections import Counter
from functools import lru_cache
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import logit, sigmoid_difference, sigmoid_prime
from falsify_k2_level_continuation import NUMERICAL_FAILURES, _sign_brackets
from falsify_k2_regime_a import _POCKET_SEEDS, _curves, _normalize, _velocity_v
from falsify_k2_two_interval import averaged_field
from falsify_k2_work_slope import C7B, LEVEL, SETTINGS, _slope_metrics


LEVELS = ("Q", "tilde_Q")
FLOOR = .001


def _sampler(case, horizon, settings, original):
    setup, facts = _normalize(case, settings)
    if setup is None:
        return facts, None
    normalized, a, b, delta, z1 = setup
    r, s = normalized.rho1, normalized.rho2
    kappa = r / s
    curves = _curves(normalized, a, b, z1, horizon, settings, original)
    facts.update(method=settings.method, rtol=settings.rtol, atol=settings.atol, original=original)
    if original:
        actual_u, actual_v, dz, _ = curves(0.)
        facts["original_scan2_logit_gap"] = float(np.max(np.abs(dz)))
        if facts["original_scan2_logit_gap"] > 1e-9:
            raise ValueError("independent scan-2 match exceeds tolerance")
    else:
        actual_u = actual_v = z1
    vel_u, vel_v = _velocity_v(a, r, actual_u), _velocity_v(b, s, actual_v)
    facts["actual_scan2_target_pattern"] = bool(
        (delta + (1-kappa)*vel_v)[0] > 1e-9 and (delta + (1-kappa)*vel_v)[1] < -1e-9)
    if np.max(np.r_[vel_u, vel_v]) >= -1e-9:
        facts["screened"] = "outside_strict_decreasing_cone"
        return facts, None

    def measure(t):
        z, zv, _, gap = curves(t)
        values = _slope_metrics(normalized, b, z, zv, gap)
        potential_field = averaged_field(
            0., delta.reshape((2,) + (1,) * (z.ndim - 1)),
            sigmoid_difference(z[0], z[1]), sigmoid_prime(z), -np.tanh(z / 2), gap,
        )
        tilde = np.sum(potential_field * gap, axis=0)
        vel_u0, vel_uv, vel_vv = _velocity_v(a, r, z), _velocity_v(a, r, zv), _velocity_v(b, s, zv)
        with np.errstate(invalid="ignore", divide="ignore"):
            q_scale = values["Dbar_norm"] * values["gap"]
            tilde_scale = np.linalg.norm(potential_field, axis=0) * values["gap"]
            q_angle, tilde_angle = values["Q"] / q_scale, tilde / tilde_scale
        return {**values, "tilde_Q": tilde, "Q_angle": q_angle, "tilde_Q_angle": tilde_angle,
                "tilde_scale": tilde_scale, "Q_scale": q_scale,
                "tilde_identity_defect": tilde - (kappa*values["E2"] - values["E1"]),
                "W_A_u": delta[1]*vel_u0[0] - delta[0]*vel_u0[1],
                "W_A_v": delta[1]*vel_uv[0] - delta[0]*vel_uv[1],
                "g_small": delta[1] + (1-kappa)*vel_vv[1]}

    return facts, measure


def _opposite(a, b, floor):
    return ((a > floor) & (b < -floor)) | ((a < -floor) & (b > floor))


def _straddles(values):
    return _opposite(values["W_A_u"], values["W_A_v"], 1e-12)


def _usable(values):
    return ((values["gap"] > 1e-8) & (values["wall_distance"] > 1e-6)
            & (values["Q_scale"] > 1e-16) & (values["tilde_scale"] > 1e-16))


def _root(measure, field, bracket, *, required_direction=None):
    companion = LEVELS[1] if field == LEVELS[0] else LEVELS[0]
    left, right = [float(measure(t)[field]) for t in bracket]
    if not _opposite(left, right, 1e-17):
        raise ValueError(f"original {field} values do not bracket a resolved sign change")
    direction = "up" if right > 0. else "down"
    if required_direction and direction != required_direction:
        raise ValueError("crossing direction changed")
    tau = brentq(lambda t: measure(t)[field], *bracket, xtol=5e-13)
    values = measure(tau)
    if not (_straddles(values) and _usable(values)):
        raise ValueError("crossing is outside the resolved W_A-straddling sector")
    keys = (*LEVELS, "Q_angle", "tilde_Q_angle", "E1", "E2", "J_u", "J_v", "M", "gap",
            "wall_distance", "W_A_u", "W_A_v", "g_small", "tilde_identity_defect")
    if not all(np.isfinite(values[key]) for key in keys):
        raise ValueError("nonfinite crossing")
    return {**{key: float(values[key]) for key in keys}, "tau": float(tau), "bracket": bracket,
            "direction": direction, "field": field, "root_bracket_values": [left, right],
            "companion": companion, "companion_angle": float(values[companion + "_angle"])}


def _upward_g(measure, time, facts):
    if not facts["actual_scan2_target_pattern"]:
        return []
    t = np.r_[0., time]
    g = measure(t)["g_small"]
    return [float(brentq(lambda x: measure(x)["g_small"], l, r, xtol=5e-13))
            for l, r in _sign_brackets(t, g, 1e-10) if measure(l)["g_small"] < 0.]


def _time_grid(horizon, samples):
    return np.unique(np.r_[np.geomspace(FLOOR, horizon, samples),
                           np.linspace(FLOOR, min(horizon, 4.), samples // 2)])


def scout(case, horizon, samples):
    facts, measure = _sampler(case, horizon, SETTINGS[0], False)
    if measure is None:
        return facts
    time = _time_grid(horizon, samples)
    values = measure(time)
    knots = [FLOOR, horizon]
    for field in ("W_A_u", "W_A_v"):
        knots.extend(float(brentq(lambda x: measure(x)[field], l, r, xtol=5e-13))
                     for l, r in _sign_brackets(time, values[field], 1e-12))
    knots = sorted(set(knots))
    g_up = _upward_g(measure, time, facts)
    events, windows, usable_samples, after_samples, sampled_nearest = [], [], 0, 0, {}
    for left, right in zip(knots, knots[1:]):
        if not _straddles(measure((left + right) / 2)):
            continue
        fractions = np.r_[1e-5, .001, np.linspace(0., 1., 13)[1:-1], .999, 1-1e-5]
        inside = np.unique(np.r_[left + (right - left) * fractions, time[(time > left) & (time < right)]])
        local = measure(inside)
        usable = _straddles(local) & _usable(local)
        usable_samples += int(np.count_nonzero(usable))
        strata = {"straddle": usable}
        if g_up:
            strata["straddle_g_up_pair"] = usable
            strata["straddle_after_g_up"] = usable & (inside > g_up[0])
            after_samples += int(np.count_nonzero(strata["straddle_after_g_up"]))
        defects = np.maximum(np.abs(local["Q_angle"]), np.abs(local["tilde_Q_angle"]))
        for sector, eligible in strata.items():
            if not np.any(eligible):
                continue
            index = np.argmin(np.where(eligible, defects, np.inf))
            candidate = {"tau": float(inside[index]), "max_abs_angle": float(defects[index])}
            if sector not in sampled_nearest or candidate["max_abs_angle"] < sampled_nearest[sector]["max_abs_angle"]:
                sampled_nearest[sector] = candidate
        windows.append([left, right])
        for field in LEVELS:
            for bracket in _sign_brackets(inside[usable], local[field][usable], 1e-17):
                try:
                    root = _root(measure, field, bracket)
                except NUMERICAL_FAILURES:
                    continue
                root.update(g_up_pair=bool(g_up), after_g_up=bool(g_up and root["tau"] > g_up[0]))
                events.append(root)
    return {**facts, "g_up": g_up, "straddle_windows": windows, "usable_straddle_samples": usable_samples,
            "after_g_up_samples": after_samples, "events": events, "sampled_nearest": sampled_nearest}


def _replays(case, event, horizon, samples):
    reports = []
    for settings in SETTINGS:
        try:
            facts, measure = _sampler(case, horizon, settings, True)
            if measure is None:
                raise ValueError(facts["screened"])
            row = _root(measure, event["field"], event["bracket"], required_direction=event["direction"])
            g_up = _upward_g(measure, _time_grid(horizon, samples), facts)
            report = {**row, **{key: facts[key] for key in ("method", "rtol", "atol", "original_scan2_logit_gap")}}
            report.update(g_up=g_up, after_g_up=bool(g_up and row["tau"] > g_up[0]))
            reports.append(report)
        except NUMERICAL_FAILURES as error:
            reports.append({"method": settings.method, "error": str(error)})
    return reports


def _parameter_sweep(case, event, step, horizon, samples):
    """Follow one time crossing in alpha1[1], retaining a common time bracket."""
    tau = event["tau"]
    width = max(.002, min(.18*tau, .5))
    bracket = (max(FLOOR, tau - width), min(horizon, tau + width))

    def trial(offset):
        a0, a1 = case.alpha1
        return case._replace(alpha1=(a0, a1 + offset))

    @lru_cache(maxsize=512)
    def evaluate(offset, settings, original):
        facts, measure = _sampler(trial(offset), horizon, settings, original)
        if measure is None:
            raise ValueError(facts["screened"])
        time = np.linspace(*bracket, 13)
        if len(_sign_brackets(time, measure(time)[event["field"]], 1e-17)) != 1:
            raise ValueError("unresolved or multiple events in the shared time bracket")
        root = _root(measure, event["field"], bracket, required_direction=event["direction"])
        g_up = _upward_g(measure, _time_grid(horizon, samples), facts)
        if not g_up or (event["after_g_up"] and root["tau"] <= g_up[0]):
            raise ValueError("upward g_small sector did not persist")
        return {**root, "chart": [facts["reflected"], facts["node_order"]], "delta": facts["delta"], "g_up": g_up}

    offsets = (-step, -.5*step, 0., .5*step, step)
    rows = []
    for offset in offsets:
        try:
            rows.append(evaluate(offset, SETTINGS[0], False))
        except NUMERICAL_FAILURES:
            rows.append(None)
    center = rows[2]
    result = {"case": case._asdict(), "reference": event, "axis": "alpha1[1]", "offsets": offsets,
              "shared_time_bracket": bracket, "scout": rows, "brackets": []}
    if center is None or abs(center["tau"] - tau) > 2e-5:
        return result
    for i, (left, right) in enumerate(zip(rows, rows[1:])):
        if left is None or right is None or left["chart"] != center["chart"] or right["chart"] != center["chart"]:
            continue
        if not _opposite(left["companion_angle"], right["companion_angle"], 1e-8):
            continue
        span = (offsets[i], offsets[i + 1])
        checks = []
        for settings in SETTINGS:
            try:
                def at(offset):
                    root = evaluate(offset, settings, True)
                    if root["chart"] != center["chart"]:
                        raise ValueError("normalization chart changed inside parameter bracket")
                    return root
                endpoints = [at(t) for t in span]
                if not _opposite(*(p["companion_angle"] for p in endpoints), 1e-8):
                    raise ValueError("independent original trajectories do not retain the parameter signs")
                zero = float(brentq(lambda x: at(x)["companion_angle"], *span, xtol=1e-11))
                refined = at(zero)
                if abs(refined["companion_angle"]) > 1e-7:
                    raise ValueError("companion level remains resolved away from zero")
                checks.append({"method": settings.method, "offset": zero, "root": refined,
                               "endpoints": endpoints, "case": trial(zero)._asdict()})
            except NUMERICAL_FAILURES as error:
                checks.append({"method": settings.method, "error": str(error)})
        matched = (all("error" not in row for row in checks)
                   and _opposite(checks[0]["endpoints"][0]["companion_angle"],
                                 checks[1]["endpoints"][1]["companion_angle"], 1e-8)
                   and abs(checks[0]["offset"] - checks[1]["offset"]) < 1e-6
                   and abs(checks[0]["root"]["tau"] - checks[1]["root"]["tau"]) < 2e-5)
        result["brackets"].append({"offset_bracket": span, "verified_numeric_double_level": bool(matched),
                                   "original_replays": checks})
    return result


def _cases(paths, include_references):
    if include_references:
        yield from (LEVEL, C7B, *_POCKET_SEEDS)
    for path in paths:
        with open(path) as stream:
            for line in stream:
                row = json.loads(line)
                if "case" in row:
                    yield AttackCase(**row["case"])


def _replay_sample(case, tau, horizon, samples):
    rows = []
    for settings in SETTINGS:
        try:
            facts, measure = _sampler(case, horizon, settings, True)
            if measure is None:
                raise ValueError(facts["screened"])
            value = measure(tau)
            if not (_straddles(value) and _usable(value)):
                raise ValueError("sample does not remain in the resolved W_A-straddling sector")
            keys = ("Q", "tilde_Q", "Q_angle", "tilde_Q_angle", "E1", "E2", "J_u", "J_v", "gap", "W_A_u", "W_A_v")
            if not all(np.isfinite(value[key]) for key in keys):
                raise ValueError("nonfinite sample")
            rows.append({"method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                         "g_up": _upward_g(measure, _time_grid(horizon, samples), facts),
                         **{key: float(value[key]) for key in keys}})
        except NUMERICAL_FAILURES as error:
            rows.append({"method": settings.method, "error": str(error)})
    return rows


def _replay_scout(path, horizon, samples, target, emit):
    """Replay saved post-forcing candidates, with interior times as a fallback."""
    candidates, midpoints = [], []
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            candidate = row.get("sampled_nearest", {}).get("straddle_after_g_up")
            if row.get("stage") != "eligible" or candidate is None or not row.get("g_up"):
                continue
            case = AttackCase(**row["case"])
            chart = AttackCase(**row.get("normalized_case", row["case"]))
            # Treat particle-hole and node reflections of a saved control as one case.
            case_key = (chart.rho1, chart.rho2, *chart.alpha1, *(round(x, 14) for x in chart.u0))
            candidates.append((candidate["max_abs_angle"], case, case_key, candidate["tau"], "saved-nearest"))
            for left, right in row["straddle_windows"]:
                lower, upper = max(left, row["g_up"][0]), min(right, horizon)
                if lower < upper:
                    midpoints.append((candidate["max_abs_angle"], case, case_key, (lower + upper) / 2, "window-midpoint"))

    seen, accepted_cases = set(), set()
    verified, attempted = [], 0
    for group in (candidates, midpoints):
        for scout_distance, case, case_key, tau, source in sorted(group, key=lambda entry: entry[0]):
            if case_key in accepted_cases or (case_key, tau) in seen or not FLOOR <= tau <= horizon:
                continue
            seen.add((case_key, tau))
            attempted += 1
            replays = _replay_sample(case, tau, horizon, samples)
            issues = [f"{row['method']}: {row['error']}" for row in replays if "error" in row]
            if not issues:
                if any(not row["g_up"] or tau <= row["g_up"][0] for row in replays):
                    issues.append("post-upward forcing sector not reproduced")
                for key in ("W_A_u", "W_A_v"):
                    a, b = (row[key] for row in replays)
                    if a * b <= 0. or min(abs(a), abs(b)) <= 4 * abs(a - b):
                        issues.append(f"{key} sign is unresolved across solvers")
                if any(abs(replays[0][key] - replays[1][key]) > 1e-6 for key in ("Q_angle", "tilde_Q_angle")):
                    issues.append("joint distances do not agree across solvers")
            result = {"stage": "scout-sample-replay", "case": case._asdict(), "tau": tau,
                      "source": source, "saved_case_nearest_distance": scout_distance,
                      "verified": not issues, "issues": issues, "original_replays": replays}
            if not issues:
                result["verified_joint_distance_upper"] = max(abs(row[key]) for row in replays
                                                               for key in ("Q_angle", "tilde_Q_angle"))
                verified.append(result)
                accepted_cases.add(case_key)
            emit(result)
            if len(verified) >= target:
                break
        if len(verified) >= target:
            break
    emit({"stage": "scout-replay-summary", "saved_post_up_rows": len(candidates), "attempted": attempted,
          "verified": len(verified), "target": target,
          "smallest_verified": min(verified, key=lambda row: row["verified_joint_distance_upper"], default=None)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", default=[], help="geometry or tuned Regime A JSONL")
    parser.add_argument("--replay-scout", metavar="PATH", help="replay saved post-g_small scout samples without a resweep")
    parser.add_argument("--horizon", type=float, default=36.)
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--replay", type=int, default=2, help="finalists per sector, level and direction")
    parser.add_argument("--sweep", type=int, default=1, help="local alpha1[1] sweeps per level and direction")
    parser.add_argument("--step", type=float, default=.025)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-reference-cases", action="store_true")
    args = parser.parse_args()
    if not (.002 <= args.horizon <= 1000 and args.samples >= 24 and args.replay >= 0
            and args.sweep >= 0 and args.step > 0. and (args.limit is None or args.limit >= 1)):
        parser.error("invalid sampling, horizon, or replay budget")

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.replay_scout:
        if args.replay < 1 or args.input:
            parser.error("--replay-scout requires at least one replay and no new --input")
        _replay_scout(args.replay_scout, args.horizon, args.samples, args.replay, emit)
        return

    counts, finalists, sample_minima, seen = Counter(), {}, {}, set()
    for case in _cases(args.input, not args.no_reference_cases):
        key = (case.rho1, case.rho2, tuple(case.alpha1), tuple(case.u0))
        if key in seen:
            continue
        seen.add(key)
        if args.limit is not None and counts["attempted"] >= args.limit:
            break
        counts["attempted"] += 1
        try:
            row = scout(case, args.horizon, args.samples)
        except NUMERICAL_FAILURES as error:
            counts["failed_fit_or_solver"] += 1
            emit({"stage": "scout-error", "case": case._asdict(), "error": str(error)})
            continue
        counts["fit"] += 1
        if "screened" in row:
            counts[row["screened"]] += 1
            continue
        counts["strict_decreasing_same_sign"] += 1
        counts["g_up_pairs"] += bool(row["g_up"])
        counts["straddle_pairs"] += bool(row["straddle_windows"])
        counts["usable_straddle_pairs"] += bool(row["usable_straddle_samples"])
        counts["straddle_and_g_up_pairs"] += bool(row["usable_straddle_samples"] and row["g_up"])
        counts["straddle_after_g_up_pairs"] += bool(row["after_g_up_samples"])
        counts["straddle_after_g_up_samples"] += row["after_g_up_samples"]
        counts["usable_straddle_samples"] += row["usable_straddle_samples"]
        for sector, nearest in row["sampled_nearest"].items():
            if sector not in sample_minima or nearest["max_abs_angle"] < sample_minima[sector]["max_abs_angle"]:
                sample_minima[sector] = {**nearest, "case": case._asdict()}
        for event in row["events"]:
            sectors = ["straddle"]
            if event["g_up_pair"]:
                sectors.append("straddle_g_up_pair")
            if event["after_g_up"]:
                sectors.append("straddle_after_g_up")
            for sector in sectors:
                label = "/".join((sector, event["field"], event["direction"]))
                counts[label] += 1
                finalists.setdefault(label, []).append((case, event))
        emit({"stage": "eligible", **row})
    emit({"stage": "summary", "counts": dict(counts), "scout_sample_minima": sample_minima})
    if args.replay:
        for sector, candidate in sample_minima.items():
            checks = _replay_sample(AttackCase(**candidate["case"]), candidate["tau"], args.horizon, args.samples)
            agreed = (all("error" not in row for row in checks)
                      and (sector == "straddle" or all(row["g_up"] for row in checks))
                      and (sector != "straddle_after_g_up" or all(candidate["tau"] > row["g_up"][0] for row in checks))
                      and all(abs(checks[0][key] - checks[1][key]) <= 1e-6 for key in ("Q_angle", "tilde_Q_angle")))
            emit({"stage": "sample-replay", "sector": sector, "verified": bool(agreed),
                  "candidate": candidate, "original_replays": checks})

    replays, swept = {}, Counter()
    for label, events in sorted(finalists.items()):
        sector = label.split("/")[0]
        verified = 0
        for case, event in sorted(events, key=lambda entry: abs(entry[1]["companion_angle"])):
            if verified >= args.replay:
                break
            key = (case.name, case.rho1, case.rho2, tuple(case.alpha1), tuple(case.u0), event["field"], event["tau"])
            if key not in replays:
                replays[key] = _replays(case, event, args.horizon, args.samples)
            checks = replays[key]
            agreed = (all("error" not in row for row in checks)
                      and (sector == "straddle" or all(row["g_up"] for row in checks))
                      and (sector != "straddle_after_g_up" or all(row["after_g_up"] for row in checks))
                      and abs(checks[0]["tau"] - checks[1]["tau"]) <= 2e-5
                      and abs(checks[0]["companion_angle"] - checks[1]["companion_angle"]) <= 1e-6)
            emit({"stage": "replay", "sector": label, "verified": bool(agreed), "case": case._asdict(),
                  "candidate": event, "original_replays": checks})
            if agreed:
                verified += 1
                stratum = (event["field"], event["direction"])
                if sector != "straddle" and swept[stratum] < args.sweep and swept[key] == 0:
                    swept[stratum] += 1
                    swept[key] += 1
                    emit({"stage": "parameter-sweep", **_parameter_sweep(case, event, args.step, args.horizon, args.samples)})


if __name__ == "__main__":
    main()
