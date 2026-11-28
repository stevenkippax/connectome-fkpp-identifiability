"""Search the first decreasing Regime A phase return for a negative original-clock lag."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_async_intersections import _solver_agreement, _trajectory_callbacks, _verify, find_async_intersections
from falsify_k2_cases import AttackCase
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import (
    NumericalError, SolverSettings, f, initial_velocity, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow,
)
from falsify_k2_ratio_clock import REFERENCE, _fixed_scan2
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


SETTINGS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
STATE_ATOL = 1e-11
ANGLE_FLOOR = 1e-6
CLOCK_FLOOR = .001
W_FLOOR = 1e-10
FAILURES = (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError)
SEEDS = (
    REFERENCE,
    AttackCase("return-neighborhood-194", .17829923879302936, .5102782270931469,
               (-.8568570183270084, .246846393313314), (.48504630876209576, .8889758343825696), 8.),
    AttackCase("directed-return-18", .025, .45, (-.1168325879555033, .0316923423737926),
               (.32063843331840997, .8144852213185493), 20.),
    AttackCase("directed-return-30", .001, .03, (-.004673303518220132, .001267693694951704),
               (.30837509069607866, .8072374597928514), 100.),
    AttackCase("directed-return-100", .001, .1, (-.004673303518220132, .0012870507090565694),
               (.30837509220560416, .8072344432479274), 18.),
    AttackCase("directed-return-1000", .001, 1., (-.004673303518220132, .0012901478313133482),
               (.30837509244712935, .8072339605974098), 5.),
    AttackCase("mixed-control", .035, .13, (.65, -.9), (.28, .69), 12.),
)


def designs(seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        anchor = SEEDS[index % (len(SEEDS) - 1)]
        if index % 3 == 0:
            r = max(.001, anchor.rho1 * np.exp(rng.uniform(-.45, .45)))
            s = r + (anchor.rho2 - anchor.rho1) * np.exp(rng.uniform(-.68, .68))
            a = np.array(anchor.alpha1) + anchor.rho1 * rng.uniform(-.85, .85, 2)
            x = sigmoid(logit(anchor.u0) + rng.uniform(-.40, .40, 2))
            yield AttackCase(f"return-perturb-{index:03d}", float(r), float(s),
                             tuple(a.tolist()), tuple(x.tolist()), anchor.tau)
            continue
        # Change the two velocities independently in the common scan state.
        # Sampling both sides of the reference slope also changes the loop orientation.
        ratio = (2., 3.5, 8., 18., 30., 100., 300., 1000.)[(index // 3) % 8]
        r = .001 if ratio >= 30 else min(.16, .45 / ratio)
        s = r * ratio
        if index % 3 == 1:
            state = sigmoid(logit((.3079, .8069)) + rng.uniform(-.65, .65, 2))
            slope = rng.uniform(.88, 1.52)
            direction = np.array([-.497, -.302 * slope])
        else:
            state = np.array([rng.uniform(.22, .74), rng.uniform(.26, .89)])
            direction = -np.exp(rng.uniform(-1.75, .15, 2))
        duration = min(120., max(5. / s, 4.))
        try:
            yield _fixed_scan2(f"scan2-{ratio:g}-{index:03d}", r, s, state, direction, duration)
        except FAILURES:
            continue


def _geometry_cases(path, horizon, counts):
    candidates = []
    seen = set()
    with Path(path).open() as records:
        for line in records:
            row = json.loads(line)
            if row.get("kind") != "case":
                continue
            counts["geometry_records"] += 1
            if "normalized_case" not in row:
                continue
            delta = row["delta"]
            u, v = row["scan2_logit_velocity_u"], row["scan2_logit_velocity_v"]
            if not (delta[0] - delta[1] > 1e-9 and delta[1] > 1e-9 and max(*u, *v) < -1e-9):
                continue
            counts["geometry_aligned"] += 1
            if delta[1] * u[0] - delta[0] * u[1] <= W_FLOOR:
                continue
            counts["geometry_positive_departure"] += 1
            case = AttackCase(**row["case"])
            key = (case.rho1, case.rho2, tuple(case.alpha1), tuple(case.u0))
            if key in seen:
                continue
            seen.add(key)
            upward = min((event["tau"] for event in row.get("upward_events", [])), default=None)
            counts["geometry_with_g_small_upward"] += upward is not None
            candidates.append((case._replace(tau=horizon), upward))
    return sorted(candidates, key=lambda item: float("inf") if item[1] is None else item[1])


def _original_paths(case, settings, control):
    match, shot, _, _ = shoot(case, settings, False)
    raw_a, raw_b = np.asarray(case.alpha1), shot.alpha
    r, s = case.rho1, case.rho2
    if np.max(abs(raw_b)) > 50:
        raise NumericalError("fitted growth exceeds the original rate box")
    raw_delta = r / s * raw_b - raw_a
    same_sign = min(abs(raw_delta)) > 1e-9 and raw_delta[0] * raw_delta[1] > 0
    direction = -1 if same_sign and raw_delta[0] < 0 else 1
    order = [1, 0] if same_sign and direction * raw_delta[1] > direction * raw_delta[0] else [0, 1]
    a, b, delta, z1 = [direction * vector[order] for vector in (raw_a, raw_b, raw_delta, match.z)]
    cone_u, cone_v = initial_velocity(r, a, z1), initial_velocity(s, b, z1)
    strict_order = same_sign and delta[0] - delta[1] > 1e-9
    decreasing = max(np.r_[cone_u, cone_v]) < -1e-9
    base = a - r * f(z1)
    w_start = float(delta[1] * base[0] - delta[0] * base[1])
    meta = {
        "case": case._asdict(), "alpha2": raw_b.tolist(), "normalized_alpha1": a.tolist(), "normalized_alpha2": b.tolist(),
        "normalized_u0": sigmoid(direction * logit(case.u0)[order]).tolist(),
        "node_order": order, "reflected": direction < 0, "delta": delta.tolist(), "strict_delta_order": bool(strict_order),
        "scan2_decreasing": bool(decreasing), "scan2_W_A": w_start,
        "scan2_velocity_u": cone_u.tolist(), "scan2_velocity_v": cone_v.tolist(),
        "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
    }
    if not decreasing and not control:
        return None, meta
    start = logit(case.u0)
    flows = [solve_flow(rho, rate, start, 1. + case.tau, settings, dense_output=True)
             for rho, rate in ((r, raw_a), (s, raw_b))]
    paths = tuple(lambda t, flow=flow: direction * flow.at(1. + t)[order] for flow in flows)
    velocities = tuple(lambda t, path=path, rate=rate, rho=rho: initial_velocity(rho, rate, path(t))
                       for path, rate, rho in zip(paths, (a, b), (r, s)))
    actual_velocities = [velocity(0.) for velocity in velocities]
    meta.update(actual_methods=[flow.method for flow in flows],
                scan2_logit_defect=float(np.max(abs(flows[0].at(1.) - flows[1].at(1.)))),
                scan2_state=sigmoid(z1).tolist(),
                scan2_independent_decreasing=bool(np.max(actual_velocities) < -1e-9))
    return (*paths, *velocities), meta


def _negative_w_controls(callbacks, info, horizon, samples):
    time = np.unique(np.r_[np.geomspace(CLOCK_FLOOR, horizon, samples), np.linspace(CLOCK_FLOOR, horizon, samples)])
    a = np.asarray(info["normalized_alpha1"])[:, None]
    b = np.asarray(info["normalized_alpha2"])[:, None]
    r, s = info["case"]["rho1"], info["case"]["rho2"]
    delta = info["delta"]
    checks = []
    for path, rate, rho in zip(callbacks[:2], (a, b), (r, s)):
        z = path(time)
        diffusion = np.column_stack([f(column) for column in z.T])
        base = a - r * diffusion
        w = delta[1] * base[0] - delta[0] * base[1]
        physical_velocity = sigmoid_prime(z) * (rate - rho * diffusion)
        wall = np.min(sigmoid(-abs(z)), axis=0)
        eligible = np.flatnonzero((wall > 1e-7) & (np.max(physical_velocity, axis=0) < -1e-9))
        negative = eligible[w[eligible] < -W_FLOOR]

        def point(i):
            return {"tau": float(time[i]), "W_A": float(w[i]), "state": sigmoid(z[:, i]).tolist(),
                    "wall_margin": float(wall[i]), "physical_velocity": physical_velocity[:, i].tolist()}

        checks.append({"eligible_samples": int(len(eligible)), "negative_samples": int(len(negative)),
                       "first_negative": point(negative[0]) if len(negative) else None,
                       "minimum": point(eligible[np.argmin(w[eligible])]) if len(eligible) else None})
    return checks


def _first_return(callbacks, info, horizon, samples, *, detailed=False):
    paths, physical, origins, gap, tangent = _trajectory_callbacks(*callbacks, logits=True)
    grid = np.unique(np.r_[0., np.linspace(0., horizon, samples), np.geomspace(1e-8, horizon, samples)])
    charts = [_inverse_chart(path, -1, grid, path(grid), 1) for path in paths]
    if any(chart is None for chart in charts):
        return {"status": "unresolved graph", "first_return": None}
    u, v = charts
    low, high = max(u[0][0], v[0][0]), min(u[0][-1], v[0][-1])
    if high - low < 1e-7:
        return {"status": "insufficient overlap", "first_return": None}

    def probe(position):
        t_u, z_u = u[2](position)
        t_v, z_v = v[2](position)
        return float(sigmoid_difference(z_v, z_u)), t_u, t_v

    fractions = np.unique(np.r_[np.geomspace(1e-9, .09, samples // 2),
                                np.linspace(.002, .998, samples), 1. - np.geomspace(1e-7, .025, samples // 3)])
    floor = max(4 * STATE_ATOL, 8 * float(np.max(abs(origins[1] - origins[0]))))
    prior = first = None
    signs = Counter()
    departure = np.sign(info["scan2_W_A"])
    exact_end = None
    interior = []
    local_minimum = first_negative = None

    def guarded_point(position, val, tu, tv):
        states = np.array([path(t) for path, t in zip(physical, (tu, tv))])
        jac = tangent((tu, tv))
        wall = float(np.min(np.minimum(states, 1 - states)))
        speed = float(np.min(np.abs(jac)))
        if (min(tu, tv) < CLOCK_FLOOR or wall <= 1e-7 or speed <= 1e-9
                or np.max(np.r_[jac[:, 0], -jac[:, 1]]) >= -1e-9
                or np.min(np.max(abs(states - origins), axis=1)) <= 32 * STATE_ATOL):
            return None
        return {"chart_coordinate": float(position), "fixed_node1": float(sigmoid(-position)),
                "phase_gap": val, "t_u": float(tu), "t_v": float(tv),
                "wall_margin": wall, "minimum_component_speed": speed}

    for fraction in fractions:
        position = low + (high - low) * fraction
        val, tu, tv = probe(position)
        if detailed and .001 <= fraction <= .999:
            point = guarded_point(position, val, tu, tv)
            if point is not None:
                interior.append(point)
                if first_negative is None and signs["positive"] and val < -floor:
                    first_negative = point
                if local_minimum is None and len(interior) >= 3:
                    left, middle, right = interior[-3:]
                    if middle["phase_gap"] < min(left["phase_gap"], right["phase_gap"]) - floor:
                        optimum = minimize_scalar(lambda x: probe(x)[0], method="bounded",
                                                  bounds=(left["chart_coordinate"], right["chart_coordinate"]),
                                                  options={"xatol": 1e-11})
                        local_minimum = guarded_point(optimum.x, *probe(optimum.x))
        if min(tu, tv) <= 0. or abs(val) <= floor:
            continue
        sign = "positive" if val > 0. else "negative"
        signs[sign] += 1
        if first is None:
            first = (float(position), val, tu, tv)
        if prior is not None and val * prior[1] < 0.:
            edge = (prior[0], float(position))
            root = brentq(lambda z: probe(z)[0], *edge, xtol=6e-14)
            _, t_u, t_v = probe(root)
            event, reason = _verify(np.array([t_u, t_v]), horizon, physical, gap, tangent, origins,
                                    STATE_ATOL, 1e-7, ANGLE_FLOOR, 1e-8)
            exact_end = {"phase_bracket": [prior[1], val],
                         "coordinate1_bracket": [float(sigmoid(-x)) for x in edge],
                         "verified": event is not None, "failure": reason, "candidate_times": [t_u, t_v]}
            if event is not None:
                fu, fv = callbacks[2](t_u), callbacks[3](t_v)
                phase_numerator = float(fv[0] * fu[1] - fu[0] * fv[1])
                state = paths[0](t_u)
                delta = info["delta"]
                base = np.asarray(info["normalized_alpha1"]) - info["case"]["rho1"] * f(state)
                w_end = float(delta[1] * base[0] - delta[0] * base[1])
                decreasing = np.max(np.r_[fu, fv]) < -1e-9
                departed = first[1] * departure > 0.
                target = (info["strict_delta_order"] and info["scan2_independent_decreasing"]
                          and decreasing and info["scan2_W_A"] > W_FLOOR and departed
                          and prior[1] > 0. > val and phase_numerator > 0. and w_end < 0.
                          and min(event["elapsed_bounds_u"][0], event["elapsed_bounds_v"][0]) >= CLOCK_FLOOR)
                event.update(exact_end, target=bool(target), return_velocity_u=fu.tolist(),
                             return_velocity_v=fv.tolist(), return_W_A=w_end,
                             phase_slope_numerator=phase_numerator,
                             phase_slope=phase_numerator / float(fu[1] * fv[1]),
                             matches_scan2_departure=bool(departed))
                exact_end = event
            break
        prior = (float(position), val)
    details = {"guarded_interior_samples": len(interior), "first_local_phase_minimum": local_minimum,
               "lowest_guarded_interior_phase": min(interior, key=lambda point: point["phase_gap"], default=None),
               "first_guarded_negative_phase_after_positive": first_negative}
    return {"status": "first return" if exact_end and exact_end["verified"] else "no verified first return",
            "resolved_phase_samples": dict(signs), "first_resolved_phase": first,
            "opposite_endpoint_before_return": bool(first is not None and first[1] * departure < 0.),
            "first_return": exact_end, **(details if detailed else {})}


def _lag_sign(event):
    lo, hi = event["clock_lag_bounds"]
    return "negative" if hi < 0. else "positive" if lo > 0. else "indeterminate"


def evaluate(case, settings, samples, *, control=False, require_w_reversal=False):
    callbacks, info = _original_paths(case, settings, control)
    if info["scan2_decreasing"] and info["scan2_independent_decreasing"]:
        if not require_w_reversal:
            return {**info, **_first_return(callbacks, info, case.tau, samples)}
        if not info["strict_delta_order"] or info["scan2_W_A"] <= W_FLOOR:
            return {**info, "status": "refitted positive departure failed", "first_return": None}
        checks = _negative_w_controls(callbacks, info, case.tau, samples)
        if not all(row["negative_samples"] for row in checks):
            return {**info, "status": "W_A reversal absent on at least one path", "W_A_controls": checks,
                    "first_return": None}
        return {**info, "W_A_controls": checks, **_first_return(callbacks, info, case.tau, samples, detailed=True)}
    if control:
        general = find_async_intersections(*callbacks, case.tau, samples=max(32, samples), state_atol=STATE_ATOL)
        first = next(iter(general["intersections"]), None)
        if first is not None:
            first.update(verified=True, target=False)
        return {**info, "status": "other orientation control", "first_return": first}
    return {**info, "status": "outside decreasing chart", "first_return": None}


def _replay(case, samples, reference, control, require_w_reversal):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(evaluate(case, settings, samples, control=control, require_w_reversal=require_w_reversal))
        except FAILURES as exc:
            rows.append({"method": settings.method, "error": str(exc)})
    events = [row.get("first_return") for row in rows]
    agreement = (all(event and event.get("verified") for event in events)
                 and _solver_agreement(*events) and all(_solver_agreement(reference, event) for event in events))
    sign = _lag_sign(reference)
    same_class = (agreement and all(event["target"] == reference["target"]
                                   and _lag_sign(event) == sign for event in events))
    return {"agrees_with_scout": bool(same_class), "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--count", type=int, default=72, help="targeted variations in addition to stored controls")
    parser.add_argument("--samples", type=int, default=58)
    parser.add_argument("--verify", type=int, default=2)
    parser.add_argument("--case", action="append", default=[], help="explicit original AttackCase JSON")
    parser.add_argument("--geometry", help="reuse fitted geometry JSONL as positive-departure seeds")
    parser.add_argument("--geometry-horizon", type=float, default=100.)
    parser.add_argument("--geometry-limit", type=int, help="limit selected positive-departure seeds for a focused run")
    args = parser.parse_args()
    if not (0 <= args.count <= 2048 and 24 <= args.samples <= 500 and 1 <= args.verify <= 20):
        parser.error("invalid search or replay budget")
    if args.geometry and args.case:
        parser.error("choose either geometry input or explicit cases")
    if not CLOCK_FLOOR < args.geometry_horizon <= 1000 or (args.geometry_limit is not None and args.geometry_limit < 1):
        parser.error("invalid geometry horizon or candidate limit")

    def collect(case, control, require_w_reversal=False, upward=None):
        counts["attempted"] += 1
        try:
            row = evaluate(case, SETTINGS[0], args.samples, control=control, require_w_reversal=require_w_reversal)
        except FAILURES as exc:
            counts["solver_or_shot_failure"] += 1
            emit({"stage": "error", "case": case._asdict(), "error": str(exc)})
            return
        counts[row["status"]] += 1
        counts["aligned_and_W_A_positive"] += bool(row["strict_delta_order"] and row["scan2_decreasing"]
                                                    and row["scan2_W_A"] > W_FLOOR)
        if require_w_reversal:
            row["stored_g_small_upward_tau"] = upward
            checks = row.get("W_A_controls")
            if checks:
                counts["geometry_W_controls_evaluated"] += 1
                counts["geometry_W_negative_u"] += checks[0]["negative_samples"] > 0
                counts["geometry_W_negative_v"] += checks[1]["negative_samples"] > 0
                counts["geometry_W_negative_both"] += all(check["negative_samples"] for check in checks)
                if all(check["minimum"] for check in checks):
                    w_candidates.append((max(check["minimum"]["W_A"] for check in checks),
                                         case, checks))
            phase = row.get("lowest_guarded_interior_phase")
            if phase:
                phase_candidates.append((phase["phase_gap"], case, phase))
                counts["geometry_with_guarded_phase"] += 1
                counts["geometry_with_guarded_negative_phase"] += bool(row["first_guarded_negative_phase_after_positive"])
        event = row["first_return"]
        if event and event.get("verified"):
            subject = "target" if event["target"] else "outside_target"
            counts[f"{subject}_{_lag_sign(event)}"] += 1
            finalists[subject].append((event["clock_lag"], case, event, control, require_w_reversal))
        emit({"stage": "scout", **row})

    counts = Counter()
    finalists = {"target": [], "outside_target": []}
    w_candidates, phase_candidates = [], []
    if args.geometry:
        geometry = _geometry_cases(args.geometry, args.geometry_horizon, counts)
        counts["geometry_distinct_seeds"] = len(geometry)
        for case, upward in geometry[:args.geometry_limit]:
            collect(case, False, True, upward)
    else:
        controls = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else SEEDS
        for case in controls:
            collect(case, True)
        for case in (() if args.case else designs(args.seed, args.count)):
            collect(case, False)
    closest = {}
    for family, values in finalists.items():
        candidates = sorted(values, key=lambda item: item[0])
        for _, case, event, control, require_w_reversal in candidates[:args.verify]:
            replay = _replay(case, max(100, 2 * args.samples), event, control, require_w_reversal)
            emit({"stage": "replay", "family": family, "case": case._asdict(), "scout": event, **replay})
            if replay["agrees_with_scout"]:
                counts[f"verified_{family}_{_lag_sign(event)}"] += 1
                closest.setdefault(family, {"case": case._asdict(), "event": event})
    best_w = min(w_candidates, key=lambda item: item[0], default=None)
    best_phase = min(phase_candidates, key=lambda item: item[0], default=None)
    emit({"stage": "summary", "seed": args.seed, "requested_variations": 0 if args.case or args.geometry else args.count,
          "counts": dict(counts), "geometry_horizon": args.geometry_horizon if args.geometry else None,
          "smallest_pairwise_W_minimum": {"case": best_w[1]._asdict(), "checks": best_w[2]} if best_w else None,
          "lowest_guarded_phase": {"case": best_phase[1]._asdict(), "phase": best_phase[2]} if best_phase else None,
          "closest_verified_lag_by_family": closest})


if __name__ == "__main__":
    main()
