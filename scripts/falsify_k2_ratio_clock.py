"""Attack the Regime A lag sign by setting scan-2 directions at large clock ratios."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_async_intersections import _matched_paths, _same_event, _solver_agreement, _trajectory_callbacks, _verify
from falsify_k2_cases import AttackCase
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import NumericalError, SolverSettings, logit, sigmoid, solve_flow


REFERENCE = AttackCase("regime-a-return", .17547888270240236, .610846949612748,
                       (-.8200660799064746, .22245347319900513),
                       (.4118196202660086, .8596866209374964), 8.)
SCOUT = SolverSettings(1e-12, 1e-14, "DOP853")


def _velocity(x, rho, alpha):
    return alpha * x * (1 - x) + rho * (x[::-1] - x)


def _fixed_scan2(name, r, s, target, direction, horizon):
    """Start backwards from the common scan with a prescribed base physical velocity."""
    p = target * (1 - target)
    alpha = r * (direction + target - target[::-1]) / p
    if np.max(np.abs(alpha)) > 50:
        raise ValueError("constructed alpha exceeds the rate box")
    integration = solve_ivp(lambda _t, state: _velocity(state, r, alpha), (1., 0.), target,
                            method="DOP853", rtol=1e-12, atol=1e-14)
    initial = integration.y[:, -1]
    if not integration.success or min(np.min(initial), 1 - np.max(initial)) < 1e-5:
        raise ValueError("backward construction left the initial-state box")
    return AttackCase(name, r, s, tuple(alpha), tuple(initial), horizon)


def _designed_cases(ratios):
    xref = sigmoid(solve_flow(REFERENCE.rho1, REFERENCE.alpha1, logit(REFERENCE.u0), 1., SCOUT).z)
    direction = _velocity(xref, REFERENCE.rho1, np.array(REFERENCE.alpha1)) / REFERENCE.rho1
    yield REFERENCE
    for s in (.8, 1.2, 2., 4., 8.):
        yield REFERENCE._replace(name=f"rho2-axis-{s:g}", rho2=s)
    for ratio in ratios:
        for s in (.45, 1., 2.):
            r = s / ratio
            if r < .001:
                continue
            center = max(8., 16. / s)
            for profile, state, slope in (('ref', xref, 1.), ('low-slope', xref, .45),
                                          ('high-slope', xref, 1.8), ('smaller-spread', np.array([.37, .63]), .83)):
                aimed = direction * np.array([1., slope])
                yield _fixed_scan2(f"direction-{ratio:g}-{s:g}-{profile}", r, s, state, aimed, center)


def _wall_cases():
    target = np.array([.499, .501])
    direction = np.array([-.7, -.1])
    for r, s, horizon in ((.015, 1.5, 10 / .015), (.006, 3., 1000.), (.005, 5., 1000.)):
        yield _fixed_scan2(f"stable-wall-{s/r:g}", r, s, target, direction, horizon)
    yield _fixed_scan2("stable-wall-positive-phase", .005, 5., target, np.array([-.399, -.401]), 1000.)
    for spread in (.001, .008, .02):
        target = np.array([.5 + spread, .5 - spread])
        for q in (np.array([-.7, -.1]), np.array([-.45, -.35])):
            yield _fixed_scan2(f"reverse-wall-{spread:g}-{q[0]:g}", .005, 5., target, q, 1000.)


def _directed_cases():
    xref = sigmoid(solve_flow(REFERENCE.rho1, REFERENCE.alpha1, logit(REFERENCE.u0), 1., SCOUT).z)
    q = _velocity(xref, REFERENCE.rho1, np.array(REFERENCE.alpha1)) / REFERENCE.rho1
    for r, s, tilt in ((.025, .45, 1.), (.001, .03, 1.), (.001, .1, .99), (.001, 1., .9884)):
        yield _fixed_scan2(f"directed-return-{s/r:g}", r, s, xref, q * np.array([1., tilt]), 16 / s)


def _range(values):
    return [float(min(values)), float(max(values))] if values else None


def _graph(callbacks, horizon, direction, samples, node, state_atol, angle_floor):
    paths, physical, origins, gap, tangent = _trajectory_callbacks(*callbacks, logits=True)
    time = np.unique(np.r_[0., np.geomspace(1e-7, horizon, samples), np.linspace(0., horizon, samples)])
    charts = [_inverse_chart(path, direction, time, path(time), node) for path in paths]
    if any(chart is None for chart in charts):
        return {"node": node, "screened": "nonmonotone_or_unresolved_graph"}
    u, v = charts
    low, high = max(u[0][0], v[0][0]), min(u[0][-1], v[0][-1])
    if high - low < 1e-6:
        return {"node": node, "screened": "insufficient_common_coordinate_span"}

    def values(position):
        t_u, u_other = u[2](position)
        t_v, v_other = v[2](position)
        return np.array([sigmoid(v_other) - sigmoid(u_other), t_v - t_u, t_u, t_v], dtype=float)

    fraction = np.unique(np.r_[np.linspace(.002, .998, samples), np.geomspace(.00001, .03, 11),
                               1 - np.geomspace(.00001, .03, 11)])
    phases, lags, speed_ratios = [], [], []
    phase_roots, lag_roots = [], []
    phase_prior, lag_prior = None, None
    phase_rejections = Counter()
    for position in low + fraction * (high - low):
        current = values(position)
        t_u, t_v = current[2:]
        speed_u, speed_v = abs(callbacks[2](t_u)[node]), abs(callbacks[3](t_v)[node])
        if min(speed_u, speed_v) < 1e-8:
            phase_prior, lag_prior = None, None
            continue
        phases.append(float(current[0]))
        lags.append(float(current[1]))
        speed_ratios.append(float(speed_v / speed_u))
        if abs(current[0]) > 3e-11:
            if phase_prior is not None and phase_prior[1][0] * current[0] < 0:
                prior_position, prior = phase_prior
                crossing = brentq(lambda key: values(key)[0], prior_position, position, xtol=6e-14)
                _, _, t_u, t_v = values(crossing)
                event, reason = _verify(np.array([t_u, t_v]), horizon, physical, gap, tangent, origins,
                                        state_atol, 1e-7, angle_floor, 1e-8)
                if event is None:
                    phase_rejections[reason] += 1
                elif not any(_same_event(event, earlier) for earlier in phase_roots):
                    phase_roots.append({**event, "node": node,
                                        "phase_bracket": [float(prior[0]), float(current[0])]})
            phase_prior = position, current
        if abs(current[1]) > 1e-7:
            if lag_prior is not None and lag_prior[1][1] * current[1] < 0:
                prior_position, prior = lag_prior
                crossing = brentq(lambda key: values(key)[1], prior_position, position, xtol=6e-14)
                phase, lag, t_u, t_v = values(crossing)
                if min(t_u, t_v) > .001:
                    lag_roots.append({"fixed_state": float(sigmoid(direction * crossing)), "time_u": float(t_u),
                                      "time_v": float(t_v), "lag": float(lag), "phase_gap": float(phase),
                                      "node": node, "lag_bracket": [float(prior[1]), float(current[1])],
                                      "fixed_state_bracket": list(map(float, sigmoid(direction * np.array([prior_position, position]))))})
            lag_prior = position, current
    return {"node": node, "common_coordinate_width": float(high - low), "usable_probes": len(phases),
            "phase_range": _range(phases), "lag_range": _range(lags),
            "matched_coordinate_speed_ratio_v_over_u": _range(speed_ratios),
            "phase_roots": phase_roots, "lag_roots": lag_roots, "phase_rejections": dict(phase_rejections)}


def evaluate(case, settings, *, samples=64, state_atol=1e-10, angle_floor=1e-4):
    callbacks, info = _matched_paths(case, settings, case.tau, require_regime_a=True)
    row = {**info, "ratio": case.rho2 / case.rho1, "rtol": settings.rtol, "atol": settings.atol,
           "method": settings.method, "state_atol": state_atol, "angle_floor": angle_floor,
           "graphs": [], "intersections": []}
    if callbacks is None:
        return row
    direction = 1. if info["monotone_cone"] == "increasing" else -1.
    row["graphs"] = [_graph(callbacks, case.tau, direction, samples, node, state_atol, angle_floor) for node in (0, 1)]
    for chart in row["graphs"]:
        for event in chart.get("phase_roots", []):
            if not any(_same_event(event, existing) for existing in row["intersections"]):
                row["intersections"].append(event)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratios", type=float, nargs="+", default=(8., 20., 50., 100., 300., 1000.))
    parser.add_argument("--only", help="filter the named design by a substring")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wall-cases", action="store_true", help="reconstruct long stable-wall regimes with ratios 100 to 1000")
    modes.add_argument("--directed", action="store_true", help="replay the narrowly directed geometric returns up to ratio 1000")
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    counts = Counter()
    farthest = None
    candidates, clock_candidates = [], []
    selected = _wall_cases() if args.wall_cases else _directed_cases() if args.directed else _designed_cases(args.ratios)
    budget = {"state_atol": 1e-11, "angle_floor": 1e-6} if args.directed else {}
    for case in selected:
        if args.only and args.only not in case.name:
            continue
        counts["attempted"] += 1
        try:
            row = evaluate(case, SCOUT, samples=args.samples, **budget)
        except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            counts["failed"] += 1
            print(json.dumps({"stage": "error", "case": case._asdict(), "error": str(error)}), flush=True)
            continue
        counts["strict_aligned"] += "screened" not in row
        counts["fixed_coordinate_probes"] += sum(graph.get("usable_probes", 0) for graph in row["graphs"])
        clock_events = [event for graph in row["graphs"] for event in graph.get("lag_roots", [])]
        counts["clock_zeros"] += len(clock_events)
        if clock_events:
            clock_candidates.append((row["ratio"], case, clock_events))
        counts["geometric_intersections"] += len(row["intersections"])
        if row["intersections"]:
            candidates.append((row["ratio"], case, row["intersections"]))
            counts["negative_lag"] += sum(event["clock_lag_bounds"][1] < 0 for event in row["intersections"])
        if "screened" not in row:
            farthest = max(farthest or 0, row["ratio"])
        print(json.dumps({"stage": "scout", **row}), flush=True)
    for ratio, case, events in sorted(candidates, reverse=True, key=lambda item: item[0])[:4]:
        replays = {}
        for method, rtol, atol in (("DOP853", 1e-12, 1e-14), ("Radau", 1e-13, 1e-15)):
            rr = evaluate(case, SolverSettings(rtol, atol, method), samples=2 * args.samples, **budget)
            replays[method] = [event for event in rr["intersections"]
                               if any(_same_event(event, original) for original in events)]
        agreement = any(_solver_agreement(a, b) for a in replays["DOP853"] for b in replays["Radau"])
        print(json.dumps({"stage": "replay", "case": case.name, "ratio": ratio, "agreement": agreement,
                          **replays}), flush=True)
    for ratio, case, clocks in sorted(clock_candidates, reverse=True, key=lambda item: item[0])[:3]:
        replays = {}
        for method, rtol, atol in (("DOP853", 1e-12, 1e-14), ("Radau", 1e-13, 1e-15)):
            rr = evaluate(case, SolverSettings(rtol, atol, method), samples=2 * args.samples)
            replays[method] = [event for graph in rr["graphs"] for event in graph.get("lag_roots", [])
                               if any(event["node"] == ref["node"] and
                                      abs(event["time_u"] - ref["time_u"]) < 1e-5 for ref in clocks)]
        agreement = any(a["node"] == b["node"] and abs(a["time_u"] - b["time_u"]) < 1e-6 and
                        abs(a["phase_gap"] - b["phase_gap"]) < 1e-8
                        for a in replays["DOP853"] for b in replays["Radau"])
        print(json.dumps({"stage": "clock-zero-replay", "case": case.name, "ratio": ratio,
                          "agreement": agreement, **replays}), flush=True)
    print(json.dumps({"stage": "summary", "farthest_strict_ratio": farthest, "counts": dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
