"""Search for signed clock lag at independently verified post-scan K2 crossings."""

import argparse
from collections import Counter
import json
import math
import random

import numpy as np
from scipy.optimize import brentq

from falsify_k2_async_intersections import (
    _matched_paths, _same_event, _solver_agreement, _trajectory_callbacks, _verify,
    find_async_intersections, matched_intersections,
)
from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, SolverSettings, logit


_SEEDS = (
    (.02, .06, (.6, -.4), (.24, .76)),
    (.035, .13, (.65, -.9), (.28, .69)),
    (.17547888270240236, .610846949612748, (-.8200660799064746, .22245347319900513),
     (.4118196202660086, .8596866209374964)),
)


def cases(seed, count, horizon):
    rng = random.Random(seed)
    for i in range(count):
        group = i % 5
        label = ("positive-growth", "endpoint-growth", "rank-reversal", "interior-mixed", "return-neighborhood")[group]
        rho1 = math.exp(rng.uniform(math.log(.012), math.log(2.)))
        rho2 = min(12., rho1*math.exp(rng.uniform(.06, 2.7)))
        if group < 2:
            alpha = tuple(math.exp(rng.uniform(-2.6, 1.1)) for _ in range(2))
            if group == 0:
                start = tuple(rng.uniform(.06, .92) for _ in range(2))
            else:
                wall = lambda: math.exp(rng.uniform(math.log(.0001), math.log(.15)))
                start = (wall(), 1.-wall()) if i % 2 else (wall(), wall())
        elif group < 4:
            alpha = math.exp(rng.uniform(-2.8, 1.5)), -math.exp(rng.uniform(-2.8, 1.5))
            start = (rng.uniform(.035, .40), rng.uniform(.56, .965)) if group == 2 else (
                rng.uniform(.08, .9), rng.uniform(.08, .9))
        else:
            r, s, a, x = _SEEDS[(i//5) % len(_SEEDS)]
            rho1 = r*math.exp(rng.uniform(-.75, .75))
            rho2 = rho1+(s-r)*math.exp(rng.uniform(-1., 1.))
            alpha = tuple(rate+rng.uniform(-.3, .3) for rate in a)
            start = tuple(value+rng.uniform(-.12, .12) for value in x)
        yield AttackCase(f"{label}-{i:03d}", rho1, rho2, alpha, start, horizon)


def _inverse_chart(path, direction, time, coordinates, node):
    forward = direction*coordinates[node]
    if forward[-1]-forward[0] < 1e-5 or np.min(np.diff(forward)) < -1e-9:
        return None
    forward, indices = np.unique(np.maximum.accumulate(forward), return_index=True)
    times = time[indices]
    other = coordinates[1-node, indices]

    def at(target):
        index = min(len(times)-1, max(1, np.searchsorted(forward, target)))
        fn = lambda elapsed: direction*path(elapsed)[node]-target
        elapsed = brentq(fn, times[index-1], times[index], xtol=4e-14, rtol=9e-16)
        return elapsed, path(elapsed)[1-node]

    return forward, other, at


def _clock_sign(event):
    lo, hi = event["clock_lag_bounds"]
    return "negative" if hi < 0. else "positive" if lo > 0. else "unresolved"


def scout(case, settings, *, horizon, samples):
    callbacks, metadata = _matched_paths(case, settings, horizon)
    paths, physical, origins, gap, tangent = _trajectory_callbacks(*callbacks, logits=True)
    time = np.unique(np.r_[0., np.linspace(0., horizon, samples), np.geomspace(1e-7, horizon, samples)])
    chart = tuple(path(time) for path in paths)
    eligible = 0
    verified = []
    rejections = Counter()
    for node in (0, 1):
        change_u, change_v = (z[node, -1]-z[node, 0] for z in chart)
        if change_u*change_v <= 0.:
            continue
        direction = 1. if change_u > 0. else -1.
        u, v = [_inverse_chart(path, direction, time, z, node) for path, z in zip(paths, chart)]
        if u is None or v is None:
            continue
        eligible += 1
        wall_logit = logit([1e-7])[0]
        low = max(u[0][0], v[0][0], wall_logit)
        high = min(u[0][-1], v[0][-1], -wall_logit)
        if high-low < 1e-6:
            continue
        fractions = np.geomspace(1e-6, 1., samples//2)
        positions = np.unique(np.r_[u[0], v[0], np.linspace(low, high, samples),
                                     low+(high-low)*fractions, high-(high-low)*fractions])
        positions = positions[(low+1e-7 < positions) & (positions < high-1e-7)]
        approx = np.interp(positions, v[0], v[1])-np.interp(positions, u[0], u[1])
        reliable = np.flatnonzero(np.abs(approx) > 1e-11)

        def chart_gap(position):
            tu, zu = u[2](position)
            tv, zv = v[2](position)
            return zv-zu, tu, tv

        for i, j in zip(reliable[:-1], reliable[1:]):
            if approx[i]*approx[j] >= 0.:
                continue
            left, right = positions[i], positions[j]
            try:
                if chart_gap(left)[0]*chart_gap(right)[0] >= 0.:
                    rejections["interpolation"] += 1
                    continue
                position = brentq(lambda x: chart_gap(x)[0], left, right, xtol=6e-14, rtol=9e-16)
                _, tu, tv = chart_gap(position)
                event, reason = _verify(np.array([tu, tv]), horizon, physical, gap, tangent, origins,
                                        1e-10, 1e-7, 1e-4, 1e-8)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                rejections["inverse_bracket"] += 1
                continue
            if event is None:
                rejections[reason] += 1
                continue
            if not any(_same_event(event, prior) for prior in verified):
                verified.append({**event, "coordinate": node, "coordinate_bracket": [float(left), float(right)]})
    fallback = eligible < 2 and not any(_clock_sign(event) == "negative" for event in verified)
    if fallback:
        segment_scan = find_async_intersections(*callbacks, horizon, samples=max(56, samples//2))
        for event in segment_scan["intersections"]:
            if not any(_same_event(event, prior) for prior in verified):
                verified.append(event)
        rejections.update(segment_scan["rejected"])
    for event in verified:
        event["clock_sign"] = _clock_sign(event)
    return {**metadata, "graph_axes": eligible, "segment_fallback": fallback,
            "root_rejections": dict(rejections), "intersections": verified}


def independent_replay(case, horizon, samples, reference):
    rows = {}
    for method in ("DOP853", "Radau"):
        settings = SolverSettings(1e-13, 1e-15, method)
        row = matched_intersections(case, settings, horizon=horizon, samples=max(160, samples), state_atol=1e-11)
        candidates = [event for event in row["intersections"] if _same_event(event, reference)]
        if not candidates:
            return None
        rows[method] = {**row, "intersections": candidates}
    u, v = (row["intersections"][0] for row in rows.values())
    return rows if _solver_agreement(u, v) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--samples", type=int, default=72)
    parser.add_argument("--horizon", type=float, default=32.)
    parser.add_argument("--case", action="append", default=[], help="explicit JSON AttackCase")
    args = parser.parse_args()
    if args.count < 0 or args.samples < 8 or not 1e-7 < args.horizon < math.inf:
        parser.error("use nonnegative count, at least eight samples, and a finite horizon above 1e-7")

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    settings = SolverSettings(1e-12, 1e-14, "DOP853")
    counts = Counter({"negative": 0, "positive": 0, "unresolved": 0, "verified_negative": 0})
    groups = Counter()
    best = None
    replayed = {}
    selected = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else cases(args.seed, args.count, args.horizon)
    for case in selected:
        counts["attempted"] += 1
        try:
            row = scout(case, settings, horizon=args.horizon, samples=args.samples)
        except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError) as exc:
            counts["failed"] += 1
            emit({"kind": "case", "case": case._asdict(), "error": str(exc)})
            continue
        counts["fitted"] += 1
        groups[case.name.rsplit("-", 1)[0]] += 1
        counts["graph_axes"] += row["graph_axes"]
        counts["fallback_pairs"] += row["segment_fallback"]
        counts["monotone_aligned"] += bool(row["monotone_cone"])
        counts["monotone_growth"] += row["monotone_cone"] == "increasing"
        stable_upper = row["monotone_cone"] == "increasing" and max(row["wall_max_eigenvalues"]) < 0.
        counts["aligned_stable_upper"] += stable_upper
        counts["aligned_strict_growth_rates"] += (
            row["monotone_cone"] == "increasing" and min(*case.alpha1, *row["alpha2"]) > 0.
        )
        counts["regime_a"] += row["regime_a"]
        emit({"kind": "case", **row})
        for event in row["intersections"]:
            sign = event["clock_sign"]
            counts[sign] += 1
            counts["stable_upper_returns"] += stable_upper
            counts["returns_with_rank_reversal"] += (
                (case.u0[0]-case.u0[1])*(event["state_u"][0]-event["state_u"][1]) < 0.
            )
            if best is None or event["clock_lag"] < best["event"]["clock_lag"]:
                best = {"case": case._asdict(), "event": event}
            if sign == "negative":
                try:
                    replay = independent_replay(case, args.horizon, args.samples, event)
                except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError):
                    replay = None
                if replay is not None and all(_clock_sign(item["intersections"][0]) == "negative" for item in replay.values()):
                    counts["verified_negative"] += 1
                    replayed[case.name] = replay
                    emit({"kind": "negative_replay", "case": case._asdict(), "replays": replay})
    if best is not None and not replayed:
        case = AttackCase(**best["case"])
        try:
            best["independent_replay"] = independent_replay(case, args.horizon, args.samples, best["event"])
        except (ValueError, NumericalError, ArithmeticError, np.linalg.LinAlgError):
            best["independent_replay"] = None
    emit({"kind": "summary", "seed": args.seed, "samples": args.samples, "horizon": args.horizon,
          "counts": dict(counts), "fitted_by_group": dict(groups), "best": best,
          "verified_negative_cases": list(replayed)})


if __name__ == "__main__":
    main()
