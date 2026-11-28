"""Subtract the known stationary zero in fixed-initial-state, two-growth-rate slices.

An outer boundary and a smaller rectangle centered on the stationary rates are
both traversed counterclockwise. Different windings nominate a nonstationary
zero between the contours. Zero annular winding can conceal canceling zeros.
"""

import argparse
import math

import numpy as np

from falsify_k2_cases import AttackCase
from falsify_k2_degree import (
    MATCH_BOUND,
    SCOUT_ERRORS,
    Slice,
    _midpoint_deviation,
    _winding,
    boundary_points,
    certify_slice,
    scan_slice,
)
from falsify_k2_search import ScoutFailure, score
from falsify_k2_two_rho import emit


def loop(chart, count, depth):
    cache = {}
    history = []
    old = None
    for k in range(depth + 1):
        n = count * 2**k
        vectors = []
        try:
            for coords in boundary_points(n):
                if coords not in cache:
                    case = chart.at(coords)
                    data = score(case).scores
                    x = np.array([data["u3_0"], data["u3_1"]])
                    d = np.array([data["du0"], data["du1"]])
                    if min(data["min_wall"], np.min(np.minimum(x + d, 1 - x - d))) < 1e-7:
                        raise ScoutFailure("wall cancellation in physical shooting chart")
                    # logit(x+d)-logit(x), without subtracting the logits.
                    z_gap = np.log1p(d / x) - np.log1p(-d / (1 - x))
                    if max(abs(data["alpha20"]), abs(data["alpha21"])) >= MATCH_BOUND:
                        raise ScoutFailure("shot outside guarded rate range")
                    cache[coords] = z_gap
                vectors.append(cache[coords])
            vectors = np.asarray(vectors)
            winding, angle = _winding(vectors)
            bend = _midpoint_deviation(old, vectors) if old is not None else None
        except SCOUT_ERRORS as error:
            return dict(status="rejected", reason=str(error), evaluated=len(cache), meshes=history)
        floor = float(np.min(np.linalg.norm(vectors, axis=1)))
        history.append(
            dict(
                rate_samples=4 * n,
                winding=winding,
                max_angle=angle,
                midpoint_bend=bend,
                floor=floor,
            )
        )
        if (
            len(history) >= 2
            and history[-2]["winding"] == winding
            and angle < math.pi / 3
            and floor > 2e-9
            and bend < 0.25
        ):
            return dict(status="resolved", winding=winding, evaluated=len(cache), meshes=history)
        old = vectors
    return dict(status="unresolved", evaluated=len(cache), meshes=history)


def ring(name, rho1, rho2, start, tau, left_width, right_width, count, depth):
    start = np.asarray(start)
    if abs(start[0] - start[1]) < 0.02:
        return dict(name=name, status="near uniform state")
    p = start * (1 - start)
    equilibrium = rho1 * (start - start[::-1]) / p
    inner_width = 0.025 * np.minimum(left_width, right_width)
    outer_bounds = np.column_stack((equilibrium - left_width, equilibrium + right_width))
    inner_bounds = np.column_stack((equilibrium - inner_width, equilibrium + inner_width))
    base = AttackCase(name, rho1, rho2, tuple(equilibrium), tuple(start), tau)
    outer = Slice(base, ("rate0", "rate1"), tuple(map(tuple, outer_bounds)))
    inner = Slice(base, outer.axes, tuple(map(tuple, inner_bounds)))
    guards = certify_slice(outer)
    report = dict(
        case=base._asdict(), outer_bounds=outer_bounds, inner_bounds=inner_bounds, scan2_face_slack=guards.get("scan2_face_slack")
    )
    # The puncture deliberately contains the one excluded equilibrium. On fixed
    # unequal initial occupancies there is no uniform-homogeneous exclusion.
    if np.max(abs(outer_bounds)) > 50 or guards.get("scan2_face_slack", -np.inf) <= 1e-8:
        return dict(**report, status="unverified bounded shot on rectangle")
    report["inner"] = loop(inner, count, depth)
    report["outer"] = loop(outer, count, depth)
    if any(report[k]["status"] != "resolved" for k in ("inner", "outer")):
        return dict(**report, status="boundary unresolved")
    difference = report["outer"]["winding"] - report["inner"]["winding"]
    report["difference"] = difference
    if difference:
        # Split the annulus into four rectangles that exclude the known zero.
        xl, xh = outer_bounds[0]
        yl, yh = outer_bounds[1]
        il, ih = inner_bounds[0]
        jl, jh = inner_bounds[1]
        rectangles = [
            ((xl, il), (yl, yh)),
            ((ih, xh), (yl, yh)),
            ((il, ih), (yl, jl)),
            ((il, ih), (jh, yh)),
        ]
        report["localizers"] = [
            scan_slice(Slice(base, outer.axes, rect), max(count, 8), depth + 1)
            for rect in rectangles
        ]
    return dict(
        **report, status="nonzero annular winding" if difference else "zero annular winding"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--per-edge", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    args = parser.parse_args()
    if args.count < 0 or args.per_edge < 3 or args.depth < 1:
        parser.error("invalid boundary resolution or count")
    rng = np.random.default_rng(args.seed)
    for i in range(args.count):
        r, gap = 10 ** rng.uniform(-1.7, 0.18, 2)
        start = rng.uniform(0.07, 0.93, 2)
        tau = 10 ** rng.uniform(-0.9, 0.55)
        left, right = 10 ** rng.uniform(-0.45, 0.77, (2, 2))
        emit(ring(f"ring-{i:03d}", r, r + gap, start, tau, left, right, args.per_edge, args.depth))


if __name__ == "__main__":
    main()
