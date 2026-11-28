"""Numerical winding search for the two-component third-scan defect.

The matching-face bounds and fixed-rho uniqueness give a continuous matched
branch on every admitted rectangle. The computed winding only describes the
sampled boundary polygon. Even two resolving meshes are not interval validation
of the true boundary between samples, and zero winding can hide cancelling zeros.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import random

import numpy as np
from scipy.optimize import least_squares

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, logit, shoot_alpha, sigmoid_difference,
    solve_flow, solve_pair_tail,
)
from falsify_k2_search import ScoutFailure, score

FIELDS = ("rate0", "rate1", "state0", "state1", "tau")
SPEED_FLOOR = .025
HETEROGENEITY_FLOOR = .12
WALL_FLOOR = .01
MATCH_BOUND = 49.75
ROUNDOFF_MARGIN = 1e-8
ROOT_ATOL = 1e-10
SCOUT_ERRORS = (ScoutFailure, np.linalg.LinAlgError, ArithmeticError)
REPLAY_ERRORS = SCOUT_ERRORS + (NumericalError,)


@dataclass(frozen=True)
class Slice:
    base: AttackCase
    axes: tuple[str, str]
    bounds: tuple[tuple[float, float], tuple[float, float]]

    def at(self, point):
        values = [*self.base.alpha1, *self.base.u0, self.base.tau]
        for axis, (lo, hi), coordinate in zip(self.axes, self.bounds, point):
            values[FIELDS.index(axis)] = float(lo + coordinate * (hi - lo))
        return self.base._replace(alpha1=tuple(values[:2]), u0=tuple(values[2:4]), tau=values[4])

    def intervals(self):
        values = [*self.base.alpha1, *self.base.u0, self.base.tau]
        intervals = [(value, value) for value in values]
        for axis, bounds in zip(self.axes, self.bounds):
            intervals[FIELDS.index(axis)] = bounds
        return intervals


def lower_flow(start, alpha, rho):
    """At t=1, solve the scalar lower comparator x'=(alpha-rho)x-alpha*x**2."""
    rate = alpha - rho
    integral = math.expm1(rate) / rate if rate != 0 else 1.
    return start * math.exp(rate) / (1 + alpha * start * integral)


def interval_gap(a, b):
    return a[0] - b[1], a[1] - b[0]


def interval_distance(interval):
    lo, hi = interval
    return max(lo, -hi, 0.)


def velocity_interval(rate, state, state_gap, rho):
    lo, hi = state
    reaction = [lo * (1 - lo), hi * (1 - hi)]
    if lo <= .5 <= hi:
        reaction.append(.25)
    products = [a * p for a in rate for p in (min(reaction), max(reaction))]
    return min(products) - rho * state_gap[1], max(products) - rho * state_gap[0]


def certify_slice(chart):
    """Exclude trivial roots and bound the scan-2 shooting branch throughout."""
    rate0, rate1, state0, state1, tau = chart.intervals()
    rho1, rho2 = chart.base.rho1, chart.base.rho2
    if (not .001 <= rho1 < rho2 <= 1000 or not .001 <= tau[0] <= tau[1] <= 1000
            or any(not -50 <= a <= b <= 50 for a, b in (rate0, rate1))
            or any(not 1e-5 <= x <= y <= 1-1e-5 for x, y in (state0, state1))):
        return {"accepted": False, "reason": "slice outside campaign box"}
    g = interval_gap(state0, state1)
    speed = math.hypot(
        interval_distance(velocity_interval(rate0, state0, g, rho1)),
        interval_distance(velocity_interval(rate1, state1, (-g[1], -g[0]), rho1)),
    )
    heterogeneity = interval_distance(g) + interval_distance(interval_gap(rate0, rate1))
    matching_margin = math.inf
    for rate, (lo, hi) in ((rate0, state0), (rate1, state1)):
        target_lo = lower_flow(lo, rate[0], rho1)
        target_hi = 1 - lower_flow(1-hi, -rate[1], rho1)
        # At alpha_i=+A its snapshot is above plus_face, even if u_j=0.
        # At alpha_i=-A it is below minus_face, even if u_j=1.
        plus_face = lower_flow(lo, MATCH_BOUND, rho2)
        minus_face = 1 - lower_flow(1-hi, MATCH_BOUND, rho2)
        matching_margin = min(matching_margin, target_lo-minus_face, plus_face-target_hi)
    report = {
        "initial_speed_lower_bound": speed, "heterogeneity_lower_bound": heterogeneity,
        "scan2_face_slack": matching_margin, "scan2_face_alpha": MATCH_BOUND,
    }
    if speed < SPEED_FLOOR or heterogeneity < HETEROGENEITY_FLOOR:
        return {**report, "accepted": False, "reason": "slice does not exclude near-trivial conditions"}
    if matching_margin <= ROUNDOFF_MARGIN:
        return {**report, "accepted": False, "reason": "interior matching branch not bounded by comparison"}
    return {**report, "accepted": True}


def boundary_points(count):
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    return [
        tuple(a + (b-a)*j/count for a, b in zip(start, end))
        for start, end in zip(corners, corners[1:] + corners[:1])
        for j in range(count)
    ]


def _winding(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms)) or min(norms) <= 0.:
        raise ScoutFailure("boundary vector zero or nonfinite")
    unit = vectors / norms[:, None]
    upcoming = np.roll(unit, -1, axis=0)
    cross = unit[:, 0]*upcoming[:, 1] - unit[:, 1]*upcoming[:, 0]
    angles = np.arctan2(cross, np.einsum("ij,ij->i", unit, upcoming))
    winding = float(np.sum(angles) / (2*math.pi))
    if abs(winding-round(winding)) > 1e-8:
        raise ScoutFailure("polygon winding did not resolve to an integer")
    return round(winding), float(np.max(np.abs(angles)))


def _midpoint_deviation(coarse, fine):
    next_coarse = np.roll(coarse, -1, axis=0)
    midpoints = fine[1::2]
    chord_centers = (coarse + next_coarse) / 2
    scale = np.min([np.linalg.norm(vectors, axis=1) for vectors in (coarse, next_coarse, midpoints)], axis=0)
    return float(np.max(np.linalg.norm(midpoints-chord_centers, axis=1) / scale))


def scout_snapshot(case):
    values = score(case).scores
    vector = np.array([values["du0"], values["du1"]])
    alpha2 = [values["alpha20"], values["alpha21"]]
    if (not np.all(np.isfinite([*vector, *alpha2, values["min_wall"], values["match_error"]]))
            or max(map(abs, alpha2)) >= 50.-ROUNDOFF_MARGIN
            or values["match_error"] > 2e-14
            or values["min_wall"] < WALL_FLOOR):
        raise ScoutFailure("invalid fit, fitted alpha at the box edge, or scan too close to a wall")
    return vector, {
        "case": case._asdict(), "vector": vector.tolist(), "alpha2": alpha2,
        "defect": math.hypot(*vector), "match_error": values["match_error"],
        "min_wall": values["min_wall"],
        "rank": [case.u0[0]-case.u0[1], values["match_rank"], values["terminal_rank"]],
    }


def _replay(case, alpha_guess):
    rho1, rho2 = case.rho1, case.rho2
    alpha = np.asarray(case.alpha1)
    start = logit(case.u0)
    rows = []
    for method in ("DOP853", "Radau"):
        settings = SolverSettings(1e-13, 1e-15, method)
        match = solve_flow(rho1, alpha, start, 1., settings)
        fit = shoot_alpha(rho2, start, match.z, alpha_guess, settings, alpha_bound=MATCH_BOUND)
        pair = solve_pair_tail(rho1, alpha, rho2, fit.alpha, match.z, case.tau, settings)
        duration = 1 + case.tau
        end = solve_flow(rho1, alpha, start, duration, settings, dense_output=True)
        other = solve_flow(rho2, fit.alpha, start, duration, settings, dense_output=True)
        raw_unreset = sigmoid_difference(other.z, end.z)
        sample = np.linspace(0., duration, 81)
        maximum_abs_logit = max(np.max(np.abs(end.at(sample))), np.max(np.abs(other.at(sample))))
        min_wall = 1 / (1 + math.exp(maximum_abs_logit))
        rows.append({
            "method": method, "alpha2": fit.alpha.tolist(), "match_error_logit": float(max(abs(fit.residual))),
            "reset_vector": pair.utility_difference.tolist(), "unreset_vector": raw_unreset.tolist(),
            "sampled_path_wall_distance": min_wall,
            "resolved": bool(max(math.hypot(*pair.utility_difference), math.hypot(*raw_unreset)) <= ROOT_ATOL
                             and min_wall >= WALL_FLOOR),
        })
    return rows


def _localize(chart, evaluate, closest):
    scale = max(closest["defect"], 1e-7)
    starts = [(0.5, 0.5), tuple(np.clip(closest["point"], .04, .96)),
              (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    attempts = []
    for start in starts:
        try:
            fit = least_squares(lambda pt: evaluate(pt)[0] / scale, start, bounds=(0., 1.),
                                jac="3-point", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=35)
            _, row = evaluate(fit.x)
        except SCOUT_ERRORS as error:
            attempts.append({"failure": str(error)})
            continue
        singular_values = np.linalg.svd(fit.jac * scale, compute_uv=False).tolist()
        row = {**row, "point": fit.x.tolist(), "local_solver_status": int(fit.status),
               "local_jacobian_singular_values": singular_values}
        attempts.append(row)
        if (row["defect"] <= ROOT_ATOL and min(singular_values) > 1e-8
                and np.min(np.minimum(fit.x, 1-fit.x)) >= 1e-3):
            try:
                row["independent_replays"] = _replay(chart.at(fit.x), row["alpha2"])
            except REPLAY_ERRORS as error:
                row["replay_failure"] = str(error)
            replays = row.get("independent_replays")
            if replays and all(item["resolved"] for item in replays):
                return True, attempts
    return False, attempts


def scan_slice(chart, edge_samples=8, refine_levels=2):
    report = {"case": chart.base._asdict(), "axes": chart.axes, "bounds": chart.bounds,
              "guards": certify_slice(chart), "meshes": []}
    if not report["guards"]["accepted"]:
        return {**report, "verdict": "slice rejected"}
    cache = {}

    def evaluate(point):
        key = tuple(map(float, point))
        if key not in cache:
            vector, row = scout_snapshot(chart.at(key))
            cache[key] = vector, {**row, "point": key}
        return cache[key]

    previous_vectors = None
    for level in range(refine_levels+1):
        count = edge_samples * 2**level
        try:
            points = boundary_points(count)
            vectors, rows = zip(*(evaluate(point) for point in points))
            vectors = np.asarray(vectors)
            degree, max_angle = _winding(vectors)
        except SCOUT_ERRORS as error:
            return {**report, "verdict": "boundary rejected", "reason": str(error), "evaluated": len(cache)}
        closest = min(rows, key=lambda row: row["defect"])
        max_shoot_defect = max(row["match_error"] for row in rows)
        boundary_safe = closest["defect"] > max(1e-9, 64*max_shoot_defect)
        bend = None if previous_vectors is None else _midpoint_deviation(previous_vectors, vectors)
        report["meshes"].append({
            "per_edge": count, "winding": degree, "max_angle_radians": max_angle,
            "relative_midpoint_deviation": bend,
            "minimum_defect": closest["defect"], "max_scan2_state_defect": max_shoot_defect,
            "minimum_wall_distance": min(row["min_wall"] for row in rows),
            "rank_reversals": sum(min(row["rank"]) < 0. < max(row["rank"]) for row in rows),
            "resolved": boundary_safe and max_angle <= math.pi/3,
        })
        report["closest_boundary_point"] = closest
        previous_vectors = vectors
        if len(report["meshes"]) >= 2:
            prior, current = report["meshes"][-2:]
            if prior["resolved"] and current["resolved"] and prior["winding"] == degree and bend <= .25:
                break
    else:
        return {**report, "verdict": "boundary winding unresolved", "evaluated": len(cache)}
    if degree == 0:
        return {**report, "verdict": "zero sampled winding", "evaluated": len(cache)}
    replayed, attempts = _localize(chart, evaluate, closest)
    return {
        **report, "verdict": "numerical root replayed" if replayed else "nonzero winding awaiting verification",
        "evaluated": len(cache), "local_attempts": attempts,
    }


def seeded_slices(seed, count):
    fixed = (
        (AttackCase("rate-window", .08, .33, (2., -1.5), (.22, .68), .35),
         ("rate0", "rate1"), ((.55, 3.8), (-3.2, -.35))),
        (AttackCase("state-window", .12, .4, (1.4, -.85), (.22, .68), .9),
         ("state0", "state1"), ((.12, .43), (.54, .83))),
        (AttackCase("reaction-time", .10, .32, (.70, -.8), (.27, .72), .7),
         ("rate0", "tau"), ((.3, 2.6), (.08, 1.7))),
        (AttackCase("state-time", .03, .15, (.45, -.54), (.23, .68), 1.6),
         ("state0", "tau"), ((.13, .44), (.1, 2.4))),
        (AttackCase("reaction-state", .22, .65, (1.5, -1.), (.25, .64), .7),
         ("rate0", "state1"), ((.25, 2.5), (.42, .8))),
        (AttackCase("pairing-window", .24, .27, (-.15, -1.6), (.1, .25), 2.),
         ("rate0", "tau"), ((-.7, .25), (.25, 2.5))),
    )
    yield from (Slice(*item) for item in fixed)
    rng = random.Random(seed)
    generic_axes = tuple(axes for _, axes, _ in fixed[:5])
    for i in range(count):
        rho1 = 10**rng.uniform(-2., -.15)
        rho2 = rho1 + 10**rng.uniform(-1.8, -.15)
        alpha = [rng.uniform(.2, 2.5), -rng.uniform(.2, 2.5)]
        state = [rng.uniform(.12, .42), rng.uniform(.58, .88)]
        if i % 5 == 4:
            alpha = [-rng.uniform(.1, 1.2), -rng.uniform(.4, 2.)]
        tau = 10**rng.uniform(-.9, .35)
        axes = generic_axes[i % len(generic_axes)]
        limits = dict(zip(FIELDS, ((.08, 3.5) if alpha[0] > 0 else (-1.8, .25), (-3.5, -.08),
                                  (.08, .46), (.54, .92), (.06, 2.8))))
        widths = dict(zip(FIELDS, (rng.uniform(.12, .6), rng.uniform(.12, .6),
                                  rng.uniform(.04, .11), rng.uniform(.04, .11), tau*rng.uniform(.25, .75))))
        centers = dict(zip(FIELDS, (*alpha, *state, tau)))
        bounds = tuple((max(limits[key][0], centers[key]-widths[key]),
                        min(limits[key][1], centers[key]+widths[key])) for key in axes)
        yield Slice(AttackCase(f"seeded-{i:03d}", rho1, rho2, tuple(alpha), tuple(state), tau), axes, bounds)


def tiles(chart, count):
    if count == 1:
        yield chart
        return
    xs, ys = (np.linspace(*interval, count+1).tolist() for interval in chart.bounds)
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        for j, (c, d) in enumerate(zip(ys, ys[1:])):
            name = f"{chart.base.name}-tile-{i}-{j}"
            yield replace(chart, base=chart.base._replace(name=name), bounds=((a, b), (c, d)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--random-slices", type=int, default=20)
    parser.add_argument("--edge-samples", type=int, default=8)
    parser.add_argument("--refine-levels", type=int, default=2)
    parser.add_argument("--tiles", type=int, default=1)
    parser.add_argument("--only", action="append", help="select fixed or seeded slice names before tiling")
    args = parser.parse_args()
    if args.random_slices < 0 or args.edge_samples < 2 or args.refine_levels < 1 or args.tiles < 1:
        parser.error("requires nonnegative random slices, at least two samples per edge, one refinement and one tile")
    found = set()
    for base in seeded_slices(args.seed, args.random_slices):
        if args.only and base.base.name not in args.only:
            continue
        found.add(base.base.name)
        for chart in tiles(base, args.tiles):
            print(json.dumps(scan_slice(chart, args.edge_samples, args.refine_levels), allow_nan=False), flush=True)
    if args.only and (missing := set(args.only)-found):
        parser.error(f"unknown slices {' '.join(sorted(missing))}")


if __name__ == "__main__":
    main()
