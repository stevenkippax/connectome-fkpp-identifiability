"""Search for negative signed or reduced clock density after ordered node-1 restart."""

import argparse
from collections import Counter
from functools import lru_cache
import json

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import fields
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_clock_warp import NEGATIVE, common_node_time
from falsify_k2_flow import NumericalError, logit, sigmoid, sigmoid_difference, sigmoid_prime
from falsify_k2_lag_sign import FAILURES, SETTINGS, _first_return, _original_paths
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_rho import emit


SIMPLE = AttackCase("simple-negative-N", .012, .013, (-1.95, 1.95), (.86, .99684), 12.)
NEAR = SIMPLE._replace(name="nearby-negative-N", rho1=.0122, rho2=.0127)
SEEDS = (SIMPLE, NEAR, NEGATIVE)
WIDTHS = np.array([.30, .55, .105, .07, .24, .23])


def _minimum(evaluate, grid, key, *, refine):
    values = [evaluate(x)[key] for x in grid]
    best = int(np.argmin(values))
    candidate = evaluate(grid[best])
    if refine and 0 < best < len(grid)-1:
        left, right = grid[best-1], grid[best+1]
        item = minimize_scalar(lambda x: evaluate(x)[key], bounds=(left, right), method="bounded",
                               options={"xatol": 2e-14})
        refined = evaluate(item.x)
        if refined[key] < candidate[key]:
            candidate = refined
    return candidate


def _negative_intervals(evaluate, key, left, right, roots):
    boundaries = [left, *[row["q"] for row in roots], right]
    return [(lo, hi) for lo, hi in zip(boundaries, boundaries[1:]) if evaluate((lo+hi)/2)[key] < -1e-12]


def _common_postrestart_interval(reports, field):
    a, b = reports
    choices = []
    for x0, x1 in a[field]:
        for y0, y1 in b[field]:
            lo = max(x0, y0, a["q_interval"][0], b["q_interval"][0])
            hi = min(x1, y1, a["restart"]["q"], b["restart"]["q"])
            if hi-lo > 1e-9:
                choices.append((lo, hi))
    return max(choices, key=lambda pair: pair[1]-pair[0], default=None)


def diagnose(case, settings, samples, *, refine=False):
    callbacks, meta = _original_paths(case, settings, False)
    if not callbacks:
        raise NumericalError("outside the original normalized decreasing chart")
    paths = callbacks[:2]
    audit = _first_return(callbacks, meta, case.tau, samples)
    geometry = audit.get("first_return")
    if not geometry or not geometry.get("target"):
        raise NumericalError(audit.get("status", "no qualified first positive-y return"))
    restart = common_node_time(paths, min(geometry["t_u"], geometry["t_v"]), samples)
    if not restart:
        raise NumericalError("no ordered synchronous node-1 restart before geometry")
    r, s = case.rho1, case.rho2
    a, b, delta = [np.array(meta[k]) for k in ("normalized_alpha1", "normalized_alpha2", "delta")]
    timeline = np.unique(np.r_[0., np.geomspace(1e-8, case.tau, samples), np.linspace(0., case.tau, samples)])
    charts = [_inverse_chart(path, -1., timeline, path(timeline), 1) for path in paths]
    if any(chart is None for chart in charts):
        raise NumericalError("lost original inverse charts")
    low, high = max(c[0][0] for c in charts), min(c[0][-1] for c in charts)
    top = float(sigmoid(-low))
    bottom = float((geometry["state_u"][1]+geometry["state_v"][1])/2)
    q_sync = float(sigmoid(paths[0](restart["time"])[1]))
    width = top-bottom
    if min(q_sync-bottom, top-q_sync) <= 1e-8:
        raise NumericalError("restart or geometry too close to the coordinate boundary")

    @lru_cache(maxsize=2048)
    def phase(q):
        position = float(np.clip(-logit(q), low, high))
        t_u, z = charts[0][2](position)
        t_v, w = charts[1][2](position)
        return t_u, t_v, z, w, float(sigmoid_difference(w, z))

    @lru_cache(maxsize=2048)
    def evaluate(q):
        data = fields(q, phase, a, b, delta, r, s)
        _, _, z, w, y = phase(q)
        zq = logit(q)
        p1 = sigmoid_prime(zq)
        raw_g_u, raw_g_v = [(b[1]-a[1])+(s-r)*sigmoid_difference(point, zq)/p1 for point in (z, w)]
        difference_v = raw_g_v*p1
        coupling = r*y
        reduced = difference_v+coupling
        Fu, Fv = data["physical_node1_velocities"]
        scale = abs(difference_v)+abs(coupling)
        if scale < 1e-14:
            raise NumericalError("unresolved physical numerator scale")
        return {"q": float(q), "t_u": data["time_u"], "t_v": data["time_v"], "y": y,
                "N": data["t17_N"], "N_norm": data["t17_normalized"], "A": data["t17_A"],
                "g1_u": float(raw_g_u), "g1_v": float(raw_g_v),
                "reduced": float(reduced), "reduced_norm": float(reduced/scale),
                "D1_v": float(difference_v), "coupling": float(coupling),
                "physical_speeds1": [Fu, Fv], "reduced_formula_defect": float(reduced-(Fv-Fu))}

    tail_fractions = np.unique(np.r_[np.linspace(0., 1., samples), .0005, .001, .01, .99, .999, .9995])
    post = bottom+(q_sync-bottom)*tail_fractions
    mesh = np.unique(np.r_[post, q_sync+(top-q_sync)*tail_fractions])
    rows = [evaluate(x) for x in mesh]
    internal = [point["y"] for point in rows if bottom+width*.005 < point["q"] < top-width*.005]
    if min(internal, default=-1.) <= max(2e-10, 32*meta["scan2_logit_defect"]):
        raise NumericalError("positive-y loop interior does not resolve")

    def root_pair(key, grid):
        roots = []
        values = [evaluate(x)[key] for x in grid]
        for left, right in _sign_brackets(grid, values, 1e-12):
            y0, y1 = evaluate(left)[key], evaluate(right)[key]
            zero = float(brentq(lambda q: evaluate(q)[key], left, right, xtol=6e-16))
            roots.append({"q": zero, "bracket": [left, right], "values": [y0, y1],
                          "direction_in_increasing_q": "up" if y1 > 0 else "down"})
        return roots

    N_roots = root_pair("N", mesh)
    negative = _negative_intervals(evaluate, "N", bottom, top, N_roots)
    low_N = negative[0][0] if negative else None
    overlap = q_sync-low_N if low_N is not None else None
    center = post[(tail_fractions >= .0005) & (tail_fractions <= .9995)]
    minimum_N = _minimum(evaluate, post, "N_norm", refine=refine)
    minimum_N_inside = _minimum(evaluate, center, "N", refine=refine)
    minimum_reduced = _minimum(evaluate, post, "reduced", refine=refine)
    minimum_reduced_inside = _minimum(evaluate, center, "reduced", refine=refine)
    reduced_roots = root_pair("reduced", post)
    reduced_negative = _negative_intervals(evaluate, "reduced", bottom, q_sync, reduced_roots)
    q_bracket = restart["bracket"]
    restart["node1_bracket_gaps"] = [float(sigmoid_difference(paths[1](t)[1], paths[0](t)[1])) for t in q_bracket]
    return {"case": case._asdict(), "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "alpha2": meta["alpha2"], "delta": delta, "normalized_alpha1": a, "normalized_alpha2": b,
            "normalized_u0": meta["normalized_u0"], "scan2_W_A": meta["scan2_W_A"],
            "fit_defect": meta["scan2_logit_defect"], "geometry": geometry, "q_interval": [bottom, top],
            "restart": {**restart, **evaluate(q_sync)}, "N_roots": N_roots,
            "negative_N_intervals": negative, "q_sync_minus_low_N": overlap,
            "relative_overlap": overlap/width if overlap is not None else None,
            "minimum_postrestart_normalized_N": minimum_N, "minimum_interior_postrestart_N": minimum_N_inside,
            "minimum_postrestart_reduced": minimum_reduced, "minimum_interior_postrestart_reduced": minimum_reduced_inside,
            "minimum_postrestart_relative_reduced": _minimum(evaluate, post, "reduced_norm", refine=refine),
            "reduced_roots": reduced_roots, "negative_reduced_intervals": reduced_negative,
            "phase_sample_count": len(mesh)}


def _perturb(anchor, point, horizon):
    if not np.any(point):
        return anchor._replace(alpha1=tuple(anchor.alpha1), u0=tuple(anchor.u0), tau=horizon)
    dr, dd, common, contrast, z0, z1 = WIDTHS*point
    r = anchor.rho1*np.exp(dr)
    s = r+(anchor.rho2-anchor.rho1)*np.exp(dd)
    alpha = tuple(np.array(anchor.alpha1)+[common+contrast, common-contrast])
    initial = tuple(sigmoid(logit(anchor.u0)+[z0, z1]))
    return anchor._replace(rho1=float(r), rho2=float(s), alpha1=alpha, u0=initial, tau=horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=[], help="explicit original AttackCase JSON seed")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--horizon", type=float, default=12.)
    parser.add_argument("--random", type=int, default=6, help="correlated samples per seed in addition to axis controls")
    parser.add_argument("--radius", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--local-steps", type=int, default=1)
    parser.add_argument("--replay", type=int, default=1)
    parser.add_argument("--only-seeds", action="store_true", help="replay exact inputs without perturbing them")
    args = parser.parse_args()
    if not (args.samples >= 48 and 1. <= args.horizon <= 1000 and 0 <= args.random <= 60
            and 0. < args.radius <= 2.5 and 0 <= args.local_steps <= 3 and 1 <= args.replay <= 4):
        parser.error("invalid bounded search budget")
    anchors = tuple(AttackCase(**json.loads(raw)) for raw in args.case) or SEEDS
    rng = np.random.default_rng(args.seed)
    axis = args.radius*np.eye(len(WIDTHS))
    counts, records = Counter(), {}

    def evaluate(index, point, settings, refine=False):
        case = _perturb(anchors[index], np.array(point), args.horizon)
        try:
            return diagnose(case, settings, max(240, args.samples) if refine else args.samples, refine=refine)
        except FAILURES as error:
            return {"case": case._asdict(), "method": settings.method, "error": str(error)}

    def evaluate_once(index, point):
        key = index, tuple(point)
        if key in records:
            return
        row = evaluate(*key, SETTINGS[0])
        records[key] = row
        counts["attempted"] += 1
        if "error" in row:
            counts[row["error"]] += 1
            return
        counts["qualified"] += 1
        counts["active_negative_rival_g1"] += row["restart"]["g1_v"] < 0
        counts["N_overlaps_post_restart"] += (row["q_sync_minus_low_N"] or 0.) > 0
        counts["reduced_interior_negative"] += row["minimum_interior_postrestart_reduced"]["reduced"] < -1e-12

    def overlap(row):
        value = row["relative_overlap"]
        return -value if value is not None else np.inf

    def reduced(row):
        return row["minimum_postrestart_relative_reduced"]["reduced_norm"]

    objectives = [("largest-N-overlap", overlap),
                  ("lowest-post-restart-N", lambda row: row["minimum_postrestart_normalized_N"]["N_norm"]),
                  ("lowest-reduced-fraction", reduced),
                  ("lowest-reduced-raw", lambda row: row["minimum_postrestart_reduced"]["reduced"])]
    for index in range(len(anchors)):
        origin = np.zeros((1, len(WIDTHS)))
        design = (origin if args.only_seeds else np.vstack((origin, axis, -axis,
                            rng.uniform(-args.radius, args.radius, (args.random, len(WIDTHS))))))
        for point in design:
            evaluate_once(index, point)

    for step in range(0 if args.only_seeds else args.local_steps):
        initial_records = [(key, row) for key, row in records.items() if "error" not in row]
        for _, objective in objectives[:3]:
            choices = [(key, row) for key, row in initial_records if np.isfinite(objective(row))]
            if choices:
                (index, point), _ = min(choices, key=lambda pair: objective(pair[1]))
                for directions in (axis, -axis):
                    for direction in directions:
                        evaluate_once(index, np.clip(np.array(point)+direction/(2**(step+1)), -args.radius, args.radius))

    accepted = [(key, row) for key, row in records.items() if "error" not in row]
    finalists = {}
    if args.only_seeds:
        finalists.update((key, ["exact-seed"]) for key, _ in accepted)
    for label, objective in objectives:
        ranked = sorted((entry for entry in accepted if np.isfinite(objective(entry[1]))),
                        key=lambda entry: objective(entry[1]))
        for key, _ in ranked[:args.replay]:
            finalists.setdefault(key, []).append(label)
    active = [entry for entry in accepted if entry[1]["restart"]["g1_v"] < -1e-9]
    for label, objective in objectives[1:3]:
        for key, _ in sorted(active, key=lambda entry: objective(entry[1]))[:args.replay]:
            finalists.setdefault(key, []).append(label+"-active-g1")
    for key, row in accepted:
        if ((row["q_sync_minus_low_N"] or 0.) > 0
                or row["minimum_interior_postrestart_reduced"]["reduced"] < -1e-12):
            finalists.setdefault(key, []).append("sign-challenge")
    emit({"stage": "summary", "counts": dict(counts), "seed": args.seed, "finalist_count": len(finalists)})
    for key, labels in finalists.items():
        reports = [evaluate(*key, settings, refine=True) for settings in SETTINGS]
        dual = all("error" not in row for row in reports)
        N_overlap = _common_postrestart_interval(reports, "negative_N_intervals") if dual else None
        reduced_overlap = _common_postrestart_interval(reports, "negative_reduced_intervals") if dual else None
        emit({"stage": "dual-replay", "objectives": labels, "offset": key[1], "scout": records[key],
              "verified_N_overlap": N_overlap, "verified_reduced_negative": reduced_overlap,
              "original_replays": reports})


if __name__ == "__main__":
    main()
