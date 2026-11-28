"""Test the Prover's two time-change lower bounds at a later geometric return."""

import argparse
from functools import lru_cache
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, sigmoid_difference, sigmoid_prime
from falsify_k2_lag_sign import FAILURES, SETTINGS, _first_return, _original_paths
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_rho import emit


FIRST = UPWARD_POCKET._replace(tau=10.)
SECOND = AttackCase("second-pocket", .1312650517428685, .1785491357164557,
                    (-4.676307636654071, 2.1290599034980984), (.0012727163835445131, .011617056788524831), 8.)
NEGATIVE = FIRST._replace(name="both-forcings-negative", rho2=FIRST.rho1+.85*(FIRST.rho2-FIRST.rho1),
                          alpha1=(FIRST.alpha1[0]+.035, FIRST.alpha1[1]), tau=12.)


@lru_cache(maxsize=4)
def quadrature(order):
    return leggauss(order)


def integral(path, duration, meta, on_rival, samples, start=0.):
    """Integrate in the actual orbit's time; splitting at zeros preserves the active coordinate."""
    r, s = (meta["case"][key] for key in ("rho1", "rho2"))
    a, b, delta = (np.asarray(meta[key]) for key in ("normalized_alpha1", "normalized_alpha2", "delta"))

    def fields(time):
        z = path(time)
        shape = (2,) + (1,) * (z.ndim - 1)
        spread = sigmoid_difference(z[0], z[1])
        mixing = np.stack((spread, -spread)) / sigmoid_prime(z)
        base = a.reshape(shape) - r * mixing
        rival = b.reshape(shape) - s * mixing
        difference = (b-a).reshape(shape) - (s-r) * mixing
        return base, rival, difference, delta[1]*base[0]-delta[0]*base[1]

    times = np.linspace(start, duration, samples+1)
    _, _, diff, w = fields(times)
    cuts = [start, duration]
    switches = []
    for column, values in enumerate((w, diff[0], diff[1])):
        def scalar(time):
            _, _, d, orientation = fields(time)
            return orientation if column == 0 else d[column-1]
        for i in np.flatnonzero(np.signbit(values[:-1]) != np.signbit(values[1:])):
            root = brentq(scalar, times[i], times[i+1], xtol=2e-14)
            cuts.append(root)
            if column == 0:
                switches.append(root)
    def panel(lo, hi, order):
        nodes, weights = quadrature(order)
        half = (hi-lo) / 2
        base, rival, diff, orientation = fields((lo+hi)/2 + half*nodes)
        coord = (orientation > 0).astype(int)
        selected = (coord, np.arange(order))
        # D_i/(F1_i*F2_i) * (-dx_i) becomes -D_i/F1_i along v, -D_i/F2_i along u.
        other = (base if on_rival else rival)[selected]
        actual = (rival if on_rival else base)[selected]
        speed_floor = min(np.min(-other), np.min(-actual))
        if speed_floor <= 1e-10:
            raise NumericalError("the selected denominator or orbit speed is not resolved negative")
        terms = half * weights * (-diff[selected] / other)
        parts = (np.sum(np.maximum(terms, 0.)), np.sum(np.minimum(terms, 0.)),
                 np.sum(terms[coord == 1]), np.sum(terms[coord == 0]))
        return np.array(parts), speed_floor

    parts = np.zeros(4)
    error = 0.
    panels = 0
    active_speed_floor = np.inf
    sorted_cuts = np.unique(cuts)
    pending = [(lo, hi, 0) for lo, hi in zip(sorted_cuts, sorted_cuts[1:])]
    while pending:
        lo, hi, depth = pending.pop()
        coarse, _ = panel(lo, hi, 16)
        fine, speed_floor = panel(lo, hi, 32)
        change = np.max(np.abs(fine-coarse))
        if change > 1e-11 * (1+np.sum(np.abs(fine))):
            if depth >= 22:
                raise NumericalError("time-change quadrature did not converge at a slow orbit segment")
            mid = (lo+hi)/2
            pending.extend(((lo, mid, depth+1), (mid, hi, depth+1)))
            continue
        parts += fine
        error += change
        panels += 1
        active_speed_floor = min(active_speed_floor, speed_floor)
    positive, negative, front, back = parts
    return {"bound": positive+negative, "positive_part": positive, "negative_part": negative,
            "omega_positive_piece": front, "omega_negative_piece": back, "W_crossing_times": switches,
            "quadrature_difference": error, "panels": panels, "active_speed_floor": active_speed_floor}


def common_node_time(paths, end, samples):
    def node_gap(t):
        return sigmoid_difference(paths[1](t)[1], paths[0](t)[1])

    grid = end * np.unique(np.r_[np.geomspace(1e-7, 1., samples//2), np.linspace(0., 1., samples+1)[1:]])
    values = node_gap(grid)
    floor = max(1e-12, 32*abs(node_gap(0.)))
    resolved = np.flatnonzero(abs(values) > floor)
    if not len(resolved) or values[resolved[0]] > 0:
        return None
    for left, right in zip(resolved, resolved[1:]):
        if values[left] < 0 < values[right]:
            clock = brentq(node_gap, grid[left], grid[right], xtol=2e-14)
            gap = sigmoid_difference(paths[1](clock)[0], paths[0](clock)[0])
            if gap > floor:
                return {"time": clock, "node0_gap": gap, "bracket": [grid[left], grid[right]]}
            return None
    return None


def diagnose(case, settings, samples):
    paths, meta = _original_paths(case, settings, False)
    if not paths:
        raise NumericalError("the original shot lies outside the decreasing sector")
    event = _first_return(paths, meta, case.tau, samples).get("first_return")
    if not event or not event.get("target"):
        raise NumericalError("failed to resolve a first positive-gap geometric return")
    u = integral(paths[0], event["t_u"], meta, False, samples)
    v = integral(paths[1], event["t_v"], meta, True, samples)
    lag = event["clock_lag"]
    restart = common_node_time(paths, min(event["t_u"], event["t_v"]), samples)
    if restart:
        for index, key in enumerate(("u", "v")):
            restart[key] = integral(paths[index], event["t_"+key], meta, bool(index), samples, restart["time"])
        restart["best_bound"] = max(restart["u"]["bound"], restart["v"]["bound"])
        restart["lag_minus_best"] = lag-restart["best_bound"]
    return {"case": case._asdict(), "alpha2": meta["alpha2"], "normalized_delta": meta["delta"],
            "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "scan2_defect": meta["scan2_logit_defect"], "event": event, "u": u, "v": v, "restart": restart,
            "lag_minus_u": lag-u["bound"], "lag_minus_v": lag-v["bound"],
            "best_bound_over_lag": max(u["bound"], v["bound"]) / lag if lag != 0 else None}


def inputs(args):
    if args.case:
        return [AttackCase(**json.loads(raw)) for raw in args.case]
    if args.input is None:
        return [FIRST, NEGATIVE, SECOND]
    cases = {}
    with open(args.input) as records:
        for line in records:
            row = json.loads(line)
            if row.get("kind") == "scout" and row.get("status") == "qualified positive loop":
                case = AttackCase(**row["case"])
                cases[case.name] = case
    return list(cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="original AttackCase JSON")
    parser.add_argument("--input", help="JSONL scouts from falsify_k2_clock_density.py")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--replay", type=int, default=2, help="number of lowest best bounds to replay from a catalog")
    args = parser.parse_args()
    if args.case and args.input or args.samples < 32 or args.replay < 1:
        parser.error("set one input source, at least 32 samples, and at least one replay")
    valid = []
    counts = {"evaluated": 0, "eligible": 0, "u_nonpositive": 0, "v_nonpositive": 0,
              "both_nonpositive": 0, "lower_bound_exceeded_lag": 0, "restarts": 0,
              "restarted_both_nonpositive": 0, "restarted_bound_exceeded_lag": 0}
    for case in inputs(args):
        counts["evaluated"] += 1
        try:
            row = diagnose(case, SETTINGS[0], args.samples)
        except FAILURES as exc:
            emit({"stage": "screened", "case": case._asdict(), "reason": str(exc)})
            continue
        counts["eligible"] += 1
        u, v = row["u"]["bound"], row["v"]["bound"]
        counts["u_nonpositive"] += int(u <= 0)
        counts["v_nonpositive"] += int(v <= 0)
        counts["both_nonpositive"] += int(max(u, v) <= 0)
        counts["lower_bound_exceeded_lag"] += int(min(row["lag_minus_u"], row["lag_minus_v"]) < -1e-8)
        if row["restart"]:
            counts["restarts"] += 1
            counts["restarted_both_nonpositive"] += int(row["restart"]["best_bound"] <= 0)
            counts["restarted_bound_exceeded_lag"] += int(row["restart"]["lag_minus_best"] < -1e-8)
        restart_score = row["restart"]["best_bound"] if row["restart"] else np.inf
        valid.append((max(u, v), restart_score, case))
        emit({"stage": "scout", **row})
    if args.input:
        picks = {}
        for index in (0, 1):
            ranked = sorted((item for item in valid if np.isfinite(item[index])), key=lambda item: item[index])
            for _, _, case in ranked[:args.replay]:
                picks[case.name] = case
        selected = picks.values()
    else:
        selected = [case for _, _, case in valid]
    for case in selected:
        results = []
        for settings in SETTINGS:
            try:
                results.append(diagnose(case, settings, max(192, args.samples)))
            except FAILURES as exc:
                results.append({"method": settings.method, "error": str(exc)})
        emit({"stage": "replay", "case": case._asdict(), "results": results})
    emit({"stage": "summary", "counts": counts})


if __name__ == "__main__":
    main()
