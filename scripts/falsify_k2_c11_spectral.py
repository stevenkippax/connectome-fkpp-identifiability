"""Attack C11' with constrained logit sensitivities and low-wall spectral tests."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import math

import numpy as np
from scipy.optimize import brentq, differential_evolution

from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, initial_velocity, logit, sigmoid,
    solve_constrained, solve_flow,
)
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_max_pairing import OLD_PAIR
from falsify_k2_two_rho import emit
from falsify_k2_weighted_pairing import _physical_sample


SCOUT = SolverSettings(1e-12, 1e-14, "auto")
REPLAY = tuple(SolverSettings(rtol, atol, method) for method in ("DOP853", "Radau")
               for rtol, atol in ((1e-12, 1e-14), (1e-13, 1e-15)))
FAILURES = (ValueError, ArithmeticError, NumericalError, np.linalg.LinAlgError, RuntimeError)
Z_LIMIT = -3.86
S_FLOOR = 1e-10
W_FLOOR = 1e-9
AXES = ("log-rho", "alpha-mean", "alpha-contrast", "z0", "z1")
WIDTHS = np.array([1.55, 1.25, .90, 1.8, 1.8])


@dataclass(frozen=True)
class Case:
    rho: float
    alpha: tuple
    u0: tuple
    tau: float


SEED = Case(OLD_PAIR.rho1, OLD_PAIR.alpha1, OLD_PAIR.u0, OLD_PAIR.tau)


def _case_json(case):
    return {"rho": case.rho, "alpha": case.alpha, "u0": case.u0, "tau": case.tau}


def _perturb(base, point):
    dr, mean, contrast, z0, z1 = WIDTHS*np.array(point[:5])
    return Case(float(base.rho*np.exp(dr)),
                (base.alpha[0]+mean+contrast, base.alpha[1]+mean-contrast),
                tuple(sigmoid(logit(base.u0)+np.array([z0, z1]))), base.tau)


def _fit(case, settings):
    r = case.rho
    a, x = np.array(case.alpha), np.array(case.u0)
    if not (.001 <= r <= 1000 and np.max(abs(a)) <= 50 and np.all((x >= 1e-5) & (x <= 1-1e-5))
            and .001 <= case.tau <= 1000):
        raise ValueError("outside K2 parameter box")
    z0 = logit(x)
    speed = np.linalg.norm(initial_velocity(r, a, z0))
    heterogeneity = abs(x[0]-x[1])+abs(a[0]-a[1])
    if min(speed, heterogeneity) <= 1e-8:
        raise ValueError("nearly stationary or uniform-homogeneous initial data")
    flow = solve_flow(r, a, z0, 1., settings, sensitivities=True)
    h = branch_derivative(flow)
    beta = r*h-a
    reflection = 1. if beta[0] > 0. else -1.
    order = np.argsort(reflection*beta)
    beta = reflection*beta[order]
    if min(beta[0], beta[1]-beta[0]) <= 1e-9:
        raise ValueError("outside strict same-sign ordered beta case")

    ca, ch = [reflection*v[order] for v in (a, h)]
    q_eigenvalues, vectors = np.linalg.eigh(np.array([[ca[0]-r, r], [r, ca[1]-r]]))
    q = np.abs(vectors[:, 1])
    pi = q*q
    low_wall_lambda = float(q_eigenvalues[1])
    stable = r*math.fsum((pi[0]*ch[0], pi[1]*ch[1], -(q[0]-q[1])**2))
    direct = math.fsum((low_wall_lambda, pi[0]*beta[0], pi[1]*beta[1]))
    canonical_start = x[order] if reflection > 0 else 1-x[order]
    info = {"case": _case_json(case), "canonical_case": _case_json(Case(r, tuple(ca), tuple(canonical_start), case.tau)),
            "reflection": reflection, "order": order.tolist(), "beta": beta.tolist(), "h": ch.tolist(),
            "perron_q": q.tolist(), "pi": pi.tolist(), "low_wall_lambda": low_wall_lambda,
            "low_wall_stable": low_wall_lambda < 0, "S": stable, "S_direct": direct,
            "S_formula_defect": stable-direct, "initial_physical_speed": float(speed),
            "scan2_jacobian_condition": float(np.linalg.cond(flow.sensitivity[:, 1:])),
            "scan2_max_z": float(np.max(reflection*flow.z))}
    return flow, h, info


def _scout(case, settings=SCOUT, *, horizon=None, samples=0, checkpoints=False):
    first, h, info = _fit(case, settings)
    span = case.tau if horizon is None else max(case.tau, horizon)
    tail = solve_constrained(case.rho, case.alpha, first.z, h, span, settings, dense_output=True)
    times = (np.unique(np.r_[np.geomspace(.001, span, samples), case.tau]) if samples else np.array([case.tau]))
    reflection, order = info["reflection"], info["order"]

    def point(t):
        z = reflection*tail.at(t)[order]
        w = reflection*tail.sensitivity_at(t)[order, 0]
        H = reflection*case.rho*(h-tail.f_at(t))[order]
        norm = np.linalg.norm(w)
        if norm <= 1e-11:
            raise ValueError("unresolved logit-sensitivity direction")
        return {"tau": float(t), "w": w.tolist(), "w1_normalized": float(w[1]/norm), "z": z.tolist(),
                "max_z": float(np.max(z)), "H": H.tolist()}

    rows = [point(t) for t in times]
    negative = [row for row in rows if row["w"][1] < -W_FLOOR and row["w1_normalized"] < -W_FLOOR]
    H0 = np.r_[reflection*case.rho*(h-first.f)[order[0]], [row["H"][0] for row in rows]]
    brackets = _sign_brackets(np.r_[0., times], H0, 1e-10)
    result = {**info, "H0_at_scan2": float(H0[0]),
            "H0_crossings": [{"bracket": edge, "direction": "up" if point(edge[1])["H"][0] > 0. else "down"}
                             for edge in brackets],
            "minimum_w1": min(rows, key=lambda row: row["w1_normalized"]),
            "max_z_negative": max(negative, key=lambda row: row["max_z"], default=None),
            "negative_samples": len(negative), "time_samples": len(rows), "endpoint": point(case.tau)}
    if checkpoints:
        result["time_checkpoints"] = [point(t) for t in np.unique(np.r_[
            [t for t in (.001, .01, .1, 1., 3., 10., 30., 100.) if t <= span], span])]
    return result


def _replay(row, point):
    case = Case(**row["canonical_case"])
    alpha, initial, end = np.asarray(case.alpha), np.asarray(case.u0), 1+point["tau"]
    replays = []
    for settings in REPLAY:
        try:
            first, h, facts = _fit(case, settings)
            if facts["order"] != [0, 1] or facts["reflection"] != 1.:
                raise ValueError("original replay changed the canonical beta chart")
            path = solve_flow(case.rho, alpha, logit(initial), end, settings,
                              sensitivities=True, dense_output=True)
            K1 = path.sensitivity_at(1.)
            independent_h = np.linalg.solve(K1[:, 1:], -K1[:, 0])
            parameter = np.r_[1., h]
            scan2_w = K1@parameter
            w = path.sensitivity@parameter
            compare_w = path.sensitivity@np.r_[1., independent_h]
            direction_error = float(np.linalg.norm(w-compare_w, ord=np.inf))
            scan2_error = float(np.linalg.norm(path.at(1.)-first.z, ord=np.inf))
            if max(scan2_error, np.linalg.norm(scan2_w, ord=np.inf),
                   np.linalg.norm(h-independent_h, ord=np.inf)/(1+np.linalg.norm(h, ord=np.inf))) > 1e-8:
                raise ValueError("independent unreset direction or state disagrees at scan 2")
            if np.linalg.norm(w) <= 1e-11:
                raise ValueError("unresolved logit-sensitivity direction")
            H = case.rho*(h-path.f)
            replay = {**facts, "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                      "w": w.tolist(), "w1_normalized": float(w[1]/np.linalg.norm(w)),
                      "max_z": float(np.max(path.z)), "z": path.z.tolist(), "H": H.tolist(),
                      "H0_at_scan2": float(case.rho*(h-first.f)[0]),
                      "scan2_logit_defect": scan2_error, "scan2_w": scan2_w.tolist(),
                      "independent_h": independent_h.tolist(), "direction_error": direction_error,
                      "tau": point["tau"]}
            # Near a wall, preserve the unreset-logit check and report the raw physical scale.
            ph, sample = _physical_sample(case.rho, alpha, initial, end, settings)
            u, y, _, _ = sample(end)
            physical = {"h": ph.tolist(), "u": u.tolist(), "y": y.tolist(), "scan2_y": sample(1.)[1].tolist()}
            if np.min(np.minimum(u, 1-u)) > 1e-9:
                p = u*(1-u)
                physical["w"] = (y/p).tolist()
                physical["w1_resolution_floor"] = max(W_FLOOR, float(32*settings.atol/p[1]))
            replays.append({**replay, "physical_unreset": physical})
        except FAILURES as exc:
            replays.append({"method": settings.method, "rtol": settings.rtol, "atol": settings.atol, "error": str(exc)})
    success = all("error" not in item for item in replays)
    def confirms(item):
        physical = item["physical_unreset"]
        return (item["w"][1] < -max(W_FLOOR, 8*item["direction_error"]) and item["w1_normalized"] < -W_FLOOR
                and ("w" not in physical or physical["w"][1] <= physical["w1_resolution_floor"]))

    negative = success and all(confirms(item) for item in replays)
    spectral = negative and all(item["S"] > max(S_FLOOR, 8*abs(item["S_formula_defect"])) for item in replays)
    occupancy = negative and all(item["max_z"] > Z_LIMIT+1e-7 for item in replays)
    return {"tau": point["tau"], "scout": point, "original_replays": replays,
            "negative_w1_verified": bool(negative), "spectral_violation": bool(spectral),
            "occupancy_violation": bool(occupancy)}


def _axis_sweep(base, count, radius, horizon, samples, records):
    for index, axis in enumerate(AXES):
        scanned = []
        for offset in np.linspace(-radius, radius, count):
            direction = np.zeros(5)
            direction[index] = offset
            try:
                row = _scout(_perturb(base, direction), horizon=horizon, samples=samples)
            except FAILURES:
                scanned.append((offset, None))
                continue
            records.append(row)
            scanned.append((offset, row))
        for (lo, left), (hi, right) in zip(scanned, scanned[1:]):
            if left is None or right is None or left["S"]*right["S"] >= 0.:
                continue
            chart = (left["reflection"], left["order"])
            if chart != (right["reflection"], right["order"]):
                continue

            def solve_offset(offset, settings):
                v = np.zeros(5)
                v[index] = offset
                case = _perturb(base, v)
                result = _fit(case, settings)[2]
                if (result["reflection"], result["order"]) != chart:
                    raise ValueError("ordered beta chart changes inside spectral bracket")
                return case, result["S"]

            checks = []
            for settings in (REPLAY[0], REPLAY[-1]):
                try:
                    f = lambda t: solve_offset(t, settings)[1]
                    ends = f(lo), f(hi)
                    if ends[0]*ends[1] >= 0.:
                        raise ValueError("independent fits lose the spectral sign bracket")
                    zero = brentq(f, lo, hi, xtol=1e-12)
                    checks.append({"method": settings.method, "root": zero, "S_bracket": ends})
                except FAILURES as error:
                    checks.append({"method": settings.method, "error": str(error)})
            report = {"stage": "spectral-bracket", "axis": axis, "offset_bracket": (lo, hi),
                      "independent_brackets": checks}
            if all("root" in item for item in checks) and abs(checks[0]["root"]-checks[1]["root"]) < 1e-6:
                # The bracket's positive side is needed for a strict counterexample, since a computed zero
                # cannot by itself determine on which side of S=0 the true parameter lies.
                zero = checks[-1]["root"]
                positive = lo if checks[-1]["S_bracket"][0] > 0. else hi
                try:
                    root_row, near_positive = [_scout(solve_offset(t, SCOUT)[0], horizon=horizon, samples=samples,
                                                       checkpoints=True)
                                               for t in (zero, zero+.002*(positive-zero))]
                    records.append(near_positive)
                    report.update(root_scout=root_row, positive_side_scout=near_positive,
                                  root_replays=_replay(root_row, root_row["minimum_w1"]))
                    if near_positive["negative_samples"]:
                        report["positive_side_replays"] = _replay(near_positive, near_positive["minimum_w1"])
                except FAILURES as error:
                    report["error"] = str(error)
            emit(report)


def _population(base, args, records):
    for objective in ("spectral", "occupancy", "spectral-boundary"):
        counts = Counter()

        def score(point):
            case = _perturb(base, point)
            case = replace(case, tau=float(np.clip(base.tau*np.exp(2.7*point[5]), .001, args.horizon)))
            try:
                row = _scout(case)
            except FAILURES:
                counts["failed"] += 1
                return 5.
            records.append(row)
            counts["ordered_beta"] += 1
            end = row["endpoint"]
            scale = max(abs(row["low_wall_lambda"]), abs(row["S"]), 1e-4)
            if objective == "spectral":
                return end["w1_normalized"] if row["S"] >= 0 else 2.+min(1., -row["S"]/scale)
            if end["w"][1] >= -W_FLOOR or end["w1_normalized"] >= -W_FLOOR:
                return 2.+max(0., end["w1_normalized"])
            return -np.tanh(end["max_z"]/4) if objective == "occupancy" else -np.tanh(row["S"]/scale)

        radius = args.radius
        differential_evolution(score, [(-radius, radius)]*5+[(-1., 1.)], seed=args.seed,
                               maxiter=args.de_generations, popsize=args.de_popsize,
                               x0=np.zeros(6), polish=False, workers=1)
        emit({"stage": "population", "objective": objective, "counts": dict(counts)})


def _finalists(rows, limit):
    spectral = sorted((r for r in rows if r["S"] > S_FLOOR), key=lambda r: r["minimum_w1"]["w1_normalized"])[:limit]
    negative = [r for r in rows if r["max_z_negative"] is not None]
    occupancy = sorted(negative, key=lambda r: r["max_z_negative"]["max_z"], reverse=True)[:limit]
    boundary = sorted(negative, key=lambda r: r["S"], reverse=True)[:limit]
    return (("spectral", spectral, "minimum_w1"), ("occupancy", occupancy, "max_z_negative"),
            ("spectral-boundary", boundary, "minimum_w1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help='seed JSON with keys rho, alpha, u0, tau')
    parser.add_argument("--sweep", type=int, default=0, help="points per axis, plus spectral root checks")
    parser.add_argument("--de-generations", type=int, default=0)
    parser.add_argument("--de-popsize", type=int, default=3)
    parser.add_argument("--horizon", type=float, default=100.)
    parser.add_argument("--samples", type=int, default=90)
    parser.add_argument("--radius", type=float, default=1.)
    parser.add_argument("--replay", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if not (0 <= args.sweep and args.de_generations >= 0 and args.de_popsize >= 2 and args.samples >= 12
            and .001 <= args.horizon <= 1000 and args.radius > 0 and args.replay >= 0):
        parser.error("invalid sampling or optimization budget")
    if args.case:
        base = Case(**json.loads(args.case))
    else:
        base = SEED

    control = _scout(base, horizon=args.horizon, samples=args.samples)
    emit({"stage": "control", "sample": control, "replay": _replay(control, control["endpoint"])})
    records = [control]
    if args.sweep:
        _axis_sweep(base, args.sweep, args.radius, args.horizon, args.samples, records)
    if args.de_generations:
        _population(base, args, records)
    total = len(records)
    unique = {}
    for row in records:
        case = row["case"]
        key = (case["rho"], *case["alpha"], *case["u0"], case["tau"])
        if key not in unique or row["time_samples"] > unique[key]["time_samples"]:
            unique[key] = row
    records = list(unique.values())
    negative = [r for r in records if r["negative_samples"]]
    emit({"stage": "summary", "ordered_beta": len(records), "ordered_beta_probes": total,
          "negative_w1_cases": len(negative),
          "S_nonnegative_negative_w1_cases": sum(r["S"] >= 0 for r in negative),
          "above_occupancy_threshold_negative_w1_cases": sum(r["max_z_negative"]["max_z"] > Z_LIMIT for r in negative),
          "low_wall_stable_negative_w1_cases": sum(r["low_wall_stable"] for r in negative)})
    replayed = set()
    for label, rows, field in _finalists(records, args.replay):
        for row in rows:
            point = row[field]
            case = row["case"]
            key = (case["rho"], *case["alpha"], *case["u0"], point["tau"])
            if key not in replayed:
                replayed.add(key)
                emit({"stage": "finalist", "objective": label, "scout": row, "replay": _replay(row, point)})


if __name__ == "__main__":
    main()
