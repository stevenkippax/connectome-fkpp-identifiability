"""Test one-sided and joint slope equalities at upward Q=0 events."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import SolverSettings, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow, solve_pair_tail
from falsify_k2_level_continuation import (NUMERICAL_FAILURES, Q_FLOOR, Q_SLOPE_FLOOR, _event, _measure,
                                           _sign_brackets)
from falsify_k2_two_interval import paired_sample, shoot


SETTINGS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
C7B = AttackCase("C7b", .17547888270240236, .610846949612748, (-.8200660799064746, .22245347319900513),
                 (.4118196202660086, .8596866209374964), 24.)
C8 = AttackCase("C8", 7., 7.1, (1.8526402117024945, -3.8526402117024945), (.22, .65), 24.)


def _laplace(x):
    return x - x[::-1]


def _dot(x, y):
    return np.sum(x * y, axis=0)


def _slope_metrics(case, alpha2, z, zv, gap):
    terms = _measure(case, alpha2, z, zv, gap)
    r, s = case.rho1, case.rho2
    shape = (2,) + (1,) * (np.ndim(z) - 1)
    a, b = np.array(case.alpha1).reshape(shape), np.array(alpha2).reshape(shape)
    p = sigmoid_prime(z)
    change_p = (sigmoid(-z) - sigmoid(zv)) * gap
    spread = sigmoid_difference(z[0], z[1])
    lap_u, change_lap = np.stack((spread, -spread)), _laplace(gap)
    f1_u = a * p - r * lap_u
    f2_v = b * (p + change_p) - s * (lap_u + change_lap)
    d_u = (b - a) * p - (s - r) * lap_u
    change_d = (b - a) * change_p - (s - r) * change_lap
    d_v = d_u + change_d
    d2_u, d2_v = _dot(d_u, d_u), _dot(d_v, d_v)
    # Remove the squared-field term algebraically before evaluating either small defect.
    j_u = _dot(d_u, b * change_p - s * change_lap) + _dot(change_d, f2_v)
    j_v = _dot(d_v, a * change_p - r * change_lap) + _dot(change_d, f1_u)
    norm2_mean = (d2_u + d2_v) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = terms["Q_slope"] / norm2_mean
        upper_relative = np.maximum(j_u, j_v) / norm2_mean
        joint_relative = np.maximum(np.abs(j_u), np.abs(j_v)) / norm2_mean
        endpoint_imbalance = (d2_v - d2_u) / norm2_mean
    return {**terms, "D_u_norm_sq": d2_u, "D_v_norm_sq": d2_v,
            "J_u": j_u, "J_v": j_v, "M": normalized, "relative_larger_J": upper_relative,
            "relative_joint_defect": joint_relative, "relative_endpoint_imbalance": endpoint_imbalance,
            "J_u_identity_defect": terms["Q_slope"] - d2_u - j_u,
            "J_v_identity_defect": terms["Q_slope"] - d2_v - j_v}


def _stored_bound(case, alpha2, event):
    lipschitz = max(abs(b - a) for a, b in zip(case.alpha1, alpha2)) + 2 * (case.rho2 - case.rho1)
    deviation = lipschitz * event["gap"] / 2
    lower = max(0., event["Dbar_norm"] - deviation) ** 2
    upper = (event["Dbar_norm"] + deviation) ** 2
    return {"D_squared_endpoint_bounds": [lower, upper],
            "either_J_bounds": [event["Q_slope"] - upper, event["Q_slope"] - lower],
            "M_upper": event["Q_slope"] / lower if lower else None}


def _scout(case, horizon, samples):
    settings = SETTINGS[0]
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(speed, heterogeneity) < 1e-6:
        raise ValueError("near-stationary or homogeneous initial condition")
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, horizon, settings,
                           dense_output=True)

    def measure(t):
        return _slope_metrics(case, shot.alpha, *paired_sample(pair, t))

    grid = np.unique(np.r_[np.linspace(.001, horizon, samples), np.geomspace(.001, horizon, samples // 3)])
    values = measure(grid)
    turns = [brentq(lambda t: float(measure(t)["Q_slope"]), *bracket, xtol=5e-12)
             for bracket in _sign_brackets(grid, values["Q_slope"], Q_SLOPE_FLOOR / 10)]
    grid = np.unique(np.r_[grid, turns])
    events = [_event(case, measure, bracket) for bracket in _sign_brackets(grid, measure(grid)["Q"], Q_FLOOR)]
    z, zv, _ = paired_sample(pair, grid)
    rank = np.r_[case.u0[0] - case.u0[1], first.z[0] - first.z[1], z[0] - z[1]]
    rank_v = np.r_[case.u0[0] - case.u0[1], shot.flow.z[0] - shot.flow.z[1], zv[0] - zv[1]]
    return {"case": case._asdict(), "alpha2": shot.alpha.tolist(), "events": events,
            "rho_ratio": case.rho2 / case.rho1, "scan2_logit_mismatch": float(np.max(np.abs(shot.residual))),
            "rank_reversal_u": bool(np.min(rank) < 0 < np.max(rank)),
            "rank_reversal_v": bool(np.min(rank_v) < 0 < np.max(rank_v)), "initial_speed": speed}


def _replay(case, event):
    rows = []
    for settings in SETTINGS:
        try:
            _, shot, _, _ = shoot(case, settings, False)
            initial = logit(case.u0)
            end = 1 + event["bracket"][1]
            u = solve_flow(case.rho1, case.alpha1, initial, end, settings, dense_output=True)
            v = solve_flow(case.rho2, shot.alpha, initial, end, settings, dense_output=True)

            def measure(t):
                z, w = u.at(1 + t), v.at(1 + t)
                return _slope_metrics(case, shot.alpha, z, w, sigmoid_difference(w, z))

            checked = _event(case, measure, event["bracket"])
            t = 1 + checked["tau"]
            rows.append({"method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                         "alpha2": shot.alpha.tolist(), **checked,
                         "scan2_logit_mismatch": float(np.max(np.abs(v.at(1.) - u.at(1.)))),
                         "u3": sigmoid(u.at(t)).tolist(), "v3": sigmoid(v.at(t)).tolist(),
                         "scan3_gap": sigmoid_difference(v.at(t), u.at(t)).tolist()})
        except NUMERICAL_FAILURES as error:
            rows.append({"method": settings.method, "resolved": False, "error": str(error)})
    return rows


def _stored(path):
    rows, counts = [], Counter()
    for line in Path(path).read_text().splitlines():
        family = json.loads(line)
        points = [family] if family["kind"] == "seed" else [p for path in family["paths"] for p in path["points"]]
        for point in points:
            for event in point.get("events", []):
                counts[event["direction"]] += 1
                if event["direction"] != "up" or not event["resolved"]:
                    continue
                case = AttackCase(**point["case"])
                data = {"axis": family.get("axis", "seed"), "parameter": point.get("parameter"),
                        "case": case._asdict(), "event": event, **_stored_bound(case, point["alpha2"], event)}
                rows.append(data)
                counts["resolved_up"] += 1
                counts["both_J_negative_by_bound"] += data["either_J_bounds"][1] < 0
    return rows, counts


def _families(seed, count):
    for family, spawn, anchor in zip(("c7b", "c8", "mixed-rank"), np.random.SeedSequence(seed).spawn(3), (C7B, C8, None)):
        rng = np.random.default_rng(spawn)
        if anchor is not None:
            yield family, anchor
        for index in range(count):
            if family == "mixed-rank":
                r = float(10 ** rng.uniform(-2.85, .85))
                target_ratio = float(10 ** rng.uniform(.025, 3.))
                s = min(1000., max(r + .001, r * target_ratio))
                a = np.array([10 ** rng.uniform(-.7, 1.25), -10 ** rng.uniform(-.7, 1.25)])
                x = np.array([rng.uniform(.014, .42), rng.uniform(.59, .986)])
                if index % 3 == 0:
                    a, x = -a, 1 - x
            else:
                r = float(anchor.rho1 * np.exp(rng.uniform(-1.35, 1.3)))
                gap = (anchor.rho2 - anchor.rho1) * np.exp(rng.uniform(-1.1, 1.5))
                if index % 3 == 0:
                    gap = max(gap, r * (10 ** rng.uniform(.15, 2.25) - 1))
                s = min(1000., max(r + .001, r + gap))
                a = np.array(anchor.alpha1) + rng.normal(0., 1.6, 2)
                x = sigmoid(logit(anchor.u0) + rng.uniform(-1.2, 1.2, 2))
            yield family, AttackCase(f"{family}-{index:03d}", r, s, tuple(map(float, a)), tuple(map(float, x)), 24.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stored", help="work/continuation-round1.jsonl or compatible continuation artifact")
    modes.add_argument("--broad", action="store_true", help="independent C7b, C8 and mixed-rank families")
    modes.add_argument("--case", help="JSON AttackCase to refit from its original initial state")
    parser.add_argument("--bracket", nargs=2, type=float, metavar=("LOW", "HIGH"), help="elapsed Q-root bracket for --case")
    parser.add_argument("--count", type=int, default=60, help="new seeds per broad family")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--horizon", type=float, default=24.)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--family", choices=("c7b", "c8", "mixed-rank"))
    parser.add_argument("--replay", type=int, default=3, help="maximum number of broad finalists to refit")
    args = parser.parse_args()

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.case:
        if not args.bracket:
            parser.error("--case requires --bracket")
        case = AttackCase(**json.loads(args.case))
        emit({"stage": "replay", "case": case._asdict(), "results": _replay(case, {"bracket": args.bracket})})
        return
    if args.stored:
        rows, counts = _stored(args.stored)
        relative = max(rows, key=lambda item: item["M_upper"] or float("inf"))
        absolute = max(rows, key=lambda item: item["either_J_bounds"][1])
        seed = next(item for item in rows if item["axis"] == "seed")
        emit({"stage": "stored-summary", "counts": dict(counts), "relative": relative, "absolute": absolute})
        for name, row in (("relative", relative), ("absolute", absolute), ("seed", seed)):
            emit({"stage": "stored-replay", "type": name, "input": row,
                  "results": _replay(AttackCase(**row["case"]), row["event"])})
        return
    if not (args.count >= 0 and args.replay >= 0 and args.samples >= 12 and .002 <= args.horizon <= 1000):
        parser.error("invalid broad sample counts or horizon")
    candidates, counts = [], {}
    for family, case in _families(args.seed, args.count):
        if args.family and args.family != family:
            continue
        count = counts.setdefault(family, Counter())
        count["attempted"] += 1
        try:
            row = _scout(case, args.horizon, args.samples)
        except NUMERICAL_FAILURES as error:
            count["failed"] += 1
            emit({"stage": "broad-error", "family": family, "case": case._asdict(), "error": str(error)})
            continue
        count["rank_reversal"] += row["rank_reversal_u"] or row["rank_reversal_v"]
        for event in row["events"]:
            count[event["direction"]] += 1
            if event["resolved"] and event["direction"] == "up":
                count["resolved_up"] += 1
                count["J_u_nonnegative"] += event["J_u"] >= 0
                count["J_v_nonnegative"] += event["J_v"] >= 0
                count["both_J_nonnegative"] += min(event["J_u"], event["J_v"]) >= 0
                count["near_joint_equality"] += event["relative_joint_defect"] <= 1e-8
                candidates.append((event["relative_larger_J"], family, case, event))
        emit({"stage": "broad-scout", "family": family, **row})
    ranked = sorted(candidates, reverse=True, key=lambda item: item[0])
    for margin, family, case, event in ranked[:args.replay]:
        emit({"stage": "broad-replay", "family": family, "case": case._asdict(), "scout_margin": margin,
              "results": _replay(case, event)})
    emit({"stage": "broad-summary", "seed": args.seed, "counts": {k: dict(v) for k, v in counts.items()},
          "max_normalized_M": max((row[3]["M"] for row in ranked), default=None),
          "max_relative_larger_J": ranked[0][0] if ranked else None,
          "smallest_relative_joint_defect": min((row[3]["relative_joint_defect"] for row in ranked), default=None)})


if __name__ == "__main__":
    main()
