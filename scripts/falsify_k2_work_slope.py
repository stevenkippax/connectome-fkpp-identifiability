"""Test one-sided and joint slope equalities at upward Q=0 events."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, differential_evolution

from falsify_k2_cases import AttackCase
from falsify_k2_flow import SolverSettings, f, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow, solve_pair_tail
from falsify_k2_level_continuation import (NUMERICAL_FAILURES, Q_FLOOR, Q_SLOPE_FLOOR, _event as _level_event,
                                           _measure, _sign_brackets)
from falsify_k2_two_interval import averaged_field, paired_sample, shoot


SETTINGS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
AUTO_SETTINGS = SolverSettings(1e-12, 1e-14, "auto")
C7B = AttackCase("C7b", .17547888270240236, .610846949612748, (-.8200660799064746, .22245347319900513),
                 (.4118196202660086, .8596866209374964), 24.)
C8 = AttackCase("C8", 7., 7.1, (1.8526402117024945, -3.8526402117024945), (.22, .65), 24.)
LEVEL = AttackCase("level-return", .0025, .0077, (6., .32), (.05, .18), 11.947607909568582)
SLOPE_SEEDS = (LEVEL,
               LEVEL._replace(name="closest-relative", u0=(.05, .1175), tau=6.848279829811796),
               LEVEL._replace(name="near-fold", u0=(.1125, .18), tau=3.976073031840862))
THRESHOLD_SEED = LEVEL._replace(name="interior-threshold", alpha1=(6., -.002501457725947521), tau=656.325)
MOTION_SEEDS = (
    AttackCase("motion-projection", .0010093320290575278, .002159462613316366,
               (2.314598734244134, .5783007830431731), (.01863879668223182, .005004350250909587),
               14.824698822724544),
    AttackCase("motion-low-start", .0010091980024729728, .0023096893751157112,
               (2.812497960346092, .5134564379154786), (.00842956920448543, .002265735944228199),
               20.42215001935032),
)
OPTIONAL_PROJECTIONS = ("relative_E1", "relative_E2", "G", "G2")
VELOCITY_COMPONENTS = ("F1_u_0", "F1_u_1", "F2_v_0", "F2_v_1")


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
    one_minus_twice_u = -np.tanh(z / 2)
    mean_f1 = averaged_field(r, a, spread, p, one_minus_twice_u, gap)
    mean_f2 = averaged_field(s, b, spread, p, one_minus_twice_u, gap)
    e1, e2 = _dot(mean_f1, gap), _dot(mean_f2, gap)
    field_norms = [np.linalg.norm(field, axis=0) for field in (mean_f1, mean_f2)]
    relative_e1, relative_e2 = [
        np.divide(e, norm * terms["gap"], out=np.full_like(e, np.nan),
                  where=(norm > 1e-12) & (terms["gap"] > 1e-9))
        for e, norm in zip((e1, e2), field_norms)
    ]
    norm2_mean = (d2_u + d2_v) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = terms["Q_slope"] / norm2_mean
        upper_relative = np.maximum(j_u, j_v) / norm2_mean
        joint_relative = np.maximum(np.abs(j_u), np.abs(j_v)) / norm2_mean
        endpoint_imbalance = (d2_v - d2_u) / norm2_mean
        relative_q = terms["Q"] / (terms["Dbar_norm"] * terms["gap"])
    return {**terms, "D_u_norm_sq": d2_u, "D_v_norm_sq": d2_v,
            "J_u": j_u, "J_v": j_v, "M": normalized, "relative_larger_J": upper_relative,
            "relative_joint_defect": joint_relative, "relative_endpoint_imbalance": endpoint_imbalance,
            "mean_D_squared": norm2_mean,
            "relative_Q": relative_q,
            "E1": e1, "E2": e2, "Fbar1_norm": field_norms[0], "Fbar2_norm": field_norms[1],
            "relative_E1": relative_e1, "relative_E2": relative_e2,
            "G": 1 - normalized - relative_e1**2, "G2": 1 - normalized - relative_e2**2,
            **dict(zip(VELOCITY_COMPONENTS, (*f1_u, *f2_v))),
            "potential_split_defect": e2 - e1 - terms["Q"],
            "J_u_identity_defect": terms["Q_slope"] - d2_u - j_u,
            "J_v_identity_defect": terms["Q_slope"] - d2_v - j_v}


def _event(case, measure, bracket):
    # Optional angles and projection defects do not participate in the Q-root criteria.
    event = _level_event(case, lambda t: {k: v for k, v in measure(t).items() if k not in OPTIONAL_PROJECTIONS}, bracket)
    metrics = measure(event["tau"])
    for key in OPTIONAL_PROJECTIONS:
        value = metrics[key]
        event[key] = float(value) if np.isfinite(value) else None
    return event


def _stored_bound(case, alpha2, event):
    lipschitz = max(abs(b - a) for a, b in zip(case.alpha1, alpha2)) + 2 * (case.rho2 - case.rho1)
    deviation = lipschitz * event["gap"] / 2
    lower = max(0., event["Dbar_norm"] - deviation) ** 2
    upper = (event["Dbar_norm"] + deviation) ** 2
    return {"D_squared_endpoint_bounds": [lower, upper],
            "either_J_bounds": [event["Q_slope"] - upper, event["Q_slope"] - lower],
            "M_upper": event["Q_slope"] / lower if lower else None}


def _wall_growth(alpha, rho):
    a0, a1 = alpha
    center = (a0 + a1) / 2
    spread = (a0 - a1) / 2
    contrast = spread**2 / (np.hypot(rho, spread) + rho)
    return [float(center + contrast), float(-center + contrast)]


def _interior_equilibrium_reports(alpha, rho, wall_growth):
    if alpha[0] * alpha[1] >= 0:
        return None, None
    positive = int(alpha[1] > 0)
    rate, inhibition = alpha[positive], -alpha[1 - positive]
    c, product = rate / rho, rate / inhibition
    gap_to_one, gap_to_zero = 1 + c - product, product + c - 1
    if min(gap_to_one, gap_to_zero) <= 0:
        return None, None
    # If u is the positively growing state, v/u = y solves y*(c+y)=rate/inhibition.
    # Evaluate 1-y and u=(y+c-1)/c without cancellation at their respective walls.
    discriminant = np.hypot(c, 2 * np.sqrt(product))
    y = 2 * product / (c + discriminant)
    y_deficit = 2 * gap_to_one / (c + 2 + discriminant)
    deficit = y_deficit / c
    u = 1 - deficit if deficit <= .5 else gap_to_zero / (c * (1 + y))
    if y_deficit < .5:
        y = 1 - y_deficit
    state = np.empty(2)
    state[positive] = u
    state[1 - positive] = u * y
    if not np.all((0 < state) & (state < 1)):
        return None, None
    diagonal = alpha * (1 - 2 * state) - rho
    eigenvalues = np.linalg.eigvalsh(np.array([[diagonal[0], rho], [rho, diagonal[1]]]))
    spectral = float(eigenvalues[-1])
    defect = alpha * state * (1 - state) - rho * _laplace(state)
    slope_report = None
    if min(wall_growth) > 1e-8:
        slope_report = {"state": state.tolist(), "spectral_abscissa": spectral,
                        "field_defect": float(np.linalg.norm(defect)), "stable": spectral < 0.}
    residual = float(np.max(abs(defect)))
    threshold_report = {"u_star": state.tolist(), "jacobian_eigenvalues": eigenvalues.tolist(),
                        "residual": residual,
                        "stable": bool(spectral < -1e-10 and residual < 1e-11 * (1 + np.max(abs(alpha))))}
    return slope_report, threshold_report


def _regime_facts(case, z1, alpha2):
    a, b = np.array(case.alpha1), np.array(alpha2)
    r, s = case.rho1, case.rho2
    delta = r / s * b - a
    uvel, vvel = a - r * f(z1), b - s * f(z1)
    same_sign = bool(np.min(np.abs(delta)) > 1e-9 and delta[0] * delta[1] > 0.)
    aligned = bool(same_sign and np.max(np.sign(delta[0]) * np.r_[uvel, vvel]) < -1e-9)
    base, other = _wall_growth(a, r), _wall_growth(b, s)
    base_interior, base_equilibrium = _interior_equilibrium_reports(a, r, base)
    other_interior, other_equilibrium = _interior_equilibrium_reports(b, s, other)
    return {"delta": delta.tolist(), "strict_same_sign": same_sign, "strict_aligned_decreasing": aligned,
            "mixed_alpha1": bool(a[0] * a[1] < 0), "base_wall_growth": base, "v_wall_growth": other,
            "base_interior_equilibrium": base_interior, "v_interior_equilibrium": other_interior,
            "equilibria": [base_equilibrium, other_equilibrium],
            "base_interior_regime": bool(base_interior and base_interior["stable"]),
            "both_interior_regime": bool(base_interior and base_interior["stable"] and other_interior and other_interior["stable"]),
            "scan2_logit_velocity_u": uvel.tolist(), "scan2_logit_velocity_v": vvel.tolist()}


def _in_requested_regime(facts, interior, aligned):
    if interior and not (facts["mixed_alpha1"] and facts["strict_same_sign"] and facts["base_interior_regime"]):
        return False
    if interior == "both" and not facts["both_interior_regime"]:
        return False
    return not aligned or facts["strict_aligned_decreasing"]


def _usable(values):
    return ((values["gap"] > 1e-8) & (values["wall_distance"] > 1e-7) & (values["Dbar_norm"] > 1e-9)
            & np.isfinite(values["relative_Q"]))


def _negative(values):
    return _usable(values) & (values["Q"] < -1e-14) & (values["relative_Q"] < -1e-6)


def _scout(case, horizon, samples, *, regime=False, require_aligned=False):
    settings = SETTINGS[0]
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(speed, heterogeneity) < 1e-6:
        raise ValueError("near-stationary or homogeneous initial condition")
    facts = _regime_facts(case, first.z, shot.alpha) if regime else {}
    facts_valid = facts.get("strict_same_sign") and facts.get("mixed_alpha1") and facts.get("base_interior_regime")
    if regime and (not facts_valid or (require_aligned and not facts["strict_aligned_decreasing"])):
        return {"case": case._asdict(), "alpha2": shot.alpha.tolist(), **facts,
                "screened": "outside requested mixed interior regime", "events": []}
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, horizon, settings,
                           dense_output=True)

    def measure(t):
        return _slope_metrics(case, shot.alpha, *paired_sample(pair, t))

    grid = np.unique(np.r_[np.linspace(.001, horizon, samples), np.geomspace(.001, horizon, samples // 3)])
    values = measure(grid)
    turns = [brentq(lambda t: float(measure(t)["Q_slope"]), *bracket, xtol=5e-12)
             for bracket in _sign_brackets(grid, values["Q_slope"], Q_SLOPE_FLOOR / 10)]
    grid = np.unique(np.r_[grid, turns])
    values = measure(grid)
    events = [_event(case, measure, bracket) for bracket in _sign_brackets(grid, values["Q"], Q_FLOOR)]
    z, zv, _ = paired_sample(pair, grid)
    rank = np.r_[case.u0[0] - case.u0[1], first.z[0] - first.z[1], z[0] - z[1]]
    rank_v = np.r_[case.u0[0] - case.u0[1], shot.flow.z[0] - shot.flow.z[1], zv[0] - zv[1]]
    negative = np.flatnonzero(_negative(values))
    valid = negative if len(negative) else np.flatnonzero(_usable(values))
    lowest_q = min(valid, key=lambda index: values["relative_Q"][index]) if len(valid) else None
    pocket = None if lowest_q is None else {"tau": float(grid[lowest_q]),
                                           **{k: float(v[lowest_q]) if np.isfinite(v[lowest_q]) else None
                                              for k, v in values.items()}}
    return {"case": case._asdict(), "alpha2": shot.alpha.tolist(), "events": events,
            "Q_minimum": pocket, "negative_Q_samples": int(len(negative)), **facts,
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
                         "alpha2": shot.alpha.tolist(), **checked, **_regime_facts(case, u.at(1.), shot.alpha),
                         "scan2_logit_mismatch": float(np.max(np.abs(v.at(1.) - u.at(1.)))),
                         "u3": sigmoid(u.at(t)).tolist(), "v3": sigmoid(v.at(t)).tolist(),
                         "scan3_gap": sigmoid_difference(v.at(t), u.at(t)).tolist()})
        except NUMERICAL_FAILURES as error:
            rows.append({"method": settings.method, "resolved": False, "error": str(error)})
    return rows


def _replay_q_sample(case, tau):
    rows = []
    for settings in SETTINGS:
        try:
            _, shot, _, _ = shoot(case, settings, False)
            start = logit(case.u0)
            u = solve_flow(case.rho1, case.alpha1, start, 1 + tau, settings, dense_output=True)
            v = solve_flow(case.rho2, shot.alpha, start, 1 + tau, settings, dense_output=True)
            gap = sigmoid_difference(v.z, u.z)
            metric = _slope_metrics(case, shot.alpha, u.z, v.z, gap)
            rows.append({"method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                         "tau": tau, "alpha2": shot.alpha.tolist(), **_regime_facts(case, u.at(1.), shot.alpha),
                         **{k: float(val) if np.isfinite(val) else None for k, val in metric.items()},
                         "negative_resolved": bool(_negative(metric)), "state_gap": gap.tolist(),
                         "independent_scan2_logit_gap": float(np.max(np.abs(v.at(1.) - u.at(1.))))})
        except NUMERICAL_FAILURES as error:
            rows.append({"method": settings.method, "error": str(error), "negative_resolved": False})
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


def _regime_inputs(path, counts):
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") != "case" or "case" not in row:
            continue
        counts["stored_designs"] += 1
        try:
            case = AttackCase(**row["case"])
        except TypeError:
            counts["stored_invalid_case"] += 1
            continue
        a0, a1 = case.alpha1
        delta = row.get("delta_original")
        if delta is None:
            counts["stored_no_fit"] += 1
            continue
        if min(abs(x) for x in delta) <= 1e-9 or delta[0] * delta[1] <= 0.:
            counts["stored_outside_same_sign"] += 1
            continue
        if a0 * a1 >= 0:
            counts["stored_not_mixed"] += 1
            continue
        if min(_wall_growth(case.alpha1, case.rho1)) <= 1e-8:
            counts["stored_base_wall_not_repelling"] += 1
            continue
        yield case


def _de_case(point):
    r, gap, a, b = np.exp(point[:4])
    x = sigmoid(point[4:6])
    return AttackCase("regime-a-de", float(r), float(r + gap), (-float(a), float(b)),
                      tuple(map(float, x)), float(np.exp(point[6])))


def _de_pocket(case, *, require_aligned):
    settings = SETTINGS[0]
    a0, a1 = case.alpha1
    if a0 * a1 >= 0 or min(_wall_growth(case.alpha1, case.rho1)) < 1e-8:
        return None
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(speed, heterogeneity) < 1e-6:
        return None
    facts = _regime_facts(case, first.z, shot.alpha)
    if not facts["strict_same_sign"] or (require_aligned and not facts["strict_aligned_decreasing"]):
        return None
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, case.tau, settings)
    values = _slope_metrics(case, shot.alpha, pair.z_base, pair.z_other, pair.utility_difference)
    if not _usable(values):
        return None
    return {"case": case._asdict(), "alpha2": shot.alpha.tolist(), **facts,
            **{key: float(val) if np.isfinite(val) else None for key, val in values.items()},
            "negative_resolved": bool(_negative(values))}


def _search_pocket(anchor, tau, *, seed, horizon, generations, population, require_aligned):
    r, s = anchor.rho1, anchor.rho2
    a0, a1 = anchor.alpha1
    x = anchor.u0
    if a0 > 0.:
        a0, a1, x = a1, a0, x[::-1]
    center = np.r_[np.log([r, s - r, -a0, a1]), logit(x), np.log(np.clip(tau, .002, horizon))]
    width = np.array([.68, .95, .69, .69, .85, .85, 1.4])
    lo = np.maximum(center - width, np.r_[np.log([.001, .001, .002, .002]), logit([1e-5, 1e-5]), np.log(.001)])
    hi = np.minimum(center + width, np.r_[np.log([200., 600., 50., 50.]), logit([1 - 1e-5] * 2), np.log(horizon)])
    if np.any(lo >= hi):
        raise ValueError("DE seed does not overlap the parameter box")
    best, stats = None, Counter()

    def objective(point):
        nonlocal best
        stats["evaluated"] += 1
        try:
            row = _de_pocket(_de_case(point), require_aligned=require_aligned)
        except NUMERICAL_FAILURES:
            stats["failed_fit_or_solver"] += 1
            return 3.
        if row is None:
            stats["screened"] += 1
            return 2.
        stats["accepted"] += 1
        stats["negative_resolved"] += row["negative_resolved"]
        if (best is None or row["negative_resolved"] > best["negative_resolved"] or
                (row["negative_resolved"] == best["negative_resolved"] and row["relative_Q"] < best["relative_Q"])):
            best = row
        return row["relative_Q"]

    differential_evolution(objective, list(zip(lo, hi)), maxiter=generations, popsize=population,
                           seed=seed, x0=np.clip(center, lo, hi), polish=False, workers=1)
    return best, stats


def _regime_campaign(args, emit):
    counts = Counter()
    lowest, returns, pockets = [], [], []

    def collect(row):
        if "screened" in row:
            counts["newly_screened"] += 1
            return
        counts["accepted_mixed_same_sign"] += 1
        counts["aligned_subset"] += row["strict_aligned_decreasing"]
        counts["both_interior_subset"] += row["both_interior_regime"]
        counts["negative_Q_cases"] += row["negative_Q_samples"] > 0
        pocket = row["Q_minimum"]
        if pocket is not None:
            lowest.append((pocket["relative_Q"], row))
            if row["negative_Q_samples"] > 0:
                pockets.append((pocket["relative_Q"], AttackCase(**row["case"]), pocket))
        for event in row["events"]:
            if event["resolved"]:
                counts[event["direction"]] += 1
                if event["direction"] == "up":
                    counts["J_u_nonnegative"] += event["J_u"] >= 0.
                    counts["J_v_nonnegative"] += event["J_v"] >= 0.
                    counts["both_J_nonnegative"] += min(event["J_u"], event["J_v"]) >= 0.
                    returns.append((event["relative_larger_J"], AttackCase(**row["case"]), event))

    for case in _regime_inputs(args.regime_input, counts):
        try:
            row = _scout(case, args.horizon, args.samples, regime=True, require_aligned=args.require_aligned)
        except NUMERICAL_FAILURES as error:
            counts["refit_or_solver_failed"] += 1
            emit({"stage": "regime-error", "case": case._asdict(), "error": str(error)})
            continue
        collect(row)
        emit({"stage": "regime-scout", **row})

    if args.de_generations:
        anchors = [(C7B, 1.)]
        for _, candidate in sorted(lowest, key=lambda item: item[0]):
            case = AttackCase(**candidate["case"])
            if case.u0 != C7B.u0:
                anchors.append((case, candidate["Q_minimum"]["tau"]))
            if len(anchors) >= args.de_seeds:
                break
        for index, (case, tau) in enumerate(anchors[:args.de_seeds]):
            try:
                best, stats = _search_pocket(case, tau, seed=args.seed + index, horizon=args.horizon,
                                             generations=args.de_generations, population=args.de_popsize,
                                             require_aligned=args.require_aligned)
            except NUMERICAL_FAILURES as error:
                emit({"stage": "regime-de-error", "anchor": case.name, "error": str(error)})
                continue
            counts.update({f"de_{key}": value for key, value in stats.items()})
            emit({"stage": "regime-de", "anchor": case.name, "counts": dict(stats), "best": best})
            if best is not None and best["negative_resolved"]:
                candidate = AttackCase(**best["case"])
                pockets.append((best["relative_Q"], candidate, {"tau": candidate.tau}))
                try:
                    row = _scout(candidate, args.horizon, args.samples, regime=True, require_aligned=args.require_aligned)
                except NUMERICAL_FAILURES as error:
                    emit({"stage": "regime-de-trace-error", "case": candidate._asdict(), "error": str(error)})
                else:
                    collect(row)
                    emit({"stage": "regime-de-trace", **row})

    for _, case, pocket in sorted(pockets, key=lambda item: item[0])[:max(1, args.replay)]:
        replay = _replay_q_sample(case, pocket["tau"])
        counts["verified_negative_pockets"] += all(row["negative_resolved"] and row["strict_same_sign"] for row in replay)
        emit({"stage": "regime-negative-replay", "case": case._asdict(), "results": replay})
    for _, case, event in sorted(returns, reverse=True, key=lambda item: item[0])[:args.replay]:
        emit({"stage": "regime-upward-replay", "case": case._asdict(), "results": _replay(case, event)})
    emit({"stage": "regime-summary", "counts": dict(counts),
          "lowest_stored_relative_Q": min((item[0] for item in lowest), default=None),
          "max_upward_relative_J": max((item[0] for item in returns), default=None)})


def _slope_candidate(anchor, offset, *, epsilon_span=None):
    if not np.any(offset):
        return anchor._replace(name=f"slope-{anchor.name}")
    lower_width = min(.62, np.log(anchor.rho1 / .001))
    width = lower_width if offset[0] < 0. else .62
    r = max(.001, anchor.rho1 * np.exp(width * offset[0]))
    gap = (anchor.rho2 - anchor.rho1) * np.exp(.70 * offset[1])
    if epsilon_span is None:
        alpha = np.array(anchor.alpha1) + np.array([1.15, .16]) * offset[2:4]
    else:
        fast, slow = anchor.alpha1
        critical = anchor.rho1 / (1 + anchor.rho1 / fast)
        epsilon0 = (-slow - critical) / critical
        fast = fast * np.exp(.42 * offset[2])
        epsilon = epsilon0 * np.exp(epsilon_span * offset[3])
        alpha = (fast, -(r / (1 + r / fast)) * (1 + epsilon))
    start = sigmoid(logit(anchor.u0) + np.array([.65, .72]) * offset[4:])
    return anchor._replace(name=f"slope-{anchor.name}", rho1=float(r), rho2=float(r + gap),
                           alpha1=tuple(map(float, alpha)), u0=tuple(map(float, start)))


def _anchored_upward(case, hint, horizon, settings=SETTINGS[0], *, original=False, window=None,
                     interior=None, aligned=False, min_D_squared=0., long_clock=False, log_grid=False):
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(speed, heterogeneity) <= 1e-6:
        return None
    facts = _regime_facts(case, first.z, shot.alpha)
    if not _in_requested_regime(facts, interior, aligned):
        return None
    lower_scale, upper_scale = (.31, 2.95) if long_clock else (.48, 1.85)
    lower, upper = window or (max(.001, lower_scale * hint), min(horizon, upper_scale * hint + .1))
    if not lower < hint < upper:
        return None
    if original:
        start = logit(case.u0)
        u = solve_flow(case.rho1, case.alpha1, start, 1 + upper, settings, dense_output=True)
        v = solve_flow(case.rho2, shot.alpha, start, 1 + upper, settings, dense_output=True)

        def measure(t):
            z, zv = u.at(1 + t), v.at(1 + t)
            return _slope_metrics(case, shot.alpha, z, zv, sigmoid_difference(zv, z))

        mismatch = float(np.max(np.abs(v.at(1.) - u.at(1.))))
        facts = _regime_facts(case, u.at(1.), shot.alpha)
        if not _in_requested_regime(facts, interior, aligned):
            return None
        tail_solver = [u.method, v.method]
    else:
        pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, upper, settings,
                               dense_output=True)

        def measure(t):
            return _slope_metrics(case, shot.alpha, *paired_sample(pair, t))

        mismatch = float(np.max(np.abs(shot.residual)))
        tail_solver = pair.method

    grid = np.unique(np.r_[np.linspace(lower, upper, 35), hint])
    if log_grid:
        grid = np.unique(np.r_[grid, np.geomspace(lower, upper, 30)])
    values = measure(grid)
    turns = [brentq(lambda t: float(measure(t)["Q_slope"]), *edge, xtol=5e-12)
             for edge in _sign_brackets(grid, values["Q_slope"], Q_SLOPE_FLOOR / 10)]
    grid = np.unique(np.r_[grid, turns])
    values = measure(grid)["Q"]
    roots = [_event(case, measure, edge) for edge in _sign_brackets(grid, values, Q_FLOOR)
             if float(measure(edge[0])["Q"]) < 0 < float(measure(edge[1])["Q"])]
    resolved = [event for event in roots if event["resolved"] and event["direction"] == "up"
                and event["mean_D_squared"] > min_D_squared]
    if not resolved:
        return None
    event = min(resolved, key=lambda item: abs(item["tau"] - hint))
    alternatives = [abs(item["tau"] - event["tau"]) for item in resolved if item is not event]
    return {**event, "case": case._asdict(), "alpha2": shot.alpha.tolist(), "initial_speed": speed,
            "scan2_logit_mismatch": mismatch, "method": settings.method, "original": original,
            "tail_solver": tail_solver, "next_upward_spacing": min(alternatives, default=None), **facts}


def _slope_line(anchor, offset, horizon, *, settings=SETTINGS[0], case_options=None, event_options=None):
    """Retain the same locally resolved upward event along a parameter segment."""
    try:
        initial = _anchored_upward(anchor, anchor.tau, horizon, settings, **(event_options or {}))
    except NUMERICAL_FAILURES:
        return []
    if initial is None:
        return []
    line = [{"fraction": 0., **initial}]
    fraction, step = 0., .2
    while fraction < 1.:
        candidate_fraction = min(1., fraction + step)
        case = _slope_candidate(anchor, candidate_fraction * offset, **(case_options or {}))
        hint = line[-1]["tau"]
        try:
            event = _anchored_upward(case, hint, horizon, settings, **(event_options or {}))
        except NUMERICAL_FAILURES:
            event = None
        max_jump = max(.18, .18 * hint)
        if event is not None:
            spacing = [entry["next_upward_spacing"] for entry in (line[-1], event)
                       if entry["next_upward_spacing"] is not None]
            if spacing:
                max_jump = min(max_jump, .45 * min(spacing))
        if event is None or abs(event["tau"] - hint) > max_jump:
            step /= 2
            if step < .00625:
                break
            continue
        fraction = candidate_fraction
        line.append({"fraction": fraction, **event})
        step = min(.2, 1.5 * step)
    return line


def _verify_slope_bracket(anchor, offset, horizon, left, right, field, *, case_options=None, event_options=None,
                          moderate_motion=False):
    methods = []
    left_fraction, right_fraction = left["fraction"], right["fraction"]
    for settings in SETTINGS:
        def measure(fraction):
            weight = (fraction - left_fraction) / (right_fraction - left_fraction)
            hint = (1 - weight) * left["tau"] + weight * right["tau"]
            case = _slope_candidate(anchor, fraction * offset, **(case_options or {}))
            event = _anchored_upward(case, hint, horizon, settings, original=True, **(event_options or {}))
            if event is None or abs(event["tau"] - hint) > max(.10, .12 * hint):
                raise ValueError("independent original trajectory lost the local upward branch")
            if event[field] is None:
                raise ValueError("requested equality is undefined at an unresolved gap or field scale")
            if moderate_motion and not _moderate_motion(case, event)["qualified"]:
                raise ValueError("independent bracket exits the moderate-motion sector")
            return event

        try:
            endpoints = [measure(left_fraction), measure(right_fraction)]
            values = [item[field] for item in endpoints]
            if values[0] * values[1] >= 0. or (field == "G" and min(map(abs, values)) <= 1e-10):
                raise ValueError("independent original shots do not bracket the requested equality")
            fraction = brentq(lambda a: measure(a)[field], left_fraction, right_fraction, xtol=1e-8)
            methods.append({"method": settings.method, "bracket_values": values, "endpoints": endpoints,
                            "fraction": fraction, "event": measure(fraction)})
        except NUMERICAL_FAILURES as error:
            methods.append({"method": settings.method, "error": str(error)})
    return methods


def _E1_sign(event):
    angle = event["relative_E1"]
    if angle is None or abs(angle) <= 1e-9 or abs(event["E1"]) <= 1e-15:
        return 0
    return 1 if event["E1"] > 0. else -1


def _conditional_score(objective, event):
    if objective == "one-sided":
        return -event["relative_larger_J"]
    if objective == "joint":
        return event["relative_joint_defect"]
    if objective == "projection":
        return event["G"]
    if _E1_sign(event):
        return event["relative_E1"] * (1. if objective == "E1-min" else -1.)
    return None


def _moderate_motion(case, event):
    rates = np.array([case.alpha1, event["alpha2"]])
    smallest = np.min(np.abs(rates), axis=1)
    largest = np.max(np.abs(rates), axis=1)
    ratios = [float(hi / lo) if lo > 0. else None for lo, hi in zip(smallest, largest)]
    speeds = np.array([event[key] for key in VELOCITY_COMPONENTS]).reshape(2, 2)
    max_speed = np.max(np.abs(speeds), axis=1)
    min_speed = np.min(np.abs(speeds), axis=1)
    balanced = np.divide(min_speed, max_speed, out=np.zeros(2), where=max_speed > 0.)
    same_sign = bool(np.all(np.prod(rates, axis=1) > 0.))
    base_ratio = ratios[0] is not None and 1.5 <= ratios[0] <= 6.
    moving = bool(np.all((balanced >= .05) & (max_speed >= 1e-4)))
    ratio_loss = 1. if ratios[0] is None else max(0., np.log(1.5 / ratios[0]), np.log(ratios[0] / 6.))
    motion_loss = np.sum(np.maximum(0., 1 - balanced / .05) + np.maximum(0., 1 - max_speed / 1e-4))
    return {"qualified": same_sign and base_ratio and moving, "same_sign_rates": same_sign,
            "base_ratio_qualified": base_ratio, "rate_ratios": ratios, "moving": moving,
            "common_rate_sign": bool(np.min(rates) > 0 or np.max(rates) < 0),
            "both_ratios_qualified": all(ratio is not None and 1.5 <= ratio <= 6. for ratio in ratios),
            "qualification_deficit": float(float(not same_sign) + ratio_loss + motion_loss),
            "endpoint_physical_velocities": speeds.tolist(), "relative_min_endpoint_speeds": balanced.tolist(),
            "minimum_moving_fraction": float(np.min(balanced)),
            "max_endpoint_speeds": max_speed.tolist()}


def _motion_candidate(anchor, offset, horizon):
    r = float(np.clip(anchor.rho1 * np.exp(1.1 * offset[0]), .001, 999.999))
    gap = float((anchor.rho2 - anchor.rho1) * np.exp(1.4 * offset[1]))
    rates = np.abs(anchor.alpha1)
    fast = int(np.argmax(rates))
    slow = 1 - fast
    ratio = float(np.clip(rates[fast] / rates[slow] * np.exp(.8 * offset[3]), 1.5, 6.))
    rates[slow] = np.clip(rates[slow] * np.exp(.9 * offset[2]), .002, 50. / ratio)
    rates[fast] = rates[slow] * ratio
    direction = np.sign(anchor.alpha1[0])
    # Use the particle-hole chart for decreasing growth, then restore the original sign.
    z = direction * logit(anchor.u0)
    z[fast] += (2.3 if offset[4] < 0 else 1.) * offset[4]
    z[slow] += 1.5 * offset[5]
    limit = logit([1e-5, 1 - 1e-5])
    start = sigmoid(direction * np.clip(z, *limit))
    upper = min(horizon, max(1., 1.85 * anchor.tau + .2))
    hint = float(np.clip(anchor.tau * np.exp(.82 * offset[6]), .00101, .999 * upper))
    case = AttackCase(f"motion-{anchor.name}", r, min(1000., r + gap), tuple(direction * rates), tuple(start), hint)
    return case, (.001, upper)


def _motion_admissible(motion):
    return (motion["common_rate_sign"] and motion["both_ratios_qualified"]
            and min(motion["max_endpoint_speeds"]) >= 1e-4)


def _motion_population(args, emit, seeds, round_index, event_options):
    anchors = [case for case in seeds if min(case.alpha1) > 0 or max(case.alpha1) < 0]
    counts = Counter()
    candidates = []
    if not anchors:
        emit({"stage": "motion-summary", "round": round_index + 1, "counts": dict(counts),
              "best_partial": None, "reason": "no same-sign seed"})
        return None
    seed = args.seed + 1009 * round_index
    rng = np.random.default_rng(seed)
    radius = .72**round_index
    population = rng.uniform(-radius, radius, size=(max(len(anchors), 8 * args.de_popsize), 8))
    population[:, 0] = rng.integers(len(anchors), size=len(population))
    population[:len(anchors), 0] = np.arange(len(anchors))
    population[:len(anchors), 1:] = 0.
    for i in (4, 5, 7):
        subset = population[len(anchors)::2, i]
        subset[:] = -np.abs(subset)

    def objective(point):
        counts["evaluated"] += 1
        anchor = anchors[int(np.clip(np.rint(point[0]), 0, len(anchors) - 1))]
        case, window = _motion_candidate(anchor, point[1:], args.horizon)
        try:
            event = _anchored_upward(case, case.tau, args.horizon, AUTO_SETTINGS, window=window,
                                     log_grid=True, **event_options)
        except NUMERICAL_FAILURES:
            counts["failed_fit_or_solver"] += 1
            return 3.
        if event is None:
            counts["no_resolved_upward_root"] += 1
            return 2.
        counts["resolved_upward_roots"] += 1
        motion = _moderate_motion(case, event)
        event["moderate_motion"] = motion
        if not _motion_admissible(motion):
            counts["outside_motion_sector"] += 1
            ratio_losses = [1. if ratio is None else max(0., np.log(1.5 / ratio), np.log(ratio / 6.))
                            for ratio in motion["rate_ratios"]]
            speed_loss = max(0., 1 - min(motion["max_endpoint_speeds"]) / 1e-4)
            return 1. + .2 * (not motion["common_rate_sign"]) + .3 * np.tanh(sum(ratio_losses) + speed_loss)
        counts["admissible_upward_roots"] += 1
        counts["moving_at_least_five_percent"] += motion["moving"]
        minimum = motion["minimum_moving_fraction"]
        candidates.append((minimum, event, case))
        return -minimum

    differential_evolution(objective, [(0., float(len(anchors) - 1))] + [(-radius, radius)] * 7,
                           maxiter=args.de_generations, init=population, seed=seed, polish=False, workers=1)
    ranked = sorted(candidates, key=lambda item: (-item[0], item[1]["tau"]))
    emit({"stage": "motion-summary", "round": round_index + 1, "counts": dict(counts), "seed": seed,
          "best_partial": ranked[0][1] if ranked else None})
    seen, verified = set(), []
    for minimum, event, case in ranked:
        key = (case.rho1, case.rho2, case.alpha1, case.u0, event["tau"])
        if key in seen:
            continue
        seen.add(key)
        results = _replay(case, event)
        for row in results:
            if row.get("resolved"):
                row["moderate_motion"] = _moderate_motion(case, row)
        reproduced = all(row.get("resolved") and row["direction"] == "up"
                         and _motion_admissible(row["moderate_motion"])
                         and abs(row["tau"] - event["tau"]) < 2e-5
                         and abs(row["moderate_motion"]["minimum_moving_fraction"] - minimum) < 1e-6
                         for row in results)
        confirmed = min((row["moderate_motion"]["minimum_moving_fraction"] for row in results),
                        default=None) if reproduced else None
        emit({"stage": "motion-replay", "round": round_index + 1, "candidate": event,
              "original_replays": results, "reproduced": reproduced, "confirmed_minimum_moving_fraction": confirmed,
              "both_originals_at_least_five_percent": confirmed is not None and confirmed >= .05})
        if reproduced:
            verified.append((confirmed, case._replace(tau=event["tau"])))
        if len(verified) >= max(1, args.replay) or len(seen) >= max(4, 4 * args.replay):
            break
    if not verified:
        return None
    minimum, winner = max(verified, key=lambda item: item[0])
    emit({"stage": "motion-round-winner", "round": round_index + 1, "next_anchor": winner._asdict(),
          "confirmed_minimum_moving_fraction": minimum})
    return winner


def _parse_conditional_anchor(raw):
    row = json.loads(raw)
    case = AttackCase(**row)
    if (not isinstance(case.name, str) or not case.name.strip()
            or not isinstance(case.alpha1, (tuple, list)) or len(case.alpha1) != 2
            or not isinstance(case.u0, (tuple, list)) or len(case.u0) != 2):
        raise ValueError("anchor requires a nonempty name, two rates, and two initial states")
    numbers = (case.rho1, case.rho2, *case.alpha1, *case.u0, case.tau)
    if (not all(type(value) in (int, float) and np.isfinite(value) for value in numbers)
            or not .001 <= case.rho1 < case.rho2 <= 1000
            or not all(-50 <= rate <= 50 for rate in case.alpha1)
            or not all(1e-5 <= state <= 1 - 1e-5 for state in case.u0)
            or not .001 < case.tau < 1000):
        raise ValueError("anchor parameters must lie within the study box, with .001 < tau < 1000")
    return case._replace(alpha1=tuple(case.alpha1), u0=tuple(case.u0))


def _conditional_campaign(args, emit):
    potential_objectives = {"min": ("E1-min",), "max": ("E1-max",), "both": ("E1-min", "E1-max")}
    objectives = (potential_objectives[args.conditional_e1] if args.conditional_e1
                  else args.conditional_objectives or ("one-sided", "joint"))
    threshold = args.conditional_family == "interior-threshold"
    settings = AUTO_SETTINGS if threshold else SETTINGS[0]
    case_options = {"epsilon_span": args.threshold_epsilon_log_span} if threshold else {}
    event_options = {"interior": args.require_interior_same_sign, "aligned": args.require_aligned,
                     "min_D_squared": max(args.conditional_min_D_squared, 1e-20 if threshold else 0.),
                     "long_clock": threshold}

    def report_seed(case, anchor, **metadata):
        replays = _replay(case, anchor) if args.conditional_seed_only else None
        if args.conditional_moderate_motion or "motion" in objectives:
            anchor["moderate_motion"] = _moderate_motion(case, anchor)
            for item in replays or ():
                if item.get("resolved"):
                    item["moderate_motion"] = _moderate_motion(case, item)
        emit({"stage": "conditional-seed", "family": args.conditional_family, "event": anchor,
              "original_replays": replays, **metadata})

    seeds = MOTION_SEEDS if objectives == ("motion",) else SLOPE_SEEDS
    if threshold:
        lower, upper = args.threshold_bracket
        reference = THRESHOLD_SEED._replace(tau=(lower + upper) / 2)
        anchor = _anchored_upward(reference, reference.tau, args.horizon, settings,
                                  window=args.threshold_bracket, **event_options)
        if anchor is None:
            emit({"stage": "conditional-seed-error", "family": args.conditional_family,
                  "case": reference._asdict(), "window": args.threshold_bracket,
                  "error": "no resolved upward Q root in the seed window under the requested filters"})
            return
        event_options["min_D_squared"] = max(event_options["min_D_squared"], anchor["mean_D_squared"] * 1e-8)
        seeds = (reference._replace(tau=anchor["tau"]),)
        report_seed(seeds[0], anchor, minimum_candidate_D_squared=event_options["min_D_squared"])
    elif args.conditional_anchor or args.conditional_seed_only:
        accepted = []
        for case in args.conditional_anchor or seeds:
            try:
                anchor = _anchored_upward(case, case.tau, args.horizon, settings, **event_options)
                error = "no resolved upward Q root near the supplied time hint"
            except NUMERICAL_FAILURES as failure:
                anchor, error = None, str(failure)
            if anchor is None:
                emit({"stage": "conditional-seed-error", "family": args.conditional_family,
                      "case": case._asdict(), "error": error})
            else:
                isolated = case._replace(tau=anchor["tau"])
                accepted.append(isolated)
                report_seed(isolated, anchor, input_hint=case.tau)
        seeds = tuple(accepted)
    if args.conditional_seed_only or not seeds:
        return

    for index, objective_name in enumerate(objectives):
        round_seeds = MOTION_SEEDS if objective_name == "motion" and not args.conditional_anchor else seeds
        for round_index in range(args.conditional_rounds):
            if objective_name == "motion":
                winner = _motion_population(args, emit, round_seeds, round_index, event_options)
            else:
                winner = _conditional_population(args, emit, objective_name, index, round_index, round_seeds,
                                                 settings, case_options, event_options)
            if winner is None:
                break
            round_seeds = (winner,)


def _conditional_population(args, emit, objective_name, index, round_index, seeds,
                            settings, case_options, event_options):
    random_seed = args.seed + index + 1009 * round_index
    rng = np.random.default_rng(random_seed)
    radius = .75**round_index
    population = rng.uniform(-radius, radius, size=(max(len(seeds), args.de_popsize * 7), 7))
    population[:, 0] = rng.integers(len(seeds), size=len(population))
    population[:len(seeds), 0] = np.arange(len(seeds))
    population[:len(seeds), 1:] = 0.
    candidates, counts = [], Counter()
    sign_challenges = {}
    e1_counts = Counter({"negative": 0, "positive": 0, "unresolved": 0})

    def objective(point):
        anchor = seeds[int(np.clip(np.rint(point[0]), 0, len(seeds) - 1))]
        offset = np.array(point[1:])
        counts["evaluated"] += 1
        case = _slope_candidate(anchor, offset, **case_options)
        try:
            event = _anchored_upward(case, anchor.tau, args.horizon, settings, **event_options)
        except NUMERICAL_FAILURES:
            counts["failed_fit_or_solver"] += 1
            return 3.
        if event is None:
            counts["no_resolved_upward_root"] += 1
            return 2.9 if args.conditional_moderate_motion else 2.
        counts["resolved_upward_roots"] += 1
        counts["J_u_nonnegative"] += event["J_u"] >= 0.
        counts["J_v_nonnegative"] += event["J_v"] >= 0.
        if args.conditional_moderate_motion:
            motion = _moderate_motion(case, event)
            event["moderate_motion"] = motion
            for key in ("same_sign_rates", "base_ratio_qualified", "moving", "qualified"):
                counts["motion_" + key] += motion[key]
            if not motion["qualified"]:
                deficit = motion["qualification_deficit"]
                return 2. + .8 * deficit / (1 + deficit)
            counts["motion_E1_nonpositive"] += event["E1"] <= 0.
            counts["motion_J_u_nonnegative"] += event["J_u"] >= 0.
            counts["motion_J_v_nonnegative"] += event["J_v"] >= 0.
        sign = _E1_sign(event)
        e1_counts["negative" if sign < 0 else "positive" if sign > 0 else "unresolved"] += 1
        score = _conditional_score(objective_name, event)
        if score is None:
            return 2.
        result = (score, anchor, offset, event)
        candidates.append(result)
        for field in ("J_u", "J_v"):
            key = (anchor.name, field)
            if event[field] >= 0 and key not in sign_challenges:
                sign_challenges[key] = result
        if objective_name == "projection":
            counts["projection_nonpositive"] += score <= 0.
            key = (anchor.name, "G")
            if score <= 0. and key not in sign_challenges:
                sign_challenges[key] = result
        if args.conditional_moderate_motion and objective_name == "E1-min" and event["E1"] <= 0.:
            sign_challenges.setdefault((anchor.name, "E1"), result)
        return score

    differential_evolution(objective, [(0., float(len(seeds) - 1))] + [(-radius, radius)] * 6,
                           maxiter=args.de_generations, init=population, seed=random_seed,
                           polish=False, workers=1)
    ranked = sorted(candidates, key=lambda item: item[0])
    potentials = [item[3] for item in ranked if _E1_sign(item[3])]
    emit({"stage": "conditional-summary", "family": args.conditional_family,
          "objective": objective_name, "round": round_index + 1, "offset_radius": radius, "counts": dict(counts),
          "E1_sign_counts": dict(e1_counts),
          "E1_minimum": min(potentials, key=lambda event: event["E1"], default=None),
          "E1_maximum": max(potentials, key=lambda event: event["E1"], default=None),
          "relative_E1_minimum": min(potentials, key=lambda event: event["relative_E1"], default=None),
          "relative_E1_maximum": max(potentials, key=lambda event: event["relative_E1"], default=None),
          "best_untraced": ranked[0][3] if ranked else None})
    finalists = list(sign_challenges.values())
    finalists.extend(ranked[:max(4, 4 * args.replay)])
    if args.conditional_rounds > 1:
        # Keep every starting point eligible when moving to a smaller search region.
        finalists.extend(entry for entry in ranked if not np.any(entry[2]))
    seen = set()
    connected_count = 0
    winners = []
    challenge_keys = {(entry[1].name, tuple(entry[2])) for entry in sign_challenges.values()}
    for score, anchor, offset, event in finalists:
        key = anchor.name, tuple(offset)
        if key in seen:
            continue
        if connected_count >= max(1, args.replay) and key not in challenge_keys and key[1] != (0.,) * 6:
            continue
        seen.add(key)
        line = _slope_line(anchor, offset, args.horizon, settings=settings, case_options=case_options,
                           event_options=event_options)
        if args.conditional_moderate_motion:
            for row in line:
                row["moderate_motion"] = _moderate_motion(AttackCase(**row["case"]), row)
        connected = bool(line and line[-1]["fraction"] == 1.
                         and abs(line[-1]["tau"] - event["tau"]) < 2e-5)
        report = {"stage": "conditional-line", "family": args.conditional_family,
                  "objective": objective_name, "round": round_index + 1, "anchor": anchor._asdict(),
                  "offset": offset.tolist(), "score": score, "connected": connected,
                  "candidate": event, "line": line}
        if connected:
            candidate_case = AttackCase(**event["case"])
            endpoint_replays = _replay(candidate_case, line[-1])
            report["endpoint_replays"] = endpoint_replays
            if args.conditional_moderate_motion:
                for replay in endpoint_replays:
                    if replay.get("resolved"):
                        replay["moderate_motion"] = _moderate_motion(candidate_case, replay)
            report["endpoint_replays_qualified"] = all(item.get("resolved") and item["direction"] == "up"
                and _in_requested_regime(item, args.require_interior_same_sign, args.require_aligned)
                and (not args.conditional_moderate_motion or item["moderate_motion"]["qualified"])
                and item["mean_D_squared"] > event_options["min_D_squared"] for item in endpoint_replays)
            if report["endpoint_replays_qualified"]:
                scores = [_conditional_score(objective_name, item) for item in endpoint_replays]
                reproduced = all(value is not None and abs(value - score) <= 1e-5 for value in scores)
                reproduced &= all(abs(item["tau"] - line[-1]["tau"]) <= 2e-5 for item in endpoint_replays)
                report["endpoint_replays_reproduced"] = reproduced
                report["endpoint_positive_J"] = {
                    field: all(item[field] > 0. for item in endpoint_replays) for field in ("J_u", "J_v")
                }
                report["endpoint_joint_relative_upper"] = max(item["relative_joint_defect"] for item in endpoint_replays)
                if reproduced:
                    connected_count += 1
                    winners.append((max(scores), event))
            reports = []
            fields = ("J_u", "J_v", "E1") if objective_name.startswith("E1-") else ("J_u", "J_v")
            if objective_name == "projection":
                fields += ("G",)
            for field in fields:
                for left, right in zip(line, line[1:]):
                    if args.conditional_moderate_motion and not all(
                            row["moderate_motion"]["qualified"] for row in (left, right)):
                        continue
                    if field == "E1" and (not _E1_sign(left) or not _E1_sign(right)):
                        continue
                    if field == "G" and (left[field] is None or right[field] is None
                                         or min(abs(left[field]), abs(right[field])) <= 1e-10):
                        continue
                    if left[field] * right[field] < 0.:
                        replays = _verify_slope_bracket(anchor, offset, args.horizon, left, right, field,
                                                       case_options=case_options, event_options=event_options,
                                                       moderate_motion=args.conditional_moderate_motion)
                        verified = (all("error" not in replay for replay in replays) and
                                    replays[0]["bracket_values"][0] * replays[1]["bracket_values"][0] > 0.)
                        if verified and field == "G":
                            verified = (abs(replays[0]["fraction"] - replays[1]["fraction"]) <= 1e-5
                                        and all(abs(replay["event"]["G"]) <= 1e-7 for replay in replays))
                        reports.append({"field": field, "fraction_bracket": [left["fraction"], right["fraction"]],
                                        "verified": verified, "original_replays": replays})
            report["sign_brackets"] = reports
            close = min(line, key=lambda row: min(abs(row["J_u"]), abs(row["J_v"])) /
                        ((row["D_u_norm_sq"] + row["D_v_norm_sq"]) / 2))
            endpoint_scale = (close["D_u_norm_sq"] + close["D_v_norm_sq"]) / 2
            if min(abs(close["J_u"]), abs(close["J_v"])) <= 1e-8 * endpoint_scale and close["fraction"] != 1.:
                report["near_equality_replays"] = _replay(AttackCase(**close["case"]), close)
        emit(report)
    if not winners:
        return None
    best_score, best_event = min(winners, key=lambda result: result[0])
    winner = AttackCase(**best_event["case"])._replace(tau=best_event["tau"])
    if args.conditional_rounds > 1:
        emit({"stage": "conditional-round-winner", "family": args.conditional_family,
              "objective": objective_name, "round": round_index + 1,
              "original_replay_score": best_score, "event": best_event,
              "next_anchor": winner._asdict()})
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stored", help="work/continuation-round1.jsonl or compatible continuation artifact")
    modes.add_argument("--broad", action="store_true", help="independent C7b, C8 and mixed-rank families")
    modes.add_argument("--regime-input", help="stored Regime A matched-design JSONL")
    modes.add_argument("--conditional", action="store_true", help="optimize only resolved upward Q=0 branches")
    modes.add_argument("--conditional-e1", choices=("min", "max", "both"),
                       help="separately optimize the signed common potential gap along upward Q roots")
    modes.add_argument("--case", help="refit the original IVPs at the selected case time, or use --bracket for a Q root")
    parser.add_argument("--bracket", nargs=2, type=float, metavar=("LOW", "HIGH"), help="elapsed Q-root bracket for --case")
    parser.add_argument("--count", type=int, default=60, help="new seeds per broad family")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--horizon", type=float, default=24.)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--family", choices=("c7b", "c8", "mixed-rank"))
    parser.add_argument("--replay", type=int, default=3, help="maximum number of broad finalists to refit")
    parser.add_argument("--de-generations", type=int, default=0, help="run targeted DE in --regime-input mode")
    parser.add_argument("--de-seeds", type=int, default=3)
    parser.add_argument("--de-popsize", type=int, default=4)
    parser.add_argument("--require-aligned", action="store_true", help="also enforce normalized decreasing scan-2 velocities")
    parser.add_argument("--conditional-family", choices=("level-return", "interior-threshold"), default="level-return")
    parser.add_argument("--conditional-anchor", action="append", default=[], metavar="JSON",
                        help="repeatable level-return case with an elapsed-time hint for an upward root")
    parser.add_argument("--conditional-rounds", type=int, default=1,
                        help="DE rounds per objective, recentering on independently replayed, connected winners")
    parser.add_argument("--conditional-moderate-motion", action="store_true",
                        help="score same-sign rates, base |fast/slow| in [1.5,6], and both moving endpoint nodes")
    parser.add_argument("--conditional-objectives", nargs="+",
                        choices=("one-sided", "joint", "E1-min", "E1-max", "projection", "motion"),
                        help="choose objectives for --conditional; motion maximizes the minimum moving fraction")
    parser.add_argument("--conditional-seed-only", action="store_true", help="refit and replay seeds without running DE")
    parser.add_argument("--threshold-bracket", nargs=2, type=float, default=(312.65, 1000.),
                        metavar=("LOW", "HIGH"), help="elapsed bounds for locating the interior-threshold seed root")
    parser.add_argument("--threshold-epsilon-log-span", type=float, default=float(np.log(100.)),
                        help="bound on the log variation of relative distance past the wall threshold")
    parser.add_argument("--conditional-min-D-squared", type=float, default=0.,
                        help="exclude candidates with a smaller mean squared endpoint field gap")
    parser.add_argument("--require-interior-same-sign", choices=("base", "both"),
                        help="require strict same-sign scaled growth and repelling walls in the base or both flows")
    args = parser.parse_args()

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.conditional or args.conditional_e1:
        if args.conditional_e1 and args.conditional_objectives:
            parser.error("--conditional-objectives is only for --conditional")
        if ("motion" in (args.conditional_objectives or ())
                and (args.conditional_family != "level-return" or args.require_interior_same_sign)):
            parser.error("the motion objective requires the level-return family with same-sign growth rates")
        if args.conditional_anchor and args.conditional_family != "level-return":
            parser.error("--conditional-anchor is only for the level-return family")
        try:
            args.conditional_anchor = [_parse_conditional_anchor(raw) for raw in args.conditional_anchor]
        except (ValueError, TypeError) as error:
            parser.error(f"invalid --conditional-anchor: {error}")
        if len({case.name for case in args.conditional_anchor}) != len(args.conditional_anchor):
            parser.error("--conditional-anchor names must be unique")
        seed_horizon = max(case.tau for case in MOTION_SEEDS) if "motion" in (args.conditional_objectives or ()) else 12.
        min_horizon = max((case.tau for case in args.conditional_anchor), default=seed_horizon)
        if not (min_horizon < args.horizon <= 1000 and (args.de_generations >= 1 or args.conditional_seed_only)
                and args.conditional_rounds >= 1 and args.de_popsize >= 2 and args.replay >= 0
                and args.conditional_min_D_squared >= 0):
            parser.error("invalid conditional horizon, DE budget, or squared-field floor")
        if args.conditional_family == "interior-threshold" and not (.001 <= args.threshold_bracket[0]
                < args.threshold_bracket[1] <= args.horizon and 0 <= args.threshold_epsilon_log_span <= 14):
            parser.error("interior-threshold mode requires a seed bracket within the horizon and log span in [0, 14]")
        _conditional_campaign(args, emit)
        return

    if args.conditional_anchor or args.conditional_rounds != 1 or args.conditional_moderate_motion:
        parser.error("--conditional-anchor, --conditional-rounds and --conditional-moderate-motion require a conditional search")

    if args.regime_input:
        if not (args.samples >= 12 and .002 <= args.horizon <= 1000 and args.de_generations >= 0
                and args.de_popsize >= 2 and args.de_seeds >= 1 and args.replay >= 0):
            parser.error("invalid Regime A sampling or DE budget")
        _regime_campaign(args, emit)
        return

    if args.case:
        case = AttackCase(**json.loads(args.case))
        checks = (_replay(case, {"bracket": args.bracket}) if args.bracket
                  else _replay_q_sample(case,case.tau))
        emit({"stage": "replay", "case": case._asdict(), "results": checks})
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
