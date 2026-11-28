"""Attack the T19 scan-2 gateway on genuine fitted K2 trajectories."""

import argparse
from collections import Counter
from functools import lru_cache
import json

import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_flow import f, f_and_jacobian, initial_velocity, logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_level_continuation import NUMERICAL_FAILURES
from falsify_k2_pocket_clock_zero import SECOND_POCKET, _time_audit, diagnose
from falsify_k2_ratio_clock import _fixed_scan2
from falsify_k2_regime_a import UPWARD_POCKET, _curves, _normalize
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import SETTINGS


BOUNDS = ((-4.2, -.35), (-2., 2.4), (.05, 6.4), (-5.5, .8), (-1.4, 3.3), (-4., 1.))
DEFAULT_HORIZON = 12.
SEEDS = (UPWARD_POCKET, SECOND_POCKET)
WALL_DOWNCROSS = AttackCase("T19-wall-downcross", .36847519407008855, 2.573450291306491,
                            (-5.206529328056697, -3.6597358784799816),
                            (.999978908007635, .9996514116829913), 12.)


def _design(point, name, horizon):
    log_r, log_ratio_gap, z1, log_spread, log_speed, log_speed_ratio = point
    r = np.exp(log_r)
    s = r*(1+np.exp(log_ratio_gap))
    high = sigmoid(z1)
    spread = high*(1-high)*np.exp(log_spread)
    target = np.array([high-spread, high])
    if not np.all((target >= 1e-5) & (target <= 1-1e-5)):
        raise ValueError("constructed scan outside the occupancy box")
    direction = -np.exp(log_speed)*np.array([1., np.exp(log_speed_ratio)])*target*(1-target)
    return _fixed_scan2(name, r, s, target, direction, horizon)


def _design_seed(case):
    r, s = case.rho1, case.rho2
    start = logit(case.u0)
    first = solve_flow(r, case.alpha1, start, 1., SETTINGS[0])
    z, x = first.z, sigmoid(first.z)
    if x[0] > x[1]:
        start = logit((1-np.asarray(case.u0))[::-1])
        first = solve_flow(r, -np.asarray(case.alpha1)[::-1], start, 1., SETTINGS[0])
        z, x = first.z, sigmoid(first.z)
        velocity = -np.asarray(case.alpha1)[::-1]-r*first.f
    else:
        velocity = np.asarray(case.alpha1)-r*first.f
    if not (x[0] < x[1] and max(velocity) < 0):
        # The second pocket is stored in the raw positive orientation.
        normalized, _ = _normalize(case, SETTINGS[0])
        if normalized is None:
            return None
        _, a, _, _, z = normalized
        x, velocity = sigmoid(z), a-r*f(z)
    if not (x[0] < x[1] and max(velocity) < 0.):
        return None
    return np.array([np.log(r), np.log(s/r-1), z[1],
                     np.log((x[1]-x[0])/sigmoid_prime(z)[1]),
                     np.log(-velocity[0]/r), np.log(velocity[1]/velocity[0])])


def _scan_metrics(r, s, a, b, delta, z):
    p = sigmoid_prime(z)
    x = sigmoid(z)
    diffusion, jac = f_and_jacobian(z)
    u_vel, v_vel = a-r*diffusion, b-s*diffusion
    g = b-a-(s-r)*diffusion
    kappa = r/s
    theta = (delta[1]-g[1])/delta[0]
    spread_term = (x[0]-x[1])**2/p[1]
    Mstar = (1+kappa)*theta-1-kappa*delta[1]/delta[0]-spread_term
    acc_u, acc_v = -r*(jac@u_vel), -s*(jac@v_vel)
    acceleration = acc_v-acc_u
    W_A = delta[1]*u_vel[0]-delta[0]*u_vel[1]
    ratio = delta[0]/delta[1]
    qualifications = {
        "strict_ordered_same_sign": bool(delta[0] > delta[1]+1e-9 and delta[1] > 1e-9),
        "ratio_qualified": bool(1.2 <= ratio <= 3.),
        "positive_W_A": bool(W_A > 1e-10),
        "p0_gt_p1": bool(p[0] > p[1]+1e-10),
        "forcing_straddles": bool(g[0] > 1e-9 and g[1] < -1e-9),
        "strict_decreasing": bool(max(*u_vel, *v_vel) < -1e-9),
    }
    return {
        "delta": delta.tolist(), "delta_ratio": float(ratio), "x": x.tolist(), "p": p.tolist(),
        "g": g.tolist(), "g0_over_delta0": float(g[0]/delta[0]), "theta": float(theta), "kappa": kappa,
        "M_star": float(Mstar), "spread_square_over_p1": float(spread_term), "scan2_W_A": float(W_A),
        "logit_velocity_u": u_vel.tolist(), "logit_velocity_v": v_vel.tolist(),
        "logit_acceleration_u": acc_u.tolist(), "logit_acceleration_v": acc_v.tolist(),
        "delta_logit_acceleration": acceleration.tolist(),
        "negative_acceleration_score": float(-acceleration[0]/((r+s)*delta[0])),
        "qualified": all(qualifications.values()), **qualifications,
    }


def _fit(case, settings):
    normalized, metadata = _normalize(case, settings)
    if normalized is None:
        raise ValueError(metadata["screened"])
    chart, a, b, delta, z = normalized
    return {"case": case._asdict(), "normalized_case": chart._asdict(), "alpha2": b.tolist(),
            "scan2_logit_shoot_error": metadata["scan2_logit_defect"],
            **_scan_metrics(chart.rho1, chart.rho2, a, b, delta, z)}


def _trajectory(case, settings, horizon, samples):
    scan = _fit(case, settings)
    row = diagnose(1., horizon, samples, settings, seed=case)
    canonical = row["normalized_case"]
    a, b = np.array(canonical["alpha1"]), np.array(row["alpha2"])
    r, s = canonical["rho1"], canonical["rho2"]
    case = case._replace(alpha1=tuple(a), u0=tuple(canonical["u0"]))
    t16 = row["t16"]
    first_down = t16["first_delta_z0_downcrossing"]
    at_down = None
    end = first_down["bracket"][1] if first_down else 1.
    curves = _curves(case, a, b, None, end, settings, True)
    zu0, zv0, _, _ = curves(0.)
    fu, ju = f_and_jacobian(zu0)
    fv, jv = f_and_jacobian(zv0)
    original_acceleration = -s*(jv@(b-s*fv))+r*(ju@(a-r*fu))
    if first_down:
        down = first_down["root"]
        zz, ww, dz, dx = curves(down)
        at_down = {**first_down, "u": sigmoid(zz).tolist(), "v": sigmoid(ww).tolist(),
                   "delta_logit": dz.tolist(), "delta_physical": dx.tolist(),
                   "base_and_rival_g1": [float((b[1]-a[1])-(s-r)*f(z)[1]) for z in (zz, ww)]}
    return {**scan, "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "original_acceleration": original_acceleration.tolist(),
            "original_scan2_logit_gap": row["scan2_original_logit_defect"],
            "positive_y_loop": row["positive_sampled_y_loop"],
            "delta_logit0": t16["delta_z0"], "first_large_delta_downcross": at_down,
            "g1_upcrossings": t16["first_g1_upcrossings"], "g1_full_audits": t16["forcing_g1"],
            "first_small_delta_sync": t16["t1_elapsed"]}


def _candidate_loss(report, objective, cap):
    g0 = report["g0_over_delta0"]
    if report["qualified"]:
        if objective == "acceleration":
            return -np.tanh(report["negative_acceleration_score"])
        if objective == "near-gateway":
            if g0 > cap:
                return 2.+np.tanh(g0-cap)
            return -np.tanh(report["M_star"])
        return -np.tanh(report["M_star"])
    ratio = report["delta_ratio"]
    deficit = (max(0., 1.2-ratio, ratio-3.) + max(0., -g0)
               + max(0., report["g"][1]/report["delta"][0])
               + max(0., report["p"][1]-report["p"][0])
               + float(not report["positive_W_A"]))
    return 3.+np.tanh(deficit)


def _plane_refit(point, threshold, horizon):
    # Vary only the relative slow/fast base velocity along the fixed scan-2 design.
    def evaluate(offset):
        candidate = point.copy()
        candidate[-1] += offset
        case = _design(candidate, "T19-g0-plane", horizon)
        return case, _fit(case, SETTINGS[0])

    offsets = np.linspace(-.60, .60, 9)
    rows = []
    cases = []
    roots = []
    bracket_count = 0
    for offset in offsets:
        try:
            rows.append(evaluate(offset)[1])
        except NUMERICAL_FAILURES:
            rows.append(None)
    for lo, hi, a, b in zip(offsets, offsets[1:], rows, rows[1:]):
        if a is None or b is None:
            continue
        if (a["g0_over_delta0"]-threshold)*(b["g0_over_delta0"]-threshold) >= 0:
            continue
        bracket_count += 1
        try:
            root = brentq(lambda off: evaluate(off)[1]["g0_over_delta0"]-threshold, lo, hi, xtol=2e-11)
            result = evaluate(root)
            if result[1]["qualified"]:
                cases.append(result)
            roots.append({"offset": root, "bracket": [lo, hi], "fit": result[1]})
        except NUMERICAL_FAILURES as error:
            roots.append({"bracket": [lo, hi], "error": str(error)})
    resolved = [row["g0_over_delta0"] for row in rows if row is not None]
    return cases, {"scanned_offsets": offsets.tolist(), "g0_over_delta0_values": [
        row["g0_over_delta0"] if row else None for row in rows],
        "resolved_offsets": len(resolved), "brackets": bracket_count, "roots": roots,
        "range": [min(resolved), max(resolved)] if resolved else None}


def _wall_limits(r, s, a, b, delta):
    kappa = r/s
    result = {}
    for label, rho, rates, multiplier in (("u", r, a, 1/kappa), ("v", s, b, 1.)):
        eigenvalues, vectors = np.linalg.eigh([[rates[0]-rho, rho], [rho, rates[1]-rho]])
        lam, q = eigenvalues[-1], abs(vectors[:, -1])
        spectral = multiplier*(delta[1]+(1-kappa)*lam)
        direct = (b[1]-a[1])-(s-r)*(1-q[0]/q[1])
        result[label] = {"leading_eigenvalue": float(lam), "zero_stable": bool(lam < 0),
                         "perron_vector": q.tolist(), "g1_limit": float(spectral) if lam < 0 else None,
                         "g1_limit_via_eigenvector": float(direct) if lam < 0 else None}
    return result


def _local_minima(time, values, fn):
    positions = [float(time[int(np.argmin(values))])]
    for j in range(1, len(values)-1):
        if values[j]+1e-12 < min(values[j-1], values[j+1]):
            optimum = minimize_scalar(fn, bounds=(time[j-1], time[j+1]), method="bounded")
            positions.append(float(optimum.x))
    return positions


def _wall_tail(case, settings, horizon, samples):
    fit, metadata = _normalize(case, settings)
    if fit is None:
        raise ValueError(metadata["screened"])
    chart, a, b, delta, z = fit
    r, s = chart.rho1, chart.rho2
    scan = _scan_metrics(r, s, a, b, delta, z)
    curves = _curves(chart, a, b, z, horizon, settings, True)
    time = np.unique(np.r_[0., np.geomspace(1e-7, horizon, samples), np.linspace(0., min(40., horizon), samples)])
    zu, zv, dz, _ = curves(time)
    fit_defect = float(np.max(abs(dz[:, 0])))
    if fit_defect > 1e-9:
        raise ValueError("original scan-2 defect exceeds tolerance")
    def gap0(t):
        return float(curves(t)[2][0])

    gap_grid = np.unique(np.r_[time, _local_minima(time, dz[0], gap0)])
    logit0 = _time_audit(gap_grid, curves(gap_grid)[2][0], gap0, max(1e-9, 32*fit_defect), skip_initial=True)

    def g1(state):
        return float((b[1]-a[1])-(s-r)*f(state)[1])

    forcing = {}
    for index, (label, path) in enumerate((("u", zu), ("v", zv))):
        fn = lambda t, i=index: g1(curves(t)[i])
        values = np.array([g1(state) for state in path.T])
        maxima = [(t, fn(t)) for t in _local_minima(time, -values, lambda t: -fn(t))]
        forcing_grid = np.unique(np.r_[time, [t for t, _ in maxima]])
        audit = _time_audit(forcing_grid, np.array([fn(t) for t in forcing_grid]), fn, 1e-9)
        maximum = max(maxima, key=lambda point: point[1])
        audit["maximum_refined"] = {"tau": maximum[0], "g1": maximum[1]}
        audit["bracketed_positive_excursion"] = any(row["direction"] == "up" for row in audit["crossings"])
        forcing[label] = audit

    crossings = []
    for root in logit0["crossings"]:
        x, y, gap, physical = curves(root["root"])
        crossings.append({**root, "z_u": x.tolist(), "z_v": y.tolist(), "delta_logit": gap.tolist(),
                          "delta_physical": physical.tolist(), "g1_u_at_event": g1(x), "g1_v_at_event": g1(y)})
    at_down = next((row for row in crossings if row["direction"] == "down"), None)
    return {"case": case._asdict(), "normalized_case": chart._asdict(), "alpha2": b.tolist(),
            "method": settings.method, "rtol": settings.rtol, "atol": settings.atol, "horizon": horizon,
            "scan": scan, "original_scan2_logit_defect": fit_defect, "low_wall": _wall_limits(r, s, a, b, delta),
            "time_samples": len(time), "first_downcross": at_down, "delta_logit0_crossings": crossings,
            "delta_logit0": logit0, "forcing": forcing}


def _wall_follow(seed, args):
    seed = seed._replace(tau=min(12., args.wall_horizon))
    baseline = [_wall_tail(seed, settings, args.wall_horizon, args.samples) for settings in SETTINGS]
    emit({"stage": "wall-tail-baseline", "replays": baseline})
    rays = {
        "raise-common-growth": [0., 0., 1.2, 1.2],
        "increase-growth-contrast": [0., 0., .45, -.45],
        "decrease-growth-contrast": [0., 0., -.45, .45],
        "raise-slow-growth": [0., 0., 0., 1.2],
        "lower-rival-diffusion": [0., -.7, 0., 0.],
        "raise-base-diffusion": [.45, 0., 0., 0.],
        "raise-common-and-lower-rival": [0., -.55, .9, .9],
    }
    survivors, counts = [], Counter()
    for label, vector in rays.items():
        for fraction in np.linspace(1/args.wall_local_count, 1., args.wall_local_count) if args.wall_local_count else ():
            dr, ds, da0, da1 = fraction*np.asarray(vector)
            r = seed.rho1*np.exp(dr)
            s = r+(seed.rho2-seed.rho1)*np.exp(ds)
            case = seed._replace(name=f"T19-wall-{label}", rho1=float(r), rho2=float(s),
                                 alpha1=(seed.alpha1[0]+da0, seed.alpha1[1]+da1))
            counts["attempted"] += 1
            try:
                row = _wall_tail(case, SETTINGS[0], min(60., args.wall_horizon), args.samples)
            except NUMERICAL_FAILURES as error:
                counts["fit_failures"] += 1
                emit({"stage": "wall-ray-screened", "ray": label, "fraction": fraction, "error": str(error)})
                continue
            if row["scan"]["qualified"]:
                counts["strict_gateway"] += 1
            event = row["first_downcross"]
            if not row["scan"]["qualified"] or event is None or event["delta_logit"][1] >= -1e-7:
                emit({"stage": "wall-ray-screened", "ray": label, "fraction": fraction,
                      "scan_qualified": row["scan"]["qualified"], "first_downcross": event,
                      "rival_peak": row["forcing"]["v"]["maximum_refined"]})
                continue
            counts["signed_downcross_preserved"] += 1
            counts["upward_rival_forcing"] += row["forcing"]["v"]["bracketed_positive_excursion"]
            emit({"stage": "wall-ray-scout", "ray": label, "fraction": fraction, "scout": row})
            survivors.append((label, fraction, case, row))

    best = sorted(survivors, key=lambda item: item[3]["forcing"]["v"]["maximum_refined"]["g1"], reverse=True)
    for label, fraction, case, scout in best[:max(1, args.replay)]:
        reports = [_wall_tail(case, settings, args.wall_horizon, args.samples) for settings in SETTINGS]
        emit({"stage": "wall-ray-replay", "ray": label, "fraction": fraction, "scout": scout,
              "replays": reports})
    emit({"stage": "wall-tail-summary", "counts": dict(counts)})


def _wall_thresholds(seed, args):
    lower, upper = args.slow_threshold_bracket
    a0, a1 = seed.alpha1

    def shifted(shift):
        return seed._replace(name="T19-slow-growth-threshold", alpha1=(a0, a1+shift))

    @lru_cache(maxsize=128)
    def spectral(shift, settings):
        case = shifted(shift)
        fit, facts = _normalize(case, settings)
        if fit is None:
            raise ValueError(facts["screened"])
        chart, a, b, delta, z = fit
        limits = _wall_limits(chart.rho1, chart.rho2, a, b, delta)
        if not all(row["zero_stable"] for row in limits.values()):
            raise ValueError("zero loses hyperbolic stability along the selected ray")
        return {"rival_g1_limit": limits["v"]["g1_limit"],
                "lambda_v_minus_lambda_u": limits["v"]["leading_eigenvalue"]-limits["u"]["leading_eigenvalue"],
                "qualified": _scan_metrics(chart.rho1, chart.rho2, a, b, delta, z)["qualified"]}

    roots = {}
    for field in ("rival_g1_limit", "lambda_v_minus_lambda_u"):
        checks = []
        for settings in SETTINGS:
            try:
                fn = lambda t: spectral(t, settings)[field]
                margins = [fn(lower), fn(upper)]
                zero = float(brentq(fn, lower, upper, xtol=2e-11))
                checks.append({"method": settings.method, "alpha1_shift": zero, "bracket_margins": margins,
                               "spectral": spectral(zero, settings)})
            except NUMERICAL_FAILURES as error:
                checks.append({"method": settings.method, "error": str(error)})
        roots[field] = checks
    emit({"stage": "wall-slow-growth-spectral-thresholds", "bracket": [lower, upper], "roots": roots})

    positions = list(args.slow_shifts or [lower, upper])
    for checks in roots.values():
        if all("alpha1_shift" in row for row in checks):
            zero = checks[1]["alpha1_shift"]
            positions.extend([zero-.002, zero+.002])
    for shift in sorted(set(positions)):
        reports = []
        for settings in SETTINGS:
            try:
                reports.append(_wall_tail(shifted(shift), settings, args.wall_horizon, args.samples))
            except NUMERICAL_FAILURES as error:
                reports.append({"method": settings.method, "error": str(error)})
        emit({"stage": "wall-slow-growth-threshold-replay", "alpha1_shift": shift, "replays": reports})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--case", action="append", help="explicit original AttackCase JSON for dual replay")
    parser.add_argument("--generations", type=int, default=0)
    parser.add_argument("--popsize", type=int, default=3)
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON)
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--replay", type=int, default=1)
    parser.add_argument("--g0-cap", type=float, default=.02)
    parser.add_argument("--plane-refits", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--wall-follow", action="store_true", help="replay the verified downcross and continue its forcing")
    parser.add_argument("--wall-horizon", type=float, default=1000.)
    parser.add_argument("--wall-local-count", type=int, default=3)
    parser.add_argument("--slow-threshold-bracket", type=float, nargs=2,
                        help="resolve low-wall thresholds and replay near them along alpha1[1]")
    parser.add_argument("--slow-shifts", type=float, nargs="+", help="additional slow-growth shifts for that replay")
    args = parser.parse_args()
    if not (args.count >= 0 and args.generations >= 0 and args.popsize >= 2 and .01 <= args.horizon <= 1000
            and args.samples >= 48 and args.replay >= 0 and 0 < args.g0_cap <= .5 and args.plane_refits >= 0
            and 1. <= args.wall_horizon <= 1000 and 0 <= args.wall_local_count <= 5):
        parser.error("invalid bounded search or replay controls")

    rng = np.random.default_rng(args.seed)
    bounds = np.asarray(BOUNDS)
    cases, counts = {}, Counter()
    try:
        seed_cases = ([AttackCase(**json.loads(raw)) for raw in args.case] if args.case else SEEDS)
    except (TypeError, ValueError) as error:
        parser.error(f"invalid --case: {error}")
    if args.wall_follow:
        if len(args.case or ()) > 1:
            parser.error("--wall-follow accepts one explicit case")
        seed_case = seed_cases[0] if args.case else WALL_DOWNCROSS
        if args.slow_threshold_bracket:
            lower, upper = args.slow_threshold_bracket
            if not np.isfinite(lower+upper) or lower >= upper:
                parser.error("invalid slow-growth threshold bracket")
            _wall_thresholds(seed_case, args)
        else:
            _wall_follow(seed_case, args)
        return

    @lru_cache(maxsize=4096)
    def fit_design(point):
        counts["attempted"] += 1
        try:
            case = _design(point, "T19-fixed-scan", args.horizon)
            row = _fit(case, SETTINGS[0])
        except NUMERICAL_FAILURES:
            counts["rejected_fit_or_chart"] += 1
            return None
        cases[case] = (np.array(point), row)
        counts["qualified" if row["qualified"] else "outside_target_sector"] += 1
        if row["qualified"]:
            counts["positive_M_star"] += row["M_star"] > 0
            counts["negative_delta_acceleration"] += row["delta_logit_acceleration"][0] < 0.
            counts["near_g0_gateway"] += row["g0_over_delta0"] <= args.g0_cap
        return row

    controls = []
    for case in seed_cases:
        case = case._replace(alpha1=tuple(case.alpha1), u0=tuple(case.u0), tau=args.horizon)
        try:
            cases[case] = (None, _fit(case, SETTINGS[0]))
            controls.append(case)
        except NUMERICAL_FAILURES as error:
            emit({"stage": "control-error", "case": case._asdict(), "error": str(error)})
    anchors = [point for case in controls if (point := _design_seed(case)) is not None] if args.count else []
    for index, point in enumerate(rng.uniform(bounds[:, 0], bounds[:, 1], size=(args.count, len(bounds)))):
        if anchors and index % 3:
            center = anchors[index % len(anchors)]
            point = np.clip(center+rng.uniform(-.9, .9, len(bounds)), bounds[:, 0], bounds[:, 1])
        fit_design(tuple(point))

    for index, objective in enumerate(("M-star", "near-gateway", "acceleration")) if args.generations else ():
        def score(point):
            row = fit_design(tuple(point))
            return 5. if row is None else _candidate_loss(row, objective, args.g0_cap)
        population = rng.uniform(bounds[:, 0], bounds[:, 1], size=(len(bounds)*args.popsize, len(bounds)))
        promising = sorted((entry for entry in cases.values() if entry[0] is not None),
                           key=lambda entry: _candidate_loss(entry[1], objective, args.g0_cap))
        for i, (point, _) in enumerate(promising[:len(population)//3]):
            population[i] = np.clip(point, bounds[:, 0], bounds[:, 1])
            population[i+len(population)//3] = np.clip(point+rng.normal(0., .32, len(bounds)),
                                                       bounds[:, 0], bounds[:, 1])
        differential_evolution(score, BOUNDS, seed=args.seed+index, maxiter=args.generations,
                               init=population, polish=False, workers=1)

    fitted = [(case, entry[1]) for case, entry in cases.items() if entry[1]["qualified"]]
    design_centers = sorted((case for case, _ in fitted if cases[case][0] is not None),
                            key=lambda case: cases[case][1]["g0_over_delta0"])
    for case in design_centers[:args.plane_refits]:
        for threshold in (.001, .00001):
            refits, details = _plane_refit(cases[case][0], threshold, args.horizon)
            emit({"stage": "near-g0-plane-audit", "target": threshold, "source": case._asdict(), **details})
            for refit, report in refits:
                cases[refit] = (None, report)
                fitted.append((refit, report))
                emit({"stage": "near-g0-plane", "target": threshold, "scout": report})
    near = [item for item in fitted if item[1]["g0_over_delta0"] <= args.g0_cap]
    selections = (("M-star", fitted, lambda item: item[1]["M_star"]),
                  ("near-gateway", near, lambda item: item[1]["M_star"]),
                  ("negative-acceleration", fitted, lambda item: item[1]["negative_acceleration_score"]),
                  ("raw-negative-acceleration", fitted, lambda item: -item[1]["delta_logit_acceleration"][0]),
                  ("closest-g0", fitted, lambda item: -item[1]["g0_over_delta0"]))
    emit({"stage": "summary", "counts": dict(counts), "all_qualified": len(fitted),
          "near_g0_qualified": len(near), "g0_cap": args.g0_cap,
          "best_scouts": {name: max(rows, key=key)[1] if rows else None for name, rows, key in selections}})
    finalists = {case: ["control"] for case in controls}
    for name, rows, key in selections:
        for case, _ in sorted(rows, key=key, reverse=True)[:args.replay]:
            finalists.setdefault(case, []).append(name)
    for case, labels in finalists.items():
        reports = []
        for settings in SETTINGS:
            try:
                reports.append(_trajectory(case, settings, args.horizon, args.samples))
            except NUMERICAL_FAILURES as error:
                reports.append({"method": settings.method, "error": str(error)})
        emit({"stage": "original-replay", "objectives": labels, "scout": cases[case][1], "replays": reports})


if __name__ == "__main__":
    main()
