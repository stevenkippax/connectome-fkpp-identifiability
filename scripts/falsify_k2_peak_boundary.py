"""Follow a fitted same-sign delta boundary without relabeling the raw nodes."""

import argparse
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_cases import AttackCase
from falsify_k2_flow import f, f_and_jacobian, initial_velocity, logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS, _first_return
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


SEEDS = {
    "peak": AttackCase("density-tune-0125", .14406087447288562, .16379643426080703,
                       (-4.3804048508413755, 2.043709465769097), (.0008102505442303656, .00690522795263252), 8.),
    "gap": AttackCase("density-tune-0106", .12518570185776498, .15041610690463592,
                      (-4.9872557740767745, 2.229244605331816), (.0006645767300750207, .01236725695189898), 8.),
    "original": AttackCase("near-equal-delta-original", .1312650517428685, .1785491357164557,
                           (-4.676307636654071, 2.1290599034980984), (.0012727163835445131, .011617056788524831), 8.),
}
RAW_WIDTH = np.array([.65, .70, .55, .55, 1.15, 1.15])
TINY = 1e-9


def orientation(case, settings):
    _, shot, _, _ = shoot(case, settings, False)
    delta = (case.rho1/case.rho2)*shot.alpha-case.alpha1
    direction = -1. if delta[0] < 0 else 1.
    order = np.argsort(-direction*delta)
    return direction, order


def shot_state(case, settings, fixed):
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    sign, order = fixed
    r, s = case.rho1, case.rho2
    raw_a, raw_b = np.asarray(case.alpha1), shot.alpha
    kappa = r/s
    raw_delta = kappa*raw_b-raw_a
    a, b, delta, z = (sign*arr[order] for arr in (raw_a, raw_b, raw_delta, first.z))
    diffusion, jac = f_and_jacobian(z)
    u, v = a-r*diffusion, b-s*diffusion
    g = delta+(1-kappa)*v
    gap = float(delta[0]-delta[1])
    w = float(delta[1]*u[0]-delta[0]*u[1])
    accelerations = -s*jac@v
    variance = sigmoid_prime(z)
    return {"case": case._asdict(), "alpha2_original": raw_b, "alpha_original": raw_a,
            "raw_delta": raw_delta, "scan2_logits": z, "scan2_state": sigmoid(z),
            "fixed_alpha1": a, "fixed_alpha2": b, "fixed_delta": delta, "fixed_delta_gap": gap,
            "fixed_chart_reflected": bool(sign<0), "fixed_chart_raw_node_order": order,
            "ordered_chart_swap": bool(gap<-TINY), "ordered_chart_ambiguous": bool(abs(gap)<=TINY),
            "ordered_chart_scan2_W_A": float(w if gap>0 else -w) if abs(gap)>TINY else None,
            "ordered_chart_v_ratio": float(v[0]/v[1] if gap>0 else v[1]/v[0]) if abs(gap)>TINY else None,
            "scan2_W_A": w,
            "fixed_g": g, "fixed_logit_velocity_u": u, "fixed_logit_velocity_v": v,
            "fixed_v_logit_acceleration": accelerations, "fixed_v_ratio": float(v[0]/v[1]),
            "scan2_variance_difference": float(variance[0]-variance[1]), "rho_gap": s-r,
            "kappa": kappa, "scan2_fit_defect": float(np.max(abs(shot.residual))),
            "qualifies_scan": bool(min(delta)>TINY and g[0]>TINY and g[1]<-TINY and w>TINY
                                   and max(*u, *v)<-TINY and min(speed, heterogeneity)>TINY)}


def raw_coordinates(anchor):
    return np.r_[np.log(anchor.rho1), np.log(anchor.rho2-anchor.rho1), np.log(abs(np.asarray(anchor.alpha1))), logit(anchor.u0)]


def case_at(anchor, origin, offset):
    updated = origin+RAW_WIDTH*offset
    r, gap = np.exp(updated[:2])
    a = np.sign(anchor.alpha1)*np.exp(updated[2:4])
    x = sigmoid(updated[4:])
    return anchor._replace(rho1=float(r), rho2=float(r+gap), alpha1=tuple(a), u0=tuple(x))


def first_fixed_return(case, settings, fixed, samples, state=None):
    scan = shot_state(case, settings, fixed) if state is None else state
    if not scan["qualifies_scan"]:
        return {"status": "scan guards failed", "scan": scan, "event": None}
    sign, order = fixed
    raw = (np.asarray(case.alpha1), np.asarray(scan["alpha2_original"]))
    a, b = (sign*value[order] for value in raw)
    rates = case.rho1, case.rho2
    start = logit(case.u0)
    flows = [solve_flow(rho, alpha, start, 1+case.tau, settings, dense_output=True)
             for rho, alpha in zip(rates, raw)]
    pos = tuple(lambda time, flow=flow: sign*flow.at(1+time)[order] for flow in flows)
    velocity = tuple(lambda time, path=path, rho=rho, alpha=alpha: initial_velocity(rho, alpha, path(time))
                     for path, rho, alpha in zip(pos, rates, (a, b)))
    metadata = {"case": case._asdict(), "normalized_alpha1": a, "delta": scan["fixed_delta"],
                "strict_delta_order": scan["fixed_delta_gap"]>TINY,
                "scan2_independent_decreasing": bool(np.max([v(0.) for v in velocity])<-1e-9),
                "scan2_W_A": scan["scan2_W_A"]}
    result = _first_return((*pos, *velocity), metadata, case.tau, samples)
    event = result.get("first_return")
    # The imported target flag also requires strict delta ordering. Test the
    # same geometric sign conditions in the fixed labels on either side.
    loop = bool(event and event.get("verified") and metadata["scan2_independent_decreasing"]
                and event["matches_scan2_departure"] and event["phase_bracket"][0]>0>event["phase_bracket"][1]
                and event["phase_slope"]>0 and event["return_W_A"]<0
                and min(event["elapsed_bounds_u"][0], event["elapsed_bounds_v"][0])>=.001)
    return {"status": result["status"], "scan": scan, "event": event, "fixed_positive_loop": loop,
            "fit_defect_original_trajectories": float(np.max(abs(flows[0].at(1.)-flows[1].at(1.))))}


def replay(case, fixed, samples):
    checks = []
    for settings in SETTINGS:
        try:
            checks.append({"method": settings.method, **first_fixed_return(case, settings, fixed, samples)})
        except FAILURES as exc:
            checks.append({"method": settings.method, "status": str(exc)})
    loop = (all(check.get("fixed_positive_loop") for check in checks) and
            _solver_agreement(*(check["event"] for check in checks)))
    sector = all(check.get("scan", {}).get("qualifies_scan") for check in checks)
    ratios = [check["scan"]["fixed_v_ratio"] for check in checks if check.get("scan")]
    accelerations = [check["scan"]["fixed_v_logit_acceleration"][0] for check in checks if check.get("scan")]
    return {"case": case._asdict(), "checks": checks, "verified_scan_sector": sector,
            "verified_fixed_positive_loop": bool(loop),
            "verified_ratio_below_one": bool(sector and len(ratios)==2 and max(ratios)<1-1e-8),
            "verified_negative_acceleration0": bool(sector and len(accelerations)==2 and max(accelerations)<-1e-8)}


def jacobian(fn, point, step=3e-4):
    return np.column_stack([(fn(point+e)-fn(point-e))/(2*step) for e in np.eye(len(point))*step])


def fitted_step(residual, anchor):
    """Correct the three scan quantities by minimum-norm local raw changes."""
    point = anchor.copy()
    error = residual(point)
    for _ in range(18):
        if max(abs(error))<3e-6:
            break
        basis = jacobian(residual, point)
        direction = np.linalg.lstsq(basis, -error, rcond=1e-8)[0]
        direction *= min(1., .18/max(1e-20,max(abs(direction))))
        norm = np.linalg.norm(error)
        for weight in (1.,.5,.25,.125,.0625,.03125):
            trial = point+weight*direction
            if max(abs(trial)) > 2.5 or max(abs(trial-anchor)) > .36:
                continue
            defect = residual(trial)
            if np.linalg.norm(defect) < norm:
                point, error = trial, defect
                break
        else:
            break
    return point, error


def direct_ray(anchor, fixed, samples):
    origin = raw_coordinates(anchor)
    zero = np.zeros(6)

    def measure(x):
        return shot_state(case_at(anchor, origin, x), SETTINGS[0], fixed)

    def residual(x):
        data = measure(x)
        return np.r_[data["fixed_delta_gap"], data["fixed_g"]]

    base = residual(zero)
    target = np.array([-min(.002,.11*base[0]), base[1]*.20, -.00012])
    direction = np.linalg.lstsq(jacobian(residual, zero, .003), target-base, rcond=None)[0]
    timeline = np.linspace(0., 4.5, 19)
    rows = [measure(u*direction) for u in timeline]
    for param, data in zip(timeline, rows):
        emit({"kind":"scan_point", "mode":"ray", "parameter":param, "offset":param*direction, **data})
    selectors = ("delta tie", "speed tie", "acceleration zero", "g0 zero", "g1 zero")

    def scalars(data):
        return np.r_[data["fixed_delta_gap"], data["fixed_v_ratio"]-1, data["fixed_v_logit_acceleration"][0], data["fixed_g"]]

    for index, name in enumerate(selectors):
        signs = [scalars(row)[index] for row in rows]
        for i in np.flatnonzero(np.array(signs[:-1])*np.array(signs[1:])<0):
            left, right = timeline[i], timeline[i+1]
            root = brentq(lambda t: scalars(measure(t*direction))[index], left, right, xtol=2e-11)
            emit({"kind":"ray_boundary", "type":name, "bracket":[left,right], "values":[signs[i],signs[i+1]],
                  "parameter":root, "point":measure(root*direction)})
    for param, data in zip(timeline, rows):
        if param in (0., 1., 1.5, 2., 2.5, 3., 3.5, 3.75, 4.) or (param>3.5 and data["qualifies_scan"]):
            emit({"kind":"trajectory_replay", "mode":"ray", "parameter":param,
                  **replay(case_at(anchor, origin, param*direction), fixed, samples)})
    emit({"kind":"summary", "mode":"ray", "anchor":anchor._asdict(), "direction":direction,
          "last_strict_scan":next((row for row in reversed(rows) if row["qualifies_scan"]), None)})


def follow(anchor, fixed, steps, mode, samples):
    origin = raw_coordinates(anchor)
    original = shot_state(anchor, SETTINGS[0], fixed)
    g0, g1 = original["fixed_g"]
    d0 = original["fixed_delta_gap"]
    if not original["qualifies_scan"] or d0<=0:
        raise ValueError("anchor should start inside the positive-gap scan sector")
    if mode == "preserve":
        end0, end1 = g0, g1
    elif mode == "thin":
        end0, end1 = max(g0*.18, 1e-6), -.00012
    else:
        end0, end1 = max(g0*.45, 1e-6), min(g1*.2, -.0003)
    goal = -min(.002, .11*d0)
    scale = np.array([max(d0,.01), max(g0,.0002), max(abs(g1),.003)])
    point = np.zeros(6)
    rows = [(0., point.copy(), original)]
    parameter, advance = 0., 1/steps
    status = "target reached"
    rejected_residual = None
    last_loop = None
    while parameter < 1:
        next_point = min(1., parameter+advance)
        target = (1-next_point)*np.array([d0,g0,g1])+next_point*np.array([goal,end0,end1])
        last = point.copy()
        cache = {}

        def evaluate(x):
            key = tuple(x)
            if key not in cache:
                cache[key] = shot_state(case_at(anchor, origin, x), SETTINGS[0], fixed)
            return cache[key]

        def residual(x):
            data = evaluate(x)
            return (np.r_[data["fixed_delta_gap"], data["fixed_g"]]-target)/scale

        try:
            root, error = fitted_step(residual,last)
            data = evaluate(root)
            solved = max(abs(error))<3e-6 and data["qualifies_scan"]
            if not solved:
                rejected_residual = error
        except FAILURES:
            solved = False
        if not solved:
            advance /= 2
            if advance < 1/(steps*8):
                status = "could not maintain the fitted scan sector"
                break
            continue
        parameter, point = next_point, root
        rows.append((parameter, point.copy(), data))
        advance = min(1/steps, 1.35*advance)
        try:
            geometry = first_fixed_return(AttackCase(**data["case"]), SETTINGS[0], fixed, samples, data)
            event = geometry.get("event")
            geometry_scout = {"status":geometry["status"], "fixed_positive_loop":geometry.get("fixed_positive_loop",False),
                              "event":event}
            if geometry_scout["fixed_positive_loop"]:
                last_loop = rows[-1]
        except FAILURES as exc:
            geometry_scout = {"status": str(exc), "fixed_positive_loop":False}
        emit({"kind":"scan_point", "mode":mode, "parameter":parameter, "offset":point,
              "geometry_scout":geometry_scout, **data})

    def signed_bracket(key, target):
        for left, right in zip(rows, rows[1:]):
            if (key(left[2])-target)*(key(right[2])-target) < 0:
                return left, right
        return None

    gap_bracket = signed_bracket(lambda row: row["fixed_delta_gap"], 0.)
    speed_bracket = signed_bracket(lambda row: row["fixed_v_ratio"], 1.)
    acceleration_bracket = signed_bracket(lambda row: row["fixed_v_logit_acceleration"][0], 0.)
    controls = []
    def case_on(left, right, fraction):
        return case_at(anchor, origin, (1-fraction)*left[1]+fraction*right[1])

    for name, bracket, key, level in (
        ("delta tie", gap_bracket, "fixed_delta_gap", 0.), ("speed tie", speed_bracket, "fixed_v_ratio", 1.),
        ("acceleration zero", acceleration_bracket, "fixed_v_logit_acceleration", 0.),
    ):
        if bracket is None:
            continue
        left, right = bracket
        def residual_at(fraction):
            data = shot_state(case_on(left, right, fraction), SETTINGS[0], fixed)
            value = data[key][0] if key=="fixed_v_logit_acceleration" else data[key]
            return value-level
        middle = brentq(residual_at, 0., 1., xtol=2e-11)
        evaluations = [(point, residual_at(point), replay(case_on(left,right,point), fixed, samples))
                       for point in (0., middle, 1.)]
        controls.append(name)
        emit({"kind":"boundary_bracket", "type":name, "mode":mode, "end_offsets":[left[1],right[1]],
              "original_parameters":[left[0],right[0]], "zero_fraction":middle, "original_replays":evaluations})
    finalists = {item[0]: item for item in (rows[0], rows[-1], min(rows,key=lambda row:row[2]["fixed_v_ratio"]),
                 min(rows,key=lambda row:row[2]["fixed_v_logit_acceleration"][0]), last_loop) if item is not None}
    for parameter, unscaled, _ in finalists.values():
        emit({"kind":"trajectory_replay", "parameter":parameter,"mode":mode,
              **replay(case_at(anchor,origin,unscaled),fixed,samples)})
    emit({"kind":"summary", "anchor":anchor._asdict(), "mode":mode, "status":status, "accepted":len(rows),
          "controls":controls, "parameters_reached":rows[-1][0], "rejected_normalized_residual":rejected_residual,
          "last":rows[-1][2], "min_velocity_ratio":min(row[2]["fixed_v_ratio"] for row in rows),
          "min_acceleration0":min(row[2]["fixed_v_logit_acceleration"][0] for row in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=tuple(SEEDS), default="peak")
    parser.add_argument("--case", help="original AttackCase JSON")
    parser.add_argument("--orient-from", choices=tuple(SEEDS), help="freeze chart orientation from another raw seed")
    parser.add_argument("--replay-only", action="store_true", help="refit the selected case in the frozen chart")
    parser.add_argument("--mode", choices=("ray","preserve","thin","middle"), default="thin")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--samples", type=int, default=76)
    args = parser.parse_args()
    if args.steps<4 or args.samples<40:
        parser.error("at least four continuation steps and 40 geometric samples are required")
    anchor = AttackCase(**json.loads(args.case)) if args.case else SEEDS[args.seed]
    fixed = orientation(SEEDS[args.orient_from] if args.orient_from else anchor, SETTINGS[0])
    if args.replay_only:
        emit({"kind":"trajectory_replay", **replay(anchor,fixed,args.samples)})
    elif args.mode=="ray":
        direct_ray(anchor, fixed, args.samples)
    else:
        follow(anchor, fixed, args.steps, args.mode, args.samples)


if __name__ == "__main__":
    main()
