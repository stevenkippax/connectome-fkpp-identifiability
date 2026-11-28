"""Search the total logit clock density on verified positive-gap Regime A loops."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_cases import AttackCase
from falsify_k2_clock_work import _inverse_chart, diagnose
from falsify_k2_flow import NumericalError, f, f_and_jacobian, logit, sigmoid, sigmoid_difference, sigmoid_prime
from falsify_k2_lag_sign import FAILURES, SETTINGS, W_FLOOR, _first_return, _original_paths
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_rho import emit


BASE = UPWARD_POCKET._replace(tau=4.)
GAP14 = BASE._replace(name="mixed-interior-066-gap-1.4", rho2=BASE.rho1+1.4*(BASE.rho2-BASE.rho1))
SEEDS = (BASE, GAP14)
T17_SEEDS = (
    BASE,
    BASE._replace(name="066-gap-.85-alpha0+.035", rho2=BASE.rho1+.85*(BASE.rho2-BASE.rho1),
                  alpha1=(BASE.alpha1[0]+.035, BASE.alpha1[1]), tau=12.),
    AttackCase("second-pocket", .1312650517428685, .1785491357164557,
               (-4.676307636654071, 2.1290599034980984), (.0012727163835445131, .011617056788524831), 8.),
)
PHASE_FLOOR = 2e-10
SIGN_FLOOR = 1e-8


def fields(x1, phase, a, b, delta, r, s):
    """Evaluate the two IBP terms without subtracting nearby physical vectors."""
    tu, tv, u0, v0, y = phase(x1)
    z1 = float(logit(x1))
    u, v = np.array([u0, z1]), np.array([v0, z1])
    fv, jac = f_and_jacobian(v)
    vel_u, vel_v = a-r*f(u), b-s*fv
    fu1, fv1 = x1*(1-x1)*np.array([vel_u[1], vel_v[1]])
    if min(abs(fu1), abs(fv1)) <= 1e-9 or np.max(np.r_[vel_u, vel_v]) >= -1e-9:
        raise NumericalError("the common-coordinate clocks lost resolved strict decrease")
    dp_over_y = sigmoid(-u0)-sigmoid(v0)
    diff_f = y*(1-fv[0]*dp_over_y)/sigmoid_prime(u0)
    growth = delta[0]+(1-r/s)*vel_v[0]
    diffusion = r*diff_f
    denominator = vel_v[0]*fu1
    acceleration = float((-s*jac@vel_v)[0])
    first = (growth-diffusion)/denominator
    second = (v0-u0)*acceleration/(-fv1*vel_v[0]**2)
    full = first+second
    scale = (abs(growth)+abs(diffusion))/abs(denominator)+abs(second)
    expanded_scale = (abs(delta[0])+(1-r/s)*abs(vel_v[0])+abs(diffusion))/abs(denominator)+abs(second)
    if not np.isfinite(first+second+expanded_scale) or expanded_scale <= 1e-10:
        raise NumericalError("nonfinite or unresolved density scale")
    base_at_v = a-r*fv
    logit_slopes = np.array([vel_u[0]/fu1, vel_v[0]/fv1])
    physical_slopes = sigmoid_prime(np.array([u0, v0]))*logit_slopes
    w = [delta[1]*vel_u[0]-delta[0]*vel_u[1], delta[1]*base_at_v[0]-delta[0]*base_at_v[1]]
    p1 = x1*(1-x1)
    k_prime = 1-r/s
    change1_terms = np.array([b[1]-a[1], (s-r)*sigmoid_difference(u0,z1)/p1, s*y/p1])
    change1 = np.sum(change1_terms)
    t17_first, t17_second = growth*change1, k_prime*(-vel_v[1])*(growth-diffusion)
    t17_n = t17_first+t17_second
    t17_denominator = delta[0]*p1*vel_u[1]*vel_v[1]
    growth_scale = abs(delta[0])+k_prime*abs(vel_v[0])
    t17_scale = growth_scale*np.sum(abs(change1_terms))+k_prime*abs(vel_v[1])*(growth_scale+abs(diffusion))
    positive_factor = delta[1]+r*y/p1
    positive_term = growth*positive_factor
    negative_term = k_prime*(-vel_v[1])*diffusion
    t17_algebraic = positive_term-negative_term
    raw_velocity_n = growth*(vel_v[1]-vel_u[1])+k_prime*(-vel_v[1])*(vel_v[0]-vel_u[0])
    usable_ratio = growth>1e-10 and positive_factor>1e-10 and positive_term>1e-12
    ratio = negative_term/positive_term if usable_ratio else None
    return {"x1": x1, "time_u": tu, "time_v": tv, "lag_at_x1": tv-tu,
            "u0": float(sigmoid(u0)), "v0": float(sigmoid(v0)), "y": y, "logit_gap0": v0-u0,
            "logit_gap_derivative_x1": float(logit_slopes[1]-logit_slopes[0]),
            "physical_gap_derivative_x1": float(physical_slopes[1]-physical_slopes[0]),
            "first": first, "second": second, "full": full, "scale": scale,
            "normalized": full/scale if scale>1e-10 else 0.,
            "expanded_scale": expanded_scale, "expanded_normalized": full/expanded_scale,
            "first_growth_numerator": growth, "first_diffusion_numerator": diffusion,
            "first_denominator": denominator, "v_acceleration_logit0": acceleration,
            "physical_node1_velocities": [fu1, fv1], "logit_node0_velocities": [vel_u[0], vel_v[0]],
            "W_A_u_and_v": w,
            "t17_first": t17_first, "t17_second": t17_second, "t17_N": t17_n,
            "t17_scale": t17_scale, "t17_normalized": t17_n/t17_scale,
            "t17_density": t17_n/t17_denominator, "t17_denominator": t17_denominator,
            "t17_common_state_prediction": delta[1]*growth, "t17_numerator_identity_defect": t17_n-t17_algebraic,
            "t17_A": ratio, "t17_A_usable_interior": bool(usable_ratio and y>PHASE_FLOOR and diff_f>0),
            "t17_A_positive_term": positive_term, "t17_A_negative_term": negative_term,
            "t17_A_relative_identity_defect": (t17_n-t17_algebraic)/positive_term if usable_ratio else None,
            "t17_N_raw_velocity": raw_velocity_n,
            "t17_A_raw_velocity_relative_defect": (raw_velocity_n-t17_algebraic)/positive_term if usable_ratio else None,
            "t17_A_weight_ratio": k_prime*(-vel_v[1])/growth if usable_ratio else None,
            "t17_A_diffusion_ratio": diffusion/positive_factor if usable_ratio else None,
            "delta_f0": diff_f, "constant_weight_g0": growth, "constant_weight_b1": vel_v[1],
            "t17_direct_density_identity_defect": (t17_n/t17_denominator-change1/(p1*vel_u[1]*vel_v[1])
                                                   +k_prime/delta[0]*(logit_slopes[1]-logit_slopes[0])),
            "first_numerator_identity_defect": growth-diffusion-(vel_v[0]-vel_u[0])}


def audit(case, settings, samples, *, scout_x=None, scout_t17_x=None, scout_ratio_x=None, refine=False, endpoints=False,
          require_variance=True, probe_near_scan=False):
    callbacks, meta = _original_paths(case, settings, False)
    row = {"case": case._asdict(), "method": settings.method, "rtol": settings.rtol, "atol": settings.atol}
    if not callbacks or not (meta["strict_delta_order"] and meta["scan2_independent_decreasing"]):
        return {**row, "status": "outside ordered decreasing chart"}
    r, s = case.rho1, case.rho2
    a, b, delta = (np.asarray(meta[key]) for key in ("normalized_alpha1", "normalized_alpha2", "delta"))
    p = sigmoid_prime(logit(meta["scan2_state"]))
    scan_u, scan_v = callbacks[0](0.), callbacks[1](0.)
    f_v, jac_v = f_and_jacobian(scan_v)
    speed_v = b-s*f_v
    g = delta+(1-r/s)*speed_v
    g_small = float(g[1])
    scan2 = {"state": meta["scan2_state"], "variance_difference": p[0]-p[1], "g_small": g_small,
             "g_v": g, "v_logit_velocity": speed_v, "v_logit_velocity_ratio_0_to_1": speed_v[0]/speed_v[1],
             "v_logit_acceleration": -s*jac_v@speed_v,
             "W_A": meta["scan2_W_A"], "original_fit_defect": meta["scan2_logit_defect"]}
    row.update(scan2=scan2, normalized_alpha1=a, normalized_alpha2=b, alpha2=meta["alpha2"],
               normalized_u0=meta["normalized_u0"], delta=delta)
    if (require_variance and p[0]-p[1] <= 1e-9) or g_small >= -1e-9 or scan2["W_A"] <= W_FLOOR:
        return {**row, "status": "outside variance forcing departure sector"}
    control = _first_return(callbacks, meta, case.tau, samples)
    event = control.get("first_return")
    if event is None or not event.get("target"):
        return {**row, "status": control["status"] if event is None or not event.get("verified")
                else "first return outside positive W-reversal class"}
    row["first_return"] = event
    # Use the already verified event and the existing inverse-chart primitive
    # to evaluate the interior density at the same physical coordinate.
    time = np.unique(np.r_[0., np.linspace(0., case.tau, samples), np.geomspace(1e-8, case.tau, samples)])
    charts = [_inverse_chart(path, -1, time, path(time), 1) for path in callbacks[:2]]
    if any(chart is None for chart in charts):
        raise NumericalError("lost monotone inverse charts during the density audit")
    low, high = max(chart[0][0] for chart in charts), min(chart[0][-1] for chart in charts)
    x_top = float(sigmoid(-low))
    x_return = float((event["state_u"][1]+event["state_v"][1])/2)
    width = x_top-x_return
    if width <= 1e-7:
        raise NumericalError("loop shared-coordinate width below resolution")

    @lru_cache(maxsize=2048)
    def phase(x1):
        key = float(np.clip(-logit(x1), low, high))
        tu, z0 = charts[0][2](key)
        tv, w0 = charts[1][2](key)
        return tu, tv, z0, w0, float(sigmoid_difference(w0, z0))

    @lru_cache(maxsize=2048)
    def density(x1):
        return fields(x1, phase, a, b, delta, r, s)

    floor = max(PHASE_FLOOR, 8*float(np.max(abs(sigmoid_difference(scan_v, scan_u)))))
    edge = np.geomspace(.001, .05, 9)
    fraction = np.unique(np.r_[edge, np.linspace(.005, .995, samples), 1-edge])
    grid = x_return+width*fraction
    table = [density(x) for x in grid]
    y_values = [point["y"] for point in table]
    row.update(loop_interval=[x_return, x_top], interior_y_range=[min(y_values), max(y_values)],
               interior_phase_floor=floor, positive_departure=control["first_resolved_phase"],
               negative_density_points=0)
    if min(y_values) <= floor:
        return {**row, "status": "interior phase gap insufficiently positive"}
    if probe_near_scan:
        extra = x_top-width*np.geomspace(1e-8,.004,23)
        usable = [float(q) for q in extra if phase(q)[-1]>floor]
        row["resolved_near_scan_points"] = len(usable)
        grid = np.unique(np.r_[grid,usable])
        table = [density(q) for q in grid]

    def minimize_on_grid(key):
        values = np.array([point[key] for point in table])
        best = int(np.argmin(values))
        lo, hi = max(0, best-1), min(len(grid)-1, best+1)
        minimum = table[best]
        if refine and lo < best < hi:
            solve = minimize_scalar(lambda x: density(x)[key], method="bounded", bounds=(grid[lo], grid[hi]),
                                    options={"xatol": 2e-14})
            trial = density(float(solve.x))
            if trial[key] < minimum[key]:
                minimum = trial
        return minimum, [table[lo], table[hi]], values

    minimum, minimum_bracket, norm = minimize_on_grid("normalized")
    minimum_expanded, expanded_bracket, _ = minimize_on_grid("expanded_normalized")
    t17_minimum, t17_bracket, t17_scores = minimize_on_grid("t17_normalized")
    ratio_scores = np.array([point["t17_A"] if point["t17_A_usable_interior"] else -np.inf for point in table])
    best_ratio = int(np.argmax(ratio_scores))
    ratio_maximum = None
    ratio_bracket = []
    if np.isfinite(ratio_scores[best_ratio]):
        ratio_maximum = table[best_ratio]
        lo, hi = max(0,best_ratio-1), min(len(grid)-1,best_ratio+1)
        ratio_bracket = [table[lo],table[hi]]
        if refine and lo<best_ratio<hi:
            def negative_ratio(q):
                point = density(q)
                return -point["t17_A"] if point["t17_A_usable_interior"] else np.inf

            optimum = minimize_scalar(negative_ratio, method="bounded", bounds=(grid[lo],grid[hi]),
                                      options={"xatol":2e-14})
            trial = density(float(optimum.x))
            if trial["t17_A_usable_interior"] and trial["t17_A"]>ratio_maximum["t17_A"]:
                ratio_maximum = trial
    largest_weight = max((point for point in table if point["t17_A_usable_interior"]),
                         key=lambda point: point["t17_A_weight_ratio"], default=None)
    roots = []
    for left, right in _sign_brackets(grid, norm, SIGN_FLOOR):
        location = brentq(lambda x: density(x)["normalized"], left, right, xtol=6e-16)
        roots.append({"x1": location, "bracket": [left, right], "bracket_values": [density(x) for x in (left, right)]})
    t17_roots = []
    for left, right in _sign_brackets(grid, t17_scores, SIGN_FLOOR):
        location = brentq(lambda x: density(x)["t17_normalized"], left, right, xtol=6e-16)
        t17_roots.append({"x1": location, "bracket": [left,right],
                          "bracket_values": [density(q)["t17_N"] for q in (left,right)]})

    def peaks(key):
        derivative = np.array([point[key] for point in table])
        output = []
        for left, right in _sign_brackets(grid, derivative, 1e-9):
            vl, vr = density(left)[key], density(right)[key]
            if not vl>0>vr:
                continue
            x = brentq(lambda point: density(point)[key], left, right, xtol=6e-16)
            peak = density(x)
            wu, wv = peak["W_A_u_and_v"]
            ratio = wv/((r/s)*wu) if abs(wu)>W_FLOOR else None
            output.append({**peak, "derivative_bracket": [left, right], "bracket_derivatives": [vl, vr],
                           "W_ratio_v_over_kappa_u": ratio,
                           "first_negative_criterion": bool(min(wu, wv)>W_FLOOR and ratio is not None and ratio>1)})
        return output

    row.update(status="qualified positive loop", minimum=minimum, minimum_bracket=minimum_bracket,
               minimum_expanded=minimum_expanded, minimum_expanded_bracket=expanded_bracket,
               t17_minimum=t17_minimum, t17_minimum_bracket=t17_bracket,
               t17_negative_points=int(np.sum(t17_scores<-SIGN_FLOOR)), t17_sign_brackets=t17_roots,
               t17_A_maximum=ratio_maximum, t17_A_maximum_bracket=ratio_bracket,
               t17_A_largest_weight_point=largest_weight,
               t17_A_interior_points=int(np.sum(np.isfinite(ratio_scores))),
               t17_A_above_one_points=int(np.sum(ratio_scores>1+SIGN_FLOOR)),
               t17_A_g0_nonpositive_points=int(sum(point["constant_weight_g0"]<=0 for point in table)),
               t17_A_max_relative_identity_defect=max((abs(point["t17_A_relative_identity_defect"])
                                                       for point in table if point["t17_A_usable_interior"]), default=None),
               negative_density_points=int(np.sum(norm < -SIGN_FLOOR)), density_sign_brackets=roots,
               logit_gap_peaks=peaks("logit_gap_derivative_x1"), physical_gap_peaks=peaks("physical_gap_derivative_x1"),
               resolved_density_points=len(grid))
    if endpoints:
        at_return = phase(x_return)
        z_match = logit(meta["scan2_state"])
        q_match = float(meta["scan2_state"][1])
        anchored = {
            "scan2": (q_match, (0., 0., z_match[0], z_match[0], 0.)),
            "return": (x_return, (*at_return[:2], (at_return[2]+at_return[3])/2, (at_return[2]+at_return[3])/2, 0.)),
        }
        row["matched_endpoints"] = {
            name: fields(q, lambda _x, point=point: point, a, b, delta, r, s)
            for name, (q, point) in anchored.items()
        }
        row["original_overlap_endpoints"] = {"scan2": density(x_top), "return": density(x_return)}
    if refine:
        constant, error = quad_vec(lambda q: density(q)["t17_density"], x_return, x_top,
                                   epsabs=2e-11, epsrel=2e-10)
        upper, lower = density(x_top), density(x_return)
        boundary = (1-r/s)/delta[0]*(upper["logit_gap0"]-lower["logit_gap0"])
        lag = upper["lag_at_x1"]+constant+boundary
        row["t17_clock"] = {"integrated_density": float(constant), "top_lag": upper["lag_at_x1"],
                            "boundary_correction": boundary, "corrected_lag": float(lag),
                            "lag_defect": float(lag-event["clock_lag"]), "quadrature_error": float(error),
                            "decomposition_error_at_minimum": t17_minimum["t17_direct_density_identity_defect"]}
        if t17_roots:
            cuts = [x_return, *(root["x1"] for root in t17_roots), x_top]
            signed = []
            for lo,hi in zip(cuts,cuts[1:]):
                work, err = quad_vec(lambda q:density(q)["t17_density"],lo,hi,epsabs=1e-14,epsrel=2e-11)
                signed.append({"q_interval":[lo,hi],"integral":float(work),"quadrature_error":float(err)})
            row["t17_clock"].update(signed_pieces=signed, positive_part=sum(max(0.,part["integral"]) for part in signed),
                                    negative_part=sum(min(0.,part["integral"]) for part in signed))
    if scout_x is not None and x_return < scout_x < x_top:
        row["same_scout_coordinate"] = density(scout_x)
    if scout_t17_x is not None and x_return < scout_t17_x < x_top:
        row["same_scout_t17_coordinate"] = density(scout_t17_x)
    if scout_ratio_x is not None and x_return < scout_ratio_x < x_top:
        row["same_scout_ratio_coordinate"] = density(scout_ratio_x)
    return row


def perturb(anchor, offset, name):
    r = anchor.rho1*np.exp(offset[0])
    s = r+(anchor.rho2-anchor.rho1)*np.exp(offset[1])
    a = np.asarray(anchor.alpha1)*np.exp(offset[2:4])
    x = sigmoid(logit(anchor.u0)+offset[4:])
    return anchor._replace(name=name, rho1=float(r), rho2=float(s), alpha1=tuple(a), u0=tuple(x))


def verify(case, scout, samples, *, endpoints=False, require_variance=True, probe_near_scan=False):
    results = []
    for settings in SETTINGS:
        try:
            row = audit(case, settings, samples, scout_x=scout["minimum"]["x1"],
                        scout_t17_x=scout["t17_minimum"]["x1"],
                        scout_ratio_x=(scout.get("t17_A_maximum") or {}).get("x1"), refine=True, endpoints=endpoints,
                        require_variance=require_variance, probe_near_scan=probe_near_scan)
            if row["status"] == "qualified positive loop":
                original = diagnose(case, settings, samples)
                row["clock_work"] = {key: original[key] for key in
                                     ("time_u", "time_v", "clock_lag", "first_return", "direct_clock_defect",
                                      "ibp_clock_defect", "corrected_ibp", "integral_ibp_first",
                                      "integral_ibp_second", "quadrature_error_estimate")}
            results.append(row)
        except FAILURES as exc:
            results.append({"method": settings.method, "status": "verification error", "error": str(exc)})
    qualified = all(row["status"] == "qualified positive loop" for row in results)
    if qualified:
        first, second = results
        agrees = _solver_agreement(first["first_return"], second["first_return"])
        control = True
        for row in results:
            lag = row["first_return"]["clock_lag"]
            tolerance = min(2e-7, max(3e-10, 2e-5*abs(lag)))
            control &= (abs(row["clock_work"]["ibp_clock_defect"]) < tolerance and
                        abs(row["clock_work"]["clock_lag"]-lag) < tolerance and abs(row["t17_clock"]["lag_defect"])<tolerance)
        corroborated = all(row.get("same_scout_coordinate", {}).get("normalized", 0.) < -SIGN_FLOOR for row in results)
        peaks_u, peaks_v = first["logit_gap_peaks"], second["logit_gap_peaks"]
        peak_agreement = bool(len(peaks_u)==len(peaks_v) and len(peaks_u)>0 and
                              all(abs(p["x1"]-q["x1"]) < 1e-7 and p["first"]*q["first"] > 0
                                  for p, q in zip(peaks_u, peaks_v)))
        peak_negative = peak_agreement and any(all(point["first_negative_criterion"] and
                                                    point["W_ratio_v_over_kappa_u"] > 1+SIGN_FLOOR and point["first"] < -1e-9
                                                    for point in match) for match in zip(peaks_u, peaks_v))
        lag_negative = all(row["first_return"]["clock_lag_bounds"][1] < 0 for row in results)
        negative_endpoints = [name for name in ("scan2", "return") if endpoints and all(
            row[key][name]["expanded_normalized"] < -SIGN_FLOOR and row[key][name]["full"] < -1e-9
            for row in results for key in ("matched_endpoints", "original_overlap_endpoints"))]
        t17_negative = all(row.get("same_scout_t17_coordinate", {}).get("t17_normalized",0.) < -SIGN_FLOOR and
                           row.get("same_scout_t17_coordinate", {}).get("t17_density",0.) < -1e-9 for row in results)
        t17_negative_endpoints = [name for name in ("scan2", "return") if endpoints and all(
            row[key][name]["t17_normalized"] < -SIGN_FLOOR and row[key][name]["t17_density"] < -1e-9
            for row in results for key in ("matched_endpoints", "original_overlap_endpoints"))]
        ratio_controls = [row.get("same_scout_ratio_coordinate", {}) for row in results]
        ratio_agrees = all(point.get("t17_A_usable_interior") and
                           max(abs(point["t17_A_relative_identity_defect"]),
                               abs(point["t17_A_raw_velocity_relative_defect"]))<2e-8 for point in ratio_controls)
        if ratio_agrees:
            ratio_agrees = abs(ratio_controls[0]["t17_A"]-ratio_controls[1]["t17_A"])<2e-7
        ratio_above_one = ratio_agrees and all(point["t17_A"]>1+SIGN_FLOOR and
                                              point["t17_N"]<0 for point in ratio_controls)
    else:
        agrees = control = corroborated = peak_agreement = peak_negative = lag_negative = False
        negative_endpoints = []
        t17_negative, t17_negative_endpoints = False, []
        ratio_agrees = ratio_above_one = False
    return {"case": case._asdict(), "results": results, "confirmed_loop": bool(qualified and agrees and control),
            "confirmed_logit_gap_peaks": bool(qualified and agrees and peak_agreement),
            "verified_negative_density": bool(qualified and agrees and control and (corroborated or negative_endpoints)),
            "verified_negative_endpoints": negative_endpoints if qualified and agrees and control else [],
            "verified_negative_first_at_peak": bool(qualified and agrees and control and peak_negative),
            "verified_negative_t17": bool(qualified and agrees and control and (t17_negative or t17_negative_endpoints)),
            "verified_negative_t17_endpoints": t17_negative_endpoints if qualified and agrees and control else [],
            "verified_t17_A": bool(qualified and agrees and control and ratio_agrees),
            "verified_t17_A_above_one": bool(qualified and agrees and control and ratio_above_one),
            "verified_negative_return_lag": bool(qualified and agrees and control and lag_negative)}


def objective(row, key):
    if key == "density":
        return row["minimum"]["normalized"]
    if key == "expanded-density":
        return row["minimum_expanded"]["expanded_normalized"]
    if key == "peak":
        ratios = [point["W_ratio_v_over_kappa_u"] for point in row["logit_gap_peaks"]
                  if min(point["W_A_u_and_v"])>W_FLOOR and point["W_ratio_v_over_kappa_u"] is not None]
        return -max(ratios) if ratios else np.inf
    if key == "lag":
        return row["first_return"]["clock_lag"]
    if key == "constant-weight":
        return min(row["t17_minimum"]["t17_normalized"],
                   *(point["t17_normalized"] for point in row["matched_endpoints"].values()))
    if key == "ratio":
        maximum = row["t17_A_maximum"]
        return -maximum["t17_A"] if maximum is not None else np.inf
    return min(point["expanded_normalized"] for point in row["matched_endpoints"].values())


def run(explicit, seed, count, tuning, samples, finalists, *, anchors=(), objectives=("density",), width=1., skew=False):
    rng, counts, leads = np.random.default_rng(seed), Counter(), []
    seen = set()
    seeds = tuple(anchors) or SEEDS
    normal_scales = [.075,.22,.045,.045,.20,.16] if anchors else [.6,.7,.30,.30,.48,.48]
    scales = np.array([.50,.95,.27,.27,.50,.50] if skew else normal_scales)*width
    endpoints = bool(anchors or any(key in objectives for key in ("endpoint","constant-weight","ratio")))

    def identity(case):
        return case.rho1, case.rho2, *case.alpha1, *case.u0, case.tau

    def collect(case):
        key = identity(case)
        if key in seen:
            return
        seen.add(key)
        try:
            row = audit(case, SETTINGS[0], samples, endpoints=endpoints)
        except FAILURES as exc:
            row = {"case": case._asdict(), "status": "solver or chart failure", "error": str(exc)}
        counts[row["status"]] += 1
        if row["status"] == "qualified positive loop":
            counts["density_points"] += row["resolved_density_points"]
            counts["negative_density_points"] += row["negative_density_points"]
            counts["negative_t17_points"] += row["t17_negative_points"]
            counts["t17_A_interior_points"] += row["t17_A_interior_points"]
            counts["t17_A_above_one_points"] += row["t17_A_above_one_points"]
            counts["t17_A_g0_nonpositive_points"] += row["t17_A_g0_nonpositive_points"]
            if endpoints:
                counts["t17_A_exact_zero_endpoints"] += sum(point["t17_A"]==0 for point in row["matched_endpoints"].values())
            leads.append((case, row))
        emit({"kind": "scout", **row})

    def ranked(key):
        return sorted([(objective(row, key), case, row) for case, row in leads if np.isfinite(objective(row, key))],
                      key=lambda item: item[0])

    for case in explicit or seeds:
        collect(case)
    for index in range(count):
        anchor = seeds[index%len(seeds)]
        step = index//len(seeds)
        scale = (.06, .16, .30, .55, .85)[step%5]
        if anchors and step < 36:
            offset = np.eye(6)[(step//2)%6]*(-1 if step%2==0 else 1)*(.06, .23, .62)[step//12]
        elif not anchors and step < 12:
            offset = np.eye(6)[(step//2)%6]*(-1 if step%2==0 else 1)*.21
        else:
            offset = rng.normal(size=6)*scale
        collect(perturb(anchor, offset*scales, f"density-near-{index:04d}"))
    for index in range(tuning):
        target = objectives[index%len(objectives)]
        top = ranked(target)[:(4 if anchors else 6)]
        anchor = top[int(rng.integers(len(top)))][1] if top else seeds[index%len(seeds)]
        offset = rng.normal(size=6)*scales*10**rng.uniform(-2.4 if anchors else -1.9, -.55 if anchors else -.65)
        collect(perturb(anchor, offset, f"density-tune-{index:04d}"))
    picks, scores = {}, {}
    for key in objectives:
        candidates = ranked(key)
        scores[key] = candidates[0][0] if candidates else None
        for _, case, row in candidates[:finalists]:
            picks.setdefault(identity(case), (case, row, []))[2].append(key)
    for case, row, reasons in picks.values():
        result = verify(case, row, max(140, 2*samples), endpoints=endpoints)
        counts["confirmed_loops"] += result["confirmed_loop"]
        counts["verified_negative_density"] += result["verified_negative_density"]
        counts["verified_negative_first_at_peak"] += result["verified_negative_first_at_peak"]
        counts["verified_negative_return_lag"] += result["verified_negative_return_lag"]
        counts["verified_negative_t17"] += result["verified_negative_t17"]
        counts["verified_t17_A"] += result["verified_t17_A"]
        counts["verified_t17_A_above_one"] += result["verified_t17_A_above_one"]
        emit({"kind": "replay", "objectives": reasons, "scout_minimum": row["minimum"], **result})
    emit({"kind": "summary", "seed": seed, "counts": counts,
          "best_sampled_normalized": min((row["minimum"]["normalized"] for _, row in leads), default=None),
          "best_objectives_minimized": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--finalists", type=int, default=2)
    parser.add_argument("--case", action="append", default=[], help="original AttackCase JSON")
    parser.add_argument("--archive", type=Path, action="append", default=[], help="qualified scout cases from JSONL")
    parser.add_argument("--anchor", action="append", default=[], help="original AttackCase JSON for perturbations")
    parser.add_argument("--named-t17", action="store_true", help="check the three named constant-weight controls")
    parser.add_argument("--objective", action="append", choices=("density", "expanded-density", "peak", "lag", "endpoint", "constant-weight","ratio"))
    parser.add_argument("--width", type=float, default=1., help="perturbation width multiplier")
    parser.add_argument("--skew", action="store_true", help="perturb diffusion ratios and fitted weight inputs more widely")
    args = parser.parse_args()
    if min(args.count, args.tune, args.finalists)<0 or args.samples<32 or not 0 < args.width <= 4:
        parser.error("expected nonnegative counts, at least 32 samples and width in (0,4]")
    anchors = [AttackCase(**json.loads(raw)) for raw in args.anchor]
    explicit = [AttackCase(**json.loads(raw)) for raw in args.case]
    for path in args.archive:
        with path.open() as data:
            for line in data:
                row = json.loads(line)
                if row.get("kind")=="scout" and row.get("status")=="qualified positive loop":
                    explicit.append(AttackCase(**row["case"]))
    if args.named_t17:
        explicit.extend(T17_SEEDS)
        if not anchors and args.count:
            anchors = T17_SEEDS
    objectives = args.objective or (("constant-weight",) if args.named_t17 else
                                   ("expanded-density", "peak", "lag", "endpoint") if anchors else ("density",))
    run(explicit, args.seed, args.count, args.tune, args.samples, args.finalists,
        anchors=anchors, objectives=objectives, width=args.width, skew=args.skew)


if __name__ == "__main__":
    main()
