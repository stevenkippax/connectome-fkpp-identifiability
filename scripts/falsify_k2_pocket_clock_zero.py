"""Resolve synchronous node-1 clock crossings before off-clock geometric pocket returns.

Both clocks are elapsed since scan 2. At a common physical coordinate q=x1,
L(q)=t_v(q)-t_u(q) and y(q)=v0(t_v(q))-u0(t_u(q)).
"""

import argparse
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import f, initial_velocity, logit, sigmoid, sigmoid_difference, sigmoid_prime
from falsify_k2_level_continuation import NUMERICAL_FAILURES, _sign_brackets
from falsify_k2_regime_a import UPWARD_POCKET, _curves, _normalize
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import SETTINGS


SECOND_POCKET = AttackCase("second-pocket", .1312650517428685, .1785491357164557,
                           (-4.676307636654071, 2.1290599034980984),
                           (.0012727163835445131, .011617056788524831), 12.)


def _roots(grid, values, evaluate, floor):
    return [{"root": float(brentq(evaluate, lo, hi, xtol=5e-14)), "bracket": [lo, hi],
             "bracket_values": [float(evaluate(lo)), float(evaluate(hi))]}
            for lo, hi in _sign_brackets(grid, values, floor)]


def _time_audit(grid, values, evaluate, floor, *, skip_initial=False):
    start = int(skip_initial)
    roots = _roots(grid[start:], values[start:], evaluate, floor)
    for root in roots:
        root["direction"] = "up" if root["bracket_values"][1] > 0 else "down"
    resolved = np.flatnonzero(np.abs(values[start:]) > floor) + start
    departure = int(resolved[0]) if len(resolved) else None
    return {"floor": floor, "at_scan2": float(values[0]), "at_horizon": float(values[-1]),
            "min_after_scan2": float(min(values[1:])), "max_after_scan2": float(max(values[1:])),
            "initial_resolved_departure": None if departure is None else
            {"tau": float(grid[departure]), "value": float(values[departure])},
            "crossings": roots}


def _synchronous_order_metrics(curves, floor, horizon, t0, t1, loop_end, samples):
    """Measure the node-0 sign before t1, or through the loop if t1 is absent."""
    end = t1 if t1 is not None else min(horizon, loop_end if loop_end is not None else horizon)
    begin = max(.001, .01*end)
    times = np.unique(np.r_[np.geomspace(begin, end, samples), np.linspace(begin, end, samples)])
    gaps = curves(times)[2]
    norms = np.linalg.norm(gaps, axis=0)
    usable = norms > max(1e-8, 32*floor)
    minimum = None
    if np.any(usable):
        resolved_times = times[usable]
        resolved_gaps = gaps[:, usable]
        ratios = resolved_gaps[0]/norms[usable]
        i = np.argmin(ratios)
        minimum = {"tau": float(resolved_times[i]), "normalized_gap0": float(ratios[i]),
                   "logit_gap": resolved_gaps[:, i].tolist()}
    end_gap = curves(end)[2]
    scale = max(norms)
    result = {"sampling_interval": [begin, end], "resolved_samples": int(np.count_nonzero(usable)),
              "minimum_projection": minimum, "peak_logit_gap": float(scale), "end_logit_gap": end_gap.tolist(),
              "end_gap0_over_peak_gap": float(end_gap[0]/scale) if scale > max(1e-8, 32*floor) else None,
              "strict_earlier_brackets": None}
    if t0 is not None and t1 is not None and t0 < t1:
        # Explicitly separate the strict sign intervals, including a positive pre-downcross departure.
        radius = min((t1-t0)/4, t0/4, (horizon-t1)/2, .05)
        if radius > 0.:
            zero_window, one_window = [(t-radius, t+radius) for t in (t0, t1)]
            zero_values = [float(curves(t)[2][0]) for t in zero_window]
            one_values = [float(curves(t)[2][1]) for t in one_window]
            if (zero_values[0] > floor and zero_values[1] < -floor
                    and one_values[0]*one_values[1] < 0. and min(map(abs, one_values)) > floor):
                result["strict_earlier_brackets"] = {
                    "delta_z0": [zero_window, zero_values], "delta_z1": [one_window, one_values]}
    return result


def _reduced_clock(phase, first_clock, first_geo, samples):
    q_geo, q_clock = first_geo["q"], first_clock["q"]
    fractions = np.unique(np.r_[np.linspace(0., 1., samples), .0001, .001, .01, .99, .999, .9999])

    @lru_cache(maxsize=4096)
    def evaluate(fraction):
        point = phase(q_geo+(q_clock-q_geo)*fraction)
        point["fraction_from_geometry"] = float(fraction)
        return point

    rows = [evaluate(t) for t in fractions]

    def minimum(key, trim=0.):
        indices = [i for i, t in enumerate(fractions) if trim <= t <= 1-trim and rows[i][key] is not None]
        if not indices:
            return None
        values = np.array([rows[i][key] for i in indices])
        candidates = [rows[indices[np.argmin(values)]]]
        for left, mid, right in zip(indices, indices[1:], indices[2:]):
            center = rows[mid][key]
            if center + 8*np.finfo(float).eps*max(1e-6, abs(center)) < min(rows[left][key], rows[right][key]):
                optimum = minimize_scalar(lambda t: evaluate(t)[key],
                                          bounds=(fractions[left], fractions[right]), method="bounded",
                                          options={"xatol": 2e-10})
                candidates.append(evaluate(float(optimum.x)))
        return min(candidates, key=lambda row: row[key])

    floor = 1e-12
    numerators = np.array([row["clock_numerator"] for row in rows])
    sign_brackets = _roots(fractions, numerators, lambda t: evaluate(t)["clock_numerator"], floor)
    widths = q_clock-q_geo
    integral, estimated_error = quad(lambda t: widths*evaluate(t)["clock_integrand"], 0., 1.,
                                     epsabs=5e-12, epsrel=5e-10)
    clock_difference = first_geo["L"]-first_clock["L"]
    return {"q_interval": [q_geo, q_clock], "lag_at_synchronous": first_clock["L"],
            "lag_at_geometry": first_geo["L"], "reduced_clock_difference": clock_difference,
            "reduced_integral": integral, "quadrature_error_estimate": estimated_error,
            "integral_defect": integral-clock_difference, "samples": len(rows),
            "negative_samples": int(np.count_nonzero(numerators < -floor)),
            "numerator_sign_floor": floor, "sign_brackets_fraction": sign_brackets,
            "minimum_numerator": minimum("clock_numerator"),
            "minimum_interior_numerator": minimum("clock_numerator", .0001),
            "minimum_central_numerator": minimum("clock_numerator", .01),
            "minimum_rival_term_ratio": minimum("numerator_over_rival_terms"),
            "minimum_base_term_ratio": minimum("numerator_over_base_terms"),
            "minimum_full_split_ratio": minimum("numerator_over_full_split"),
            "maximum_decomposition_defect": max(abs(row["numerator_rival_check"]) for row in rows)}


def diagnose(factor, horizon, samples, settings, *, alpha0_offset=0., seed=UPWARD_POCKET, reduced=False):
    a0, a1 = seed.alpha1
    case = seed._replace(rho2=seed.rho1+factor*(seed.rho2-seed.rho1), tau=horizon,
                         alpha1=(a0+alpha0_offset, a1))
    normalized, meta = _normalize(case, settings)
    if normalized is None:
        raise ValueError(meta["screened"])
    chart_case, a, b, delta, z1 = normalized
    r, s = chart_case.rho1, chart_case.rho2
    curves = _curves(chart_case, a, b, z1, horizon, settings, True)
    grid = np.unique(np.r_[0., np.geomspace(1e-7, horizon, samples), np.linspace(0., horizon, samples)])
    z_u, z_v, logit_gaps, gaps = curves(grid)
    scan2_logit_defect = float(np.max(np.abs(z_v[:, 0]-z_u[:, 0])))
    if scan2_logit_defect > 1e-9:
        raise ValueError("unresolved original scan-2 fit")
    state_floor = max(1e-11, 32*float(np.max(np.abs(gaps[:, 0]))))

    def forcing(z):
        # The same v-minus-u logit field difference, evaluated on either actual orbit.
        return float((b[1]-a[1])-(s-r)*f(z)[1])

    g_audits = {label: _time_audit(grid, np.array([forcing(z) for z in path.T]),
                                   lambda t, i=index: forcing(curves(t)[i]), 1e-9)
                for index, (label, path) in enumerate((("u", z_u), ("v", z_v)))}
    logit0_audit = _time_audit(grid, logit_gaps[0], lambda t: float(curves(t)[2][0]),
                               max(1e-10, 32*scan2_logit_defect), skip_initial=True)
    logit1_audit = _time_audit(grid, logit_gaps[1], lambda t: float(curves(t)[2][1]),
                               logit0_audit["floor"], skip_initial=True)
    downward = [root for root in logit0_audit["crossings"] if root["direction"] == "down"]

    def velocities(zu, zv):
        return initial_velocity(r, a, zu), initial_velocity(s, b, zv)

    velocity_grid = np.array([velocities(u, v) for u, v in zip(z_u.T, z_v.T)])
    all_down = np.max(velocity_grid, axis=(1, 2)) < -1e-10
    stopped = np.flatnonzero(~all_down)
    if stopped.size:
        keep = int(stopped[0])
        grid, z_u, z_v, gaps, velocity_grid = (grid[:keep], z_u[:, :keep], z_v[:, :keep],
                                               gaps[:, :keep], velocity_grid[:keep])
    if len(grid) < 3:
        raise ValueError("both trajectories do not stay resolved decreasing after scan 2")

    def node1_gap(t):
        return float(curves(t)[3][1])

    # Ignore the known scan-2 root and bracket strict signed departures above the fitting floor.
    synchronous = _roots(grid[1:], gaps[1, 1:], node1_gap, state_floor)

    charts = [_inverse_chart(lambda t, index=index: curves(t)[index], -1., grid, z_path, 1)
              for index, z_path in enumerate((z_u, z_v))]
    if any(chart is None for chart in charts):
        raise ValueError("no reliable inverse node-1 chart")
    low, high = max(chart[0][0] for chart in charts), min(chart[0][-1] for chart in charts)
    x_scan, x_end = map(float, sigmoid(-np.array([low, high])))
    if x_end >= x_scan:
        raise ValueError("no common node-1 coordinate span")

    @lru_cache(maxsize=4096)
    def at_q(q):
        p = float(np.clip(-logit(q), low, high))
        t_u, zu0 = charts[0][2](p)
        t_v, zv0 = charts[1][2](p)
        return t_u, t_v, zu0, zv0

    def y(q):
        _, _, zu0, zv0 = at_q(q)
        return float(sigmoid_difference(zv0, zu0))

    def lag(q):
        t_u, t_v, *_ = at_q(q)
        return float(t_v-t_u)

    def phase(q):
        t_u, t_v, zu0, zv0 = at_q(q)
        z1_q = float(logit(q))
        u, v = [np.array([z0, z1_q]) for z0 in (zu0, zv0)]
        F_u, F_v = velocities(u, v)
        gap0 = y(q)
        growth = (b[1]-a[1])*sigmoid_prime(z1_q)
        diffusion_u, diffusion_v = [(s-r)*sigmoid_difference(z0, z1_q) for z0 in (zu0, zv0)]
        D1_u, D1_v = growth+diffusion_u, growth+diffusion_v
        numerator = s*gap0+D1_u
        rival_numerator = D1_v+r*gap0
        rival_scale = abs(D1_v)+r*abs(gap0)
        base_scale = abs(D1_u)+s*abs(gap0)
        full_scale = abs(growth)+abs(diffusion_v)+r*abs(gap0)
        return {"q": float(q), "elapsed_u": t_u, "elapsed_v": t_v, "L": lag(q), "y": y(q),
                "u": sigmoid(u).tolist(), "v": sigmoid(v).tolist(),
                "velocities": [F_u.tolist(), F_v.tolist()], "D1_u": float(D1_u), "D1_v": float(D1_v),
                "r_times_y": float(r*gap0), "s_times_y": float(s*gap0),
                "growth_component": float(growth), "rival_diffusion_component": float(diffusion_v),
                "clock_numerator": float(numerator), "numerator_check": float(numerator-(F_v[1]-F_u[1])),
                "numerator_rival_check": float(numerator-rival_numerator),
                "numerator_over_rival_terms": float(rival_numerator/rival_scale) if rival_scale > 1e-14 else None,
                "numerator_over_base_terms": float(numerator/base_scale) if base_scale > 1e-14 else None,
                "numerator_over_full_split": float(rival_numerator/full_scale) if full_scale > 1e-14 else None,
                "clock_integrand": float(numerator/(F_u[1]*F_v[1])),
                "dy_dq": float(F_v[0]/F_v[1]-F_u[0]/F_u[1]),
                "dL_dq": float(-numerator/(F_u[1]*F_v[1]))}

    fractions = np.unique(np.r_[np.linspace(0., 1., samples),
                               np.geomspace(1e-7, .08, samples//3)])
    qgrid = x_scan-(x_scan-x_end)*fractions
    y_values, lag_values = ([evaluate(q) for q in qgrid] for evaluate in (y, lag))
    geometric = [event for event in _roots(qgrid[1:], y_values[1:], y, state_floor)
                 if min(at_q(event["root"])[:2]) >= .001]
    phase_clock = [event for event in _roots(qgrid[1:], lag_values[1:], lag, 1e-8)
                   if min(at_q(event["root"])[:2]) >= .001]

    clock_rows = []
    for event in synchronous:
        t = event["root"]
        zu, zv, _, gap = curves(t)
        q = float(sigmoid(zu[1]))
        if t < .001 or not x_end < q < x_scan:
            continue
        clock_rows.append({**event, "tau": t, "state_gap_v_minus_u": gap.tolist(),
                           "synchronous_u": sigmoid(zu).tolist(), "synchronous_v": sigmoid(zv).tolist(),
                           **phase(q)})
    first_geo = ({**geometric[0], **phase(geometric[0]["root"])} if geometric else None)
    first_clock = clock_rows[0] if clock_rows else None
    t1 = first_clock["tau"] if first_clock else None
    t0 = downward[0]["root"] if downward else None
    g_first = {label: next((event["root"] for event in audit["crossings"] if event["direction"] == "up"), None)
               for label, audit in g_audits.items()}
    g_at_t1 = dict(zip(("u", "v"), map(forcing, curves(t1)[:2]))) if t1 is not None else None
    # For k=r/s the scaled form delta+(1-k) z' multiplies the base-orbit value by k only.
    g_scaled_at_t1 = {"u": r/s*g_at_t1["u"], "v": g_at_t1["v"]} if g_at_t1 is not None else None
    t16 = {"horizon": horizon, "samples": len(logit_gaps[0]), "t1_elapsed": t1, "t0_elapsed": t0,
           "t0_status": "found" if downward else "never-through-horizon",
           "first_delta_z0_downcrossing": downward[0] if downward else None,
           "later_delta_z0_downcrossings": downward[1:], "delta_z0": logit0_audit, "delta_z1": logit1_audit,
           "forcing_g1": g_audits, "g1_at_t1": g_at_t1, "g1_delta_plus_scaled_velocity_at_t1": g_scaled_at_t1,
           "first_g1_upcrossings": g_first,
           "t1_before_t0": t1 < t0 if t1 is not None and t0 is not None else None,
           "t1_before_g1_upcrossing": {label: t1 < tg if t1 is not None and tg is not None else None
                                       for label, tg in g_first.items()}}
    comparison = None
    if first_geo and first_clock:
        separation = first_clock["q"]-first_geo["q"]
        comparison = {"q_clock_minus_q_geometric": separation,
                      "separation_over_scan_to_geometry_q_drop": separation/(x_scan-first_geo["q"]),
                      "elapsed_geom_minus_clock": [first_geo[key]-first_clock["tau"]
                                                    for key in ("elapsed_u", "elapsed_v")],
                      "near_scan": phase(x_scan-.01*(x_scan-first_geo["q"]))}
    z_scan_u, z_scan_v = curves(0.)[:2]
    u_vel = a-r*f(z_scan_u)
    g_scan_v = b-a-(s-r)*f(z_scan_v)
    W_scan = delta[1]*u_vel[0]-delta[0]*u_vel[1]
    p_scan = sigmoid_prime(z_scan_u)
    loop_samples = ([phase(x_scan-fraction*(x_scan-first_geo["q"])) for fraction in np.linspace(.02, .98, 33)]
                    if first_geo else [])
    loop_ranges = {key: [min(row[key] for row in loop_samples), max(row[key] for row in loop_samples)]
                   for key in ("L", "y", "clock_numerator")} if loop_samples else None
    loop_y_min = loop_ranges["y"][0] if loop_ranges else None
    positive_loop = (first_geo is not None and 0 < delta[1] < delta[0] and W_scan > 1e-9
                     and loop_y_min > state_floor and abs(first_geo["dy_dq"]) > 1e-5)
    pocket = (positive_loop and p_scan[0] > p_scan[1]+1e-9 and g_scan_v[0] > 1e-9 and g_scan_v[1] < -1e-9
              and comparison is not None and first_clock["y"] > state_floor and first_clock["clock_numerator"] > 1e-8
              and comparison["q_clock_minus_q_geometric"] > state_floor)
    order = None
    if positive_loop:
        order = _synchronous_order_metrics(curves, logit0_audit["floor"], horizon, t0, t1,
                                            max(first_geo["elapsed_u"], first_geo["elapsed_v"]), samples)
    reduced_report = (_reduced_clock(phase, first_clock, first_geo, samples)
                      if reduced and positive_loop and comparison and comparison["q_clock_minus_q_geometric"] > state_floor
                      else None)
    return {"factor": factor, "alpha0_offset": alpha0_offset, "method": settings.method,
            "rtol": settings.rtol, "atol": settings.atol,
            "original_case": case._asdict(), "normalized_case": chart_case._asdict(),
            "alpha2": b.tolist(), "delta": delta.tolist(),
            "strict_sampled_pocket": bool(pocket), "scan2_W_A": float(W_scan), "scan2_p": p_scan.tolist(),
            "positive_sampled_y_loop": bool(positive_loop), "synchronous_order_margins": order,
            "reduced_clock": reduced_report,
            "scan2_rival_g": g_scan_v.tolist(), "loop_interior_y_minimum": loop_y_min,
            "loop_interior_sample_ranges": loop_ranges, "loop_range_sample_count": len(loop_samples),
            "scan2_original_logit_defect": scan2_logit_defect, "state_resolution_floor": state_floor,
            "decreasing_audit_horizon": float(grid[-1]), "decreasing_audit_grid_count": len(grid),
            "velocity_maxima_over_audit": np.max(velocity_grid, axis=0).tolist(), "scan2_overlap": phase(x_scan),
            "phase_audit_count": len(qgrid), "first_geometric": first_geo, "geometric_count": len(geometric),
            "phase_clock_roots": phase_clock, "synchronous_crossings": clock_rows,
            "later_synchronous_crossings": max(0, len(clock_rows)-1), "comparison": comparison, "t16": t16}


def _pocket_search(horizon, samples, offset_limit, rounds, seed):
    @lru_cache(maxsize=128)
    def trial(factor, offset, settings):
        try:
            return diagnose(factor, horizon, samples, settings, alpha0_offset=offset, seed=seed)
        except NUMERICAL_FAILURES as error:
            return {"factor": factor, "alpha0_offset": offset, "method": settings.method, "error": str(error)}

    def margin(row):
        return row["t16"]["g1_at_t1"]["v"]

    def replay(factor, offset):
        return [trial(factor, offset, settings) for settings in SETTINGS]

    def qualified(row):
        return bool(row.get("strict_sampled_pocket") and row["t16"]["g1_at_t1"] is not None)

    points = {(1., 0.): trial(1., 0., SETTINGS[0])}
    for factor in np.linspace(.55, 1.75, 5):
        for offset in (-offset_limit, 0., offset_limit):
            points[(float(factor), offset)] = trial(float(factor), offset, SETTINGS[0])
    for level in range(rounds):
        feasible = [key for key, row in points.items() if qualified(row)]
        if not feasible:
            break
        center = min(feasible, key=lambda key: margin(points[key]))
        for df, da in ((-.15, 0.), (.15, 0.), (0., -offset_limit/2), (0., offset_limit/2)):
            factor = float(np.clip(center[0]+df/(2**level), .55, 1.75))
            offset = float(np.clip(center[1]+da/(2**level), -offset_limit, offset_limit))
            if (factor, offset) not in points:
                points[factor, offset] = trial(factor, offset, SETTINGS[0])

    ranked = sorted((key for key, row in points.items() if qualified(row)), key=lambda key: margin(points[key]))
    verified, sign_challenge = None, None
    for key in ranked:
        attempts = replay(*key)
        if all(qualified(row) for row in attempts) and abs(margin(attempts[0])-margin(attempts[1])) <= 5e-7:
            continuation = [trial(1+t*(key[0]-1), t*key[1], SETTINGS[0]) for t in np.linspace(0., 1., 5)]
            verified = {"parameter": key, "original_replays": attempts,
                        "from_seed_all_five_checkpoints_qualified": all(qualified(row) for row in continuation),
                        "from_seed_margins": [margin(row) if qualified(row) else None for row in continuation]}
            if all(margin(row) < -1e-8 for row in attempts):
                sign_challenge = key
            break

    bracket_report = None
    if sign_challenge is not None:
        positives = [key for key in ranked if margin(points[key]) > 1e-8]
        positives.sort(key=lambda key: np.linalg.norm(np.subtract(key, sign_challenge)))
        for positive in positives:
            result = []
            for settings in SETTINGS:
                def along(t):
                    factor, offset = (1-t)*np.array(positive)+t*np.array(sign_challenge)
                    row = trial(float(factor), float(offset), settings)
                    if not qualified(row):
                        raise ValueError("continuation loses the resolved positive-orientation loop")
                    return row

                try:
                    checks = [along(t) for t in np.linspace(0., 1., 7)]
                    signs = [margin(row) for row in checks]
                    if signs[0] <= 1e-8 or signs[-1] >= -1e-8:
                        raise ValueError("independent sign margins do not bracket zero")
                    span = _sign_brackets(np.linspace(0., 1., 7), signs, 1e-8)[0]
                    root = brentq(lambda t: margin(along(t)), *span, xtol=2e-9)
                    result.append({"method": settings.method, "fraction": root, "root": along(root),
                                   "endpoint_margins": [signs[0], signs[-1]], "sampled_margins": signs})
                except NUMERICAL_FAILURES as error:
                    result.append({"method": settings.method, "error": str(error)})
            if all("error" not in row for row in result) and abs(result[0]["fraction"]-result[1]["fraction"]) < 1e-5:
                bracket_report = {"positive_parameter": positive, "negative_parameter": sign_challenge,
                                  "independent_bracket": result}
                break

    emit({"stage": "pocket-rival-order-search", "gap_multiplier_bounds": [.55, 1.75],
          "alpha0_offset_bounds": [-offset_limit, offset_limit], "attempted": len(points),
          "qualified": len(ranked), "negative_scout": sum(margin(points[key]) < -1e-8 for key in ranked),
          "minimum_reproduced": verified, "negative_bracket": bracket_report})


def _synchronous_order_search(seeds, horizon, samples, random_count, rng_seed, radius, replay_count):
    rng = np.random.default_rng(rng_seed)

    def attempt(seed, point, settings):
        factors = 1.+.32*point[0]
        varied = seed._replace(alpha1=tuple(np.asarray(seed.alpha1)+.1*point[1:3]),
                               u0=tuple(sigmoid(logit(seed.u0)+.14*point[3:])))
        try:
            return diagnose(factors, horizon, samples, settings, seed=varied)
        except NUMERICAL_FAILURES as error:
            return {"method": settings.method, "error": str(error)}

    def resolved(row):
        audit = row.get("t16", {}).get("delta_z0", {})
        departure = audit.get("initial_resolved_departure") or {}
        return bool(row.get("positive_sampled_y_loop") and departure.get("value", 0.) > audit.get("floor", 0.))

    def result_class(row):
        if not resolved(row):
            return "outside-positive-departure-loop"
        if row["t16"]["t1_elapsed"] is None:
            return "no-t1-through-audit"
        if row["synchronous_order_margins"]["strict_earlier_brackets"]:
            return "strict-earlier-t0"
        if row["t16"]["t1_before_t0"] is False:
            return "earlier-t0-unresolved-brackets"
        order = row["synchronous_order_margins"]
        if (order["peak_logit_gap"] > 1e-4 and order["end_gap0_over_peak_gap"] is not None
                and abs(order["end_gap0_over_peak_gap"]) < 1e-3):
            return "near-coincident-unresolved"
        return "positive-departure-loop-with-t1"

    attempts, all_rows = 0, []
    axes = radius*np.eye(5)
    for seed in seeds:
        design = np.vstack((np.zeros(5), axes, -axes, rng.uniform(-radius, radius, size=(random_count, 5))))
        for point in design:
            attempts += 1
            result = attempt(seed, point, SETTINGS[0])
            all_rows.append((seed, point, result))

    positive = [entry for entry in all_rows if resolved(entry[2])]
    with_t1 = [entry for entry in positive if entry[2]["t16"]["t1_elapsed"] is not None]
    without_t1 = [entry for entry in positive if entry[2]["t16"]["t1_elapsed"] is None]
    suspected = [entry for entry in with_t1 if result_class(entry[2]) in
                 ("strict-earlier-t0", "earlier-t0-unresolved-brackets")]
    near = [entry for entry in with_t1 if result_class(entry[2]) == "near-coincident-unresolved"]

    def min_projection(entry):
        score = entry[2]["synchronous_order_margins"]["minimum_projection"]
        return score["normalized_gap0"] if score else np.inf

    def end_projection(entry):
        score = entry[2]["synchronous_order_margins"]["end_gap0_over_peak_gap"]
        return score if score is not None else np.inf

    emit({"stage": "synchronous-order-summary", "attempted": attempts,
          "solver_errors": sum("error" in entry[2] for entry in all_rows),
          "positive_y_loops": sum(bool(entry[2].get("positive_sampled_y_loop")) for entry in all_rows),
          "positive_y_loops_with_positive_initial_delta_z0": len(positive),
          "loops_with_t1": len(with_t1), "loops_without_t1": len(without_t1),
          "strict_pocket_with_t1": sum(entry[2]["strict_sampled_pocket"] for entry in with_t1),
          "strict_earlier_t0_scouts": sum(result_class(entry[2]) == "strict-earlier-t0" for entry in suspected),
          "other_earlier_t0_scouts": sum(result_class(entry[2]) == "earlier-t0-unresolved-brackets" for entry in suspected),
          "near_coincident_scouts": len(near)})
    finalists = [("earlier-t0", entry) for entry in suspected]
    finalists.extend(("near-coincident", entry) for entry in sorted(near, key=lambda entry: abs(end_projection(entry)))
                     [:replay_count])
    for label, rows, key in (("pre-t1-projection", with_t1, min_projection),
                             ("terminal-relative-to-peak", with_t1, end_projection),
                             ("no-t1-projection", without_t1, min_projection)):
        finalists.extend((label, entry) for entry in sorted(rows, key=key)[:replay_count])
    replays_by_case = {}
    for label, (seed, point, scout) in finalists:
        key = seed.name, tuple(point)
        if key not in replays_by_case:
            replays_by_case[key] = [attempt(seed, point, settings) for settings in SETTINGS]
        replays = replays_by_case[key]
        verified_earlier = all(result_class(row) == "strict-earlier-t0" for row in replays)
        replayed_stratum = all(resolved(row) and (row["t16"]["t1_elapsed"] is None) == (label == "no-t1-projection")
                               for row in replays)
        emit({"stage": "synchronous-order-replay", "objective": label, "seed": seed.name, "offsets": point.tolist(),
              "verified_strict_earlier_t0": bool(verified_earlier), "stratum_reproduced": bool(replayed_stratum),
              "scout": scout, "original_replays": replays})


def _reduced_cases(seed, args, factors):
    if args.case is None and args.factors is None and args.alpha0_offset == 0.:
        yield UPWARD_POCKET, 1., 0.
        yield UPWARD_POCKET._replace(name="066-gap-1.4"), 1.4, 0.
        yield UPWARD_POCKET._replace(name="066-negative-rival"), .85, .035
        yield SECOND_POCKET, 1., 0.
    else:
        yield from ((seed, factor, args.alpha0_offset) for factor in factors)
    for path in args.reduced_input:
        with open(path) as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        records = [row for row in records if row.get("first_return") and isinstance(row.get("case"), dict)]
        near_clock = sorted(records, key=lambda row: abs(row["first_return"].get("clock_lag", np.inf)))
        wide_loop = sorted(records, key=lambda row: max(row.get("interior_y_range") or [0.]), reverse=True)
        seen = set()
        for a, b in zip(near_clock, wide_loop):
            for row in (a, b):
                case = AttackCase(**row["case"])
                key = (case.rho1, case.rho2, *case.alpha1, *case.u0)
                if key not in seen and len(seen) < args.reduced_limit:
                    yield case, 1., 0.
                    seen.add(key)


def _reduced_search(seed, args, factors):
    seen = set()
    for case, factor, offset in _reduced_cases(seed, args, factors):
        key = (case.rho1, case.rho1+factor*(case.rho2-case.rho1), case.alpha1[0]+offset, case.alpha1[1], *case.u0)
        if key in seen:
            continue
        seen.add(key)
        rows = []
        for settings in SETTINGS:
            try:
                rows.append(diagnose(factor, args.horizon, args.samples, settings,
                                     alpha0_offset=offset, seed=case, reduced=True))
            except NUMERICAL_FAILURES as error:
                rows.append({"method": settings.method, "error": str(error)})
        metrics = [row.get("reduced_clock") for row in rows]
        qualified = all(item is not None for item in metrics)
        negative = False
        if qualified:
            minima = [item["minimum_interior_numerator"] for item in metrics]
            values = [point["clock_numerator"] for point in minima]
            negative = (max(values) < -max(1e-12, 8*abs(values[0]-values[1]))
                        and abs(minima[0]["fraction_from_geometry"]-minima[1]["fraction_from_geometry"]) <= .005)
        emit({"stage": "reduced-clock", "case_name": case.name, "strict_interior_negative_reproduced": bool(negative),
              "dual_qualified": qualified, "original_replays": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=float, nargs="+", help="multipliers on s-r")
    parser.add_argument("--case", help='original AttackCase JSON or "second-pocket"')
    parser.add_argument("--horizon", type=float, default=12.)
    parser.add_argument("--samples", type=int, default=184)
    parser.add_argument("--pocket-search", action="store_true", help="search rival g sign at the first clock zero")
    parser.add_argument("--pocket-alpha0-offset", type=float, default=.14, help="maximum absolute base alpha0 shift")
    parser.add_argument("--pocket-rounds", type=int, default=2, help="local refinement rounds after the small parameter grid")
    parser.add_argument("--alpha0-offset", type=float, default=0., help="single additive base alpha0 shift for replay")
    parser.add_argument("--synchronous-order-search", action="store_true", help="seek a node-0 downcross before t1")
    parser.add_argument("--order-random", type=int, default=6, help="additional correlated points per order-search seed")
    parser.add_argument("--order-radius", type=float, default=1.)
    parser.add_argument("--order-seed", type=int, default=20261130)
    parser.add_argument("--order-replay", type=int, default=2)
    parser.add_argument("--reduced-clock", action="store_true", help="test the numerator after the first clock zero only")
    parser.add_argument("--reduced-input", action="append", default=[], help="read a small validated density archive")
    parser.add_argument("--reduced-limit", type=int, default=3, help="maximum cases selected from each density archive")
    args = parser.parse_args()
    try:
        seed = (UPWARD_POCKET if args.case is None else SECOND_POCKET if args.case == "second-pocket"
                else AttackCase(**json.loads(args.case)))
    except (ValueError, TypeError) as error:
        parser.error(f"invalid --case: {error}")
    factors = args.factors or ((1., 1.4) if args.case is None else (1.,))
    if not (.01 < args.horizon <= 1000 and args.samples >= 48
            and all(np.isfinite(x) and x > 0 for x in factors)
            and 0 < args.pocket_alpha0_offset <= .5 and 0 <= args.pocket_rounds <= 5
            and abs(args.alpha0_offset) <= .5 and args.order_random >= 0 and 0 < args.order_radius <= 2.5
            and args.order_replay >= 0 and 0 <= args.reduced_limit <= 12):
        parser.error("invalid comparison horizon, grid or diffusion-gap multipliers")
    if sum((args.reduced_clock, args.synchronous_order_search, args.pocket_search)) > 1:
        parser.error("choose one diagnostic search at a time")
    if args.reduced_clock:
        _reduced_search(seed, args, factors)
        return
    if args.synchronous_order_search:
        seeds = (UPWARD_POCKET, SECOND_POCKET) if args.case is None else (seed,)
        _synchronous_order_search(seeds, args.horizon, args.samples, args.order_random, args.order_seed,
                                  args.order_radius, args.order_replay)
        return
    if args.pocket_search:
        _pocket_search(args.horizon, args.samples, args.pocket_alpha0_offset, args.pocket_rounds, seed)
        return
    for factor in factors:
        for settings in SETTINGS:
            try:
                emit(diagnose(factor, args.horizon, args.samples, settings, alpha0_offset=args.alpha0_offset, seed=seed))
            except NUMERICAL_FAILURES as error:
                emit({"factor": factor, "method": settings.method, "error": str(error)})


if __name__ == "__main__":
    main()
