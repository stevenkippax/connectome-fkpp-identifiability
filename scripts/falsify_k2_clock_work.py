"""Replay the first normalized Regime A geometric returns and their x1 clocks."""

import argparse
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import f, f_and_jacobian, logit, sigmoid, sigmoid_difference, sigmoid_prime
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_regime_a import UPWARD_POCKET, _curves, _normalize
from falsify_k2_work_slope import C7B, SETTINGS


CASES = {
    "c7b": C7B._replace(tau=2.5),
    "upward-pocket": UPWARD_POCKET._replace(tau=4.),
    "ratio1000": AttackCase("directed-return-1000", .001, 1.,
                             (-.004673303518220132, .0012901478313133482),
                             (.30837509244712935, .8072339605974098), 1.5),
}


def _ranges_and_roots(grid, values, fn, floor):
    values = np.asarray(values)
    return {
        "min": float(min(values)), "max": float(max(values)), "resolution_floor": floor,
        "positive": int(np.count_nonzero(values > floor)),
        "negative": int(np.count_nonzero(values < -floor)),
        "unresolved": int(np.count_nonzero(np.abs(values) <= floor)),
        "roots": [{"x1": float(brentq(fn, left, right, xtol=6e-16)),
                   "bracket": [left, right], "bracket_values": [float(fn(left)), float(fn(right))]}
                  for left, right in _sign_brackets(grid, values, floor)],
    }


def diagnose(case, settings, samples):
    normalized, metadata = _normalize(case, settings)
    if normalized is None:
        raise ValueError(f"{case.name}: {metadata['screened']}")
    chart_case, a, b, delta, z1 = normalized
    r, s = chart_case.rho1, chart_case.rho2
    horizon = case.tau
    curves = _curves(chart_case, a, b, z1, horizon, settings, True)
    time = np.unique(np.r_[0., np.linspace(0., horizon, samples), np.geomspace(1e-8, horizon, samples)])
    logits = curves(time)[:2]
    charts = [_inverse_chart(lambda t, i=i: curves(t)[i], -1., time, path, 1)
              for i, path in enumerate(logits)]
    if any(chart is None for chart in charts):
        raise ValueError(f"{case.name}: missing decreasing inverse chart")
    low, high = max(chart[0][0] for chart in charts), min(chart[0][-1] for chart in charts)
    if high <= low:
        raise ValueError("no common phase-graph coordinate interval")
    x_top, x_end = map(float, sigmoid(-np.array([low, high])))

    @lru_cache(maxsize=4096)
    def phase(x1):
        # The sigmoid/logit round trip can land a few ulps outside an overlap endpoint.
        key = float(np.clip(-logit(x1), low, high))
        tu, z0 = charts[0][2](key)
        tv, w0 = charts[1][2](key)
        return tu, tv, z0, w0, float(sigmoid_difference(w0, z0))

    def phase_gap(x1):
        return phase(x1)[-1]

    # Start at the common overlap of the independently propagated scan-2 coordinates.
    # Scan from both ends as well as linearly, and refine all resolved sign brackets.
    edge = np.geomspace(1e-7, .06, samples // 4)
    fractions = np.unique(np.r_[0., edge, np.linspace(0., 1., samples), 1-edge, 1.])
    audit_grid = x_top - (x_top - x_end) * fractions
    phase_values = np.array([phase_gap(x) for x in audit_grid])
    scan_u, scan_v = curves(0.)[:2]
    phase_floor = max(1e-12, 4 * float(np.max(np.abs(sigmoid_difference(scan_v, scan_u)))))
    audit = _ranges_and_roots(audit_grid, phase_values, phase_gap, phase_floor)
    # Independent original IVPs carry the scan-2 shooting error into this graph.
    # A sign reversal within that neighborhood can reproduce the common scan itself.
    postscan = [hit for hit in audit["roots"] if min(phase(hit["x1"])[:2]) >= .001]
    if not postscan:
        raise ValueError("no resolved geometric return beyond the first 0.001 on both clocks")
    event = postscan[0]
    x_return = event["x1"]
    tu, tv, zu0, zv0, y = phase(x_return)
    top_u, top_v, top_zu0, top_zv0, _ = phase(x_top)

    @lru_cache(maxsize=4096)
    def fields(x1):
        _, _, u0, v0, y = phase(x1)
        z = np.array([u0, logit(x1)])
        w = np.array([v0, z[1]])
        f_v, jac_v = f_and_jacobian(w)
        logit_u, logit_v = a - r * f(z), b - s * f_v
        base_at_v = a - r*f_v
        p1 = x1*(1-x1)
        fu1, fv1 = p1*logit_u[1], p1*logit_v[1]
        # F2_1(v) - F1_1(u) evaluated as its diffusion and growth differences.
        d1_u = (b[1] - a[1])*p1 + (s-r)*sigmoid_difference(u0, z[1])
        numerator = s*y + d1_u
        g0_v = delta[0] + (1-r/s)*logit_v[0]
        delta_f0 = y*(1 - f_v[0]*(sigmoid(-u0)-sigmoid(v0))) / sigmoid_prime(u0)
        # The exact logit divided difference above uses f0=(physical_x0-x1)/p0.
        ddot_v0 = -s*(jac_v @ logit_v)[0]
        first = (g0_v - r*delta_f0) / (logit_v[0]*fu1)
        second = (v0-u0)*ddot_v0 / (-fv1*logit_v[0]**2)
        return {
            "numerator": float(numerator), "D1_u": float(d1_u), "coupling": float(s*y),
            "velocity_u1": float(fu1), "velocity_v1": float(fv1), "logit_v0": float(logit_v[0]),
            "W_A_u": float(delta[1]*logit_u[0] - delta[0]*logit_u[1]),
            "W_A_v": float(delta[1]*base_at_v[0] - delta[0]*base_at_v[1]),
            "phase_derivative": float(sigmoid_prime(v0)*logit_v[0]/fv1 - sigmoid_prime(u0)*logit_u[0]/fu1),
            "direct": float(numerator/(fu1*fv1)), "ibp_first": float(first), "ibp_second": float(second),
            "ibp_full": float(first+second),
            "numerator_identity_defect": float(numerator-(fv1-fu1)),
            "logit_difference_identity_defect": float(g0_v-r*delta_f0-(logit_v[0]-logit_u[0])),
        }

    # Use physical x1 as the integration variable even though inversion is in logit coordinates.
    integral_keys = ("direct", "ibp_first", "ibp_second")
    integral, error = quad_vec(lambda x: np.array([fields(x)[key] for key in integral_keys]),
                               x_return, x_top, epsabs=2e-11, epsrel=2e-10)
    # Original trajectories can differ at scan 2 by their matching tolerance. The
    # common coordinate interval can therefore have a small initial lag and IBP boundary term.
    top_lag = top_v - top_u
    boundary = (zv0 - zu0)/fields(x_return)["logit_v0"] - (top_zv0 - top_zu0)/fields(x_top)["logit_v0"]
    direct, first, second = map(float, integral)
    loop = x_return + (x_top - x_return) * np.linspace(0., 1., samples + 2)
    y_samples = [phase_gap(x) for x in loop[1:-1]]
    table = [fields(x) for x in loop]
    diagnostics = {
        key: _ranges_and_roots(loop, [row[key] for row in table], lambda x, k=key: fields(x)[k], floor)
        for key, floor in (("numerator", 1e-13), ("D1_u", 1e-13), ("coupling", 1e-13), ("direct", 1e-10),
                           ("ibp_first", 1e-10), ("ibp_second", 1e-10), ("ibp_full", 1e-10))
    }
    scan2_v = a - r*f(curves(0.)[0])
    return {
        "case_name": case.name, "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
        "normalized_case": chart_case._asdict(), "alpha2": b.tolist(), "delta": delta.tolist(),
        "original_scan2_logit_gap": float(np.max(np.abs(curves(0.)[2]))),
        "scan2_W_A": float(delta[1]*scan2_v[0] - delta[0]*scan2_v[1]),
        "return_W_A_u_and_v": [fields(x_return)[key] for key in ("W_A_u", "W_A_v")],
        "phase_derivative_at_scan_and_return": [fields(x)["phase_derivative"] for x in (x_top, x_return)],
        "phase_audit": audit, "phase_audit_points": len(audit_grid),
        "roots_before_search_window": len(audit["roots"]) - len(postscan),
        "common_x1_interval": [x_end, x_top], "first_return": event,
        "return_state": [float(sigmoid((zu0+zv0)/2)), x_return],
        "return_y": y, "time_u": tu, "time_v": tv, "clock_lag": tv-tu, "top_lag": top_lag,
        "interior_phase_gap": _ranges_and_roots(loop[1:-1], y_samples, phase_gap, 1e-12),
        "endpoint_phase_gaps": [phase_gap(x_return), phase_gap(x_top)],
        "x1_velocity_maxima": [max(row[key] for row in table) for key in ("velocity_u1", "velocity_v1")],
        "integral_direct": direct, "corrected_direct": direct+top_lag,
        "direct_clock_defect": direct+top_lag-(tv-tu),
        "integral_ibp_first": first, "integral_ibp_second": second, "ibp_boundary": boundary,
        "corrected_ibp": first+second+boundary+top_lag,
        "ibp_clock_defect": first+second+boundary+top_lag-(tv-tu),
        "quadrature_error_estimate": float(error), "diagnostics": diagnostics,
        "max_numerator_identity_defect": max(abs(row["numerator_identity_defect"]) for row in table),
        "max_logit_difference_identity_defect": max(abs(row["logit_difference_identity_defect"]) for row in table),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--samples", type=int, default=320)
    args = parser.parse_args()
    if args.samples < 48:
        parser.error("use at least 48 audit samples")
    for name in ([args.case] if args.case else CASES):
        for settings in SETTINGS:
            print(json.dumps(diagnose(CASES[name], settings, args.samples), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
