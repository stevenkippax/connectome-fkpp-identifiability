"""Replay the T23 synchronous split on finite and transverse K2 reference loops."""

import argparse
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import fields
from falsify_k2_clock_work import _inverse_chart
from falsify_k2_flow import NumericalError, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow
from falsify_k2_lag_sign import SETTINGS, _first_return, _original_paths
from falsify_k2_level_continuation import _measure, _sign_brackets
from falsify_k2_two_rho import emit
from falsify_k2_work_sensitivity import _trajectory


FINITE = AttackCase("T23-finite", .012, .013, (-1.95, 1.95), (.86, .99684), 10.)
TRANSVERSE = FINITE._replace(name="T23-transverse", rho1=.0126, rho2=.0126)


def _grid(end, samples):
    return np.unique(np.r_[np.geomspace(1e-5, end, samples), np.linspace(1e-5, end, samples)])


def _roots(function, grid, floor):
    values = np.asarray([function(t) for t in grid])
    return [{"root": brentq(function, left, right, xtol=8e-16), "bracket": [left, right],
             "values": [function(left), function(right)]}
            for left, right in _sign_brackets(grid, values, floor)]


def _arrive(chart, q):
    knots, _, inverse = chart
    # Endpoints can round just outside the chart in the sigmoid/logit round trip.
    target = float(-logit(q))
    if not knots[0]-2e-12 <= target <= knots[-1]+2e-12:
        raise NumericalError("shared coordinate lies outside the inverse chart")
    return inverse(float(np.clip(target, knots[0], knots[-1])))


def _work_scan(function, grid, floor, end):
    roots = _roots(function, grid, floor)
    for event in roots:
        event["before_closure"] = event["root"] < end
    values = np.asarray([function(t) for t in grid])
    return {"roots": roots, "sampled_sign_range": [float(np.min(values)), float(np.max(values))],
            "elapsed_window": [grid[0], grid[-1]], "sign_floor": floor}


def _ordered_sync(gap, end, samples, floor):
    grid = _grid(end, samples)
    roots = [_roots(lambda t: gap(t)[node], grid, floor) for node in range(2)]
    if not roots[1] or not roots[1][0]["values"][0] < 0 < roots[1][0]["values"][1]:
        raise NumericalError("no bracketed first upward node-1 synchronous return before closure")
    time = roots[1][0]["root"]
    if gap(time)[0] <= floor or np.any(gap(float(grid[0])) * [1, -1] <= floor):
        raise NumericalError("unresolved initial departure or positive synchronous node-0 gap")
    if any(event["root"] <= time for event in roots[0]):
        raise NumericalError("node-0 synchronous crossing precedes the node-1 return")
    return {**roots[1][0], "all_coordinate_roots_before_both_closures": roots,
            "initial_gap_sample": gap(float(grid[0]))}


def _split(point, lower, sync, upper, capture, samples, full_lag):
    if not lower < sync < upper or capture <= 0:
        raise NumericalError("synchronous coordinate or capture is outside the positive loop")
    grid = np.unique(np.r_[np.linspace(lower, sync, samples), np.linspace(sync, upper, samples)])
    numerator = lambda q: point(q)[0]
    density = lambda q: point(q)[1]
    clock = lambda q: point(q)[2]
    n_values = np.array([numerator(q) for q in grid])
    roots = _roots(numerator, grid, np.max(abs(n_values))*1e-10)

    def integral(function, lo, hi):
        value, error = quad(function, lo, hi, epsabs=3e-12, epsrel=3e-11, limit=180)
        return {"value": value, "quad_error": error}

    def pieces(lo, hi):
        knots = [lo, *(event["root"] for event in roots if lo < event["root"] < hi), hi]
        signed = [{"q_interval": [left, right], **integral(density, left, right)}
                  for left, right in zip(knots, knots[1:])]
        return {"pieces": signed, "positive": sum(max(0., part["value"]) for part in signed),
                "negative": sum(min(0., part["value"]) for part in signed)}

    above = pieces(sync, upper)
    below = pieces(lower, sync)
    independent_upper = integral(density, sync, upper)
    physical_lower = integral(clock, lower, sync)
    physical_full = integral(clock, lower, upper)
    total = capture + below["positive"] + below["negative"]
    return {"q_return": lower, "q_sync": sync, "q_scan2": upper, "capture": capture,
            "independent_upper_N": independent_upper, "upper_minus_capture": independent_upper["value"]-capture,
            "upper_N": above, "lower_N": below, "N_roots": roots, "N_at_sync": numerator(sync),
            "minimum_sampled_N_below_sync": np.min(n_values[grid <= sync]),
            "samples_below_sync": np.count_nonzero(grid <= sync),
            "reduced_physical_clock": physical_lower, "full_physical_clock": physical_full,
            "full_from_capture_and_lower_N": total, "direct_lag": full_lag,
            "split_lag_defect": total-full_lag, "reduced_clock_defect": physical_lower["value"]-full_lag}


def finite(case, settings, samples):
    callbacks, meta = _original_paths(case, settings, False)
    if not callbacks:
        raise NumericalError("the original fitted pair lost decreasing departure")
    u, v = callbacks[:2]
    result = _first_return(callbacks, meta, case.tau, samples)
    loop = result.get("first_return")
    if not loop or not loop.get("target"):
        raise NumericalError("no verified first positive-gap return on the finite pair")
    grid = np.r_[0., _grid(case.tau, samples)]
    charts = [_inverse_chart(path, -1., grid, path(grid), 1) for path in (u, v)]
    if any(chart is None for chart in charts):
        raise NumericalError("lost a decreasing inverse clock")
    lower = (loop["state_u"][1]+loop["state_v"][1])/2
    upper = float(sigmoid(-max(chart[0][0] for chart in charts)))
    a, b, delta = (np.asarray(meta[key]) for key in ("normalized_alpha1", "normalized_alpha2", "delta"))
    r, s = case.rho1, case.rho2
    lags = lambda t: v(t)-u(t)
    sync = _ordered_sync(lags, min(loop["t_u"], loop["t_v"]), samples, 1e-10)
    t_sync = sync["root"]
    q_sync = float(sigmoid(u(t_sync)[1]))
    logit_gap = lags(t_sync)
    capture = (1-r/s)/delta[0]*logit_gap[0]
    sync.update(logit_gap=logit_gap, physical_gap=sigmoid_difference(v(t_sync), u(t_sync)))

    def phase(q):
        tu, zu = _arrive(charts[0], q)
        tv, zv = _arrive(charts[1], q)
        return tu, tv, zu, zv, float(sigmoid_difference(zv, zu))

    @lru_cache(maxsize=8192)
    def point(q):
        field = fields(q, phase, a, b, delta, r, s)
        d1_at_v = (b[1]-a[1])*q*(1-q)-(s-r)*(q-field["v0"])
        physical = (d1_at_v+r*field["y"])/np.prod(field["physical_node1_velocities"])
        return field["t17_N"], field["t17_density"], physical

    def work(t):
        zu, zv = u(t), v(t)
        return _measure(case._replace(alpha1=a), b, zu, zv, sigmoid_difference(zv, zu))["Q"]

    return {"case": case._asdict(), "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "alpha2": meta["alpha2"], "delta": delta, "node_order": meta["node_order"],
            "reflected": meta["reflected"], "scan2_defect": meta["scan2_logit_defect"],
            "synchronization": sync, "loop": loop,
            "work_Q": _work_scan(work, grid[1:], 1e-15, min(loop["t_u"], loop["t_v"])),
            **_split(point, lower, q_sync, upper, capture, samples, loop["clock_lag"])}


def transverse(case, settings, samples):
    r = case.rho1
    a = np.asarray(case.alpha1)
    measure, meta = _trajectory(case, case.tau, settings, unreset=True)
    orbit = solve_flow(r, a, logit(case.u0), 1+case.tau, settings, dense_output=True)
    delta_raw = np.asarray(meta["alpha_prime"])-a/r
    sign = float(np.sign(delta_raw[0]))
    order = np.argsort(-sign*delta_raw)
    delta = sign*delta_raw[order]
    if not delta[0] > delta[1] > 0:
        raise NumericalError("transverse path is outside strict ordered Regime A")

    def path(t):
        return sign*orbit.at(1+t)[order]

    @lru_cache(maxsize=8192)
    def at(t):
        data = measure(t)
        y, force, k = [sign*data[key][order] for key in ("y", "F", "K")]
        z = path(t)
        x, p = sigmoid(z), sigmoid_prime(z)
        if force[1] >= -1e-9:
            raise NumericalError("transverse shared-coordinate speed vanished")
        speed = force/p
        gap = y[0]-force[0]/force[1]*y[1]
        jac00 = (p[1]+(x[0]-x[1])**2)/p[0]
        numerator = k[0]/p[0]*(delta[1]+r*gap/p[1])+speed[1]*jac00*gap/p[0]
        density = numerator/(delta[0]*p[1]*speed[1]**2)
        physical = (k[1]+r*gap)/force[1]**2
        return y, force, gap, (numerator, density, physical)

    grid = _grid(case.tau, samples)
    decreasing = np.max(sign*measure(grid)["F"][order], axis=0) < -1e-9
    stops = np.flatnonzero(~decreasing)
    phase_grid = grid[:stops[0]] if len(stops) else grid
    preliminary = _roots(lambda t: at(t)[2], phase_grid, 1e-8)
    if not preliminary or not preliminary[0]["values"][0] > 0 > preliminary[0]["values"][1]:
        raise NumericalError("no bracketed first positive-gap return on the transverse path")
    loop = preliminary[0]
    t_end = loop["root"]
    y_end, f_end = at(t_end)[:2]
    lag = -float(f_end@y_end/(f_end@f_end))
    sync = _ordered_sync(lambda t: at(t)[0], t_end, samples, 1e-9)
    t_sync = sync["root"]
    q_sync = float(sigmoid(path(t_sync)[1]))
    y = at(t_sync)[0]
    scaled_logit_gap = y/sigmoid_prime(path(t_sync))
    capture = scaled_logit_gap[0]/(r*delta[0])
    sync.update(physical_sensitivity=y, logit_sensitivity=scaled_logit_gap)
    chart_t = np.r_[0., _grid(t_end, samples)]
    chart = _inverse_chart(path, -1., chart_t, path(chart_t), 1)
    if chart is None:
        raise NumericalError("lost the transverse decreasing inverse clock")

    def point(q):
        return at(_arrive(chart, q)[0])[3]

    work = _work_scan(lambda t: float(measure(t)["P"]), grid, 1e-12, t_end)
    lower, upper = (float(sigmoid(path(t)[1])) for t in (t_end, 0.))
    return {"case": case._asdict(), "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "alpha_prime": meta["alpha_prime"], "delta_hat": delta, "node_order": order, "reflected": sign < 0,
            "scan2_defect": meta["scan2_logit_sensitivity_defect"], "synchronization": sync, "loop": loop,
            "work_P": work, **_split(point, lower, q_sync, upper, capture, samples, lag)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--case", choices=("both", "finite", "transverse"), default="both")
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("use at least 100 samples")
    for name, replay, case in (("finite", finite, FINITE), ("transverse", transverse, TRANSVERSE)):
        if args.case in ("both", name):
            for settings in SETTINGS:
                emit({"kind": name, **replay(case, settings, args.samples)})


if __name__ == "__main__":
    main()
