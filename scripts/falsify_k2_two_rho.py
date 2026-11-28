#!/usr/bin/env python3
"""Reproduce the Track B campaign (NumPy, SciPy, mpmath; Python 3.10+).

search prints differential-evolution finalists; sweep reads them optionally.
roots targets the two components of each proposed vector zero away from degeneracy.
replay evaluates one case from scratch with finer path sampling and a new shot.
Output is newline-delimited JSON; no file is created unless redirected.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_crossings import analyze_crossings, integrate_comparisons, match_velocity_patterns
from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, f, initial_velocity, logit,
    shoot_alpha, sigmoid, sigmoid_difference, sigmoid_prime, solve_constrained,
    solve_flow, solve_pair_tail,
)
from falsify_k2_search import global_search
from falsify_k2_root_hunt import root_hunt
from falsify_k2_symmetric import representative_checks, representative_ode_checks


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def emit(row):
    print(json.dumps(row, default=native, allow_nan=False, separators=(",", ":")), flush=True)


def extra_cases():
    yield AttackCase("triple-forcing", .0025, .0035, (11.2, 6.7), (.8, .575), .34)
    yield AttackCase("triple-forcing-swapped", .0025, .0035, (6.7, 11.2), (.575, .8), .34)
    yield AttackCase("pairing", .24, .27, (-.15, -4.4), (.1, .25), 22.)
    yield AttackCase("parallel-jump", .2, .5, (.75, -.28), (.7, .2), .7)
    yield AttackCase("parallel-reflected", .2, .5, (-.75, .28), (.3, .8), .7)
    yield AttackCase("forcing-contrast", 100., 100.1, (38., -44.), (.22, .65), .001)
    yield AttackCase("boundary-saturation", .1, .101, (49.95, 49.99), (.3, .4), 1000.)
    yield AttackCase("rho-million-ratio-interior-match", .001, 1000., (.002, -.002), (.501, .499), .15)
    yield AttackCase("near-exclusion-uniform", .31, .311, (.6, .6), (.5, .500000012), .001)


def log_abs(values):
    with np.errstate(divide="ignore"):
        return np.log(np.abs(values))


def signed_pairing(log_weights, signs, forcing):
    """A signed log-sum retains pairings after either endpoint rounds to a wall."""
    log_value, sign = logsumexp(log_weights+log_abs(forcing), b=signs*np.sign(forcing), return_sign=True)
    if not np.isfinite(log_value):
        return {"value": None, "sign": 0, "log10_abs": None}
    return {"value": float(sign*np.exp(log_value)) if log_value > -744. else None,
            "sign": int(sign), "log10_abs": float(log_value/math.log(10))}


def log_state_gap(z, dz):
    high = z + np.maximum(dz, 0.)
    low = z + np.minimum(dz, 0.)
    return log_abs(-np.expm1(-np.abs(dz))) - np.logaddexp(0., -high) - np.logaddexp(0., low)


def compact_crossings(report, verbose):
    out = {}
    for field, windows in report["series"].items():
        out[field] = {}
        for window, components in windows.items():
            values = []
            for component in components:
                result = {k: component[k] for k in ("sign_change_count", "roots", "trend")}
                if verbose:
                    result["crossings"] = component["crossings"]
                values.append(result)
            out[field][window] = values
    return out


def interval_work(sample, duration, rho1, rho2, alpha1, alpha2):
    """Integrate the signed work B and squared-field work S over elapsed time.

    sample(times) returns zu, zv and v-u, each shaped (2, len(times)).
    B-S is quadrature of the combined signed integrand before cancellation
    between the integrated B and S values. All three use the sampled paths.
    """
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0.:
        raise ValueError("duration must be positive and finite")
    alpha1 = np.asarray(alpha1, dtype=float)[:, None]
    da = np.asarray(alpha2, dtype=float)[:, None] - alpha1
    dr = rho2-rho1
    if duration <= 1.:
        fractions = np.array([0., *[2.**i for i in range(-12, 0)], .75, 1.])
        knots = np.unique(duration*fractions)
    else:
        # Absolute powers of two resolve short transients independently of the
        # horizon. Mirror those distances to resolve changes near the final time.
        distances = np.ldexp(1., np.arange(-12, math.frexp(duration)[1]))
        distances = distances[distances < duration]
        knots = np.unique(np.r_[0., distances, .75*duration, duration-distances, duration])

    def integrate(order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        half = np.diff(knots)[:, None]/2
        times = (knots[:-1, None] + half + half*nodes).ravel()
        weights = (half*weights).ravel()
        zu, zv, delta = sample(times)
        u_gap, v_gap = sigmoid_difference(zu[0],zu[1]), sigmoid_difference(zv[0],zv[1])
        Lu, Lv = np.stack((u_gap,-u_gap)), np.stack((v_gap,-v_gap))
        Ldelta = delta-delta[::-1]
        dp = (sigmoid(-zu)-sigmoid(zv))*delta
        Du = da*sigmoid_prime(zu)-dr*Lu
        Dv = da*sigmoid_prime(zv)-dr*Lv
        F1v = alpha1*sigmoid_prime(zv)-rho1*Lv
        change_F1 = alpha1*dp-rho1*Ldelta
        change_D = da*dp-dr*Ldelta
        # Reorder the direct difference to avoid subtracting two large work terms.
        direct = np.sum(Du*(Du-change_F1)-change_D*F1v, axis=0)
        squares = np.sum(Du*Du + Dv*Dv, axis=0)
        signed_difference = -np.sum(Du*change_F1 + change_D*F1v + Dv*Dv, axis=0)
        return np.array([direct @ weights, squares @ weights, signed_difference @ weights])

    orders = (12, 24)
    coarse, fine = map(integrate, orders)
    names = ("B", "S", "B_minus_S")
    changes = np.abs(fine-coarse)
    return {**dict(zip(names, map(float, fine))), "interval": [0., duration],
            "quadrature_orders": orders, "quadrature_panels": len(knots)-1,
            "quadrature_change": float(np.max(changes)),
            "quadrature_change_by_quantity": dict(zip(names, map(float, changes)))}


def matched_work(pre, other, rho1, rho2, alpha1, alpha2):
    """Return the historical work diagnostics for the matched first interval."""
    def sample(times):
        zu, zv = pre.at(times), other.at(times)
        return zu, zv, sigmoid_difference(zv, zu)

    work = interval_work(sample, 1., rho1, rho2, alpha1, alpha2)
    changes = work["quadrature_change_by_quantity"]
    return {"direct": work["B"], "sum_of_squares": work["S"],
            "quadrature_change": max(changes["B"], changes["S"]),
            "identity_defect": abs(work["B"]-work["S"])}


def evaluate(case, settings, *, thorough=False, paths=True):
    r, s, tau = case.rho1, case.rho2, case.tau
    a = np.array(case.alpha1, dtype=float)
    start = np.array(case.u0, dtype=float)
    if not (.001 <= r < s <= 1000 and .001 <= tau <= 1000
            and np.all((start >= 1e-5) & (start <= 1-1e-5)) and np.max(np.abs(a)) <= 50):
        raise ValueError("parameters outside search box")
    z0 = logit(start)
    speed = math.hypot(*initial_velocity(r, a, z0))
    separation = abs(start[0]-start[1]) + abs(a[0]-a[1])
    row = {"case": case._asdict(), "speed": speed, "heterogeneity": separation,
           "initial_potential_derivative": -speed**2}
    if min(speed, separation) < 1e-8:
        return {**row, "excluded": True}
    pre = solve_flow(r, a, z0, 1., settings, sensitivities=True, dense_output=paths)
    z1 = pre.z
    h = branch_derivative(pre)
    f_change = pre.f-f(z0)
    row["match_jump_projection"] = -(s-r)*math.hypot(*f_change)**2
    g1 = h-pre.f
    ydot = sigmoid_prime(z1)*g1
    cond = solve_constrained(r, a, z1, h, tau, settings, dense_output=paths)
    z3 = cond.z
    dz3 = cond.sensitivity[:, 0]
    log_p3 = -np.logaddexp(0., -z3)-np.logaddexp(0., z3)
    row.update(alpha_prime=h, C3b=math.hypot(*ydot), I1=signed_pairing(
        log_p3 + log_abs(dz3), np.sign(dz3), h-cond.f), methods=[pre.method, cond.method])

    # Keep single-trajectory results when the bounded finite shot fails.
    pair = other = None
    try:
        shot = shoot_alpha(s, z0, z1, a+(s-r)*h, settings)
        b = shot.alpha
        row.update(alpha2=b, scan2_logit_mismatch=float(np.max(np.abs(shot.residual))),
                   shoot_evaluations=shot.evaluations,
                   C3a=math.hypot(*(sigmoid_prime(z1)*((b-a)-(s-r)*pre.f))))
        pair = solve_pair_tail(r, a, s, b, z1, tau, settings, dense_output=paths)
        shift = pair.logit_difference
        log_delta = log_state_gap(pair.z_base, shift)
        norm_log = .5*logsumexp(2*log_delta)
        scale = max(speed, 1e-6)*min(1., tau)*(s-r)
        log_R3 = (norm_log-math.log(scale))/math.log(10)
        row.update(R3=math.exp(norm_log)/scale if norm_log > -744. else None,
                   log10_R3=float(log_R3) if math.isfinite(log_R3) else None,
                   scan3_logit_delta=shift, scan3_state_delta=pair.utility_difference,
                   I2a=signed_pairing(log_delta, np.sign(shift), b-a-(s-r)*pair.f_other),
                   I2b=signed_pairing(log_delta, np.sign(shift), b-a-(s-r)*pair.f_base))
        row["methods"].append(pair.method)
        if paths:
            other = solve_flow(s, b, z0, 1., settings, dense_output=True)
            row["scan2_independent_logit_mismatch"] = float(np.max(np.abs(other.z-z1)))
        if thorough:
            # Advance the independently shot curve from its own scan 2, without resetting its value.
            independent = solve_flow(s, b, z0, 1+tau, settings)
            independent_base = solve_flow(r, a, z0, 1+tau, settings)
            row["unreset_scan3_logit_delta"] = independent.z-independent_base.z
    except NumericalError as exc:
        row["finite_error"] = str(exc)

    if not paths:
        return row

    @lru_cache(maxsize=None)
    def sample(t):
        if t <= 1:
            z = pre.at(t)
            variational = pre.sensitivity_at(t)
            dy = variational[:, 0]+variational[:, 1:] @ h
        else:
            z = cond.at(t-1)
            dy = cond.sensitivity_at(t-1)[:, 0]
        u = sigmoid(z)
        fu = pre.f_at(t) if t <= 1 else cond.f_at(t-1)
        fields = {"u": u, "forcing": h-fu, "sensitivity": sigmoid_prime(z)*dy}
        if other is not None:
            if t <= 1:
                zv = other.at(t)
                delta = sigmoid_difference(zv, z)
            else:
                z = pair.base_at(t-1)
                shift = pair.logit_difference_at(t-1)
                zv = z+shift
                delta = pair.difference_at(t-1)
            fields.update(v=sigmoid(zv), delta=delta, logit_velocity_u=a-r*f(z),
                          logit_velocity_v=b-s*f(zv))
        return fields

    # Supplement equally spaced samples with short-time points on both sides of scan 2.
    # Crossings are sign-bracketed. A sampled zero alone never establishes a root.
    elapsed = np.geomspace(1e-6, max(1., tau), 38 if thorough else 20)
    grid = [float(t) for t in elapsed] + [1+float(t) for t in elapsed]
    report = analyze_crossings(sample, 1+tau, samples=96 if thorough else 26,
                               refine=2 if thorough else 1, extra_times=grid)
    row["paths"] = compact_crossings(report, thorough)
    row["joint_at_roots"] = {key: data["post"]["values_at_roots"] for key, data in report["joint"].items()}
    if other is not None:
        row["matched_work"] = matched_work(pre, other, r, s, a, b)
        quad = integrate_comparisons(sample, atol=1e-12 if thorough else 1e-10,
                                     rtol=1e-8 if thorough else 1e-6)
        row["spread"] = quad["spread_difference"]
        row["areas"] = quad["coordinate_areas"]
        vp = match_velocity_patterns(sample)
        row["logit_velocity_jumps"] = [endpoint["delta"] for endpoint in vp["endpoints"]]
        row["logit_velocity_signs"] = vp["comparisons"][0]["sign_pattern"]
        jumps = np.asarray(row["logit_velocity_jumps"])
        row["observed_jump_projection"] = float((jumps[1]-jumps[0]) @ f_change)
    return row


def forcing_horizon(case, settings):
    """Give every tested forcing the entire [0,1001] window, including short-scan cases."""
    z0 = logit(case.u0)
    speed = math.hypot(*initial_velocity(case.rho1, case.alpha1, z0))
    gap = abs(case.u0[0]-case.u0[1])+abs(case.alpha1[0]-case.alpha1[1])
    if min(speed, gap) < 1e-8:
        return {"case": case._asdict(), "excluded": True}
    base = solve_flow(case.rho1, case.alpha1, z0, 1., settings, sensitivities=True, dense_output=True)
    h = branch_derivative(base)
    end = solve_flow(case.rho1, case.alpha1, base.z, 1000., settings, dense_output=True)
    def query(t):
        return {"forcing": h-(base.f_at(t) if t <= 1. else end.f_at(t-1.))}

    times = np.geomspace(1e-7, 1000., 128)
    grid = np.concatenate((times, 1+times, np.linspace(0,1,129)))
    report = analyze_crossings(query, 1001., samples=80, extra_times=grid)
    return {"case": case._replace(tau=1000.)._asdict(), "methods": [base.method, end.method],
            "paths":compact_crossings(report, False),
            "brackets": {f: [part["crossings"] for part in report["series"][f]["full"]]
                         for f in ("forcing", "forcing_gap")}}


def finalists(path):
    """Replay each restart winner and the best raw/angle minimum from each source."""
    if not path:
        return
    batches = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    chosen = []
    for batch in batches:
        value = batch["best"].get(batch["target"])
        if value:
            chosen.append((batch["target"]+f"-start{batch['start']}", value[1]))
    for key in ("I1", "I2a", "I2b", "angle1", "angle2a", "angle2b", "R3", "C3a", "C3b"):
        pool = [batch["best"][key] for batch in batches if key in batch["best"]]
        if pool:
            chosen.append(("best-"+key, min(pool, key=lambda item: item[0])[1]))
    seen = set()
    for label, params in chosen:
        identity = (params["rho1"], params["rho2"], *params["alpha1"], *params["u0"], params["tau"])
        if identity not in seen:
            seen.add(identity)
            yield AttackCase(**dict(params, name="opt-"+label))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("search", "roots", "sweep", "horizons", "replay", "symmetric"))
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--random-count", type=int, default=60)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--population", type=int, default=3)
    parser.add_argument("--finalists", help="JSONL output of search")
    parser.add_argument("--only", action="append", default=[], help="exact case name, repeatable")
    parser.add_argument("--case", action="append", default=[], help="one JSON AttackCase, repeatable")
    parser.add_argument("--method", choices=("auto","DOP853","Radau"), default="auto")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--atol", type=float, default=1e-14)
    parser.add_argument("--no-paths", action="store_true")
    args = parser.parse_args()
    if args.mode == "search":
        global_search(args.seed, args.generations, args.population, emit)
        return
    if args.mode == "roots":
        root_hunt(args.seed, emit=emit)
        return
    if args.mode == "symmetric":
        emit({"closed_form": representative_checks(), "scaled_ivp": representative_ode_checks()})
        return
    if not (0 < args.rtol <= 1e-12 and 0 < args.atol <= 1e-14):
        parser.error("use rtol <= 1e-12 and atol <= 1e-14")
    settings = SolverSettings(args.rtol, args.atol, args.method)
    if args.case:
        cases = [AttackCase(**json.loads(raw)) for raw in args.case]
    else:
        cases = [*iter_cases(args.seed, args.random_count), *extra_cases(), *finalists(args.finalists)]
    if args.only:
        unknown = set(args.only)-{case.name for case in cases}
        if unknown:
            parser.error("unknown cases: "+", ".join(sorted(unknown)))
        cases = [case for case in cases if case.name in args.only]
    for case in cases:
        try:
            if args.mode == "horizons":
                row = forcing_horizon(case, settings)
            else:
                row = evaluate(case, settings, thorough=args.mode == "replay", paths=not args.no_paths)
        except NumericalError as exc:
            row = {"case": case._asdict(), "error": str(exc)}
        emit(row)


if __name__ == "__main__":
    main()
