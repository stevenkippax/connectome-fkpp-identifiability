"""Resolve stiff near-homogeneous matching in mean/contrast logits.

The small contrast correction is integrated relative to b/(2*rho). Matching
uses the difference between those two offsets explicitly, even when adding
it to either absolute offset would round. All intervals use anchored mean
drifts, so the third-scan gap uses no subtraction of large mean logits.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_flow import (
    NumericalError, SolverSettings, f, initial_velocity, logit, shoot_alpha, solve_flow, solve_pair_tail,
)
from falsify_k2_two_rho import emit


def _quotients(mean, contrast):
    """Return mean f and the cubic remainder of contrast f minus 2*contrast."""
    t = math.exp(-abs(mean))
    sech = 2*t/(1+t*t)
    sh = math.sinh(contrast)
    chm1 = 2*math.sinh(contrast/2)**2
    den = 1+sech+sech*chm1
    if abs(contrast) < .15:
        square = contrast*contrast
        sh_minus_c = contrast*square*(1/6+square*(1/120+square*(1/5040+square*(1/362880
                                      +square/39916800))))
    else:
        sh_minus_c = sh-contrast
    return 2*math.tanh(mean)*sh*sh/den, 2*(sh_minus_c+sh*chm1*(1-sech)/den)


def _flow(rho, mean_rate, offset, initial_mean, initial_correction, duration, rtol, method):
    contrast_scale = max(1e-90, abs(offset)**3,
                         abs(initial_correction)*math.exp(-2*rho*duration))
    mean_scale = max(1e-90, (abs(offset)+abs(initial_correction))**2)
    evaluations = 0

    def rhs(t, y):
        nonlocal evaluations
        evaluations += 1
        if evaluations > 120_000:
            raise NumericalError("stiff logit solver exceeded its RHS budget")
        mean = initial_mean + mean_rate*t + y[0]
        contrast = offset+y[1]
        f_mean, remainder = _quotients(mean, contrast)
        return [-rho*f_mean, -rho*(2*y[1]+remainder)]

    atol = np.minimum(1e-14, rtol*.015*np.array([mean_scale, contrast_scale]))
    sol = solve_ivp(rhs, (0., duration), [0., initial_correction], method=method, rtol=rtol, atol=atol)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        raise NumericalError(sol.message)
    return sol.y[0, -1], sol.y[1, -1]


def shoot_and_compare(rho1, rho2, A, b, tau, *, start=(.22, .65), rtol=1e-12, method="DOP853"):
    if not .001 <= rho1 < rho2 <= 1000 or not .001 <= tau <= 1000:
        raise ValueError("rates or third-scan offset outside the campaign box")
    z0 = logit(start)
    m0, c0 = (z0[0]+z0[1])/2, (z0[0]-z0[1])/2
    offset = b/(2*rho1)
    dA = dc = 0.
    n1, k1 = _flow(rho1, A, offset, m0, c0-offset, 1., rtol, method)

    def second(da, dx):
        second_rate, second_offset = A+da, offset+dx
        second_contrast = 2*rho2*second_offset
        if max(abs(second_rate)+abs(second_contrast), abs(A)+abs(b)) > 50:
            raise NumericalError("growth box")
        return np.array(_flow(rho2, second_rate, second_offset, m0, c0-second_offset, 1., rtol, method))

    jac = None
    for iteration in range(16):
        values = second(dA, dc)
        n2, k2 = values
        mean_residual, contrast_residual = dA+(n2-n1), dc+(k2-k1)
        if (abs(mean_residual) < max(2e-16, rtol*.1*abs(n1))
                and abs(contrast_residual) < max(1e-95, rtol*.1*abs(k1))):
            break
        if iteration == 5 or (abs(b) > 3 and iteration == 2):
            dmean, dcontrast = 3e-6*(1+abs(A+dA)), 3e-7*(1+abs(offset+dc))
            jac = np.eye(2) + np.column_stack(((second(dA+dmean, dc)-values)/dmean,
                                                (second(dA, dc+dcontrast)-values)/dcontrast))
        if jac is None:
            dA, dc = n1-n2, k1-k2
        else:
            dA, dc = np.array([dA, dc])-np.linalg.solve(jac, [mean_residual, contrast_residual])
    else:
        raise NumericalError("scan 2 offset iteration did not converge")
    a2, offset2 = A+dA, offset+dc
    b2 = 2*rho2*offset2
    m1 = m0+A+n1
    f_mean_at_scan, remainder_at_scan = _quotients(m1, offset+k1)
    stationary_rates = rho1*f(z0)
    post_n1, post_k1 = _flow(rho1, A, offset, m1, k1, tau, rtol, method)
    post_n2, post_k2 = _flow(rho2, a2, offset2, m1, k1-dc, tau, rtol, method)
    return {
        "rho1": rho1, "rho2": rho2, "start": start, "tau": tau, "A": A, "b": b,
        "A2": a2, "b2": b2, "second_mean_rate_offset": dA, "second_contrast_offset": dc,
        "scan2_mean_residual": mean_residual, "scan2_contrast_residual": contrast_residual,
        "scan2_base_logit_velocity": [A-rho1*f_mean_at_scan, -rho1*(2*k1+remainder_at_scan)],
        "scaled_growth_defect": [dA-(rho2-rho1)*A/rho1, 2*rho2*dc],
        "scan3_mean_gap": tau*dA+(post_n2-post_n1),
        "scan3_contrast_gap": dc+(post_k2-post_k1),
        "initial_speed": float(np.linalg.norm(initial_velocity(rho1, np.array([A+b, A-b]), z0))),
        "stationary_A": float(np.mean(stationary_rates)),
        "stationary_b": float((stationary_rates[0]-stationary_rates[1])/2),
    }


def mean_zero(rho1, rho2, b, tau, *, start=(.22, .65), bracket=(-3., 3.), rtol=1e-12, method="DOP853"):
    cache = {}

    def eval_A(A):
        if A not in cache:
            cache[A] = shoot_and_compare(rho1, rho2, A, b, tau, start=start, rtol=rtol, method=method)
        return cache[A]

    def root_function(A):
        return eval_A(A)["scan3_mean_gap"]

    left, right = bracket
    left_value, right_value = root_function(left), root_function(right)
    if not (left_value < 0 < right_value or right_value < 0 < left_value):
        return {"rho1": rho1, "rho2": rho2, "b": b, "tau": tau,
                "mean_bracket": bracket, "mean_bracket_margins": [left_value, right_value],
                "error": "mean gap did not strictly bracket zero"}
    A = brentq(root_function, *bracket, xtol=2e-11)
    root = eval_A(A)
    far_endpoint = max(bracket, key=lambda a: abs(a-A))
    near = min((a for a in cache if abs(a-A) > 1e-7), key=lambda a: abs(a-A), default=far_endpoint)
    mean_slope = (cache[near]["scan3_mean_gap"]-root["scan3_mean_gap"])/(near-A)
    return {**root, "mean_bracket": bracket, "mean_bracket_margins": [left_value, right_value],
            "mean_slope_secant": mean_slope, "evaluations": len(cache), "method": method, "rtol": rtol}


C8_FAMILIES = (
    ("named-stiff", 7., .1, (.22, .65), .01),
    ("skew-low-wall", 2.4, .3, (.08, .36), .12),
    ("reflected-order", 4., .45, (.80, .63), .08),
    ("near-uniform-stiff", 9., .2, (.40, .52), .001),
    ("long-interval", 1.4, .35, (.34, .67), 1.6),
    ("opposite-walls", 2.5, .5, (.12, .88), .35),
    ("both-low", 4.5, .4, (.02, .11), .16),
)
EQUAL_SPEED_FAMILY = ("equal-initial-logit-speeds", .5, .05, (.05, .50), .01)


def c8_scout(family, etas, samples, a_span, *, rtol=1e-12):
    """Look for all sign-bracketed mean roots on either side of stationary b."""
    name, rho, gap, start, tau = family
    rho2 = rho+gap
    stationarity = rho*f(logit(start))
    a_eq, b_eq = float(np.mean(stationarity)), float((stationarity[0]-stationarity[1])/2)
    offsets = np.unique(np.r_[np.linspace(-a_span, a_span, samples), [-.15, -.03, 0., .03, .15]])
    report = {"kind": "C8 family", "name": name, "rho1": rho, "rho2": rho2, "tau": tau,
              "start": start, "A_eq": a_eq, "b_eq": b_eq, "slices": []}
    for eta in sorted({0., *etas, *(-value for value in etas)}):
        b = b_eq+eta
        roots, failures, near_zero = [], [], []
        previous = None
        grid = a_eq+offsets
        for A in grid:
            if abs(A)+abs(b) > 50:
                failures.append({"A": A, "error": "base growth box"})
                previous = None
                continue
            try:
                row = shoot_and_compare(rho, rho2, A, b, tau, start=start, rtol=rtol)
            except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                failures.append({"A": A, "error": str(error)})
                previous = None
                continue
            value = row["scan3_mean_gap"]
            if abs(value) <= 3e-15:
                if eta != 0. or abs(A-a_eq) > 1e-10:
                    near_zero.append({"A": A, "mean_gap": value, "contrast_gap": row["scan3_contrast_gap"]})
                continue
            if previous is not None and value*previous[1] < 0:
                bracket = (previous[0], A)
                if eta == 0. and bracket[0] <= a_eq <= bracket[1]:
                    # At the explicit stationary growth rates the two
                    # trajectories are constant. Record that known root.
                    roots.append({"stationary": True, "A": a_eq, "b": b_eq, "bracket": bracket})
                else:
                    try:
                        root = mean_zero(rho, rho2, b, tau, start=start, bracket=bracket, rtol=rtol)
                    except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                        root = {"error": str(error), "bracket": bracket}
                    if "error" not in root:
                        root["b_offset"] = eta
                        root["C8_product"] = eta*root["scan3_contrast_gap"]
                    roots.append(root)
            previous = A, value
        report["slices"].append({"eta": eta, "b": b, "samples": len(grid), "roots": roots,
                                 "failures": failures, "near_zero_mean_samples": near_zero})
    return report


def c8_replay(root):
    r, s, b, tau = (root[key] for key in ("rho1", "rho2", "b", "tau"))
    start = root["start"]
    tightened = mean_zero(r, s, b, tau, start=start, bracket=root["mean_bracket"], rtol=3e-14)
    if "error" in tightened:
        return tightened
    A = tightened["A"]
    a = np.array([A+b, A-b])
    a2, b2 = tightened["A2"], tightened["b2"]
    guess = [a2+b2, a2-b2]
    z0 = logit(start)
    replays = []
    for method in ("DOP853", "Radau"):
        config = SolverSettings(1e-13, 1e-15, method)
        try:
            first = solve_flow(r, a, z0, 1., config)
            shot = shoot_alpha(s, z0, first.z, guess, config)
            pair = solve_pair_tail(r, a, s, shot.alpha, first.z, tau, config)
            u = solve_flow(r, a, z0, 1.+tau, config).z
            v = solve_flow(s, shot.alpha, z0, 1.+tau, config).z
            reset = pair.logit_difference
            replays.append({"method": method, "alpha2": shot.alpha,
                            "scan2_logit_defect": np.max(np.abs(shot.residual)),
                            "paired_mean": np.mean(reset), "paired_contrast": (reset[0]-reset[1])/2,
                            "unreset_mean": np.mean(v-u), "unreset_contrast": ((v-u)[0]-(v-u)[1])/2})
        except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
            replays.append({"method": method, "error": str(error)})
    return {"tightened_anchored": tightened, "original_coordinate_replays": replays}


def taylor_mean_zero(seed, dps, *, eta=None):
    """Refit both original physical IVPs and the terminal mean simultaneously."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(dps+16):
        number = lambda value: mp.mpf(str(value))
        r, s, tau, b = (number(seed[key]) for key in ("rho1", "rho2", "tau", "b"))
        start = tuple(map(number, seed["start"]))
        if eta is not None:
            difference = start[0]-start[1]
            f0, f1 = difference/(start[0]*(1-start[0])), -difference/(start[1]*(1-start[1]))
            b = r*(f0-f1)/2+number(eta)

        def alpha(A, c):
            return A+c, A-c

        def measurement(params):
            A, A2, b2 = params
            a, a2 = alpha(A, b), alpha(A2, b2)
            u1, v1 = taylor_flow(start, r, a, 1), taylor_flow(start, s, a2, 1)
            u3, v3 = taylor_flow(u1, r, a, tau), taylor_flow(v1, s, a2, tau)
            state = tuple(v-u for u, v in zip(u3, v3))
            logits = tuple(mp.log1p(d/u)-mp.log1p(-d/(1-u)) for u, d in zip(u3, state))
            return mp.matrix([v1[0]-u1[0], v1[1]-u1[1], (logits[0]+logits[1])/2])

        params = mp.matrix([number(seed[key]) for key in ("A", "A2", "b2")])
        goal = mp.power(10, -dps)
        step = mp.mpf("1e-8")
        for iteration in range(10):
            defect = measurement(params)
            if max(map(abs, defect)) < goal:
                break
            if iteration in (0, 5):
                jac = mp.matrix(3, 3)
                for i in range(3):
                    shifted = params.copy()
                    shifted[i] += step
                    column = (measurement(shifted)-defect)/step
                    for j in range(3):
                        jac[j, i] = column[j]
            params -= mp.lu_solve(jac, defect)
        else:
            raise NumericalError("Taylor mean-zero refit did not reach its target residual")
        A, A2, b2 = params
        a, a2 = alpha(A, b), alpha(A2, b2)
        u, v = taylor_flow(start, r, a, 1+tau), taylor_flow(start, s, a2, 1+tau)
        du = tuple(y-x for x, y in zip(u, v))
        dz = tuple(mp.log1p(d/x)-mp.log1p(-d/(1-x)) for x, d in zip(u, du))
        values = {"A": A, "b": b, "A2": A2, "b2": b2,
                  "scan2_state_defect": max(abs(defect[0]), abs(defect[1])),
                  "unreset_scan3_mean_gap": (dz[0]+dz[1])/2,
                  "unreset_scan3_contrast_gap": (dz[0]-dz[1])/2}
        return {"dps": dps, **{key: mp.nstr(value, dps) for key, value in values.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rho", type=float, nargs="+", default=[5., 12., 24.])
    parser.add_argument("--gap", type=float, default=.1)
    parser.add_argument("--tau", type=float, nargs="+", default=[.001, .1])
    parser.add_argument("--b", type=float, nargs="+", default=[-.25, -.03, 0., .03, .25])
    parser.add_argument("--A", type=float, nargs=2, default=[-3., 3.])
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--method", choices=("DOP853", "Radau"), default="DOP853")
    parser.add_argument("--c8", action="store_true", help="scan neighboring stationary-contrast slices")
    parser.add_argument("--eta", type=float, nargs="+", default=[.02, .15, .8])
    parser.add_argument("--A-samples", type=int, default=9)
    parser.add_argument("--A-span", type=float, default=6.)
    parser.add_argument("--verify", type=int, default=3)
    parser.add_argument("--taylor", type=int, metavar="DIGITS", help="refit chosen roots in physical coordinates")
    parser.add_argument("--only", action="append", default=[], help="select C8 family names")
    args = parser.parse_args()
    if not 0 < args.rtol <= 1e-12:
        parser.error("use a positive relative tolerance at most 1e-12")
    if args.taylor is not None and args.taylor < 28:
        parser.error("Taylor replays require at least 28 digits")
    if args.c8:
        if min(args.eta) <= 0 or args.A_samples < 3 or args.A_span <= 0 or args.verify < 0:
            parser.error("C8 requires positive offsets/span, at least three A samples, and nonnegative verify")
        roots = []
        families = (*C8_FAMILIES, EQUAL_SPEED_FAMILY) if EQUAL_SPEED_FAMILY[0] in args.only else C8_FAMILIES
        for family in families:
            if args.only and family[0] not in args.only:
                continue
            report = c8_scout(family, args.eta, args.A_samples, args.A_span, rtol=args.rtol)
            emit(report)
            for level in report["slices"]:
                roots.extend((family[0], root) for root in level["roots"] if "C8_product" in root)
        ranked = sorted(roots, key=lambda item: item[1]["C8_product"], reverse=True)
        for index, (name, root) in enumerate(ranked):
            if index >= args.verify and root["C8_product"] < 0:
                break
            try:
                result = c8_replay(root)
            except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                result = {"error": str(error)}
            if args.taylor is not None:
                try:
                    result["taylor"] = taylor_mean_zero(root, args.taylor, eta=root["b_offset"])
                except (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
                    result["taylor_error"] = str(error)
            emit({"kind": "C8 replay", "name": name, "scout": root, **result})
        return
    for rho in args.rho:
        for tau in args.tau:
            previous = None
            for b in sorted(set(args.b)):
                try:
                    row = mean_zero(rho, rho+args.gap, b, tau, bracket=args.A, rtol=args.rtol, method=args.method)
                    emit(row)
                    if "error" in row:
                        previous = None
                        continue
                    if args.taylor is not None:
                        emit({"kind": "Taylor mean-zero replay", "scout": row, **taylor_mean_zero(row, args.taylor)})
                    if previous is not None and row["scan3_contrast_gap"]*previous["scan3_contrast_gap"] < 0:
                        emit({"kind": "contrast sign bracket", "left": previous, "right": row,
                              "contains_known_stationary_b": previous["b"] <= row["stationary_b"] <= b})
                    previous = row
                except (ArithmeticError, NumericalError, ValueError) as error:
                    emit({"rho1": rho, "tau": tau, "b": b, "error": str(error)})
                    previous = None


if __name__ == "__main__":
    main()
