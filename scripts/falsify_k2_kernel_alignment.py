"""Track and test null alignment at zeros of the actual matched finite kernel.

A scan-2 fit is shared by all elapsed times. Dense integration of the
unnormalized response and the primitive of the velocity propagator supplies
the finite kernel at each tau without repeating either trajectory.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize, minimize_scalar

from falsify_k2_finite_kernel import FINITE_TURN, response, velocity_window
from falsify_k2_flow import (
    NumericalError, SolverSettings, f_and_jacobian, logit, sigmoid, sigmoid_difference,
    sigmoid_prime, solve_flow,
)
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit

SCOUT = SolverSettings(1e-12, 1e-14, "DOP853")
REPLAY = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
EYE = np.eye(2)
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


def _sign_class(v):
    if v[0] > 0 and v[1] > 0:
        return "positive"
    if v[0] < 0 and v[1] < 0:
        return "negative"
    if v[0]*v[1] < 0:
        return "mixed"
    return "axis"


def _angle_metrics(matrix, delta):
    _, sigma, vh = np.linalg.svd(matrix)
    n = vh[-1]
    if n @ delta < 0:
        n = -n
    norm_delta = np.linalg.norm(delta)
    cross = delta[0]*n[1]-delta[1]*n[0]
    return {"null": n, "singular_values": sigma,
            "null_sign": _sign_class(n),
            "null_component_margin": float(min(abs(n))),
            "angle_degrees": float(np.degrees(np.arctan2(cross, n@delta))),
            "angle_sine": float(abs(cross)/norm_delta) if norm_delta else None}


@dataclass(frozen=True)
class Chart:
    case: object
    horizon: float
    alpha2: np.ndarray
    delta: np.ndarray
    early: np.ndarray
    speed: float
    heterogeneity: float
    scan2_defect: float
    post_u: object
    post_v: object
    integrals: object

    @property
    def kappa(self):
        return self.case.rho1/self.case.rho2

    def finite(self, tau):
        at = self.integrals(tau)
        response = at[:4].reshape(2, 2)/tau
        primitive = at[8:].reshape(2, 2)
        early_primitive = self.integrals(self.kappa*tau)[8:].reshape(2, 2)
        average = (primitive-early_primitive)/((1-self.kappa)*tau)
        return response-average@self.early

    def determinant(self, tau):
        return float(np.linalg.det(self.finite(tau)))

    def diagnostic(self, tau, *, root_bracket=None):
        matrix = self.finite(tau)
        vol = float(np.linalg.det(matrix))
        scale = float(np.linalg.norm(matrix)**2)
        z, zv = self.post_u.at(tau), self.post_v.at(tau)
        gap = zv-z
        wall = float(np.min(sigmoid(-np.abs(np.r_[z, zv]))))
        measures = _angle_metrics(matrix, self.delta)
        record = {"tau": float(tau), "finite_det": vol, "normalized_det": vol/max(scale, 1e-300),
                  "finite": matrix, "logit_gap": gap, "logit_gap_norm": float(np.linalg.norm(gap)),
                  "state_gap": sigmoid_difference(zv, z), "wall_distance": wall,
                  "finite_identity_defect": float(np.max(abs(gap-tau*matrix@self.delta))),
                  **measures}
        if root_bracket is not None:
            eps = min(1e-4, tau/10, (self.horizon-tau)/2)
            slope = (self.determinant(tau+eps)-self.determinant(tau-eps))/(2*eps)
            sigma = record["singular_values"]
            record.update(bracket=root_bracket, det_slope=slope, branch="up" if slope > 0 else "down",
                          resolved=bool(abs(slope) > 2e-9 and sigma[0] > 1e-7 and sigma[1] < 1e-7*sigma[0]
                                        and wall > 1e-8 and np.linalg.norm(self.delta) > 1e-7
                                        and record["finite_identity_defect"] < 3e-8*max(1., np.linalg.norm(gap))))
        return record


def prepare(case, horizon, settings=SCOUT, order=8):
    r, s, k = case.rho1, case.rho2, case.rho1/case.rho2
    pre_u, shot, speed, heterogeneity = shoot(case, settings, True)
    z0 = logit(case.u0)
    pre_v = solve_flow(s, shot.alpha, z0, 1., settings, dense_output=True)
    post_u = solve_flow(r, case.alpha1, pre_u.z, horizon, settings, dense_output=True)
    post_v = solve_flow(s, shot.alpha, pre_u.z, horizon, settings, dense_output=True)
    nodes, weights = leggauss(order)
    nodes, weights = (nodes+1)/2, weights/2
    M1 = response(pre_u, pre_v, k, 1., r, nodes, weights, settings)

    class EarlyWindow:
        @staticmethod
        def at(t):
            return pre_v.at(k+t)

    P, U = velocity_window(EarlyWindow, 0., 1-k, s, settings)
    if np.linalg.cond(U) > 1e9:
        raise NumericalError("early averaging matrix is ill-conditioned")
    early = P @ np.linalg.solve(U, M1)
    delta = k*shot.alpha-np.asarray(case.alpha1)
    rules = {1: (nodes, weights)}
    calls = 0

    def rhs(t, state):
        nonlocal calls
        calls += 1
        if calls > settings.max_rhs_evaluations:
            raise NumericalError("post-kernel integration exceeded its RHS budget")
        z, w = post_u.at(t), post_v.at(k*t)
        dz = w-z
        pieces = max(1, int(np.ceil(np.max(abs(dz))/2)))
        if pieces not in rules:
            rules[pieces] = ((np.arange(pieces)[:, None]+nodes).ravel()/pieces,
                             np.tile(weights, pieces)/pieces)
        theta, weight = rules[pieces]
        cols = z[:, None]+dz[:, None]*theta
        p = sigmoid_prime(cols)
        if np.min(p) < 1e-60:
            raise NumericalError("logit secant outside the stable chart")
        gap = sigmoid_difference(cols[0], cols[1])
        p01, p10 = weight @ (p[1]/p[0]), weight @ (p[0]/p[1])
        secant = np.array([[p01+weight @ (gap*gap/p[0]), -p01],
                            [-p10, p10+weight @ (gap*gap/p[1])]])
        R = state[:4].reshape(2, 2)
        Q = state[4:8].reshape(2, 2)
        jac = f_and_jacobian(post_v.at(t))[1]
        return np.r_[(EYE-r*secant@R).ravel(), (-s*jac@Q).ravel(), Q.ravel()]

    sol = solve_ivp(rhs, (0., horizon), np.r_[np.zeros(4), EYE.ravel(), np.zeros(4)],
                    rtol=settings.rtol, atol=settings.atol, method=settings.method, dense_output=True)
    if not sol.success:
        raise NumericalError(sol.message)
    scan2_defect = float(np.max(abs(pre_u.z-pre_v.z)))
    return Chart(case, horizon, shot.alpha, delta, early, float(speed), float(heterogeneity),
                 scan2_defect, post_u, post_v, sol.sol)


def sample_chart(chart, samples):
    grid = np.unique(np.r_[np.geomspace(.06, 1.8, samples//3),
                          np.linspace(1.8, chart.horizon, samples)])
    det = np.array([chart.determinant(t) for t in grid])
    extrema = []
    for i in range(1, len(grid)-1):
        direction = np.sign(det[i-1]-det[i])
        if direction and direction*(det[i+1]-det[i]) > 0:
            t = minimize_scalar(lambda t: direction*chart.determinant(t), method="bounded",
                                bounds=(grid[i-1], grid[i+1]), options={"xatol": 2e-7}).x
            extrema.append(t)
    if extrema:
        grid = np.unique(np.r_[grid, extrema])
        det = np.array([chart.determinant(t) for t in grid])
    pairs = [(a, b) for a, b, fa, fb in zip(grid, grid[1:], det, det[1:])
             if fa*fb < 0]
    roots = []
    for bound in pairs:
        t = brentq(chart.determinant, *bound, xtol=3e-11)
        roots.append(chart.diagnostic(t, root_bracket=bound))
    scale = float(np.linalg.norm(chart.delta))
    row = {"case": chart.case._asdict(), "alpha2": chart.alpha2, "delta": chart.delta,
           "delta_sign": _sign_class(chart.delta),
           "delta_component_margin": float(min(abs(chart.delta))/scale) if scale else 0.,
           "scan2_logit_defect": chart.scan2_defect, "initial_speed": chart.speed,
           "heterogeneity": chart.heterogeneity, "roots": roots}
    i = int(np.argmin(det))
    row["minimum_det"] = chart.diagnostic(grid[i])
    return row


def _attempt(alpha, case, horizon, order, samples, settings=SCOUT):
    sample = case._replace(alpha1=tuple(map(float, alpha)))
    try:
        return {**sample_chart(prepare(sample, horizon, settings, order), samples),
                "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                "quadrature_order": order}
    except FAILURES as error:
        return {"case": sample._asdict(), "error": str(error)}


def _best_root(row, direction):
    return min((hit for hit in row.get("roots", ()) if hit["resolved"] and hit["branch"] == direction),
               key=lambda r: r["angle_sine"], default=None)


def _replay(case, whole, event, horizon, order, samples):
    rows = []
    a = tuple(whole["case"]["alpha1"])
    for settings in REPLAY:
        try:
            chart = prepare(case._replace(alpha1=a), horizon, settings, order)
            entry = sample_chart(chart, samples)
            if "branch" in event:
                hit = min((root for root in entry["roots"] if root["branch"] == event["branch"]),
                          key=lambda root: abs(root["tau"]-event["tau"]), default=None)
            else:
                hit = chart.diagnostic(event["tau"])
            entry["selected"] = hit
            if hit is not None:
                z0, tau = logit(case.u0), hit["tau"]
                t = 1+tau
                u = solve_flow(case.rho1, a, z0, t, settings).z
                v = solve_flow(case.rho2, entry["alpha2"], z0, t, settings).z
                entry["unreset_logit_gap"] = v-u
        except FAILURES as error:
            entry = {"error": str(error)}
        entry.update(method=settings.method, rtol=settings.rtol, atol=settings.atol, quadrature_order=order)
        rows.append(entry)
    return rows


def run(*, case=FINITE_TURN, horizon=14., samples=70, order=8, optimize_calls=38, emit_row=emit):
    if horizon <= 10. or samples < 24 or order < 4 or optimize_calls < 0:
        raise ValueError("choose horizon >10, enough time/quadrature points, and nonnegative optimization budget")
    cache = {}

    def evaluate(alpha):
        key = tuple(map(float, alpha))
        if key not in cache:
            cache[key] = _attempt(key, case, horizon, order, samples)
        return cache[key]

    base = tuple(case.alpha1)
    axis0 = (-2.6, -2.1, -1.7, -1.4, -1.08, -.83, -.58, -.24, .1, .45, .8)
    axis1 = (-.9, -.4, .1, .55, .95, 1.25, 1.55, 1.8, 2.1, 2.45, 2.8, 3.25)
    grid0 = (-2.6, -1.7, -1.08, -.58, -.24, .1, .8, 1.55)
    grid1 = (-1.6, -.8, 0., .65, 1.25, 1.55, 2.1, 2.8, 3.4)
    for label, pairs in (
        ("seed", [base]), ("alpha0", [(a, base[1]) for a in axis0]),
        ("alpha1", [(base[0], b) for b in axis1]),
        ("grid", [(a, b) for a in grid0 for b in grid1]),
    ):
        for pair in pairs:
            emit_row({"kind": "chart", "slice": label, **evaluate(pair)})
    for direction in ("down", "up"):
        choices = [(row, hit) for row in cache.values()
                   if (hit := _best_root(row, direction)) is not None]
        if not choices:
            continue
        first, start = min(choices, key=lambda t: t[1]["angle_sine"])

        def objective(alpha):
            row = evaluate(alpha)
            roots = [hit for hit in row.get("roots", ()) if hit["resolved"] and hit["branch"] == direction]
            hit = min(roots, key=lambda point: abs(point["tau"]-start["tau"]), default=None)
            if hit is None:
                return 1.3
            return hit["angle_sine"]

        if optimize_calls:
            seed = np.asarray(first["case"]["alpha1"])
            result = minimize(objective, seed, method="Nelder-Mead", bounds=((-3.4, 2.0), (-2., 4.2)),
                              options={"maxfev": optimize_calls, "xatol": 1e-3, "fatol": 1e-6})
            emit_row({"kind": "optimization", "branch": direction, "initial": first["case"],
                      "initial_angle_sine": start["angle_sine"], "evaluations": int(result.nfev),
                      "solution": evaluate(result.x), "objective": float(result.fun)})
        choices = [(row, hit) for row in cache.values()
                   if (hit := _best_root(row, direction)) is not None]
        best, root = min(choices, key=lambda t: t[1]["angle_sine"])
        emit_row({"kind": "alignment replay", "branch": direction, "scout": best, "selected": root,
                  "replays": _replay(case, best, root, horizon, max(16, order), samples)})

    valid = [row for row in cache.values() if "error" not in row]
    same = [row for row in valid if row["delta_sign"] != "mixed" and row["delta_component_margin"] > 1e-5]
    sign_counts = {sign: sum(row["delta_sign"] == sign for row in valid)
                   for sign in ("positive", "negative", "mixed", "axis")}
    same_negative = [row for row in same if row["minimum_det"]["finite_det"] < -1e-10]
    roots = [hit for row in valid for hit in row["roots"] if hit["resolved"]]
    emit_row({"kind": "summary", "studies": len(cache), "accepted": len(valid), "delta_classes": sign_counts,
              "scout_rtol": SCOUT.rtol, "scout_atol": SCOUT.atol,
              "same_sign_negative": len(same_negative),
              "resolved_roots": len(roots), "mixed_null_roots": sum(hit["null_sign"] == "mixed" for hit in roots),
              "min_same_sign_det": min((row["minimum_det"]["finite_det"] for row in same), default=None)})
    if same_negative:
        row = min(same_negative, key=lambda item: item["minimum_det"]["finite_det"])
        best = row["minimum_det"]
        emit_row({"kind": "same-sign negative replay", "scout": row, "selected": best,
                  "replays": _replay(case, row, best, horizon, max(16, order), samples)})


def extend(*, case=FINITE_TURN, horizon=8., order=8, samples=70, optimize_calls=38):
    """Continue the two initial angle minima past the first alpha0 ceiling."""
    cache = {}

    def evaluate(coordinates):
        a, offset = map(float, coordinates)
        rates = (a, 1.55*a-.3+offset)
        if rates not in cache:
            cache[rates] = _attempt(rates, case, horizon, order, samples)
        return cache[rates]

    for a in (2., 2.25, 2.5, 2.75, 3., 3.5, 4.25, 5.5, 7., 9.):
        for offset in (-.70, -.35, -.12, 0., .16, .38, .72):
            emit({"kind": "extension chart", **evaluate((a, offset))})
    for direction in ("down", "up"):
        def candidates():
            return [(row, hit) for row in cache.values() if (hit := _best_root(row, direction)) is not None]

        options = candidates()
        if not options:
            continue
        first, start = min(options, key=lambda item: item[1]["angle_sine"])
        a, b = first["case"]["alpha1"]
        seed = np.array([a, b-1.55*a+.3])
        if optimize_calls:
            def objective(coordinates):
                hit = _best_root(evaluate(coordinates), direction)
                return hit["angle_sine"] if hit is not None else 1.3

            simplex = np.array([seed, seed+[.06, 0.], seed+[0., .04]])
            result = minimize(objective, seed, method="Nelder-Mead", bounds=((2., 9.), (-1.2, 1.15)),
                              options={"maxfev": optimize_calls, "xatol": 6e-4, "fatol": 1e-7,
                                       "initial_simplex": simplex})
            emit({"kind": "extension optimization", "branch": direction, "evaluations": int(result.nfev),
                  "initial_angle_sine": start["angle_sine"], "solution": evaluate(result.x)})
        best, root = min(candidates(), key=lambda t: t[1]["angle_sine"])
        emit({"kind": "extension replay", "branch": direction, "scout": best, "selected": root,
              "replays": _replay(case, best, root, horizon, max(16, order), samples)})
    valid = [row for row in cache.values() if "error" not in row]
    roots = [hit for row in valid for hit in row["roots"] if hit["resolved"]]
    emit({"kind": "extension summary", "studies": len(cache), "accepted": len(valid),
          "resolved_roots": len(roots), "mixed_null_roots": sum(hit["null_sign"] == "mixed" for hit in roots),
          "largest_alpha0_with_root": max((row["case"]["alpha1"][0] for row in valid
                                          if any(hit["resolved"] for hit in row["roots"])), default=None),
          "scout_rtol": SCOUT.rtol, "scout_atol": SCOUT.atol})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=float)
    parser.add_argument("--samples", type=int, default=70)
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--optimize-calls", type=int, default=38)
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    horizon = args.horizon if args.horizon is not None else (8. if args.extension else 14.)
    if args.seed_only:
        for settings in REPLAY:
            emit({"method": settings.method,
                  **_attempt(FINITE_TURN.alpha1, FINITE_TURN, horizon, args.order, args.samples, settings)})
        return
    if args.extension:
        extend(horizon=horizon, order=args.order, samples=args.samples, optimize_calls=args.optimize_calls)
        return
    run(horizon=horizon, samples=args.samples, order=args.order, optimize_calls=args.optimize_calls)


if __name__ == "__main__":
    main()
