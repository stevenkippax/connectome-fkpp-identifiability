"""Search C3a using fixed scan-2 occupancy and logit velocity.

The exact growth vector is alpha = b + rho*f(X). The backward time-one curve
varies only rho; a transverse self-intersection is a candidate for a common
first scan. Its two original forward IVPs then start from one common state.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import expit

from falsify_k2_flow import (
    NumericalError, SolverSettings, _f_change, _from_phase, _phase_terms, _to_phase,
    f, f_and_jacobian, initial_velocity, logit, sigmoid, solve_flow,
)
from falsify_k2_scan_curve import chord_candidates
from falsify_k2_two_rho import emit

WALL = 1e-5
Z_WALL = math.log((1-WALL)/WALL)
LAPLACIAN = np.array([[1., -1.], [-1., 1.]])
SCOUT = SolverSettings(1e-12, 1e-14, "DOP853", max_rhs_evaluations=10_000)
REPLAYS = (SCOUT, SolverSettings(1e-13, 1e-15, "Radau", max_rhs_evaluations=60_000))
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class JumpChart:
    name: str
    scan2: tuple[float, float]
    velocity: tuple[float, float]

    @property
    def family(self):
        b = self.velocity
        if min(b) > 0:
            return "positive"
        if max(b) < 0:
            return "negative"
        return "mixed"


@dataclass(frozen=True)
class ReverseResult:
    z: np.ndarray
    correction: np.ndarray
    tangent: np.ndarray
    alpha: np.ndarray
    rhs_calls: int


class ReverseExit(NumericalError):
    def __init__(self, reason, time=None):
        super().__init__(reason)
        self.time = time


def reverse_flow(chart, rho, settings=SCOUT):
    """Scout in anchored logits; replay Radau in anchored physical states."""
    x, b = map(np.asarray, (chart.scan2, chart.velocity))
    if x.shape != (2,) or b.shape != (2,) or not np.all(np.isfinite([*x, *b, rho])):
        raise ValueError("expected two finite states and velocities and a finite rate")
    if not np.all((WALL < x) & (x < 1-WALL)) or not .001 <= rho <= 1000:
        raise ValueError("scan 2 or rho outside the box")
    if settings.method not in ("DOP853", "Radau"):
        raise ValueError("choose DOP853 or Radau for the reverse flow")
    z = logit(x)
    p_x = x*(1-x)
    diffusion_x = x-x[::-1]
    quotient = diffusion_x/p_x
    alpha = b+rho*quotient
    if max(abs(alpha)) > 50:
        raise ReverseExit("growth box")
    physical = settings.method == "Radau"

    if physical:
        initial_drift = -b*p_x

        def state(displacement):
            return x+displacement

        def rhs(_t, values):
            h, sensitivity = values[:2], values[2:]
            p_change = h*(1-2*x-h)
            diffusion_change = h-h[::-1]
            j_diag = alpha*(1-2*state(h))
            drift = initial_drift+rho*diffusion_change-alpha*p_change
            tangent = diffusion_change-quotient*p_change + rho*(sensitivity-sensitivity[::-1])-j_diag*sensitivity
            return np.r_[drift, tangent]

        def jac(_t, values):
            u, s = state(values[:2]), values[2:]
            m = rho*LAPLACIAN-np.diag(alpha*(1-2*u))
            dz_forcing = LAPLACIAN + np.diag(2*alpha*s-quotient*(1-2*u))
            return np.block([[m, np.zeros((2, 2))], [dz_forcing, m]])

        def wall_margin(_t, values):
            u = state(values[:2])
            return np.min(np.minimum(u, 1-u))-WALL

        options = {"jac": jac}
    else:
        origin = _to_phase(z)
        velocity = _to_phase(-b)

        def rhs(t, values):
            # Retain the displacement relative to the uncoupled line. At
            # tiny |b| this avoids subtracting nearly equal ordinary logits.
            h, sensitivity = t*velocity+values[:2], values[2:]
            change = _to_phase(_f_change(origin, h))
            df = _phase_terms(origin+h, jacobian=True)[1]
            return np.r_[rho*change, change+rho*(df@sensitivity)]

        def wall_margin(t, values):
            return Z_WALL-max(abs(_from_phase(origin+t*velocity+values[:2])))

        options = {}

    def wall_event(t, values):
        return wall_margin(t, values)

    wall_event.terminal = True
    wall_event.direction = -1
    evaluations = 0

    def bounded_rhs(t, values):
        nonlocal evaluations
        evaluations += 1
        if evaluations > settings.max_rhs_evaluations:
            raise ReverseExit("RHS evaluation budget", t)
        return rhs(t, values)

    result = solve_ivp(bounded_rhs, (0., 1.), np.zeros(4), method=settings.method, events=wall_event,
                       rtol=settings.rtol, atol=settings.atol, max_step=settings.max_step, **options)
    if result.status == 1:
        raise ReverseExit("occupancy box", float(result.t_events[0][0]))
    if not result.success or not np.all(np.isfinite(result.y[:, -1])):
        raise ReverseExit(f"integration failure: {result.message}", float(result.t[-1]))
    endpoint = result.y[:, -1]
    if wall_margin(1., endpoint) <= 0:
        raise ReverseExit("occupancy box", 1.)
    if physical:
        u = state(endpoint[:2])
        shift = np.log1p(endpoint[:2]/x)-np.log1p(-endpoint[:2]/(1-x))
        return ReverseResult(z+shift, shift+b, endpoint[2:]/(u*(1-u)), alpha, evaluations)
    correction = _from_phase(endpoint[:2])
    return ReverseResult(z-b+correction, correction, _from_phase(endpoint[2:]), alpha, evaluations)


def _covering(tangents):
    vectors = tangents[np.linalg.norm(tangents, axis=1) > 1e-12]
    if not len(vectors):
        return 0.
    ordered = np.sort(np.arctan2(vectors[:, 1], vectors[:, 0]))
    return float(360-np.degrees(np.max(np.diff(np.r_[ordered, ordered[0]+2*math.pi]))))


def _closest_nonadjacent(rhos, points, b):
    i, j = np.triu_indices(len(rhos), 2)
    if not len(i):
        return None
    slopes = np.linalg.norm(points[j]-points[i], axis=1)/(rhos[j]-rhos[i])/np.linalg.norm(b)
    winner = np.argmin(slopes)
    return {"normalized_secant": float(slopes[winner]), "rates": [rhos[i[winner]], rhos[j[winner]]],
            "logit_gap": points[j[winner]]-points[i[winner]]}


def _candidate(chart, bounds, guess, scale, settings):
    cache = {}

    def evaluate(p):
        key = tuple(p)
        if key not in cache:
            a, b = [reverse_flow(chart, rho, settings) for rho in p]
            jacobian = np.column_stack((-a.tangent, b.tangent))
            cache[key] = b.correction-a.correction, jacobian, (a, b)
        return cache[key]

    root = least_squares(
        lambda p: evaluate(p)[0]/scale, guess,
        jac=lambda p: evaluate(p)[1]/scale[:, None], bounds=tuple(bounds.T),
        ftol=None, gtol=None, xtol=3e-13, max_nfev=32,
    )
    gap, jac, back = evaluate(root.x)
    normalized_volume = np.linalg.det(jac)/max(1e-300, np.prod(np.linalg.norm(jac, axis=0)))
    interior = float(np.min(np.minimum(root.x-bounds[:, 0], bounds[:, 1]-root.x)/np.ptp(bounds, axis=1)))
    row = {"method": settings.method, "rates": root.x, "growth": [p.alpha for p in back],
           "reverse_gap_logits": gap, "normalized_det": normalized_volume,
           "fraction_inside_boxes": interior, "candidate": False}
    if max(abs(gap)) > 2e-9 or interior < 1e-6 or abs(normalized_volume) <= 1e-5:
        return row

    start = (back[0].z+back[1].z)/2
    start_u = sigmoid(start)
    z2 = logit(chart.scan2)
    speeds = [np.linalg.norm(initial_velocity(rho, s.alpha, start)) for rho, s in zip(root.x, back)]
    heterogeneity = [abs(start_u[0]-start_u[1])+abs(s.alpha[0]-s.alpha[1]) for s in back]
    endpoints = [solve_flow(rho, s.alpha, start, 1., settings).z for rho, s in zip(root.x, back)]
    velocities = [s.alpha-rho*f(z_) for rho, s, z_ in zip(root.x, back, endpoints)]
    scan2_error = float(max(np.max(np.abs(z_-z2)) for z_ in endpoints))
    velocity_error = float(max(np.max(np.abs(v-chart.velocity)) for v in velocities))
    row.update(common_scan1=start_u, forward_scan2=[sigmoid(z_) for z_ in endpoints],
               forward_scan2_max_logit_error=scan2_error, forward_velocity=velocities,
               forward_velocity_max_error=velocity_error, scan1_speeds=speeds,
               heterogeneity=heterogeneity, candidate=bool(
                   scan2_error < 2e-9 and velocity_error < 2e-8
                   and min(speeds) > 1e-8 and min(heterogeneity) > 1e-8
                   and root.x[1]-root.x[0] > 1e-6*max(1., root.x[1])
               ))
    return row


def _nominees(chart, rhos, points):
    scale = np.maximum(np.ptp(points, axis=0), 1e-7)
    cases = []
    for _, bounds, guess in chord_candidates(rhos, points/scale):
        report = {"bounds": bounds, "guess": guess, "replays": []}
        for settings in REPLAYS:
            try:
                fit = _candidate(chart, bounds, guess, scale, settings)
                report["replays"].append(fit)
                if fit["candidate"]:
                    guess = fit["rates"]
            except FAILURES as e:
                report["replays"].append({"method": settings.method, "candidate": False, "error": str(e)})
        first, second = report["replays"]
        report["candidate"] = bool(first["candidate"] and second["candidate"]
                                   and max(abs(first["rates"]-second["rates"])) < 2e-7)
        cases.append(report)
    return cases


def trace(chart, rhos, edge_refinements=4):
    grid = np.asarray(rhos)
    if len(grid) < 4 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0) or edge_refinements < 0:
        raise ValueError("expected an ordered positive grid and nonnegative edge refinements")
    x, b = map(np.asarray, (chart.scan2, chart.velocity))
    speed = float(np.linalg.norm(x*(1-x)*b))
    heterogeneity = abs(x[0]-x[1])+abs(b[0]-b[1])
    row = {"name": chart.name, "scan2": chart.scan2, "velocity": chart.velocity, "family": chart.family,
           "scan2_speed": speed, "scan2_heterogeneity": heterogeneity,
           "grid_attempts": 0, "accepted": 0, "rhs_calls": 0, "candidates": []}
    if speed < 1e-8 or heterogeneity < 1e-8:
        return {**row, "stop": {"reason": "near stationary or homogeneous"}}
    rates, hits = [], []

    def sample(rho):
        row["grid_attempts"] += 1
        try:
            hit = reverse_flow(chart, rho)
        except FAILURES as err:
            return {"rho": rho, "reason": str(err), "time": getattr(err, "time", None)}
        rates.append(rho)
        hits.append(hit)
        row["rhs_calls"] += hit.rhs_calls
        return None

    stop = None
    for rho in grid:
        stop = sample(rho)
        if stop is not None:
            break
    # Refine only on the retained side of the first failure. There is no
    # extrapolation or connection through a censored time-one endpoint.
    if stop is not None and rates:
        for _ in range(edge_refinements):
            midpoint = math.sqrt(rates[-1]*stop["rho"])
            failed = sample(midpoint)
            if failed is not None:
                stop = failed
    row["accepted"] = len(rates)
    row["stop"] = stop
    if not hits:
        return row
    points = np.array([v.correction for v in hits])
    tangents = np.array([v.tangent for v in hits])
    row.update(
        rates=rates, backward_logits=[v.z for v in hits], logit_corrections=points, tangents=tangents,
        tangent_covering_degrees=_covering(tangents),
        normalized_min_tangent=float(np.min(np.linalg.norm(tangents, axis=1))/np.linalg.norm(b)),
        closest_nonadjacent=_closest_nonadjacent(np.asarray(rates), points, b),
        candidates=_nominees(chart, np.asarray(rates), points),
    )
    return row


def charts(seed, count):
    yield JumpChart("positive-asymmetric", (.31, .62), (.08, .12))
    yield JumpChart("negative-asymmetric", (.31, .62), (-.08, -.12))
    yield JumpChart("uniform-scan2-unequal-b", (.38, .38), (.12, .09))
    yield JumpChart("mixed-control", (.47, .64), (-.04, .07))
    rng = np.random.default_rng(seed)
    for i in range(count):
        z = rng.uniform(-2.6, 2.6, 2)
        if i % 9 == 0:
            z[1] = z[0]+rng.uniform(-.012, .012)
        x = expit(z)
        if i % 5 == 4:
            magnitude = 10**rng.uniform(-4, -.25)
            b = magnitude*rng.uniform(.5, 1.6, 2)*np.array([1., -1.])
        elif i % 3 != 2:
            # The slow reverse eigenvector has like-signed coordinates.
            eig, vec = np.linalg.eig(f_and_jacobian(z)[1])
            slow = np.abs(vec[:, np.argmin(eig.real)].real)
            magnitude = 10**rng.uniform(-5, -.35)
            b = slow/np.max(slow)*magnitude*rng.uniform(.98, 1.02, 2)
        else:
            b = 10**rng.uniform(-2.2, .15)*rng.uniform(.45, 1.65, 2)
        if (i//2) % 2:
            b = -b
        yield JumpChart(f"seeded-{i:04d}", tuple(x), tuple(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--rho-count", type=int, default=36)
    parser.add_argument("--rho-max", type=float, default=12.)
    parser.add_argument("--edge-refinements", type=int, default=4)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if args.count < 0 or args.rho_count < 4 or not .001 < args.rho_max <= 1000 or args.edge_refinements < 0:
        parser.error("invalid counts, rho bounds or refinements")
    rhos = np.geomspace(.001, args.rho_max, args.rho_count)
    for chart in charts(args.seed, args.count):
        if not args.only or chart.name in args.only:
            emit(trace(chart, rhos, args.edge_refinements))


if __name__ == "__main__":
    main()
