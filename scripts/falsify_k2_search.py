"""Multi-start searches in state coordinates. Re-shoot retained witnesses in logits.

The moderate chart is intentionally independent of the production logit solver.
A trajectory too close to a wall for subtraction in binary64 is rejected here.
The full-box corner sweep and the logit replay have no such state-coordinate cut.
"""

from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.integrate import ode
from scipy.optimize import differential_evolution

from falsify_k2_cases import AttackCase


class ScoutFailure(ValueError):
    pass


def velocity(u, rho, alpha):
    return alpha * u * (1 - u) + rho * (u[::-1] - u)


def diffusive_ratio(u):
    if np.min(np.minimum(u, 1 - u)) < 2e-9:
        raise ScoutFailure("state chart too close to a wall")
    return (u - u[::-1]) / (u * (1 - u))


def evolve(fun, start, interval):
    def callback(t, state):
        # f2py treats a tuple as multiple output arguments.
        return np.asarray(fun(t, state), dtype=float)

    integrator = ode(callback).set_integrator(
        "dop853", rtol=1e-12, atol=1e-14, nsteps=8000
    )
    integrator.set_initial_value(start, 0.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        end = integrator.integrate(interval)
    if not integrator.successful() or not np.isfinite(end).all():
        raise ScoutFailure("DOP853 did not finish")
    return end


def solve_to_match(rho, alpha, start):
    a, b = alpha

    def rhs(t, s):
        x, y, r0, r1, a00, a10, a01, a11 = s
        gap = x - y
        p, q = x * (1-x), y * (1-y)
        j = a * (1-2*x) - rho
        k = b * (1-2*y) - rho
        return (a*p-rho*gap, b*q+rho*gap, j*r0+rho*r1-gap, rho*r0+k*r1+gap,
                j*a00+rho*a10+p, rho*a00+k*a10, j*a01+rho*a11, rho*a01+k*a11+q)

    end = evolve(rhs, (*start, 0, 0, 0, 0, 0, 0), 1.)
    return end[:2], end[2:4], end[4:].reshape(2, 2).T


@dataclass
class ScoutResult:
    case: AttackCase
    scores: dict


def score(case, finite=True):
    """Return angular pairing scores and normalized distances, plus raw pairings."""
    r, s = case.rho1, case.rho2
    d = s - r
    a = np.array(case.alpha1)
    start = np.array(case.u0)
    speed = np.linalg.norm(velocity(start, r, a))
    if speed < 1e-8 or abs(start[0]-start[1]) + abs(a[0]-a[1]) < 1e-8:
        raise ScoutFailure("excluded initial condition")
    match, sr, sa = solve_to_match(r, a, start)
    f_match = diffusive_ratio(match)
    h = np.linalg.solve(sa, -sr)
    b = np.copy(a)
    if finite:
        b = np.clip(a + d*h, -50., 50.)
        for _ in range(9):
            other, _, jac = solve_to_match(s, b, start)
            miss = other - match
            if np.linalg.norm(miss, np.inf) < 2e-14:
                break
            step = np.linalg.solve(jac, miss)
            if np.linalg.norm(step, np.inf) > 20 or not np.isfinite(step).all():
                raise ScoutFailure("Newton step outside scout chart")
            b -= step
            if np.max(np.abs(b)) > 50:
                raise ScoutFailure("outside alpha box")
        else:
            raise ScoutFailure("unmatched second scan")

    da = b - a

    def tail(t, state):
        x, y, e0, e1, w0, w1 = state
        p, q, gap = x*(1-x), y*(1-y), x-y
        vel0, vel1 = a[0]*p-r*gap, a[1]*q+r*gap
        se0 = r*(e1-e0) + a[0]*(1-2*x)*e0 + h[0]*p - gap
        se1 = r*(e0-e1) + a[1]*(1-2*y)*e1 + h[1]*q + gap
        dw0 = s*(w1-w0) + b[0]*(1-2*x-w0)*w0 + da[0]*p - d*gap
        dw1 = s*(w0-w1) + b[1]*(1-2*y-w1)*w1 + da[1]*q + d*gap
        return vel0, vel1, se0, se1, dw0 if finite else 0., dw1 if finite else 0.

    end = evolve(tail, (*match, 0., 0., 0., 0.), case.tau)
    u, y, du = end[:2], end[2:4], end[4:]
    gu = diffusive_ratio(u)
    g = h-gu
    norm = np.linalg.norm
    p = match * (1-match)
    # The angular objectives look for sign flips even at small amplitude.
    def cosine(x, v):
        return float(np.dot(x, v) / max(norm(x)*norm(v), 1e-290))

    scale = max(speed, 1e-6)
    ib = p*(h-f_match)
    chart_points = np.concatenate((match, u, other, u+du) if finite else (match, u))
    scores = {"branch0": h[0], "branch1": h[1], "u3_0": u[0], "u3_1": u[1], "y0": y[0], "y1": y[1], "Y3_scaled": norm(y)/(scale*min(1.,case.tau)),
              "ib0": ib[0], "ib1": ib[1], "min_wall": np.min(np.minimum(chart_points,1-chart_points)),
              "match_rank": match[0]-match[1], "terminal_rank": u[0]-u[1],
              "angle1": cosine(y, g), "I1": y @ g,
              "C3b": norm(p*(h-f_match)), "C3b_scaled": norm(p*(h-f_match))/scale}
    if finite:
        ga = da - d*diffusive_ratio(u+du)
        gb = da - d*gu
        jump = norm(p*(da-d*f_match))
        jump_vector = p*(da-d*f_match)
        scores.update(alpha20=b[0], alpha21=b[1], match_error=np.linalg.norm(miss, np.inf),
                      du0=du[0], du1=du[1], ja0=jump_vector[0], ja1=jump_vector[1],
                      angle2a=cosine(du, ga), angle2b=cosine(du, gb),
                      I2a=du @ ga, I2b=du @ gb, C3a=jump, C3a_scaled=jump/(d*scale),
                      R3=norm(du)/(scale*min(1., case.tau)*d))
    return ScoutResult(case, {key: float(v) for key, v in scores.items()})


# log diffusion, log gap, two rates, two initial states, log scan spacing
BOUNDS = [(-2.8, .8), (-2.5, .8), (-11, 11), (-11, 11),
          (.0001, .9999), (.0001, .9999), (-1.8, 1.15)]


def as_case(vector, name):
    r, gap, a, b, x, y, interval = (float(value) for value in vector)
    r = 10**r
    return AttackCase(name, r, r+10**gap, (a, b), (x, y), 10**interval)


def global_search(seed, generations=4, population=3, emit=None):
    """Distinct DE starts for each candidate. Retain cross-objective discoveries."""
    targets = ("angle1", "angle2a", "angle2b", "R3", "C3a_scaled", "C3b_scaled")
    finalists = []
    for index, target in enumerate(targets):
        for restart in range(2):
            best = {}
            counts = {"evaluated": 0, "accepted": 0}
            def objective(vector):
                case = as_case(vector, f"de-{target}-{restart}")
                counts["evaluated"] += 1
                try:
                    result = score(case, finite=target not in ("angle1", "C3b_scaled"))
                except (ScoutFailure, np.linalg.LinAlgError, OverflowError, FloatingPointError):
                    return 100.
                counts["accepted"] += 1
                for key in ("angle1", "angle2a", "angle2b", "I1", "I2a", "I2b",
                            "C3b", "C3a", "C3b_scaled", "C3a_scaled", "R3"):
                    if key not in result.scores:
                        continue
                    value = result.scores[key]
                    if np.isfinite(value) and (key not in best or value < best[key][0]):
                        best[key] = (value, case)
                value = result.scores[target]
                return value if target.startswith("angle") else math.log10(max(value, 1e-300))

            differential_evolution(objective, BOUNDS, popsize=population, maxiter=generations,
                                   seed=seed+31*index+restart, polish=False, tol=0., atol=0.)
            batch = {"target": target, "start": restart, **counts,
                     "best": {k: (v, c._asdict()) for k, (v, c) in best.items()}}
            finalists.append(batch)
            if emit is not None:
                emit(batch)
    return finalists
