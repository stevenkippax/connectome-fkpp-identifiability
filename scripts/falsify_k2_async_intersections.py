"""Survey transverse intersections of matched K2 trajectories on separate clocks."""

import argparse
from collections import Counter
import json
import math
import random

import numpy as np
from scipy.optimize import least_squares

from falsify_k2_flow import (
    DEFAULT_SETTINGS, NumericalError, SolverSettings, branch_derivative, initial_velocity, logit, shoot_alpha, sigmoid,
    sigmoid_difference, sigmoid_prime, solve_flow,
)


_EPS = np.finfo(float).eps


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _norm(x):
    return np.hypot(x[..., 0], x[..., 1])


def _mesh(path, horizon, samples, logits):
    def checked(times):
        values = path(times)
        if values.shape != (2, len(times)) or not np.isfinite(values).all():
            raise ValueError("Dense paths must return a finite (2, n_times) array")
        return values.T

    near = min(1e-7, horizon*1e-12)
    edge = np.geomspace(max(near, np.nextafter(0., 1.)), horizon, samples//2)
    times = np.unique(np.r_[np.linspace(0., horizon, samples), edge, horizon-edge])
    values = checked(times)
    charts = [values, sigmoid(values)] if logits else [values]
    extra = []
    for points in charts:
        length = np.r_[0., np.cumsum(_norm(np.diff(points, axis=0)))]
        distance, indices = np.unique(length, return_index=True)
        if len(distance) > 1 and distance[-1] > 0.:
            extra.extend(np.interp(np.linspace(0., distance[-1], samples), distance, times[indices]))
    times = np.unique(np.r_[times, extra])
    values = checked(times)
    centers = checked(times[:-1] + np.diff(times)/2.)
    charts = [(values, centers)]
    if logits:
        charts.append((sigmoid(values), sigmoid(centers)))
    return times, charts


def _boxes(values, midpoints, floor):
    left, right = values[:-1], values[1:]
    difference = right-left
    padding = 2.*np.abs(midpoints-(left+difference/2.)) + floor
    return np.minimum(left, right)-padding, np.maximum(left, right)+padding


def _segment_seeds(chart_u, chart_v, floor, angle_floor):
    u, mid_u = chart_u
    v, mid_v = chart_v
    low_u, high_u = _boxes(u, mid_u, floor)
    low_v, high_v = _boxes(v, mid_v, floor)
    du, dv = np.diff(u, axis=0), np.diff(v, axis=0)
    len_u, len_v = _norm(du), _norm(dv)
    for begin in range(0, len(du), 64):
        end = min(begin+64, len(du))
        overlap = np.all((low_u[begin:end, None] <= high_v) & (high_u[begin:end, None] >= low_v), axis=2)
        i, j = np.nonzero(overlap & (len_u[begin:end, None] > floor/4.) & (len_v > floor/4.))
        i += begin
        a, b = du[i], dv[j]
        det = _cross(a, b)
        angle_limit = len_u[i]*len_v[j]*min(angle_floor/8., 1e-8)
        position_limit = floor*(len_u[i]+len_v[j])/2.
        transverse = np.abs(det) > np.maximum(angle_limit, position_limit)
        i, j, a, b, det = i[transverse], j[transverse], a[transverse], b[transverse], det[transverse]
        shift = v[j]-u[i]
        f, g = _cross(shift, b)/det, _cross(shift, a)/det
        overrun = np.maximum.reduce([np.zeros_like(f), -f, f-1., -g, g-1.])
        for k in np.flatnonzero(overrun <= .25):
            yield (int(i[k]), int(j[k])), (float(overrun[k]), float(f[k]), float(g[k]))


def _window(grid, index, fraction):
    a, b = grid[index:index+2]
    return (grid[max(0, index-1)], grid[min(len(grid)-1, index+2)],
            a + np.clip(fraction, 0., 1.)*(b-a))


def _solve_candidate(seed, grids, gap, tangent, state_atol):
    i, j, f, g = seed
    left, right, start = np.asarray([_window(grids[0], i, f), _window(grids[1], j, g)]).T
    return _refine(left, right, start, gap, tangent, state_atol)


def _refine(left, right, start, gap, tangent, state_atol):
    span = right-left
    guess = np.clip((start-left)/span, 0., 1.)
    scale = max(state_atol, float(np.linalg.norm(tangent(start)*span, ord=np.inf)))
    solved = least_squares(
        lambda q: gap(left+span*q)/scale, guess,
        jac=lambda q: tangent(left+span*q)*span/scale,
        bounds=(0., 1.), ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=40,
    )
    times = left+span*solved.x
    # A nearly parallel pair can meet the least-squares gradient tolerance
    # before the physical residual is small. Polish within the seed window.
    for _ in range(4):
        residual = gap(times)
        defect = np.linalg.norm(residual, ord=np.inf)
        if defect <= state_atol/16.:
            break
        try:
            trial = times-np.linalg.solve(tangent(times), residual)
        except np.linalg.LinAlgError:
            break
        if not np.all((left < trial) & (trial < right)):
            break
        if not np.linalg.norm(gap(trial), ord=np.inf) < defect:
            break
        times = trial
    return times


def _verify(times, horizon, physical, gap, tangent, origins, state_atol, wall_floor, angle_floor, speed_floor):
    residual = gap(times)
    defect = np.linalg.norm(residual, ord=np.inf)
    if not math.isfinite(defect) or defect > state_atol/4.:
        return None, "residual"
    states = np.array([path(time) for path, time in zip(physical, times)])
    if np.min(np.minimum(states, 1.-states)) <= wall_floor+state_atol:
        return None, "state_wall"
    departure = np.max(np.abs(states-origins), axis=1)
    if min(departure) <= 32.*state_atol:
        return None, "common_match_or_unresolved_departure"
    jac = tangent(times)
    speeds = _norm(jac.T)
    if min(speeds) <= speed_floor:
        return None, "slow_tangent"
    scaled_det = _cross(jac[:, 0]/speeds[0], -jac[:, 1]/speeds[1])
    if not math.isfinite(scaled_det) or abs(scaled_det) <= angle_floor:
        return None, "parallel_or_tangent"
    inverse = np.linalg.inv(jac)
    radius = 2.*np.abs(inverse) @ np.full(2, 2.*state_atol+defect)
    radius += 32.*_EPS*np.maximum(1., times)
    lower, upper = times-radius, times+radius
    if np.any(lower <= 0.) or np.any(upper >= horizon):
        return None, "elapsed_time_endpoint"

    # Check the linear uncertainty estimate against nearby ODE tangents.
    low_tangent, high_tangent = tangent(lower), tangent(upper)
    variation = np.maximum(np.abs(inverse @ (low_tangent-jac)), np.abs(inverse @ (high_tangent-jac)))
    if not np.linalg.norm(variation, ord=np.inf) < .25:
        return None, "varying_tangent"
    face_margins = []
    for k, inverse_row in enumerate(inverse):
        other = 1-k
        uncertainty = 2.*state_atol*np.sum(np.abs(inverse_row))
        face = []
        for clock, direction in ((lower[k], -1.), (upper[k], 1.)):
            point = times.copy()
            point[k] = clock
            for other_clock in (lower[other], times[other], upper[other]):
                point[other] = other_clock
                face.append(direction*(inverse_row @ gap(point)) - uncertainty)
        margin = min(face)
        if not math.isfinite(margin) or margin <= 0.:
            return None, "unchecked_time_bound"
        face_margins.append(float(margin))

    endpoint_speed = np.maximum.reduce([np.abs(jac.T), np.abs(low_tangent.T), np.abs(high_tangent.T)])
    state_radius = 2.*endpoint_speed*radius[:, None] + state_atol
    state_low, state_high = states-state_radius, states+state_radius
    wall_margin = float(np.min(np.minimum(state_low, 1.-state_high)))
    if wall_margin <= wall_floor:
        return None, "state_wall"
    lag_low, lag_high = lower[1]-upper[0], upper[1]-lower[0]
    return {
        "t_u": float(times[0]), "t_v": float(times[1]), "clock_lag": float(times[1]-times[0]),
        "clock_lag_bounds": [float(lag_low), float(lag_high)],
        "clock_relation": "off_clock" if lag_low > 0. or lag_high < 0. else "lag_unresolved",
        "physical_gap": residual.tolist(), "gap_inf": float(defect),
        "state_u": states[0].tolist(), "state_v": states[1].tolist(),
        "scaled_det": float(scaled_det), "tangent_speeds": speeds.tolist(),
        "departure_inf": departure.tolist(), "minimum_wall_distance": wall_margin,
        "elapsed_bounds_u": [float(lower[0]), float(upper[0])],
        "elapsed_bounds_v": [float(lower[1]), float(upper[1])],
        "elapsed_bound_margins": face_margins,
        "state_bounds_u": np.stack((state_low[0], state_high[0]), axis=1).tolist(),
        "state_bounds_v": np.stack((state_low[1], state_high[1]), axis=1).tolist(),
    }, None


def _same_event(a, b):
    return all(max(a[k][0], b[k][0]) <= min(a[k][1], b[k][1]) for k in ("elapsed_bounds_u", "elapsed_bounds_v"))


def _solver_agreement(a, b):
    if not _same_event(a, b) or a["scaled_det"]*b["scaled_det"] <= 0.:
        return False
    return all(max(left[0], right[0]) <= min(left[1], right[1])
               for key in ("state_bounds_u", "state_bounds_v") for left, right in zip(a[key], b[key]))


def _trajectory_callbacks(path_u, path_v, velocity_u, velocity_v, logits):
    paths = tuple(lambda t, sample=sample: np.asarray(sample(t), dtype=float) for sample in (path_u, path_v))
    physical = tuple(lambda t, sample=sample: sigmoid(sample(t)) if logits else sample(t) for sample in paths)
    origins = np.array([sample(0.) for sample in physical])

    def gap(times):
        u, v = paths[0](times[0]), paths[1](times[1])
        return sigmoid_difference(u, v) if logits else u-v

    def tangent(times):
        return np.column_stack((velocity_u(times[0]), -np.asarray(velocity_v(times[1]))))

    return paths, physical, origins, gap, tangent


def find_async_intersections(path_u, path_v, velocity_u, velocity_v, horizon, *, logits=True, samples=160,
                             state_atol=1e-10, wall_floor=1e-7, angle_floor=1e-4, speed_floor=1e-8,
                             max_candidates=160):
    """Return transverse intersections on (0, horizon)^2 with numerical checks.

    Each path returns a 2-by-N array for vector times and a length-two vector
    for scalar time. Physical velocity callbacks take scalar elapsed time.
    With logits enabled, candidate chords use both logits and physical state.
    State and time bounds use local tangent and sampled face-sign checks,
    conditional on state_atol bounding each dense path's physical error.
    This finite mesh can miss intersections. A lag whose bounds contain zero
    remains unresolved.
    """
    horizon = float(horizon)
    if not math.isfinite(horizon) or horizon <= 0. or samples < 4 or max_candidates < 1:
        raise ValueError("Use a positive finite horizon, at least four samples and a positive candidate limit")
    if not (0. < state_atol < .5 and 0. <= wall_floor < .5 and 0. < angle_floor < 1. and 0. < speed_floor < math.inf):
        raise ValueError("Invalid physical accuracy or transversality thresholds")

    paths, physical, origins, gap, tangent = _trajectory_callbacks(path_u, path_v, velocity_u, velocity_v, logits)
    grid_u, charts_u = _mesh(paths[0], horizon, samples, logits)
    grid_v, charts_v = _mesh(paths[1], horizon, samples, logits)
    seeds = {}
    for chart_u, chart_v in zip(charts_u, charts_v):
        for indices, trial in _segment_seeds(chart_u, chart_v, state_atol, angle_floor):
            if indices not in seeds or trial[0] < seeds[indices][0]:
                seeds[indices] = trial

    rejected = Counter()
    events = []
    duplicate_pairs = 0
    ordered = sorted(seeds.items(), key=lambda row: (row[1][0], row[0]))
    for (i, j), (_, f, g) in ordered[:max_candidates]:
        try:
            times = _solve_candidate((i, j, f, g), (grid_u, grid_v), gap, tangent, state_atol)
            event, reason = _verify(times, horizon, physical, gap, tangent, origins,
                                    state_atol, wall_floor, angle_floor, speed_floor)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            rejected["numerical_failure"] += 1
            continue
        if event is None:
            rejected[reason] += 1
            continue
        duplicate = next((k for k, prior in enumerate(events) if _same_event(event, prior)), None)
        if duplicate is None:
            events.append(event)
        else:
            duplicate_pairs += 1
            if event["gap_inf"] < events[duplicate]["gap_inf"]:
                events[duplicate] = event
    events.sort(key=lambda event: (event["t_u"], event["t_v"]))
    return {
        "elapsed_interval": [0., horizon], "start_gap_inf": float(np.max(np.abs(origins[0]-origins[1]))),
        "state_atol": state_atol, "wall_floor": wall_floor, "angle_floor": angle_floor,
        "mesh_sizes": [len(grid_u), len(grid_v)], "candidate_pairs": len(seeds),
        "attempted": min(len(seeds), max_candidates), "truncated": len(seeds) > max_candidates,
        "rejected": dict(rejected), "duplicate_pairs": duplicate_pairs, "intersections": events,
    }


def _regime_facts(r, s, a, b, velocity_u, velocity_v):
    delta = (r/s)*b-a
    regime_a = bool(np.min(np.abs(delta)) > 1e-9 and delta[0]*delta[1] > 0.)
    velocities = np.r_[velocity_u, velocity_v]
    cone = None
    if min(velocities) > 1e-9:
        cone = "increasing"
    if max(velocities) < -1e-9:
        cone = "decreasing"
    facts = {"delta_rate": delta.tolist(), "regime_a": regime_a, "monotone_cone": cone,
             "scan2_velocity_u": velocity_u.tolist(), "scan2_velocity_v": velocity_v.tolist(),
             "perron_return_prediction": False}
    if cone is None:
        return facts
    slope_difference = velocity_v[1]/velocity_v[0] - velocity_u[1]/velocity_u[0]
    wall = 1 if cone == "increasing" else 0
    da, db = (-a, -b) if wall == 1 else (a, b)

    def stability(d, rho):
        return float((d[0]+d[1])/2.-rho + math.hypot(rho, (d[0]-d[1])/2.))

    def ratio(d, rho):
        return math.exp(-math.asinh((d[0]-d[1])/(2.*rho)))

    eigs = [stability(da, r), stability(db, s)]
    perron_difference = ratio(db, s) - ratio(da, r)
    # Equal signs of the two slopes predict opposite graph ordering at the
    # scan and the wall, provided both paths reach that stable corner.
    predicted = (regime_a and max(eigs) < -1e-9 and slope_difference*perron_difference > 0.
                 and min(abs(slope_difference), abs(perron_difference)) > 1e-8)
    facts.update(monotone_wall=wall, wall_max_eigenvalues=eigs,
                 scan2_slope_difference=float(slope_difference), perron_slope_difference=perron_difference,
                 perron_return_prediction=bool(predicted))
    return facts


def _matched_paths(case, settings, duration, *, require_regime_a=False, perron_only=False):
    r, s = case.rho1, case.rho2
    alpha1 = np.asarray(case.alpha1)
    start = logit(case.u0)
    if not 0. < r < s or np.max(np.abs(alpha1)) > 50.:
        raise ValueError("require ordered positive diffusion and alpha1 in the rate box")
    if min(math.hypot(*initial_velocity(r, alpha1, start)),
           abs(case.u0[0]-case.u0[1]) + abs(alpha1[0]-alpha1[1])) < 1e-8:
        raise NumericalError("excluded initial equilibrium or homogeneous path")
    match = solve_flow(r, alpha1, start, 1., settings, sensitivities=True)
    shot = shoot_alpha(s, start, match.z, alpha1+(s-r)*branch_derivative(match), settings)
    facts = _regime_facts(r, s, alpha1, shot.alpha, initial_velocity(r, alpha1, match.z),
                          initial_velocity(s, shot.alpha, shot.flow.z))
    metadata = {"case": case._asdict(), "alpha2": shot.alpha.tolist(),
                "scan2_logit_mismatch": float(np.max(np.abs(shot.residual))), **facts}
    if require_regime_a and not (facts["regime_a"] and facts["monotone_cone"]):
        return None, {**metadata, "screened": "outside_aligned_monotone_regime_a"}
    if perron_only and not facts["perron_return_prediction"]:
        return None, {**metadata, "screened": "no_perron_return_prediction"}
    u = solve_flow(r, alpha1, match.z, duration, settings, dense_output=True)
    v = solve_flow(s, shot.alpha, shot.flow.z, duration, settings, dense_output=True)

    def velocity(flow, rho, alpha):
        def at(t):
            z = flow.at(t)
            contrast = sigmoid_difference(z[0], z[1])
            return alpha*sigmoid_prime(z) - rho*np.array([contrast, -contrast])
        return at

    callbacks = (u.at, v.at, velocity(u, r, alpha1), velocity(v, s, shot.alpha))
    return callbacks, {**metadata, "methods": [u.method, v.method]}


def _state_atol(settings):
    return max(1e-10, 8.*settings.rtol, 8.*settings.atol)


def matched_intersections(case, settings=DEFAULT_SETTINGS, *, horizon=None, require_regime_a=False,
                          perron_only=False, **options):
    """Fit scan 2 and continue the two fitted paths from their own endpoints."""
    duration = case.tau if horizon is None else horizon
    callbacks, metadata = _matched_paths(case, settings, duration, require_regime_a=require_regime_a,
                                        perron_only=perron_only)
    if callbacks is None:
        return {"elapsed_interval": [0., duration], "candidate_pairs": 0, "attempted": 0,
                "truncated": False, "rejected": {}, "duplicate_pairs": 0, "intersections": [], **metadata}
    options.setdefault("state_atol", _state_atol(settings))
    return {**find_async_intersections(*callbacks, duration, logits=True, **options), **metadata}


_TRACE_PARAMETERS = {
    "rho1": ("rho1", None), "rho2": ("rho2", None),
    "alpha1_0": ("alpha1", 0), "alpha1_1": ("alpha1", 1),
    "u0_0": ("u0", 0), "u0_1": ("u0", 1),
}


def _parameter(case, parameter, value=None):
    field, index = _TRACE_PARAMETERS[parameter]
    current = getattr(case, field)
    if value is None:
        return current if index is None else current[index]
    if index is not None:
        current = list(current)
        current[index] = value
        value = tuple(current)
    return case._replace(**{field: value})


def _nearby_intersection(case, settings, duration, previous, state_atol, require_regime_a):
    callbacks, metadata = _matched_paths(case, settings, duration, require_regime_a=require_regime_a)
    if callbacks is None:
        return None, metadata["screened"]
    _, physical, origins, gap, tangent = _trajectory_callbacks(*callbacks, logits=True)
    start = np.array([previous["t_u"], previous["t_v"]])
    window = .30*start
    times = _refine(np.maximum(0., start-window), np.minimum(duration, start+window), start,
                    gap, tangent, state_atol)
    event, reason = _verify(times, duration, physical, gap, tangent, origins, state_atol, 1e-7, 1e-4, 1e-8)
    if event is not None and event["scaled_det"]*previous["scaled_det"] > 0.:
        fields = ("alpha2", "scan2_logit_mismatch", "delta_rate", "regime_a", "monotone_cone")
        return {**event, **{key: metadata[key] for key in fields}}, None
    return None, reason or "changed_tangent_orientation"


def trace_branch(case, events, settings, parameter, target, duration, steps=12, state_atol=None, emit=None,
                 *, require_regime_a=False):
    """Follow one nearby crossing, retaining steps only when all solvers agree."""
    if not 1 <= len(settings) <= 2 or set(events) != set(settings) or steps < 1:
        raise ValueError("use one or two matching event/solver entries and positive steps")
    origin = current = _parameter(case, parameter)
    previous = events
    count = 0
    misses = Counter()
    sign_changes = []
    last_signed = dict.fromkeys(settings)
    step = step_max = (target-origin)/steps
    threshold = max(abs(step_max)/256., 1e-10)

    def resolved_sign(bounds):
        return 1 if bounds[0] > 0. else -1 if bounds[1] < 0. else 0

    for method, event in events.items():
        bound = event["clock_lag_bounds"]
        if resolved_sign(bound):
            last_signed[method] = origin, bound

    budget = 8*steps+20
    for _ in range(budget):
        if abs(target-current) <= max(_EPS*abs(target)*8., 1e-15):
            break
        value = target if abs(target-current) <= abs(step) else current+step
        varied = _parameter(case, parameter, value)
        trial = {}
        reason = None
        try:
            for method, controls in settings.items():
                event, reason = _nearby_intersection(varied, controls, duration, previous[method],
                                                     state_atol or _state_atol(controls), require_regime_a)
                if event is None:
                    break
                trial[method] = event
        except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            reason = str(exc)
        verified = len(trial) == len(settings) and (len(trial) == 1 or _solver_agreement(*trial.values()))
        if not verified:
            misses[reason or "solver_disagreement"] += 1
            step /= 2.
            if abs(step) < threshold:
                break
            continue
        for method, event in trial.items():
            latest = event["clock_lag_bounds"]
            earlier = last_signed[method]
            sign = resolved_sign(latest)
            if sign:
                if earlier is not None and sign != resolved_sign(earlier[1]):
                    sign_changes.append({"method": method, "parameters": [earlier[0], value],
                                         "lag_bounds": [earlier[1], latest]})
                last_signed[method] = value, latest
        current, previous = value, trial
        count += 1
        if emit is not None:
            emit({"kind": "trace", "parameter": parameter, "value": value, "target": target,
                  "case": varied._asdict(), "events": trial})
        step = math.copysign(min(abs(step_max), 1.25*abs(step)), step_max)
    else:
        misses["trace_attempt_budget"] += 1
    reached = bool(abs(target-current) <= max(_EPS*abs(target)*8., 1e-15))
    return {"kind": "trace_summary", "parameter": parameter, "target": target, "case": case._asdict(),
            "initial": origin, "last": current, "reached_target": reached,
            "accepted_steps": count, "failed_steps": dict(misses), "clock_sign_changes": sign_changes,
            "last_events": previous}


def _survey_cases(seed, random_count, selectors, explicit):
    from falsify_k2_cases import AttackCase, iter_cases
    from falsify_k2_two_rho import extra_cases

    level_return = AttackCase("level-return", .0025, .0077, (6., .32), (.05, .18), 11.)
    cases = {case.name: case for case in (*iter_cases(seed, random_count), *extra_cases(), level_return)}
    custom = [AttackCase(**json.loads(raw)) for raw in explicit]
    cases.update((case.name, case) for case in custom)
    if selectors:
        return [cases[name] for name in dict.fromkeys(selectors)]
    if explicit:
        return custom
    priority = ("complementary-fast-reversal", "complementary-late-reversal", "complementary-stiff",
                "pairing", "level-return", "asymmetric", "parallel-jump", "parallel-reflected",
                "rank-reversal-before-match", "rank-reversal-after-match", "triple-forcing")
    return [cases[name] for name in priority] + [
        case for name, case in cases.items() if name.startswith(("moderate-", "interior-"))
    ]


def _regime_cases(seed, count):
    from falsify_k2_cases import AttackCase

    fixed = [
        AttackCase("parallel-jump", .2, .5, (.75, -.28), (.7, .2), 18.),
        AttackCase("parallel-reflected", .2, .5, (-.75, .28), (.3, .8), 18.),
        AttackCase("regime-growth", .1, .15, (.8, .3), (.2, .65), 18.),
        AttackCase("regime-decay", .1, .15, (-.8, -.3), (.8, .35), 18.),
    ]
    rng = random.Random(seed)
    for i in range(count-len(fixed)):
        name = f"regime-a-{i:02d}"
        if i % 3 == 0:
            r, s = rng.uniform(.13, .27), rng.uniform(.35, .65)
            a = rng.uniform(.56, .94), rng.uniform(-.42, -.10)
            start = rng.uniform(.58, .80), rng.uniform(.12, .35)
        else:
            r = math.exp(rng.uniform(math.log(.03), math.log(1.4)))
            s = min(4., r*math.exp(rng.uniform(.15, 1.3)))
            slow = rng.uniform(.15, .85)
            a = slow+rng.uniform(.1, 1.25), slow
            start = rng.uniform(.13, .39), rng.uniform(.49, .78)
        if i % 2 == 1:
            a, start = tuple(-value for value in a), tuple(1.-value for value in start)
        fixed.append(AttackCase(name, r, s, a, start, 18.))
    return fixed[:count]


def _cross_checked(rows):
    if len(rows) != 2 or any("error" in row for row in rows):
        return []
    verified = []
    for a in rows[0]["intersections"]:
        for b in rows[1]["intersections"]:
            if _solver_agreement(a, b):
                verified.append({row["method"]: event for row, event in zip(rows, (a, b))})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", default=[], help="exact case selector, repeatable")
    parser.add_argument("--case", action="append", default=[], help="JSON AttackCase, repeatable")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--random-count", type=int, default=0, help="add seeded interior cases")
    parser.add_argument("--horizon", type=float, help="override the elapsed horizon for each case")
    parser.add_argument("--method", choices=("both", "DOP853", "Radau"), default="both")
    parser.add_argument("--rtol", type=float, help="override both solvers' relative tolerance")
    parser.add_argument("--atol", type=float, help="override both solvers' absolute tolerance")
    parser.add_argument("--state-atol", type=float, help="physical error budget for event checks")
    parser.add_argument("--regime-a", action="store_true", help="require same-sign delta and aligned monotone tails")
    parser.add_argument("--regime-a-count", type=int, default=0, help="replace default cases with a bounded Regime A scout")
    parser.add_argument("--perron-only", action="store_true", help="solve tails only for the stable-wall slope predictor")
    parser.add_argument("--trace-parameter", choices=tuple(_TRACE_PARAMETERS))
    parser.add_argument("--trace-to", type=float, action="append", default=[])
    parser.add_argument("--trace-steps", type=int, default=12, help="nominal continuation steps per target")
    args = parser.parse_args()
    if args.samples < 4 or min(args.random_count, args.regime_a_count) < 0 or (
            args.horizon is not None and (not math.isfinite(args.horizon) or args.horizon <= 0.)):
        parser.error("use at least four samples, nonnegative counts, and a positive finite horizon")
    if (args.rtol is not None and not 0. < args.rtol <= 1e-12
            or args.atol is not None and not 0. < args.atol <= 1e-14
            or args.state_atol is not None and not 0. < args.state_atol < .5):
        parser.error("use positive solver tolerances at most 1e-12/1e-14 and state-atol below 0.5")
    if (bool(args.trace_parameter) != bool(args.trace_to) or args.trace_steps < 1
            or not all(map(math.isfinite, args.trace_to))):
        parser.error("trace requires --trace-parameter, finite --trace-to values and positive --trace-steps")
    try:
        cases = _survey_cases(args.seed, args.random_count, args.only, args.case)
    except KeyError as exc:
        parser.error(f"unknown case {exc}")
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid case: {exc}")
    if args.regime_a_count:
        if args.only or args.case:
            parser.error("regime-a-count replaces the case selectors and custom cases")
        cases = _regime_cases(args.seed, args.regime_a_count)

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    tolerances = {"DOP853": (1e-12, 1e-14), "Radau": (1e-13, 1e-15)}
    methods = tuple(tolerances) if args.method == "both" else (args.method,)
    controls = {
        method: SolverSettings(args.rtol or tolerances[method][0], args.atol or tolerances[method][1], method)
        for method in methods
    }
    counts = Counter()
    rejects = Counter()
    best = None
    best_off_clock = None
    for case in cases:
        rows = []
        for method, settings in controls.items():
            options = {} if args.state_atol is None else {"state_atol": args.state_atol}
            try:
                row = matched_intersections(case, settings, horizon=args.horizon, samples=args.samples,
                                            require_regime_a=args.regime_a or bool(args.regime_a_count),
                                            perron_only=args.perron_only, **options)
            except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                row = {"case": case._asdict(), "error": str(exc)}
                counts["failed"] += 1
            else:
                counts["screened" if "screened" in row else "successful"] += 1
                counts["fitted_regime_a_monotone"] += bool(row["regime_a"] and row["monotone_cone"])
                counts["perron_predictions"] += row["perron_return_prediction"]
                counts["candidate_pairs"] += row["candidate_pairs"]
                counts["attempted"] += row["attempted"]
                counts["intersections"] += len(row["intersections"])
                counts["truncated"] += row["truncated"]
                rejects.update(row["rejected"])
            row.update(kind="case", method=method, rtol=settings.rtol, atol=settings.atol)
            rows.append(row)
            emit(row)
        verified = _cross_checked(rows)
        counts["cross_checked"] += len(verified)
        if len(methods) == 1 and "error" not in rows[0]:
            verified = [{methods[0]: event} for event in rows[0]["intersections"]]
        for events in verified:
            lag = max(abs(event["clock_lag"]) for event in events.values())
            witness = {"case": case._asdict(), "events": events, "max_abs_lag": lag,
                       "fitted_alpha2": {row["method"]: row["alpha2"] for row in rows},
                       "scan2_logit_mismatch": {row["method"]: row["scan2_logit_mismatch"] for row in rows}}
            if best is None or lag < best["max_abs_lag"]:
                best = witness
            if all(event["clock_relation"] == "off_clock" for event in events.values()):
                if best_off_clock is None or lag < best_off_clock["max_abs_lag"]:
                    best_off_clock = witness
    emit({"kind": "summary", "seed": args.seed, "samples": args.samples, "horizon": args.horizon,
          "cases": len(cases), "methods": methods, "counts": dict(counts), "rejected": dict(rejects),
          "best": best, "best_off_clock": best_off_clock})
    if args.trace_to:
        if best_off_clock is None:
            emit({"kind": "trace_summary", "status": "no_off_clock_seed"})
            return
        case = next(case for case in cases if case.name == best_off_clock["case"]["name"])
        duration = case.tau if args.horizon is None else args.horizon
        for target in args.trace_to:
            emit(trace_branch(case, best_off_clock["events"], controls, args.trace_parameter,
                              target, duration, args.trace_steps, args.state_atol, emit,
                              require_regime_a=args.regime_a or bool(args.regime_a_count)))


if __name__ == "__main__":
    main()
