"""Test the maximum-delta logit gap and finite C6b along decreasing Regime A pairs."""

import argparse
from collections import Counter
import json
import math
import random

import numpy as np
from scipy.optimize import brentq, least_squares

from falsify_k2_async_intersections import matched_intersections
from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, f, f_and_jacobian, logit, sigmoid, sigmoid_difference, sigmoid_prime,
    solve_flow, solve_pair_tail,
)
from falsify_k2_max_pairing import products, zfield
from falsify_k2_two_interval import LEVEL_RETURN, shoot


_REGIME_SEEDS = (
    LEVEL_RETURN,
    AttackCase("parallel-jump", .2, .5, (.75, -.28), (.7, .2), .7),
    AttackCase("regime-a-15", .17547888270240236, .610846949612748,
               (-.8200660799064746, .22245347319900513), (.4118196202660086, .8596866209374964), 18.),
    AttackCase("return-neighborhood-194", .17829923879302936, .5102782270931469,
               (-.8568570183270084, .246846393313314), (.48504630876209576, .8889758343825696), 18.),
)
_TIME_FLOOR = .0001
_SIGN_FLOOR = 1e-9
UPWARD_POCKET = AttackCase("mixed-interior-066", .20698085790874357, .43624475269900187,
                          (-1.6924339242616044, 2.163859997355937), (.8880293188187148, .973394772619053), 1.)
_POCKET_SEEDS = (
    UPWARD_POCKET,
    AttackCase("mixed-interior-026", .035760910204478226, .13795766429942094,
               (-1.6375967601875545, 4.605405271772547), (.5630607795047189, .9645968414007916), 1.),
)


def candidates(seed, count):
    yield from _REGIME_SEEDS
    rng = random.Random(seed)
    for index in range(count):
        group = index % 4
        if group < 2:
            base = _REGIME_SEEDS[0 if group == 0 else 1+(index//4)%3]
            r = max(.001, base.rho1*math.exp(rng.uniform(-.65, .65)))
            s = r + (base.rho2-base.rho1)*math.exp(rng.uniform(-.8, .8))
            a = tuple(float(x)+rng.uniform(-.38, .38)*max(.5, abs(x)) for x in base.alpha1)
            x = sigmoid(logit(base.u0)+np.array([rng.uniform(-.9, .9), rng.uniform(-.9, .9)]))
            label = "level-perturb" if group == 0 else "mixed-perturb"
        else:
            r = math.exp(rng.uniform(math.log(.0015), math.log(1.5)))
            s = r*math.exp(rng.uniform(.12, 2.1))
            x = sigmoid(np.array([rng.uniform(-5.6, 4.4), rng.uniform(-4.2, 5.6)]))
            a = (-(rng.uniform(.14, 4.8)), rng.uniform(.09, 2.1) if group == 2 else -rng.uniform(.15, 4.4))
            label = "mixed-interior" if group == 2 else "decay"
        yield AttackCase(f"{label}-{index:03d}", r, s, a, tuple(map(float, x)), 1.)


def _async_neighborhood():
    for base in _REGIME_SEEDS[2:]:
        for axis in ("a0", "a1", "z0", "z1"):
            node = int(axis[-1])
            for offset in (-.42, -.24, -.1, .1, .24, .42):
                a, z = np.array(base.alpha1), logit(base.u0)
                (a if axis.startswith("a") else z)[node] += offset
                yield base._replace(name=f"async-{base.name}-{axis}-{offset:+.2f}", alpha1=tuple(a.tolist()),
                                    u0=tuple(sigmoid(z).tolist()))


def tune_pockets():
    settings = SolverSettings(1e-12, 1e-14, "DOP853")
    for base in (*_REGIME_SEEDS[2:], *_POCKET_SEEDS):
        r, s = base.rho1, base.rho2
        kappa = r/s
        a0 = np.array(base.alpha1)
        for target in (-.006, -.025, -.08):
            def residual(a):
                trial = base._replace(alpha1=tuple(a.tolist()))
                try:
                    match, shot, _, _ = shoot(trial, settings, False)
                except (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError):
                    return np.full(9, 12.)
                delta = kappa*shot.alpha-a
                diffusion = f(match.z)
                velocity_u, velocity_v = a-r*diffusion, shot.alpha-s*diffusion
                g = delta+(1.-kappa)*velocity_v
                # Keep the optimizer in the chosen particle-hole and node chart.
                guards = np.maximum(0., np.r_[.002-delta, .001+velocity_u, .001+velocity_v, .002-g[0]])
                return np.r_[delta[0]-delta[1]-.005, g[1]-target, 3.*guards]

            fit = least_squares(residual, a0, bounds=(a0-.9, a0+.9), max_nfev=20,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10)
            case = base._replace(name=f"pocket-target-{base.name}-{abs(target)}", alpha1=tuple(fit.x.tolist()))
            yield case, {"target_g_v1": target, "tuning_residual": fit.fun.tolist(), "tuning_evaluations": fit.nfev}


def _normalize(case, settings):
    first, shot, speed, heterogeneity = shoot(case, settings, False)
    a = np.array(case.alpha1)
    b = shot.alpha
    r, s = case.rho1, case.rho2
    delta = (r/s)*b-a
    meta = {"case": case._asdict(), "speed": float(speed), "heterogeneity": float(heterogeneity),
            "scan2_logit_defect": float(np.max(np.abs(shot.residual))), "delta_original": delta.tolist()}
    if np.min(np.abs(delta)) <= _SIGN_FLOOR or delta[0]*delta[1] <= 0.:
        return None, {**meta, "screened": "outside_strict_regime_a"}
    reflect = delta[0] < 0.
    direction = -1. if reflect else 1.
    order = (1, 0) if (direction*delta)[1] > (direction*delta)[0] else (0, 1)
    order_indices = list(order)
    a, b, delta, z1 = [direction*vector[order_indices] for vector in (a, b, delta, first.z)]
    start = [case.u0[i] if not reflect else 1.-case.u0[i] for i in order]
    normalized = case._replace(alpha1=tuple(a.tolist()), u0=tuple(start))
    velocity_u, velocity_v = a-r*f(z1), b-s*f(z1)
    g_v = delta+(1.-r/s)*velocity_v
    meta.update(normalized_case=normalized._asdict(), alpha2=b.tolist(), delta=delta.tolist(), reflected=bool(reflect),
                node_order=order, scan2_state=sigmoid(z1).tolist(), scan2_logit_velocity_u=velocity_u.tolist(),
                scan2_logit_velocity_v=velocity_v.tolist(), scan2_g_v=g_v.tolist(),
                scan2_target_pattern=bool(g_v[0] > _SIGN_FLOOR and g_v[1] < -_SIGN_FLOOR))
    if max(np.r_[velocity_u, velocity_v]) >= -_SIGN_FLOOR:
        return None, {**meta, "screened": "outside_strict_decreasing_cone"}
    return (normalized, a, b, delta, z1), meta


def _curves(case, a, b, z1, horizon, settings, unreset):
    r, s = case.rho1, case.rho2
    if unreset:
        z0 = logit(case.u0)
        u = solve_flow(r, a, z0, 1.+horizon, settings, dense_output=True)
        v = solve_flow(s, b, z0, 1.+horizon, settings, dense_output=True)

        def sample(t):
            zu, zv = u.at(1.+t), v.at(1.+t)
            return zu, zv, zv-zu, sigmoid_difference(zv, zu)

        return sample
    pair = solve_pair_tail(r, a, s, b, z1, horizon, settings, dense_output=True)

    def sample(t):
        zu, dz = pair.base_at(t), pair.logit_difference_at(t)
        return zu, zu+dz, dz, pair.difference_at(t)

    return sample


def _velocity_v(b, s, z):
    if z.ndim == 1:
        return b-s*f(z)
    return b[:, None]-s*np.column_stack([f(column) for column in z.T])


def _pocket(z, delta):
    p0, p1 = sigmoid_prime(z)
    contrast = sigmoid_difference(z[0], z[1])
    ratio = delta[0]/delta[1]
    positive = (ratio-1.)*(p1*p1+ratio*p0*p0)
    negative = ratio*contrast*contrast*(p0-p1)
    difference = positive-negative
    scale = np.abs(positive)+np.abs(negative)
    scaled = np.divide(difference, scale, out=np.zeros_like(difference), where=scale > 1e-290)
    return difference, scaled, (p0 > p1) & (scaled < -_SIGN_FLOOR)


def _event_controls(sample, a, b, delta, r, s, points):
    zu, zv, dz, occupancy = sample(points)
    du, dv = zfield(b-a, s-r, zu), zfield(b-a, s-r, zv)
    g = delta[:, None]+(1.-r/s)*_velocity_v(b, s, zv)
    determinant, scaled, inside = _pocket(zu, delta)
    p0, p1 = sigmoid_prime(zu)
    ratio = np.divide(p1, p0, out=np.full_like(p1, np.nan), where=p0 > 1e-290)
    return [{"tau": float(t), "g_v": g[:, k].tolist(), "logit_gap": dz[:, k].tolist(),
             "M_u": float(np.max(occupancy[:, k]*du[:, k])), "M_v": float(np.max(occupancy[:, k]*dv[:, k])),
             "pocket_D": float(determinant[k]), "pocket_D_scaled": float(scaled[k]), "in_pocket": bool(inside[k]),
             "p1_over_p0": float(ratio[k]) if np.isfinite(ratio[k]) else None,
             "wall_margin": float(np.min(sigmoid(-np.abs(np.r_[zu[:, k], zv[:, k]]))))}
            for k, t in enumerate(points)]


def _sign_brackets(values):
    groups = np.flatnonzero(np.abs(values) > _SIGN_FLOOR)
    return [(i, j) for i, j in zip(groups[:-1], groups[1:]) if values[i]*values[j] < 0.]


def _forcing_events(sample, a, b, delta, r, s, time, values):
    upward, downward = [], []

    def level(t):
        return delta[1]+(1.-r/s)*_velocity_v(b, s, sample(t)[1])[1]

    for i, j in _sign_brackets(values):
        left, right = float(time[i]), float(time[j])
        root = brentq(level, left, right, xtol=4e-14, rtol=9e-16)
        if root < _TIME_FLOOR:
            continue
        points = np.unique([max(_TIME_FLOOR, root*.5), max(_TIME_FLOOR, left), root, right,
                            min(float(time[-1]), 1.25*root)])
        controls = _event_controls(sample, a, b, delta, r, s, points)
        events = upward if values[i] < 0. else downward
        events.append({"tau": root, "bracket": [left, right], "g_v1_bracket": [float(values[i]), float(values[j])],
                       "in_pocket_at_root": next(row["in_pocket"] for row in controls if row["tau"] == root),
                       "controls": controls})
    return upward, downward


def _interior_endpoint(z, alpha, rho):
    def equation(logits):
        return alpha-rho*f(logits)

    fit = least_squares(equation, np.clip(z, -23., 23.), bounds=(-24., 24.), max_nfev=24,
                        jac=lambda logits: -rho*f_and_jacobian(logits)[1],
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    final = sigmoid(z)
    equilibrium = sigmoid(fit.x)
    residual = float(np.max(np.abs(fit.fun)))
    spectral = float(np.max(np.linalg.eigvals(-rho*f_and_jacobian(fit.x)[1]).real))
    wall = float(np.min(sigmoid(-np.abs(fit.x))))
    distance = float(np.max(np.abs(final-equilibrium)))
    resolved = residual < 1e-8 and spectral < -1e-8 and wall > 1e-6
    return {"stable_interior_fit": bool(resolved), "state": equilibrium.tolist(),
            "endpoint_distance_inf": distance, "spectral_abscissa": spectral, "logit_residual_inf": residual,
            "resolved_approach": bool(resolved and distance < .01 and min(final-equilibrium) > -1e-9)}


def _base_geometry(sample, time, zu, zv, a, b, r, s, upward):
    initial_rank, initial_sum = zu[0, 0]-zu[1, 0], np.sum(zu[:, 0])

    def rank(t, path):
        z = sample(t)[path]
        return z[0]-z[1]

    def crossing_times(fn, values):
        return [brentq(fn, time[i], time[j], xtol=4e-14, rtol=9e-16)
                for i, j in _sign_brackets(values)]

    qualifies = bool(initial_rank > _SIGN_FLOOR and initial_sum > _SIGN_FLOOR)
    answer = {"scan2_rank_positive_and_sum_above_one": qualifies}
    for path, logits, prefix in ((0, zu, ""), (1, zv, "other_")):
        answer[prefix+"rank_crossings"] = crossing_times(lambda t: rank(t, path), logits[0]-logits[1])
        answer[prefix+"sum_crossings"] = (
            crossing_times(lambda t: np.sum(sample(t)[path]), np.sum(logits, axis=0)) if qualifies else []
        )
    if answer["sum_crossings"] and upward:
        z, zv, _, _ = sample(time[-1])
        endpoints = [_interior_endpoint(z, a, r), _interior_endpoint(zv, b, s)]
        answer.update(interior_endpoints=endpoints,
                      both_resolved_approach=all(end["resolved_approach"] for end in endpoints))
    return answer


def _metric(time, occupancy, fields):
    raw_angles = [products(occupancy, field) for field in fields]
    raw, angle = (np.maximum.reduce(values) for values in zip(*raw_angles))
    index = int(np.argmin(angle))
    if not np.isfinite(angle[index]):
        return None
    return {"tau": float(time[index]), "maximum_product": float(raw[index]), "angle": float(angle[index]),
            "strict_negative_samples": int(np.sum((raw < 0.) & (angle < -1e-8)))}


def check(case, settings, *, horizon, samples, unreset=False):
    setup, row = _normalize(case, settings)
    if setup is None:
        return row
    normalized, a, b, delta, z1 = setup
    r, s = normalized.rho1, normalized.rho2
    sample = _curves(normalized, a, b, z1, horizon, settings, unreset)
    if unreset:
        _, zv_at_match, independent_gap, _ = sample(0.)
        row.update(scan2_independent_logit_defect=float(np.max(np.abs(independent_gap))),
                   scan2_independent_g_v=(delta+(1.-r/s)*_velocity_v(b, s, zv_at_match)).tolist())
    time = np.unique(np.r_[np.geomspace(_TIME_FLOOR, horizon, samples),
                           np.linspace(_TIME_FLOOR, min(horizon, 3.), samples//3), min(horizon, case.tau)])
    zu, zv, dz, occupancy = sample(time)
    du, dv = zfield(b-a, s-r, zu), zfield(b-a, s-r, zv)
    g = delta[:, None]+(1.-r/s)*_velocity_v(b, s, zv)
    scan2_u, scan2_v, _, _ = sample(0.)
    full_time = np.r_[0., time]
    events, downward = (_forcing_events(sample, a, b, delta, r, s,
                                      full_time, np.r_[row["scan2_g_v"][1], g[1]])
                        if row["scan2_g_v"][1] < -_SIGN_FLOOR else ([], []))
    geometry = _base_geometry(sample, full_time, np.column_stack((scan2_u, zu)),
                              np.column_stack((scan2_v, zv)), a, b, r, s, events)
    raw_min = int(np.argmin(dz[0]))
    scaled_min = int(np.argmin(dz[0]/time))
    event_min = min((control["logit_gap"][0] for event in events for control in event["controls"]), default=None)
    determinant, scaled, inside = _pocket(zu, delta)
    pocket = {"samples": int(np.count_nonzero(inside))}
    if pocket["samples"]:
        index = int(np.argmin(np.where(inside, scaled, np.inf)))
        lo_gap = np.flatnonzero(inside)[np.argmin(dz[0, inside])]
        pocket.update(tau=float(time[index]), D=float(determinant[index]), D_scaled=float(scaled[index]),
                      minimum_logit_gap0=[float(time[lo_gap]), float(dz[0, lo_gap])],
                      logit_gap0_at_worst_D=float(dz[0, index]),
                      first_sample=float(time[np.flatnonzero(inside)[0]]),
                      last_sample=float(time[np.flatnonzero(inside)[-1]]),
                      M_u=_metric(time[inside], occupancy[:, inside], [du[:, inside]]),
                      M_v=_metric(time[inside], occupancy[:, inside], [dv[:, inside]]),
                      either=_metric(time[inside], occupancy[:, inside], [du[:, inside], dv[:, inside]]))
    return {**row, "method": settings.method, "unreset": unreset, "post_interval": [_TIME_FLOOR, horizon],
            "upward_events": events, "downward_events": downward, "geometry": geometry,
            "event_gap0_min": event_min, "pocket": pocket,
            "post_gap0_min": [float(time[raw_min]), float(dz[0, raw_min])],
            "post_gap0_per_time_min": [float(time[scaled_min]), float(dz[0, scaled_min]/time[scaled_min])],
            "negative_gap0_samples": int(np.sum(dz[0] < -_SIGN_FLOOR)),
            "M_u": _metric(time, occupancy, [du]), "M_v": _metric(time, occupancy, [dv]),
            "either": _metric(time, occupancy, [du, dv])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--samples", type=int, default=144)
    parser.add_argument("--horizon", type=float, default=36.)
    parser.add_argument("--case", action="append", default=[], help="explicit JSON AttackCase")
    parser.add_argument("--c7b-neighborhood", action="store_true", help="add perturbations of confirmed off-clock pairs")
    parser.add_argument("--tune-pocket", action="store_true", help="fit scan-2 forcing targets on four fixed starter pairs")
    parser.add_argument("--replay", action="store_true", help="independently shoot and integrate from time zero")
    args = parser.parse_args()
    if args.count < 0 or args.samples < 9 or not _TIME_FLOOR < args.horizon < math.inf:
        parser.error("use nonnegative count, at least nine samples, and a finite positive post-scan horizon")
    if args.tune_pocket and (args.case or args.c7b_neighborhood):
        parser.error("select pocket tuning independently")
    cases = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else list(candidates(args.seed, args.count))
    if args.c7b_neighborhood:
        cases.extend(_async_neighborhood())

    def emit(row):
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)

    configs = (("DOP853", 1e-13, 1e-15), ("Radau", 1e-13, 1e-15)) if args.replay else (("DOP853", 1e-12, 1e-14),)
    counts = Counter()
    best = {}
    tested = tune_pockets() if args.tune_pocket else ((case, {}) for case in cases)
    for case, tuning in tested:
        for method, rtol, atol in configs:
            counts["attempted"] += 1
            settings = SolverSettings(rtol, atol, method)
            try:
                row = check(case, settings, horizon=args.horizon, samples=args.samples, unreset=args.replay)
            except (ValueError, ArithmeticError, NumericalError, np.linalg.LinAlgError) as exc:
                counts["failed"] += 1
                emit({"kind": "case", "case": case._asdict(), "method": method, "error": str(exc)})
                continue
            row.update(tuning)
            if tuning and row.get("upward_events") and row.get("pocket", {}).get("samples", 0):
                try:
                    geometry = matched_intersections(case, settings, horizon=args.horizon,
                                                     samples=max(128, args.samples//2))
                    row["geometric_events"] = geometry["intersections"]
                except (ValueError, ArithmeticError, NumericalError, np.linalg.LinAlgError) as exc:
                    row["geometric_error"] = str(exc)
            emit({"kind": "case", "method": method, "rtol": rtol, "atol": atol, **row})
            if "screened" in row:
                counts[row["screened"]] += 1
                continue
            counts["aligned_regime_a"] += 1
            counts["target_scan_pattern"] += row["scan2_target_pattern"]
            counts["target_pairs_with_upward_events"] += row["scan2_target_pattern"] and bool(row["upward_events"])
            counts["upward_events"] += len(row["upward_events"])
            counts["downward_recrossings"] += len(row["downward_events"])
            counts["upward_geometry_pairs"] += (
                bool(row["upward_events"]) and bool(row["geometry"]["sum_crossings"])
            )
            counts["upward_geometry_interior_pairs"] += row["geometry"].get("both_resolved_approach", False)
            pocket = row["pocket"]
            if pocket["samples"]:
                counts["pocket_pairs"] += 1
                counts["pocket_pairs_initial_g_v1_negative"] += row["scan2_g_v"][1] < -_SIGN_FLOOR
                counts["pocket_pairs_with_upward_events"] += bool(row["upward_events"])
                counts["target_pocket_pairs_with_upward_events"] += (
                    row["scan2_target_pattern"] and bool(row["upward_events"])
                )
                counts["upward_roots_in_pocket"] += sum(event["in_pocket_at_root"] for event in row["upward_events"])
                if row["upward_events"] and ("pocket_gap0" not in best or
                        pocket["minimum_logit_gap0"][1] < best["pocket_gap0"]["pocket"]["minimum_logit_gap0"][1]):
                    best["pocket_gap0"] = row
            if row["event_gap0_min"] is not None and row["scan2_target_pattern"]:
                if "event_gap0" not in best or row["event_gap0_min"] < best["event_gap0"]["event_gap0_min"]:
                    best["event_gap0"] = row
                counts["target_pairs_with_negative_gap0"] += bool(row["negative_gap0_samples"])
            for name in ("M_u", "M_v", "either"):
                if row[name] is not None:
                    counts[f"negative_{name}_pairs"] += bool(row[name]["strict_negative_samples"])
                    if name not in best or row[name]["angle"] < best[name][name]["angle"]:
                        best[name] = row
    emit({"kind": "summary", "seed": args.seed, "samples": args.samples,
          "horizon": args.horizon, "counts": dict(counts), "best": best})


if __name__ == "__main__":
    main()
