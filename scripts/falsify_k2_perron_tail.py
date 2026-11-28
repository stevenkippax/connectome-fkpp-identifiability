"""Search stable-wall Perron charts along fitted two-scan branches.

A crossing of eigenvalue and eigenvector ratio is an asymptotic candidate.
The scalar amplitude still depends on the trajectory. Candidate replays refit
both original scans, preserve the logit difference, and estimate amplitudes
from the two original initial-value problems at increasing elapsed times.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, initial_velocity, logit,
    shoot_alpha, solve_flow, solve_pair_tail,
)
from falsify_k2_scan_curve import Scans, cases, chord_candidates, fit_scout
from falsify_k2_search import ScoutFailure
from falsify_k2_two_rho import emit

STABILITY_FLOOR = .025
METHODS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
FAILURES = (ScoutFailure, NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


def perron_point(rho, alpha, slope=None, *, reflected=False):
    """Return (Perron eigenvalue, log eigenvector ratio), optionally differentiated."""
    a = np.asarray(alpha) * (-1 if reflected else 1)
    mean, contrast = (a[0]+a[1])/2, (a[0]-a[1])/2
    h = math.hypot(rho, contrast)
    point = np.array([mean + contrast**2/(h+rho), math.asinh(contrast/rho)])
    if slope is None:
        return point, None
    da = np.asarray(slope) * (-1 if reflected else 1)
    dm, dd = (da[0]+da[1])/2, (da[0]-da[1])/2
    tangent = np.array([dm + (contrast*dd - contrast**2/(h+rho))/h,
                        (rho*dd-contrast)/(rho*h)])
    return point, tangent


def directions(vectors):
    kept = np.linalg.norm(vectors, axis=1) > 1e-10
    if not np.any(kept):
        return {"covering_degrees": 0., "span_degrees": 0., "signed_turn_degrees": 0., "resolved": 0}
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    used = np.sort(angles[kept])
    covering = 2*math.pi - np.max(np.diff(np.r_[used, used[0]+2*math.pi]))
    indices = np.flatnonzero(kept)
    blocks = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    turns = [np.unwrap(angles[indices]) for indices in blocks]
    signed_turn = max((turn[-1]-turn[0] for turn in turns), key=abs)
    return {"covering_degrees": float(np.degrees(covering)),
            "span_degrees": float(np.degrees(max(np.ptp(turn) for turn in turns))),
            "signed_turn_degrees": float(np.degrees(signed_turn)), "resolved": int(sum(kept))}


def stable_segments(rhos, shots, reflected, stability_floor):
    """Split the sampled fit branch at failed shots and unresolved wall stability."""
    current = []
    for rho, shot in zip(rhos, shots):
        if shot is not None:
            alpha, h = shot
            value, tangent = perron_point(rho, alpha, h, reflected=reflected)
            if value[0] < -stability_floor:
                current.append((rho, alpha, h, value, tangent))
                continue
        if current:
            yield current
            current = []
    if current:
        yield current


def _fit(scans, rho, guess, settings):
    if settings is None:
        alpha, h = fit_scout(scans, rho, guess)
        return alpha, h, None
    match = shoot_alpha(rho, logit(scans.start), logit(scans.target), guess, settings)
    return match.alpha, branch_derivative(match.flow), float(np.max(np.abs(match.residual)))


def _solve_crossing(scans, rhos, alphas, ids, bounds, guess, reflected, floor, scale, settings):
    cache = {}

    def evaluate(rates):
        key = tuple(rates)
        if key not in cache:
            fits, values, tangents, mismatches = [], [], [], []
            for rho, i in zip(rates, ids):
                fraction = (rho-rhos[i])/(rhos[i+1]-rhos[i])
                seed = alphas[i] + fraction*(alphas[i+1]-alphas[i])
                alpha, h, defect = _fit(scans, rho, seed, settings)
                point, tangent = perron_point(rho, alpha, h, reflected=reflected)
                fits.append(alpha)
                values.append(point)
                tangents.append(tangent)
                mismatches.append(defect)
            cache[key] = (np.array(values), np.array(tangents), fits, mismatches)
        values, tangents, fits, mismatches = cache[key]
        jac = np.column_stack((-tangents[0], tangents[1]))
        return values, jac, fits, mismatches

    root = least_squares(lambda x: (evaluate(x)[0][1]-evaluate(x)[0][0])/scale,
                         guess, jac=lambda x: evaluate(x)[1]/scale[:, None],
                         bounds=tuple(bounds.T), ftol=None, gtol=None, xtol=4e-13, max_nfev=35)
    values, jac, fits, mismatches = evaluate(root.x)
    residual = values[1]-values[0]
    det = float(np.linalg.det(jac))
    jacobian_scale = float(np.prod(np.linalg.norm(jac, axis=0)))
    signed_angle = det/jacobian_scale if jacobian_scale else 0.
    fraction_interior = float(np.min(np.minimum(root.x-bounds[:, 0], bounds[:, 1]-root.x)
                                     /np.ptp(bounds, axis=1)))
    z0 = logit(scans.start)
    speed = [float(np.linalg.norm(initial_velocity(rho, alpha, z0))) for rho, alpha in zip(root.x, fits)]
    confirmed = bool(
        max(abs(residual)) < 2e-9 and np.all(values[:, 0] < -floor) and abs(signed_angle) > 1e-5
        and min(speed) > 1e-8 and fraction_interior > 1e-6
        and root.x[1]-root.x[0] > 1e-5*max(1., root.x[1])
    )
    return {"method": "state scout" if settings is None else settings.method, "rates": root.x,
            "alphas": fits, "points": values, "residual": residual, "normalized_det": signed_angle,
            "interior_fraction": fraction_interior, "initial_speeds": speed,
            "scan2_max_logit_defects": mismatches, "confirmed": confirmed}


def _amplitude(z, tau, point, reflected):
    wall = -np.logaddexp(0., z if reflected else -z)
    k_ratio = point[1]
    log_k = -np.logaddexp(0., np.array([-k_ratio, k_ratio]))
    return wall - point[0]*tau - log_k


def replay_tails(scans, candidate, reflected, settings):
    """Check the at-scan reset, original flows, and their asymptotic amplitudes."""
    rhos, alphas, points = candidate["rates"], candidate["alphas"], candidate["points"]
    decay = min(-p[0] for p in points)
    eigengap = min(2*math.hypot(rho, (a[0]-a[1])/2) for rho, a in zip(rhos, alphas))
    horizon_times = [min(1000., amount/rate) for amount in (3., 8., 14.) for rate in (decay, eigengap)]
    times = sorted(set([1., 4., 16., 64., *horizon_times]))
    z0, z1 = logit(scans.start), logit(scans.target)
    pair = solve_pair_tail(rhos[0], alphas[0], rhos[1], alphas[1], z1, times[-1], settings, dense_output=True)
    direct = [solve_flow(rho, alpha, z0, 1.+times[-1], settings, dense_output=True)
              for rho, alpha in zip(rhos, alphas)]
    rows = []
    for tau in times:
        zs = [path.at(1.+tau) for path in direct]
        amplitudes = [_amplitude(z, tau, point, reflected) for z, point in zip(zs, points)]
        rows.append({
            "tau": tau, "reset_logit_gap": pair.logit_difference_at(tau),
            "original_logit_gap": zs[1]-zs[0], "original_logits": zs,
            "log_amplitudes": amplitudes,
            "amplitude_coordinate_spreads": [float(np.ptp(a)) for a in amplitudes],
            "amplitude_log_difference": float(np.mean(amplitudes[1]-amplitudes[0])),
            "decay_times_elapsed": decay*tau, "eigengap_times_elapsed": eigengap*tau,
        })
    return rows


def _crossings(scans, segment, reflected, floor):
    rhos, alphas, _, points, tangents = map(np.asarray, zip(*segment))
    scale = np.maximum(np.ptp(points, axis=0), [1e-5, 1e-5])
    chords = []
    for ids, bounds, guess in chord_candidates(rhos, points/scale):
        item = {"bounds": bounds, "guess": guess, "replays": []}
        try:
            scout = _solve_crossing(scans, rhos, alphas, ids, bounds, guess, reflected, floor, scale, None)
            item["scout"] = scout
        except FAILURES as error:
            item["scout_error"] = str(error)
            chords.append(item)
            continue
        if scout["confirmed"]:
            for settings in METHODS:
                try:
                    fit = _solve_crossing(scans, rhos, alphas, ids, bounds, scout["rates"],
                                          reflected, floor, scale, settings)
                except FAILURES as error:
                    item["replays"].append({"method": settings.method, "error": str(error), "confirmed": False})
                    continue
                if fit["confirmed"]:
                    try:
                        fit["tails"] = replay_tails(scans, fit, reflected, settings)
                    except FAILURES as error:
                        fit["tail_error"] = str(error)
                item["replays"].append(fit)
        item["confirmed"] = len(item["replays"]) == len(METHODS) and all(
            row["confirmed"] for row in item["replays"]
        )
        chords.append(item)
    return {
        "wall": "high" if reflected else "low",
        "rates": rhos, "alphas": alphas, "perron_points": points, "tangents": tangents,
        "raw_tangents": directions(tangents),
        "scaled_tangents": directions(tangents/scale),
        "scaled_secants": directions(np.diff(points/scale, axis=0)),
        "chords": chords,
    }


def trace(scans, rhos, stability_floor=STABILITY_FLOOR):
    rhos = np.asarray(rhos, dtype=float)
    if len(rhos) < 4 or not np.all(np.isfinite(rhos)) or rhos[0] < .001 or rhos[-1] > 1000 or np.any(np.diff(rhos) <= 0):
        raise ValueError("use at least four increasing rates in [.001, 1000]")
    if not math.isfinite(stability_floor) or stability_floor <= 0:
        raise ValueError("stability floor must be positive and finite")
    start, target = np.asarray(scans.start), np.asarray(scans.target)
    row = {"kind": "chart", "name": scans.name, "start": scans.start, "target": scans.target,
           "rate_count": len(rhos), "stability_floor": stability_floor, "segments": [], "fit_failures": []}
    if np.linalg.norm(target-start) < 1e-6 or abs(start[0]-start[1])+abs(target[0]-target[1]) < 1e-6:
        return {**row, "error": "near-identical scans or nearly homogeneous scans"}
    baseline = logit(target)-logit(start)
    previous = None
    shots = []
    for rho in rhos:
        base = baseline if previous is None else previous[1]
        guess = base if previous is None else base+(rho-previous[0])*previous[2]
        try:
            alpha, h = fit_scout(scans, rho, guess)
        except FAILURES as first:
            try:
                if np.array_equal(guess, base):
                    raise first
                alpha, h = fit_scout(scans, rho, base)
            except FAILURES as error:
                row["fit_failures"].append({"rho": rho, "error": str(error)})
                shots.append(None)
                previous = None
                continue
        previous = rho, alpha, h
        shots.append((alpha, h))
    row["fits"] = sum(shot is not None for shot in shots)
    row["segments"] = [_crossings(scans, seg, reflect, stability_floor) for reflect in (False, True)
                       for seg in stable_segments(rhos, shots, reflect, stability_floor)]
    return row


def replay_rank(scans, segment, floor):
    """Independently check the tangent ranks on the same stable sampled segments."""
    checks = []
    reflected = segment["wall"] == "high"
    for settings in METHODS:
        try:
            values, tangents, defects = [], [], []
            for rho, guess in zip(segment["rates"], segment["alphas"]):
                alpha, derivative, defect = _fit(scans, rho, guess, settings)
                point, tangent = perron_point(rho, alpha, derivative, reflected=reflected)
                if point[0] >= -floor:
                    raise NumericalError("independent fit left the stable wall chart")
                values.append(point)
                tangents.append(tangent)
                defects.append(defect)
            points, tangents = np.asarray(values), np.asarray(tangents)
            scale = np.maximum(np.ptp(points, axis=0), [1e-5, 1e-5])
            checks.append({"method": settings.method, "points": points,
                           "raw_tangents": directions(tangents), "scaled_tangents": directions(tangents/scale),
                           "max_scan2_logit_defect": max(defects)})
        except FAILURES as error:
            checks.append({"method": settings.method, "error": str(error)})
    return checks


def scout_cases(seed, count):
    yield from cases(seed, count//2)
    rng = np.random.default_rng(seed + 1)
    for i in range(count-count//2):
        z0 = rng.uniform(-3, 3, 2)
        drift = rng.uniform(.16, 1.8)
        z1 = z0 + (-1 if i % 2 == 0 else 1)*drift + rng.uniform(-.8, .8, 2)
        yield Scans(f"wall-biased-{i:04d}", tuple(expit(z0)), tuple(expit(z1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--rho-count", type=int, default=34)
    parser.add_argument("--rho-max", type=float, default=12.)
    parser.add_argument("--floor", type=float, default=STABILITY_FLOOR)
    parser.add_argument("--rank-replays", type=int, default=2)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if (args.count < 0 or args.rho_count < 4 or not .001 < args.rho_max <= 1000
            or args.rank_replays < 0 or not args.floor > 0):
        parser.error("invalid counts, rates, or stability floor")
    rhos = np.geomspace(.001, args.rho_max, args.rho_count)
    ranked = []
    for scans in scout_cases(args.seed, args.count):
        if args.only and scans.name not in args.only:
            continue
        row = trace(scans, rhos, args.floor)
        emit(row)
        for seg in row["segments"]:
            if len(seg["rates"]) >= 4:
                ranked.append((scans, seg))
    winners = {}
    rankings = (("raw_tangents", "covering_degrees"), ("scaled_tangents", "covering_degrees"),
                ("scaled_tangents", "signed_turn_degrees"))
    for chart, metric in rankings:
        ordered = sorted(ranked, reverse=True, key=lambda pair: abs(pair[1][chart][metric]))
        for scans, seg in ordered[:args.rank_replays]:
            key = scans.name, seg["wall"], seg["rates"][0], seg["rates"][-1]
            _, _, reasons = winners.setdefault(key, (scans, seg, []))
            reasons.append([chart, metric])
    for scans, seg, reasons in winners.values():
        emit({"kind": "rank_replay", "name": scans.name, "start": scans.start, "target": scans.target,
              "wall": seg["wall"], "rates": seg["rates"], "ranked_by": reasons,
              "scout_raw_tangents": seg["raw_tangents"], "scout_scaled_tangents": seg["scaled_tangents"],
              "replays": replay_rank(scans, seg, args.floor)})


if __name__ == "__main__":
    main()
