"""Find self-intersections of the fixed-two-scan prediction curve as rho varies.

Each chart fixes the states at times 0 and 1. A transverse self-intersection
of rho -> z(1+tau) is a candidate for a third match at known time. Chords
only nominate boxes. Each nomination is re-shot and traces its two original
initial-value problems with independent ODE methods.
"""

import argparse
from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.integrate import ode
from scipy.optimize import least_squares
from scipy.special import expit

from falsify_k2_flow import (
    NumericalError,
    SolverSettings,
    branch_derivative,
    initial_velocity,
    logit,
    shoot_alpha,
    sigmoid_difference,
    solve_constrained,
    solve_flow,
)
from falsify_k2_search import ScoutFailure, solve_to_match
from falsify_k2_two_rho import emit


@dataclass(frozen=True)
class Scans:
    name: str
    start: tuple
    target: tuple


def fit_scout(scans, rho, guess):
    alpha = np.array(guess)
    if np.max(abs(alpha)) > 50:
        raise ScoutFailure("predicted fit outside the growth-rate box")
    for _ in range(10):
        state, dr, da = solve_to_match(rho, alpha, scans.start)
        residual = state - scans.target
        if np.max(abs(residual)) < 3e-14:
            return alpha, np.linalg.solve(da, -dr)
        alpha = alpha - np.linalg.solve(da, residual)
        if np.max(abs(alpha)) > 50:
            raise ScoutFailure("shot left the growth-rate box")
    raise ScoutFailure("scan 2 failed to converge")


def predict(rho, alpha, start_z, times):
    # logit mean and half-difference. This expression for (f0+f1)/2
    # preserves a small mean drift near the uniform diagonal.
    def rhs(t, state):
        mean, contrast = state
        ch, sh = math.cosh(contrast), math.sinh(contrast)
        # Divide numerator and denominator by cosh(mean) before evaluation.
        e = math.exp(-abs(mean))
        sech = 2 * e / (1 + e * e)
        denominator = 1 + ch * sech
        f_mean = 2 * math.tanh(mean) * sh * sh / denominator
        f_contrast = 2 * sh * (sech + ch) / denominator
        return np.array([mean_rate - rho * f_mean, contrast_rate - rho * f_contrast])

    mean_rate, contrast_rate = np.mean(alpha), (alpha[0] - alpha[1]) / 2
    integrator = ode(rhs).set_integrator("dop853", rtol=1e-12, atol=1e-14, nsteps=6000)
    integrator.set_initial_value([np.mean(start_z), (start_z[0] - start_z[1]) / 2], 0.0)
    points = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for tau in times:
            mean, contrast = integrator.integrate(tau)
            if not integrator.successful() or not np.isfinite([mean, contrast]).all():
                raise ScoutFailure("DOP853 failed in the scan-3 chart")
            points.append([mean + contrast, mean - contrast])
    return np.array(points)


def determinant(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def chord_candidates(rhos, points):
    """Return transverse intersections of chords with disjoint rate ranges."""
    directions = np.diff(points, axis=0)
    i, j = np.triu_indices(len(directions), 2)
    di, dj = directions[i], directions[j]
    separation = points[j] - points[i]
    volume = determinant(di, dj)
    scales = np.linalg.norm(di, axis=1) * np.linalg.norm(dj, axis=1)
    eligible = (np.abs(volume) > 1e-7 * scales) & (scales > 1e-21)
    frac1 = np.divide(
        determinant(separation, dj), volume, where=eligible, out=np.zeros_like(volume)
    )
    frac2 = np.divide(
        determinant(separation, di), volume, where=eligible, out=np.zeros_like(volume)
    )
    valid = eligible & (frac1 > 0) & (frac1 < 1) & (frac2 > 0) & (frac2 < 1)
    candidates = []
    for k in np.flatnonzero(valid):
        ids = np.array([i[k], j[k]])
        pairs = np.array([rhos[ids], rhos[ids + 1]]).T
        guess = pairs[:, 0] + (pairs[:, 1] - pairs[:, 0]) * [frac1[k], frac2[k]]
        candidates.append((ids, pairs, guess))
    return candidates


def verify(scans, tau, rates, alphas, ids, bounds, guess, settings):
    z0, z1 = logit(scans.start), logit(scans.target)

    def at(rho, i):
        fraction = (rho - rates[i]) / (rates[i + 1] - rates[i])
        seed = alphas[i] + fraction * (alphas[i + 1] - alphas[i])
        fit = shoot_alpha(rho, z0, z1, seed, settings)
        tail = solve_constrained(rho, fit.alpha, z1, branch_derivative(fit.flow), tau, settings)
        return tail.z, tail.sensitivity[:, 0], fit

    cache = {}

    def pair(params):
        key = tuple(params)
        if key not in cache:
            left, right = (at(rho, idx) for rho, idx in zip(params, ids))
            cache[key] = (
                right[0] - left[0],
                np.column_stack((-left[1], right[1])),
                [left[2], right[2]],
            )
        return cache[key]

    fit = least_squares(
        lambda x: pair(x)[0],
        guess,
        jac=lambda x: pair(x)[1],
        bounds=tuple(bounds.T),
        ftol=None,
        xtol=3e-14,
        gtol=None,
        max_nfev=45,
    )
    residual, jac, shots = pair(fit.x)
    direct = [solve_flow(rho, shot.alpha, z0, 1 + tau, settings) for rho, shot in zip(fit.x, shots)]
    direct_gap = direct[1].z - direct[0].z
    speeds = [
        float(np.linalg.norm(initial_velocity(rho, s.alpha, z0))) for rho, s in zip(fit.x, shots)
    ]
    signed_det = float(np.linalg.det(jac))
    scale = float(np.prod(np.linalg.norm(jac, axis=0)))
    # Independent root candidates require an interior, well-conditioned zero.
    boundary_distance = np.min(
        np.minimum(fit.x - bounds[:, 0], bounds[:, 1] - fit.x) / np.ptp(bounds, axis=1)
    )
    trusted = bool(
        np.max(abs(direct_gap)) < 2e-9
        and np.max(abs(residual)) < 2e-10
        and min(speeds) > 1e-8
        and boundary_distance > 1e-6
        and scale > 0
        and abs(signed_det) > 1e-4 * scale
        and abs(scans.start[0] - scans.start[1]) + abs(shots[0].alpha[0] - shots[0].alpha[1]) > 1e-8
    )
    return dict(
        method=settings.method,
        rhos=fit.x,
        alphas=[s.alpha for s in shots],
        scan2_max_logit_defects=[np.max(abs(s.residual)) for s in shots],
        gap=residual,
        independent_logit_gap=direct_gap,
        independent_state_gap=sigmoid_difference(direct[1].z, direct[0].z),
        velocity=speeds,
        jacobian=jac,
        det=signed_det,
        normalized_det=signed_det / scale if scale else None,
        interior_fraction=boundary_distance,
        candidate=trusted,
    )


def trace(scans, rhos, times):
    start_z, target_z = logit(scans.start), logit(scans.target)
    alpha = target_z - start_z
    last = 0.0
    derivative = np.zeros(2)
    shots, points = [], []
    stop = None
    for rho in rhos:
        try:
            alpha, derivative = fit_scout(scans, rho, alpha + (rho - last) * derivative)
            prediction = predict(rho, alpha, target_z, times)
        except (ScoutFailure, OverflowError, FloatingPointError, np.linalg.LinAlgError) as exc:
            stop = str(exc)
            break
        last = rho
        points.append(prediction)
        shots.append(alpha)
    accepted = len(points)
    row = dict(
        name=scans.name,
        start=scans.start,
        target=scans.target,
        rhos=rhos[:accepted],
        stop=stop,
        taus=times,
        curves=[],
        chord_boxes=0,
        confirmed=[],
    )
    if accepted < 3:
        return row
    rates = np.array(rhos[:accepted])
    for tau, curve in zip(times, np.transpose(points, (1, 0, 2))):
        tangent = np.diff(curve, axis=0)
        tangent = tangent[np.linalg.norm(tangent, axis=1) > 3e-10]
        angles = np.arctan2(tangent[:, 1], tangent[:, 0]) if len(tangent) else np.array([0.0])
        directions = np.sort(angles)
        max_empty_arc = np.max(np.diff(np.r_[directions, directions[0] + 2 * np.pi]))
        # The complement of the largest empty arc is the smallest arc containing
        # all resolved secants. Above 180 degrees, no linear projection orders them.
        covering_arc = 360 - np.rad2deg(max_empty_arc)
        z_radius = np.linalg.norm(curve - target_z, axis=1)
        u_radius = np.linalg.norm(expit(curve) - scans.target, axis=1)
        intersections = chord_candidates(rates, curve)
        row["curves"].append(
            dict(
                tau=tau,
                angle_span_deg=np.rad2deg(np.ptp(np.unwrap(angles))),
                covering_arc_deg=covering_arc,
                max_outward_logit_step=np.max(np.diff(z_radius)),
                max_outward_state_step=np.max(np.diff(u_radius)),
                chords=len(intersections),
            )
        )
        for ids, bounds, guess in intersections:
            row["chord_boxes"] += 1
            item = dict(tau=tau, bounds=bounds.tolist(), guess=guess.tolist(), replays=[])
            for settings in (
                SolverSettings(1e-12, 1e-14, "DOP853"),
                SolverSettings(1e-13, 1e-15, "Radau"),
            ):
                try:
                    item["replays"].append(
                        verify(scans, tau, rates, shots, ids, bounds, guess, settings)
                    )
                except (NumericalError, OverflowError, ValueError, np.linalg.LinAlgError) as exc:
                    item["replays"].append(dict(method=settings.method, error=str(exc)))
            row["confirmed"].append(item)
    return row


def projection_witness(settings):
    """Three signed secants that cannot all fit in a closed logit half-plane."""
    scans = Scans("projection", (0.94, 0.05), (0.033, 0.16))
    pairs = ((0.48, 0.55), (0.1, 0.12), (10.5, 12.0))
    tau = 50.0
    z0, z1 = logit(scans.start), logit(scans.target)
    items = []
    # A continuation through intermediate shots supplies well-scaled starting
    # estimates even when the bounded high-diffusion shot is near -50.
    grid = sorted(set([v for pair in pairs for v in pair] + list(np.geomspace(0.001, 12.0, 45))))
    alpha = z1 - z0
    derivative = np.zeros(2)
    last = 0.0
    endpoints = {}
    required = set(r for pair in pairs for r in pair)
    for rho in grid:
        alpha, derivative = fit_scout(scans, rho, alpha + (rho - last) * derivative)
        last = rho
        if rho in required:
            fit = shoot_alpha(rho, z0, z1, alpha, settings)
            predicted = solve_flow(rho, fit.alpha, z1, tau, settings).z
            original = solve_flow(rho, fit.alpha, z0, 1 + tau, settings).z
            endpoints[rho] = dict(
                alpha=fit.alpha,
                logit=predicted,
                unreset=original,
                scan2_max_defect=np.max(abs(fit.residual)),
            )
    vectors = []
    for low, high in pairs:
        left, right = endpoints[low], endpoints[high]
        change = right["logit"] - left["logit"]
        direct = right["unreset"] - left["unreset"]
        vectors.append(direct / np.linalg.norm(direct))
        items.append(
            dict(
                rhos=[low, high],
                left=left,
                right=right,
                logit_secant=change,
                original_secant=direct,
                angle_deg=np.rad2deg(np.arctan2(direct[1], direct[0])),
            )
        )
    gaps = np.diff(
        np.r_[np.sort([s["angle_deg"] for s in items]), min(s["angle_deg"] for s in items) + 360]
    )
    return dict(
        start=scans.start,
        target=scans.target,
        tau=tau,
        method=settings.method,
        secants=items,
        covering_arc_deg=360 - np.max(gaps),
        cyclic_determinants=[determinant(vectors[i], vectors[(i + 1) % 3]) for i in range(3)],
    )


def cases(seed, count):
    yield Scans("track-a-skew", (0.2, 0.6), (0.7, 0.5))
    yield Scans("signed-level", (0.05, 0.18), (0.9547281611610599, 0.23291235253852664))
    yield Scans("small-asymmetric", (0.01, 0.02), (0.04, 0.03))
    rng = np.random.default_rng(seed)
    for i in range(count):
        if i % 3 == 0:
            z0 = rng.uniform(-3.5, 3.5, 2)
            z1 = z0 + rng.uniform(-0.65, 0.65, 2)
        else:
            z0, z1 = rng.uniform(-4.5, 4.5, (2, 2))
        yield Scans(f"random-{i:04d}", tuple(expit(z0)), tuple(expit(z1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--rho-count", type=int, default=30)
    parser.add_argument("--rho-max", type=float, default=12.0)
    parser.add_argument(
        "--taus", type=float, nargs="+", default=[0.07, 0.25, 1.0, 2.0, 4.0, 8.0, 16.0]
    )
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument(
        "--projection-witness", action="store_true", help="independently replay three named secants"
    )
    args = parser.parse_args()
    if args.projection_witness:
        for settings in (
            SolverSettings(1e-12, 1e-14, "DOP853"),
            SolverSettings(1e-13, 1e-15, "Radau"),
        ):
            emit(projection_witness(settings))
        return
    if (
        args.rho_count < 4
        or not 0.001 < args.rho_max <= 1000
        or min(args.taus) < 0.001
        or max(args.taus) > 1000
    ):
        parser.error("invalid time or rate grid")
    rhos = np.geomspace(0.001, args.rho_max, args.rho_count)
    for scans in cases(args.seed, args.count):
        if not args.only or scans.name in args.only:
            emit(trace(scans, rhos, sorted(set(args.taus))))


if __name__ == "__main__":
    main()
