"""Look for a prior synchronous meeting before an imposed tangent K2 contact.

The physical states and forward velocities coincide at x_star at time 0.
The reverse elapsed time ell is rescaled to one scan interval. No shooting
is used to impose the terminal contact or to find the candidate predecessor.
"""

from __future__ import annotations

import argparse
from collections import Counter
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_predecessor import Backward, DOP, FAILURES, RADAU, WALL, drift, laplace, root_event, scan
from falsify_k2_two_rho import emit


RHO_MIN, RHO_MAX, ALPHA_MAX = .001, 1000., 50.
SPEED_FLOOR = 1e-8
HESSIAN_LAPLACE = np.array([[1., -1.], [-1., 1.]])
SEEDS = (
    AttackCase("mixed-contact", .14, .56, (1.1, -2.8), (.32, .71), 1.),
    AttackCase("uniform-heterogeneous", .14, .56, (1.1, -2.8), (.38, .38), 1.),
    AttackCase("nearly-uniform-heterogeneous", .012, .19, (.32, -.11), (.412, .413), 1.),
    AttackCase("asymmetric-near-wall", .011, .043, (.68, -.72), (.935, .12), 1.),
)


def contact(case):
    r, s = case.rho1, case.rho2
    x = np.asarray(case.u0)
    a = np.asarray(case.alpha1)
    if not (0 < r < s and np.min(np.minimum(x, 1-x)) > WALL):
        raise ValueError("contact outside the strictly interior ordered-rate domain")
    p = x*(1-x)
    dr = s-r
    da = dr*laplace(x)/p
    b = a+da
    velocity = drift(x, r, a)
    hessian = np.diag(da*(1-2*x))-dr*HESSIAN_LAPLACE
    acceleration_gap = hessian @ velocity
    eigenvalues = np.linalg.eigvalsh(hessian)
    speed = math.hypot(*velocity)
    curvature = float(velocity @ acceleration_gap)
    scale = np.max(abs(eigenvalues))*speed**2
    velocity_defect = drift(x, s, b)-velocity
    return b, da, {
        "class": "uniform_heterogeneous" if x[0] == x[1] and a[0] != a[1] else "nonuniform",
        "growth_mixed": bool(a[0]*a[1] < 0),
        "velocity_mixed": bool(velocity[0]*velocity[1] < 0),
        "velocity": velocity, "velocity_defect": velocity_defect,
        "speed": speed, "Dprime_hessian": hessian, "hessian_eigenvalues": eigenvalues,
        "Dprime_F": acceleration_gap, "half_Dprime_F": acceleration_gap/2,
        "F_dot_Dprime_F": curvature,
        "F_dot_Dprime_F_relative": curvature/scale if scale else 0.,
        "F_dot_Dprime_F_roundoff_scale": float(32*np.finfo(float).eps*scale),
        "Q_cubic_coefficient_forward": float(acceleration_gap@acceleration_gap/2),
    }


def reverse(case, horizon, settings=DOP, *, paired=True):
    b, da, data = contact(case)
    r, s, a, x = case.rho1, case.rho2, np.asarray(case.alpha1), np.asarray(case.u0)
    lo = RHO_MIN/r
    max_growth = max(np.max(abs(a)), np.max(abs(b)))
    hi = min(horizon, RHO_MAX/s, ALPHA_MAX/max(1e-300, max_growth))
    if hi <= lo:
        raise ValueError("empty rescaled elapsed-time box")
    evaluations = 0

    def rhs(_t, values):
        nonlocal evaluations
        evaluations += 1
        if evaluations > settings.max_rhs_evaluations:
            raise NumericalError("backward RHS budget")
        u, w = values[:2], values[2:]
        if paired:
            # Expand around the exact contact so the forced term has no
            # constant cancellation error when the difference starts at zero.
            departure = u-x
            force = (s-r)*laplace(departure)-da*departure*(1-u-x)
            other = force+s*laplace(w)-b*w*(1-2*u-w)
        else:
            other = -drift(w, s, b)
        return np.r_[-drift(u, r, a), other]

    def wall(_t, values):
        u, w = values[:2], values[2:]
        v = u+w if paired else w
        return min(*u, *v, *(1-u), *(1-v))-WALL

    wall.terminal = True
    wall.direction = -1
    result = solve_ivp(rhs, (0., hi), np.r_[x, np.zeros(2) if paired else x], method=settings.method,
                       events=wall, dense_output=True, rtol=settings.rtol, atol=settings.atol)
    if not result.success:
        raise NumericalError(result.message)
    stop = "state wall" if result.status == 1 else ("horizon" if hi == horizon else "rescaled parameter box")
    return Backward(case, a, b, logit(x), float(np.max(abs(data["velocity_defect"]))),
                    (lo, float(result.t[-1])), stop, result.sol, paired)


def constrain(event, path):
    """Use the two-scan rescaling for this contact, with no imposed third scan."""
    elapsed = event["elapsed"]
    scaled = event["rescaled"]
    scaled.pop("tau")
    r, s, a, b = (scaled[key] for key in ("rho1", "rho2", "alpha1", "alpha2"))
    u, v = event["predecessor_u"], event["predecessor_v"]
    heterogeneities = [abs(u[0]-u[1])+abs(a[0]-a[1]), abs(v[0]-v[1])+abs(b[0]-b[1])]
    margins = {
        "rho1_lower": r-RHO_MIN, "rho2_upper": RHO_MAX-s, "rho_gap": s-r,
        "growth_cap": ALPHA_MAX-max(np.max(abs(a)), np.max(abs(b))),
        "initial_wall": event["wall_distance"]-WALL,
        "nonstationarity": min(event["initial_speed"], event["second_initial_speed"])-SPEED_FLOOR,
        "heterogeneity": min(heterogeneities)-SPEED_FLOOR,
        "terminal_wall": float(np.min(np.minimum(path.case.u0, 1-np.asarray(path.case.u0))))-WALL,
    }
    min_bracket = min(abs(value) for value in event["bracket_values"])
    threshold = max(2e-13, 2e-10*max(abs(value) for value in event["bracket_values"]))
    event.update(
        box_margins=margins, initial_heterogeneities=heterogeneities, minimum_bracket_magnitude=min_bracket,
        resolved=bool(min(margins.values())>0 and event["slope"]*event["orientation"]>0
                      and elapsed*abs(event["slope"])>threshold),
    )
    return event


def study(case, horizon, samples):
    payload = {"case": case._asdict(), "events": []}
    try:
        b, da, data = contact(case)
        payload.update(alpha2=b, contact=data)
        if data["speed"] <= SPEED_FLOOR:
            raise ValueError("stationary terminal contact")
        path = reverse(case, horizon)
        hi = path.span[1]
        # Keep a local Taylor control distinct from the actual time search.
        dt = min(1e-4/max(1., case.rho2, np.max(abs(b)), np.max(np.abs(case.alpha1))), hi/16)
        u, _, gap = path.states(dt)
        checked = gap/dt**2
        centered = u-np.asarray(case.u0)
        # Segment integral of grad H using its quadratic expansion at x_star.
        mean_gradient = data["Dprime_hessian"]@(centered+gap/2)-da*(centered**2+centered*gap+gap**2/3)
        payload.update(span=path.span, stop=path.stop, departure_test_elapsed=dt,
                       observed_half_Dprime_F=checked,
                       departure_coefficient_error=checked-data["half_Dprime_F"],
                       observed_Q_cubic_coefficient_backward=float((gap@mean_gradient)/dt**3),
                       events=[constrain(hit, path) for hit in scan(path, samples)])
    except FAILURES as error:
        payload["error"] = str(error)
    return payload


def replay(case, original, horizon):
    out = []
    for settings in (DOP, RADAU):
        row = {"method": settings.method, "rtol": settings.rtol, "atol": settings.atol}
        try:
            path = reverse(case, horizon, settings, paired=False)
            lo, hi = original["bracket"]
            if not path.span[0] <= lo < hi <= path.span[1]:
                raise NumericalError("independent physical IVP left the resolved bracket's box")
            event = constrain(root_event(path, original["coordinate"], original["bracket"]), path)
            row.update(event=event, elapsed_shift=event["elapsed"]-original["elapsed"],
                       companion_shift=event["other_gap"]-original["other_gap"])
        except FAILURES as error:
            row["error"] = str(error)
        out.append(row)
    return out


def forward(case, event, settings):
    """From one common predecessor, test imposed rates and a clean scan-2 refit."""
    try:
        scaled = event["rescaled"]
        r, s, a, b = (scaled[key] for key in ("rho1", "rho2", "alpha1", "alpha2"))
        initial = logit(event["predecessor_u"])
        base = solve_flow(r, a, initial, 1., settings)
        imposed = solve_flow(s, b, initial, 1., settings)
        shot = shoot_alpha(s, initial, base.z, b, settings)
        independently_fit = solve_flow(s, shot.alpha, initial, 1., settings)
        u, v, fitted = (sigmoid(flow.z) for flow in (base, imposed, independently_fit))
        fitted_drift = drift(fitted, s, shot.alpha)-drift(u, r, a)
        return {"method": settings.method, "base_contact_error": u-np.asarray(case.u0),
                "imposed_state_difference": v-u, "imposed_velocity_difference": drift(v, s, b)-drift(u, r, a),
                "refit_state_difference": fitted-u, "refit_alpha2": shot.alpha,
                "refit_alpha2_shift": shot.alpha-b, "refit_velocity_gap": fitted_drift}
    except FAILURES as error:
        return {"method": settings.method, "error": str(error)}


def random_cases(seed, count):
    rng = np.random.default_rng(seed)
    for index in range(count):
        family = index % 6
        r = float(10**rng.uniform(-2.7, .55))
        s = float(r*10**rng.uniform(.015, 1.85))
        x = expit(rng.uniform(-4.5, 4.5, size=2))
        a = rng.uniform(-4., 4., size=2)
        if family == 0:
            x[:] = x[0]
        elif family == 1:
            x = expit(logit(x[0])+np.array([1., -1.])*10**rng.uniform(-4., -.3))
        elif family == 2:
            x[1] = 1-x[0]
        elif family == 3:
            a = abs(a)*np.array([1., -1.])
        if family >= 4:
            provisional = AttackCase("temporary", r, s, tuple(a), tuple(x), 1.)
            _, _, data = contact(provisional)
            _, vectors = np.linalg.eigh(data["Dprime_hessian"])
            direction = vectors[:, 1]+10**rng.uniform(-3., -.05)*rng.choice([-1., 1.])*vectors[:, 0]
            velocity = rng.choice([-1., 1.])*10**rng.uniform(-3., -.25)*direction
            a = (velocity+r*laplace(x))/(x*(1-x))
        yield AttackCase(f"tangent-{family}-{index:05d}", r, s, tuple(a), tuple(x), 1.)


def run(cases, horizon, samples, verify_count):
    counts = Counter()
    contact_classes = {}
    ranked = []
    for case in cases:
        row = study(case, horizon, samples)
        counts["trials"] += 1
        counts["errors"] += int("error" in row)
        if "span" in row:
            counts["nonempty_rescaled_windows"] += int(row["span"][0] < row["span"][1])
            counts["stopped_by_" + row["stop"].replace(" ", "_")] += 1
        if "contact" in row:
            data = row["contact"]
            group = contact_classes.setdefault(data["class"], Counter())
            group["contacts"] += 1
            counts["mixed_velocity"] += int(data["velocity_mixed"])
            val, noise = data["F_dot_Dprime_F"], data["F_dot_Dprime_F_roundoff_scale"]
            sign = "positive_curvature" if val > noise else ("negative_curvature" if val < -noise else "curvature_near_zero")
            counts[sign] += 1
            group[sign] += 1
        for event in row["events"]:
            if event["resolved"]:
                ranked.append((abs(event["other_gap"]), case, event))
        counts["coordinate_crossings"] += len(row["events"])
        counts["cases_with_crossings"] += int(bool(row["events"]))
        emit({"kind": "case", **row})
    counts["resolved_crossings"] = len(ranked)
    by_raw_gap = sorted(ranked, key=lambda item: item[0])[:verify_count]
    by_scaled_gap = sorted(ranked, key=lambda item: item[2]["normalized_other_gap"])[:verify_count]
    selections = {(case.name, event["coordinate"], event["elapsed"]): (case, event)
                  for _, case, event in [*by_raw_gap, *by_scaled_gap]}
    for case, event in selections.values():
        checks = replay(case, event, horizon)
        agreed = all("event" in item and item["event"]["resolved"]
                     and item["event"]["orientation"] == event["orientation"]
                     and abs(item["elapsed_shift"]) < max(1e-9, 1e-5*event["elapsed"]) for item in checks)
        row = {"kind": "replay", "case": case._asdict(), "event": event, "independent": checks,
               "crossing_independently_resolved": agreed}
        if agreed:
            counts["verified_coordinate_crossings"] += 1
            gaps = [item["event"]["other_gap"] for item in checks]
            spread = max(abs(value-event["other_gap"]) for value in gaps)
            row["companion_resolved_same_sign"] = bool(min(abs(value) for value in gaps) > max(2e-12, 8*spread)
                                                        and all(value*event["other_gap"] > 0 for value in gaps))
            if max(map(abs, [event["other_gap"], *gaps])) < 2e-11:
                counts["common_predecessor_leads"] += 1
                forward_checks = [forward(case, item["event"], settings)
                                  for item, settings in zip(checks, (DOP, RADAU))]
                success = all("error" not in item and
                              max(np.max(abs(item[key])) for key in ("base_contact_error", "imposed_state_difference",
                                                                     "imposed_velocity_difference", "refit_state_difference",
                                                                     "refit_velocity_gap")) < 2e-9
                              for item in forward_checks)
                row.update(forward_reshoot=forward_checks, forward_reproduced_tangent_lead=success)
                counts["reproduced_tangent_leads"] += int(success)
        emit(row)
    emit({"kind": "summary", "counts": counts, "contact_classes": contact_classes,
          "best_companion_gap": min((row[0] for row in ranked), default=None),
          "box": {"rho": [RHO_MIN, RHO_MAX], "ordered_rho": True, "abs_growth_max": ALPHA_MAX,
                  "initial_wall_distance": WALL, "minimum_speed_and_heterogeneity": SPEED_FLOOR,
                  "normalization": "tangent contact at scan 2 (t=1), two recorded scans"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=0, help="random cases in addition to focused named seeds")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--horizon", type=float, default=20.)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--verify-count", type=int, default=8)
    parser.add_argument("--only", choices=[case.name for case in SEEDS])
    args = parser.parse_args()
    if min(args.count, args.verify_count) < 0 or args.samples < 12 or not 0 < args.horizon < math.inf:
        parser.error("require nonnegative counts, at least 12 samples, and finite positive horizon")
    cases = [case for case in SEEDS if args.only is None or case.name == args.only]
    cases.extend(random_cases(args.seed, args.count))
    run(cases, args.horizon, args.samples, args.verify_count)


if __name__ == "__main__":
    main()
