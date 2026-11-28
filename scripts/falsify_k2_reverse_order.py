"""Continue the high-ratio wall clock counterexample toward mixed-growth pockets."""

import argparse

import numpy as np

from falsify_k2_flow import initial_velocity, logit, sigmoid, solve_flow
from falsify_k2_level_continuation import NUMERICAL_FAILURES
from falsify_k2_pocket_clock_zero import diagnose
from falsify_k2_ratio_clock import _fixed_scan2, _wall_cases
from falsify_k2_regime_a import UPWARD_POCKET, _curves
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import SETTINGS


WALL_TARGET = np.array([.499, .501])
WALL_DIRECTION = np.array([-.7, -.1])


def _low_wall(rho, alpha):
    a, b = alpha
    return float(np.linalg.eigvalsh([[a-rho, rho], [rho, b-rho]])[-1])


def _orientation(raw, normalized):
    for sign, order in ((1, (0, 1)), (1, (1, 0)), (-1, (0, 1)), (-1, (1, 0))):
        candidate = sign*np.array(raw.alpha1)[list(order)]
        start = np.array(raw.u0)[list(order)]
        if sign < 0:
            start = 1-start
        if np.max(np.abs(candidate-normalized["alpha1"])) < 1e-13 and np.max(np.abs(start-normalized["u0"])) < 1e-13:
            return {"reflected": sign < 0, "normalized_node_order_in_original_labels": order}
    raise ValueError("cannot recover node chart")


def _control(case, horizon, samples, settings):
    row = diagnose(1., horizon, samples, settings, seed=case)
    order = row["t16"]
    t0, t1 = order["t0_elapsed"], order["t1_elapsed"]
    small_up = order["first_g1_upcrossings"]
    first_geo = row["first_geometric"]
    canonical = row["normalized_case"]
    r, s = canonical["rho1"], canonical["rho2"]
    a, b = canonical["alpha1"], row["alpha2"]
    wall = [_low_wall(r, a), _low_wall(s, b)]
    result = {
        "case": case._asdict(), "canonical": canonical, "alpha2": b,
        **_orientation(case, canonical), "method": settings.method, "rtol": settings.rtol,
        "atol": settings.atol, "delta": row["delta"], "scan2_W_A": row["scan2_W_A"],
        "scan2_rival_g": row["scan2_rival_g"], "scan2_p": row["scan2_p"], "low_wall_lambda": wall,
        "both_low_wall_stable": max(wall) < 0., "mixed_base_growth": a[0]*a[1] < 0.,
        "mixed_rival_growth": b[0]*b[1] < 0., "small_up": small_up, "small_forcing_audit": order["forcing_g1"],
        "first_large_delta_logit_downcross": order["first_delta_z0_downcrossing"],
        "delta_z0_audit": order["delta_z0"], "delta_z1_audit": order["delta_z1"],
        "t1": t1, "first_geometry": first_geo, "positive_y_loop": row["positive_sampled_y_loop"],
        "strict_pocket": row["strict_sampled_pocket"], "geometry_audit_horizon": row["decreasing_audit_horizon"],
        "earlier_brackets": (row["synchronous_order_margins"] or {}).get("strict_earlier_brackets"),
    }
    if t0 is not None:
        # Redo the original IVPs to the event using the rates just independently refitted.
        path = _curves(case._replace(rho1=r, rho2=s, alpha1=tuple(a), u0=tuple(canonical["u0"])),
                       np.array(a), np.array(b), None, t0+.01, settings, True)
        z, w, dz, gap = path(t0)
        result["at_large_delta_downcross"] = {
            "tau": t0, "u": sigmoid(z).tolist(), "v": sigmoid(w).tolist(),
            "physical_gap_v_minus_u": gap.tolist(), "logit_gap_v_minus_u": dz.tolist(),
            "velocity_u": initial_velocity(r, a, z).tolist(), "velocity_v": initial_velocity(s, b, w).tolist(),
        }
    return result


def designs(span, count):
    pocket = UPWARD_POCKET
    base = solve_flow(pocket.rho1, pocket.alpha1, logit(pocket.u0), 1., SETTINGS[0])
    pocket_target = sigmoid(base.z)
    pocket_direction = initial_velocity(pocket.rho1, pocket.alpha1, base.z)/pocket.rho1
    memory = [point for point in _wall_cases() if point.name == "stable-wall-1000"]
    yield "wall", 0., memory[0]
    for fraction in np.linspace(span/count, span, count):
        # Preserve the starting position and the fast coordinate while bringing
        # the slow physical velocity up to an alpha1 that is slightly positive.
        shallow = WALL_DIRECTION + fraction*np.array([0., .11])
        yield "slow-tilt", float(fraction), _fixed_scan2(
            "slow-tilt", .005, 5., WALL_TARGET, shallow, 700.)
        # Interpolate the scan-2 state and the normalized velocity toward a true pocket.
        target = (1-fraction)*WALL_TARGET + fraction*pocket_target
        direction = (1-fraction)*WALL_DIRECTION + fraction*pocket_direction
        r = float(.005*(pocket.rho1/.005)**fraction)
        s = float(5.*(pocket.rho2/5.)**fraction)
        horizon = min(700., max(18., 4.5/r))
        yield "pocket-interpolation", float(fraction), _fixed_scan2(
            "pocket-interpolation", r, s, target, direction, horizon)
        # Change the state and the ray while retaining the original rate ratio.
        # A small r keeps the backwards shot inside the occupancy box.
        yield "fixed-ratio-state-ray", float(fraction), _fixed_scan2(
            "fixed-ratio-state-ray", .005, 5., target, direction, 700.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=4, help="positive continuation steps on each of three rays")
    parser.add_argument("--span", type=float, default=1.)
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--wall-horizon", type=float, default=1000.)
    parser.add_argument("--ray", action="append", choices=("slow-tilt", "pocket-interpolation", "fixed-ratio-state-ray"))
    parser.add_argument("--skip-wall", action="store_true", help="reuse the known wall control and probe only the selected rays")
    args = parser.parse_args()
    if not (0 <= args.count <= 12 and 0 < args.span <= 1. and args.samples >= 48 and 1 <= args.wall_horizon <= 1000):
        parser.error("invalid bounded continuation or sampling budget")

    if not args.skip_wall:
        wall = next(case for case in _wall_cases() if case.name == "stable-wall-1000")
        for settings in SETTINGS:
            emit({"stage": "wall-control", **_control(wall, args.wall_horizon, args.samples, settings)})

    rows = []
    if args.count:
        trials = designs(args.span, args.count)
        next(trials)
        for ray, position, case in trials:
            if args.ray and ray not in args.ray:
                continue
            horizon = min(args.wall_horizon, case.tau)
            try:
                row = _control(case, horizon, args.samples, SETTINGS[0])
            except NUMERICAL_FAILURES as error:
                row = {"case": case._asdict(), "error": str(error)}
            rows.append((ray, position, case, row))
            emit({"stage": "scout", "ray": ray, "position": position, **row})

    resolved = [entry for entry in rows if "error" not in entry[3]]
    down = [entry for entry in resolved if entry[3]["first_large_delta_logit_downcross"]]
    up = [entry for entry in resolved if entry[3]["small_up"]["v"] is not None]
    both = [entry for entry in down if entry[3]["small_up"]["v"] is not None]
    def score(entry):
        row = entry[3]
        return (not row["positive_y_loop"], row["t1"] is None, not bool(row["earlier_brackets"]))
    finalists = sorted(both, key=score)[:2]
    if not finalists and down:
        finalists = [max(down, key=lambda entry: entry[3]["small_forcing_audit"]["v"]["max_after_scan2"])]
    for ray, position, case, row in finalists:
        try:
            checked = _control(case, min(args.wall_horizon, case.tau), args.samples, SETTINGS[1])
        except NUMERICAL_FAILURES as error:
            checked = {"method": SETTINGS[1].method, "error": str(error)}
        emit({"stage": "ray-replay", "ray": ray, "position": position, "scout": row, "original_replay": checked})
    emit({"stage": "summary", "attempted": len(rows), "qualified_normalized": len(resolved),
          "downcross": len(down), "small_up_rival": len(up), "downcross_and_small_up": len(both),
          "positive_y_loops": sum(entry[3]["positive_y_loop"] for entry in resolved),
          "downcross_and_positive_y_loop": sum(entry[3]["positive_y_loop"] for entry in down),
          "mixed_base": sum(entry[3]["mixed_base_growth"] for entry in resolved)})


if __name__ == "__main__":
    main()
