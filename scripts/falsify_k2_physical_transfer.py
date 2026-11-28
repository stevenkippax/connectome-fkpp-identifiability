"""Test a finite two-scan transfer determinant in physical K2 coordinates."""

import argparse
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize, root

from falsify_k2_cases import AttackCase, iter_cases
from falsify_k2_search import ScoutFailure, solve_to_match, velocity


LAPLACIAN = np.array([[1., -1.], [-1., 1.]])
PHYSICAL_WITNESS = AttackCase("two-rank-events-20261128-26", .5498745759742517, .6873432199678147,
                              (-8.984213743209413, 12.282688951518093),
                              (.006631044840832465, .000043234008864593514), .148)
REPLAY_SETTINGS = (("DOP853", 1e-12, 1e-14), ("Radau", 1e-13, 1e-15))


def _flow(rho, alpha, initial, stop, settings, *, sensitivities=False, dense=False):
    def rhs(_time, state):
        x, y = state[:2]
        px, py, gap = x * (1 - x), y * (1 - y), x - y
        drift = (alpha[0] * px - rho * gap, alpha[1] * py + rho * gap)
        if not sensitivities:
            return drift
        j0, j1 = alpha[0] * (1 - 2 * x) - rho, alpha[1] * (1 - 2 * y) - rho
        q0, q1, q2, q3, r0, r1 = state[2:]
        return (*drift, j0*q0 + rho*q2 + px, j0*q1 + rho*q3,
                rho*q0 + j1*q2, rho*q1 + j1*q3 + py,
                j0*r0 + rho*r1 - gap, rho*r0 + j1*r1 + gap)

    state = np.r_[initial, np.zeros(6)] if sensitivities else initial
    solution = solve_ivp(rhs, (0., stop), state, dense_output=dense, **settings)
    if not solution.success:
        raise ScoutFailure(solution.message)
    return solution


def _shot(case, target, settings):
    a, start = np.array(case.alpha1), np.array(case.u0)
    _, r_column, a_columns = solve_to_match(case.rho1, a, start)
    guess = a - (case.rho2 - case.rho1) * np.linalg.solve(a_columns, r_column)
    last, state = None, None

    def scan(b):
        nonlocal last, state
        if last is None or not np.array_equal(b, last):
            last = b.copy()
            state = _flow(case.rho2, b, start, 1., settings, sensitivities=True).y[:, -1]
        return state

    def mismatch(b):
        return scan(b)[:2] - target

    fit = root(mismatch, np.clip(guess, -50., 50.),
               jac=lambda b: scan(b)[2:6].reshape(2, 2), tol=5e-12)
    if np.linalg.norm(mismatch(fit.x), np.inf) > 2e-11 or np.max(np.abs(fit.x)) > 50.:
        raise ScoutFailure("scan-2 match failed inside the bounded rates")
    return fit.x


def _transfer(u, v, a, b, r, s, start, stop, settings):
    def rhs(time, state):
        x, y = u(time), v(time)
        K, J, V, T = state.reshape(4, 2, 2)
        H = -s * LAPLACIAN + np.diag(b * (1 - x - y))
        G = -r * LAPLACIAN + np.diag(a * (1 - 2 * x))
        return np.stack((H @ K + np.diag(x * (1 - x)), H @ J + V, G @ V, H @ T)).ravel()

    initial = np.r_[np.zeros(8), np.eye(2).ravel(), np.eye(2).ravel()]
    result = solve_ivp(rhs, (start, stop), initial, dense_output=True, **settings)
    if not result.success:
        raise ScoutFailure(result.message)
    return lambda time: result.sol(time).reshape(4, 2, 2)


def prepare(case, end_tau, *, method="DOP853", rtol=1e-12, atol=1e-14, c6=False):
    """Shoot once, then integrate state paths and transfer kernels independently."""
    if not 0 < case.rho1 < case.rho2 or end_tau <= 0:
        raise ValueError("require 0 < rho1 < rho2 and positive observation interval")
    if rtol <= 0 or atol <= 0:
        raise ValueError("solver tolerances must be positive")
    rtol, atol = min(rtol, 1e-12), min(atol, 1e-14)
    r, s = case.rho1, case.rho2
    a, initial = np.array(case.alpha1), np.array(case.u0)
    w0 = velocity(initial, r, a)
    speed = float(np.linalg.norm(w0))
    if speed < 1e-8 or abs(initial[0] - initial[1]) + abs(a[0] - a[1]) < 1e-8:
        raise ScoutFailure("stationary or uniform-homogeneous start")
    settings = dict(method=method, rtol=rtol, atol=atol)
    # Fit to an independent t=1 solve, then integrate the two unreset paths from t=0.
    target = _flow(r, a, initial, 1., settings).y[:, -1]
    b = _shot(case, target, settings)
    u = _flow(r, a, initial, 1 + end_tau, settings, dense=True).sol
    v = _flow(s, b, initial, 1 + end_tau, settings, dense=True).sol
    early = _transfer(u, v, a, b, r, s, 0., 1., settings)
    late = _transfer(u, v, a, b, r, s, 1., 1. + end_tau, settings)
    K1, J1, V1, _ = early(1.)
    fitted_gap = v(1.) - u(1.)
    factor = (s - r) / r
    delta = b - s / r * a
    conditioned_J1 = np.linalg.solve(K1, J1)
    conditioned_fit = np.linalg.solve(K1, fitted_gap)
    early_identity_gap = K1 @ delta + factor * J1 @ w0 - fitted_gap
    frozen = {"alpha2": b.tolist(), "rtol": rtol, "atol": atol, "method": method,
              "initial_speed": speed, "initial_velocity": w0.tolist(), "K_early_condition": float(np.linalg.cond(K1)),
              "K_early_det": float(np.linalg.det(K1)), "scan2_gap": fitted_gap.tolist(),
              "early_identity_defect": early_identity_gap.tolist()}
    if c6:
        variations = _flow(r, a, initial, 1 + end_tau, settings, sensitivities=True, dense=True).sol
        at_match = variations(1.)
        alpha_prime = np.linalg.solve(at_match[2:6].reshape(2, 2), -at_match[6:])

    def evaluate(tau):
        if not 0 < tau <= end_tau:
            raise ValueError("sample time lies outside the prepared late interval")
        t = 1. + tau
        x, y = u(t), v(t)
        K2, J2, _, T2 = late(t)
        matrix = J2 @ V1 - K2 @ conditioned_J1
        observed = y - x
        predicted = factor * matrix @ w0
        correction = T2 @ fitted_gap + K2 @ conditioned_fit
        defect = observed - predicted - correction
        raw_det = float(np.linalg.det(matrix))
        scale = float(np.prod(np.linalg.norm(matrix, axis=0)))
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        row = {"case": case._replace(tau=float(tau))._asdict(), **frozen,
                "K_late_condition": float(np.linalg.cond(K2)), "M": matrix.tolist(),
                "det_M": raw_det, "scaled_det_M": raw_det / scale if scale else 0.,
                "M_singular_values": singular_values.tolist(), "u3": x.tolist(), "v3": y.tolist(),
                "scan3_wall_distance": float(np.min(np.r_[x, y, 1 - x, 1 - y])),
                "observed_gap": observed.tolist(), "predicted_gap": predicted.tolist(),
                "scan2_gap_correction": correction.tolist(), "identity_defect": defect.tolist(),
                "raw_identity_defect_norm": float(np.linalg.norm(observed - predicted)),
                "identity_defect_norm": float(np.linalg.norm(defect))}
        if c6:
            variation = variations(t)
            sensitivity = variation[6:] + variation[2:6].reshape(2, 2) @ alpha_prime
            forcing = alpha_prime * x * (1 - x) - LAPLACIAN @ x
            base_force = (b - a) * x * (1 - x) - (s - r) * LAPLACIAN @ x
            other_force = (b - a) * y * (1 - y) - (s - r) * LAPLACIAN @ y
            products = [sensitivity * forcing, observed * base_force, observed * other_force]
            row.update(alpha_prime=alpha_prime.tolist(), C6a_products=products[0].tolist(),
                       C6b_u_products=products[1].tolist(), C6b_v_products=products[2].tolist(),
                       C6_maxima=[float(np.max(pair)) for pair in products])
        return row

    return evaluate


def _resolved(row):
    largest, smallest = row["M_singular_values"]
    gap_scale = max(np.linalg.norm(row["predicted_gap"]), np.linalg.norm(row["observed_gap"]))
    return (row["scan3_wall_distance"] > 1e-8
            and smallest > 50 * (row["atol"] + row["rtol"] * largest)
            and row["identity_defect_norm"] < 5e-4 * gap_scale + 30 * row["atol"])


def _null_line(row):
    """Use the right singular vector with positive first coordinate as the null orientation."""
    _, _, right = np.linalg.svd(np.array(row["M"]))
    n = right[-1]
    if n[0] < 0:
        n = -n
    w = np.array(row["initial_velocity"]) / row["initial_speed"]
    dot = float(n @ w)
    transverse = float(n[0] * w[1] - n[1] * w[0])
    return {**row, "null_vector": n.tolist(), "normalized_initial_velocity": w.tolist(),
            "null_dot_velocity": dot, "signed_transverse": transverse,
            "angle_to_null_line_degrees": float(np.degrees(np.arctan2(abs(transverse), abs(dot))))}


def _replay_transition(case, left, right):
    methods = {}
    for method, rtol, atol in REPLAY_SETTINGS:
        sample = prepare(case, right, method=method, rtol=rtol, atol=atol)
        bracket = [sample(left), sample(right)]
        if all(map(_resolved, bracket)) and bracket[0]["det_M"] * bracket[1]["det_M"] < 0:
            crossing = brentq(lambda time: sample(time)["scaled_det_M"], left, right, xtol=1e-12)
            methods[method] = {"bracket": bracket, "crossing": _null_line(sample(crossing))}
    if len(methods) != 2 or methods["DOP853"]["bracket"][0]["det_M"] * methods["Radau"]["bracket"][0]["det_M"] <= 0:
        return None
    return methods


def _neighbor_case(index, point):
    factors = np.exp(point)
    rho1 = PHYSICAL_WITNESS.rho1 * factors[4]
    rho2 = rho1 + (PHYSICAL_WITNESS.rho2 - PHYSICAL_WITNESS.rho1) * factors[5]
    return PHYSICAL_WITNESS._replace(name=f"physical-null-neighbor-{index}",
                                    rho1=float(rho1), rho2=float(rho2),
                                    alpha1=tuple(np.array(PHYSICAL_WITNESS.alpha1) * factors[:2]),
                                    u0=tuple(np.array(PHYSICAL_WITNESS.u0) * factors[2:4]))


def _continuation_root(case, hint=.148, *, settings=None, min_tau=.001, max_tau=.74):
    around_hint = hint * np.array([.8, .93, 1., 1.07, 1.2])
    grid = np.unique(np.r_[np.geomspace(min_tau, max_tau, 27),
                           around_hint[(min_tau <= around_hint) & (around_hint <= max_tau)]])
    sample = prepare(case, float(grid[-1]), **(settings or {}))
    rows = [sample(tau) for tau in grid]
    brackets = [(a["case"]["tau"], b["case"]["tau"]) for a, b in zip(rows, rows[1:])
                if _resolved(a) and _resolved(b) and a["det_M"] < 0 < b["det_M"]]
    if not brackets:
        return None
    left, right = min(brackets, key=lambda edge: abs(np.mean(edge) - hint))
    tau = brentq(lambda time: sample(time)["scaled_det_M"], left, right, xtol=1e-12)
    row = _null_line(sample(tau))
    if (row["scan3_wall_distance"] < 1e-4 or row["initial_speed"] < 1e-3
            or row["M_singular_values"][0] < 1e-5 or row["null_dot_velocity"] > -.8):
        return None
    return {**row, "det_bracket": [left, right], "det_bracket_margins": [sample(left)["det_M"], sample(right)["det_M"]]}


def _null_scout(seed, count):
    bounds = np.log(np.array([[.63, 1.55], [.72, 1.35], [.42, 2.4], [.28, 3.5], [.4, 2.], [.36, 3.1]]))
    rng = np.random.default_rng(seed)
    axis_points = [np.eye(6)[i] * value for i in range(6) for value in np.linspace(*bounds[i], 7)]
    points = [np.zeros(6), *axis_points, *rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, 6))]
    found = []

    def check(point):
        case = _neighbor_case(len(found), point)
        try:
            row = _continuation_root(case)
        except (ScoutFailure, np.linalg.LinAlgError):
            return 1.
        if row is None:
            return 1.
        found.append((row["signed_transverse"], point.copy(), row))
        return row["signed_transverse"]

    for point in points:
        if check(point) < 0:
            break
    if found and all(sign >= 0 for sign, _, _ in found):
        _, best, _ = min(found, key=lambda row: row[0])
        minimize(check, best, method="Nelder-Mead", bounds=bounds,
                 options={"maxfev": 30, "xatol": 2e-4, "fatol": 2e-5})
    return found


def _extended_null_axis():
    axes = (
        (4, (.9, .8, .7, .68, .66, .65, .6, .5, .4)),
        (4, (1.15, 1.3, 1.4, 1.42, 1.43, 1.431, 1.45, 1.5, 1.7)),
        (5, (.8, .65, .55, .45, .36)),
        (5, (1.25, 1.5, 1.75, 2., 2.3, 3.1)),
    )
    for axis, factors in axes:
        hint = PHYSICAL_WITNESS.tau
        for factor in factors:
            point = np.zeros(6)
            point[axis] = np.log(factor)
            case = _neighbor_case(f"axis-{axis}-{factor}", point)
            try:
                row = _continuation_root(case, hint, min_tau=1e-5, max_tau=15.)
            except (ScoutFailure, np.linalg.LinAlgError) as error:
                yield {"stage": "extended-null-axis", "axis": axis, "factor": factor, "error": str(error)}
                continue
            if row:
                hint = row["case"]["tau"]
            yield {"stage": "extended-null-axis", "axis": axis, "factor": factor, "root": row,
                   "before_tau_box": bool(row and hint < .001)}


def _candidates(random_count, seed, stress_count=0):
    yield AttackCase("level-return", .0025, .0077, (6., .32), (.05, .18), 6.)
    yield AttackCase("stiff-contrast", 7., 7.1, (1.8526402117024945, -3.8526402117024945), (.22, .65), .01)
    for case in iter_cases(seed, random_count):
        if (case.name.startswith(("moderate", "interior")) or case.name == "asymmetric") and case.rho2 < 12:
            yield case
    rng = np.random.default_rng(seed)
    for index in range(stress_count):
        r = 10 ** rng.uniform(-2.8, .68)
        s = r + 10 ** rng.uniform(-2.7, .68)
        a, b = rng.uniform(-9., 9., size=2)
        logits = rng.uniform(-5., 5., size=2)
        yield AttackCase(f"physical-stress-{index:03d}", float(r), float(s), (float(a), float(b)),
                         tuple(map(float, 1 / (1 + np.exp(-logits)))), 1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--random-count", type=int, default=12)
    parser.add_argument("--stress-count", type=int, default=0,
                        help="sample additional mixed rates and unequal occupancies")
    parser.add_argument("--only", help="select one named case")
    parser.add_argument("--max-tau", type=float, default=15.)
    parser.add_argument("--floor-replays", action="store_true",
                        help="replay the two false near-wall signs in reflected coordinates")
    parser.add_argument("--verify-minimum", action="store_true", help="replay the smallest screened determinant margin")
    parser.add_argument("--scan-all", action="store_true", help="finish scanning after the first dual replay")
    parser.add_argument("--finite-logit-family", action="store_true",
                        help="evaluate the finite-logit determinant sign-change witness in physical coordinates")
    parser.add_argument("--physical-det-witness", action="store_true", help="replay the named physical determinant crossing")
    parser.add_argument("--null-scout", type=int, metavar="COUNT",
                        help="search the signed null-to-velocity angle near the named physical crossing")
    parser.add_argument("--null-extended", action="store_true",
                        help="follow diffusion-axis roots over a wider log-time range")
    parser.add_argument("--double-flip", type=int, metavar="COUNT",
                        help="use the event-locked double-flip population instead of the standard cases")
    args = parser.parse_args()
    if args.null_extended:
        for row in _extended_null_axis():
            print(json.dumps(row), flush=True)
            if row.get("root") and row["root"]["signed_transverse"] < 0 and not row["before_tau_box"]:
                witness = row["root"]
                methods = _replay_transition(AttackCase(**witness["case"]), *witness["det_bracket"])
                print(json.dumps({"stage": "extended-negative-replay", "methods": methods}), flush=True)
                return
        return
    if args.null_scout is not None:
        found = _null_scout(args.seed, args.null_scout)
        print(json.dumps({"stage": "null-scout", "resolved_roots": len(found),
                          "negative": sum(sign < 0 for sign, _, _ in found),
                          "minimum": min((sign for sign, _, _ in found), default=None),
                          "maximum": max((sign for sign, _, _ in found), default=None)}), flush=True)
        if found:
            _, _, minimum = min(found, key=lambda entry: entry[0])
            methods = _replay_transition(AttackCase(**minimum["case"]), *minimum["det_bracket"])
            print(json.dumps({"stage": "null-minimum", "scout": minimum, "replays": methods}), flush=True)
        return
    if args.physical_det_witness:
        methods = _replay_transition(PHYSICAL_WITNESS, .1387485214945938, .1604068604506937)
        if methods is None:
            raise ScoutFailure("the named physical determinant contrast did not reproduce")
        print(json.dumps({"stage": "sign-transition", "case": PHYSICAL_WITNESS.name, **methods}), flush=True)
        return
    if args.finite_logit_family:
        case = AttackCase("finite-logit-det-witness", .3, .375, (-1.08, 1.55), (.006, .000027), .25)
        for method, rtol, atol in REPLAY_SETTINGS:
            sample = prepare(case, 15., method=method, rtol=rtol, atol=atol, c6=True)
            for tau in (.25, 1., 2., 4., 5., 6., 7.25, 8., 10., 15.):
                print(json.dumps({"stage": "finite-logit-family", **sample(tau)}), flush=True)
        return
    if args.floor_replays:
        floor_replays = {"interior-002": (15., 1e-30, 1e-31),
                         "physical-stress-071": (2.815071117635772, 1e-22, 1e-23)}
        for case in _candidates(12, 20261128, 80):
            if case.name not in floor_replays:
                continue
            tau, dop_atol, radau_atol = floor_replays[case.name]
            reflected = case._replace(name=case.name + "-reflected", alpha1=tuple(-a for a in case.alpha1),
                                      u0=tuple(1 - x for x in case.u0))
            dop = prepare(reflected, tau, method="DOP853", rtol=1e-12, atol=dop_atol)(tau)
            radau = prepare(reflected, tau, method="Radau", rtol=1e-13, atol=radau_atol)(tau)
            print(json.dumps({"stage": "reflected-replay", "case": case.name, "DOP853": dop, "Radau": radau}),
                  flush=True)
        return
    if args.max_tau < .002:
        parser.error("--max-tau must be at least .002")
    grid = np.geomspace(.002, args.max_tau, 19)
    margins, event_rows = [], []
    attempted = failed = rejected = accepted = 0
    transition_found = False
    population = _candidates(args.random_count, args.seed, args.stress_count)
    if args.double_flip is not None:
        from falsify_k2_kernel_corners import double_flip
        population = double_flip(args.seed, args.double_flip)
    for case in population:
        if args.only and case.name != args.only:
            continue
        attempted += 1
        try:
            times = grid if args.double_flip is None else np.unique(np.r_[
                np.geomspace(.001, 1.4 * case.tau, 17), .8 * case.tau, case.tau, 1.2 * case.tau])
            sample = prepare(case, float(times[-1]))
            rows = [sample(tau) for tau in times]
        except (ScoutFailure, np.linalg.LinAlgError) as error:
            failed += 1
            print(json.dumps({"stage": "scout-error", "case": case.name, "error": str(error)}), flush=True)
            continue
        resolved = [row for row in rows if _resolved(row)]
        accepted += len(resolved)
        rejected += len(rows) - len(resolved)
        if not resolved:
            continue
        low, high = min(resolved, key=lambda row: row["scaled_det_M"]), max(resolved, key=lambda row: row["scaled_det_M"])
        margins.append((low, high))
        if args.double_flip is not None:
            event_rows.extend(row for row in resolved if row["case"]["tau"] == case.tau)
        print(json.dumps({"stage": "scout", "case": case.name, "minimum": low, "maximum": high}), flush=True)
        if transition_found:
            continue
        for first, second in zip(rows, rows[1:]):
            if not (_resolved(first) and _resolved(second)) or first["scaled_det_M"] * second["scaled_det_M"] >= 0:
                continue
            left, right = first["case"]["tau"], second["case"]["tau"]
            methods = _replay_transition(case, left, right)
            if methods:
                print(json.dumps({"stage": "sign-transition", "case": case.name, **methods}), flush=True)
                transition_found = True
                if not args.scan_all:
                    return
                break
    print(json.dumps({"stage": "summary", "paths_attempted": attempted, "fit_or_solver_failures": failed,
                      "cases": len(margins), "resolved_probes": accepted, "resolved_event_probes": len(event_rows),
                      "minimum_event_scaled_det": min((row["scaled_det_M"] for row in event_rows), default=None),
                      "wall_scale_or_identity_rejections": rejected,
                      "minimum_scaled_det": min((low["scaled_det_M"] for low, _ in margins), default=None),
                      "maximum_scaled_det": max((high["scaled_det_M"] for _, high in margins), default=None)}))
    if args.verify_minimum and margins:
        lowest = min((low for low, _ in margins), key=lambda row: row["scaled_det_M"])
        case = AttackCase(**lowest["case"])
        dop = prepare(case, case.tau, method="DOP853", rtol=1e-12, atol=1e-14)(case.tau)
        radau = prepare(case, case.tau, method="Radau", rtol=1e-13, atol=1e-15)(case.tau)
        print(json.dumps({"stage": "minimum-replay", "case": case.name, "DOP853": dop, "Radau": radau}), flush=True)


if __name__ == "__main__":
    main()
