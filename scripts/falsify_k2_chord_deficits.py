"""Check the two directional chords on fixed-growth monotone speed switches."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f, f_and_jacobian, logit, sigmoid, solve_flow
from falsify_k2_secant_operator import NUMERICAL_ERRORS, REPLAY_SETTINGS, tie_case
from falsify_k2_two_rho import emit


ARCHIVED = AttackCase("archived-speed-tie-3391", .004120355245370179, .005120355245370179,
                      (-2.531593436850118, -2.531671434867502),
                      (.001722457336831833, .0017062591794915938), 1.)
RELATIVE_FLOOR = 2e-8


def logit_path(case, duration, settings, *, dense):
    x0, alpha, rho = logit(case.u0), np.asarray(case.alpha1), case.rho1
    speed = np.max(abs(alpha-rho*f(x0)))
    if speed > 500:
        settings = replace(settings, first_step=min(duration, .01/speed))
    return solve_flow(rho, alpha, x0, duration, settings, dense_output=dense)


def scout(case, duration=1.):
    alpha, rho, start = np.asarray(case.alpha1), case.rho1, logit(case.u0)
    initial = alpha-rho*f(start)
    if initial[0]*initial[1] <= 0:
        return None
    path = logit_path(case, duration, REPLAY_SETTINGS[0], dense=False)
    end = alpha-rho*path.f
    sign = np.sign(initial[0])
    if min(sign*np.r_[initial, end]) < 1e-8:
        return None
    g0, g1 = np.diff(sign*initial)[0], np.diff(sign*end)[0]
    if g0*g1 >= 0 or min(abs(g0), abs(g1)) <= 64*np.finfo(float).eps*max(1., np.max(abs(initial)), np.max(abs(end))):
        return None
    # Canonical row 1 is the final fastest. Reflection gives increasing logits.
    order = [1, 0] if g1 < 0 else [0, 1]
    canonical = case._replace(alpha1=tuple((sign*alpha)[order]),
                              u0=tuple((np.asarray(case.u0) if sign > 0 else 1-np.asarray(case.u0))[order]))
    vstar = float(np.max(sign*end))
    chord = (sign*(path.z-start)/duration)[order]
    branch = "I" if canonical.alpha1[0] <= canonical.alpha1[1] else "II"
    return {"case": canonical._asdict(), "reflected": bool(sign < 0), "swapped": bool(g1 < 0), "branch": branch,
            "initial_velocity": (sign*initial)[order], "terminal_velocity": (sign*end)[order],
            "chord": chord, "vstar": vstar, "chord_minus_vstar": chord-vstar, "relative_margins": chord/vstar-1}


def physical_path(case, duration, settings):
    # The oriented path increases. Integrate occupancy complements so the
    # distance from the upper wall remains a resolved physical state.
    rho, alpha = case.rho1, -np.asarray(case.alpha1)

    def rhs(_time, x):
        return alpha*x*(1-x)-rho*(x-x[::-1])

    def jac(_time, x):
        d0, d1 = alpha*(1-2*x)-rho
        return np.array([[d0, rho], [rho, d1]])

    u0 = 1-np.asarray(case.u0)
    # State-relative atol near either occupancy wall, while preserving the requested rtol.
    initial_wall = float(np.min(np.minimum(u0, 1-u0)))
    atol = min(settings.atol, 1e-13*initial_wall)
    result = solve_ivp(rhs, (0., duration), u0, method=settings.method, jac=jac,
                       rtol=settings.rtol, atol=atol, dense_output=True)
    if not result.success:
        raise NumericalError(result.message)

    def z(time):
        return -logit(result.sol(time))

    def speed(time):
        x = result.sol(time)
        return -rhs(time, x)/(x*(1-x))

    return z, speed, atol


def replay(case, duration, settings, tie=None):
    alpha, rho = np.asarray(case.alpha1), case.rho1
    if settings.method == "Radau":
        z, velocity, atol = physical_path(case, duration, settings)
    else:
        path = logit_path(case, duration, settings, dense=True)
        z, atol = path.at, settings.atol
        velocity = lambda t: alpha-rho*path.f_at(t)
    initial, end = velocity(0.), velocity(duration)
    vstar = float(end[1])
    branch = "I" if alpha[0] <= alpha[1] else "II"
    if not initial[0]>initial[1]>0 or not end[1]>end[0]>0:
        raise NumericalError("initial and terminal nodes did not preserve the oriented switch")
    grid = np.unique(np.r_[np.linspace(0., duration, 241), duration*np.geomspace(1e-7, 1., 77),
                           [tie] if tie is not None and 0 < tie < duration else []])
    v_grid = np.stack([velocity(t) for t in grid], axis=1)
    gaps = v_grid[0]-v_grid[1]
    floor = 64*np.finfo(float).eps*np.maximum(1., np.max(abs(v_grid), axis=0))
    resolved = np.flatnonzero(abs(gaps)>floor)
    switches = []
    for left, right in zip(resolved, resolved[1:]):
        if gaps[left]*gaps[right] >= 0:
            continue
        bracket = [float(grid[left]), float(grid[right])]
        time = brentq(lambda t: float(np.diff(velocity(t))[0]), *bracket, xtol=1e-13)
        v = velocity(time)
        _, jac = f_and_jacobian(z(time))
        acceleration = -rho*jac@v
        switches.append({"time": time, "logit_velocity": v, "bracket": bracket,
                         "gap_bracket": [gaps[left], gaps[right]], "state": sigmoid(z(time)),
                         "difference_slope": float(acceleration[0]-acceleration[1])})
    if not switches:
        raise NumericalError("no sign-bracketed interior switch")

    cuts = [0., *[item["time"] for item in switches], duration]
    A, D = np.zeros(2), np.zeros(2)
    piece_errors = []
    for left, right in zip(cuts, cuts[1:]):
        faster = int(np.argmax(velocity((left+right)/2)))
        integral, error = quad_vec(lambda t: velocity(t)-vstar, left, right, epsabs=1e-11, epsrel=1e-10)
        A[faster] += integral[faster]
        D[1-faster] -= integral[1-faster]
        piece_errors.append(float(error))
    chord = (z(duration)-z(0.))/duration
    velocity_minimum = np.min(v_grid, axis=1)
    wall = float(np.min(sigmoid(-abs(z(duration)))))
    return {"method": settings.method, "coordinates": "physical" if settings.method == "Radau" else "logit",
            "rtol": settings.rtol, "atol": atol, "duration": duration, "branch": branch, "case": case._asdict(),
            "initial_velocity": initial, "terminal_velocity": end, "minimum_sampled_velocity": velocity_minimum,
            "monotone": bool(min(velocity_minimum)>1e-8), "vstar": vstar, "terminal_wall": wall,
            "terminal_state": sigmoid(z(duration)), "switches": switches,
            "chord": chord, "chord_minus_vstar": chord-vstar, "relative_margins": chord/vstar-1,
            "A": A, "D": D, "A_minus_D": A-D, "quadrature_errors": piece_errors,
            "integral_identity_error": A-D-duration*(chord-vstar)}


def verify(winner, duration, tie):
    case = AttackCase(**winner["case"])
    checks = []
    for settings in REPLAY_SETTINGS:
        try:
            checks.append(replay(case, duration, settings, tie))
        except NUMERICAL_ERRORS as error:
            checks.append({"method": settings.method, "error": str(error)})
    good = all(check.get("monotone") and check["terminal_wall"]>1e-7 for check in checks)
    if good:
        first, second = checks
        good = (len(first["switches"]) == len(second["switches"])
                and all(abs(a["time"]-b["time"])<1e-6*duration and a["difference_slope"]*b["difference_slope"]>0
                        for a, b in zip(first["switches"], second["switches"]))
                and all(np.max(abs(row["integral_identity_error"]))<2e-8*duration*row["vstar"] for row in checks)
                and np.max(abs(first["relative_margins"]-second["relative_margins"]))<1e-8)
    return {"scout": winner, "checks": checks, "confirmed_branch": bool(good),
            "confirmed_terminal_deficit": bool(good and all(row["relative_margins"][1]<-RELATIVE_FLOOR for row in checks)),
            "confirmed_other_rescue": bool(good and all(row["relative_margins"][0]>RELATIVE_FLOOR for row in checks)),
            "confirmed_both_deficits": bool(good and all(max(row["relative_margins"])<-RELATIVE_FLOOR for row in checks))}


def survey(seed, count, replay_count):
    rng = np.random.default_rng(seed)
    counts, branch_counts = Counter(), {"I": Counter(), "II": Counter()}
    finalists = {"I": [], "II": []}
    best_joint = None
    for index in range(count):
        counts["designs_attempted"] += 1
        try:
            designed = tie_case(rng, index)
            if designed is None:
                continue
            counts["admissible_tie_designs"] += 1
            case, tie = designed
            row = scout(case)
        except NUMERICAL_ERRORS:
            counts["numerical_failures"] += 1
            continue
        if row is None:
            continue
        margin = row["relative_margins"]
        branch = row["branch"]
        counts["monotone_switches"] += 1
        branch_counts[branch]["switches"] += 1
        score = float(max(margin))
        if best_joint is None or score < best_joint[0]:
            best_joint = (score, row)
        if score < -RELATIVE_FLOOR:
            counts["joint_deficit_scouts"] += 1
            emit({"kind": "joint_deficit_replay", **verify(row, 1., tie)})
        if margin[1] < -RELATIVE_FLOOR and margin[0] > RELATIVE_FLOOR:
            counts["own_deficit_other_rescues"] += 1
            branch_counts[branch]["own_deficit_other_rescues"] += 1
            finalists[branch].append((float(margin[1]), row, tie))
    for branch, rows in finalists.items():
        for _, winner, tie in sorted(rows, key=lambda item: item[0])[:replay_count]:
            emit({"kind": "rescued_deficit_replay", "branch": branch, **verify(winner, 1., tie)})
    emit({"kind": "summary", "seed": seed, "counts": counts, "branches": branch_counts,
          "closest_joint_scout": best_joint[1] if best_joint else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--replay", type=int, default=2, help="number of strongest rescued deficits to replay per branch")
    parser.add_argument("--case", help="replay a single AttackCase JSON input")
    parser.add_argument("--archived", action="store_true", help="report the archived weakest joint C12a margin")
    parser.add_argument("--duration", type=float, default=1.)
    args = parser.parse_args()
    if min(args.count, args.replay) < 0 or not np.isfinite(args.duration) or not 0 < args.duration <= 1000:
        parser.error("expected nonnegative counts and a duration in (0,1000]")
    if args.archived or args.case:
        case = ARCHIVED if args.archived else AttackCase(**json.loads(args.case))
        row = scout(case, args.duration)
        emit({"kind": "single_replay", **verify(row, args.duration, None)} if row else
             {"kind": "single_replay_no_switch", "case": case._asdict()})
    else:
        if args.duration != 1.:
            parser.error("a custom duration requires a selected case")
        survey(args.seed, args.count, args.replay)


if __name__ == "__main__":
    main()
