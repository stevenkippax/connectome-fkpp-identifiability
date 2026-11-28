"""Force an interior switch in the fastest logit coordinate and test the scan-2 speed chord."""

import argparse
import json
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_finite_kernel import response, velocity_window
from falsify_k2_kernel_corners import double_flip
from falsify_k2_flow import NumericalError, SolverSettings, f, initial_velocity, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_two_rho import emit

REPLAY_SETTINGS = (SolverSettings(1e-12,1e-14,"DOP853"),SolverSettings(1e-13,1e-15,"Radau"))
NUMERICAL_ERRORS = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


def tie_case(rng, index):
    """Pick a time where |z'0|=|z'1|, then recover an admissible time-zero state."""
    x = 1 / (1 + np.exp(-rng.uniform(-8., 7., 2)))
    rho = 10 ** rng.uniform(-2.6, 1.4)
    speed = 10 ** rng.uniform(-2.6, 1.4)
    direction = np.array([1., -1. if index % 3 == 0 else 1.])
    alpha = rho*f(logit(x)) + speed*direction*rng.choice([-1., 1.])
    if max(abs(alpha)) > 50:
        return
    tie = rng.uniform(.002, .998)

    def backwards(t, state):
        return rho*(state - state[::-1]) - alpha*state*(1-state)

    def wall(t, state):
        return min(np.min(state), 1.-np.max(state)) - 1e-5

    wall.terminal = True
    sol = solve_ivp(backwards, (0., tie), x, events=wall, method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success or len(sol.t_events[0]):
        return
    start = sol.y[:, -1]
    if np.linalg.norm(initial_velocity(rho, alpha, logit(start))) < 1e-8:
        return
    if abs(start[0]-start[1])+abs(alpha[0]-alpha[1]) < 1e-8:
        return
    return AttackCase(f"speed-tie-{index}",rho,rho+.001,tuple(alpha),tuple(start),1.), tie


def free_cases(rng, count):
    for index in range(count):
        r = 10**rng.uniform(-3, 2.6)
        z = rng.uniform(-11.45, 11.45, 2)
        x = 1/(1+np.exp(-z))
        if index % 3 == 0:
            a = rng.uniform(-45., 45., 2)
        elif index % 3 == 1:
            a = r*f(z) + 10**rng.uniform(-5., 1.)*rng.uniform(-1., 1., 2)
        else:
            a = rng.uniform(-40., 40.) + rng.uniform(-5., 5., 2)
        if max(abs(a)) > 50 or np.linalg.norm(initial_velocity(r,a,z)) < 1e-8:
            continue
        yield AttackCase(f"operator-free-{index}",r,r+.001,tuple(a),tuple(x),1.), None


def collapse_cases(rng, count):
    """Start far from the diagonal with negative local growth and vary the window length."""
    for index in range(count):
        x = (.85,.03) if index % 2 == 0 else (rng.uniform(.52,.999),10**rng.uniform(-4.,-.37))
        r = 10**rng.uniform(-.15,.8)
        a = np.sort(-10**rng.uniform(-.55,1.6,2))
        width = 10**rng.uniform(-1.65,np.log10(min(8.,50./max(abs(a)))))
        yield AttackCase(f"collapse-{index}",r*width,r*width+.001,tuple(a*width),tuple(x),1.), None


def _speed_gap(velocity):
    return np.abs(velocity[0])-np.abs(velocity[1])


def _gap_floor(velocity):
    return 64*np.finfo(float).eps*np.maximum(1., np.max(np.abs(velocity),axis=0))


def _orbit_history(path, start, duration, rho, alpha):
    def crossing(section):
        left, right = float(section(start)), float(section(path.z))
        root = None
        # At either diagonal, the transverse velocity has the fixed sign of the
        # corresponding growth difference or sum. Opposite endpoint signs locate a unique crossing.
        if left * right < 0:
            root = brentq(lambda t: float(section(path.at(t))), 0., duration, xtol=1e-13)
        return {"initial_logit_value": left, "terminal_logit_value": right, "crossing_time": root,
                "bracket": [0.,duration] if root is not None else None}

    grid = np.unique(np.r_[np.linspace(0.,duration,401), duration*np.geomspace(1e-8,1.,181)])
    velocities = alpha[:,None]-rho*path.f_at(grid)
    gaps = _speed_gap(velocities)
    usable = np.flatnonzero(np.abs(gaps)>_gap_floor(velocities))
    switches = []
    for left,right in zip(usable,usable[1:]):
        if gaps[left]*gaps[right] < 0:
            edge = (float(grid[left]),float(grid[right]))
            root = brentq(lambda t: float(_speed_gap(alpha-rho*path.f_at(t))), *edge, xtol=1e-13)
            switches.append({"bracket": edge, "endpoint_gaps": [float(gaps[left]),float(gaps[right])],
                             "crossing_time": root, "state": sigmoid(path.at(root)),
                             "logit_velocity": alpha-rho*path.f_at(root)})

    return {"initial_state": sigmoid(start), "terminal_state": sigmoid(path.z),
            "growth_difference": float(alpha[0]-alpha[1]), "growth_sum": float(sum(alpha)),
            "rank": crossing(lambda z: z[0]-z[1]), "anti_diagonal": crossing(lambda z: z[0]+z[1]),
            "sampled_speed_switches": switches}


def diagnostic(case, control, tie=None, duration=1., *, history=False):
    r, a = case.rho1, np.asarray(case.alpha1)
    start = logit(case.u0)
    if (np.linalg.norm(initial_velocity(r,a,start)) < 1e-8 or
            abs(case.u0[0]-case.u0[1])+abs(a[0]-a[1]) < 1e-8):
        raise NumericalError("excluded initial data")
    initial = a-r*f(start)
    if max(abs(initial)) > 500:
        # A trial logit step can overflow on an extreme wall before its error is estimated.
        control = replace(control,first_step=min(duration,.01/max(abs(initial))))
    path = solve_flow(r, a, start, duration, control, dense_output=True)
    terminal = a-r*path.f
    chord = (path.z-start)/duration
    if np.max(abs(terminal)) < 1e-8:
        raise NumericalError("terminal speed below resolution")
    end, average = velocity_window(path, 0., duration, r, control)
    if np.linalg.cond(average) > 1e9:
        raise NumericalError("ill-conditioned average velocity propagator")
    operator = np.linalg.solve(average.T,end.T).T
    speeds = np.stack((initial,terminal),axis=1)
    speed_gaps = _speed_gap(speeds)
    strict_switch = (speed_gaps[0]*speed_gaps[1] < 0 and np.all(np.abs(speed_gaps)>_gap_floor(speeds)))
    monotone_direction = 1 if np.min(initial) > 0 else -1 if np.max(initial) < 0 else 0
    chord_speed, terminal_speed = np.max(abs(chord)), np.max(abs(terminal))
    return dict(case=case._asdict(), method=control.method, rtol=control.rtol, atol=control.atol,
                width=duration, tie_time=tie,
                dominant_switched=bool(np.argmax(abs(initial)) != np.argmax(abs(terminal))),
                endpoint_speed_gaps=speed_gaps, strict_dominant_switch=bool(strict_switch),
                monotone_direction=monotone_direction,
                opposed=bool(np.prod(initial)<0), initial_velocity=initial, terminal_velocity=terminal,
                chord=chord, secant_margin=chord_speed-terminal_speed,
                relative_margin=chord_speed/terminal_speed-1,
                speed_to_chord_ratio=terminal_speed/chord_speed if chord_speed else None,
                inverse_operator=operator, operator_excess=np.linalg.norm(operator,ord=np.inf)-1,
                identity_defect=np.max(abs(operator@chord-terminal)),
                **({"orbit_history": _orbit_history(path,start,duration,r,a)} if history else {}))


def _replay_switch_winners(best):
    replays = {}
    for _, winner in best.values():
        case = AttackCase(**winner["case"])
        if case.name in replays:
            continue
        checks = []
        for control in REPLAY_SETTINGS:
            try:
                checks.append(diagnostic(case,control,winner["tie_time"],winner["width"],history=True))
            except NUMERICAL_ERRORS as error:
                checks.append({"method": control.method, "error": str(error)})
        switch_confirmed = all(check.get("strict_dominant_switch")
                               and np.array_equal(np.sign(check["endpoint_speed_gaps"]),
                                                  np.sign(winner["endpoint_speed_gaps"]))
                               for check in checks)
        direction = winner["monotone_direction"]
        replays[case.name] = {
            "switch_confirmed": switch_confirmed,
            "monotone_switch_confirmed": bool(switch_confirmed and direction
                                               and all(check["monotone_direction"] == direction for check in checks)),
            "checks": checks,
        }
    return replays


def reverse_fit(case, r, control):
    """Fix the high-rate collapse path, reconstruct the low-rate shot, and check Leg 1."""
    s, b = case.rho1, np.asarray(case.alpha1)
    z0 = logit(case.u0)
    initial_scale = max(1.,np.max(abs(b-s*f(z0))))
    control = replace(control,first_step=.005/initial_scale)
    v = solve_flow(s,b,z0,1.,control,dense_output=True)
    shot = shoot_alpha(r,z0,v.z,b,control)
    u = solve_flow(r,shot.alpha,z0,1.,control,dense_output=True)
    k = r/s
    class Window:
        @staticmethod
        def at(t):
            return v.at(k+t)

    P,U = velocity_window(Window,0.,1.-k,s,control)
    nodes,weights = np.polynomial.legendre.leggauss(16 if control.method=="DOP853" else 28)
    early = response(u,v,k,1.,r,(1+nodes)/2,weights/2,control)
    pure = np.linalg.solve(U.T,P.T).T
    product = pure@early
    delta = k*b-shot.alpha
    velocity = b-s*v.f
    return dict(rho1=r,rho2=s,alpha1=shot.alpha,alpha2=b,u0=case.u0,method=control.method,
                scan2_defect=np.max(abs(u.z-v.z)), kappa=k, delta=delta,
                interval_speed_operator=pure, pure_norm=np.linalg.norm(pure,ord=np.inf),
                product=product, product_norm=np.linalg.norm(product,ord=np.inf),
                relative_speed_margin=1-(1-k)*np.max(abs(velocity))/np.max(abs(delta)),
                velocity_identity_defect=np.max(abs((1-k)*velocity+product@delta)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=1500)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--design", choices=("tie", "free", "cross", "collapse"), default="tie")
    p.add_argument("--duration",type=float,default=1.,help="width of the single-flow replay window")
    p.add_argument("--fit-rho",type=float,help="fix this case as the high-rate flow and fit the specified lower rate")
    p.add_argument("--case", help="reintegrate a forward initial-value case independently with both solvers")
    args = p.parse_args()
    if args.fit_rho is not None and not args.case:
        p.error("select the fixed high-rate flow with --case")
    if not 0 < args.duration <= 1000 or (args.duration != 1 and not args.case):
        p.error("a custom positive window width requires a selected case")
    if args.case:
        case = AttackCase(**json.loads(args.case))
        if args.fit_rho is not None and (not .001 <= args.fit_rho < case.rho1 or args.duration != 1):
            p.error("choose a lower positive rate and use the unit first scan interval")
        for control in REPLAY_SETTINGS:
            if args.fit_rho is None:
                emit(diagnostic(case, control,duration=args.duration,history=True))
            else:
                emit(reverse_fit(case,args.fit_rho,control))
        return
    rng = np.random.default_rng(args.seed)
    counts = dict(attempts=args.count, accepted=0, switched=0, opposed=0, operator_over_one=0,
                  negative_chord=0, poor_identity=0, resolved_switched=0, monotone_resolved_switched=0)
    best = {}
    switched_best = {}
    monotone_switched_best = None
    if args.design == "tie":
        designs = (tie_case(rng,index) for index in range(args.count))
    elif args.design == "free":
        designs = free_cases(rng,args.count)
    elif args.design == "collapse":
        designs = collapse_cases(rng,args.count)
    else:
        # Move the end of an event-locked orbit into the unit velocity window.
        designs = ((case._replace(rho1=case.rho1*(1+case.tau),
                                  rho2=case.rho1*(1+case.tau)+.001,
                                  alpha1=tuple(np.asarray(case.alpha1)*(1+case.tau)),tau=1.), None)
                   for case in double_flip(args.seed,args.count)
                   if max(abs(np.asarray(case.alpha1)))*(1+case.tau) <= 50
                   and case.rho1*(1+case.tau) <= 999.999)
    for result in designs:
        if result is None:
            continue
        case, tie = result
        try:
            row = diagnostic(case, SolverSettings(), tie)
        except NUMERICAL_ERRORS:
            continue
        if row["identity_defect"] > 1e-8 * max(1., np.max(abs(row["terminal_velocity"]))):
            counts["poor_identity"] += 1
            continue
        counts["accepted"] += 1
        counts["switched"] += row["dominant_switched"]
        counts["resolved_switched"] += row["strict_dominant_switch"]
        counts["opposed"] += row["opposed"]
        counts["operator_over_one"] += row["operator_excess"] > 1e-8
        counts["negative_chord"] += row["relative_margin"] < -1e-8
        if row["strict_dominant_switch"] and row["monotone_direction"]:
            counts["monotone_resolved_switched"] += 1
            score = -row["relative_margin"]
            if monotone_switched_best is None or score > monotone_switched_best[0]:
                monotone_switched_best = (score,row)
        for label, score in (("operator",row["operator_excess"]),("chord",-row["relative_margin"])):
            if label not in best or score > best[label][0]:
                best[label] = (score,row)
            if row["strict_dominant_switch"] and (label not in switched_best or score > switched_best[label][0]):
                switched_best[label] = (score,row)
    replay_best = dict(switched_best)
    if monotone_switched_best is not None:
        replay_best["monotone_chord"] = monotone_switched_best
    emit(dict(counts=counts, design=args.design, seed=args.seed, best={k: pair[1] for k,pair in best.items()},
              switched_best={k: pair[1] for k,pair in switched_best.items()},
              monotone_switched_best=monotone_switched_best[1] if monotone_switched_best is not None else None,
              switched_replays=_replay_switch_winners(replay_best)))


if __name__ == "__main__":
    main()
