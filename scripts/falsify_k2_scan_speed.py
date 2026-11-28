"""Test finite scan-2 logit speed domination after matching at two rates."""

import argparse
import json

import numpy as np

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, SolverSettings, f, initial_velocity, logit, solve_flow
from falsify_k2_scan_curve import Scans, fit_scout
from falsify_k2_search import ScoutFailure, solve_to_match
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


def speed_margin(case, control=None):
    r, s = case.rho1, case.rho2
    a = np.array(case.alpha1)
    z0 = logit(case.u0)
    if (np.linalg.norm(initial_velocity(r, a, z0)) < 1e-8 or
            abs(case.u0[0]-case.u0[1])+abs(a[0]-a[1]) < 1e-8):
        raise ScoutFailure("excluded initial condition")
    if control is None:
        middle, dr, da = solve_to_match(r, a, case.u0)
        if min(np.min(middle), 1-np.max(middle)) < 1e-6:
            raise ScoutFailure("shooting chart at occupancy wall")
        b, _ = fit_scout(Scans(case.name, np.array(case.u0), middle), s, a-(s-r)*np.linalg.solve(da, dr))
        z = logit(middle)
    else:
        base, shot, _, _ = shoot(case, control, False)
        z, b = base.z, shot.alpha
    delta = (r/s)*b-a
    vel = b - s*f(z)
    scaled = (1-r/s)*np.max(abs(vel))
    return dict(case=case._asdict(), alpha2=b, delta=delta, same_sign=bool(np.prod(delta) > 0),
                velocity=vel, margin=np.max(abs(delta))-scaled,
                relative_margin=1-scaled/np.max(abs(delta)), method=control.method if control else "physical")


def secant_margin(case, control, width=None):
    """Try to make the endpoint speed exceed the mean velocity on the preceding window."""
    r, a, z = case.rho1, np.array(case.alpha1), logit(case.u0)
    if np.linalg.norm(initial_velocity(r,a,z)) < 1e-8:
        raise ScoutFailure("excluded stationary initial data")
    flow = solve_flow(r, a, z, 1., control, dense_output=True)
    h = np.array([width]) if width is not None else np.unique(np.r_[np.geomspace(.005,1.,20),np.linspace(.1,1,20)])
    chord = (flow.z[:,None] - flow.at(1-h)) / h
    velocity = a-r*f(flow.z)
    speed = np.max(abs(velocity))
    if speed < 1e-9 or abs(case.u0[0]-case.u0[1])+abs(a[0]-a[1]) < 1e-8:
        raise ScoutFailure("velocity or heterogeneity under the sampling floor")
    norms = np.max(abs(chord),axis=0)
    margin = norms/speed-1
    j = np.argmin(margin)
    return dict(case=case._asdict(), method=control.method, width=h[j], relative_margin=margin[j],
                margin=norms[j]-speed, endpoint_velocity=velocity, chord_velocity=chord[:,j])


def precise_secant(case, width, digits):
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow
    with mp.workdps(digits+12):
        r, h = mp.mpf(str(case.rho1)), mp.mpf(str(width))
        a = tuple(mp.mpf(str(value)) for value in case.alpha1)
        x = tuple(mp.mpf(str(value)) for value in case.u0)
        early, end = (taylor_flow(x,r,a,t) for t in (1-h,1))
        vel = [a[i]-r*(end[i]-end[1-i])/(end[i]*(1-end[i])) for i in range(2)]
        chord = [mp.log(y*(1-xi)/(xi*(1-y)))/h for xi,y in zip(early,end)]
        v, c = max(map(abs,vel)), max(map(abs,chord))
        return dict(case=case._asdict(), width=width, digits=digits,
                    relative_margin=mp.nstr(c/v-1,digits), margin=mp.nstr(c-v,digits))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", action="append")
    p.add_argument("--count", type=int, default=1200)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--secant", action="store_true")
    p.add_argument("--width", type=float)
    p.add_argument("--digits", type=int, help="verify one single-path speed margin by physical Taylor integration")
    args=p.parse_args()
    if args.width is not None and not 0 < args.width <= 1:
        p.error("the velocity window must lie inside the first scan interval")
    if args.digits is not None and (not args.case or not args.secant or args.width is None or args.digits < 30):
        p.error("Taylor verification requires --case, --secant, --width and at least 30 digits")
    if args.case:
        for raw in args.case:
            c=AttackCase(**json.loads(raw))
            if args.digits is not None:
                emit(precise_secant(c,args.width,args.digits))
                continue
            for control in (SolverSettings(1e-12,1e-14,"DOP853"), SolverSettings(1e-13,1e-15,"Radau")):
                emit(secant_margin(c, control,args.width) if args.secant else speed_margin(c, control))
        return
    rng = np.random.default_rng(args.seed)
    accepted = [0,0]
    negative = [0,0]
    worst = [None,None]
    for n in range(args.count):
        r, gap = 10**rng.uniform(-2.8, 1.3), 10**rng.uniform(-3., 1.)
        z = rng.uniform(-9,9,2)
        x = 1/(1+np.exp(-z))
        if n % 3 == 0:
            a = rng.uniform(-16,16,2)
        elif n % 3 == 1:
            a = rng.uniform(-4.,4.,2) + rng.uniform(-13.,13.)
        else:
            a = r*f(z) + rng.uniform(-.2,.2,2) + rng.uniform(-3.,3.)
        if max(abs(a))>50:
            continue
        c = AttackCase(f"scan-speed-{n}",r,r+gap,tuple(a),tuple(x),1.)
        try:
            row = secant_margin(c, SolverSettings()) if args.secant else speed_margin(c)
        except (ValueError, ArithmeticError, NumericalError, np.linalg.LinAlgError):
            continue
        k=int(np.prod(row["endpoint_velocity"])>0) if args.secant else int(row["same_sign"])
        accepted[k]+=1
        negative[k]+=row["relative_margin"] < -1e-8
        if worst[k] is None or row["relative_margin"]<worst[k]["relative_margin"]:
            worst[k]=row
    emit(dict(accepted=accepted, negative=negative, worst=worst, seed=args.seed, attempts=args.count))


if __name__ == "__main__":
    main()
