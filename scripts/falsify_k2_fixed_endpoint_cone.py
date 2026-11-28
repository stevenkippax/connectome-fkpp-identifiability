"""Continue the initial decreasing cone and its maximum speed at fixed K2 scans."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import iter_cases
from falsify_k2_flow import NumericalError, branch_derivative, f, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_phase_clock import _solve
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_scan_curve import Scans, fit_scout
from falsify_k2_search import ScoutFailure, solve_to_match
from falsify_k2_two_rho import emit


ERRORS = (NumericalError, ScoutFailure, ArithmeticError, ValueError, np.linalg.LinAlgError)
FLOOR = 2e-9


def _target(name, start, alpha, anchor, lo, hi):
    if max(abs(alpha)) >= 50:
        raise ValueError("the source growth is outside the box")
    target = solve_to_match(anchor, alpha, start)[0]
    if np.min(np.r_[start,1-start,target,1-target])<=1e-6:
        raise ValueError("the scans sit too near a wall")
    if np.max(np.abs(start-target))<2e-8:
        raise ValueError("the scans are too close to stationarity")
    return dict(name=name,start=start,target=target,lo=lo,hi=hi)


def designs(seed, count):
    named = (UPWARD_POCKET, *iter_cases(random_count=0))
    for case in named:
        a, x = (np.asarray(value) for value in (case.alpha1,case.u0))
        velocity = a-case.rho1*f(logit(x))
        if np.min(velocity)>FLOOR:
            a,x,velocity = -a,1-x,-velocity
        if np.max(velocity)<-FLOOR and case.rho2<=12:
            try:
                yield _target(case.name,x,a,case.rho1,case.rho1,case.rho2)
            except ERRORS:
                continue
    rng = np.random.default_rng(seed)
    for index in range(count):
        family = ("interior", "anti-diagonal", "low-wall", "high-wall", "mixed-growth", "speed-tie")[index%6]
        if family == "anti-diagonal":
            x0 = rng.uniform(.025,.975)
            x = np.array([x0,np.clip(1-x0+rng.uniform(-.13,.13),.003,.997)])
        elif family in ("low-wall","high-wall"):
            x = np.array([10**rng.uniform(-3.75,-1.0),rng.uniform(.02,.85)])
            if family == "high-wall":
                x = 1-x
        else:
            x = sigmoid(rng.uniform(-3.,3.,2))
        fx = f(logit(x))
        hi = max(.009,min(13., 38/max(1.,np.abs(fx).max()))*10**rng.uniform(-1.25,0.))
        lo = max(.001,hi*10**rng.uniform(-1.9,-.15))
        anchor = lo if index%7==0 else hi
        fast = 10**rng.uniform(-1.45,.9)
        slow = fast*10**rng.uniform(-6.,-.45)
        if family=="speed-tie":
            slow = fast*rng.uniform(.82,1.19)
        elif index%4==0:
            slow = fast*rng.uniform(.1,1.)
        speeds = np.array([slow,fast])
        if rng.integers(2):
            speeds = speeds[::-1]
        alpha = anchor*fx-speeds
        if family=="mixed-growth" and np.prod(alpha)>=0:
            continue
        try:
            yield _target(f"{family}-{index:03d}",x,alpha,anchor,lo,hi)
        except ERRORS:
            continue


def _branch(case, rhos, settings=None, guesses=None, seed=None):
    x, y = (np.asarray(case[key]) for key in ("start","target"))
    z0,z1 = logit(x),logit(y)
    chart = Scans(case["name"],x,y)
    initial_mix = f(z0)
    alpha = z1-z0 if seed is None else seed
    slope, prior = np.zeros(2),0.
    points = []
    for index,r in enumerate(rhos):
        guess = alpha+(r-prior)*slope if guesses is None else guesses[index]
        try:
            if settings is None:
                alpha,slope = fit_scout(chart,r,guess)
                defect = None
                condition = None
            else:
                shot = shoot_alpha(r,z0,z1,guess,settings,match_tol=8e-12)
                alpha,slope = shot.alpha,branch_derivative(shot.flow)
                condition = float(np.linalg.cond(shot.flow.sensitivity[:,1:]))
                separate = _solve(r,alpha,x,1.,settings,dense=False)[0].y[:,-1]
                defect = float(np.max(np.abs(separate-y)))
                if condition>1e8 or defect>2e-10:
                    raise NumericalError("unresolved rank or independent fixed-scan defect")
        except ERRORS as exception:
            return points,{"rho":r,"reason":str(exception)}
        prior = r
        vel = alpha-r*initial_mix
        active = int(np.argmin(vel))
        points.append(dict(rho=r,alpha=alpha,initial_velocity=vel,dvelocity_dr=slope-initial_mix,
                           M=-vel[active],active=active,target_defect=defect,jacobian_condition=condition))
    return points,None


def _assess(points):
    if len(points)<2:
        return None
    velocities = np.array([p["initial_velocity"] for p in points])
    slow = np.max(velocities,axis=1)
    if np.max(slow[[0,-1]])>=-FLOOR:
        return None
    speeds = np.array([p["M"] for p in points])
    gaps = velocities[:,0]-velocities[:,1]
    drop = int(np.argmin(np.diff(speeds)))
    return dict(cone_peak=float(np.max(slow[1:-1])),cone_peak_index=int(np.argmax(slow[1:-1])+1),
                min_M_step=float(speeds[drop+1]-speeds[drop]),M_step_indices=[drop,drop+1],
                tie_brackets=[(i,i+1) for i in range(len(gaps)-1) if gaps[i]*gaps[i+1]<0
                              and min(abs(gaps[[i,i+1]]))>FLOOR])


def finite_speed_ratio(points):
    rates = np.array([p["rho"] for p in points])
    slow, fast = np.triu_indices(len(points), k=1)
    relative = rates[slow]/rates[fast]
    speeds = -np.array([p["initial_velocity"] for p in points])
    denominator = (1-relative)*np.max(speeds[fast],axis=1)
    terms = speeds[slow]-relative[:,None]*speeds[fast]
    ratios = terms/denominator[:,None]
    pair, node = np.unravel_index(np.argmax(ratios), ratios.shape)
    i, j = slow[pair], fast[pair]
    return dict(ratio=ratios[pair,node],ratio_excess=(np.max(terms[pair])-denominator[pair])/denominator[pair],
                pairs=len(slow),node=node,rates=rates[[i,j]],indices=[i,j],speed_vectors=speeds[[i,j]],
                numerator=terms[pair,node],denominator=denominator[pair])


def replay(case,rhos,scout_points):
    output=[]
    for settings in SETTINGS:
        guesses = [p["alpha"] for p in scout_points]
        points,unresolved = _branch(case,rhos,settings,guesses)
        if unresolved:
            output.append(dict(method=settings.method,unresolved=unresolved,points=points))
            continue
        reverse,reverse_unresolved = _branch(case,rhos[::-1],settings,seed=points[-1]["alpha"])
        agreement = max((np.max(abs(p["alpha"]-q["alpha"])) for p,q in zip(points,reverse[::-1])),default=None)
        if unresolved or reverse_unresolved or agreement is None or agreement>2e-8:
            output.append(dict(method=settings.method,unresolved=unresolved,reverse_unresolved=reverse_unresolved,
                               direction_defect=agreement,points=points))
            continue
        counts = _assess(points)
        ties=[]
        if counts:
            x = logit(case["start"])
            y = logit(case["target"])
            start_mix = f(x)
            for i,j in counts["tie_brackets"]:
                a,b = [points[k] for k in (i,j)]
                raw = [p["initial_velocity"][0]-p["initial_velocity"][1] for p in (a,b)]
                lo,hi = a["rho"],b["rho"]

                def at(r):
                    weight = (r-lo)/(hi-lo)
                    guess = a["alpha"]+weight*(b["alpha"]-a["alpha"])
                    shot = shoot_alpha(r,x,y,guess,settings,match_tol=8e-12)
                    return shot.alpha-r*start_mix

                def gap(r):
                    speed = at(r)
                    return speed[0]-speed[1]

                root = brentq(gap,lo,hi,xtol=1e-13)
                ties.append(dict(rho=root,bracket=[lo,hi],bracket_values=raw,initial_velocity=at(root)))
        output.append(dict(method=settings.method,rtol=settings.rtol,atol=settings.atol,unresolved=None,
                           direction_defect=agreement,points=points,assessment=counts,ties=ties,
                           finite_speed_ratio=finite_speed_ratio(points) if counts else None))
    return dict(case=case,replays=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--samples",type=int,default=17,help="number of log-spaced fits including endpoints")
    parser.add_argument("--case",help="explicit JSON with fixed start, target, lo and hi")
    args = parser.parse_args()
    if not (0<=args.count<=260 and 14<=args.samples<=61):
        parser.error("use at most 260 designs and 14–61 log-spaced fits")
    if args.case:
        case = json.loads(args.case)
        if not .001 <= case["lo"] < case["hi"] <= 1000:
            parser.error("explicit endpoint rates must satisfy .001 <= lo < hi <= 1000")
        rhos = np.geomspace(case["lo"],case["hi"],args.samples)
        points,error = _branch(case,rhos)
        emit({"stage":"case",**(replay(case,rhos,points) if not error else {"case":case,"unresolved":error})})
        return
    pool,counts = [],Counter()
    for case in designs(args.seed,args.count):
        counts["generated"] += 1
        rhos = np.geomspace(case["lo"],case["hi"],args.samples)
        points,error = _branch(case,rhos)
        if error:
            counts["numerically unresolved"] += 1
            continue
        outcome = _assess(points)
        if outcome is None:
            counts["endpoints not both strictly decreasing"] += 1
            continue
        outcome["finite_speed_ratio"] = finite_speed_ratio(points)
        pool.append((case,rhos,points,outcome))
        counts["admitted families"] += 1
        counts["interior cone violations"] += outcome["cone_peak"]>FLOOR
        counts["M decreasing families"] += outcome["min_M_step"]<-FLOOR
        counts["active switches"] += len(outcome["tie_brackets"])
        emit(dict(stage="scout",case=case,assessment=outcome))
    picks={}
    for label,query,key in (
        ("closest cone exit",pool,lambda row:-row[3]["cone_peak"]),
        ("largest speed decrease",pool,lambda row:row[3]["min_M_step"]),
        ("strongest switching family",[row for row in pool if row[3]["tie_brackets"]],lambda row:row[3]["min_M_step"]),
    ):
        for row in sorted(query,key=key)[:2]:
            picks.setdefault(row[0]["name"],(row,[]))[1].append(label)
    for (case,rhos,points,_),labels in picks.values():
        emit({"stage":"replay","selection":labels,**replay(case,rhos,points)})
    emit(dict(stage="summary",counts=counts,seed=args.seed,samples=args.samples))


if __name__=="__main__":
    main()
