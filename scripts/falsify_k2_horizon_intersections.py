"""Search positive-time self-intersections of the declining K2 horizon vector."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize_scalar

from falsify_k2_async_intersections import _segment_seeds
from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f, logit, sigmoid, solve_flow
from falsify_k2_initial_clock_operator import CONTROLS, barrier_designs
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_secant_operator import tie_case
from falsify_k2_two_rho import emit


REBOUNDS = tuple(AttackCase(f"rebound-{r:g}",r,r+.001,(-25.,-4.),(.9997,.91),1.) for r in (.2,.02))
VARIANCE = AttackCase("T27-variance-flip",.8,.801,(-15.,2.),tuple(sigmoid(np.array([7.,10.06]))),1.)
STRONG = AttackCase("rounded-variance-flip",.5,.501,(-2.,-12.),(.999,.98),1.)
ANCHORS = (*REBOUNDS,VARIANCE,STRONG,*CONTROLS)
ANGLE_FLOOR = 5e-4


@dataclass(frozen=True)
class Curve:
    case: AttackCase
    sample: object
    scale: float
    oriented_alpha: np.ndarray
    oriented_start: np.ndarray
    reflected: bool

    def point(self,t):
        x, w, k = self.sample(t)
        average = k/t
        singular = np.linalg.svd(average,compute_uv=False)
        h = np.linalg.solve(average,w)
        derivative = np.linalg.solve(average,w-h)/t
        return {"time":t,"h":h,"derivative":derivative,"state":x,"speed":w,
                "condition":singular[0]/max(singular[1],1e-300),"smallest_singular":singular[1],
                "wall":np.min(np.minimum(x,1-x))}


def prepare(case,settings,horizon,physical=False):
    r = case.rho1
    a,x = np.asarray(case.alpha1),np.asarray(case.u0)
    z = logit(x)
    w = r*f(z)-a
    reflected = bool(np.max(w)<-1e-9)
    if reflected:
        a,x,z,w = -a,1-x,-z,-w
    if np.min(w)<=1e-9 or np.linalg.norm(w*x*(1-x))<1e-8 or abs(x[0]-x[1])+abs(a[0]-a[1])<1e-8:
        raise ValueError("initial condition is outside the nontrivial strictly declining cone")
    if physical:
        def rhs(t,y):
            x = y[:2]
            p = x*(1-x)
            force = a*p-r*(x-x[::-1])
            jacobian = np.diag(a*(1-2*x)-r)+np.array([[0.,r],[r,0.]])
            return np.r_[force,(jacobian@y[2:].reshape(2,2)+np.diag(p)).ravel()]

        flow = solve_ivp(rhs,(0.,horizon),np.r_[x,np.zeros(4)],method=settings.method,
                         rtol=settings.rtol,atol=settings.atol,dense_output=True)
        if not flow.success:
            raise NumericalError(flow.message)

        def sample(t):
            at = flow.sol(t)
            x = at[:2]
            p = x*(1-x)
            return x,-rhs(t,at)[:2]/p,at[2:].reshape(2,2)/p[:,None]
    else:
        flow = solve_flow(r,a,z,horizon,settings,sensitivities=True,dense_output=True)

        def sample(t):
            x = sigmoid(flow.at(t))
            return x,r*flow.f_at(t)-a,flow.sensitivity_at(t)[:,1:]

    return Curve(case,sample,float(np.max(w)),a,x,reflected)


def _canonical(curve,a,b):
    rate = a*curve.case.rho1
    growth = a*curve.oriented_alpha
    tau = (b-a)/a
    wall = np.min(np.minimum(curve.oriented_start,1-curve.oriented_start))
    inside = .001<=rate<=1000 and np.max(abs(growth))<=50 and .001<=tau<=1000 and wall>=1e-5
    return {"rho":rate,"alpha":growth,"u0":curve.oriented_start,"tau":tau,"in_box":bool(inside)}


def _allowed(point,scale):
    return (point["wall"]>1e-8 and point["condition"]<1e8 and point["smallest_singular"]>1e-9
            and np.min(point["speed"])>1e-9 and np.min(point["h"])>1e-9 and np.max(point["h"])>.015*scale)


def _separated(a,b):
    return b-a>=max(.003,.13*a)


def _comparison(curve,clocks):
    a,b = clocks
    u,v = (curve.point(t) for t in clocks)
    jac = np.column_stack((u["derivative"],v["derivative"]))
    length = np.linalg.norm(jac,axis=0)
    angle = np.linalg.det(jac)/np.prod(length) if min(length)>0. else 0.
    midpoint = (u["h"]+v["h"])/2
    middle = [curve.point(t) for t in np.linspace(a,b,41)[1:-1]]
    excursion = max(np.linalg.norm(point["h"]-midpoint) for point in middle)
    gap = np.linalg.norm(u["h"]-v["h"])
    physical_separation = np.max(abs(u["state"]-v["state"]))
    gate = bool(_separated(a,b) and excursion>max(2.2*gap,1e-5*curve.scale)
                and physical_separation>1e-4 and all(_allowed(q,curve.scale) for q in (u,v,*middle)))
    canonical = _canonical(curve,a,b)
    return {"times":clocks,"points":[u,v],"h_gap":gap,"gap_over_excursion":gap/max(excursion,1e-300),
            "excursion":excursion,"gap_over_initial_speed":gap/curve.scale,
            "gap_vector":u["h"]-v["h"],"determinant":np.linalg.det(jac),"tangent_sine":angle,
            "tangent_norms":length,"physical_separation":physical_separation,"nonlocal_gate":gate,
            "canonical":canonical,"noncollinear":bool(abs(angle)>ANGLE_FLOOR and min(length)>1e-7*curve.scale)}


def _refine(curve,seed,bounds):
    lo,hi = bounds
    span = hi-lo
    if lo[1]<=hi[0]:
        raise ValueError("overlapping refinement windows")

    def values(u):
        return [curve.point(t) for t in lo+span*u]

    def residual(u):
        a,b = values(u)
        return (a["h"]-b["h"])/curve.scale

    def jacobian(u):
        a,b = values(u)
        return np.column_stack((a["derivative"],-b["derivative"]))*span/curve.scale

    trial = least_squares(residual,np.clip((seed-lo)/span,1e-9,1-1e-9),jac=jacobian,bounds=(0.,1.),
                          ftol=None,gtol=1e-14,xtol=2e-12,max_nfev=50)
    result = _comparison(curve,lo+span*trial.x)
    result.update(optimization_interior=bool(np.min(np.minimum(trial.x,1-trial.x))>1e-4),windows=np.asarray(bounds))
    return result


def _bounds(times,i,j):
    return np.array([[times[max(0,i-1)],times[max(0,j-1)]],
                     [times[min(len(times)-1,i+2)],times[min(len(times)-1,j+2)]]])


def _equal_coordinate(curve, times, values, turn_times):
    """Compare the two remaining ordinates after matching one exactly on separate lobes."""
    output = []
    for node,roots in enumerate(turn_times):
        edges = [times[0],*roots,times[-1]]
        lobes = list(zip(edges,edges[1:]))
        q_edges = [curve.point(t)["h"][node] for t in edges]
        for i,j in zip(*np.triu_indices(len(lobes),k=1)):
            lo = max(min(q_edges[i:i+2]),min(q_edges[j:j+2]))
            hi = min(max(q_edges[i:i+2]),max(q_edges[j:j+2]))
            if hi-lo<1e-7*curve.scale:
                continue

            @lru_cache(maxsize=256)
            def match(q):
                clocks = np.array([brentq(lambda t:curve.point(t)["h"][node]-q,*lobes[k],xtol=2e-12)
                                   for k in (i,j)])
                data = [curve.point(t)["h"][1-node] for t in clocks]
                return data[0]-data[1],clocks

            fractions = np.r_[.00001,.001,.01,np.linspace(.025,.975,33),.99,.999,.99999]
            grid = lo+(hi-lo)*fractions
            signed = np.array([match(q)[0] for q in grid])
            bounds = np.array([lobes[i],lobes[j]]).T
            for left,right in _sign_brackets(grid,signed,1e-10*curve.scale):
                ordinate = brentq(lambda q:match(q)[0],left,right,xtol=2e-12)
                clocks = match(ordinate)[1]
                row = _comparison(curve,clocks)
                if row["nonlocal_gate"]:
                    mid = (clocks[0]+clocks[1])/2
                    window = bounds.copy()
                    window[1,0] = min(window[1,0],mid-1e-6)
                    window[0,1] = max(window[0,1],mid+1e-6)
                    output.append({"source":"fixed-coordinate sign bracket",**row,"windows":window,
                                   "optimization_interior":True,"shared_coordinate":node,
                                   "shared_coordinate_bracket":[left,right],"companion_sign_bracket":[match(left)[0],match(right)[0]]})
            near = []
            for index,q in enumerate(grid):
                gap,clock = match(q)
                if not (_separated(*clock) and _canonical(curve,*clock)["in_box"]):
                    continue
                inside = values[(times>clock[0])&(times<clock[1])]
                if not len(inside):
                    continue
                center = curve.point(clock[0])["h"]/curve.scale
                excursion = np.max(np.linalg.norm(inside-center,axis=1))*curve.scale
                if excursion>max(2.2*abs(gap),1e-5*curve.scale):
                    near.append((abs(gap)/excursion,index))
            if near:
                _,index = min(near)
                bracket = grid[max(0,index-1)],grid[min(len(grid)-1,index+1)]
                trial = minimize_scalar(lambda q:abs(match(q)[0]),bounds=bracket,method="bounded",options={"xatol":2e-11})
                for q in (grid[index],trial.x):
                    gap,clocks = match(q)
                    row = _comparison(curve,clocks)
                    if row["nonlocal_gate"]:
                        mid = (clocks[0]+clocks[1])/2
                        window = bounds.copy()
                        window[1,0] = min(window[1,0],mid-1e-6)
                        window[0,1] = max(window[0,1],mid+1e-6)
                        output.append({"source":"fixed-coordinate proximity",**row,"windows":window,
                                       "optimization_interior":False,"shared_coordinate":node,"companion_gap":gap})
    return output


def _projection(curve,times,derivatives):
    x = curve.oriented_start
    if np.min(np.minimum(x,1-x))<1e-5:
        return None
    weight = (x*(1-x))**2
    normalized = weight/np.sum(weight)
    values = normalized@derivatives
    eligible = np.flatnonzero((times*np.max(abs(curve.oriented_alpha))<=50.)
                              & (times*curve.case.rho1<=1000.) & (values>2e-8*curve.scale))
    if len(eligible)==0:
        return None
    peak = eligible[np.argmax(values[eligible])]
    early = np.flatnonzero((np.arange(len(times))<peak)&(values<-2e-8*curve.scale))
    return {"weights":weight,"increase_time":times[peak],"increase_slope":float(weight@derivatives[:,peak]),
            "normalized_max":values[peak]/curve.scale,"earlier_decay_time":times[early[0]] if len(early) else None}


def scout(case,settings,horizon,samples):
    curve = prepare(case,settings,horizon)
    low = max(.001,.001/case.rho1)
    if low>=horizon:
        raise ValueError("empty canonical positive-time chart")
    times = np.unique(np.r_[np.geomspace(low,horizon,samples//2),np.linspace(low,horizon,samples)])
    points = [curve.point(t) for t in times]
    bad = next((j for j,point in enumerate(points) if not _allowed(point,curve.scale)),len(points))
    times,points = times[:bad],points[:bad]
    if len(points)<15:
        raise ValueError("positive resolved history ends before a usable horizon mesh")
    derivatives = np.array([p["derivative"] for p in points]).T
    turns = [_sign_brackets(times,values,2e-8*curve.scale) for values in derivatives]
    turn_times = [[brentq(lambda t:curve.point(t)["derivative"][node],*edge,xtol=2e-12) for edge in edges]
                  for node,edges in enumerate(turns)]
    projection = _projection(curve,times,derivatives)
    times = np.unique(np.r_[times,*turn_times])
    values = np.array([curve.point(t)["h"] for t in times])/curve.scale
    initial = np.array([curve.point(t)["state"] for t in times])
    chords = np.array([curve.point(t)["h"] for t in (times[1:]+times[:-1])/2])/curve.scale
    hits = []
    for (i,j), (_,u,v) in _segment_seeds((values,chords),(values,chords),1e-12,ANGLE_FLOOR):
        if j<=i+3:
            continue
        clock = np.array([times[i]+u*(times[i+1]-times[i]),times[j]+v*(times[j+1]-times[j])])
        if _separated(*clock):
            hits.append((clock,_bounds(times,i,j)))

    i,j = np.triu_indices(len(times),k=5)
    distance = np.linalg.norm(values[i]-values[j],axis=1)
    center = (values[i]+values[j])/2
    excursion = np.max([np.linalg.norm(values[i+np.rint((j-i)*q).astype(int)]-center,axis=1)
                        for q in np.linspace(.08,.92,9)],axis=0)
    case_in_box = np.min(np.minimum(curve.oriented_start,1-curve.oriented_start))>=1e-5
    eligible = ((times[j]-times[i]>=np.maximum(.003,.13*times[i])) & (excursion>np.maximum(2.*distance,1e-5))
                & (np.max(abs(initial[i]-initial[j]),axis=1)>1e-4)
                & (times[i]*max(abs(curve.oriented_alpha))<=50.) & (times[i]*case.rho1<=1000.) & case_in_box)
    score = np.where(eligible,distance/np.maximum(excursion,1e-300),np.inf)
    nearby = []
    for k in np.argsort(score)[:7]:
        if not np.isfinite(score[k]):
            break
        if any(abs(i[k]-left)<=2 and abs(j[k]-right)<=2 for left,right in nearby):
            continue
        nearby.append((i[k],j[k]))

    events = _equal_coordinate(curve,times,values,turn_times) if all(turns) else []
    failure_count = 0
    for label, seeds in (("intersecting chords",hits[:20]),("excursion-separated proximity",
                           [(times[[i,j]],_bounds(times,i,j)) for i,j in nearby])):
        for guess,window in seeds:
            try:
                row = _refine(curve,guess,window)
            except FAILURES:
                failure_count += 1
                continue
            events.append({"source":label,**row})
    crosses = [row for row in events if row["nonlocal_gate"] and row["noncollinear"] and row["canonical"]["in_box"]
               and row["optimization_interior"] and row["gap_over_initial_speed"]<2e-8]
    misses = [row for row in events if row["nonlocal_gate"] and row["noncollinear"] and row["canonical"]["in_box"]]
    return {"case":case._asdict(),"time_domain":[times[0],times[-1]],"sample_count":len(times),"projection_increase":projection,
            "initial_speed_scale":curve.scale,"reflected":curve.reflected,"turn_brackets":turns,
            "canonical_origin":bool(case_in_box),
            "both_coordinates_nonmonotone":bool(all(turns)),"chord_nominations":len(hits),
            "proximity_nominations":len(nearby),"unresolved_refinements":failure_count,
            "outside_canonical_candidates":sum(not row["canonical"]["in_box"] for row in events),
            "near_collinear":sum(row["nonlocal_gate"] and not row["noncollinear"] for row in events),
            "candidate_crossings":crosses,
            "best_near_miss":min(misses,key=lambda row:row["gap_over_excursion"],default=None)}


def _verify_sign_bracket(curve,fit):
    clocks = fit["times"]
    window = fit["windows"]
    radius = np.min(np.r_[clocks-window[0],window[1]-clocks])*.8
    if radius<=0.:
        return None
    windows = np.column_stack((clocks-radius,clocks+radius))
    points = [[curve.point(t) for t in np.linspace(*edge,9)] for edge in windows]
    order = np.argsort(-np.min(abs(np.array([p["derivative"] for p in fit["points"]])),axis=0))
    for node in order:
        slopes = np.array([[p["derivative"][node] for p in branch] for branch in points])
        if np.any(slopes*slopes[:,[0]]<=0.):
            continue
        ends = np.array([[branch[i]["h"][node] for i in (0,-1)] for branch in points])
        lo,hi = np.max(np.min(ends,axis=1)),np.min(np.max(ends,axis=1))
        q = np.mean([p["h"][node] for p in fit["points"]])
        margin = min(q-lo,hi-q)*.8
        if margin<=0.:
            continue
        bounds = q+margin*np.array([-1.,1.])
        companion = []
        arrivals = []
        for level in bounds:
            times = [brentq(lambda t:curve.point(t)["h"][node]-level,*edge,xtol=2e-12) for edge in windows]
            a,b = [curve.point(t)["h"][1-node] for t in times]
            companion.append(a-b)
            arrivals.append(times)
        if np.prod(companion)<0. and min(abs(np.asarray(companion)))>2e-9*curve.scale:
            return {"coordinate":int(node),"h_bracket":bounds,"companion_signs":companion,"clocks_at_ends":arrivals}
    return None


def replays(case,candidate,horizon):
    output = []
    for settings,physical in zip(SETTINGS,(False,True)):
        try:
            curve = prepare(case,settings,horizon,physical=physical)
            fit = _refine(curve,np.asarray(candidate["times"]),np.asarray(candidate["windows"]))
            fixed = _comparison(curve,np.asarray(candidate["times"]))
            bracket = (_verify_sign_bracket(curve,fit)
                       if fit["optimization_interior"] and fit["gap_over_initial_speed"]<2e-8 else None)
            output.append({"method":settings.method,"physical":physical,"rtol":settings.rtol,"atol":settings.atol,
                           "fixed_scout_times":fixed,"equality_sign_bracket":bracket,**fit})
        except FAILURES as issue:
            output.append({"method":settings.method,"physical":physical,"error":str(issue)})
    valid = all(row.get("nonlocal_gate") and row.get("noncollinear") and row["equality_sign_bracket"] and row["optimization_interior"]
                and row["canonical"]["in_box"] and row["gap_over_initial_speed"]<2e-8 for row in output)
    agreement = valid and (output[0]["determinant"]*output[1]["determinant"]>0
                           and np.max(abs(output[0]["times"]-output[1]["times"]))<2e-5)
    return {"case":case._asdict(),"scout":candidate,"checks":output,"confirmed_transverse_crossing":bool(agreement)}


def projection_replay(case,witness,horizon):
    checks = []
    for settings,physical in zip(SETTINGS,(False,True)):
        try:
            curve = prepare(case,settings,horizon,physical=physical)
            weight = witness["weights"]
            data = []
            for t in (witness["earlier_decay_time"],witness["increase_time"]):
                h = curve.point(t)
                e = min(1e-5,t/10,(horizon-t)/2)
                difference = (weight@(curve.point(t+e)["h"]-curve.point(t-e)["h"]))/(2*e) if e>0 else None
                data.append({**h,"projected_derivative":weight@h["derivative"],"centered_difference":difference})
            checks.append({"method":settings.method,"physical":physical,"points":data})
        except FAILURES as issue:
            checks.append({"method":settings.method,"error":str(issue)})
    return {"case":case._asdict(),"scout":witness,"checks":checks}


def designs(seed,count):
    yield from ANCHORS
    yield from barrier_designs(seed,count//3)
    rng = np.random.default_rng(seed+1)
    anchors = (*REBOUNDS,VARIANCE,STRONG)
    for i in range(count-count//3):
        if i%5==0:
            try:
                tie = tie_case(rng,i)
                if tie:
                    yield tie[0]
            except FAILURES:
                pass
            continue
        case = anchors[i%len(anchors)]
        r = case.rho1*np.exp(rng.normal()*(.35 if i%2 else .9))
        width = (.08,.24,.46)[i%3]
        a = np.asarray(case.alpha1)*(1+width*rng.normal(size=2))
        x = sigmoid(np.clip(logit(case.u0)+2.1*width*rng.normal(size=2),-11.5,11.5))
        yield case._replace(name=f"local-{case.name}-{i:03d}",rho1=float(r),rho2=float(r+.001),alpha1=tuple(a),u0=tuple(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20270104)
    parser.add_argument("--count",type=int,default=76)
    parser.add_argument("--samples",type=int,default=132)
    parser.add_argument("--horizon",type=float,default=3.)
    parser.add_argument("--case",action="append")
    args = parser.parse_args()
    if not (0<=args.count<=220 and 40<=args.samples<=300 and .05<=args.horizon<=16.):
        parser.error("invalid bounded scout controls")
    cases = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else designs(args.seed,args.count)
    counts = Counter()
    best, projections = [], []
    for case in cases:
        counts["attempts"] += 1
        try:
            row = scout(case,SETTINGS[0],args.horizon,args.samples)
        except FAILURES as error:
            emit(dict(stage="unresolved",case=case._asdict(),error=str(error)))
            counts["screened or unresolved"] += 1
            continue
        for key in ("both_coordinates_nonmonotone","chord_nominations","proximity_nominations","unresolved_refinements",
                    "outside_canonical_candidates","near_collinear"):
            counts[key] += row[key]
        counts["resolved orbits"] += 1
        counts["outside-canonical origins"] += not row["canonical_origin"]
        counts["candidate crossings"] += len(row["candidate_crossings"])
        emit(dict(stage="scout",**row))
        if row["best_near_miss"]:
            best.append((case,row["best_near_miss"]))
        increase = row["projection_increase"]
        if increase:
            counts["projection increases"] += 1
            if increase["earlier_decay_time"] is not None:
                projections.append((case,increase))
        for candidate in row["candidate_crossings"]:
            checked = replays(case,candidate,args.horizon)
            counts["confirmed crossings"] += checked["confirmed_transverse_crossing"]
            emit(dict(stage="crossing replay",**checked))
    for case,candidate in sorted(best,key=lambda item:item[1]["gap_over_excursion"])[:3]:
        emit(dict(stage="nearest replay",**replays(case,candidate,args.horizon)))
    if projections:
        case,witness = max(projections,key=lambda item:item[1]["normalized_max"])
        emit(dict(stage="projection replay",**projection_replay(case,witness,args.horizon)))
    emit(dict(stage="summary",counts=counts,seed=args.seed,horizon=args.horizon,samples=args.samples))


if __name__ == "__main__":
    main()
