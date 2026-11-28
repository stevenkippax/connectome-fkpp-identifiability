"""Test positive-phase clock lag from exactly shared states without a first-scan fit."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_async_intersections import _solver_agreement, _trajectory_callbacks, _verify
from falsify_k2_clock_density import fields
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import f, initial_velocity, logit, sigmoid, sigmoid_difference, solve_flow
from falsify_k2_lag_sign import ANGLE_FLOOR, FAILURES, SETTINGS, STATE_ATOL, _first_return, _lag_sign
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_rho import emit


SEED = {"r": .5, "s": 1., "alpha_u": [-8.69042857,10.44646465],
        "alpha_v": [-9.38085714,22.89292929], "shared_state": [.70,.99]}
FORCING_FLOOR = 1e-9
REPLAY_SETTINGS = (replace(SETTINGS[0],max_step=.025),SETTINGS[1])


def nearby(count, seed, wide):
    r, s = SEED["r"], SEED["s"]
    x0, q0 = SEED["shared_state"]
    a, b = np.asarray(SEED["alpha_u"]), np.asarray(SEED["alpha_v"])
    z0 = logit([x0,q0])
    beta = -(b-s*f(z0))
    g0 = (b-a-(s-r)*f(z0))[0]
    ratio = ((r/s)*b[1]-a[1])/((1-r/s)*beta[1])
    rng = np.random.default_rng(seed)
    # First follow the contrast-forcing ray towards zero initial clock difference.
    fixed = [np.array([0.,0.,0.,0.,0.,0.,0.,shift])
             for shift in np.log(np.linspace(.11,.995,17)/ratio)]
    if wide:
        fixed.extend(np.array([0.,0.,0.,0.,0.,0.,np.log(g/g0),np.log(contrast/ratio)])
                     for g in (.0002,.001,.01,.05,.2,.8,2.)
                     for contrast in (.25,.5,.75,.88,.93,.96,.98,.995,1.005,1.03))
    for i in range(count):
        if i < len(fixed):
            offset = fixed[i]
        else:
            width = (.18,.42,.8)[i % 3]
            offset = rng.uniform(-width,width,size=8)
            # Explore forcing margins independently from the velocity perturbation.
            offset[6] *= 8
            offset[7] += (0.,.45,.9)[(i//3) % 3]
            if wide and i % 3:
                offset[6] = rng.uniform(np.log(.0001/g0),np.log(2./g0))
                offset[7] = np.log(rng.uniform(.6,1.05)/ratio)
        rr = r*np.exp(offset[0])
        ss = rr+(s-r)*np.exp(offset[1])
        x = sigmoid(z0+offset[2:4])
        speeds = beta*np.exp(offset[4:6])
        k = rr/ss
        d = (1-k)*speeds
        d[0] += g0*np.exp(offset[6])
        d[1] *= ratio*np.exp(offset[7])
        mixing = f(logit(x))
        yield {"r":rr,"s":ss,"shared_state":x,"alpha_v":ss*mixing-speeds,
               "alpha_u":rr*mixing-k*speeds-d}


def later_return(first, paths, velocities, charts, horizon, samples):
    _, physical, origins, gap, tangent = _trajectory_callbacks(*paths,*velocities,logits=True)
    start = -logit(first["coordinate1_bracket"][1])
    high = min(c[0][-1] for c in charts)
    if high<=start:
        return None

    @lru_cache(maxsize=2048)
    def probe(position):
        (tu,zu),(tv,zv) = [chart[2](position) for chart in charts]
        u,v = [velocity(t) for velocity,t in zip(velocities,(tu,tv))]
        return float(sigmoid_difference(zv,zu)),(tu,tv),float(v[0]/v[1]-u[0]/u[1])

    fraction = np.unique(np.r_[0.,np.geomspace(1e-7,.15,samples//3),np.linspace(.001,.999,samples)])
    grid = start+(high-start)*fraction
    turns = [brentq(lambda q:probe(q)[2],lo,hi,xtol=7e-14)
             for lo,hi in _sign_brackets(grid,np.array([probe(q)[2] for q in grid]),1e-10)]
    grid = np.unique(np.r_[grid,turns])
    if any(abs(probe(q)[0])<=4*STATE_ATOL for q in turns):
        return {"verified":False,"reason":"later tangent contact unresolved"}
    brackets = _sign_brackets(grid,np.array([probe(q)[0] for q in grid]),4*STATE_ATOL)
    if not brackets:
        return None
    lo,hi = brackets[0]
    crossing = brentq(lambda q:probe(q)[0],lo,hi,xtol=7e-14)
    event,reason = _verify(np.asarray(probe(crossing)[1]),horizon,physical,gap,tangent,origins,
                           STATE_ATOL,1e-7,ANGLE_FLOOR,1e-8)
    if event is None:
        event = coordinate_enclosure(crossing,(lo,hi),charts,physical,tangent,probe)
    evidence = {"verified":event is not None,"reason":reason if event is None else None,
                "phase_bracket":[probe(lo)[0],probe(hi)[0]],
                "coordinate1_bracket":[float(sigmoid(-lo)),float(sigmoid(-hi))],
                "clock_candidates":probe(crossing)[1]}
    if event is None:
        return evidence
    u1,v1 = (np.asarray(first[f"elapsed_bounds_{axis}"]) for axis in ("u","v"))
    u2,v2 = (np.asarray(event[f"elapsed_bounds_{axis}"]) for axis in ("u","v"))
    if u2[0]<=u1[1] or v2[0]<=v1[1]:
        return {**evidence,"verified":False,"reason":"return clock enclosures overlap"}
    value = event["t_v"]/first["t_v"]-event["t_u"]/first["t_u"]
    bounds = [v2[0]/v1[1]-u2[1]/u1[0],v2[1]/v1[0]-u2[0]/u1[1]]
    return {**event,**evidence,"clock_ratio_difference":value,"clock_ratio_difference_bounds":bounds,
            "clock_ratio_sign":"positive" if bounds[0]>0 else "negative" if bounds[1]<0 else "indeterminate"}


def coordinate_enclosure(crossing, bracket, charts, physical, tangent, probe):
    """Enclose a near-parallel root using the independent common-coordinate intervals."""
    low, high = max(c[0][0] for c in charts),min(c[0][-1] for c in charts)
    direction = np.sign(probe(bracket[0])[0])

    def bounds(position):
        q = float(sigmoid(-position))
        if q <= 1e-7 or q >= 1.-1e-7:
            return None
        left,right = -logit(q+STATE_ATOL),-logit(q-STATE_ATOL)
        if not low<left<right<high:
            return None
        values = np.array([[chart[2](end) for end in (left,right)] for chart in charts])
        minimum = float(sigmoid_difference(values[1,1,1],values[0,0,1]))-2*STATE_ATOL
        maximum = float(sigmoid_difference(values[1,0,1],values[0,1,1]))+2*STATE_ATOL
        return values[:,:,0],minimum,maximum

    narrowed = []
    for outer,expected in zip(bracket,(direction,-direction)):
        test = bounds(outer)
        if test is None or (test[1]<=0. if expected>0 else test[2]>=0.):
            return None
        inner = crossing
        for _ in range(18):
            midpoint = (outer+inner)/2
            candidate = bounds(midpoint)
            if candidate is not None and (candidate[1]>0. if expected>0 else candidate[2]<0.):
                outer,test = midpoint,candidate
            else:
                inner = midpoint
        narrowed.append((outer,test))
    earliest,latest = narrowed[0][1][0][:,0],narrowed[1][1][0][:,1]
    clocks = np.asarray(probe(crossing)[1])
    jac = tangent(clocks)
    scaled = -float(np.linalg.det(jac)/np.prod(np.linalg.norm(jac,axis=0)))
    if abs(scaled)<1e-8 or min(direction*probe(q)[2] for q in np.linspace(narrowed[0][0],narrowed[1][0],7))<=0.:
        return None
    states = [path(t) for path,t in zip(physical,clocks)]
    if np.max(abs(states[0]-states[1]))>STATE_ATOL/4.:
        return None
    state_bounds = [np.column_stack((path(t1)-STATE_ATOL,path(t0)+STATE_ATOL))
                    for path,t0,t1 in zip(physical,earliest,latest)]
    if any(np.min(np.minimum(state[:,0],1.-state[:,1]))<=1e-7 for state in state_bounds):
        return None
    return {"t_u":float(clocks[0]),"t_v":float(clocks[1]),"clock_lag":float(clocks[1]-clocks[0]),
            "clock_lag_bounds":[float(earliest[1]-latest[0]),float(latest[1]-earliest[0])],
            "scaled_det":scaled,"state_u":states[0],"state_v":states[1],"state_bounds_u":state_bounds[0],
            "state_bounds_v":state_bounds[1],"elapsed_bounds_u":[earliest[0],latest[0]],
            "elapsed_bounds_v":[earliest[1],latest[1]],"verification":"fixed-coordinate"}


def study(case, settings, horizon, samples, *, full=False):
    r, s = float(case["r"]), float(case["s"])
    a, b, x = (np.asarray(case[key],dtype=float) for key in ("alpha_u","alpha_v","shared_state"))
    row = {"case":case,"standalone":True,"settings":{"method":settings.method,"rtol":settings.rtol,
           "atol":settings.atol,"max_step":settings.max_step if np.isfinite(settings.max_step) else None}}
    if (np.max(abs(np.r_[a,b]))>50 or not .001<=r<s<=1000
            or np.any(x<1e-5) or np.any(x>1.-1e-5)):
        return {**row,"status":"outside parameter box"}
    delta = (r/s)*b-a
    start = logit(x)
    if (np.linalg.norm(initial_velocity(r,a,start))<1e-8
            or abs(x[0]-x[1])+abs(a[0]-a[1])<1e-8):
        return {**row,"status":"excluded initial state"}
    mixing = f(start)
    cone_u, cone_v = a-r*mixing, b-s*mixing
    g = b-a-(s-r)*mixing
    w0 = float(delta[1]*cone_u[0]-delta[0]*cone_u[1])
    row.update(delta=delta,initial_logit_velocities=[cone_u,cone_v],g_start=g,W_A_start=w0)
    if not delta[0]>delta[1]+1e-9 or delta[1]<=1e-9 or np.max(np.r_[cone_u,cone_v])>=-1e-9:
        return {**row,"status":"outside ordered strictly declining chart"}
    if g[0]<=FORCING_FLOOR or w0<=1e-10:
        return {**row,"status":"outside positive g0 and positive-y departure"}
    flows = [solve_flow(rho,rate,start,horizon,settings,dense_output=True)
             for rho,rate in ((r,a),(s,b))]
    paths = tuple(flow.at for flow in flows)
    velocities = tuple(lambda t,path=path,rho=rho,rate=rate:initial_velocity(rho,rate,path(t))
                       for path,rho,rate in zip(paths,(r,s),(a,b)))
    info = {"strict_delta_order":True,"scan2_independent_decreasing":True,"scan2_W_A":w0,
            "delta":delta,"case":{"rho1":r},"normalized_alpha1":a}
    control = _first_return((*paths,*velocities),info,horizon,samples)
    row.update(first_return=control["first_return"],phase_samples=control["resolved_phase_samples"],
               actual_methods=[flow.method for flow in flows])
    event = row["first_return"]
    if not event or not event.get("target"):
        return {**row,"status":"no qualified first return"}
    row.update(lag_sign=_lag_sign(event), lag_fraction=event["clock_lag"]/max(event["t_u"],event["t_v"]))
    time = np.unique(np.r_[0.,np.geomspace(1e-8,horizon,samples),np.linspace(0.,horizon,samples)])
    u, v = [_inverse_chart(path,-1,time,path(time),1) for path in paths]
    row["second_return"] = later_return(event,paths,velocities,(u,v),horizon,samples)
    q_top = float(x[1])
    q_return = float(np.mean([event[key][1] for key in ("state_u","state_v")]))
    width = q_top-q_return

    @lru_cache(maxsize=4096)
    def phase(q):
        if q == q_top:
            return 0.,0.,start[0],start[0],0.
        tu, zu = u[2](-logit(q))
        tv, zv = v[2](-logit(q))
        return tu,tv,zu,zv,float(sigmoid_difference(zv,zu))

    @lru_cache(maxsize=4096)
    def density(q):
        return fields(q,phase,a,b,delta,r,s)

    def forcing_lower(axis):
        # Both physical velocities stay negative by cooperativity. On each
        # monotone graph segment, g0 is smallest at the box's largest x0
        # and smallest q because f0 increases in x0 and decreases in q.
        lower = []
        pending = [(q_return,q_top,0)]
        while pending:
            lo, hi, depth = pending.pop()
            x_max = float(sigmoid(phase(hi)[axis+2]))+STATE_ATOL
            bound = b[0]-a[0]-(s-r)*(x_max-lo+STATE_ATOL)/(x_max*(1-x_max))
            if bound>FORCING_FLOOR:
                lower.append(bound)
            elif depth>=30 or b[0]-a[0]-(s-r)*f(np.array([phase((lo+hi)/2)[axis+2],logit((lo+hi)/2)]))[0]<=FORCING_FLOOR:
                return None
            else:
                mid = (lo+hi)/2
                pending.extend(((lo,mid,depth+1),(mid,hi,depth+1)))
        return min(lower)

    edge = np.geomspace(1e-4,.05,10)
    q_grid = q_return+width*np.unique(np.r_[0.,edge,np.linspace(.001,.999,samples),1-edge,1.])
    points = [density(q) for q in q_grid]
    lo_min, scale_caps = [], []
    c_eq = event["t_v"]/event["t_u"]
    box_cap = min(1000./s,50./np.max(abs(b)))
    for axis in range(2):
        strength = np.array([b[0]-s*f(np.array([phase(q)[axis+2],logit(q)]))[0] for q in q_grid])
        lo_min.append(float(np.min(delta[0]+(1-r/s)*strength)))
        # At every shared-coordinate state, F_u/p=(r/s)F_v/p-delta.
        # A positive or zero F_v/p gives no upper constraint for c>r/s.
        peak = int(np.argmin(strength))
        scale_caps.append({"sampled_cap":float(r/s-delta[0]/strength[peak]),
                           "q":float(q_grid[peak]),"rival_logit_speed":float(strength[peak])})
    bounds = [forcing_lower(axis) if minimum>FORCING_FLOOR else None for axis,minimum in enumerate(lo_min)]
    interior = [point["y"] for point in points[1:-1]]
    negative = sum(point["t17_N"] < -1e-10 for point in points)
    n_index = min(range(len(points)),key=lambda i:points[i]["t17_N"])
    N_min = points[n_index]
    if full and 0<n_index<len(points)-1:
        q_lo,q_hi = q_grid[n_index-1:n_index+2:2]
        optimum = minimize_scalar(lambda q:density(q_lo+(q_hi-q_lo)*q)["t17_N"],method="bounded",
                                  bounds=(0.,1.),options={"xatol":1e-11})
        N_min = min(N_min,density(q_lo+(q_hi-q_lo)*optimum.x),key=lambda point:point["t17_N"])
    ratio_points = [point for point in points if point["t17_A_usable_interior"]]
    worst = max(ratio_points,key=lambda point:point["t17_A"],default=None)
    row.update(status="qualified positive loop" if min(interior)>0. else "interior phase sign unresolved",
               g0_graph_minima=lo_min,g0_graph_lower_bounds=bounds,
               forcing_error_allowance=STATE_ATOL,phase_range=[min(interior),max(interior)],
               minimum_N=N_min,maximum_A=worst,negative_N_points=negative,density_sample_count=len(points),
               q_return=q_return,
               rival_time_scaling={"c_eq":c_eq,"scale_caps_uv":scale_caps,"box_cap":box_cap,
                   "cap_over_eq_v":min(box_cap,scale_caps[1]["sampled_cap"])/c_eq,
                   "cap_over_eq_both":min(box_cap,*(cap["sampled_cap"] for cap in scale_caps))/c_eq})
    if not full or row["status"]!="qualified positive loop":
        return row
    N = lambda q:density(q)["t17_N"]
    zeros = [{"q":brentq(N,lo,hi,xtol=6e-16),"q_bracket":[lo,hi],"N_bracket":[N(lo),N(hi)]}
             for lo,hi in _sign_brackets(q_grid,np.array([p["t17_N"] for p in points]),1e-11)]
    edges = [q_return,*(zero["q"] for zero in zeros),q_top]
    pieces = []
    for lo, hi in zip(edges,edges[1:]):
        part, error = quad(lambda q:density(q)["t17_density"],lo,hi,epsabs=1e-10,epsrel=1e-10,limit=160)
        pieces.append({"q_interval":[lo,hi],"integral":part,"quadrature_error":error})
    signed_integral = sum(piece["integral"] for piece in pieces)
    row.update(N_zeros=zeros,signed_integral=signed_integral,integral_pieces=pieces,
               integral_defect=signed_integral-event["clock_lag"])
    return row


def backward_control(case, settings):
    r, s = case["r"], case["s"]
    a, b, x = (np.asarray(case[key],dtype=float) for key in ("alpha_u","alpha_v","shared_state"))
    # Use the actual backward IVP until the first wall.
    from scipy.integrate import solve_ivp

    start = logit(x)

    def evolve(rho, rate):
        def wall(_t,z):
            return float(logit(1-1e-5)-np.max(abs(z)))

        wall.terminal = True
        wall.direction = -1
        return solve_ivp(lambda _t,z:-rate+rho*f(z),(0.,1.),start,dense_output=True,events=wall,
                         method=settings.method,rtol=settings.rtol,atol=settings.atol)

    u, v = [evolve(rho,rate) for rho,rate in ((r,a),(s,b))]
    stop = min(u.t[-1],v.t[-1])
    grid = np.geomspace(1e-6,stop,150)
    gap = lambda t:sigmoid_difference(v.sol(t),u.sol(t))
    trials = [float(brentq(lambda t:gap(t)[axis],lo,hi,xtol=6e-14))
              for axis in range(2) for lo,hi in _sign_brackets(grid,gap(grid)[axis],4*STATE_ATOL)]
    return {"common_backward_horizon":float(stop),"stop_reasons":[u.message,v.message],
            "stop_gap":gap(stop),"one_coordinate_matches":[{"elapsed":t,"gap":gap(t)} for t in sorted(set(trials))]}


def replay(case, horizon, samples):
    rows = [study(case,settings,horizon,max(samples,156),full=True) for settings in REPLAY_SETTINGS]
    both = all(row["status"]=="qualified positive loop" for row in rows)
    agreed = both and _solver_agreement(*(row["first_return"] for row in rows))
    later = [row.get("second_return") for row in rows]
    second_agreed = all(event and event["verified"] for event in later) and _solver_agreement(*later)
    if agreed and all(row["lag_sign"]=="negative" for row in rows):
        for row, settings in zip(rows,REPLAY_SETTINGS):
            row["backward_first_scan_control"] = backward_control(case,settings)
    return {"type":"replay","agreed":agreed,"second_return_agreed":second_agreed,"rows":rows}


def rescale_rival(case, scale):
    return {**case,"s":scale*case["s"],"alpha_v":scale*np.asarray(case["alpha_v"])}


def case_key(case):
    return tuple(np.r_[case["r"],case["s"],case["shared_state"],case["alpha_u"],case["alpha_v"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=json.loads)
    parser.add_argument("--count",type=int,default=0)
    parser.add_argument("--horizon",type=float,default=2.)
    parser.add_argument("--samples",type=int,default=84)
    parser.add_argument("--seed",type=int,default=20261229)
    parser.add_argument("--wide",action="store_true",help="include the wider positive forcing margin mesh")
    args = parser.parse_args()
    if args.samples<24 or args.count<0 or not .002<args.horizon<=1000.:
        parser.error("expected at least 24 samples, nonnegative count and horizon in (.002,1000]")
    emit(replay(args.case or SEED,args.horizon,args.samples))
    if not args.count:
        return
    coverage, best, verified = Counter(), {}, set()
    for case in nearby(args.count,args.seed,args.wide):
        try:
            row = study(case,SETTINGS[0],args.horizon,args.samples)
        except FAILURES as exc:
            coverage["numerical error"] += 1
            emit({"type":"error","case":case,"error":str(exc)})
            continue
        coverage[row["status"]] += 1
        if row["status"]!="qualified positive loop":
            continue
        coverage[row["lag_sign"]] += 1
        bounds = row["g0_graph_lower_bounds"]
        coverage["g0_v_positive"] += bounds[1] is not None
        coverage["g0_both_positive"] += None not in bounds
        coverage["negative_N"] += row["negative_N_points"]>0
        scaling = row["rival_time_scaling"]
        for scope in ("v","both"):
            score = scaling["cap_over_eq_"+scope]
            coverage["time_scale_eligible_"+scope] += score>1.
            key = "scale_cap_"+scope
            if key not in best or -score<best[key][0]:
                best[key] = -score,row
        second = row["second_return"]
        if second and second["verified"]:
            coverage["second_return_"+second["clock_ratio_sign"]] += 1
            verified.add(case_key(case))
            emit(replay(case,args.horizon,args.samples))
        elif second:
            coverage["second_return_unresolved"] += 1
        if bounds[1] is None:
            continue
        values = {"lag":row["first_return"]["clock_lag"],"lag_fraction":row["lag_fraction"],
                  "N":row["minimum_N"]["t17_N"]}
        if None not in bounds:
            values.update({key+"_both":value for key,value in values.items()})
        for key,value in values.items():
            if key not in best or value<best[key][0]:
                best[key] = value,row
        if row["lag_sign"]=="negative" and case_key(case) not in verified:
            verified.add(case_key(case))
            emit(replay(case,args.horizon,args.samples))
    emit({"type":"summary","attempts":args.count,"coverage":coverage,
          "best":{key:{"value":-value if key.startswith("scale_cap") else value,
                       "case":row["case"],"g0_bounds":row["g0_graph_lower_bounds"]}
                  for key,(value,row) in best.items()}})
    for _, row in best.values():
        key = case_key(row["case"])
        if key not in verified:
            verified.add(key)
            emit(replay(row["case"],args.horizon,args.samples))
    for scope in ("v","both"):
        winner = best.get("scale_cap_"+scope)
        if winner is not None and winner[0]<-1.:
            _, row = winner
            scaling = row["rival_time_scaling"]
            factor = (max(row["case"]["r"]/row["case"]["s"],scaling["c_eq"])
                      +scaling["c_eq"]*scaling["cap_over_eq_"+scope])/2
            result = replay(rescale_rival(row["case"],factor),args.horizon,args.samples)
            axes = (1,) if scope=="v" else (0,1)
            success = result["agreed"] and all(replay_row["lag_sign"]=="negative"
                      and all(replay_row["g0_graph_lower_bounds"][axis] is not None for axis in axes)
                      for replay_row in result["rows"])
            emit({**result,"type":"scaled replay","factor":factor,"scope":scope,"target_verified":success})


if __name__ == "__main__":
    main()
