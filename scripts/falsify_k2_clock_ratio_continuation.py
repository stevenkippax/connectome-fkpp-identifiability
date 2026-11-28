"""Continue two intersections of independently shaped K2 orbits, then calibrate their clocks."""

import argparse
from collections import Counter
import itertools
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_async_intersections import _refine, _solver_agreement, _trajectory_callbacks, _verify, find_async_intersections
from falsify_k2_flow import f, logit, sigmoid
from falsify_k2_lag_sign import FAILURES, SETTINGS, STATE_ATOL
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_phase_clock import _solve
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import _interior_equilibrium_reports, _wall_growth


SEEDS = {
    "cubic": (
        [.04148036419903125,.1580588082854847],
        [[-.25656510520461306,-.27332594832748197],[-.23089423967519782,-.29458033645276527]],
        [.97770585075235,.9729036120134756],
        [[9.739389684521907,9.752010155956722],[15.839176403387581,15.895684513373606]]),
    "cubic-tail": (
        [.04148036419903125,.1580588082854847],
        [[-.25656510520461306,-.27332594832748197],[-.23089423967519782,-.29458033645276527]],
        None,
        [[8.739389684521907,8.752010155956722],[14.839176403387581,14.895684513373606]]),
    "uniform": (
        [.7,1.4],
        [[-1.351459760404732,-1.6317111139226357],[-1.2071825892873098,-1.7677279808198552]],
        [.49761881511663025,.4478536199212829],
        [[.4013133387462531,.4031898474148476],[4.722525615912979,4.772564671301247]]),
    "short": (
        [.24024180127503122,.695774549505889],
        [[-14.424078865305317,-5.388440892489948],[-14.964641838945528,1.4209299699260267]],
        [.765189874657396,.9882938181664718],
        [[.25252241424375,.27644090271276],[.31356416935335,.39746839265655]]),
    "slow": (
        [.37729506369125304,.6487200311241716],
        [[-6.236469395240847,.6629151968279579],[-6.25996933233005,3.914800476628754]],
        [.7858457600884896,.9848599012147095],
        [[.49787360049770,.56237757866516],[.76093172101993,1.60919267620955]]),
    "turn": (
        [.23150807259649211,.6550004172036292],
        [[-13.767482583215255,-7.259859416677815],[-14.427000092014778,-.44186636533915546]],
        [.6116357028120705,.9815640974855762],
        [[.11037205892511,.11304767281630],[.30857382985873,.49261315900780]]),
}
ANGLE_FLOOR = 2e-7
COORDINATE_FLOOR = 1e-7
MIN_RATE_GAP = 1e-5


def encode(shapes, x):
    z = logit(x)
    vectors = np.vstack((shapes-f(z),z))
    return np.column_stack((np.mean(vectors,axis=1),(vectors[:,0]-vectors[:,1])/2)).ravel()


def decode(params):
    pairs = params.reshape(3,2)
    vectors = pairs[:,0,None]+pairs[:,1,None]*np.array([1.,-1.])
    return vectors[:2]+f(vectors[2]),sigmoid(vectors[2])


def seed_input(name):
    r, a, x, clocks = SEEDS[name]
    if x is None:
        # The archived seed has a common scan at original time one.
        x0 = SEEDS["cubic"][2]
        fit = _solve(r[0],a[0],x0,1.,SETTINGS[1],dense=False)[0]
        x = fit.y[:,-1]
    return encode(np.asarray(a)/np.asarray(r)[:,None],x),np.asarray(clocks)*np.asarray(r)


def make_paths(params, horizon, settings):
    shapes, x = decode(params)
    systems = [_solve(1.,shape,x,horizon,settings) for shape in shapes]
    paths = tuple(system[0].sol for system in systems)
    velocities = tuple(lambda t,sol=sol,field=field:field(sol.sol(t)) for sol,field in systems)
    return shapes,x,paths,velocities


def orbit_types(shapes, paths, end):
    histories = []
    for shape, path, stop in zip(shapes,paths,end):
        grid = np.unique(np.r_[np.linspace(0.,stop,45),stop*np.geomspace(1e-6,1.,24)])
        states = path(grid)
        velocity = shape[:,None]*states*(1-states)+states[::-1]-states
        signs = np.sign(velocity[:,0])
        cone = "increasing" if min(signs)>0. else "decreasing" if max(signs)<0. else "mixed"
        histories.append({"initial_cone":cone,
                          "component_turns":[len(_sign_brackets(grid,v,1e-8)) for v in velocity],
                          "rank_switches":len(_sign_brackets(grid,states[0]-states[1],1e-8)),
                          "min_wall":float(np.min(np.minimum(states,1-states)))})
    return histories


def terminal_equilibria(rates, growth, terminal):
    output = []
    for rho, alpha in zip(rates,growth):
        walls = _wall_growth(alpha,rho)
        _,interior = _interior_equilibrium_reports(alpha,rho,walls)
        if interior and interior["stable"]:
            state = np.asarray(interior["u_star"])
            eigenvalue = max(interior["jacobian_eigenvalues"])
            basin = "interior"
        elif min(walls)<-1e-10:
            wall = int(np.argmin(walls))
            state = np.full(2,float(wall))
            eigenvalue = walls[wall]
            basin = "one wall" if wall else "zero wall"
        else:
            output.append({"basin":"unresolved"})
            continue
        output.append({"basin":basin,"state":state,"spectral_abscissa":eigenvalue,
                       "terminal_distance_inf":float(np.max(abs(terminal-state)))})
    return output


def common_coordinate_enclosure(t, lower, upper, paths, jac):
    """Sign-isolate a near-parallel crossing using a locally monotone coordinate."""
    node = int(np.argmax(np.min(abs(jac),axis=1)))
    other = 1-node
    senses = np.sign(jac[node]*np.array([1.,-1.]))
    if min(abs(jac[node]))<1e-9:
        return None
    # Keep each local graph monotone and accelerate inverse solves near the root.
    window = np.minimum(t-lower,upper-t)
    window = np.minimum(window/2,np.maximum(.003*t,1e-4))
    left,right = t-window,t+window
    samples = np.array([path(np.linspace(a,b,9))[node] for path,a,b in zip(paths,left,right)])
    if np.any(np.diff(samples,axis=1)*senses[:,None]<=0.):
        return None
    q = float(np.mean([path(s)[node] for path,s in zip(paths,t)]))
    qmin,qmax = max(np.min(samples,axis=1)),min(np.max(samples,axis=1))
    limit = min(q-qmin,qmax-q)*.75

    def inverse(value):
        these_times = np.array([brentq(lambda tau:path(tau)[node]-value,a,b,xtol=2e-14)
                                for path,a,b in zip(paths,left,right)])
        ordinate = np.array([path(tau)[other] for path,tau in zip(paths,these_times)])
        return these_times,ordinate

    def evaluate(radius):
        reports = []
        for center in (q-radius,q+radius):
            times0,other0 = inverse(center-STATE_ATOL)
            times1,other1 = inverse(center+STATE_ATOL)
            values = np.vstack((other0,other1))
            ymin,ymax = np.min(values,axis=0),np.max(values,axis=0)
            reports.append({"clocks":np.vstack((times0,times1)),
                            "phase":[ymin[1]-ymax[0]-2*STATE_ATOL,ymax[1]-ymin[0]+2*STATE_ATOL]})
        return reports

    for radius in STATE_ATOL*2.**np.arange(2,31):
        if radius>limit:
            break
        reports = evaluate(radius)
        a,b = (item["phase"] for item in reports)
        if a[1]<0<b[0] or b[1]<0<a[0]:
            bounds = np.concatenate([item["clocks"] for item in reports])
            clocks = np.column_stack((np.min(bounds,axis=0),np.max(bounds,axis=0)))
            states = [path(clock) for path,clock in zip(paths,t)]
            state_bounds = []
            for path,edges in zip(paths,clocks):
                values = path(np.r_[edges,np.mean(edges)])
                state_bounds.append(np.column_stack((np.min(values,axis=1)-STATE_ATOL,
                                                       np.max(values,axis=1)+STATE_ATOL)))
            if any(np.min(np.minimum(values[:,0],1-values[:,1]))<=COORDINATE_FLOOR for values in state_bounds):
                return None
            return {"elapsed_bounds_u":clocks[0],"elapsed_bounds_v":clocks[1],
                    "t_u":float(t[0]),"t_v":float(t[1]),
                    "state_u":states[0],"state_v":states[1],
                    "state_bounds_u":state_bounds[0],"state_bounds_v":state_bounds[1],
                    "scaled_det":-float(np.linalg.det(jac)/np.prod(np.linalg.norm(jac,axis=0))),
                    "verification":"fixed common coordinate","coordinate":node,
                    "coordinate_bracket":[q-radius,q+radius],"phase_bracket":[a,b]}
    return None


def track(params, previous, settings=SETTINGS[0], *, prediction=None, certify=False):
    previous = np.asarray(previous)
    interval = previous[1]-previous[0]
    width = np.minimum(.42*interval,.48*previous)
    lower,upper = previous-width,previous+width
    horizon = float(np.max(upper))
    shapes,x,paths,velocities = make_paths(params,horizon,settings)
    _,physical,origins,gap,tangent = _trajectory_callbacks(*paths,*velocities,logits=False)
    events = []
    for lo,hi,guess in zip(lower,upper,previous if prediction is None else prediction):
        margin = .022*(hi-lo)
        solved = _refine(lo,hi,np.clip(guess,lo+margin,hi-margin),gap,tangent,STATE_ATOL/32.)
        if np.any((solved<=lo+margin)|(solved>=hi-margin)):
            raise ValueError("crossing left continuation window")
        defect = float(np.max(abs(gap(solved))))
        if defect>STATE_ATOL/4.:
            raise ValueError("crossing residual unresolved")
        jac = tangent(solved)
        speeds = np.linalg.norm(jac,axis=0)
        if min(speeds)<1e-8:
            raise ValueError("crossing has near-zero speed")
        angle = float(-np.linalg.det(jac)/np.prod(speeds))
        if abs(angle)<ANGLE_FLOOR:
            raise ValueError("crossing nearly tangent")
        state = np.mean([path(t) for path,t in zip(paths,solved)],axis=0)
        if np.min(np.minimum(state,1-state))<=COORDINATE_FLOOR:
            raise ValueError("crossing near an occupancy wall")
        evidence = None
        if certify:
            evidence,reason = _verify(solved,horizon,physical,gap,tangent,origins,STATE_ATOL,
                                      COORDINATE_FLOOR,ANGLE_FLOOR,1e-8)
            if evidence is None:
                evidence = common_coordinate_enclosure(solved,lo,hi,paths,jac)
            if evidence is None:
                raise ValueError("no independent crossing enclosure: "+reason)
        events.append({"times":solved,"state":state,"angle":angle,"shape_speeds":speeds,"gap_inf":defect,
                       "time_window":np.array([lo,hi]),"evidence":evidence})
    return calibrate(params,shapes,x,events,paths,velocities,settings,certify)


def calibrate(params, shapes, x, events, paths, velocities, settings, certify):
    first,second = (event["times"] for event in events)
    order = np.argsort(first)
    r,s = first[order]
    K = float(s-r)
    tau = (second/first-1.)[order]
    growth = shapes[order]*first[order,None]
    speeds = np.array([[float(np.linalg.norm(velocity(t))) for velocity,t in zip(velocities,clocks)]
                       for clocks in (np.zeros(2),first,second)])[:,order]*first[order]
    if not (.001<=r<s<=1000 and K>=MIN_RATE_GAP and np.max(abs(growth))<=50.
            and np.all((.001<=tau)&(tau<=1000)) and np.min(np.r_[x,1-x])>=1e-5):
        raise ValueError("calibration outside separated C0 box")
    heterogeneity = abs(x[0]-x[1])+abs(growth[:,0]-growth[:,1])
    if np.min(np.r_[speeds[0],heterogeneity])<1e-8:
        raise ValueError("calibrated initial orbit is nearly excluded")
    states = np.vstack((x,events[0]["state"],events[1]["state"]))
    separations = [float(np.linalg.norm(states[i]-states[j],ord=np.inf)) for i,j in ((0,1),(1,2),(0,2))]
    if min(separations)<1e-5 or min(1.+tau)<=1.:
        raise ValueError("geometric returns nearly coalesced")
    # Swapping input fields flips both the raw clock difference and raw K.
    common_times = 1.+tau
    C = float(common_times[1]-common_times[0])
    row = {"parameters":params,"shapes":shapes,"start":x,"events":events,"input_to_canonical_order":order,
           "unsorted_K":float(first[1]-first[0]),"K":K,"relative_K":K/s,"C":C,"normalized_C":C*s/K,
           "state_separations_inf":separations,"calibrated_rates":first[order],"calibrated_alphas":growth,
           "calibrated_third_times":common_times,"calibrated_scan_speeds":speeds,
           "heterogeneity":heterogeneity,"method":settings.method,"rtol":settings.rtol,"atol":settings.atol}
    if certify:
        a,b = (event["evidence"] for event in events)
        t1,t2 = (np.array([event["elapsed_bounds_u"],event["elapsed_bounds_v"]])[order] for event in (a,b))
        ranges = np.column_stack((t2[:,0]/t1[:,1],t2[:,1]/t1[:,0]))
        bounds = [ranges[1,0]-ranges[0,1],ranges[1,1]-ranges[0,0]]
        if np.any(t2[:,0]<=t1[:,1]) or t1[1,0]-t1[0,1]<MIN_RATE_GAP:
            raise ValueError("the independent crossing enclosures overlap or lose the diffusion gap")
        row.update(C_bounds=bounds,orbit_types=orbit_types(shapes,paths,second),
                   terminal_equilibria=terminal_equilibria(first[order],growth,events[1]["state"]),
                   calibrated_replay=calibrated_replay(row,settings))
    return row


def calibrated_replay(row, settings):
    durations = row["calibrated_third_times"]
    pad = max(.015,abs(durations[0]-durations[1])*.4)
    lower = max(1.+.5*(min(durations)-1.),min(durations)-pad)
    upper = max(durations)+pad
    systems = [_solve(r,a,row["start"],upper,settings)
               for r,a in zip(row["calibrated_rates"],row["calibrated_alphas"])]
    sols,fields = zip(*systems)

    def gap(t):
        x,y = [sol.sol(t) for sol in sols]
        return y-x

    def derivative(t):
        x,y = [sol.sol(t) for sol in sols]
        return float((y-x)@(fields[1](y)-fields[0](x)))

    times = np.linspace(lower,upper,49)
    slopes = np.array([derivative(t) for t in times])
    critical = [brentq(derivative,lo,hi,xtol=5e-14) for lo,hi in _sign_brackets(times,slopes,1e-17)
                if derivative(lo)<0.<derivative(hi)]
    minimum = min([lower,*critical,upper],key=lambda t:np.linalg.norm(gap(t)))
    return {"start_gap":gap(0.),"scan2_gap":gap(1.),
            "terminal_simultaneous_gaps":[gap(t) for t in durations],
            "geometric_state_difference":sols[1].sol(durations[1])-sols[0].sol(durations[0]),
            "terminal_window":[lower,upper],"terminal_minimum":{"time":minimum,"gap":gap(minimum),
                "norm":float(np.linalg.norm(gap(minimum))),"kind":"interior" if minimum in critical else "endpoint"}}


def times(row):
    return np.array([event["times"] for event in row["events"]])


def same_sheet(old,new):
    if np.sign(old["unsorted_K"])!=np.sign(new["unsorted_K"]):
        raise ValueError("calibrated diffusion order changed")
    if not np.array_equal(np.sign([event["angle"] for event in old["events"]]),
                          np.sign([event["angle"] for event in new["events"]])):
        raise ValueError("crossing orientation changed")
    return new


def replay(scout):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(same_sheet(scout,track(scout["parameters"],times(scout),settings,certify=True)))
        except FAILURES as error:
            rows.append({"method":settings.method,"error":str(error)})
    agreed = all("error" not in row for row in rows) and all(
        _solver_agreement(a["evidence"],b["evidence"]) for a,b in zip(*(row["events"] for row in rows)))
    return {"agreed":agreed,"rows":rows}


def follow(seed, direction, extent, steps, failures):
    last = current = seed
    prior_parameter = parameter = 0.
    step = nominal = extent/steps
    rows = [seed]
    while abs(parameter)<abs(extent)-1e-13:
        target = np.copysign(min(abs(parameter+step),abs(extent)),extent)
        forecast = times(current)
        if parameter!=prior_parameter:
            forecast += (target-parameter)/(parameter-prior_parameter)*(times(current)-times(last))
        try:
            new = track(seed["parameters"]+target*direction,times(current),prediction=forecast)
            same_sheet(current,new)
        except FAILURES as error:
            failures[str(error)] += 1
            step /= 2
            if abs(step)<abs(nominal)/20:
                break
            continue
        last,current = current,{**new,"ray_parameter":target}
        prior_parameter,parameter = parameter,target
        rows.append(current)
        step = np.copysign(min(abs(nominal),1.5*abs(step)),extent)
    return rows


def bracket(left, right):
    results = []
    for settings in SETTINGS:
        def actual(t, certify=False):
            middle = (1.-t)*times(left)+t*times(right)
            params = (1.-t)*left["parameters"]+t*right["parameters"]
            return same_sheet(left,track(params,middle,settings,certify=certify))
        try:
            ends = [actual(t,True) for t in (0.,1.)]
            a,b = [end["C_bounds"] for end in ends]
            if not (a[1]<0.<b[0] or b[1]<0.<a[0]):
                raise ValueError("independent endpoint C intervals fail to separate zero")
            root = brentq(lambda t:actual(t)["C"],0.,1.,xtol=5e-13)
            results.append({"method":settings.method,"root_fraction":root,"ends":ends,"root":actual(root,True)})
        except FAILURES as error:
            results.append({"method":settings.method,"error":str(error)})
    verified = all("error" not in item for item in results) and abs(results[0]["root_fraction"]-results[1]["root_fraction"])<1e-5
    if verified:
        verified = all(np.max(np.abs(item["root"]["calibrated_replay"]["terminal_simultaneous_gaps"]))<1e-9
                       and np.max(abs(item["root"]["calibrated_replay"]["scan2_gap"]))<1e-10 for item in results)
    return {"stage":"C-bracket","verified":verified,"results":results}


def stable(row):
    return (row["relative_K"]>=1e-3 and min(row["state_separations_inf"])>=.003
            and min(abs(event["angle"]) for event in row["events"])>=1e-5
            and np.min(row["calibrated_scan_speeds"])>=2e-5
            and min(row["calibrated_third_times"])>=1.04)


def scales(params):
    return np.maximum([.15,.0005,.15,.0005,.16,.003],abs(params)*[.22,.38,.22,.38,.06,.32])


def discover(params, horizon, samples):
    shapes,x,paths,velocities = make_paths(params,horizon,SETTINGS[0])
    results = find_async_intersections(*paths,*velocities,horizon,logits=False,samples=samples,
                                       state_atol=STATE_ATOL,angle_floor=ANGLE_FLOOR,max_candidates=72)
    roots = results["intersections"]
    rows = []
    for a,b in itertools.combinations(roots,2):
        start,end = (np.array([event["t_u"],event["t_v"]]) for event in (a,b))
        if min(end-start)<=0.:
            continue
        try:
            rows.append(track(params,np.vstack((start,end))))
        except FAILURES:
            continue
    history = orbit_types(shapes,paths,np.full(2,horizon))
    kind = "/".join(item["initial_cone"] for item in history)
    turns = any(any(item["component_turns"]) for item in history)
    return rows,kind,turns,len(roots)


def describe(row):
    return {"C":row["C"],"normalized_C":row["normalized_C"],"K":row["K"],
            "separation":min(row["state_separations_inf"]),"angles":[event["angle"] for event in row["events"]],
            "min_speed":float(np.min(row["calibrated_scan_speeds"])),"clocks":times(row)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",choices=SEEDS,action="append")
    parser.add_argument("--span",type=float,default=1.)
    parser.add_argument("--steps",type=int,default=6)
    parser.add_argument("--random-rays",type=int,default=2)
    parser.add_argument("--greedy",type=int,default=0)
    parser.add_argument("--discover",type=int,default=0)
    parser.add_argument("--mixed-discovery",action="store_true",help="force mixed initial velocities in a discovery stratum")
    parser.add_argument("--samples",type=int,default=112)
    parser.add_argument("--seed",type=int,default=20261230)
    parser.add_argument("--case",type=json.loads,help="JSON with parameters and clocks in unit-diffusion time")
    parser.add_argument("--vector",type=float,nargs=6,help="continue an explicit case along this chart direction")
    args = parser.parse_args()
    if not (0<args.span<=8. and args.steps>=0 and args.random_rays>=0 and args.greedy>=0
            and args.discover>=0 and args.samples>=24):
        parser.error("invalid continuation budget")
    if args.vector is not None and (not args.case or args.steps<1 or not np.any(args.vector)
                                    or not np.all(np.isfinite(args.vector))):
        parser.error("--vector requires a finite nonzero direction, --case and positive --steps")
    if args.case:
        seed = track(np.array(args.case["parameters"]),args.case["clocks"])
        emit({"stage":"explicit","replay":replay(seed)})
        if args.vector is not None:
            failures = Counter()
            ray = follow(seed,np.asarray(args.vector),args.span,args.steps,failures)
            for a,b in zip(ray,ray[1:]):
                if a["C"]*b["C"]<0.:
                    emit(bracket(a,b))
            screened = [row for row in ray if stable(row)]
            closest = min(screened,key=lambda row:abs(row["normalized_C"]),default=None)
            emit({"stage":"explicit-ray","failures":failures,
                  "path":[{**describe(row),"parameter":row.get("ray_parameter",0.)} for row in ray],
                  "last":replay(ray[-1]),"stable_closest":None if closest is None else replay(closest)})
        return
    rng = np.random.default_rng(args.seed)
    count,failures = Counter(),Counter()
    best = {}
    seeds = {}

    def retain(row, origin):
        count["resolved_pairs"] += 1
        count["negative_normalized_C"] += row["normalized_C"]<0.
        objectives = {"closest":abs(row["normalized_C"]),
                      "slowest_terminal":float(min(row["calibrated_scan_speeds"][2]))}
        if stable(row):
            count["stable_pairs"] += 1
            objectives["stable_closest"] = abs(row["normalized_C"])
            objectives["stable_slowest_terminal"] = float(min(row["calibrated_scan_speeds"][2]))
        if isinstance(origin,dict) and "discovery" in origin:
            objectives["discovery_closest"] = abs(row["normalized_C"])
            if "mixed" in origin["initial_cones"]:
                objectives["discovery_mixed_closest"] = abs(row["normalized_C"])
            if origin["turning"]:
                objectives["discovery_turning_closest"] = abs(row["normalized_C"])
        for key,value in objectives.items():
            if key not in best or value<best[key][0]:
                best[key] = value,row,origin

    for name in args.family or ("cubic-tail","uniform","short","slow"):
        params, clocks = seed_input(name)
        start = track(params,clocks)
        seeds[name] = start
        retain(start,name)
        emit({"stage":"seed","family":name,"replay":replay(start)})
        basis = np.vstack((np.eye(6),rng.uniform(-1.,1.,(args.random_rays,6))))
        if args.steps:
            for index,axis in enumerate(basis):
                for direction in (-1.,1.):
                    ray = follow(start,axis*scales(params),direction*args.span,args.steps,failures)
                    provenance = {"family":name,"ray":index,"vector":axis*scales(params),
                                  "target":direction*args.span}
                    for a,b in zip(ray,ray[1:]):
                        retain(b,provenance)
                        if a["C"]*b["C"]<0.:
                            emit({**bracket(a,b),"origin":provenance})
                    emit({"stage":"ray","origin":provenance,"accepted":len(ray)-1,
                          "path":[{**describe(row),"parameter":row.get("ray_parameter",0.)} for row in ray]})

    for objective in ("stable_closest","slowest_terminal"):
        if objective not in best:
            continue
        current = best[objective][1]
        for index in range(args.greedy):
            fraction = .4*(.5**(index//3))
            for axis in rng.permutation(6):
                for sign in (-1.,1.):
                    params = current["parameters"].copy()
                    params[axis] += fraction*sign*scales(params)[axis]
                    try:
                        candidate = same_sheet(current,track(params,times(current)))
                    except FAILURES as error:
                        failures[str(error)] += 1
                        continue
                    provenance = {"greedy":objective,"round":index,"axis":int(axis),"sign":sign}
                    retain(candidate,provenance)
                    if current["C"]*candidate["C"]<0.:
                        emit({**bracket(current,candidate),"origin":provenance})
            current = best[objective][1]

    if args.discover:
        base = list(seeds.values())
        for index in range(args.discover):
            anchor = base[index%len(base)]
            params = anchor["parameters"]+rng.normal(0,.85,6)*scales(anchor["parameters"])
            if index%3==0:
                params[:4] += rng.uniform(-.65,.65,4)*np.repeat(np.maximum(abs(params[[0,2]]),.25),2)
            elif args.mixed_discovery and index%3==1:
                # Start one or both physical orbits with opposite velocity signs.
                for pair in ((index%2,) if index%2 else (0,1)):
                    i = 2*pair
                    speeds = max(.1,abs(params[i]))*rng.uniform(.05,1.25,2)
                    speeds[(index//3+pair)%2] *= -1.
                    params[i:i+2] = np.mean(speeds),(speeds[0]-speeds[1])/2
                params[4:] += rng.uniform(-.4,.4,2)
            horizon = min(35.,max(1.5,2.5*float(np.max(times(anchor)))))
            count["discovery_attempts"] += 1
            try:
                rows,kind,turns,roots = discover(params,horizon,args.samples)
            except FAILURES as error:
                failures[str(error)] += 1
                continue
            count["discovery_initial_"+kind] += 1
            count["discovery_turning"] += turns
            count["discovery_intersections"] += roots
            count["discovery_double_orbits"] += bool(rows)
            count["discovery_turning_double_orbits"] += bool(rows) and turns
            for row in rows:
                origin = {"discovery":index,"initial_cones":kind,"turning":turns}
                retain(row,origin)
                if row["C"]<0.:
                    count["discovery_negative"] += 1
                    emit({"stage":"discovery-negative","origin":origin,"replay":replay(row)})
                    if count["discovery_negative"]==1:
                        for direction in (*np.eye(6),*(-np.eye(6))):
                            ray = follow(row,direction*scales(params),.5,5,failures)
                            for a,b in zip(ray,ray[1:]):
                                retain(b,origin)
                                if a["C"]*b["C"]<0.:
                                    emit({**bracket(a,b),"origin":origin})
    emit({"stage":"summary","counts":count,"failures":failures,
          "best":{key:{"origin":origin,"metrics":describe(row),"replay":replay(row)}
                  for key,(_,row,origin) in best.items()}})


if __name__ == "__main__":
    main()
