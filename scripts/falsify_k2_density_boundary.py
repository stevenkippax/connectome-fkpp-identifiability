"""Test the T20 dagger bracket on fitted scan data and finite positive-gap loops."""

import argparse
from collections import Counter

import numpy as np

from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import audit, verify
from falsify_k2_flow import f, logit, sigmoid, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_peak_boundary import fitted_step
from falsify_k2_ratio_clock import _fixed_scan2
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


STARTS = (
    AttackCase("ratio-maximum", .07889434918264862, .13714445879544124,
               (-2.192977545324142, 1.9593562355882719), (.8915629533516908, .9821489120168054), 8.),
    AttackCase("bracket-minimum", .07941322414201119, .13901247266470626,
               (-2.1777321389001676, 1.9651374739502732), (.8924886258817278, .9821532529042666), 8.),
)
DIAGONAL_START = AttackCase("exact-diagonal-anchor", .7059406167061821, 1.032149658460325,
                            (-3.450266367473272,-3.3459412449326784),(.7496975658290742,.704221743211389),10.)
EPSILON = 1e-9
BOUNDARY_LEVELS = (.028, .018, .012, .007, .004, .002, .001, .0004, .00015)


def scan(case, settings):
    base, shot, speed, heterogeneity = shoot(case, settings, False)
    r, s = case.rho1, case.rho2
    kappa = r/s
    a, b = np.asarray(case.alpha1), shot.alpha
    z0 = logit(case.u0)
    sign = -1. if (kappa*b-a)[0]<0 else 1.
    order = np.argsort(-sign*(kappa*b-a))
    a, b, z, z0 = (sign*item[order] for item in (a,b,base.z,z0))
    delta = kappa*b-a
    u, v = a-r*f(z), b-s*f(z)
    g = delta+(1-kappa)*v
    x = sigmoid(z)
    out = {"case":case._asdict(), "method":settings.method, "alpha2":shot.alpha, "delta":delta,
           "kappa":kappa, "g":g, "u_logit_velocity":u, "v_logit_velocity":v,
           "scan2_state":x, "scan2_spread":float(x[0]-x[1]), "initial_spread":float(np.diff(sigmoid(z0))[0]),
           "rho_A":float(1+(x[0]-x[1])**2/(x[1]*(1-x[1]))), "scan2_fit_defect":float(np.max(abs(shot.residual))),
           "W_A":float(delta[1]*u[0]-delta[0]*u[1]),
           "ordered_decreasing":bool(min(delta)>EPSILON and delta[0]-delta[1]>EPSILON and max(*u,*v)<-EPSILON
                                     and min(speed,heterogeneity)>EPSILON)}
    if min(delta)<=EPSILON or v[1]>=-EPSILON:
        return out
    beta = delta[1]/delta[0]
    theta = (1-kappa)*(-v[1])/delta[0]
    theta_tilde = kappa*theta+(1-kappa)*beta
    p0 = x[0]*(1-x[0])
    bracket = out["rho_A"]*((1-kappa)*beta**2+2*kappa*beta*theta-kappa*theta**2)/(theta*theta_tilde)-beta
    out.update(delta_ratio=float(1/beta), beta=beta, theta=theta, theta_tilde=theta_tilde,
               g0_over_delta0=float(g[0]/delta[0]), bracket=float(bracket),
               dagger_derivative_at_boundary=float((1-kappa)*s*delta[0]/p0*bracket),
               R=float(theta/beta), R_threshold=float(1+1/np.sqrt(kappa)))
    out["sign_sector"] = bool(out["ordered_decreasing"] and g[0]>EPSILON and g[1]<-EPSILON and out["W_A"]>EPSILON
                             and beta<theta<1)
    return out


def classify(row):
    if not row.get("sign_sector"):
        return None
    small = row["g0_over_delta0"] <= .08
    if small and 3<=row["delta_ratio"]<=6 and .5<=row["kappa"]<=.8:
        return "large-delta"
    if (small and abs(row["scan2_spread"])<=.015 and row["rho_A"]<1.015
            and abs(row["initial_spread"])>=.018 and row["theta"]>=.85):
        return "near-diagonal"
    return None


def inverse_design(rng, index, family, horizon, reference):
    if family=="near-diagonal":
        sector = (index//2)%4
        mean = rng.uniform(-4.2,4.2) if sector==0 else rng.uniform(-2.5,2.5)
        contrast = 0. if sector==3 else rng.choice([-1.,1.])*10**rng.uniform(-5.,-1.5)
        x = sigmoid([mean+contrast,mean-contrast])
        r = float(10**rng.uniform(-1.9 if sector==0 else -.95,.26))
        kappa = float(rng.uniform(.5,.94))
        magnitude = float(10**rng.uniform(-1.,.55))
        cap = .65 if sector==0 else .17
        tilt = float(np.exp(rng.uniform(-cap,cap)))
        velocity = -magnitude*np.array([tilt,1/tilt])
    else:
        scatter = (.10,.23,.44,.74)[index%4]
        x = sigmoid(logit(reference["scan2_state"])+rng.normal(size=2)*scatter)
        r = float(reference["case"]["rho1"]*np.exp(rng.normal()*.82))
        kappa = float(rng.uniform(.5,.8))
        velocity = np.asarray(reference["u_logit_velocity"])*np.exp(rng.normal(size=2)*scatter)
    return _fixed_scan2(f"dagger-{family}-{index:04d}",r,r/kappa,x,x*(1-x)*velocity/r,horizon)


def continued_case(anchor, offset, index):
    r = anchor.rho1*np.exp(.70*offset[0]); s = r/(anchor.rho1/anchor.rho2)
    a = np.asarray(anchor.alpha1)*np.exp(.48*offset[1:3])
    x = sigmoid(logit(anchor.u0)+.8*offset[3:])
    return anchor._replace(name=f"{anchor.name}-g0-{index:02d}",rho1=float(r),rho2=float(s),alpha1=tuple(a),u0=tuple(x))


def continue_g0(anchor, lock_theta, collect, emit, *, fixed_rates=False):
    original = scan(anchor,SETTINGS[0])
    offset = np.zeros(5)
    target_ratio, target_theta = original["delta_ratio"],original["theta"]
    previous = original["g0_over_delta0"]
    levels = [point for point in BOUNDARY_LEVELS if point<previous]
    accepted, retry = 0,0
    while levels and retry<9:
        goal = levels[0]
        memo = {}

        def measure(point):
            key = tuple(point)
            if key not in memo:
                memo[key] = scan(continued_case(anchor,point,accepted+1),SETTINGS[0])
            return memo[key]

        def residual(point):
            row = measure(point)
            values = [(row["g0_over_delta0"]-goal)/.035,(row["delta_ratio"]-target_ratio)/target_ratio]
            if lock_theta:
                values.append((row["theta"]-target_theta)/.4)
            if fixed_rates:
                values.append(point[0])
            return np.asarray(values)

        try:
            next_offset, error = fitted_step(residual,offset)
            check = measure(next_offset)
            valid = max(abs(error))<3e-6 and classify(check)=="large-delta"
        except (*FAILURES, KeyError):
            valid = False
        if not valid:
            if previous/goal<1.025:
                break
            levels.insert(0,np.sqrt(previous*goal))
            retry += 1
            continue
        accepted += 1
        offset, previous = next_offset, goal
        levels.pop(0)
        label = "continuation-fixed-rates" if fixed_rates else "continuation-fixed-theta" if lock_theta else "continuation-free-theta"
        collect(AttackCase(**check["case"]), label, check)
    emit({"kind":"continuation_summary", "anchor":anchor._asdict(), "fixed_theta":lock_theta,"fixed_rates":fixed_rates,
          "accepted":accepted, "retries":retry, "last_g0_over_delta0":previous})


def continue_diagonal(anchor, collect):
    data = scan(anchor,SETTINGS[0])
    z = logit(float(np.mean(data["scan2_state"])))
    r0, kappa = anchor.rho1, data["kappa"]
    u0 = data["u_logit_velocity"]
    origin = np.zeros(4)
    accepted = 0
    for theta in (.970,.979,.986,.992,.997):
        memo = {}
        target_g = data["g0_over_delta0"]*(1-theta)/(1-data["theta"])

        def observe(point):
            key = tuple(point)
            if key not in memo:
                q = float(sigmoid(z+point[0]*.7))
                r = r0*np.exp(point[1]*.55)
                x = np.full(2,q)
                velocity = u0*np.exp(.48*point[2:])
                case = _fixed_scan2(f"exact-diagonal-theta-{accepted+1}",r,r/kappa,x,x*(1-x)*velocity/r,anchor.tau)
                memo[key] = case,scan(case,SETTINGS[0])
            return memo[key]

        def residual(point):
            _, row = observe(point)
            return np.array([(row["theta"]-theta)/.05,(row["beta"]-data["beta"])/.06,
                             (row["g0_over_delta0"]-target_g)/.03])

        try:
            offset,error = fitted_step(residual,origin)
            case,row = observe(offset)
        except (*FAILURES,KeyError):
            break
        if max(abs(error))>=3e-6 or classify(row)!="near-diagonal":
            break
        collect(case,"fixed-diagonal theta continuation",row)
        origin = offset
        accepted += 1
    emit({"kind":"diagonal_continuation_summary","anchor":anchor._asdict(),"accepted":accepted})


def run(seed, count, tune, samples, finalists, horizon, directed_only=False):
    rng = np.random.default_rng(seed)
    counts, scans, loops, seen = Counter(), [], [], set()
    starts = tuple(case._replace(tau=horizon) for case in STARTS)
    reference = scan(starts[0],SETTINGS[0])

    def collect(case, origin, row=None):
        key = (case.rho1,case.rho2,*case.alpha1,*case.u0,case.tau)
        if key in seen:
            return
        seen.add(key)
        counts["original_designs"] += 1
        try:
            row = scan(case,SETTINGS[0]) if row is None else row
        except FAILURES as exception:
            counts["shot_error"] += 1
            emit({"kind":"scout", "origin":origin, "case":case._asdict(), "status":"shot error", "error":str(exception)})
            return
        family = classify(row)
        row.update(origin=origin,family=family)
        if abs(row["scan2_spread"])<.015 and abs(row["initial_spread"])>=.018:
            counts["near_diagonal_after_nonuniform_history"] += 1
            if row.get("sign_sector"):
                counts["near_diagonal_sign_sector"] += 1
                counts["near_diagonal_sign_sector_dagger_negative"] += row["bracket"]<0
        if family is None:
            emit({"kind":"scout", "status":"outside target", **row})
            return
        counts[f"{family}_fitted"] += 1
        scans.append((case,row))
        if row["bracket"]<0:
            counts[f"{family}_dagger_negative"] += 1
        if row["g0_over_delta0"]<.005:
            counts[f"{family}_very_small_g0"] += 1
        try:
            graph = audit(case,SETTINGS[0],samples,endpoints=True,require_variance=False,probe_near_scan=True)
        except FAILURES as exception:
            graph = {"status":"geometry error","error":str(exception)}
        if graph["status"]=="qualified positive loop":
            loops.append((case,row,graph))
            counts[f"{family}_genuine_loops"] += 1
            counts[f"{family}_dagger_negative_loops"] += row["bracket"]<0
            counts[f"{family}_very_small_g0_loops"] += row["g0_over_delta0"]<.005
            counts["density_samples"] += graph["resolved_density_points"]
            counts["negative_N_samples"] += graph["t17_negative_points"]
            counts["A_above_one_samples"] += graph["t17_A_above_one_points"]
            counts["near_scan_samples"] += graph["resolved_near_scan_points"]
        extract = ("first_return","t17_A_maximum","t17_minimum","t17_A_above_one_points","t17_negative_points",
                   "matched_endpoints","interior_y_range","loop_interval","resolved_near_scan_points","error")
        emit({"kind":"scout","status":graph["status"],**row,
              "loop":{key:graph[key] for key in extract if key in graph}})

    for anchor in starts[:1] if directed_only else starts:
        collect(anchor,"archived")
    for index in range(0 if directed_only else count):
        family = "near-diagonal" if index%2 else "large-delta"
        counts[f"{family}_inverse_attempts"] += 1
        try:
            collect(inverse_design(rng,index,family,horizon,reference),"matched inverse")
        except FAILURES:
            counts[f"{family}_inverse_error"] += 1
    if directed_only:
        diagonal = DIAGONAL_START._replace(tau=horizon)
        collect(diagonal,"exact-diagonal anchor")
        continue_diagonal(diagonal,collect)
        continue_g0(starts[0],False,collect,emit,fixed_rates=True)
    else:
        for anchor, lock in zip(starts,(True,False)):
            continue_g0(anchor,lock,collect,emit)
    for index in range(0 if directed_only else tune):
        family = "near-diagonal" if index%3==0 else "large-delta"
        known = [(case,row) for case,row in scans if row["family"]==family]
        if not known:
            continue
        metric = (lambda item:item[1]["bracket"]) if index%2 else (lambda item:item[1]["g0_over_delta0"])
        choices = sorted(known,key=metric)[:5]
        source = choices[int(rng.integers(len(choices)))][0]
        rate = float(10**rng.uniform(-1.9,-.48))
        point = rng.normal(size=5)*rate
        collect(continued_case(source,point,index+1000)._replace(name=f"dagger-local-{index:04d}"),"targeted neighbor")

    picks = {}
    for family in ("large-delta","near-diagonal"):
        local = [item for item in loops if item[1]["family"]==family]
        for label, value in (
            ("A maximum",lambda item:-(item[2]["t17_A_maximum"] or {}).get("t17_A",0)),
            ("smallest scan g0",lambda item:item[1]["g0_over_delta0"]),
            ("most negative bracket",lambda item:item[1]["bracket"]),
        ):
            for case,row,graph in sorted(local,key=value)[:finalists]:
                picks.setdefault(case.name,(case,row,graph,[]))[3].append(label)
        loop_keys = {case.name for case,_,_ in local}
        misses = [(case,row) for case,row in scans if row["family"]==family and row["bracket"]<0 and case.name not in loop_keys]
        for case,row in sorted(misses,key=lambda item:item[1]["g0_over_delta0"])[:min(2,finalists)]:
            replay(case,row,None,["dagger-negative scan without qualified loop"],samples,counts)
    for case,row,graph,labels in picks.values():
        replay(case,row,graph,labels,samples,counts)
    emit({"kind":"summary","seed":seed,"counts":counts,
          "strongest_A":max(((graph["t17_A_maximum"] or {}).get("t17_A",0.) for _,_,graph in loops),default=None),
          "most_negative_loop_bracket":min((row["bracket"] for _,row,_ in loops),default=None)})


def replay(case, row, graph, labels, samples, counts):
    scan_controls = []
    for settings in SETTINGS:
        try:
            item = scan(case,settings)
            item["family"] = classify(item)
        except FAILURES as exception:
            item = {"method":settings.method,"error":str(exception)}
        scan_controls.append(item)
    good = all(item.get("family")==row["family"] for item in scan_controls)
    new_graph = None
    if graph is not None:
        new_graph = verify(case,graph,max(140,2*samples),endpoints=True,require_variance=False,probe_near_scan=True)
        counts["independent_genuine_loops"] += bool(good and new_graph["confirmed_loop"])
        counts["independent_negative_N"] += bool(good and new_graph["verified_negative_t17"])
        counts["independent_A_above_one"] += bool(good and new_graph["verified_t17_A_above_one"])
    else:
        new_graph = []
        for settings in SETTINGS:
            try:
                result = audit(case,settings,max(140,2*samples),require_variance=False,probe_near_scan=True)
                new_graph.append({"method":settings.method,"status":result["status"],"event":result.get("first_return")})
            except FAILURES as exception:
                new_graph.append({"method":settings.method,"error":str(exception)})
    emit({"kind":"replay","case":case._asdict(),"reasons":labels,"independent_scan_target":good,
          "scan_controls":scan_controls,"geometry":new_graph})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20261223)
    parser.add_argument("--count",type=int,default=190)
    parser.add_argument("--tune",type=int,default=96)
    parser.add_argument("--samples",type=int,default=68)
    parser.add_argument("--finalists",type=int,default=1)
    parser.add_argument("--horizon",type=float,default=8.)
    parser.add_argument("--directed-only",action="store_true",help="use fixed-rate and exactly diagonal continuations")
    args = parser.parse_args()
    if min(args.count,args.tune,args.finalists)<0 or args.samples<32 or not 4 <= args.horizon <= 32:
        parser.error("invalid search budget or horizon")
    run(args.seed,args.count,args.tune,args.samples,args.finalists,args.horizon,args.directed_only)


if __name__=="__main__":
    main()
