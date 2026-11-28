"""Stress T24's initial speed bound by shooting a complete transit of duration one."""

import argparse
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq, differential_evolution
from scipy.stats import qmc

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_flow import (branch_derivative, f, initial_velocity, logit, shoot_alpha, sigmoid,
                             sigmoid_difference, solve_flow)
from falsify_k2_lag_sign import FAILURES, SETTINGS, STATE_ATOL, _first_return
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_rho import emit


def inputs(point):
    """Prescribe both rival velocities, including a tie, and shoot the slower diffusion."""
    rate, rate_fraction, midpoint, contrast, magnitude, imbalance = point
    r = 10.**rate
    s = r + 10.**rate_fraction
    z = midpoint + np.array([.5, -.5])*10.**contrast
    speed = 10.**magnitude
    w = -speed*np.exp([imbalance, -imbalance])
    return r, s, sigmoid(z), s*f(z)+w


BOUNDS = ((-3., 2.6), (-3., 2.6), (-7., 7.), (-1.65, .85), (-1.8, 1.3), (-.9, .9))


def check(point, settings, verify=False):
    r, s, x, b = inputs(point)
    if s>1000 or np.max(abs(b))>50 or np.min(x)<1e-5 or np.max(x)>1.-1e-5:
        return {"status":"outside box"}
    z = logit(x)
    rival = solve_flow(s,b,z,1.,settings,sensitivities=True,dense_output=verify)
    shot = shoot_alpha(r,z,rival.z,b+(r-s)*branch_derivative(rival),settings)
    a = shot.alpha
    if np.max(abs(a))>50:
        return {"status":"fitted growth outside box"}
    vu, vv = a-r*f(z), b-s*f(z)
    initial_speed = np.linalg.norm(x*(1-x)*vu)
    if initial_speed<1e-8 or abs(x[0]-x[1])+abs(a[0]-a[1])<1e-8:
        return {"status":"excluded initial state"}
    delta = (r/s)*b-a
    if max(vu)>=-1e-9 or max(vv)>=-1e-9 or min(delta)<=1e-10:
        return {"status":"outside declining positive-offset sector"}
    order = np.argsort(delta)[::-1]
    maximum = np.max(-vv)
    required = (1.-r/s)*maximum
    score = delta[order[0]]/required
    w_start = delta[order[1]]*vu[order[0]]-delta[order[0]]*vu[order[1]]
    row = {"status":"fitted", "point":point,"rho1":r,"rho2":s,"alpha1":a,"alpha2":b,"u0":x,
           "method":settings.method,"rtol":settings.rtol,"atol":settings.atol,"initial_speed":initial_speed,
           "initial_logit_velocity_u":vu,"initial_logit_velocity_v":vv,"delta":delta,"order":order,
           "R_loop":s/r, "delta0_over_required":score,"R_max_over_R_loop":r/s+(1.-r/s)*score,
           "W_start":w_start,"departure_sine":w_start/(np.linalg.norm(delta)*np.linalg.norm(vu)),
           "scan2":sigmoid(rival.z)}
    if not verify:
        return row
    base = solve_flow(r,a,z,1.,settings,dense_output=True)
    gap = base.z-rival.z
    if np.max(abs(gap))>2e-9:
        raise ArithmeticError("fixed-input forward replay of scan 2 missed")
    samples = np.linspace(0.,1.,193)
    axis = int(order[1])
    def chart(flow):
        ordered = lambda t: flow.at(t)[order]
        return _inverse_chart(ordered,-1.,samples,ordered(samples),1)
    u,v = chart(base),chart(rival)
    if u is None or v is None:
        raise ArithmeticError("unresolved decreasing occupancy chart")
    lo,hi = max(u[0][0],v[0][0]),min(u[0][-1],v[0][-1])
    phase = [float(sigmoid_difference(v[2](p)[1],u[2](p)[1])) for p in lo+(hi-lo)*samples[1:-1]]
    vv_end = b-s*f(rival.z)
    w_end = delta[order[1]]*(a-r*f(base.z))[order[0]]-delta[order[0]]*(a-r*f(base.z))[axis]
    resolved = np.sign(np.asarray(phase)[np.abs(phase)>1e-11])
    row.update(scan2_logit_error=gap, W_end=w_end, phase_min=min(phase),phase_max=max(phase),
               resolved_phase_samples=resolved.size, observed_interior_crossings=int(np.count_nonzero(np.diff(resolved))),
               terminal_Rmax_over_Rloop=r/s+max(delta)/max(-vv_end))
    return row


def antidiagonal_point(s, kappa, x_low, x_high_deficit, speed, ratio):
    """Build the original shooting coordinates before sorting the fitted offset."""
    r = s*kappa
    z = logit([1.-x_high_deficit,x_low])
    return (np.log10(r),np.log10(s-r),np.mean(z),np.log10(z[0]-z[1]),
            np.log10(speed),-.5*np.log(ratio))


def _flux_geometry(x):
    p0,p1 = x*(1.-x)
    edge = (x[0]-x[1])**2
    numerator = p1*edge-(p0*p0-p1*p1)
    return {"variance_margin":float(p0-p1),"derivative_numerator":float(numerator),
            "d_fbar_dx0":float(numerator/(2.*p0*p0*p1))}


def _fbar(x):
    return (x[0]-x[1])**2*(np.sum(x,axis=0)-1.)/np.prod(x*(1.-x),axis=0)/2.


def _ordered_corner(x):
    geometry = _flux_geometry(x)
    return (.012<x[0]<.15 and .86<x[1]<.997 and geometry["variance_margin"]>1e-9
            and geometry["derivative_numerator"]>1e-9)


def _common_q_clock_bounds(event, a, b, r, s):
    """Propagate both return windows through their shared physical node 1."""
    clocks = np.array([event["t_u"],event["t_v"]])
    windows = np.array([event["elapsed_bounds_u"],event["elapsed_bounds_v"]])
    radius = np.max(abs(windows-clocks[:,None]),axis=1)
    rates = np.array([r,s])
    growth = np.array([a,b])
    x,q = np.array([event["state_u"],event["state_v"]]).T
    velocity = growth[:,1]*q*(1.-q)+rates*(x-q)
    slope_error = (abs(growth[:,1])+2.*rates)*STATE_ATOL
    # Bound |d²q/dt²| using the physical Jacobian on the whole occupancy box.
    field_bound = abs(growth)/4.+rates[:,None]
    curvature = rates*field_bound[:,0]+(abs(growth[:,1])+rates)*field_bound[:,1]
    q_error = abs(q[0]-q[1])+2.*STATE_ATOL+slope_error@radius+.5*curvature@(radius**2)
    # Use F_u1*dt_u-F_v1*dt_v = O(q_error) for the same common coordinate.
    ratio = clocks[1]/clocks[0]
    ratio_error = (abs(velocity[0]/velocity[1]-ratio)*radius[0]+q_error/abs(velocity[1]))/(clocks[0]-radius[0])
    return (ratio-ratio_error,ratio+ratio_error)


def _antidiagonal_audit(paths, clocks, a, b, r, s, delta, event, samples):
    kapp = r/s
    origin = sigmoid(paths[0](0.))
    results = {"time_average_fbar":[],"action_along":[],"quadrature_error":[],"W_roots":[],
               "along_path_d_fbar_dx0_ranges":[]}
    diagrams = []
    for i,(path,rate,rho,duration) in enumerate(zip(paths,(a,b),(r,s),clocks)):
        def velocity(t):
            return rate-rho*f(path(t))

        def W(t):
            vector = velocity(t)
            return float(delta[1]*vector[0]-delta[0]*vector[1])

        def integrate(t):
            return np.array([_fbar(sigmoid(path(t)))/duration,W(t)])

        result,error = quad_vec(integrate,0.,duration,epsabs=2e-12,epsrel=5e-11)
        results["time_average_fbar"].append(float(result[0]))
        results["action_along"].append(float(result[1]))
        results["quadrature_error"].append(float(error))
        t_grid = np.unique(np.r_[np.linspace(0.,duration,samples),duration*np.geomspace(1e-6,1.,24)])
        normalized = np.array([W(t)/(np.linalg.norm(delta)*np.linalg.norm(velocity(t))) for t in t_grid])
        roots = []
        for lo,hi in _sign_brackets(t_grid,normalized,1e-9):
            t = brentq(W,lo,hi,xtol=5e-14)
            x = sigmoid(path(t))
            away = min(np.max(abs(x-origin)),np.max(abs(x-event["state_u"])))>1e-6
            roots.append({"t":t,"state":x,"time_bracket":[lo,hi],"W_bracket":[W(lo),W(hi)],
                          "normalized_W_bracket":[float(np.interp(t,t_grid,normalized)) for t in (lo,hi)],
                          "interior_antidiagonal":bool(away and _ordered_corner(x)),**_flux_geometry(x)})
        results["W_roots"].append(roots)
        z = path(t_grid)
        geometry = [_flux_geometry(sigmoid(point))["d_fbar_dx0"] for point in z.T]
        results["along_path_d_fbar_dx0_ranges"].append([min(geometry),max(geometry)])
        diagrams.append(_inverse_chart(path,-1.,t_grid,z,1))

    measured_flux = results["time_average_fbar"][1]-results["time_average_fbar"][0]
    chord = logit(origin)-(paths[0](clocks[0])+paths[1](clocks[1]))/2.
    mean_speed = np.mean(chord)/(clocks[1]/kapp)
    action = delta[0]*chord[1]-delta[1]*chord[0]
    results.update(chord_logit_drop=chord,chord_action=action,
                   quadrature_action_defects=np.asarray(results["action_along"])-action,
                   separate_mean_flux_difference=measured_flux,scaled_mean_flux_difference=r*measured_flux/np.mean(delta),
                   mean_flux_identity_defect=(np.mean(delta)-r*measured_flux)/mean_speed-(clocks[1]/(kapp*clocks[0])-1.),
                   mean_rival_same_diffusion_speed=mean_speed)

    # Compare the graphs at equal occupancy using an unweighted q average.
    # The time averages above integrate separately along their own clocks.
    u,v = diagrams
    if u is None or v is None:
        return {**results,"common_q_error":"unresolved short common-node chart"}
    lo,hi = max(u[0][0],v[0][0]),min(u[0][-1],v[0][-1])
    q_min,q_max = sigmoid(-np.array([hi,lo]))
    if q_max-q_min<=1e-11:
        return {**results,"common_q_error":"unresolved common-node span"}

    @lru_cache(maxsize=1024)
    def same_coordinate(position):
        q = float(sigmoid(-position))
        left,right = map(sigmoid,(u[2](position)[1],v[2](position)[1]))
        dx = right-left
        values = [_flux_geometry(np.array([left+fraction*dx,q]))["d_fbar_dx0"]
                  for fraction in np.linspace(0.,1.,5)]
        flux_u,flux_v = (_fbar(np.array([node,q])) for node in (left,right))
        w_u = -1./(clocks[0]*(a[1]*q*(1.-q)+r*(left-q)))
        w_v = -1./(clocks[1]*(b[1]*q*(1.-q)+s*(right-q)))
        return [float(min(values)),float(max(values)),float(flux_v-flux_u),
                float((flux_v-flux_u)*w_v),float(flux_u*(w_v-w_u))]

    grid = [same_coordinate(float(pos)) for pos in np.linspace(lo,hi,samples+2)[1:-1]]
    def integrands(q):
        difference,phase,weighting = same_coordinate(float(np.clip(-logit(q),lo,hi)))[2:]
        return np.array([difference/(q_max-q_min),phase,weighting])

    (fixed_q_average,phase,weighting),error = quad_vec(integrands,q_min,q_max,epsabs=2e-12,epsrel=5e-10)
    return {**results,"common_q_flux_range":[min(point[2] for point in grid),max(point[2] for point in grid)],
            "common_q_ordinate_derivative_range":[min(point[0] for point in grid),max(point[1] for point in grid)],
            "common_q_mean_flux_difference":float(fixed_q_average),"common_q_quadrature_error":float(error),
            "rival_clock_weighted_phase_term":float(phase),"separate_clock_weighting_term":float(weighting),
            "weighted_decomposition_defect":float(phase+weighting-measured_flux)}


def antidiagonal_check(point, settings, samples=76, verify=False):
    shot = check(point,settings)
    if shot["status"]!="fitted":
        return shot
    order = shot["order"]
    r,s = shot["rho1"],shot["rho2"]
    a,b,delta,x = (np.asarray(shot[key])[order] for key in ("alpha1","alpha2","delta","u0"))
    row = {**shot,"ordered_start":x,"ordered_alpha1":a,"ordered_alpha2":b,"ordered_delta":delta,
           "ordered_delta_ratio":float(delta[0]/delta[1]),"start_geometry":_flux_geometry(x)}
    row["time_one_R_loop"] = row.pop("R_loop")
    row["time_one_R_max_over_R_loop"] = row.pop("R_max_over_R_loop")
    if not _ordered_corner(x):
        return {**row,"status":"outside ordered anti-diagonal corner"}
    if shot["W_start"]<=1e-12 or delta[0]-delta[1]<=1e-10:
        return {**row,"status":"outside positive departure"}
    horizon = 1.18
    paths = tuple(solve_flow(rho,rate,logit(x),horizon,settings,dense_output=True).at
                  for rho,rate in ((r,a),(s,b)))
    velocities = tuple(lambda t,path=path,rho=rho,rate=rate:initial_velocity(rho,rate,path(t))
                       for path,rho,rate in zip(paths,(r,s),(a,b)))
    row["scan2_logit_defect"] = np.max(abs(paths[0](1.)-paths[1](1.)))
    if row["scan2_logit_defect"]>2e-9:
        return {**row,"status":"unresolved original shot"}
    info = {"strict_delta_order":True,"scan2_independent_decreasing":True,"scan2_W_A":shot["W_start"],
            "delta":delta,"case":{"rho1":r},"normalized_alpha1":a}
    control = _first_return((*paths,*velocities),info,horizon,samples,detailed=verify)
    event = control["first_return"]
    row.update(phase_samples=control["resolved_phase_samples"],return_event=event)
    if not event or not event.get("target"):
        return {**row,"status":"no verified elementary positive return"}
    tu,tv = clocks = np.array([event["t_u"],event["t_v"]])
    kappa = r/s
    ratio = tv/(kappa*tu)
    eq_min,eq_max = (event["elapsed_bounds_v"][0]/(kappa*event["elapsed_bounds_u"][1]),
                     event["elapsed_bounds_v"][1]/(kappa*event["elapsed_bounds_u"][0]))
    initial_max = kappa*np.max(-np.asarray(shot["initial_logit_velocity_v"]))
    r_max = 1+delta[0]/initial_max
    separate_bounds = [r_max/eq_max,r_max/eq_min]
    common_q = _common_q_clock_bounds(event,a,b,r,s)
    p_bounds = [max(separate_bounds[0],r_max*kappa/common_q[1]),separate_bounds[1]]
    if common_q[0]>0.:
        p_bounds[1] = min(p_bounds[1],r_max*kappa/common_q[0])
    physical_drop = x-np.mean([event["state_u"],event["state_v"]],axis=0)
    d = logit(x)-(paths[0](tu)+paths[1](tv))/2.
    flux = (np.mean(delta)-(ratio-1.)*np.mean(d)/(tv/kappa))/r
    side_roots = []
    for rate,rho,path,duration in zip((a,b),(r,s),paths,clocks):
        def action(t):
            vector = rate-rho*f(path(t))
            return float(delta[1]*vector[0]-delta[0]*vector[1])

        w_start,w_end = action(0.),action(duration)
        root = None
        if w_start>0.>w_end:
            t = brentq(action,0.,duration,xtol=5e-14)
            state = sigmoid(path(t))
            guarded = min(np.max(abs(state-x)),np.max(abs(state-event["state_u"])))>1e-6
            root = {"elapsed":t,"state":state,"antidiagonal":bool(guarded and _ordered_corner(state)),
                    "endpoint_W":[w_start,w_end],**_flux_geometry(state)}
        side_roots.append(root)
    row.update(status="verified positive loop",R_loop=ratio,R_max=r_max,P_loop=r_max/ratio,
               P_bounds=p_bounds,independent_clock_P_bounds=separate_bounds,
               common_q_clock_ratio_bounds=common_q,canonical_fitted_alphas=[tu*a,tv*b],
               canonical_rhos=[r*tu,s*tv],physical_drop=physical_drop,
               flux_difference_from_endpoints=flux,flux_scale_from_endpoints=r*flux/np.mean(delta),
               chord_action_from_endpoints=delta[0]*d[1]-delta[1]*d[0],
               action_ratio=float(delta[0]*d[1]/(delta[1]*d[0])),W_reversal_roots=side_roots,
               both_antidiagonal_W_roots=all(root and root["antidiagonal"] for root in side_roots))
    # The geometric first return may precede the synchronized fitted endpoint.
    if max(np.max(abs(tu*a)),np.max(abs(tv*b)))>50:
        return {**row,"status":"calibrated growth outside box"}
    if verify:
        row["audit"] = _antidiagonal_audit(paths,clocks,a,b,r,s,delta,event,max(samples,128))
    return row


def antidiagonal_search(args):
    counts, rows = Counter(),[]

    @lru_cache(maxsize=None)
    def scout(detail):
        s,kappa,x0,ratio,speed,tilt = detail
        # x1 deficit is slightly smaller than x0 near the native target.
        point = antidiagonal_point(s,kappa,x0,ratio*x0,speed,tilt)
        if min(inputs(point)[:2])<.001:
            counts["diffusion outside box"] += 1
            return None
        try:
            row = antidiagonal_check(point,SETTINGS[0],args.samples)
        except FAILURES as exc:
            row = {"status":"failed integration or shooting","error":str(exc)}
        counts[row["status"]] += 1
        if row["status"]!="verified positive loop":
            return None
        rows.append(row)
        row["design"] = detail
        if row["P_bounds"][0]>1.:
            emit({"stage":"antidiagonal-candidate","scout":row})
        return row

    if args.corner is not None:
        s,kappa,x0,deficit,speed,tilt = args.corner
        point = antidiagonal_point(s,kappa,x0,deficit,speed,tilt)
        emit_antidiagonal_replay(point,["explicit"],args.samples)
        return

    control = [(s,kappa,.05,.8,speed,tilt)
               for s,kappa,speed in ((.15,.5,.3),(.4,.5,.3),(.4,.9,.3),(.7,.6,.05),
                                     (.7,.6,1.),(1.,.5,.3),(.12,.93,.6))
               for tilt in (1.65,2.,2.5,2.7,2.9,3.1)]
    for point in control:
        scout(point)
    domain = np.asarray(((.006,1.75),(.12,.992),(.021,.098),(.55,.95),(.022,6.),(1.,5.)))
    logged = (0,4)
    box = domain.copy()
    box[list(logged)] = np.log(box[list(logged)])

    def unpack(proposal):
        detail = np.array(proposal,copy=True)
        detail[list(logged)] = np.exp(detail[list(logged)])
        return tuple(detail)

    mesh = qmc.LatinHypercube(d=6,seed=args.seed).random(args.count)
    for point in qmc.scale(mesh,box[:,0],box[:,1]) if args.count else ():
        scout(unpack(point))
    rng = np.random.default_rng(args.seed)
    for i in range(args.starts):
        target = "flux_scale_from_endpoints" if i%3==2 else "P_loop"
        subset = [row for row in rows if i%3!=1 or row["R_loop"]>=1.04]
        if target=="flux_scale_from_endpoints":
            subset = [row for row in subset if row["both_antidiagonal_W_roots"]
                      and 2.<=row["ordered_delta_ratio"]<=4.]
        if not subset:
            continue
        anchor = np.array(max(subset,key=lambda row:row[target])["design"],copy=True)
        anchor[list(logged)] = np.log(anchor[list(logged)])
        widths = np.array([.85,.13,.024,.17,.9,1.])
        bounds = np.column_stack((np.maximum(box[:,0],anchor-widths),np.minimum(box[:,1],anchor+widths)))
        population = rng.uniform(bounds[:,0],bounds[:,1],(14,6))
        population[0] = anchor
        def objective(point):
            row = scout(unpack(point))
            if row is None or (i%3==1 and row["R_loop"]<1.04):
                return 2.
            if i%3==2 and not (row["both_antidiagonal_W_roots"] and 2.<=row["ordered_delta_ratio"]<=4.):
                return 2.
            return -row[target]

        differential_evolution(objective,bounds,init=population,
                               maxiter=args.generations,polish=False,seed=args.seed+i,tol=0,atol=0)
    emit({"stage":"antidiagonal-coverage","counts":counts,"loops":len(rows),
          "P_above_one":sum(row["P_bounds"][0]>1. for row in rows),
          "ordered_ratio_2_to_4":sum(2.<=row["ordered_delta_ratio"]<=4. for row in rows),
          "both_W_roots_in_anti_diagonal":sum(row["both_antidiagonal_W_roots"] for row in rows),
          "target_ratio_and_both_W_roots":sum(2.<=row["ordered_delta_ratio"]<=4.
                                             and row["both_antidiagonal_W_roots"] for row in rows),
          "positive_temporal_mean_flux":sum(row["flux_scale_from_endpoints"]>1e-6 for row in rows),
          "positive_chord_action":sum(row["chord_action_from_endpoints"]>1e-9 for row in rows)})
    target = [row for row in rows if row["both_antidiagonal_W_roots"] and 2.<=row["ordered_delta_ratio"]<=4.]
    selections = (("maximum P",rows,lambda row:row["P_loop"]),
                  ("target W roots maximum P",target,lambda row:row["P_loop"]),
                  ("separated R maximum P",[row for row in rows if row["R_loop"]>=1.04
                                             and 2.<=row["ordered_delta_ratio"]<=4.],lambda row:row["P_loop"]),
                  ("strongest relative upper flux",target,lambda row:row["flux_scale_from_endpoints"]),
                  ("near native corner",[row for row in rows if np.max(abs(row["ordered_start"]-[.05,.96]))<1e-8
                                        and 2.<=row["ordered_delta_ratio"]<=4.],
                   lambda row:min(row["phase_samples"].get("positive",0),args.samples)))
    finalists = {}
    for name,subset,key in selections:
        if subset:
            selected = max(subset,key=key)
            finalists.setdefault(tuple(selected["point"]),[]).append(name)
    for row in rows:
        if row["P_bounds"][0]>1.:
            finalists.setdefault(tuple(row["point"]),[]).append("candidate P>1")
    for point,labels in finalists.items():
        emit_antidiagonal_replay(point,labels,args.samples)


def emit_antidiagonal_replay(point, labels, samples):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(antidiagonal_check(point,settings,max(188,samples),True))
        except FAILURES as exc:
            rows.append({"status":"numerical error","error":str(exc),"method":settings.method})
    agreed = all(row["status"]=="verified positive loop" for row in rows) and _solver_agreement(
        *(row["return_event"] for row in rows))
    emit({"stage":"antidiagonal-replay","labels":labels,"agreed":agreed,"rows":rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--count",type=int,default=156)
    parser.add_argument("--generations",type=int,default=4)
    parser.add_argument("--starts",type=int,default=2)
    parser.add_argument("--point",nargs=6,type=float)
    parser.add_argument("--interior",action="store_true",
                        help="optimize only inward positive departures with visible scan displacement")
    parser.add_argument("--antidiagonal",action="store_true",
                        help="test earliest positive loops from the ordered anti-diagonal corner")
    parser.add_argument("--samples",type=int,default=76)
    parser.add_argument("--corner",nargs=6,type=float,metavar=("S","KAPPA","X0","X1_DEFICIT","SPEED","VELOCITY_RATIO"))
    args = parser.parse_args()
    if not (0<=args.count<=10000 and 0<=args.generations<=60 and 0<=args.starts<=12):
        parser.error("invalid search budget")
    if args.antidiagonal:
        if args.samples<32 or args.point is not None:
            parser.error("--antidiagonal requires at least 32 samples and uses --corner for explicit inputs")
        if args.corner is not None:
            s,kappa,x0,deficit,speed,tilt = args.corner
            if not (.001<=s*kappa<s<=1000 and 0.<deficit<x0<1.-deficit and min(speed,tilt)>0.):
                parser.error("invalid corner parameters")
        antidiagonal_search(args)
        return
    if args.corner is not None:
        parser.error("--corner requires --antidiagonal")
    if args.point is not None:
        for setting in SETTINGS:
            emit(check(args.point,setting,True))
        return
    counts, rows = Counter(), []
    @lru_cache(None)
    def scout(point):
        try:
            row = check(point,SETTINGS[0])
        except FAILURES as exc:
            row = {"status":"failed integration or shooting","error":str(exc)}
        counts[row["status"]] += 1
        if row["status"]!="fitted":
            return 2.
        if args.interior:
            endpoints = np.r_[row["u0"],row["scan2"]]
            if (min(np.minimum(endpoints,1.-endpoints))<.025
                    or np.max(abs(row["u0"]-row["scan2"]))<.05 or row["departure_sine"]<.005):
                counts["missed targeted interior thresholds"] += 1
                return 2.
        rows.append(row)
        return -row["delta0_over_required"]
    domain = np.asarray(BOUNDS)
    mesh = qmc.LatinHypercube(d=6,seed=args.seed).random(args.count)
    for i, p in enumerate(qmc.scale(mesh,domain[:,0],domain[:,1]) if len(mesh) else []):
        if i%3==0:
            p[5] = 0.
        elif i%3==1:
            p[5] *= .02
        scout(tuple(p))
    # Start from individual occupancy contrasts and keep a second search away
    # from the uniform limit. A sign-bracketed root of the score is sought.
    rng = np.random.default_rng(args.seed)
    for i in range(args.starts):
        if not rows:
            break
        threshold = (-1.65,-.45)[i%2]
        pool = [row for row in rows if row["point"][3]>=threshold]
        if not pool:
            continue
        anchor = np.asarray(max(pool,key=lambda row:row["delta0_over_required"])["point"])
        widths = np.array([.65, .65, 1.2, .55, .65, .3])
        bounds = np.column_stack((np.maximum(domain[:,0],anchor-widths),np.minimum(domain[:,1],anchor+widths)))
        bounds[3,0] = max(bounds[3,0],threshold)
        pop = rng.uniform(bounds[:,0],bounds[:,1],(16,6))
        pop[0] = anchor
        differential_evolution(lambda y:scout(tuple(y)),bounds,init=pop,
                               maxiter=args.generations,polish=False,seed=args.seed+i,tol=0,atol=0)
    emit({"stage":"coverage","counts":dict(counts),"eligible":len(rows),
          "score_above_one":sum(row["delta0_over_required"]>1 for row in rows),
          "positive_departures":sum(row["W_start"]>0 for row in rows)})
    finalists = {}
    for name,subset in (("all",rows),("positive departure",[r for r in rows if r["W_start"]>1e-10]),
                        ("contrast above .35",[r for r in rows if r["point"][3]>=-.45])):
        if subset:
            best = max(subset,key=lambda row:row["delta0_over_required"])
            finalists.setdefault(best["point"],[]).append(name)
    for point,labels in finalists.items():
        for setting in SETTINGS:
            emit({"selection":labels,**check(point,setting,True)})


if __name__=="__main__":
    main()
