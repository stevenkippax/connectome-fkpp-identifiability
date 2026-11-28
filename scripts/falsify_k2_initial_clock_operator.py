"""Stress the T24 local initial-clock bound and its sufficient matrix conditions."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, f, f_and_jacobian, initial_velocity,
    logit, shoot_alpha, sigmoid, sigmoid_prime, solve_flow,
)
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_secant_operator import tie_case
from falsify_k2_two_rho import emit


AUTO = SolverSettings(1e-12, 1e-14, "auto")
L = np.array([[1., -1.], [-1., 1.]])
FAILS = (ValueError, ArithmeticError, np.linalg.LinAlgError, NumericalError)
CONTROLS = (
    AttackCase("switch-3391", .004120355245370179, .005120355245370179,
               (-2.531593436850118,-2.531671434867502), (.001722457336831833,.0017062591794915938), 1.),
    AttackCase("upper-transport", .012, .013, (-1.95,1.95), (.86,.99684), 1.),
    AttackCase("lower-transport", .3, .375, (-1.08,1.55), (.006,.000027), 1.),
    AttackCase("inverse-shortcut", .3, .301, (-12.,-.4), (.5,.6), 1.),
    AttackCase("stable-wall", .005, 5., (-.01404005616022464,-.0019600078400313597),
               (.5025075167700475,.5014924737954981), 1.),
)


def _inverse_terms(P, force):
    """Numerator terms of a 2x2 inverse, with the positive determinant omitted."""
    return P[[1, 0], [1, 0]]*force, P[[0, 1], [1, 0]]*force[::-1]


def _inverse_summary(P, force, times):
    pos, neg = _inverse_terms(P, force)
    raw = pos-neg
    scaled = raw/np.maximum(np.abs(pos)+np.abs(neg), 1e-300)
    resolved = (np.abs(pos)+np.abs(neg) > 1e-10) & np.isfinite(scaled)
    i, j = np.unravel_index(np.argmin(np.where(resolved, scaled, np.inf)), scaled.shape)
    return {"min_sampled_scaled_numerator":scaled[i,j], "min_sampled_raw_numerator":raw[i,j],
            "component":int(i), "time":times[j], "both_raw_numerators_at_minimum":raw[:,j],
            "sign_brackets":[_sign_brackets(times, entry, 2e-10) for entry in raw]}


def _physical_operator(r, a, x0, settings, times):
    def rhs(_, state):
        x, P, K, integral = state[:2], state[2:6].reshape(2,2), state[6:10].reshape(2,2), state[10:14].reshape(2,2)
        p = x*(1-x)
        J = np.diag(a*(1-2*x))-r*L
        # Each column is det(P) times the integrated inverse forcing.
        adj = np.array([[P[1,1], -P[0,1]], [-P[1,0], P[0,0]]])
        trace = np.trace(J)
        return np.r_[a*p-r*(L@x), (J@P).ravel(), (J@K+np.diag(p)).ravel(),
                     (trace*integral+adj@np.column_stack((p,np.ones(2)))).ravel(), trace]

    sol = solve_ivp(rhs, (0.,1.), np.r_[x0,np.eye(2).ravel(),np.zeros(9)], method=settings.method,
                    rtol=settings.rtol, atol=settings.atol, dense_output=True)
    if not sol.success:
        raise NumericalError(sol.message)
    end = sol.y[:,-1]
    sample = sol.sol(times)
    P_grid = sample[2:6].reshape(2,2,-1)
    p_grid = sample[:2]*(1-sample[:2])
    integrals, logdet = end[10:14].reshape(2,2), end[14]
    data = {"inverse_logit":_inverse_summary(P_grid,p_grid,times),
            "inverse_unit_physical":_inverse_summary(P_grid,np.ones_like(p_grid),times),
            "determinant_scaled_inverse_integrals":integrals,
            "log_physical_propagator_determinant":logdet,
            "inverse_logit_integral":integrals[:,0]/(np.exp(logdet)*x0*(1-x0)) if logdet > -25. else None,
            "inverse_integral_column_order":["unit logit forcing","unit physical forcing"]}
    p = end[:2]*(1-end[:2])
    if np.min(p)<1e-9:
        return {**data, "reported":False,"reason":"terminal physical derivatives are below the chosen occupancy floor"}
    P, K = end[2:6].reshape(2,2),end[6:10].reshape(2,2)
    if np.linalg.cond(K)>1e9:
        return {**data, "reported":False,"reason":"physical growth sensitivity is ill-conditioned"}
    B = np.linalg.solve(K, P*(x0*(1-x0))[None,:])
    return {**data, "reported":True,"B":B,"final_state":end[:2],"condition_K_physical":np.linalg.cond(K)}


def diagnose(case, settings=AUTO, *, physical=False):
    r = case.rho1
    a,x0 = np.array(case.alpha1),np.array(case.u0)
    if not (.001<=r<=1000 and np.max(abs(a))<=50 and np.all((x0>=1e-5)&(x0<=1.-1e-5))):
        raise ValueError("outside K2 rate or initial-state box")
    z0=logit(x0)
    w=r*f(z0)-a
    if min(np.linalg.norm(w*sigmoid_prime(z0)),abs(x0[0]-x0[1])+abs(a[0]-a[1]))<1e-8:
        raise ValueError("stationary or homogeneous initial state")
    reflected=bool(max(w)<-1e-9)
    if reflected:
        a,x0,z0,w=-a,1-x0,-z0,-w
    status="declining" if min(w)>1e-9 else "mixed" if min(w)<-1e-9 and max(w)>1e-9 else "boundary"
    maximum=max(w)
    if maximum<1e-9:
        raise ValueError("unresolved maximum signed initial speed")
    local_scale=max(np.max(abs(w)),r*np.linalg.norm(f_and_jacobian(z0)[1],ord=np.inf))
    if local_scale>100.:
        settings=replace(settings,first_step=.01/local_scale)
    flow=solve_flow(r,a,z0,1.,settings,sensitivities=True,dense_output=True)
    h=branch_derivative(flow)
    H=r*h-a
    K=flow.sensitivity[:,1:]
    condition=float(np.linalg.cond(K))
    if condition>1e8:
        raise NumericalError("ill-conditioned scan-2 growth sensitivity")

    def matrix_rhs(t,y):
        A=-r*f_and_jacobian(flow.at(t))[1]
        P,K,R=y.reshape(3,2,2)
        return np.r_[(A@P).ravel(),(A@K+np.eye(2)).ravel(),(np.trace(A)*R+P).ravel()]

    method=settings.method if settings.method!="auto" else ("Radau" if local_scale>250. or r>35. else "DOP853")
    propagator=solve_ivp(matrix_rhs,(0.,1.),np.r_[np.eye(2).ravel(),np.zeros(8)],method=method,
                         rtol=settings.rtol,atol=settings.atol,first_step=settings.first_step,dense_output=True)
    if not propagator.success:
        raise NumericalError(propagator.message)
    P,K_ind,R=propagator.y[:,-1].reshape(3,2,2)
    B=np.linalg.solve(K,P)
    B_alt=np.linalg.solve(K_ind,P)
    discrepancy=max(np.max(abs(H-B@w))/(1+np.max(abs(w))),np.max(abs(B-B_alt)))
    if discrepancy>2e-7:
        raise NumericalError("independent K or constrained H disagrees")
    signed=flow.at(np.array([0.,1.]))
    grid=np.unique(np.r_[0.,np.geomspace(1e-6,1.,32),np.linspace(0.,1.,55)])
    P_grid=propagator.sol(grid)[:4].reshape(2,2,-1)
    velocities=a[:,None]-r*flow.f_at(grid)
    gap=np.abs(velocities[0])-np.abs(velocities[1])
    w_rows=B.sum(axis=1)
    oriented=case._replace(alpha1=tuple(a),u0=tuple(x0))
    row={"case":case._asdict(),"oriented_case":oriented._asdict(),"reflected":reflected,"status":status,
         "method":settings.method,"actual_method":flow.method,"operator_method":method,
         "rtol":settings.rtol,"atol":settings.atol,"w0":w,"M":maximum,"H":H,"h":h,"P":P,"K":K,
         "B":B,"B_row_sums":w_rows,"B_min":np.min(B),"max_B_row_excess":max(w_rows)-1.,
         "K_condition":condition,"K_independent_defect":np.max(abs(K-K_ind)),
         "H_identity_defect":H-B@w,"max_relative_H_excess":max(H)/maximum-1.,
         "scaled_H_absolute_margin":max(H)-maximum,"max_operator_crosscheck_defect":discrepancy,
         "B_via_adjugate_integral":R/np.linalg.det(K),"adjugate_integral_defect":np.max(abs(B-R/np.linalg.det(K))),
         "inverse_logit":_inverse_summary(P_grid,np.ones_like(velocities),grid),
         "inverse_unit_physical":_inverse_summary(
             P_grid,1./sigmoid_prime(flow.at(grid)),grid),
         "inverse_logit_integral_via_B":np.linalg.solve(B,np.ones(2)) if np.linalg.cond(B)<1e8 else None,
         "initial_state_contrast":abs(x0[0]-x0[1]),"growth_contrast":abs(a[0]-a[1]),
         "start_speed":np.linalg.norm(initial_velocity(r,a,z0)),"scan2":sigmoid(signed[:,1]),
         "sum_occupancy_endpoints":sigmoid(signed).sum(axis=0),
         "midpoint_crossing_brackets":_sign_brackets(grid,np.sum(flow.at(grid),axis=0),1e-10),
         "scan_signed_rank_transition":bool(np.diff(signed,axis=0)[0,0]*np.diff(signed,axis=0)[0,1]<0),
         "initial_occupancy_wall_margin":min(min(x0),min(1-x0)),
         "maximum_abs_initial_logit_speed":max(abs(w)),
         "velocity_switch_brackets":_sign_brackets(grid,gap,max(1e-11,1e-10*np.max(np.abs(velocities))))}
    if physical:
        row["physical_operator"]=_physical_operator(r,a,x0,replace(settings,first_step=None),grid)
        if row["physical_operator"]["reported"]:
            row["physical_operator"]["B_defect"]=np.max(abs(row["physical_operator"]["B"]-B))
    return row


def lift(case,settings):
    r=case.rho1
    a,z=np.array(case.alpha1),logit(case.u0)
    first=solve_flow(r,a,z,1.,settings,sensitivities=True)
    h=branch_derivative(first)
    out=[]
    for relative in (.03,.01,.003,.001,.0001):
        s=r*(1+relative)
        if s>1000:
            continue
        shot=shoot_alpha(s,z,first.z,a+(s-r)*h,settings)
        f0=f(z)
        wu,wv=r*f0-a,s*f0-shot.alpha
        delta=(r/s)*shot.alpha-a
        required=(1-r/s)*max(wv)
        independent=solve_flow(s,shot.alpha,z,1.,settings)
        out.append({"s":s,"relative_gap":relative,"alpha2":shot.alpha,"delta":delta,
                    "delta0_over_required":max(delta)/required if required>0 else None,
                    "finite_excess":max(delta)-required,"both_declining":bool(min(*wu,*wv)>1e-9),
                    "positive_delta":bool(min(delta)>1e-10),
                    "scan2_mismatch":max(abs(first.z-independent.z))})
    return out


def designs(seed,count,ties):
    rng=np.random.default_rng(seed)
    yield from CONTROLS
    for i, (r,a,x) in enumerate((
        (.012,(-12.,-4.),(.45,.97)),(.05,(-12.,-4.),(.45,.97)),(.2,(-12.,-4.),(.45,.97)),
        (.012,(-8.,-5.),(.28,.98)),(.05,(-12.,-5.),(.3,.98)),(.14,(-16.,-4.),(.28,.98)),
        (.035,(-10.,-4.),(.68,.96)),(.2,(-14.,-5.),(.68,.96)),(.12,(-18.,-3.),(.33,.94)),
        (.4,(-17.,-4.),(.65,.95)),(.08,(-15.,-6.),(.52,.99)),(.4,(-15.,-6.),(.52,.99)),
    )):
        yield AttackCase(f"T24-midplane-transport-{i:02d}",r,r+.001,a,x,1.)
    for i, (r,x) in enumerate(((.02,(.65,.97)),(.09,(.32,.98)),(.24,(.65,.97)))):
        a=r*f(logit(x))-np.array([12.,.025])
        yield AttackCase(f"T24-compensated-transport-{i}",r,r+.001,tuple(a),x,1.)
    for i, r in enumerate((30.,100.,500.,1000.)):
        z=1.+np.array([2./r,-2./r])
        a=r*f(z)-np.array([.4,1.3])
        yield AttackCase(f"T24-high-diffusion-{i}",r,min(1000.,r+.001),tuple(a),tuple(sigmoid(z)),1.)
    for i in range(ties):
        try:
            result=tie_case(rng,i)
            if result is not None:
                yield result[0]
        except FAILS:
            continue
    for i in range(count):
        sector=i%6
        if sector in (0,1,2):
            z=rng.uniform(-9.5,9.5,2) if sector else rng.uniform(-4.,4.,2)
            r=10**rng.uniform(-3.,.9) if sector<2 else 10**rng.uniform(-1.,1.65)
            speeds=10**rng.uniform(-1.45,1.35,2)
            if sector==1:
                speeds[1]*=-1
            alpha=r*f(z)-speeds
        else:
            center=rng.uniform(-9.,8.) if sector==3 else rng.uniform(-4.,4.)
            spread=rng.uniform(-3.3,3.3)
            z=np.clip(center+np.array([-spread,spread]),-11.49,11.49)
            r=10**rng.uniform(-3.,1.55)
            mean,contrast=rng.uniform(-32.,32.),rng.uniform(-18.,18.)
            alpha=np.array([mean+contrast,mean-contrast])
        yield AttackCase(f"T24-design-{i:04d}",r,r+max(.001,.01*r),tuple(alpha),tuple(sigmoid(z)),1.)


OPTIMIZATION_METRICS = (("row", "max_B_row_excess"), ("H", "max_relative_H_excess"))


def optimization_sector(row):
    if row["initial_occupancy_wall_margin"] < .01:
        return "wall"
    if row["initial_state_contrast"] < .025:
        return "low-contrast"
    if row["start_speed"] < .02:
        return "low-motion"
    return row["status"]


def optimize(evaluate, seed, starts, steps):
    rng = np.random.default_rng(seed)
    initial = (
        ("declining", .08, (-3., -2.), (.22, .74)),
        ("declining", .6, (-12., -1.), (.45, .93)),
        ("declining", .005, (-2., -1.8), (.12, .71)),
        ("mixed", .15, (-2., 3.), (.28, .76)),
        ("mixed", .012, (-6., .4), (.12, .65)),
        ("mixed", .002, (-4., 6.), (.44, .70)),
        ("open", .01, (-2., -2.), (.021, .025)),
        ("open", .02, (-4., 2.9), (.44, .997)),
        ("open", 6.3, (-8., -2.), (.28, .62)),
    )
    logit_edge = logit(np.array([1.-1e-5]))[0]
    lower = np.array([np.log(.001), -50.,-50.,-logit_edge,-logit_edge])
    upper = np.array([np.log(1000.), 50.,50.,logit_edge,logit_edge])
    for label, metric in OPTIMIZATION_METRICS:
        for i, (sector, r, a, x) in enumerate(initial):
            if i % 3 >= starts:
                continue
            anchor = np.r_[np.log(r),a,logit(np.array(x))]
            best, current = None, anchor.copy()
            counts = Counter()
            for j in range(steps+1):
                if j:
                    scale = 1.6*(.1**((j-1)/max(1, steps-1)))
                    delta = rng.normal(size=5)*np.array([.7,1.7,1.7,.8,.8])*scale
                    if j%4==0:
                        delta *= np.eye(5)[rng.integers(5)]
                    base = .85*current+.15*anchor if j%7==0 else current
                    proposal = np.clip(base+delta,lower,upper)
                else:
                    proposal = anchor
                rr = float(np.clip(np.exp(proposal[0]), .001, 1000.))
                xx = np.clip(sigmoid(proposal[3:]), 1e-5, 1.-1e-5)
                case = AttackCase(f"T24-opt-{label}-{sector}-{i}-{j:02d}",rr,min(1000.,rr+.001),
                                  tuple(proposal[1:3]),tuple(xx),1.)
                counts["attempted"] += 1
                row = evaluate(case)
                if row is None:
                    continue
                category = optimization_sector(row)
                counts[category] += 1
                if sector != "open" and sector != category:
                    continue
                counts["eligible"] += 1
                if best is None or row[metric] > best[metric]:
                    current, best = proposal, row
                    counts["improvements"] += 1
            emit({"stage":"optimization-start", "objective":label, "sector":sector, "start":i,
                  "counts":dict(counts), "best":None if best is None else {
                      "case":best["case"], "status":best["status"], "qualification":optimization_sector(best),
                      "margin":best[metric], "contrast":best["initial_state_contrast"],
                      "start_speed":best["start_speed"], "wall":best["initial_occupancy_wall_margin"]}})


def two_phase_control():
    r = .8
    first, second = np.array([.95,.995]), np.array([.04,.74])
    endpoints = logit(first), logit(second)
    total = np.eye(4)
    for z, duration in zip(endpoints,(.79,.21)):
        A = -r*f_and_jacobian(z)[1]
        augmented = np.block([[A,np.eye(2)],[np.zeros((2,4))]])
        total = expm(duration*augmented)@total
    B = np.linalg.solve(total[:2,2:],total[:2,:2])
    emit({"stage":"frozen-jacobian-control", "rho":r, "state_A":first, "state_B":second,
          "switch_time":.79, "B":B, "B_row_sums":B.sum(axis=1),
          "interpretation":"two prescribed constant states"})
    width = .025
    offset = sigmoid(-.79/width)
    scale = sigmoid(.21/width)-offset

    def prescribed(t):
        fraction = sigmoid((t-.79)/width)
        state = first+(second-first)*(fraction-offset)/scale
        derivative = (second-first)*fraction*(1-fraction)/(scale*width)
        return state, derivative

    def linear_rhs(t,y):
        state, _ = prescribed(t)
        A = -r*f_and_jacobian(logit(state))[1]
        P,K = y.reshape(2,2,2)
        return np.r_[(A@P).ravel(),(A@K+np.eye(2)).ravel()]

    sampled_growth = []
    for t in np.linspace(0.,1.,2001):
        x, dx = prescribed(t)
        sampled_growth.append((dx+r*(x-x[::-1]))/(x*(1-x)))
    for settings in SETTINGS:
        smooth = solve_ivp(linear_rhs,(0.,1.),np.r_[np.eye(2).ravel(),np.zeros(4)],
                           method=settings.method,rtol=settings.rtol,atol=settings.atol)
        if not smooth.success:
            raise NumericalError(smooth.message)
        P,K = smooth.y[:,-1].reshape(2,2,2)
        B_smooth = np.linalg.solve(K,P)
        emit({"stage":"smooth-time-varying-growth-control","method":settings.method,
              "rtol":settings.rtol,"atol":settings.atol,"width":width,"B":B_smooth,
              "B_row_sums":B_smooth.sum(axis=1),"growth_sample_min":np.min(sampled_growth,axis=0),
              "growth_sample_max":np.max(sampled_growth,axis=0)})
        fit = shoot_alpha(r,*endpoints,np.array([-14.81189701,2.2084522]),settings)
        case = AttackCase("actual-midplane-transit",r,.801,tuple(fit.alpha),tuple(first),1.)
        row = diagnose(case,settings,physical=True)
        emit({"stage":"actual-transit-control","target":second,
              "physical_endpoint_mismatch":max(abs(row["scan2"]-second)), "replay":row})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="exact AttackCase JSON")
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--ties",type=int,default=16)
    parser.add_argument("--replay",type=int,default=2)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--two-phase-control",action="store_true")
    parser.add_argument("--tie-control",action="store_true",
                        help="use r=.8 and alpha1[1]=0 with equal positive initial logit speeds")
    parser.add_argument("--optimize",action="store_true")
    parser.add_argument("--optimize-starts",type=int,default=2,help="starts for each objective and sector")
    parser.add_argument("--optimize-steps",type=int,default=10,help="steps per start")
    args=parser.parse_args()
    if args.two_phase_control:
        two_phase_control()
        return
    if not (0<=args.count<=3000 and 0<=args.ties<=100 and 1<=args.replay<=6
            and 1<=args.optimize_starts<=3 and 1<=args.optimize_steps<=100):
        parser.error("invalid bounded search size")
    cases=([AttackCase(**json.loads(raw)) for raw in args.case] if args.case else designs(args.seed,args.count,args.ties))
    if args.tie_control:
        r, x = .8, (.95,.995)
        a = r*f(logit(np.array(x)))
        cases = [AttackCase("exact-high-wall-speed-tie",r,.801,tuple(a-a[1]),x,1.)]
    counts, records=Counter(), []
    def evaluate(case):
        counts["attempted"]+=1
        try:
            row=diagnose(case)
        except FAILS as error:
            counts[str(error)]+=1
            return None
        counts[row["status"]]+=1
        counts[row["status"]+" H violation"]+=row["max_relative_H_excess"]>1e-8
        counts["B negative"]+=row["B_min"]<-1e-8
        counts["B row excess"]+=row["max_B_row_excess"]>1e-8
        counts["speed switch"]+=bool(row["velocity_switch_brackets"])
        counts["midplane crossing"]+=bool(row["midpoint_crossing_brackets"])
        counts["negative sampled inverse logit"]+=row["inverse_logit"]["min_sampled_raw_numerator"] < -2e-10
        counts["negative sampled inverse unit physical"]+=row["inverse_unit_physical"]["min_sampled_raw_numerator"] < -2e-10
        integral = row["inverse_logit_integral_via_B"]
        counts["resolved inverse logit integral"]+=integral is not None
        counts["negative inverse logit integral"]+=integral is not None and min(integral) < -1e-8
        records.append(row)
        return row

    for case in cases:
        evaluate(case)
    if args.optimize:
        optimize(evaluate,args.seed,args.optimize_starts,args.optimize_steps)
    emit({"stage":"summary","counts":dict(counts)})
    objectives=(("declining-H",lambda e:e["status"]=="declining",lambda e:-e["max_relative_H_excess"]),
                ("mixed-H",lambda e:e["status"]=="mixed",lambda e:-e["max_relative_H_excess"]),
                ("minimum-B",lambda e:True,lambda e:e["B_min"]),
                ("B-row-excess",lambda e:True,lambda e:-e["max_B_row_excess"]),
                ("switched-declining-H",lambda e:e["status"]=="declining" and e["velocity_switch_brackets"],
                 lambda e:-e["max_relative_H_excess"]),
                ("midplane-B-row-excess",lambda e:bool(e["midpoint_crossing_brackets"]),
                 lambda e:-e["max_B_row_excess"]),
                ("midplane-declining-H",lambda e:e["status"]=="declining" and e["midpoint_crossing_brackets"],
                 lambda e:-e["max_relative_H_excess"]))
    if args.optimize:
        objectives += tuple(
            (f"optimized-{sector}-{label}",
             lambda e, sector=sector: e["case"]["name"].startswith("T24-opt-") and optimization_sector(e)==sector,
             lambda e, metric=metric: -e[metric])
            for sector in ("declining", "mixed", "wall", "low-contrast", "low-motion")
            for label, metric in OPTIMIZATION_METRICS
        )
    finalists={}
    for label,select,score in objectives:
        for row in sorted(filter(select,records),key=score)[:args.replay]:
            finalists.setdefault(row["case"]["name"],(row,[]))[1].append(label)
    if args.case:
        for row in records:
            finalists.setdefault(row["case"]["name"],(row,[]))[1].append("direct")
    for scout,labels in finalists.values():
        case=AttackCase(**scout["case"])
        reports=[]
        for settings in SETTINGS:
            try:
                checked=diagnose(case,settings,physical=True)
                physical_case=AttackCase(**checked["oriented_case"])
                if (checked["status"]=="declining" and checked["max_relative_H_excess"]>1e-8
                        and min(checked["H"])>1e-8):
                    checked["finite_lifts"]=lift(physical_case,settings)
                reports.append(checked)
            except FAILS as error:
                reports.append({"method":settings.method,"error":str(error)})
        emit({"stage":"dual-replay","objectives":labels,"scout":scout,"replays":reports})


if __name__=="__main__":
    main()
