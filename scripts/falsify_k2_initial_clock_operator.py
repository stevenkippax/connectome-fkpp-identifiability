"""Stress the T24 local initial-clock bound and its sufficient matrix conditions."""

import argparse
from collections import Counter
from dataclasses import replace
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar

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


def optimize(evaluate, seed, starts, steps, *, emit_summary=True):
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
            if emit_summary:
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


def terminal_decomposition(case, settings):
    """Cramer terms computed using original physical states and a reverse propagator."""
    check = diagnose(case,settings)
    oriented = AttackCase(**check["oriented_case"])
    r, a, x0 = oriented.rho1, np.asarray(oriented.alpha1), np.asarray(oriented.u0)
    M = check["M"]
    tolerance = {"method":settings.method, "rtol":settings.rtol, "atol":settings.atol}

    def field(_, x):
        return a*x*(1-x)-r*(L@x)

    original = solve_ivp(field,(0.,1.),x0,dense_output=True,**tolerance)
    if not original.success:
        raise NumericalError(original.message)
    x_end = original.y[:,-1]
    p_end = x_end*(1-x_end)
    if min(p_end) < 1e-9:
        raise NumericalError("terminal physical occupancy below decomposition floor")

    def reverse(t, state):
        x = original.sol(t)
        p = x*(1-x)
        w = -field(t,x)/p
        G = np.diag(a*(1-2*x))-r*L
        P = state[:4].reshape(2,2)
        U = P*p[None,:]/p_end[:,None]
        return np.r_[(-P@G).ravel(), -U.ravel(), (-U*(M-w)[None,:]).ravel()]

    terminal = solve_ivp(reverse,(1.,0.),np.r_[np.eye(2).ravel(),np.zeros(8)],
                         dense_output=True,**tolerance)
    if not terminal.success:
        raise NumericalError(terminal.message)
    _, K, weighted = terminal.y[:,-1].reshape(3,2,2)
    adj_K = np.array([[K[1,1],-K[0,1]],[-K[1,0],K[0,0]]])
    terms = adj_K@weighted
    det = np.linalg.det(K)
    expected = det*(M-check["H"])
    grid = np.linspace(0.,1.,101)
    path = original.sol(grid)
    w = r*(L@path)/(path*(1-path))-a[:,None]
    U = terminal.sol(grid)[:4].reshape(2,2,-1)*(path*(1-path))[None,:,:]/p_end[:,None,None]
    kernels = np.einsum("ij,jkn->ikn",adj_K,U)
    return {"case":oriented._asdict(),**tolerance,"status":check["status"],"w0":w[:,0],
            "w1":w[:,-1],"min_logit_decrease_speed":np.min(w,axis=1),
            "max_logit_decrease_speed":np.max(w,axis=1),"M":M,"H":check["H"],"K":K,"det_K":det,
            "terms_by_target_and_source":terms, "total_by_target":terms.sum(axis=1),
            "expected_total":expected, "sum_identity_defect":max(abs(terms.sum(axis=1)-expected)),
            "K_defect":max(abs(K-check["K"]).ravel()),
            "kernel_endpoints":kernels[:,:,[0,-1]],
            "sampled_kernel_sign_brackets":[[_sign_brackets(grid,k,1e-12) for k in target] for target in kernels],
            "initial_state":x0, "terminal_state":x_end,
            "B_row_sums":check["B_row_sums"], "H_relative_excess_by_target":check["H"]/M-1.,
            "variance_ratio_initial_p0_over_p1":x0[0]*(1-x0[0])/(x0[1]*(1-x0[1])),
            "variance_ratio_final_p1_over_p0":p_end[1]/p_end[0],
            "rho_J_f_swap_margins":r*np.array([
                (x0[0]-x0[1])**2/(x0[0]*(1-x0[0])),(x_end[0]-x_end[1])**2/p_end[1]]),
            "max_B_row_excess":check["max_B_row_excess"],"max_H_relative_excess":check["max_relative_H_excess"]}


def variance_swap_controls():
    designs = (
        (.01,(.999,.98)),
        (.15,(.999,.98)),
        (.5,(.999,.98)),
        (.05,(.999,.85)),
    )
    for index, (r, x) in enumerate(designs):
        z0 = logit(np.asarray(x))
        baseline = r*f(z0)
        # Set both initial logit speeds to the same value and shoot x_0(1)=1/2.
        low, high = max(1e-8,max(baseline)-50.),min(baseline)+50.
        for settings in SETTINGS:
            def endpoint(speed):
                return solve_flow(r,baseline-speed,z0,1.,settings).z[0]

            speed = brentq(endpoint,low,high,xtol=1e-12)
            case = AttackCase(f"T26-true-tied-variance-swap-{index}",r,r+.001,tuple(baseline-speed),x,1.)
            emit(terminal_decomposition(case,settings))


def inverse_growth_rows(case, settings=AUTO, *, physical=False, horizon=1.):
    """Evaluate t*K(t)^(-1)*1-1 without subtracting unit row sums."""
    r, a, x0 = case.rho1, np.asarray(case.alpha1), np.asarray(case.u0)
    if not (.001 <= r <= 1000. and np.max(abs(a)) <= 50. and np.all((x0 >= 1e-5)&(x0 <= 1.-1e-5))):
        raise ValueError("outside K2 rate or initial-state box")
    z0 = logit(x0)
    w0 = r*f(z0)-a
    movement = np.linalg.norm(w0*sigmoid_prime(z0))
    if min(movement,abs(x0[0]-x0[1])+abs(a[0]-a[1])) < 1e-8:
        raise ValueError("stationary or homogeneous initial state")
    scale = max(1e-12, r*np.max(sigmoid_prime(z0)*f(z0)**2))
    def rhs(t, y):
        state, K, d = y[:2], y[2:6].reshape(2,2), y[6:]
        if physical:
            p, jump = state*(1-state), state[0]-state[1]
            A = np.diag(a*(1.-2.*state))-r*L
            return np.r_[a*p-r*(L@state),(A@K+np.diag(p)).ravel(),A@d+t*r*jump**2/scale]
        diffusion, D = f_and_jacobian(state)
        A = -r*D
        loss = r*sigmoid_prime(state)*diffusion**2
        return np.r_[a-r*diffusion,(A@K+np.eye(2)).ravel(),A@d+t*loss/scale]

    stiffness = max(np.max(abs(a)),r*np.linalg.norm(f_and_jacobian(z0)[1],ord=np.inf))
    method = settings.method if settings.method!="auto" else ("Radau" if stiffness>250. or r>35. else "DOP853")
    initial = np.r_[x0 if physical else z0,np.zeros(6)]
    sol = solve_ivp(rhs,(0.,horizon),initial,method=method,rtol=settings.rtol,atol=settings.atol,
                    first_step=min(.001,.02/stiffness) if stiffness else None,dense_output=True)
    if not sol.success:
        raise NumericalError(sol.message)
    grid = np.unique(np.r_[np.geomspace(1e-5,horizon,51),np.linspace(.01,horizon,244 if horizon>1. else 122)])
    sample = sol.sol(grid).T
    K, d = sample[:,2:6].reshape(-1,2,2), sample[:,6:]*scale
    if physical:
        p = sample[:,:2]*(1.-sample[:,:2])
        if np.min(p) < 1e-10:
            raise NumericalError("terminal physical occupancy below inverse-growth replay floor")
        K = K/p[:,:,None]
        d = d/p
    nt = grid[:,None,None]
    cond = np.linalg.cond(K/nt)
    if np.max(cond)>1e8:
        raise NumericalError("ill-conditioned growth propagator")
    row_delta = np.linalg.solve(K/nt,(d/grid[:,None])[:,:,None])[:,:,0]
    direct = np.linalg.solve(K/nt,np.ones_like(d)[:,:,None])[:,:,0]-1.
    normalized = row_delta/grid[:,None]
    i, j = np.unravel_index(np.argmin(normalized),normalized.shape)
    k, l = np.unravel_index(np.argmin(row_delta),row_delta.shape)
    strong = np.flatnonzero(grid>=.05)
    ii, jj = np.unravel_index(np.argmin(row_delta[strong]),row_delta[strong].shape)
    strong_index = strong[ii]
    data = {"case":case._asdict(), "method":method, "physical":physical,
            "rtol":settings.rtol, "atol":settings.atol,"w0":w0,
            "status":"strict-common-sign" if min(w0)>0 or max(w0)<0 else "mixed",
            "contrast":abs(x0[0]-x0[1]),"motion":movement,"samples":len(grid),"horizon":horizon,
            "min_normalized":{"margin":normalized[i,j],"time":grid[i],"component":int(j),
                              "margins":row_delta[i],"condition":cond[i]},
            "min_raw":{"margin":row_delta[k,l],"time":grid[k],"component":int(l)},
            "min_after_point05":{"margin":row_delta[strong_index,jj],"time":grid[strong_index],
                                 "component":int(jj)},
            "direct_subtraction_difference":np.max(abs(row_delta-direct)),
            "endpoint_margins":row_delta[-1],
            "small_time_linear_coefficient":.5*r*sigmoid_prime(z0)*f(z0)**2}
    if row_delta[k,l] < -1e-9:
        def at(t):
            state = sol.sol(t)
            K = state[2:6].reshape(2,2)
            d = scale*state[6:]
            if physical:
                p = state[:2]*(1.-state[:2])
                K, d = K/p[:,None], d/p
            return K, d, logit(state[:2]) if physical else state[:2]

        def margin(t):
            K, d, _ = at(t)
            return np.linalg.solve(K,d)[l]

        def active_derivative(t):
            if t == 0.:
                h = w0
                derivative = -.5*r*f_and_jacobian(z0)[1]@w0
            else:
                K, _, z = at(t)
                w = r*f(z)-a
                h = np.linalg.solve(K/t,w)
                derivative = h/t-np.linalg.solve(K,h)
            if max(w0)<0:
                h, derivative = -h, -derivative
            active = int(np.argmax(h))
            return {"time":t,"h":h,"derivative":derivative,
                    "active":active,"active_value":derivative[active]}

        refined = minimize_scalar(margin,bounds=(grid[max(0,k-1)],grid[min(len(grid)-1,k+1)]),
                                  method="bounded",options={"xatol":1e-12})
        changes = _sign_brackets(grid,row_delta[:,l],1e-9)
        data["negative_component"] = {"component":int(l),"refined_time":refined.x,
            "refined_margin":refined.fun,"brackets":changes,
            "crossings":[brentq(margin,*bracket,xtol=2e-12) for bracket in changes]}
        data["active_derivative"] = active_derivative(refined.x)
        negative_samples = grid[np.min(row_delta,axis=1)<-1e-9]
        data["max_active_derivative_on_negative_samples"] = max(
            (active_derivative(t) for t in negative_samples),key=lambda e:e["active_value"])
        all_times = np.unique(np.r_[0.,grid,np.linspace(0.,horizon,401)])
        speed_rows = [active_derivative(t) for t in all_times]
        signed_speed_gap = np.array([row["h"][0]-row["h"][1] for row in speed_rows])
        switches = _sign_brackets(all_times,signed_speed_gap,1e-8)
        switch_points = [brentq(lambda t: np.diff(active_derivative(t)["h"])[0],*bracket,xtol=2e-12)
                         for bracket in switches]
        values = np.array([row["active_value"] for row in speed_rows])
        extrema = list(speed_rows)
        for n in np.flatnonzero((values[1:-1]>values[:-2])&(values[1:-1]>values[2:]))+1:
            peak = minimize_scalar(lambda t:-active_derivative(t)["active_value"],
                                   bounds=(all_times[n-1],all_times[n+1]),method="bounded")
            extrema.append(active_derivative(peak.x))
        switch_rows = [active_derivative(t) for t in switch_points]
        for entry in switch_rows:
            # At a tie the upper right derivative is the larger of the two one-sided component slopes.
            entry["active"] = int(np.argmax(entry["derivative"]))
            entry["active_value"] = entry["derivative"][entry["active"]]
        data["active_switches"] = switch_rows
        data["just_after_active_switches"] = [
            active_derivative(min(horizon,t+.0005)) for t in switch_points]
        data["endpoint_h"] = speed_rows[-1]["h"]
        data["max_active_derivative_over_horizon"] = max(extrema+switch_rows,
                                                          key=lambda e:e["active_value"])
        data["max_h_on_scan"] = max(np.max(e["h"]) for e in extrema)
    return data


def growth_row_controls(seed, count, ties, optimize_counts):
    yield from designs(seed,count,ties)
    for i, (r, a, x) in enumerate((
        (.15,(-5.276948689344106,-8.275209705462265),(.999,.98)),
        (.5,(-2.276105007846434,-12.27030839490696),(.999,.98)),
        (.05,(-5.02214181599426,-12.538030646000728),(.999,.85)),
        (.8,(-14.811897007666259,2.208452195403614),(.95,.995)),
        (.8,(-7.99407564136472,0.),(.95,.995)),
        (.1,(-2.,-.1),(.45,.55)),
        (.006030413166762984,(-4.060471322861901,-2.3548186081723244),(.9810611253754894,.9508192885972984)),
        (.003370080637723654,(-4.92500114290358,-3.4927159397037477),(.942881513284657,.9879999978312166)),
        (.0016552180509742233,(-6.569743212138803,.8922000508041845),(.4024476160234055,.4707528422990162)),
        (.022624242082250928,(-.8097419720441285,2.0853930426324405),(.5260522148142166,.9894993411194977)),
        (.01,(-6.7942660893743065,-6.994150157115517),(.999,.98)),
        (.12,(-14.,-3.),(.89,.21)),
        (.03,(-45.,.2),(.89,.91)),
        (1.1,(-10.99185400687649,0.),(.95,.995)),
        (.5,(-1.,-14.),(.99,.64)),
        (.35,(-33.,2.),(.92,.995)),
        (4.5,(-16.,9.),(.93,.89)),
        (.25,(-8.,18.),(.0002,.002)),
        (1.5,(-27.,8.),(.77,.86)),
        (2.5,(-35.,-4.),(.64,.94)),
        (.05,(6.,-24.),(.22,.72)),
        (.2,(-25.,-4.),(.9997,.91)),
        (.02,(-25.,-4.),(.9997,.91)),
        (.5,(-30.,.5),(.99,.25)),
    )):
        yield AttackCase(f"growth-row-named-{i}",r,r+.001,a,x,1.)
    if optimize_counts is not None:
        accepted = []

        def record_previous_design(case):
            try:
                row = diagnose(case)
            except FAILS:
                return None
            accepted.append(case)
            return row

        optimize(record_previous_design,seed,*optimize_counts,emit_summary=False)
        yield from accepted


def run_growth_rows(cases, limit, horizon=1.):
    rows, counts = [], Counter()
    for case in cases:
        counts["attempted"] += 1
        try:
            row = inverse_growth_rows(case,horizon=horizon)
        except FAILS as error:
            counts[str(error)] += 1
            continue
        for key in ("min_raw","min_after_point05"):
            counts[key+" < -1e-9"] += row[key]["margin"] < -1e-9
        counts[row["status"]] += 1
        rows.append(row)
    emit({"stage":"growth-row-summary","counts":dict(counts)})
    finalists = {}
    for label, subset in (
        ("all",rows),
        ("nonuniform",[row for row in rows if row["contrast"]>=.025 and row["motion"]>=.02]),
        ("declining",[row for row in rows if row["status"]=="strict-common-sign" and row["contrast"]>=.025
                      and row["motion"]>=.02]),
        ("mixed",[row for row in rows if row["status"]=="mixed" and row["contrast"]>=.025
                  and row["motion"]>=.02]),
    ):
        for metric in ("min_raw","min_normalized","min_after_point05"):
            for row in sorted(subset,key=lambda row: row[metric]["margin"])[:limit]:
                finalists.setdefault(row["case"]["name"],(row,[]))[1].append(label+"/"+metric)
    for row in (r for r in rows if r["min_raw"]["margin"]<-1e-9):
        finalists.setdefault(row["case"]["name"],(row,[]))[1].append("negative")
    for row, labels in finalists.values():
        case = AttackCase(**row["case"])
        replays = []
        for settings in SETTINGS:
            for physical in (False,True):
                try:
                    replays.append(inverse_growth_rows(case,settings,physical=physical,horizon=horizon))
                except FAILS as error:
                    replays.append({"method":settings.method,"physical":physical,"error":str(error)})
        emit({"stage":"growth-row-replay","objectives":labels,"scout":row,"replays":replays})


def restart_growth_bounds():
    for rho, rebound in ((.2,.711513899949),(.02,.889769271406)):
        a, x0 = np.array([-25.,-4.]), np.array([.9997,.91])
        base = solve_flow(rho,a,logit(x0),2.,AUTO,dense_output=True)
        w_delta = lambda t: np.diff(rho*base.f_at(t)-a)[0]
        grid = np.linspace(0.,2.,161)
        ties = [brentq(w_delta,*bracket,xtol=2e-12)
                for bracket in _sign_brackets(grid,[w_delta(t) for t in grid],1e-8)]
        origins = np.unique(np.clip(np.r_[np.linspace(0.,rebound,19),
                                         (np.r_[-.035,-.012,-.003,0.,.003,.012,.035][None,:]+
                                          np.array(ties+[rebound])[:,None]).ravel()],0.,rebound+.04))
        scanned = []
        counts = Counter()
        for start in origins:
            z = base.at(start)
            x = sigmoid(z)
            if np.min(np.minimum(x,1.-x))<1e-5:
                continue
            w = rho*f(z)-a
            if np.min(w)<=0:
                continue
            duration_floor = .001/rho
            end_times = np.unique(np.r_[start+np.geomspace(duration_floor,2.-start,26),
                                        np.linspace(start+duration_floor,2.,26), rebound+np.array([-.01,0.,.01])])
            end_times = end_times[(end_times>=start+duration_floor)&(end_times<=2.)]
            restarted = solve_flow(rho,a,z,2.-start,AUTO,sensitivities=True,dense_output=True)
            for end in end_times:
                dt = end-start
                w_end = rho*restarted.f_at(dt)-a
                K = restarted.sensitivity_at(dt)[:,1:]
                H = np.linalg.solve(K/dt,w_end)
                counts["scanned"] += 1
                counts["positive_excess"] += max(H)/max(w)>1.+1e-8
                scanned.append({"start":start,"end":end,"duration":dt,"max_relative_excess":max(H)/max(w)-1.,
                                "w_at_start":w,"H":H})

        emit({"stage":"restart-growth-summary","rho":rho,"speed_ties":ties,"origins_checked":len(origins),
              "counts":dict(counts)})
        finalists = {}
        for label, accept in (
            ("any",lambda q:True),
            ("duration-at-least-.1",lambda q:q["duration"]>=.1),
            ("straddles-old-rebound",lambda q:q["start"]<rebound<q["end"]),
            ("near-instantaneous-tie",lambda q:any(abs(q["start"]-t)<.0031 for t in ties)),
            ("exact-instantaneous-tie",lambda q:any(abs(q["start"]-t)<1e-9 for t in ties)),
        ):
            eligible = [row for row in scanned if accept(row)]
            if eligible:
                winner = max(eligible,key=lambda q:q["max_relative_excess"])
                finalists.setdefault((winner["start"],winner["end"]),(winner,[]))[1].append(label)
        for (start,end), (scout,labels) in finalists.items():
            dt = end-start
            for settings in SETTINGS:
                if start:
                    path = solve_flow(rho,a,logit(x0),start,settings)
                    start_z = path.z
                else:
                    start_z = logit(x0)
                r_new, a_new = rho*dt,a*dt
                w_new = r_new*f(start_z)-a_new
                normalized = solve_flow(r_new,a_new,start_z,1.,settings,sensitivities=True)
                H = r_new*branch_derivative(normalized)-a_new
                physical = _physical_operator(r_new,a_new,sigmoid(start_z),settings,np.linspace(0.,1.,20))
                emit({"stage":"restart-growth-replay","labels":labels,"method":settings.method,"rho":rho,
                      "scout":scout,"normalized_rho":r_new,"normalized_alpha":a_new,"start":sigmoid(start_z),
                      "end":sigmoid(normalized.z),"relative_H_margin":max(H)/max(w_new)-1.,
                      "physical_relative_H_margin":max(physical["B"]@w_new)/max(w_new)-1. if physical["reported"] else None,
                      "M":max(w_new),"H":H})


def frozen_barrier_diagnostic(case, settings, horizon=2., *, fixed_time=False):
    """Compare the frozen-M barrier with the native time-dependent h derivative."""
    r, a, x0 = case.rho1, np.asarray(case.alpha1), np.asarray(case.u0)
    z0 = logit(x0)
    w0 = r*f(z0)-a
    M = max(w0)
    parameters = {"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,"dense_output":True}

    def physical_rhs(_, y):
        x, K = y[:2], y[2:].reshape(2,2)
        p = x*(1.-x)
        J = np.diag(a*(1.-2.*x))-r*L
        return np.r_[a*p-r*(L@x),(J@K+np.diag(p)).ravel()]

    first = solve_ivp(physical_rhs,(0.,horizon),np.r_[x0,np.zeros(4)],**parameters)
    if not first.success:
        raise NumericalError(first.message)

    def physical_values(t):
        path = first.sol(t)
        x, K = path[:2], path[2:].reshape(2,2)
        p = x*(1.-x)
        if min(p)<1e-10:
            raise NumericalError("physical occupancy below barrier replay floor")
        w = r*(L@x)/p-a
        if min(w)<=0:
            raise NumericalError("frozen barrier requires two positive velocities")
        return p, w, K/p[:,None]

    def scalar_rhs(t, y):
        p, w, _ = physical_values(t)
        exchange = r*(p*w)[::-1]/(p*w)
        A = y[:2]
        return np.r_[1./w-exchange.sum()*A,exchange*A[::-1]]

    scalar = solve_ivp(scalar_rhs,(0.,horizon),np.zeros(4),**parameters)
    if not scalar.success:
        raise NumericalError(scalar.message)

    def score(t):
        _, w, K = physical_values(t)
        A, P = scalar.sol(t).reshape(2,2)
        K_normalized = K/w[:,None]
        columns_direct = np.r_[K_normalized[0,0]-K_normalized[1,0],K_normalized[1,1]-K_normalized[0,1]]
        offdiag_direct = K_normalized[[0,1],[1,0]]
        h = np.linalg.solve(K/t,w)
        h_prime = h/t-np.linalg.solve(K,h)
        cross = P/A[::-1]
        D = A+P[::-1]+P*A/A[::-1]
        D_prime = 1./w+cross*(1./w-(A/A[::-1])/w[::-1])
        gap_prime = D_prime-1./M
        native_gap_prime = 1./h-t*h_prime/h**2-1./M
        gamma = cross*(h[::-1]/(M*w[::-1])-1./w)-(1./w-1./M)
        return {"t":t,"w":w,"h":h,"h_over_M":h/M,"h_prime":h_prime,"Gamma":gamma,
                "A":A,"P":P,"D_prime":D_prime,"active":int(np.argmax(h)),
                "frozen_denominator_gap_prime":gap_prime,
                "native_denominator_gap_prime":native_gap_prime,
                "off_barrier_correction":cross*h[::-1]*(1./M-1./h)/w[::-1],
                "D_identity_defect":max(abs(D-t/h)),
                "h_prime_identity_defect":max(abs(h_prime-(h/t)*(1.-h*D_prime))),
                "max_column_defect":max(abs(np.r_[A-columns_direct,P-offdiag_direct]))}

    def check_time(t, logit_replay):
        w = r*logit_replay.f_at(t)-a
        K = logit_replay.sensitivity_at(t)[:,1:]
        h_native = np.linalg.solve(K/t,w)
        h_native_prime = h_native/t-np.linalg.solve(K,h_native)
        checked = score(t)
        checked["h_logit_difference"] = checked["h"]-h_native
        checked["h_prime_logit_difference"] = checked["h_prime"]-h_native_prime
        return {"stage":"frozen-barrier-example","case":case._asdict(),"rho":r,"method":settings.method,
                "rtol":settings.rtol,"atol":settings.atol,"M":M,**checked}

    logit_replay = solve_flow(r,a,z0,horizon,settings,sensitivities=True,dense_output=True)
    if fixed_time:
        yield check_time(horizon,logit_replay)
        return
    times = np.unique(np.r_[np.geomspace(.001,.07,31),np.linspace(.07,horizon,361)])
    scan = [score(t) for t in times]
    maxima = []
    for label, filt in (
        ("all",lambda row,i:True),
        ("active",lambda row,i:row["active"]==i),
        ("active-after-.05",lambda row,i:row["active"]==i and row["t"]>=.05),
        ("inactive",lambda row,i:row["active"]!=i),
        ("active-after-.2",lambda row,i:row["active"]==i and row["t"]>=.2),
        ("active-after-.5",lambda row,i:row["active"]==i and row["t"]>=.5),
        ("h_i>=.9999M",lambda row,i:row["h_over_M"][i]>=.9999),
        ("h_i>=.99M",lambda row,i:row["h_over_M"][i]>=.99),
        ("h_i>=.9M",lambda row,i:row["h_over_M"][i]>=.9),
        ("h_i>=.5M",lambda row,i:row["h_over_M"][i]>=.5),
        ("positive-h-prime",lambda row,i:row["h_prime"][i]>1e-8),
        ("positive-active-h-prime",lambda row,i:row["active"]==i and row["h_prime"][i]>1e-8),
    ):
        candidates = [(row,i) for row in scan for i in (0,1) if filt(row,i)]
        if not candidates:
            maxima.append({"sector":label,"samples":0})
            continue
        worst,i = max(candidates,key=lambda entry:entry[0]["Gamma"][entry[1]])
        maxima.append({"sector":label,"samples":len(candidates),
                       "positive_Gamma":sum(row["Gamma"][i]>1e-8 for row,i in candidates),
                       "component":i,"maximum":worst["Gamma"][i],"time":worst["t"],
                       "h_over_M":worst["h_over_M"][i],"h_prime":worst["h_prime"][i]})
    examples = [.01,.05,.3,.7,1.]
    if horizon==2.:
        examples.append(2.)
    if case.name == "horizon-rebound-.2":
        examples += [.6832915977,.7136363636]
    if case.name == "horizon-rebound-.02":
        examples += [.8408044871,.8902692714]
    for t in examples:
        yield check_time(t,logit_replay)
    yield {"stage":"frozen-barrier-summary","case":case._asdict(),"rho":r,"method":settings.method,
           "rtol":settings.rtol,"atol":settings.atol,"samples":len(scan),"sectors":maxima,
           "closest_after_point05":max(
               ({"time":row["t"],"ratio":max(row["h_over_M"]),"Gamma":row["Gamma"][row["active"]]}
                for row in scan if row["t"]>=.05),key=lambda e:e["ratio"]),
           **{name:max(row[name] for row in scan)
              for name in ("D_identity_defect","h_prime_identity_defect","max_column_defect")}}


def barrier_designs(seed, count):
    rng = np.random.default_rng(seed)
    labels = ("slow-upper", "slow-lower", "slow-interior", "variance-flip", "near-tie-wall", "near-tie-interior",
              "double-upper", "opposite-wall")
    for i in range(count):
        sector = i%len(labels)
        for _ in range(100):
            if sector in (0,3,4):
                x = np.array([1.-10**rng.uniform(-4.9,-1.4),rng.uniform(.52,.995)])
            elif sector==1:
                x = np.array([10**rng.uniform(-4.8,-1.1),rng.uniform(.13,.91)])
            elif sector==6:
                x = 1.-10**rng.uniform(-4.9,-2.1,2)
            elif sector==7:
                x = np.array([1.-10**rng.uniform(-2.2,-.9),10**rng.uniform(-2.2,-.9)])
            else:
                x = rng.uniform(.04,.96,2)
            if rng.random()<.5:
                x = x[::-1]
            r = 10**rng.uniform(-2.,np.log10(2.))
            fast = rng.uniform(.25,42.)
            if sector<=2 or (sector>=6 and i%16<8):
                slow = 10**rng.uniform(-5.,np.log10(2.))
            elif sector==3:
                slow = fast*rng.uniform(.08,1.)
            else:
                slow = fast*(1.-10**rng.uniform(-4.,-1.))
            w = np.array([fast,slow])
            if rng.random()<.5:
                w = w[::-1]
            a = r*f(logit(x))-w
            if np.max(abs(a))<=50.:
                yield AttackCase(f"barrier-{labels[sector]}-{i:03d}",r,r+.001,tuple(a),tuple(x),1.)
                break


def barrier_scout(case):
    r,a,z = case.rho1,np.array(case.alpha1),logit(case.u0)
    w0 = r*f(z)-a
    if min(w0)<=0:
        raise ValueError("nonpositive initial logit decline")
    M = max(w0)
    flow = solve_flow(r,a,z,1.,AUTO,sensitivities=True,dense_output=True)
    t = np.unique(np.r_[np.geomspace(.001,.1,37),np.linspace(.1,1.,95)])
    w = (r*flow.f_at(t)-a[:,None]).T
    K = np.moveaxis(flow.sensitivity_at(t)[:,1:,:],-1,0)
    positive_speeds = np.min(w,axis=1)>1e-10
    w = w[positive_speeds]
    K, t = K[positive_speeds],t[positive_speeds]
    Q = K/w[:,:,None]
    A = Q[:,[0,1],[0,1]]-Q[:,[1,0],[0,1]]
    P = Q[:,[0,1],[1,0]]
    resolved = np.min(A/np.max(Q,axis=1),axis=1)>1e-7
    if not np.any(resolved):
        raise NumericalError("unresolved scout column differences")
    A,P,w,K,t = A[resolved],P[resolved],w[resolved],K[resolved],t[resolved]
    h = np.linalg.solve(K/t[:,None,None],w[:,:,None])[:,:,0]
    Gamma = (P/A[:,::-1])*(h[:,::-1]/(M*w[:,::-1])-1./w)-(1./w-1./M)
    indices = np.argmax(h,axis=1)
    events = [{"time":t[j],"i":int(i),"Gamma":Gamma[j,i],"h_over_M":h[j,i]/M,
               "active_difference_over_M":(h[j,i]-h[j,1-i])/M,"other_speed_over_M":w[j,1-i]/M,
               "active_speed_over_M":w[j,i]/M,"h":h[j],"w":w[j]}
              for j,i in enumerate(indices)]
    take = lambda eligible: max(eligible,key=lambda row:row["Gamma"],default=None)
    initial_variance = sigmoid_prime(z)
    path_variance = sigmoid_prime(flow.at(t))
    initially_small = np.argmin(initial_variance)
    variance_flip = (min(initial_variance)<.2*max(initial_variance)
                     and np.any(path_variance[1-initially_small]<.2*path_variance[initially_small]))
    slow_other = [e for e in events if e["other_speed_over_M"]<=.01 and e["active_speed_over_M"]>=.1]
    return {"case":case._asdict(), "M":M, "initial_w":w0,"min_initial_w_over_M":min(w0)/M,
            "mixed_alpha":bool(min(a)<0<max(a)), "samples":len(t),"max":take(events),
            "oriented_variance_flip":bool(variance_flip),
            "near_contact":take(e for e in events if e["h_over_M"]>=.9),
            "interior_time":take(e for e in events if e["time"]>=.05),
            "slow_other":take(slow_other),
            "slow_other_interior":take(e for e in slow_other if e["time"]>=.05),
            "positive":sum(e["Gamma"]>1e-8 for e in events)}


def search_frozen_barrier(seed, count):
    counts = Counter()
    rows = []
    for case in barrier_designs(seed,count):
        counts["attempted"] += 1
        try:
            row = barrier_scout(case)
        except FAILS as error:
            counts[str(error)] += 1
            continue
        counts["accepted"] += 1
        counts["positive active Gamma histories"] += bool(row["positive"])
        counts["mixed alpha"] += row["mixed_alpha"]
        counts["oriented variance flip"] += row["oriented_variance_flip"]
        counts["initial min/max <= .01"] += row["min_initial_w_over_M"] <= .01
        counts["initial min/max >= .9"] += row["min_initial_w_over_M"] >= .9
        counts["histories with sampled slow other and fast active"] += row["slow_other"] is not None
        counts["histories with slow other and fast active after .05"] += row["slow_other_interior"] is not None
        counts["points"] += row["samples"]
        rows.append(row)
    emit({"stage":"barrier-scout-summary","seed":seed,"counts":dict(counts)})
    finalists = {}
    for key in ("max","near_contact","interior_time","slow_other","slow_other_interior"):
        for row in sorted((row for row in rows if row[key]), key=lambda row:row[key]["Gamma"],reverse=True)[:2]:
            event = row[key]
            finalists.setdefault((row["case"]["name"],event["time"]),(row,event,[]))[2].append(key)
    for row in rows:
        if row["positive"]:
            event = row["max"]
            finalists.setdefault((row["case"]["name"],event["time"]),(row,event,[]))[2].append("positive")
    for row,event,labels in finalists.values():
        emit({"stage":"barrier-scout-finalist","scout":row,"at":event,"objectives":labels})
        case = AttackCase(**row["case"])
        for settings in SETTINGS:
            try:
                for checked in frozen_barrier_diagnostic(case,settings,event["time"],fixed_time=True):
                    if checked.get("t")==event["time"]:
                        emit({"stage":"barrier-scout-verified","scout_time":event["time"],**{k:v for k,v in checked.items()
                              if k!="stage"}})
            except FAILS as error:
                emit({"stage":"barrier-scout-error","case":row["case"],"method":settings.method,"error":str(error)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="exact AttackCase JSON")
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--ties",type=int,default=16)
    parser.add_argument("--replay",type=int,default=2)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--two-phase-control",action="store_true")
    parser.add_argument("--terminal-decomposition",action="store_true")
    parser.add_argument("--variance-swap-controls",action="store_true")
    parser.add_argument("--growth-rows",action="store_true")
    parser.add_argument("--growth-restarts",action="store_true")
    parser.add_argument("--frozen-barrier",action="store_true")
    parser.add_argument("--search-frozen-barrier",action="store_true")
    parser.add_argument("--barrier-time",type=float,help="only replay this original time for --frozen-barrier --case")
    parser.add_argument("--growth-horizon",type=float,default=1.,choices=(1.,2.))
    parser.add_argument("--tie-control",action="store_true",
                        help="use r=.8 and alpha1[1]=0 with equal positive initial logit speeds")
    parser.add_argument("--optimize",action="store_true")
    parser.add_argument("--optimize-starts",type=int,default=2,help="starts for each objective and sector")
    parser.add_argument("--optimize-steps",type=int,default=10,help="steps per start")
    args=parser.parse_args()
    if args.variance_swap_controls:
        variance_swap_controls()
        return
    if args.terminal_decomposition:
        seed = AttackCase("T26-slow-node-speeds-up",.1,.101,(-2.,-.1),(.45,.55),1.)
        swapped = seed._replace(name=seed.name+"-swapped",alpha1=seed.alpha1[::-1],u0=seed.u0[::-1])
        cases = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else [
            seed, swapped, CONTROLS[-2]]
        for case in cases:
            for settings in SETTINGS:
                emit(terminal_decomposition(case,settings))
        return
    if args.two_phase_control:
        two_phase_control()
        return
    if not (0<=args.count<=3000 and 0<=args.ties<=100 and 1<=args.replay<=6
            and 1<=args.optimize_starts<=3 and 1<=args.optimize_steps<=100):
        parser.error("invalid bounded search size")
    if args.search_frozen_barrier:
        search_frozen_barrier(args.seed,args.count)
        return
    if args.frozen_barrier:
        cases = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else [
            AttackCase(f"horizon-rebound-{label}",rho,rho+.001,(-25.,-4.),(.9997,.91),1.)
            for label,rho in ((".2",.2),(".02",.02))]
        if args.barrier_time is not None and (not args.case or not 0.<args.barrier_time<=2.):
            parser.error("--barrier-time requires --case and a time in (0,2]")
        horizon = args.barrier_time if args.barrier_time is not None else (args.growth_horizon if args.case else 2.)
        for case in cases:
            for settings in SETTINGS:
                for row in frozen_barrier_diagnostic(case,settings,horizon,fixed_time=args.barrier_time is not None):
                    emit(row)
        return
    if args.growth_restarts:
        restart_growth_bounds()
        return
    if args.growth_rows:
        selected = ([AttackCase(**json.loads(raw)) for raw in args.case] if args.case
                    else growth_row_controls(args.seed,args.count,args.ties,
                        (args.optimize_starts,args.optimize_steps) if args.optimize else None))
        run_growth_rows(selected,args.replay,args.growth_horizon)
        return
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
