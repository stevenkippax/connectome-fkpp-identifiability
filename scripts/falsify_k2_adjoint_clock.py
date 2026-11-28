"""Test the T27 initial-clock adjoint on admissible autonomous wall transits."""

import argparse
from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (NumericalError, branch_derivative, f, f_and_jacobian, logit, sigmoid,
                             sigmoid_difference, sigmoid_prime, solve_flow)
from falsify_k2_initial_clock_operator import AUTO, FAILS, SETTINGS, diagnose
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_phase_clock import _solve
from falsify_k2_two_rho import emit


BOX_LOGIT = float(logit(1.-1e-5))
ROOT_SIGN_FLOOR = 2e-9


def tied_case(point, name):
    L,difference,r,fraction,skew = map(float,point)
    if not (1.<=difference<=6. and 0.<L<=BOX_LOGIT-difference+1e-13
            and .001<=r<=1000 and .45<=fraction<=.9 and abs(skew)<=.25):
        raise ValueError("shape outside the requested high-wall and speed box")
    x = np.minimum(sigmoid(np.array([L,L+difference])),1.-1e-5)
    target = L/fraction*np.exp(np.array([max(0.,skew),max(0.,-skew)])-abs(skew))
    a = r*f(logit(x))-target
    time_scale = min(1.,49.95/np.max(abs(a))) if np.any(a) else 1.
    r *= time_scale
    a *= time_scale
    if r<.001:
        raise ValueError("wall transit time scaling left the diffusion box")
    return AttackCase(name,r,min(1000.,r+.001),tuple(a),tuple(x),1.),time_scale


def _coefficients(K):
    return np.array([[K[1,1],-K[0,1]],[-K[1,0],K[0,0]]])


def _enclosure_root(row, offdiag, other, times):
    def signed(t):
        entries = row(t)
        top,bottom = entries[offdiag,0],entries[offdiag,1]
        scale = abs(top)+abs(bottom)
        return float((top+bottom)/scale) if scale>0. else 0.

    def raw(t):
        return float(np.sum(row(t)[offdiag]))

    values = np.array([signed(t) for t in times])
    candidates = [(lo,hi) for lo,hi in _sign_brackets(times,values,ROOT_SIGN_FLOOR)
                  if signed(lo)>0.>signed(hi)]
    if len(candidates)!=1:
        raise NumericalError(f"adjoint row {other} zero is unresolved")
    lo,hi = candidates[0]
    root = brentq(raw,lo,hi,xtol=5e-14)
    return root,{"time_bracket":[lo,hi],"normalized_sign_bracket":[signed(lo),signed(hi)],
                 "adjoint_sign_bracket":[raw(lo),raw(hi)],"off_diagonal_residual":raw(root)}


def measure(case, settings=AUTO, *, force_adjoint=False, independent=False):
    r,a,x = case.rho1,np.asarray(case.alpha1),np.asarray(case.u0)
    if not (.001<=r<=1000 and max(abs(a))<=50. and min(np.r_[x,1.-x])>=1e-5-3e-16):
        raise ValueError("outside K2 parameter box")
    z0 = logit(x)
    f0,j0 = f_and_jacobian(z0)
    w0 = r*f0-a
    M = float(max(w0))
    if min(w0)<=1e-9 or np.linalg.norm(sigmoid_prime(z0)*w0)<1e-8:
        raise ValueError("not a strict nonstationary decline")
    local_scale = max(M,r*np.linalg.norm(j0,ord=np.inf))
    inner = replace(settings,first_step=.01/local_scale) if local_scale>100. else settings
    flow = solve_flow(r,a,z0,1.,inner,sensitivities=True,dense_output=True)
    duration = np.unique(np.r_[0.,np.geomspace(1e-7,1.,27),np.linspace(0.,1.,67)])
    orbit = flow.at(duration)
    w = r*flow.f_at(duration)-a[:,None]
    p = sigmoid_prime(orbit)
    variances = p[0]-p[1]
    condition = float(np.linalg.cond(flow.sensitivity[:,1:]))
    if condition>1e8:
        raise NumericalError("forward variational growth matrix is ill-conditioned")
    h = branch_derivative(flow)
    H = r*h-a
    strict_switches = _sign_brackets(duration,variances,1e-9)
    switch_times = [brentq(lambda t:np.diff(sigmoid_prime(flow.at(t)))[0],lo,hi,xtol=5e-14)
                    for lo,hi in strict_switches]
    middle = None
    if orbit[0,-1]<0.<orbit[0,0]:
        middle = float(brentq(lambda t:flow.at(t)[0],0.,1.,xtol=5e-14))
    peak = np.max(w,axis=1)
    row = {"case":case._asdict(),"settings":{"method":settings.method,"actual_flow_method":flow.method,
           "rtol":settings.rtol,"atol":settings.atol},"w0":w0,"M":M,"H":H,"H_over_M":H/M,
           "K_condition":condition,"final_state":sigmoid(orbit[:,-1]),"minimum_decline":float(np.min(w)),
           "initial_logit_difference":float(z0[1]-z0[0]),"peak_speed_over_M":peak/M,
           "slow_then_rebound_speed_gain":np.array([max(np.maximum.accumulate(-speed)+speed) for speed in w])/M,
           "variance_endpoints":[variances[0],variances[-1]],
           "variance_switch_brackets":strict_switches,"variance_switch_times":switch_times,
           "node0_crosses_half_at":middle,
           "admissible_switchover":bool(middle is not None and strict_switches and variances[0]>1e-9
                                      and variances[-1]<-1e-9 and np.min(w)>1e-10)}
    if not row["admissible_switchover"] and not force_adjoint:
        return row

    evaluations = 0

    def backward(t,Y):
        nonlocal evaluations
        evaluations += 1
        if evaluations>100000:
            raise NumericalError("backward propagator exceeded its RHS budget")
        U = Y[:4].reshape(2,2)
        J = -r*f_and_jacobian(flow.at(t))[1]
        return np.r_[(-U@J).ravel(),(-U).ravel()]

    method = flow.method if settings.method=="auto" else settings.method
    tail = solve_ivp(backward,(1.,0.),np.r_[np.eye(2).ravel(),np.zeros(4)],
                     method=method,rtol=settings.rtol,atol=settings.atol,dense_output=True,
                     first_step=inner.first_step)
    if not tail.success:
        raise NumericalError("backward propagator did not resolve")
    P,K = tail.y[:,-1].reshape(2,2,2)
    detK = float(np.linalg.det(K))
    if detK<=0. or np.linalg.cond(K)>1e8:
        raise NumericalError("backward integrated growth matrix is ill-conditioned")
    coefficients = _coefficients(K)
    B = np.linalg.solve(K,P)
    crosscheck = np.max(abs(B@w0-H))/M
    if crosscheck>2e-7:
        raise NumericalError("backward adjoint disagrees with forward shooting derivative")
    row.update(K=K,P=P,B=B,detK=detK,adjoint_method=method,
               B_row_sums=B.sum(axis=1),B_min=np.min(B),H_crosscheck_error=crosscheck,
               K_forward_abs_defect=np.max(abs(flow.sensitivity[:,1:]-K)))
    parts = []
    for i in range(2):
        def entries(t):
            U = tail.sol(t)[:4].reshape(2,2)
            return U.T*coefficients[i]

        t,evidence = _enclosure_root(entries,1-i,i,duration)
        partial = np.sum(entries(t),axis=1)
        value = (r*f(flow.at(t))-a)[i]
        amplification = np.sum(partial)/detK
        signs = r*f_and_jacobian(flow.at(t))[1]
        x_at = sigmoid(flow.at(t))
        # The two expressions use independent Jacobian and row-sum formulas.
        slope = partial@signs@np.ones(2)/detK
        expected = r*(x_at[0]-x_at[1])**2*(partial@(1./sigmoid_prime(flow.at(t))))/detK
        parts.append({"node":i,"time":t,"occupancy":x_at,"adjoint_row":partial,"Lambda":amplification,
                      "velocity_factor":value/M,"product":amplification*value/M,
                      "H_identity_defect":amplification*value/M-H[i]/M,
                      "row_sum_integral_via_K":float(coefficients[i]@K@np.ones(2)),
                      "s_prime_over_detK":slope,"s_prime_identity_defect":slope-expected,**evidence})
    row["factors"] = parts
    if independent:
        trusted = diagnose(case,settings,physical=True)
        independent_K = np.asarray(trusted["K"])
        for part in parts:
            i,t = part["node"],part["time"]

            def forward(time, values):
                J = -r*f_and_jacobian(flow.at(time))[1]
                return (J@values.reshape(2,2)).ravel()

            confirm = solve_ivp(forward,(t,1.),np.eye(2).ravel(),method=method,
                                rtol=settings.rtol,atol=settings.atol)
            if not confirm.success:
                raise NumericalError("forward replay of adjoint-zero propagator did not resolve")
            U = confirm.y[:,-1].reshape(2,2)
            adjoint = _coefficients(independent_K)[i]@U
            part["forward_replay"] = {"U_defect":float(np.max(abs(U-tail.sol(t)[:4].reshape(2,2)))),
                "off_diagonal_residual":float(adjoint[1-i]),"Lambda":float(sum(adjoint)/np.linalg.det(independent_K))}
        row["independent_forward"] = {"B_defect":np.max(abs(np.asarray(trusted["B"])-B)),
            "H_over_M_defect":np.max(abs(np.asarray(trusted["H"])/trusted["M"]-H/M)),
            "physical_B_defect":trusted["physical_operator"].get("B_defect"),
            "physical_reported":trusted["physical_operator"]["reported"],
            "shooting_method":trusted["actual_method"],"forward_operator_method":trusted["operator_method"]}
    return row


def controls():
    edge = BOX_LOGIT-.0005
    for i,difference in enumerate((2.8,4.,5.25,6.)):
        for rho in (.015,.15,.5,1.,1.4):
            for fraction in (.52,.72,.83):
                p = (edge-difference,difference,rho,fraction,0.)
                yield p if i%2==0 else (p[0],p[1],p[2],p[3],-.025 if fraction==.52 else 0.)


def unpack(point):
    slack,difference,lr,fraction,skew = point
    return (BOX_LOGIT-difference-slack,difference,np.exp(lr),fraction,skew)


def pack(point):
    L,difference,r,fraction,skew = point
    return np.asarray([BOX_LOGIT-L-difference,difference,np.log(r),fraction,skew])


def measure_point(point, name, settings=AUTO, **kwargs):
    case,scale = tied_case(point,name)
    row = measure(case,settings,**kwargs)
    return {**row,"point":point,"time_scale":scale,"speed_skew":float(point[-1])}


def replay(point, name, labels):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(measure_point(point,name,settings,force_adjoint=True,independent=True))
        except FAILS as exc:
            rows.append({"method":settings.method,"error":str(exc)})
    agreed = False
    if all("factors" in row for row in rows):
        a,b = rows
        agreed = bool(max(abs(a["H_over_M"]-b["H_over_M"]))<1e-7
                      and max(abs(a["B_row_sums"]-b["B_row_sums"]))<1e-7
                      and max(abs(x["time"]-y["time"]) for x,y in zip(a["factors"],b["factors"]))<1e-6
                      and max(abs(x["Lambda"]-y["Lambda"]) for x,y in zip(a["factors"],b["factors"]))<1e-7)
    return {"stage":"replay","labels":labels,"agreed":agreed,"rows":rows}


def uniform_deficits(r, L, M, d, settings):
    """Measure (1-H_i/M)/d² with tied initial speeds."""
    z0 = L+np.array([d/2.,-d/2.])
    a = r*f(z0)-M
    x = sigmoid(z0)
    if not (.001<=r<=1000 and min(np.r_[x,1.-x])>=1e-5 and max(abs(a))<=50.):
        raise ValueError("uniform-limit input is outside the K2 box")
    flow = solve_flow(r,a,z0,1.,settings,sensitivities=True,dense_output=True)
    h = branch_derivative(flow)
    direct = (1.-(r*h-a)/M)/d**2
    K = flow.sensitivity[:,1:]
    # E is (K*1-P*1)/d² at t=1. Integrate its scaled forcing directly.
    def rhs(t,E):
        z = flow.at(t)
        _,jac = f_and_jacobian(z)
        spread = sigmoid_difference(z[0],z[1])/d
        return -r*(jac@E)+r*(1.-t)*spread**2/sigmoid_prime(z)

    variation = solve_ivp(rhs,(0.,1.),np.zeros(2),method=settings.method,
                          rtol=settings.rtol,atol=settings.atol)
    if not variation.success:
        raise NumericalError(variation.message)
    deficit = np.linalg.solve(K,variation.y[:,-1])
    coefficient,error = quad(lambda t:r*(1.-t)*sigmoid_prime(L-M*t),0.,1.,
                              epsabs=2e-13,epsrel=2e-13)
    return {"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
            "r":r,"L":L,"M":M,"d":d,"alpha":a,"u0":x,"prediction":coefficient,
            "prediction_quadrature_error":error,"D":deficit,"D_minus_prediction":deficit-coefficient,
            "max_ratio_deficit":float(min(deficit)),"max_H_over_M":1.-d**2*float(min(deficit)),
            "direct_D":direct,"direct_crosscheck_error":float(max(abs(direct-deficit)))}


def uniform_precision(r, L, M, d, digits):
    """Differentiate an independently integrated physical endpoint symmetrically."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(digits+12):
        r,L,M,d = (mp.mpf(str(x)) for x in (r,L,M,d))
        sig = lambda z:1/(1+mp.exp(-z))
        p = lambda z:sig(z)*(1-sig(z))
        x = sig(L+d/2),sig(L-d/2)
        a = [r*(x[i]-x[1-i])/(x[i]*(1-x[i]))-M for i in range(2)]
        step = mp.mpf("1e-10") if digits<=36 else mp.mpf("1e-12")
        parameter = [r,*a]
        derivatives = []
        for j in range(3):
            plus,minus = parameter.copy(),parameter.copy()
            plus[j] += step
            minus[j] -= step
            upper = taylor_flow(x,plus[0],plus[1:],1)
            lower = taylor_flow(x,minus[0],minus[1:],1)
            derivatives.append([(u-v)/(2*step) for u,v in zip(upper,lower)])
        K = mp.matrix([derivatives[1],derivatives[2]]).T
        h = mp.lu_solve(K,-mp.matrix(derivatives[0]))
        deficit = [(1-(r*h[i]-a[i])/M)/d**2 for i in range(2)]
        prediction = r*mp.quad(lambda t:(1-t)*p(L-M*t),[0,1])
        fmt = lambda value:mp.nstr(value,digits)
        return {"stage":"uniform-physical-taylor","digits":digits,"step":fmt(step),
                "r":fmt(r),"L":fmt(L),"M":fmt(M),"d":fmt(d),
                "D":list(map(fmt,deficit)),"prediction":fmt(prediction),
                "D_minus_prediction":[fmt(a-prediction) for a in deficit],
                "max_ratio_deficit":fmt(min(deficit))}


def tied_uniform_limit(precision=False):
    examples = ((.4,.35,1.1),(.94,7.5,10.4),(1.2,-2.5,1.75))
    for r,L,M in examples:
        for d in (.04,.02,.01,.005,.0025):
            rows = [uniform_deficits(r,L,M,d,settings) for settings in SETTINGS]
            emit({"stage":"uniform-limit","rows":rows,
                  "solver_disagreement":float(np.max(abs(rows[0]["D"]-rows[1]["D"])))})
    if precision:
        for digits in (36,48):
            emit(uniform_precision(*examples[1],.04,digits))


def physical_source(case, settings, *, independent=False):
    """Measure the signed physical source of the two clock deficits."""
    r,a,x0 = case.rho1,np.asarray(case.alpha1),np.asarray(case.u0)
    if not (.001<=r<=1000 and max(abs(a))<=50. and min(np.r_[x0,1.-x0])>=1e-5-3e-16):
        raise ValueError("physical source input is outside the K2 box")
    orbit,field = _solve(r,a,x0,1.,settings)
    path = orbit.sol

    def terms(t):
        x = path(t)
        p = x*(1.-x)
        J = np.array([[a[0]*(1.-2*x[0])-r,r],[r,a[1]*(1.-2*x[1])-r]])
        return p,J,r*(1.-t)*(x[0]-x[1])**2

    def backward(t, state):
        U = state[:4].reshape(2,2)
        p,J,weight = terms(t)
        return np.r_[(-U@J).ravel(),(-U*p[None,:]).ravel(),-weight*U.sum(axis=1)]

    tail = solve_ivp(backward,(1.,0.),np.r_[np.eye(2).ravel(),np.zeros(6)],method=settings.method,
                    rtol=settings.rtol,atol=settings.atol,dense_output=True)
    if not tail.success:
        raise NumericalError(tail.message)
    initial = tail.y[:,-1]
    P,K = initial[:8].reshape(2,2,2)
    condition = float(np.linalg.cond(K))
    if condition>=1e9:
        raise NumericalError("physical growth sensitivity is ill-conditioned")
    inverse = np.linalg.solve(K,np.eye(2))
    B = inverse@(P*(x0*(1.-x0))[None,:])
    deficit = 1.-B.sum(axis=1)
    totals = inverse@initial[8:]
    endpoint = path(1.)
    p = endpoint*(1.-endpoint)
    speeds0 = field(x0)/(x0*(1.-x0))
    speeds1 = field(endpoint)/p if min(p)>0. else None
    grid = np.unique(np.r_[np.linspace(0.,1.,129),np.geomspace(1e-6,.15,17),1.-np.geomspace(1e-6,.15,17)])
    history = path(grid)
    variances = np.diff(history*(1.-history),axis=0)[0]
    variance_breaks = _sign_brackets(grid,variances,1e-9)
    result = {"case":case._asdict(),"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
              "tied":bool(np.ptp(speeds0)<=1e-10*max(1.,max(abs(speeds0)))),
              "initial_logit_velocities":speeds0,"terminal_logit_velocities":speeds1,
              "small_terminal_component":[True,True] if speeds1 is None else
              abs(speeds1)<=1e-8*max(1.,max(abs(speeds0))),
              "terminal_occupancy":endpoint,"terminal_minimum_variance":float(min(p)),"condition_Kx":condition,
              "variance_reversal":bool(variance_breaks and variances[0]*variances[-1]<0.),
              "variance_switch_brackets":variance_breaks,"source_integrated":totals,"direct_1_minus_B1":deficit,
              "integrated_source_identity_error":totals-deficit}

    def row(t):
        return inverse@tail.sol(t)[:4].reshape(2,2)

    def drive(t):
        return row(t).sum(axis=1)

    samples = np.array([drive(t) for t in grid])
    slopes = np.array([-row(t)@terms(t)[1].sum(axis=1) for t in grid])
    pieces = []
    for i in range(2):
        turning_points = [brentq(lambda t:-row(t)[i]@terms(t)[1].sum(axis=1),lo,hi,xtol=5e-14)
                          for lo,hi in _sign_brackets(grid,slopes[:,i],2e-11)]
        times = np.unique(np.r_[grid,turning_points])
        values = np.array([drive(t)[i] for t in times])
        brackets = _sign_brackets(times,values,2e-11*max(1.,max(abs(samples[:,i]))))
        roots = [brentq(lambda t:drive(t)[i],lo,hi,xtol=5e-14) for lo,hi in brackets]
        density = lambda t:float(terms(t)[2]*drive(t)[i])
        edges = [0.,*roots,1.]
        intervals = []
        for lo,hi in zip(edges,edges[1:]):
            mass,error = quad(density,lo,hi,epsabs=3e-13,epsrel=3e-11)
            intervals.append({"interval":[lo,hi],"mass":mass,"error":error})
        positive = sum(max(0.,piece["mass"]) for piece in intervals)
        negative = -sum(min(0.,piece["mass"]) for piece in intervals)
        pieces.append({"node":i,"roots":roots,"root_brackets":brackets,
                       "driver_values_at_brackets":[[float(drive(t)[i]) for t in ends] for ends in brackets],
                       "interval_masses":intervals,"positive_mass":positive,"negative_mass":negative,
                       "negative_over_positive":negative/positive if positive>1e-12 else None,
                       "quadrature_total":positive-negative,"quadrature_defect":positive-negative-totals[i],
                       "quadrature_error":sum(piece["error"] for piece in intervals)})
    result["nodes"] = pieces
    if independent:
        forward = diagnose(case,settings,physical=True)
        trusted = 1.-np.asarray(forward["B_row_sums"])
        result.update(independent_logit_deficit=trusted,independent_logit_error=totals-trusted,
                      H_over_M=np.asarray(forward["H"])/forward["M"],
                      independent_physical_B_defect=forward["physical_operator"].get("B_defect"))
    return result


def physical_source_replay(case, labels):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(physical_source(case,settings,independent=True))
        except FAILS as error:
            rows.append({"method":settings.method,"error":str(error)})
    agreed = all("nodes" in row for row in rows) and np.max(
        abs(rows[0]["source_integrated"]-rows[1]["source_integrated"]))<1e-8
    counterexample = False
    if agreed and all(row["tied"] for row in rows):
        for node in range(2):
            def negative(row):
                part = row["nodes"][node]
                allowance = max(1e-9,12*abs(row["independent_logit_error"][node]),
                                12*part["quadrature_error"],12*abs(part["quadrature_defect"]))
                return part["quadrature_total"]<-allowance and row["H_over_M"][node]>1.+allowance

            counterexample |= all(negative(row) for row in rows)
    return {"stage":"physical-source-replay","labels":labels,"agreed":agreed,
            "violates_tied_bound":counterexample,"rows":rows}


def physical_source_campaign(count, point=None, explicit=None):
    selected = {}
    if explicit is not None:
        r,a0,a1,x0,x1 = explicit
        case = AttackCase("explicit-physical-source",r,min(1000.,r+.001),(a0,a1),(x0,x1),1.)
        selected[case] = ["explicit"]
    elif point is not None:
        case,_ = tied_case(point,"explicit-tied-source")
        selected[case] = ["explicit"]
    else:
        for title,r,a,x in (
            ("inverse-shortcut",.3,(-12.,-.4),(.5,.6)),
            ("rebound-.2",.2,(-25.,-4.),(.9997,.91)),
        ):
            case = AttackCase(title,r,r+.001,a,x,1.)
            selected[case] = ["control"]
        for title,parameters in (
            ("T27-exact-tied-Lambda",(8.712415464924778,2.8,1.4,.52,0.)),
            ("T27-exact-tied-H",(8.209394544530559,1.,.0017103419709721976,.9,0.)),
        ):
            case,_ = tied_case(parameters,title)
            selected[case] = ["tied reversal control"]
        previous = [point for point in controls() if point[-1]==0.]
        mesh = [previous[i] for i in np.linspace(0,len(previous)-1,min(count,len(previous)),dtype=int)]
        best,coverage = {},Counter()
        for case in [*selected,*(tied_case(point,f"earlier-tied-{i:02d}")[0] for i,point in enumerate(mesh))]:
            try:
                row = physical_source(case,SETTINGS[0])
            except FAILS as error:
                coverage[str(error)] += 1
                continue
            coverage["integrated"] += 1
            coverage["tied_reversals"] += row["tied"] and row["variance_reversal"]
            for piece in row["nodes"]:
                ratio = piece["negative_over_positive"]
                coverage["negative_mass_nodes"] += piece["negative_mass"]>max(1e-12,8*piece["quadrature_error"])
                coverage["negative_totals"] += piece["quadrature_total"]<-max(1e-12,8*piece["quadrature_error"])
                if ratio is None:
                    continue
                keys = ["maximum negative/positive"]
                if row["tied"] and row["variance_reversal"]:
                    keys.append("tied reversal maximum negative/positive")
                for key in keys:
                    if key not in best or ratio>best[key][0]:
                        best[key] = ratio,case,piece["node"]
        emit({"stage":"physical-source-summary","counts":coverage,
              "best":{key:{"ratio":ratio,"case":case._asdict(),"node":node} for key,(ratio,case,node) in best.items()}})
        for key,(_,case,_) in best.items():
            selected.setdefault(case,[]).append(key)
    for case,labels in selected.items():
        emit(physical_source_replay(case,labels))


def optimize_physical_source(count, seed):
    """Target mass cancellation in exactly tied high-, low- and interior-state starts."""
    initial = (
        (10.112415464924778,2.8,.5,8.712415464924778/.52),
        (10.65,1.6,.85,22.),
        (8.5,4.6,.22,14.),
        (5.0,3.2,.32,10.),
        (1.0,3.0,.25,4.2),
        (-3.2,3.4,.15,1.05),
        (-7.5,4.5,.035,.36),
    )
    anchors = np.asarray(initial)
    anchors[:,2:] = np.log(anchors[:,2:])
    dimension_width = np.array([1.7,1.45,.92,.29])
    floor,roof = np.array([.12,np.log(.001),np.log(.045)]),np.array([8.,np.log(3.8),np.log(49.5)])
    lanes = anchors.copy()
    fitness = np.full(len(anchors),-1.)
    rng,coverage = np.random.default_rng(seed),Counter()
    seen = set()
    winner = None
    verified = set()

    for i in range(count+24):
        if coverage["attempted"]>=count:
            break
        lane = i%len(anchors)
        if i<len(anchors):
            proposal = anchors[lane].copy()
        else:
            follow_winner = i>=2*count//3 and winner is not None
            origin = winner[1] if follow_winner else lanes[lane]
            width = (1.2,.6,.29,.13)[(i//len(anchors))%4] if not follow_winner else .55*(.12**((i-2*count//3)/(count/3)))
            direction = rng.normal(size=4)
            if i%3==0:
                direction *= np.eye(4)[(i//3)%4]
            proposal = origin+width*dimension_width*direction
        proposal[1:] = np.clip(proposal[1:],floor,roof)
        limit = BOX_LOGIT-proposal[1]/2.-1e-10
        proposal[0] = np.clip(proposal[0],-limit,limit)
        key = tuple(proposal)
        if key in seen:
            continue
        seen.add(key)
        coverage["attempted"] += 1
        midpoint,contrast,rr,mm = proposal
        r,M = np.exp([rr,mm])
        x = sigmoid(midpoint+np.array([-.5,.5])*contrast)
        a = r*f(logit(x))-M
        if not (.001<=r<=1000. and max(abs(a))<=50. and min(np.r_[x,1.-x])>=1e-5):
            coverage["outside box"] += 1
            continue
        case = AttackCase(f"tied-source-opt-{i:03d}",r,min(1000.,r+.001),tuple(a),tuple(x),1.)
        try:
            row = physical_source(case,SETTINGS[0])
        except FAILS as error:
            coverage[str(error)] += 1
            continue
        if not row["tied"] or max(row["initial_logit_velocities"])>=-1e-9:
            coverage["unresolved declining tie"] += 1
            continue
        if (row["condition_Kx"]>1e6 or row["terminal_minimum_variance"]<1e-9
                or any(row["small_terminal_component"]) or max(row["terminal_logit_velocities"])>=0.):
            coverage["guarded terminal or sensitivity"] += 1
            continue
        eligible = []
        for node in row["nodes"]:
            i_node = node["node"]
            error = max(node["quadrature_error"],abs(node["quadrature_defect"]),
                        abs(row["integrated_source_identity_error"][i_node]))
            if node["positive_mass"]>max(1e-10,30*error):
                eligible.append(node)
        if not eligible:
            coverage["unresolved signed mass"] += 1
            continue
        coverage["resolved tied designs"] += 1
        node = max(eligible,key=lambda item:item["negative_over_positive"])
        score = node["negative_over_positive"]
        coverage["resolved negative mass at either node"] += node["negative_mass"]>max(1e-11,12*node["quadrature_error"])
        if score>=fitness[lane]:
            lanes[lane],fitness[lane] = proposal,score
        if winner is None or score>winner[0]:
            winner = score,proposal.copy(),case,node["node"]
        if score>1.+1e-8:
            report = physical_source_replay(case,["possible negative tied total"])
            emit(report)
            verified.add(case)
    report = None
    if winner is not None:
        score,parameters,case,node = winner
        report = {"ratio":score,"case":case._asdict(),"node":node,
                  "midpoint":parameters[0],"contrast":parameters[1],"M":np.exp(parameters[3])}
    emit({"stage":"physical-source-optimization","counts":coverage,"best":report})
    if winner is not None and winner[2] not in verified:
        emit(physical_source_replay(winner[2],["optimized tied maximum negative/positive"]))


def constant_growth_anchor(L, settings, tied_control=False):
    """Replay the native near tie on its original clock, then rescale selected horizons."""
    r = .8
    z0 = np.array([L,L+3.06])
    x0 = np.minimum(sigmoid(z0),1.-1e-5)
    a = np.array([-15.,2.])
    if tied_control:
        force = r*f(logit(x0))
        a[1] = force[1]-(force[0]-a[0])
    case = AttackCase("anchor-tied-control" if tied_control else "native-constant-growth-anchor",
                      r,r+.001,tuple(a),tuple(x0),1.)
    w = r*f(logit(x0))-a
    M = max(w)
    p0 = x0*(1.-x0)
    flow = solve_flow(r,a,logit(x0),1.,settings,sensitivities=True,dense_output=True)

    def physical_rhs(_, state):
        x = state[:2]
        P,K = state[2:].reshape(2,2,2)
        p = x*(1.-x)
        J = np.array([[a[0]*(1.-2*x[0])-r,r],[r,a[1]*(1.-2*x[1])-r]])
        return np.r_[a*p+r*(x[::-1]-x),(J@P).ravel(),(J@K+np.diag(p)).ravel()]

    phys = solve_ivp(physical_rhs,(0.,1.),np.r_[x0,np.eye(2).ravel(),np.zeros(4)],method=settings.method,
                     rtol=settings.rtol,atol=settings.atol,dense_output=True)
    if not phys.success:
        raise NumericalError(phys.message)

    def value(T):
        state = phys.sol(T)
        x = state[:2]
        p = x*(1.-x)
        P,K = state[2:].reshape(2,2,2)
        B = T*np.linalg.solve(K,P*p0[None,:])
        response = np.column_stack((B.sum(axis=1),B@(w/M)))
        derivative = response/T-np.linalg.solve(K,p[:,None]*response)
        sensitivity = flow.sensitivity_at(T)
        shooting_H = -r*np.linalg.solve(sensitivity[:,1:],sensitivity[:,0])-a
        return {"T":T,"state":x,"p0_over_p1":p[0]/p[1],"B_row_1":response[1,0],
                "H1_over_M":shooting_H[1]/M,"H1_over_M_from_B":response[1,1],
                "derivatives_node1":derivative[1],"independent_H_error":float(np.max(abs(shooting_H/M-response[:,1])))}

    grid = np.linspace(.65,1.,141)
    scanned = [value(T) for T in grid]
    extrema = {}
    for i,key in enumerate(("B_row_1","H1_over_M")):
        derivatives = [row["derivatives_node1"][i] for row in scanned]
        brackets = _sign_brackets(grid,derivatives,1e-11)
        roots = [brentq(lambda T:value(T)["derivatives_node1"][i],lo,hi,xtol=5e-14) for lo,hi in brackets]
        points = [scanned[0],*(value(T) for T in roots),scanned[-1]]
        extrema[key] = {"minimum":min(points,key=lambda row:row[key]),"maximum":max(points,key=lambda row:row[key]),
                        "critical_brackets":brackets,"sampled_derivative_range":[min(derivatives),max(derivatives)]}

    history = np.linspace(0.,1.,161)
    sum_logits = lambda T:float(np.sum(flow.at(T)))
    crosses = []
    for lo,hi in _sign_brackets(history,np.sum(flow.at(history),axis=0),1e-10):
        T = float(brentq(sum_logits,lo,hi,xtol=5e-14))
        physical_root = brentq(lambda t:np.sum(phys.sol(t)[:2])-1.,lo,hi,xtol=5e-14)
        crosses.append({"T":T,"bracket":[lo,hi],"logit_sum_at_bracket":[sum_logits(lo),sum_logits(hi)],
                        "independent_physical_root_error":physical_root-T,**value(T)})
    quadrature = []
    for T in sorted({.65,1.,*(row["T"] for row in crosses)}):
        scaled = case._replace(rho1=T*r,rho2=T*r+.001,alpha1=tuple(T*a))
        snapshot = measure(scaled,settings,force_adjoint=True)
        part = snapshot["factors"][1]
        direct = value(T)
        quadrature.append({"T":T,"adjoint_zero_physical_time":T*part["time"],
                           "zero_bracket":[T*t for t in part["time_bracket"]],"Lambda1":part["Lambda"],
                           "velocity_factor1":part["velocity_factor"],"product":part["product"],
                           "B_row_1":snapshot["B_row_sums"][1],"H1_over_M":snapshot["H_over_M"][1],
                           "max_independent_defect":max(abs(snapshot["B_row_sums"][1]-direct["B_row_1"]),
                                                        abs(snapshot["H_over_M"][1]-direct["H1_over_M"]))})
    z_history = flow.at(history)
    return {"case":case._asdict(),"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
            "L":L,"initial_logit_velocities":-w,"M":M,"tie_gap":float(np.ptp(w)),"tied_control":tied_control,
            "curves":[value(T) for T in np.linspace(.65,1.,8)],"ranges":extrema,
            "max_independent_H_error":max(row["independent_H_error"] for row in scanned),
            "variance_flips":crosses,"adjoint_at_horizons":quadrature,
            "logit_sum_at_0_1":[sum_logits(0.),sum_logits(1.)],
            "min_sampled_logit_rank_gap":float(np.min(z_history[1]-z_history[0])),
            "min_sampled_logit_decline":float(np.min(r*flow.f_at(history)-a[:,None]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point",nargs=5,type=float,metavar=("L","DELTA","RHO","FRACTION","SKEW"))
    parser.add_argument("--count",type=int,default=128)
    parser.add_argument("--tune",type=int,default=42)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--tied-uniform-limit",action="store_true")
    parser.add_argument("--uniform-precision",action="store_true")
    parser.add_argument("--physical-source",action="store_true")
    parser.add_argument("--source-tied-count",type=int,default=30)
    parser.add_argument("--source-case",nargs=5,type=float,metavar=("R","ALPHA0","ALPHA1","X0","X1"))
    parser.add_argument("--source-optimize",type=int)
    parser.add_argument("--constant-growth-anchor",action="store_true")
    parser.add_argument("--anchor-shifts",action="store_true")
    parser.add_argument("--anchor-tie-control",action="store_true")
    args = parser.parse_args()
    if not (0<=args.count<=10000 and 0<=args.tune<=1000):
        parser.error("invalid search budget")
    if args.constant_growth_anchor:
        shifts = (7.,5.,6.,8.,BOX_LOGIT-3.06) if args.anchor_shifts else (7.,)
        cases = [(L,False) for L in shifts]+([(7.,True)] if args.anchor_tie_control else [])
        for L,tied in cases:
            rows = [constant_growth_anchor(L,settings,tied) for settings in SETTINGS]
            emit({"stage":"constant-growth-anchor","L":L,"tied_control":tied,"rows":rows})
        return
    if args.anchor_shifts or args.anchor_tie_control:
        parser.error("anchor options require --constant-growth-anchor")
    if args.tied_uniform_limit:
        tied_uniform_limit(args.uniform_precision)
        return
    if args.uniform_precision:
        parser.error("--uniform-precision requires --tied-uniform-limit")
    if args.physical_source:
        if not 0<=args.source_tied_count<=30 or (args.point and args.source_case):
            parser.error("physical source allows up to 30 earlier ties and one explicit case")
        if args.source_optimize is not None:
            if not 1<=args.source_optimize<=280 or args.point or args.source_case:
                parser.error("physical source optimization requires 1–280 designs and no explicit case")
            optimize_physical_source(args.source_optimize,args.seed)
        else:
            physical_source_campaign(args.source_tied_count,args.point,args.source_case)
        return
    if args.source_case or args.source_optimize is not None:
        parser.error("source-specific arguments require --physical-source")
    if args.point:
        emit(replay(tuple(args.point),"T27-explicit",["explicit"]))
        return
    floor = np.array([.0005,1.,np.log(.0015),.45,-.15])
    roof = np.array([2.9,6.,np.log(2.4),.9,.15])
    priors = qmc.scale(qmc.LatinHypercube(d=5,seed=args.seed).random(args.count),floor,roof) if args.count else []
    counts, failures, best, seen = Counter(),Counter(),{},set()

    def run(point):
        point = tuple(map(float,point))
        if point in seen:
            return
        counts["attempted"] += 1
        seen.add(point)
        stamp = f"T27-{counts['attempted']:04d}"
        try:
            row = measure_point(point,stamp)
        except FAILS as exc:
            failures[str(exc)] += 1
            return
        counts["integrated"] += 1
        counts["true_variance_switch"] += row["admissible_switchover"]
        H_max = float(max(row["H_over_M"]))
        counts["H > 1 including non-switches"] += H_max>1.+1e-8
        if "factors" not in row:
            if H_max>1.+1e-8:
                emit(replay(point,stamp,["non-switch H > 1"]))
            return
        tied = abs(point[-1])<1e-12
        counts["tied_switchover" if tied else "near_tied_switchover"] += 1
        margin = max(1e-8,12*row["H_crosscheck_error"])
        totals = {"H":H_max,"B row":float(max(row["B_row_sums"])),
                  "Lambda":max(part["Lambda"] for part in row["factors"])}
        objectives = {**totals,**{f"{name} {'tied' if tied else 'near-tied'}":score
                                  for name,score in totals.items() if name!="B row"}}
        if row["node0_crosses_half_at"]>.55:
            objectives["late H"] = totals["H"]
            objectives["late Lambda"] = totals["Lambda"]
        for key,value in objectives.items():
            if key not in best or value>best[key][0]:
                best[key] = value,row
        for key,value in totals.items():
            counts[key+" > 1"] += value>1.+margin
            counts[key+" unresolved at 1"] += abs(value-1.)<=margin

    for point in controls():
        run(point)
    for i,point in enumerate(priors):
        if i%2==0:
            point[-1]=0.
        run(unpack(point))
    rng = np.random.default_rng(args.seed)
    axes = np.array([.48,.55,.75,.085,.03])
    for i in range(args.tune):
        objective = ("H","Lambda","late H","late Lambda")[i%4]
        if objective not in best:
            continue
        anchor = pack(best[objective][1]["point"])
        width = (1.,.43,.19)[(i//4)%3]
        point = np.clip(anchor+rng.normal(size=5)*axes*width,floor,roof)
        if i%3==0:
            point[-1]=0.
        run(unpack(point))
    emit({"stage":"summary","counts":counts,"failures":failures,
          "best":{key:{"score":score,"point":row["point"],"case":row["case"],
                       "half_crossing":row["node0_crosses_half_at"],"variance_switches":row["variance_switch_times"]}
                  for key,(score,row) in best.items()}})
    winners = {}
    for key,(_,row) in best.items():
        winners.setdefault(tuple(row["point"]),[row["case"]["name"],[]])[1].append(key)
    for point,(name,labels) in winners.items():
        emit(replay(point,name,labels))


if __name__ == "__main__":
    main()
