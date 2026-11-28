"""Test the two C13 sign conditions on original nonlinear K2 trajectories."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, branch_derivative, f_and_jacobian, initial_velocity, logit, sigmoid,
    sigmoid_prime, solve_constrained, solve_flow,
)
from falsify_k2_initial_clock_operator import CONTROLS
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_pocket_clock_zero import SECOND_POCKET
from falsify_k2_quadrant_exit import BRIDGES, SEEDS
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_interval import LEVEL_RETURN
from falsify_k2_two_rho import emit


CUTOFF = AttackCase("ordered-beta-cutoff",.27,.31,(-2.15,-2.783),(.27,.695),5.191)
TRANSPORT = AttackCase("rounded-variance-swap",.5,.501,(-2.,-12.),(.999,.98),1.)
ANCHORS = (*SEEDS,*BRIDGES,UPWARD_POCKET,SECOND_POCKET,LEVEL_RETURN,CUTOFF,TRANSPORT,*CONTROLS)
NEARBY_SEED = 551030
NEARBY_HORIZON = 2.25
NEARBY_SAMPLES = 49
NEARBY_ANCHORS = (
    AttackCase("pulled-inverse-shortcut-016",.2899754831418717,.2909754831418717,
               (-11.437797086433946,-.39176614899144413),(.5303647861369517,.5583342419396187),1.),
    AttackCase("pulled-second-pocket-043",.14404374354021063,.14504374354021063,
               (-6.393185614008136,1.5145743896143173),(.0021858846375412246,.01310657289152915),12.),
)


def _adj(matrix):
    return np.array([[matrix[1,1],-matrix[0,1]],[-matrix[1,0],matrix[0,0]]])


def _prepare(case,settings):
    r,a,z = case.rho1,np.asarray(case.alpha1),logit(case.u0)
    speed = np.linalg.norm(initial_velocity(r,a,z))
    spread = abs(case.u0[0]-case.u0[1])+abs(a[0]-a[1])
    if not (.001<=r<=1000 and np.max(abs(a))<=50 and np.min(sigmoid(-abs(z)))>=1e-5*(1-1e-10)):
        raise ValueError("outside canonical rate or initial occupancy box")
    if min(speed,spread)<=1e-8:
        raise ValueError("stationary or homogeneous initial condition")
    first = solve_flow(r,a,z,1.,settings,sensitivities=True)
    fit_condition = float(np.linalg.cond(first.sensitivity[:,1:]))
    if fit_condition>1e8:
        raise NumericalError("ill-conditioned first scan growth derivative")
    h = branch_derivative(first)
    beta = r*h-a
    j = int(np.argmax(abs(beta)))
    if abs(beta[j])<1e-8:
        raise NumericalError("unresolved beta norm")
    sign = float(np.sign(beta[j]))
    fit_defect = np.max(abs(first.sensitivity[:,0]+first.sensitivity[:,1:]@h))
    oriented = case._replace(alpha1=tuple(sign*a),u0=tuple(sigmoid(sign*z))) if sign<0 else case
    return first,h,sign,np.asarray(a),dict(beta=sign*beta,alpha_prime=sign*h,orientation=sign,
        oriented_case=oriented._asdict(),original_beta=beta,original_scan2_state=sigmoid(first.z),
        scan2_state=sigmoid(sign*first.z),initial_physical_speed=speed,heterogeneity=spread,
        scan_fit_condition=fit_condition,scan2_logit_sensitivity_defect=fit_defect)


@dataclass(frozen=True)
class Pull:
    case: AttackCase
    meta: dict
    path: object
    transport: object
    h: np.ndarray

    def point(self,tau):
        solution = self.transport.sol(tau)
        p = solution[:4].reshape(2,2)
        j = solution[4:6]
        scale = float(np.max(solution[6:8]))
        log_det = float(solution[8])
        beta = self.meta["beta"]
        beta_norm = float(np.max(abs(beta)))
        score_scale = max(scale,1e-300)
        v = self.path.sensitivity_at(tau)[:,0]*self.meta["orientation"]
        weighted = beta*j
        state = sigmoid(self.meta["orientation"]*self.path.at(tau))
        resolved = (np.max(abs(j))>max(2e-12*beta_norm*min(tau,1.),4e-10*score_scale)
                    and min(*state,*(1-state))>1e-8)
        return dict(tau=tau,scaled_pull=j,scaled_weighted_pull=weighted,abs_term_scale=scale,
                    log_det_forward=log_det,raw_margin=np.max(j)/score_scale,
                    weighted_margin=np.max(weighted)/(beta_norm*score_scale),signal_resolved=bool(resolved),
                    raw_direction_margin=np.max(j)/max(1e-300,np.max(abs(j))),
                    weighted_direction_margin=np.max(weighted)/max(1e-300,beta_norm*np.max(abs(j))),
                    logit_sensitivity=v,state=state,adj_times_terminal=self.case.rho1*_adj(p)@v,
                    pulled=j*np.exp(-log_det) if log_det > -200. else None,
                    beta_plus_logit_velocity=self.meta["orientation"]*self.case.rho1*(self.h-self.path.f_at(tau)))


def prepare(case,settings,horizon):
    first,h,sign,a,meta = _prepare(case,settings)
    r = case.rho1
    tail = solve_constrained(r,a,first.z,h,horizon,settings,dense_output=True)
    calls = 0

    def rhs(t,y):
        nonlocal calls
        calls += 1
        if calls>settings.max_rhs_evaluations:
            raise NumericalError("adjugate integration exceeded its RHS budget")
        value,jac = f_and_jacobian(tail.at(t))
        A = -r*jac
        trace = np.trace(A)
        p = y[:4].reshape(2,2)
        drive = _adj(p)*(sign*r*(h-value))[None,:]
        return np.r_[(A@p).ravel(),trace*y[4:6]+drive.sum(axis=1),
                     trace*y[6:8]+abs(drive).sum(axis=1),trace]

    transport = solve_ivp(rhs,(0.,horizon),np.r_[np.eye(2).ravel(),np.zeros(5)],method=settings.method,
                          rtol=settings.rtol,atol=settings.atol,dense_output=True)
    if not transport.success:
        raise NumericalError(transport.message)
    return Pull(case,meta,tail,transport,h)


def _events(chart, times):
    z = chart.path.at(times)
    mix = chart.path.f_at(times)
    a = np.asarray(chart.case.alpha1)
    beta = chart.meta["beta"]
    forcing = chart.meta["orientation"]*chart.case.rho1*(chart.h[:,None]-mix)
    w = chart.meta["orientation"]*chart.path.sensitivity_at(times)[:,0]
    speed = chart.meta["orientation"]*(a[:,None]-chart.case.rho1*mix)
    z0 = logit(chart.case.u0)
    early_rank = (z0[0]-z0[1])*(z[0,0]-z[1,0])<0
    early_midpoint = np.sum(z0)*np.sum(z[:,0])<0
    return dict(same_sign_beta=bool(np.min(beta)>0),mixed_beta=bool(np.min(beta)<0),
                forcing_cutoffs=[_sign_brackets(times,q,2e-9) for q in forcing],
                sensitivity_crossings=[_sign_brackets(times,q,2e-9) for q in w],
                rank_crossings=_sign_brackets(times,z[0]-z[1],2e-9),
                midpoint_crossings=_sign_brackets(times,np.sum(z,axis=0),2e-9),
                pre_scan_rank_switch=bool(early_rank),pre_scan_midpoint_switch=bool(early_midpoint),
                postscan_sign_class="declining" if np.max(speed)<0 else "mixed-or-changing")


def evaluate(case,settings,horizon,samples):
    chart = prepare(case,settings,horizon)
    times = np.unique(np.r_[0.,np.geomspace(.001,horizon,samples),np.linspace(.001,horizon,samples//2)])
    event = _events(chart,times)
    controls = [edge for key in ("forcing_cutoffs","sensitivity_crossings") for group in event[key] for edge in group]
    roots = []
    for key, field in (("forcing_cutoffs", "beta_plus_logit_velocity"), ("sensitivity_crossings", "logit_sensitivity")):
        for node, brackets in enumerate(event[key]):
            for edge in brackets:
                roots.append(brentq(lambda t:chart.point(t)[field][node],*edge,xtol=5e-13))
    times = np.unique(np.r_[times[1:],roots,*(np.linspace(*edge,7) for edge in controls)])
    points = [chart.point(t) for t in times]
    useful = [point for point in points if point["signal_resolved"]]
    minima = {}
    for kind in ("raw","weighted"):
        field = kind+"_margin"
        best = min(useful,key=lambda point:point[field],default=None)
        if best is not None:
            i = np.searchsorted(times,best["tau"])
            if 0<i<len(times)-1:
                t = minimize_scalar(lambda t:chart.point(t)[field],method="bounded",
                                    bounds=(times[i-1],times[i+1]),options={"xatol":2e-10}).x
                candidate = chart.point(t)
                if candidate["signal_resolved"] and candidate[field]<best[field]:
                    best = candidate
        minima[kind+"_minimum"] = best
    beta = chart.meta["beta"]
    beta_eligible = bool(max(beta)==max(abs(beta)) and max(beta)>0.)
    return {"case":case._asdict(),**chart.meta,**event,"horizon":horizon,"eligible":beta_eligible,
            "resolved_points":len(useful),"unresolved_points":len(points)-len(useful),
            "raw_negative_points":sum(point["raw_margin"]<-2e-8 for point in useful),
            "weighted_negative_points":sum(point["weighted_margin"]<-2e-8 for point in useful),
            **minima}


def original_replay(case,tau,settings):
    chart = prepare(case,settings,tau)
    row = chart.point(tau)
    oriented = chart.meta["oriented_case"]
    r,a,z0 = case.rho1,np.asarray(oriented["alpha1"]),logit(oriented["u0"])
    total = solve_flow(r,a,z0,1.+tau,settings,sensitivities=True,dense_output=True)
    pre = total.sensitivity_at(1.)
    unreset_h = np.linalg.solve(pre[:,1:],-pre[:,0])
    tail = total.sensitivity
    original_w = tail[:,0]+tail[:,1:]@unreset_h
    p = chart.transport.sol(tau)[:4].reshape(2,2)
    q = _adj(p)
    direct = r*(q@original_w)
    defect = np.max(abs(direct-row["scaled_pull"]))

    def kernel(t,y):
        A = -r*f_and_jacobian(total.at(1.+t))[1]
        transport,L = y.reshape(2,2,2)
        return np.r_[(A@transport).ravel(),(A@L+np.eye(2)/tau).ravel()]

    independent = solve_ivp(kernel,(0.,tau),np.r_[np.eye(2).ravel(),-pre[:,1:].ravel()],
                            method=settings.method,rtol=settings.rtol,atol=settings.atol)
    if not independent.success:
        raise NumericalError(independent.message)
    pp,L=independent.y[:,-1].reshape(2,2,2)
    pulled_kernel = tau*_adj(pp)@L@chart.meta["beta"]
    kernel_defect = np.max(abs(pulled_kernel-row["scaled_pull"]))
    signal = np.max(abs(row["scaled_pull"]))
    largest_disagreement = max(defect,kernel_defect)
    raw_max = abs(np.max(row["scaled_pull"]))
    weighted_max = abs(np.max(row["scaled_weighted_pull"]))
    beta_norm = np.max(abs(chart.meta["beta"]))
    return {**row,**chart.meta,"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
            "independent_scan2_logit_defect":np.max(abs(total.at(1.)-logit(chart.meta["scan2_state"]))),
            "unreset_alpha_prime":unreset_h,"unreset_scan2_sensitivity_defect":np.max(abs(pre[:,0]+pre[:,1:]@chart.meta["alpha_prime"])),
            "unreset_logit_sensitivity":original_w,"unreset_adjugate_pull":direct,"unreset_adjugate_defect":defect,
            "kernel_adjugate_pull":pulled_kernel,"kernel_adjugate_defect":kernel_defect,
            "pull_defect_over_signal":largest_disagreement/max(signal,1e-300),
            "pull_defect_over_raw_max":largest_disagreement/max(raw_max,1e-300),
            "pull_defect_over_weighted_max":beta_norm*largest_disagreement/max(weighted_max,1e-300),
            "det_forward_direct":np.linalg.det(p),"adjugate_cancellation_scale":r*np.max(abs(q)@abs(original_w))}


def physical_taylor(case,digits):
    """Differentiate physical Taylor flows as in the C14 high-precision check."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(digits+14):
        r,tau = map(lambda value:mp.mpf(str(value)),(case.rho1,case.tau))
        a,x = (tuple(mp.mpf(str(v)) for v in pair) for pair in (case.alpha1,case.u0))
        step = mp.power(10,-(digits//3))
        scan = taylor_flow(x,r,a,1)

        def z_end(start,rate,growth,time):
            return mp.matrix([mp.log(u)-mp.log1p(-u) for u in taylor_flow(start,rate,growth,time)])

        def central(fn):
            return (fn(step)-fn(-step))/(2*step)

        def mat(columns):
            return mp.matrix([[value[i] for value in columns] for i in range(2)])

        def growth_response(start,time):
            return mat([central(lambda e:z_end(start,r,tuple(v+e*(i==j) for i,v in enumerate(a)),time))
                        for j in range(2)])

        def occupancies(index,offset):
            return tuple(u/(u+(1-u)*mp.exp(-offset*(i==index))) for i,u in enumerate(scan))

        K1 = growth_response(x,1)
        d1 = central(lambda e:z_end(x,r+e,a,1))
        h = mp.lu_solve(K1,-d1)
        raw_beta = r*h-mp.matrix(a)
        orientation = mp.sign(max(list(raw_beta),key=abs))
        beta = orientation*raw_beta
        P = mat([central(lambda e:z_end(occupancies(j,e),r,a,tau)) for j in range(2)])
        K2 = growth_response(scan,tau)
        K3 = growth_response(x,1+tau)
        d3 = central(lambda e:z_end(x,r+e,a,1+tau))
        w = orientation*(d3+K3*h)
        C = K2/tau-P*K1
        pulled = mp.lu_solve(P,r*w)
        kernel = mp.lu_solve(P,tau*C*beta)
        weighted = mp.matrix([beta[i]*pulled[i] for i in range(2)])
        determinant = mp.det(P)
        inf = lambda seq:max(map(abs,seq))
        values = dict(beta=beta,alpha_prime=orientation*h,scan2_state=[u if orientation>0 else 1-u for u in scan],
                      w=w,determinant=determinant,pulled=pulled,weighted=weighted,adjugate_pull=determinant*pulled,
                      C_kernel_pull=kernel,abs_pull_identity_defect=inf(kernel-pulled),
                      C_composition_defect=inf(C-((1+1/tau)*K2-K3)),branch_fit_defect=inf(d1+K1*h))
        return {"case":case._asdict(),"digits":digits,"finite_difference_step":mp.nstr(step,5),
                "orientation":int(orientation),**{key:mp.nstr(value,digits) if isinstance(value,mp.mpf)
                else [mp.nstr(v,digits) for v in value] for key,value in values.items()}}


def designs(seed,count):
    yield from ANCHORS
    rng = np.random.default_rng(seed)
    for i in range(count):
        base = ANCHORS[i%len(ANCHORS)]
        width = (.065,.23,.48)[(i//len(ANCHORS))%3]
        r = np.clip(base.rho1*np.exp(width*rng.normal()),.001,18.)
        a = np.asarray(base.alpha1)*(1+width*rng.normal(size=2))
        x = sigmoid(logit(base.u0)+width*rng.normal(size=2))
        if i%5==0:
            mid,contrast = rng.uniform(-2.,2.),rng.uniform(-.1,.1)
            x = sigmoid(mid+np.array([contrast,-contrast]))
            a = rng.uniform(-4.,4.,2)
            r = 10**rng.uniform(-.75,.6)
        yield AttackCase(f"pulled-{base.name}-{i:03d}",float(r),float(r+.001),tuple(a),tuple(x),base.tau)


def replay(case,tau):
    checks = []
    for settings in SETTINGS:
        try:
            checks.append(original_replay(case,tau,settings))
        except FAILURES as exc:
            checks.append(dict(method=settings.method,error=str(exc)))
    return {"case":case._asdict(),"tau":tau,"checks":checks}


def nearby(evaluate_case=evaluate,replay_case=replay,emit_row=emit):
    """Replay the 58 winner-neighborhood designs with their original adaptive order."""
    rng = np.random.default_rng(NEARBY_SEED)
    axes = np.eye(5)
    ranked = []
    counts = Counter(unresolved_orbits=0)
    for base in NEARBY_ANCHORS:
        anchor = np.r_[np.log(base.rho1),base.alpha1,logit(base.u0)]
        current, minimum = anchor.copy(), 1.
        a0,a1 = base.alpha1
        width = np.r_[.27,max(abs(a0)*.12,.08),max(abs(a1)*.25,.08),.36,.36]
        for index in range(29):
            if index==0:
                proposal = anchor
            elif index<=10:
                direction = -1 if index%2 else 1
                proposal = anchor+direction*width*axes[(index-1)//2]
            else:
                spread = 1.2*np.exp(-.07*(index-11))
                proposal = current+spread*width*rng.normal(size=5)
            r = float(np.exp(proposal[0]))
            case = base._replace(name=f"{base.name}-n{index:02d}",rho1=r,rho2=r+.001,
                                 alpha1=tuple(proposal[1:3]),u0=tuple(sigmoid(proposal[3:])))
            counts["attempts"] += 1
            try:
                row = evaluate_case(case,SETTINGS[0],NEARBY_HORIZON,NEARBY_SAMPLES)
            except FAILURES as issue:
                counts["unresolved_orbits"] += 1
                emit_row(dict(stage="near unresolved",case=case._asdict(),error=str(issue)))
                continue
            emit_row(dict(stage="near scout",**row))
            for key in ("resolved_points","unresolved_points","raw_negative_points","weighted_negative_points"):
                counts[key] += row[key]
            raw, weighted = row["raw_minimum"],row["weighted_minimum"]
            if raw and weighted:
                value = min(raw["raw_margin"],weighted["weighted_margin"])
                if value<minimum:
                    current,minimum = proposal,value
                ranked.append((case,row))

    selections = {}
    for kind in ("raw","weighted"):
        field,metric = kind+"_minimum",kind+"_margin"
        for sign in (1,-1):
            candidates = ((case,row) for case,row in ranked if row["orientation"]==sign)
            winner = min(candidates,key=lambda pair:pair[1][field][metric],default=None)
            if winner is not None:
                case,row = winner
                tau = row[field]["tau"]
                selections.setdefault((case.name,round(tau,7)),(case,tau,[]))[2].append(kind)
    for case,tau,labels in selections.values():
        emit_row(dict(stage="near replay",case=case._asdict(),tau=tau,selection=labels,
                      replays=replay_case(case,tau)["checks"]))
    emit_row(dict(stage="near summary",seed=NEARBY_SEED,horizon=NEARBY_HORIZON,samples=NEARBY_SAMPLES,counts=counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=70)
    parser.add_argument("--samples",type=int,default=68)
    parser.add_argument("--horizon",type=float,default=6.)
    parser.add_argument("--seed",type=int,default=20261231)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case",action="append",help="replay an original AttackCase at its exact tau")
    mode.add_argument("--nearby",action="store_true",help="reproduce the fixed 58-case winner-neighborhood campaign")
    parser.add_argument("--digits",type=int,nargs="+",help="physical Taylor replay for explicit cases")
    args = parser.parse_args()
    if not (0<=args.count<=180 and 24<=args.samples<=160 and .05<=args.horizon<=20.):
        parser.error("invalid bounded search controls")
    if args.digits and (not args.case or min(args.digits)<30):
        parser.error("Taylor replay requires an explicit case and at least 30 digits")

    if args.nearby:
        nearby()
        return
    if args.case:
        for text in args.case:
            case = AttackCase(**json.loads(text,parse_float=str)) if args.digits else AttackCase(**json.loads(text))
            if args.digits:
                for digits in args.digits:
                    emit(dict(stage="physical Taylor replay",**physical_taylor(case,digits)))
            else:
                emit(dict(stage="replay",**replay(case,case.tau)))
        return
    results,counts = [],Counter()
    for case in designs(args.seed,args.count):
        counts["attempts"] += 1
        try:
            row = evaluate(case,SETTINGS[0],args.horizon,args.samples)
        except FAILURES as exc:
            counts["numerically unresolved"] += 1
            emit(dict(stage="unresolved",case=case._asdict(),error=str(exc)))
            continue
        counts["qualified orbits"] += bool(row["eligible"] and row["resolved_points"])
        counts["original eligible"] += bool(row["orientation"]>0 and row["eligible"] and row["resolved_points"])
        counts["reflected eligible"] += bool(row["orientation"]<0 and row["eligible"] and row["resolved_points"])
        for key in ("resolved_points","unresolved_points","raw_negative_points","weighted_negative_points"):
            counts[key] += row[key]
        for key in ("same_sign_beta","mixed_beta","forcing_cutoffs","rank_crossings","midpoint_crossings","sensitivity_crossings"):
            value = row[key]
            counts[key] += any(value) if isinstance(value,list) else bool(value)
        emit(dict(stage="scout",**row))
        results.append((case,row))
    selections={}
    for tag in ("raw","weighted"):
        field = tag+"_minimum"
        eligible = [(case,row) for case,row in results if row["eligible"] and row[field] is not None]
        for case,row in sorted(eligible,key=lambda cr:cr[1][field][tag+"_margin"])[:2]:
            tau = row[field]["tau"]
            selections.setdefault((case,tau),[]).append(tag)
    for (case,tau),labels in selections.items():
        emit(dict(stage="replay",selection=labels,**replay(case,tau)))
    emit(dict(stage="summary",counts=counts))


if __name__=="__main__":
    main()
