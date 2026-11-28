"""Test the T27 initial-clock adjoint on admissible autonomous wall transits."""

import argparse
from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, branch_derivative, f, f_and_jacobian, logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_initial_clock_operator import AUTO, FAILS, SETTINGS, diagnose
from falsify_k2_level_continuation import _sign_brackets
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point",nargs=5,type=float,metavar=("L","DELTA","RHO","FRACTION","SKEW"))
    parser.add_argument("--count",type=int,default=128)
    parser.add_argument("--tune",type=int,default=42)
    parser.add_argument("--seed",type=int,default=20261231)
    args = parser.parse_args()
    if not (0<=args.count<=10000 and 0<=args.tune<=1000):
        parser.error("invalid search budget")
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
