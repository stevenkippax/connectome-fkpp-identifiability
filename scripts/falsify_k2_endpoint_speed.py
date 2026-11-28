"""Test the terminal maximum logit decline speeds for fixed-endpoint fits.

For rates r < s and growth vectors a and b, define h = r * (b-a) / (s-r) - a.
The proposed strict ordering is max(h) > max(w_r) > max(w_s), where w_r and
w_s are the two decline-speed vectors at the shared second scan.
"""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_fixed_endpoint_cone import _branch, designs
from falsify_k2_flow import branch_derivative, f, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_initial_clock_operator import AUTO, FAILS, barrier_designs
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_phase_clock import _solve
from falsify_k2_two_rho import emit


CONTROLS = (
    AttackCase("rebound-.2",.2,.201,(-25.,-4.),(.9997,.91),1.),
    AttackCase("rebound-.02",.02,.021,(-25.,-4.),(.9997,.91),1.),
    AttackCase("high-wall-tied",.8,.801,(-7.99407564136472,0.),(.95,.995),1.),
    AttackCase("strong-variance-flip",.9093681432957165,.9103681432957165,
               (-15.13480614981772,14.357632130780372),(.9996647327247125,.9999898194435491),1.),
    AttackCase("near-contact",.0015,.0025,(-9.023454925382604,-8.995415605647876),
               (.9997026353970307,.9998909739537403),1.),
)
SPEED_FLOOR = 2e-8
INPUT_WALL = 1e-5
STUDY_FLOOR = 1e-8


def quantify(r, s, a, b, z0, z1):
    x0 = sigmoid(z0)
    p0 = x0*(1.-x0)
    Lx0 = x0-x0[::-1]
    w0r, w0s = r*f(z0)-a, s*f(z0)-b
    w1r, w1s = r*f(z1)-a, s*f(z1)-b
    hat = r*(b-a)/(s-r)-a
    m_r, m_s, m_hat = map(max,(w1r,w1s,hat))
    k = int(np.argmax(hat))
    initial_state_box = bool(np.all((x0>=INPUT_WALL)&(x0<=1.-INPUT_WALL)))
    initial_speeds = np.array([np.linalg.norm(r*Lx0-a*p0),np.linalg.norm(s*Lx0-b*p0)])
    separations = abs(x0[0]-x0[1])+np.array([abs(a[0]-a[1]),abs(b[0]-b[1])])
    relative_margin = (m_r-m_s)/max(m_r,m_s) if max(m_r,m_s)>0. else None
    terminal_tie = min(abs(np.diff(w1r)[0])/m_r,abs(np.diff(w1s)[0])/m_s) if min(m_r,m_s)>0. else None
    return {"w0r":w0r,"w0s":w0s,"w1r":w1r,"w1s":w1s,"hat":hat,"M_r":m_r,"M_s":m_s,
            "M_hat":m_hat,"M_r_minus_M_s":m_r-m_s,"relative_M_r_minus_M_s":relative_margin,
            "scaled_order_margin":(m_r-m_s)/(s-r),
            "M_hat_minus_M_r":m_hat-m_r,"M_hat_minus_M_s":m_hat-m_s,
            "hat_active":k,"hat_active_rhs":w1r[k]-hat[k],"all_rhs":w1r-hat,
            "active_r":int(np.argmax(w1r)),"active_s":int(np.argmax(w1s)),
            "terminal_speed_tie_relative":terminal_tie,
            "initial_state_box":initial_state_box,"physical_initial_speeds":initial_speeds,
            "initial_nonhomogeneity_margins":separations,
            "qualified":bool(initial_state_box and min(initial_speeds)>=STUDY_FLOOR
                             and min(separations)>=STUDY_FLOOR
                             and min(*w0r,*w0s,*w1r,*w1s,*hat)>SPEED_FLOOR
                             and np.max(abs(a))<=50. and np.max(abs(b))<=50.
                             and .001<=r<s<=1000.)}


def anchor(case):
    r, a,z0 = case.rho1,np.asarray(case.alpha1),logit(case.u0)
    start_w = r*f(z0)-a
    if min(start_w)<SPEED_FLOOR:
        return None
    flow = solve_flow(r,a,z0,1.,AUTO,sensitivities=True)
    speed = r*flow.f-a
    if min(speed)<SPEED_FLOOR:
        return None
    h = branch_derivative(flow)
    tangent = flow.f-h
    i = np.argmax(speed)
    return {"case":case,"a":a,"z0":z0,"z1":flow.z,"h":h,"terminal_w":speed,
            "terminal_slope":tangent,"active_slope":tangent[i],
            "tied_eligible_slope":max(tangent[speed>=.95*max(speed)]),
            "tie":abs(np.diff(speed)[0])/max(speed)}


def direct_finite(item, mode=AUTO):
    case, a,z0,z1 = [item[key] for key in ("case","a","z0","z1")]
    r = case.rho1
    for fraction in (.01,.1,.35,1.,3.):
        s = r*(1.+fraction)
        try:
            shot = shoot_alpha(s,z0,z1,a+(s-r)*item["h"],mode,match_tol=8e-12)
        except FAILS:
            continue
        out=quantify(r,s,a,shot.alpha,z0,z1)
        if out["qualified"]:
            yield {"name":case.name,"u0":case.u0,"target":sigmoid(z1),"r":r,"s":s,"a":a,"b":shot.alpha,**out}


def full_transit(case, samples):
    rates = np.geomspace(case["lo"],case["hi"],samples)
    points,_ = _branch(case,rates)
    z0,z1 = logit(case["start"]),logit(case["target"])
    good = [p for p in points if min(-np.asarray(p["initial_velocity"]))>SPEED_FLOOR and max(abs(p["alpha"]))<50.]
    out = []
    for i, left in enumerate(good):
        for right in good[i+1:]:
            r,s = left["rho"],right["rho"]
            a,b = left["alpha"],right["alpha"]
            row=quantify(r,s,a,b,z0,z1)
            if row["qualified"]:
                out.append({"name":case["name"],"u0":case["start"],"target":case["target"],
                            "r":r,"s":s,"a":a,"b":b,**row})
    return out


def replay(row,settings):
    r,s = row["r"],row["s"]
    x, target = np.asarray(row["u0"]),np.asarray(row["target"])
    z0,z1 = logit(x),logit(target)
    values = []
    for rate, guess in ((r,row["a"]),(s,row["b"])):
        shot = shoot_alpha(rate,z0,z1,guess,settings,match_tol=8e-12)
        a = shot.alpha
        original = solve_flow(rate,a,z0,1.,settings,dense_output=True)
        physical = _solve(rate,a,x,1.,settings,dense=True)[0]
        p_end = physical.y[:,-1]
        p_end_mobility = p_end*(1-p_end)
        if not np.all((p_end_mobility>1e-10)&(p_end>0)&(p_end<1)):
            raise ValueError("physical endpoint mobility below replay floor")
        path = physical.sol(np.linspace(0.,1.,201))
        speed = rate*(path-path[::-1])/(path*(1-path))-a[:,None]
        values.append((a,original.z,p_end,rate*f(logit(p_end))-a,np.min(speed),
                       np.linalg.norm(p_end-target,np.inf),np.max(abs(original.z-z1))))
    a,b = values[0][0],values[1][0]
    out=quantify(r,s,a,b,z0,z1)
    return {"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,"a":a,"b":b,**out,
            "physical_terminal_speeds":[v[3] for v in values],
            "physical_max_margin":max(values[0][3])-max(values[1][3]),
            "all_physical_sampled_min_w":[v[4] for v in values],
            "physical_scan_mismatches":[v[5] for v in values],
            "logit_scan_mismatches":[v[6] for v in values]}


def endpoint_tie_cases(seed,count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        r = 10**rng.uniform(-2.,.35)
        if i%3==0:
            x = np.array([.9997,rng.uniform(.80,.96)])
        elif i%3==1:
            x = np.array([1.-10**rng.uniform(-4.7,-1.3),rng.uniform(.58,.995)])
        else:
            x = rng.uniform(.04,.96,2)
        z = logit(x)
        speed = 10**rng.uniform(-.3,1.4)
        initial = r*f(z)
        # Hold the second initial speed and vary the first until the terminal
        # speeds tie along an actual autonomous, strictly declining orbit.
        low,high = max(SPEED_FLOOR,initial[0]-50.),min(42.,initial[0]+50.)
        a1 = initial[1]-speed
        if high<=low or abs(a1)>50.:
            continue

        def diff(w):
            a = np.array([initial[0]-w,a1])
            end = solve_flow(r,a,z,1.,AUTO).f
            return np.diff(r*end-a)[0]

        try:
            if diff(low)*diff(high)>=0:
                continue
            w = brentq(diff,low,high,xtol=3e-11)
            a = np.array([initial[0]-w,a1])
        except FAILS:
            continue
        yield AttackCase(f"terminal-tie-{i:03d}",r,r+.001,tuple(a),tuple(x),1.)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=160)
    parser.add_argument("--samples",type=int,default=14)
    parser.add_argument("--ties",type=int,default=36)
    parser.add_argument("--seed",type=int,default=20261231)
    parser.add_argument("--archive",type=int,default=0,help="fixed-endpoint continuation families, in existing seeded ordering")
    parser.add_argument("--case",action="append",default=[],help="exact base AttackCase JSON")
    args=parser.parse_args()
    counts=Counter()
    cases = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else [
        *CONTROLS,*barrier_designs(args.seed,args.count),*endpoint_tie_cases(args.seed,args.ties)]
    local = []
    for case in cases:
        counts["local attempted"] += 1
        try:
            data = anchor(case)
        except FAILS:
            continue
        if data is None:
            continue
        counts["local accepted"] += 1
        counts["positive active terminal slope"] += data["active_slope"]>1e-7
        counts["positive contender terminal slope"] += data["tied_eligible_slope"]>1e-7
        local.append(data)
    finite=[]
    for case in local:
        finite.extend(direct_finite(case))
    if args.archive:
        for i, case in enumerate(designs(args.seed,args.archive)):
            if i>=args.archive:
                break
            counts["archive families attempted"] += 1
            rows=full_transit(case,args.samples)
            counts["archive families qualified"] += bool(rows)
            finite.extend(rows)
    counts["finite pairs qualified"] = len(finite)
    counts["finite families qualified"] = len({row["name"] for row in finite})
    counts["terminal active switches"] = sum(row["active_r"]!=row["active_s"] for row in finite)
    counts["near terminal speed ties"] = sum(row["terminal_speed_tie_relative"]<.01 for row in finite)
    counts["failed strict link: M_hat > M_r"] = sum(row["M_hat_minus_M_r"]<=0. for row in finite)
    counts["failed strict link: M_r > M_s"] = sum(row["M_r_minus_M_s"]<=0. for row in finite)
    counts["negative hat-to-lower-rate margin"] = sum(row["M_hat_minus_M_r"] < -1e-8 for row in finite)
    counts["negative terminal margin"] = sum(row["M_r_minus_M_s"] < -1e-8 for row in finite)
    counts["positive active K_s hhat derivative"] = sum(row["hat_active_rhs"] > 1e-8 for row in finite)
    emit({"stage":"summary","counts":dict(counts),
          "min_link_margins":{key:min((row[key] for row in finite),default=None)
                              for key in ("M_hat_minus_M_r","M_r_minus_M_s")},
          "qualification_floors":{"initial_wall":INPUT_WALL,"physical_initial_speed":STUDY_FLOOR,
                                 "initial_nonhomogeneity":STUDY_FLOOR,"resolved_positive_logit_speed_and_hat":SPEED_FLOOR}})
    if not finite:
        return
    if local:
        for key in ("active_slope","tied_eligible_slope"):
            value=max(local,key=lambda d:d[key])
            emit({"stage":"local-slope","metric":key,**{**value,"case":value["case"]._asdict()}})
    choices={}
    for label, selected, order in (
        ("max-speed-margin",finite,lambda row:row["M_r_minus_M_s"]),
        ("hat-to-lower-rate-margin",finite,lambda row:row["M_hat_minus_M_r"]),
        ("relative-speed-margin",finite,lambda row:row["relative_M_r_minus_M_s"]),
        ("largest-active-rhs",finite,lambda row:-row["hat_active_rhs"]),
        ("switched-active",[row for row in finite if row["active_r"]!=row["active_s"]],lambda row:row["M_r_minus_M_s"]),
        ("near-speed-tie",[row for row in finite if row["terminal_speed_tie_relative"]<.01],
         lambda row:row["relative_M_r_minus_M_s"]),
    ):
        for row in sorted(selected,key=order)[:2]:
            choices.setdefault((row["name"],row["r"],row["s"]),(row,[]))[1].append(label)
    for row,labels in choices.values():
        emit({"stage":"finalist","labels":labels,"row":row})
        for settings in SETTINGS:
            try:
                emit({"stage":"replay","name":row["name"],"r":row["r"],"s":row["s"],**replay(row,settings)})
            except FAILS as error:
                emit({"stage":"replay-error","name":row["name"],"method":settings.method,"error":str(error)})


if __name__=="__main__":
    main()
