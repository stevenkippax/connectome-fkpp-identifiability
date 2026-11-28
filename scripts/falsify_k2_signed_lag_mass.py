"""Maximize negative constant-weight clock mass on genuine first positive-gap returns."""

import argparse
from collections import Counter
import json

import numpy as np

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import audit, perturb
from falsify_k2_flow import f, logit, sigmoid, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_ratio_clock import _fixed_scan2
from falsify_k2_two_rho import emit


SEEDS = (
    AttackCase("b209dd2-decimal",.012,.013,(-1.95,1.95),(.86,.99684),10.),
    AttackCase("precise-negative-finite",.012820710701495656,.012830710701495656,
               (-1.9524685276489826,1.953482147984981),(.8596830461896148,.9968425757015177),10.),
    AttackCase("precise-negative-wider-gap",.012820710701495656,.012920710701495655,
               (-1.9524685276489826,1.953482147984981),(.8596830461896148,.9968425757015177),10.),
)


def inverse_anchor(case):
    orbit=solve_flow(case.rho1,case.alpha1,logit(case.u0),1.,SETTINGS[0])
    velocity=np.asarray(case.alpha1)-case.rho1*orbit.f
    if max(velocity)>=0:
        raise ValueError("inverse design anchor must decrease at scan 2")
    return orbit.z,velocity


def inverse_case(anchor, values, offset, name):
    r=anchor.rho1*np.exp(offset[0])
    s=r+(anchor.rho2-anchor.rho1)*np.exp(offset[1])
    q,velocity=values
    target=sigmoid(q+offset[2:4])
    direction=target*(1-target)*velocity*np.exp(offset[4:])/r
    return _fixed_scan2(name,r,s,target,direction,anchor.tau)


def signed_mass(row):
    if row["status"]!="qualified positive loop":
        return None
    clock=row["t17_clock"]
    event=row["first_return"]
    pieces=clock.get("signed_pieces")
    if pieces is None:
        if row["t17_negative_points"] and row["t17_negative_points"]<row["resolved_density_points"]:
            return None
        pieces=[{"q_interval":row["loop_interval"],"integral":clock["integrated_density"],
                 "quadrature_error":clock["quadrature_error"]}]
    positive=sum(max(0.,part["integral"]) for part in pieces)
    negative=max(0.,-sum(min(0.,part["integral"]) for part in pieces))
    net=positive-negative
    total_abs=positive+negative
    split_defect=net-clock["integrated_density"]
    quadrature_error=sum(part["quadrature_error"] for part in pieces)
    error=quadrature_error+abs(split_defect)
    if total_abs<=1e-10 or abs(split_defect)>max(2e-11,20*quadrature_error,2e-7*total_abs):
        return None
    if abs(clock["lag_defect"])>max(2e-10,2e-6*total_abs,30*error):
        return None
    negative_intervals=[part["q_interval"] for part in pieces if part["integral"]<0]
    q_return,q_top=row["loop_interval"]
    if negative_intervals:
        q_edge=negative_intervals[0][0]
        distance=(q_edge-q_return)/(q_top-q_return)
        leading_mass=sum(part["integral"] for part in pieces if part["q_interval"][1]<=q_edge)
    else:
        q_edge=distance=leading_mass=None
    sign=("negative" if event["clock_lag_bounds"][1]<0 else "positive" if event["clock_lag_bounds"][0]>0
          else "unresolved")
    return {"positive":positive,"negative_magnitude":negative,"negative_to_positive":negative/positive if positive>0 else None,
            "negative_fraction_total":negative/total_abs,"signed_integral":net,"split_defect":split_defect,
            "quadrature_error_with_split":error,"resolved_negative_mass":bool(negative>max(2e-12,16*error)),
            "signed_pieces":pieces,"density_root_brackets":row["t17_sign_brackets"],"loop_interval":row["loop_interval"],
            "negative_zone_low":q_edge,"relative_return_to_negative_zone_distance":distance,
            "positive_mass_next_to_return":leading_mass,
            "first_return":event,"lag_sign":sign,"corrected_lag":clock["corrected_lag"],
            "lag_defect":clock["lag_defect"],"top_lag":clock["top_lag"],"boundary_correction":clock["boundary_correction"],
            "original_scan_2_defect":row["scan2"]["original_fit_defect"],"alpha2":row["alpha2"],
            "delta":row["delta"],"normalized_u0":row["normalized_u0"]}


def evaluate(case,settings,samples):
    row=audit(case,settings,samples,refine=True,endpoints=True,require_variance=False,probe_near_scan=True)
    mass=signed_mass(row)
    return {"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
            "status":row["status"] if row["status"]!="qualified positive loop" or mass else "unresolved signed integral",
            "mass":mass}


def dual(case,samples):
    checks=[]
    for settings in SETTINGS:
        try:
            checks.append(evaluate(case,settings,samples))
        except FAILURES as problem:
            checks.append({"method":settings.method,"status":"replay error","error":str(problem),"mass":None})
    a,b=(row["mass"] for row in checks)
    matched=False
    if a and b:
        ea,eb=a["first_return"],b["first_return"]
        pieces=(a["signed_pieces"],b["signed_pieces"])
        common_q=max(2e-10,5e-5*(a["loop_interval"][1]-a["loop_interval"][0]))
        matched=(_solver_agreement(ea,eb) and len(pieces[0])==len(pieces[1]) and all(
            np.sign(left["integral"])==np.sign(right["integral"])
            and max(abs(x-y) for x,y in zip(left["q_interval"],right["q_interval"]))<common_q
            and abs(left["integral"]-right["integral"])<max(3e-10,2e-4*abs(left["integral"]))
            for left,right in zip(*pieces)))
    positive=bool(matched and a["lag_sign"]==b["lag_sign"]=="positive")
    negative=bool(matched and a["lag_sign"]==b["lag_sign"]=="negative")
    return {"case":case._asdict(),"checks":checks,"verified_signed_mass":bool(matched),
            "verified_positive_lag":positive,"verified_negative_lag":negative,
            "verified_negative_piece":bool(matched and a["resolved_negative_mass"] and b["resolved_negative_mass"])}


def run(seed,count,tune,samples,finalists,horizon):
    rng=np.random.default_rng(seed)
    seeds=tuple(case._replace(tau=horizon) for case in SEEDS)
    seen=set()
    counts,pool=Counter(),[]

    def collect(case,origin):
        key=(case.rho1,case.rho2,*case.alpha1,*case.u0,case.tau)
        if key in seen: return
        seen.add(key)
        counts["distinct originals"]+=1
        try:
            record=evaluate(case,SETTINGS[0],samples)
        except FAILURES as problem:
            record={"method":"DOP853","status":"scout error","error":str(problem),"mass":None}
        mass=record["mass"]
        counts[record["status"]]+=1
        if mass:
            pool.append((case,mass))
            counts["negative mass resolved"]+=mass["resolved_negative_mass"]
            counts["observed nonpositive lag"]+=mass["first_return"]["clock_lag"]<=0
            counts["negative bounds"]+=mass["lag_sign"]=="negative"
            counts["unresolved lag bounds"]+=mass["lag_sign"]=="unresolved"
        emit({"kind":"scout","origin":origin,"case":case._asdict(),**record})

    cached={}
    def inverse(case,offset,name):
        if case not in cached:
            cached[case]=inverse_anchor(case)
        return inverse_case(case,cached[case],offset,name)

    for case in seeds:
        collect(case,"named")
    # Near-fixed scan-2 node-1 speeds independently shift the geometric endpoint.
    for index in range(count):
        source=seeds[index%len(seeds)]
        name=f"lag-mass-near-{index:04d}"
        try:
            if index<24:
                offset=np.zeros(6)
                coordinate=(5,3,4,2)[index//6]
                offset[coordinate]=(-1 if (index//3)%2==0 else 1)*(.025,.06,.13,.19)[index//6]
                case=inverse(source,offset,name)
                origin="scan-2 inverse velocity or state ray"
            elif index%3:
                width=(.12,.24,.47,.72)[(index//3)%4]
                offset=rng.normal(size=6)*width*np.array([.45,1.25,.24,.65,.18,.65])
                case=inverse(source,offset,name)
                origin="inverse scan-2"
            else:
                width=(.12,.25,.42,.67)[(index//3)%4]
                case=perturb(source,rng.normal(size=6)*width*np.array([.5,1.,.09,.09,.20,.30]),name)
                origin="raw neighborhood"
            collect(case,origin)
        except FAILURES:
            counts["inverse construction errors"]+=1
    for index in range(tune):
        negative=[item for item in pool if item[1]["resolved_negative_mass"]]
        if index%4==3:
            key=lambda item:item[1]["relative_return_to_negative_zone_distance"]
            origin="move phase return toward negative zone"
        else:
            key=lambda item:-item[1]["negative_fraction_total"]
            origin="increase negative-to-positive mass"
        choices=sorted(negative,key=key)[:6]
        source=choices[int(rng.integers(len(choices)))][0] if choices else seeds[index%len(seeds)]
        width=float(10**rng.uniform(-2.,-.35))
        name=f"lag-mass-tune-{index:04d}"
        try:
            if index%5:
                offset=rng.normal(size=6)*width*np.array([.44,.8,.18,.50,.18,.65])
                if index%4==3:
                    offset[[0,1,2,4]]*=.35
                case=inverse(source,offset,name)
            else:
                case=perturb(source,rng.normal(size=6)*width*np.array([.5,.9,.07,.07,.19,.32]),name)
            collect(case,origin)
        except FAILURES:
            counts["inverse construction errors"]+=1

    picks={}
    negatives=[item for item in pool if item[1]["resolved_negative_mass"]]
    for label, items, sort_key in (
        ("strongest negative-to-positive mass",negatives,lambda item:-item[1]["negative_fraction_total"]),
        ("closest return to negative zone",negatives,lambda item:item[1]["relative_return_to_negative_zone_distance"]),
        ("lowest observed lag",pool,lambda item:item[1]["first_return"]["clock_lag"]),
    ):
        for case,mass in sorted(items,key=sort_key)[:finalists]:
            picks.setdefault(case.name,(case,mass,[]))[2].append(label)
    for case,mass,labels in picks.values():
        controls=dual(case,max(150,2*samples))
        counts["confirmed signed decompositions"]+=controls["verified_signed_mass"]
        counts["confirmed negative lag"]+=controls["verified_negative_lag"]
        emit({"kind":"replay","selection":labels,"scout_mass":mass,**controls})
    best=max(negatives,key=lambda pair:pair[1]["negative_fraction_total"],default=None)
    emit({"kind":"summary","seed":seed,"counts":counts,
          "best_ratio":best[1]["negative_to_positive"] if best else None,
          "lowest_observed_lag":min((item[1]["first_return"]["clock_lag"] for item in pool),default=None)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20261225)
    parser.add_argument("--count",type=int,default=180)
    parser.add_argument("--tune",type=int,default=90)
    parser.add_argument("--samples",type=int,default=64)
    parser.add_argument("--finalists",type=int,default=2)
    parser.add_argument("--horizon",type=float,default=12.)
    parser.add_argument("--case",help="dual original-refit replay of one AttackCase JSON")
    args=parser.parse_args()
    if min(args.count,args.tune,args.finalists)<0 or args.samples<32 or not 4<=args.horizon<=32:
        parser.error("invalid search budget or horizon")
    if args.case:
        emit({"kind":"replay",**dual(AttackCase(**json.loads(args.case)),max(120,args.samples))})
    else:
        run(args.seed,args.count,args.tune,args.samples,args.finalists,args.horizon)


if __name__=="__main__":
    main()
