"""Minimize the larger restarted clock bound on local T17 loop charts."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import differential_evolution

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import audit, perturb
from falsify_k2_clock_warp import NEGATIVE, SECOND, diagnose
from falsify_k2_flow import NumericalError, f, logit, sigmoid_prime, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_two_rho import emit


ARCHIVED_MINIMUM = AttackCase("density-near-0159", .11365591395718758, .1426742504844557,
                            (-4.91504841880277,2.175280792229332), (.0018791648045122064,.012743431767816497), 8.)
ANCHORS = (NEGATIVE, SECOND, ARCHIVED_MINIMUM)
LOG_BOX = np.array([.18,.32,.105,.12,.27,.26])
SIGN_FLOOR = 1e-9


def _key(case):
    return case.rho1,case.rho2,tuple(case.alpha1),tuple(case.u0),case.tau


def _restart_stratum(case, row, settings):
    """Recover the selected rival forcing at its original synchronous restart."""
    r,s = case.rho1,case.rho2
    original_a,original_b = map(np.asarray,(case.alpha1,row["alpha2"]))
    raw_delta = r/s*original_b-original_a
    direction = -1 if np.max(raw_delta)<0. else 1
    order = np.argsort(-direction*raw_delta)
    a,b,delta = (direction*value[order] for value in (original_a,original_b,raw_delta))
    time = row["restart"]["time"]
    rival = solve_flow(s,original_b,logit(case.u0),1.+time,settings,dense_output=True)

    def quantities(z):
        z = direction*z[order]
        mixing = f(z)
        base,velocity = a-r*mixing,b-s*mixing
        g = delta+(1-r/s)*velocity
        orientation = delta[1]*base[0]-delta[0]*base[1]
        return g,orientation,sigmoid_prime(z)

    scan_g,_,scan_p = quantities(rival.at(1.))
    restart_g,restart_w,_ = quantities(rival.z)
    node = int(restart_w > 0.)
    return {"scan2_g_v":scan_g,"scan2_variance_gap":float(scan_p[0]-scan_p[1]),
            "restart_g_v":restart_g,"restart_W_A_v":float(restart_w),
            "restart_g_active_node":node,"restart_g_active":float(restart_g[node]),
            "active_negative":bool(restart_g[node]<-SIGN_FLOOR),"node1_negative":bool(restart_g[1]<-SIGN_FLOOR)}


def evaluate(case, settings, samples):
    row = diagnose(case,settings,samples)
    event,restart = row["event"],row["restart"]
    if event["clock_lag_bounds"][0] <= 0.:
        return {**row,"status":"positive lag unresolved"}
    if restart is None or not 0 < restart["time"] < min(event["t_u"],event["t_v"]):
        return {**row,"status":"ordered synchronous restart missing"}
    values = _restart_stratum(case,row,settings)
    if values["scan2_variance_gap"]<=SIGN_FLOOR or values["scan2_g_v"][1]>=-SIGN_FLOOR:
        return {**row,**values,"status":"outside T17 scan variance and forcing guards"}
    return {**row,**values,"status":"qualified restart",
            "restart_ratio":restart["best_bound"]/event["clock_lag"],
            "both_full_negative":max(row["u"]["bound"],row["v"]["bound"])<0.}


def _replay(case, scout, samples):
    checks = []
    density_checks = []
    for settings in SETTINGS:
        try:
            row = evaluate(case,settings,max(192,2*samples))
            if row["status"] == "qualified restart":
                dense = audit(case,settings,max(96,samples))
                density_checks.append({"method":settings.method,"status":dense["status"],
                                       "interior_y_range":dense.get("interior_y_range"),
                                       "agrees_on_first_return":_solver_agreement(dense["first_return"],row["event"])
                                           if "first_return" in dense else False})
            checks.append(row)
        except FAILURES as exc:
            checks.append({"status":"verification error","method":settings.method,"error":str(exc)})
    agree = (all(row["status"]=="qualified restart" for row in checks)
             and _solver_agreement(checks[0]["event"],checks[1]["event"])
             and all(_solver_agreement(row["event"],scout["event"]) for row in checks)
             and max(abs(checks[0]["restart"][key]-checks[1]["restart"][key]) for key in ("time","node0_gap")) < 5e-7
             and all(row["status"]=="qualified positive loop" and row["agrees_on_first_return"] for row in density_checks)
             and len(density_checks)==2)
    ratio_range = None
    if agree:
        bounds = []
        for key in ("u","v"):
            low = min(row["restart"][key]["bound"]-row["restart"][key]["quadrature_difference"] for row in checks)
            high = max(row["restart"][key]["bound"]+row["restart"][key]["quadrature_difference"] for row in checks)
            bounds.append((low,high))
        lag_low = min(row["event"]["clock_lag_bounds"][0] for row in checks)
        lag_high = max(row["event"]["clock_lag_bounds"][1] for row in checks)
        extrema = [x/y for x in map(max,zip(*bounds)) for y in (lag_low,lag_high)]
        ratio_range = [min(extrema),max(extrema)]
    return {"case":case._asdict(),"verified_loop_and_restart":bool(agree),"results":checks,"phase_audits":density_checks,
            "verified_ratio_envelope":ratio_range,
            "verified_nonpositive_max":bool(agree and ratio_range[-1]<=0.),
            "verified_active_negative":bool(agree and all(row["active_negative"] for row in checks))}


def search(args, anchors):
    rng = np.random.default_rng(args.seed)
    counts = Counter()
    rows, seen, reviewed = [], {}, {}
    extent = args.width*LOG_BOX

    def verify(case,row,reasons):
        key = _key(case)
        if key not in reviewed:
            result = _replay(case,row,args.samples)
            reviewed[key] = result
            emit({"stage":"replay","reasons":reasons,**result})
        return reviewed[key]

    def collect(anchor, position):
        case = (anchor if not np.any(position) else
                perturb(anchor,extent*np.clip(position,-1,1),f"warp-{anchor.name}-{len(seen):04d}"))
        key = _key(case)
        if key in seen:
            return seen[key]
        counts["evaluated"] += 1
        try:
            row = evaluate(case,SETTINGS[0],args.samples)
        except FAILURES as exc:
            row = {"case":case._asdict(),"status":"solver or orbit screen","error":str(exc)}
        seen[key] = row
        counts[row["status"]] += 1
        if row["status"] == "qualified restart":
            counts["active_negative"] += row["active_negative"]
            counts["node1_negative"] += row["node1_negative"]
            counts["both_full_negative"] += row["both_full_negative"]
            counts["negative_restarted_piece"] += any(row["restart"][node]["negative_part"]<0. for node in ("u","v"))
            counts["both_restarted_nonpositive"] += row["restart_ratio"]<=0.
            rows.append((row["restart_ratio"],case,row,anchor.name,position))
        emit({"stage":"scout","anchor":anchor.name,"offset":extent*position,**row})
        if row["status"]=="qualified restart" and row["restart_ratio"]<=0. and counts["both_restarted_nonpositive"]<=2:
            verify(case,row,["nonpositive candidate"])
        return row

    for anchor in anchors:
        collect(anchor,np.zeros(6))
        for i in range(args.probes):
            if i<12:
                position = .45*np.eye(6)[i//2]*(1 if i%2 else -1)
            else:
                position = rng.uniform(-1.,1.,6)*(.4 if i%2 else 1.)
            collect(anchor,position)
        if not args.generations:
            continue
        strata = ("global","active-negative") if anchor.name == NEGATIVE.name else ("global",)
        for goal in strata:
            pool = sorted((item for item in rows if item[3]==anchor.name
                           and (goal=="global" or item[2]["active_negative"])),key=lambda item:item[0])
            start = rng.uniform(-1.,1.,size=(6*args.population,6))
            if pool:
                for i,item in enumerate(pool[:len(start)//3]):
                    start[i] = item[4]
            else:
                start[0] = 0.

            def objective(point):
                result = collect(anchor,point)
                if result["status"]!="qualified restart":
                    return 3.
                if goal=="active-negative" and not result["active_negative"]:
                    return 1.5+.4*np.tanh(max(0.,result["restart_g_active"])/.01)
                return result["restart_ratio"]

            differential_evolution(objective,[(-1.,1.)]*6,init=start,maxiter=args.generations,
                                   seed=int(rng.integers(2**31-1)),workers=1,polish=False)

    ranked = sorted(rows,key=lambda row:row[0])
    finalists = {}
    for label,predicate in (("global",lambda _:True),("active-negative",lambda row:row["active_negative"]),
                            ("node1-negative",lambda row:row["node1_negative"]),
                            ("both-full-negative",lambda row:row["both_full_negative"])):
        selected = [item for item in ranked if predicate(item[2])][:args.finalists if label=="global" else 1]
        for _,case,row,_,_ in selected:
            finalists.setdefault(_key(case),(case,row,[]))[2].append(label)
    closest = {}
    for case,row,reasons in finalists.values():
        result = verify(case,row,reasons)
        if result["verified_loop_and_restart"]:
            for reason in reasons:
                closest.setdefault(reason,{"case":case._asdict(),"ratio_envelope":result["verified_ratio_envelope"],
                                           "scout_ratio":row["restart_ratio"]})
    emit({"stage":"summary","seed":args.seed,"log_perturbation_box":extent,"counts":dict(counts),
          "verified_closest":closest,"verified_nonpositive_max":sum(row["verified_nonpositive_max"] for row in reviewed.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="explicit bounded optimizer anchor JSON")
    parser.add_argument("--seed",type=int,default=20261210)
    parser.add_argument("--samples",type=int,default=64)
    parser.add_argument("--probes",type=int,default=22,help="initial perturbations per anchor")
    parser.add_argument("--generations",type=int,default=3)
    parser.add_argument("--population",type=int,default=2)
    parser.add_argument("--finalists",type=int,default=2)
    parser.add_argument("--width",type=float,default=1.)
    args = parser.parse_args()
    if not (32<=args.samples<=300 and 0<=args.probes<=200 and 0<=args.generations<=12
            and 2<=args.population<=6 and 1<=args.finalists<=8 and 0.<args.width<=1.5):
        parser.error("invalid evaluation budget or perturbation width")
    anchors = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else ANCHORS
    search(args,anchors)


if __name__ == "__main__":
    main()
