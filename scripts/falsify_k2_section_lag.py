"""Pair the near-equal equilibrium sections with first geometric return clocks."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq

from falsify_k2_async_intersections import _solver_agreement
from falsify_k2_cases import AttackCase
from falsify_k2_equilibrium_section import FAILURES, SETTINGS, SIBLING, _de_case, evaluate as section_at, search as section_search
from falsify_k2_flow import logit, sigmoid
from falsify_k2_lag_sign import _lag_sign, evaluate as first_return
from falsify_k2_two_rho import emit


REFERENCE = AttackCase("near-equal-section", .1312650517428685, .1785491357164557,
                       (-4.676307636654071, 2.1290599034980984),
                       (.0012727163835445131, .011617056788524831), 20.)
RAYS = {"balanced-growth": ((0.,0.,1.,-.60,0.,0.), .8),
        "gap-growth": ((0.,-5.5,1.,0.,0.,0.), .59)}


def _key(case):
    return case.rho1, case.rho2, tuple(case.alpha1), tuple(case.u0)


def _section_ok(section, replay):
    return (section["status"] == "qualified section" and section["near_equal"] and section["negative_W_A"]
            and (not replay or section["original_qualified"]))


def measure(case, settings, args, *, section=None, replay=False):
    if section is None:
        section = section_at(case, settings, args.horizon, replay=replay)
    row = {"case": case._asdict(), "section": section, "method": settings.method}
    if not _section_ok(section, replay):
        return {**row, "status": "section guards failed"}
    geometry = first_return(case._replace(tau=args.lag_horizon), settings,
                            max(args.samples, 160) if replay else args.samples)
    event = geometry["first_return"]
    row.update(first_phase=geometry.get("first_resolved_phase"), phase_probes=geometry.get("resolved_phase_samples"),
               first_return=event, scan2_logit_defect=geometry.get("scan2_logit_defect"),
               actual_methods=geometry.get("actual_methods"), reflection=geometry["reflected"], order=geometry["node_order"])
    if not event or not event.get("target"):
        return {**row, "status": geometry["status"] if event is None else "first phase return fails guards"}
    spacing = min(event["t_u"],event["t_v"])
    denominator = [min(event["elapsed_bounds_u"][i],event["elapsed_bounds_v"][i]) for i in (0,1)]
    relative = [lag/time for lag in event["clock_lag_bounds"] for time in denominator]
    return {**row, "status": "qualified first return", "lag_sign": _lag_sign(event),
            "earlier_spacing": spacing, "lag_over_spacing": event["clock_lag"]/spacing,
            "lag_over_spacing_bounds": [min(relative),max(relative)],
            "lag_over_spacing_and_diffusion_gap": event["clock_lag"]/(spacing*(case.rho2-case.rho1))}


def guarded_measure(case, settings, args, **kwargs):
    try:
        return measure(case, settings, args, **kwargs)
    except FAILURES as exc:
        return {"case": case._asdict(), "method": settings.method, "status": "numerical failure", "error": str(exc)}


def replay(case, args, reference=None):
    results = [guarded_measure(case, settings, args, replay=True) for settings in SETTINGS]
    if not all(row["status"] == "qualified first return" for row in results):
        return {"case": case._asdict(), "qualified": False, "results": results}
    u, v = (row["first_return"] for row in results)
    signs = [_lag_sign(u), _lag_sign(v)]
    comparison = reference is None or (_solver_agreement(reference,u) and _solver_agreement(reference,v))
    agree = comparison and _solver_agreement(u,v) and signs[0] == signs[1]
    return {"case": case._asdict(), "qualified": bool(agree), "sign": signs[0] if agree else None,
            "results": results}


def campaign(args):
    counts, de_counts, seen, ranked = Counter(), Counter(), set(), []

    def collect(case, section=None):
        counts["accepted_section_evaluations"] += 1
        key = _key(case)
        if key in seen:
            return
        seen.add(key)
        row = guarded_measure(case,SETTINGS[0],args,section=section)
        counts[row["status"]] += 1
        if row["status"] == "qualified first return":
            counts[row["lag_sign"]] += 1
            event = row["first_return"]
            ranked.append((abs(event["clock_lag"]),case,row))
        emit({"stage":"scout",**row})

    if args.catalog:
        anchor = SIBLING
        for index in range(args.de_rounds):
            best = section_search(anchor,args,de_counts,index,observe=collect)
            if best is None:
                break
            anchor = best[1]
            emit({"stage":"catalog-round","round":index+1,"counts":dict(counts),"de_counts":dict(de_counts)})
    else:
        for case in [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else [REFERENCE]:
            collect(case)

    finalists = {}
    confirmed = {}
    for value in sorted(ranked,key=lambda item:item[0]):
        finalists.setdefault(value[2]["lag_sign"],value)
    selected = list(finalists.values())
    selected.extend(sorted(ranked,key=lambda item:item[0])[:args.verify])
    verified = set()
    for _, case, scout in selected:
        key = _key(case)
        if key in verified:
            continue
        verified.add(key)
        result = replay(case,args,scout["first_return"])
        emit({"stage":"replay",**result})
        if result["qualified"]:
            confirmed.setdefault(result["sign"],result)
            counts[f"verified_{result['sign']}"] += 1
    emit({"stage":"summary","counts":dict(counts),"de_counts":dict(de_counts),
          "closest":{sign: {"case":row["case"],"lag":row["results"][0]["first_return"]["clock_lag"]}
                     for sign,row in confirmed.items()}})
    return ranked


def _brief(row):
    summary = {key: row[key] for key in ("case","status","lag_sign","earlier_spacing","lag_over_spacing",
                                        "lag_over_spacing_bounds","lag_over_spacing_and_diffusion_gap") if key in row}
    section = row.get("section", {})
    summary["section"] = {key: section[key] for key in ("status","r_star","elapsed_u","potential_rate_u",
                                                       "qualification_margins","W_A","S") if key in section}
    event = row.get("first_return")
    if event:
        summary["first_return"] = {key: event[key] for key in ("t_u","t_v","clock_lag","clock_lag_bounds",
                 "phase_bracket","coordinate1_bracket","return_W_A","scaled_det","state_u","departure_inf","failure")
                                   if key in event}
    return summary


def _adjacent(left, right):
    if not all(row["status"] == "qualified first return" for row in (left,right)):
        return False
    if (left["reflection"],left["order"]) != (right["reflection"],right["order"]):
        return False
    a,b = left["first_return"],right["first_return"]
    change = max(abs(a[key]-b[key]) for key in ("t_u","t_v"))
    section_a, section_b = left["section"]["elapsed_u"], right["section"]["elapsed_u"]
    return (change < .4*max(left["earlier_spacing"],right["earlier_spacing"])
            and abs(section_a-section_b) < .4*max(section_a, section_b)
            and max(abs(x-y) for x,y in zip(a["state_u"],b["state_u"])) < .1)


def _verify_zero(path, left, right, args):
    reports = []
    for settings in SETTINGS:
        def sample(fraction):
            row = measure(path(fraction),settings,args,replay=True)
            if row["status"] != "qualified first return":
                raise ValueError("a replay lost the qualified first return")
            return row

        try:
            a,b = sample(left),sample(right)
            if not _adjacent(a,b) or {a["lag_sign"],b["lag_sign"]} != {"positive","negative"}:
                raise ValueError("independent endpoints do not bracket a resolved lag reversal on the same branch")
            def lag(fraction):
                row = sample(fraction)
                if not (_adjacent(a,row) and _adjacent(row,b)):
                    raise ValueError("return branch changed inside the signed bracket")
                return row["first_return"]["clock_lag"]
            root = brentq(lag,left,right,xtol=2e-10)
            reports.append({"method":settings.method,"root_fraction":root,"endpoints":[_brief(a),_brief(b)],
                            "root":sample(root)})
        except FAILURES as exc:
            reports.append({"method":settings.method,"error":str(exc)})
    return {"signed_bracket_confirmed":all("root" in row for row in reports),
            "results":reports}


def _trace(path, label, span, args):
    so_far = []
    start = guarded_measure(path(0.),SETTINGS[0],args)
    if start["status"] != "qualified first return":
        emit({"stage":"trace-start-failed","path":label,"point":_brief(start)})
        return
    previous = (0.,start)
    so_far.append(previous)
    min_step = span/(64*args.continuation_steps)
    last_signed = previous if start["lag_sign"] != "indeterminate" else None
    for target in np.linspace(0.,span,args.continuation_steps+1)[1:]:
        target = float(target)
        while previous[0] < target:
            fraction = target
            point = guarded_measure(path(fraction),SETTINGS[0],args)
            while not _adjacent(previous[1],point) and fraction-previous[0] > min_step:
                fraction = (previous[0]+fraction)/2
                point = guarded_measure(path(fraction),SETTINGS[0],args)
            if not _adjacent(previous[1],point):
                emit({"stage":"trace-exit","path":label,"fraction":fraction,"point":_brief(point)})
                break
            so_far.append((fraction,point))
            emit({"stage":"trace-point","path":label,"fraction":fraction,"point":_brief(point)})
            if point["lag_sign"] != "indeterminate":
                if last_signed is not None and last_signed[1]["lag_sign"] != point["lag_sign"]:
                    bracket = [last_signed[0],fraction]
                    result = _verify_zero(path,*bracket,args)
                    emit({"stage":"trace-sign-bracket","path":label,"fractions":bracket,**result})
                    return
                last_signed = fraction,point
            previous = fraction,point
        if previous[0] < target:
            break
    closest = min(so_far,key=lambda item:abs(item[1]["first_return"]["clock_lag"]))
    resolved = min((item for item in so_far if item[1]["lag_sign"] != "indeterminate"),
                   key=lambda item:abs(item[1]["first_return"]["clock_lag"]),default=None)
    for label_type, item in (("closest",closest),("closest_signed",resolved)):
        if item is not None:
            fraction,point = item
            result = replay(path(fraction),args,point["first_return"])
            emit({"stage":"trace-finalist","path":label,"type":label_type,"fraction":fraction,
                  "scout":_brief(point),**result})


def _parameters(case):
    return np.r_[np.log([case.rho1,case.rho2-case.rho1]),case.alpha1,logit(case.u0)]


def continuation(args, ranked):
    negative = [item for item in ranked if item[2]["lag_sign"] == "negative"]
    positive = [item for item in ranked if item[2]["lag_sign"] == "positive"]
    if negative and positive:
        pairs = [(float(np.linalg.norm(_parameters(a)-_parameters(b))),a,b)
                 for _,a,_ in negative for _,b,_ in positive]
        for _,a,b in sorted(pairs,key=lambda item:item[0])[:2]:
            start,end = _parameters(a),_parameters(b)
            def between(fraction):
                values = start + fraction*(end-start)
                r,gap = np.exp(values[:2])
                return a._replace(name="signed-lag-secant",rho1=float(r),rho2=float(r+gap),
                                  alpha1=tuple(values[2:4]),u0=tuple(sigmoid(values[4:])))
            _trace(between,"opposite-sign-secant",1.,args)
        return
    anchor = REFERENCE if not ranked else min(ranked,key=lambda item:item[0])[1]
    for name,(direction,span) in RAYS.items():
        def path(fraction):
            return _de_case(anchor,fraction*np.asarray(direction),np.ones(6))
        _trace(path,name,span,args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",action="store_true",help="reconstruct and test the deterministic section designs")
    parser.add_argument("--case",action="append",default=[],help="original AttackCase JSON (repeatable)")
    parser.add_argument("--horizon",type=float,default=14.,help="section solve horizon")
    parser.add_argument("--lag-horizon",type=float,default=14.,help="first geometric-return search horizon")
    parser.add_argument("--samples",type=int,default=85)
    parser.add_argument("--verify",type=int,default=3)
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--de-rounds",type=int,default=3)
    parser.add_argument("--de-generations",type=int,default=7)
    parser.add_argument("--de-popsize",type=int,default=3)
    parser.add_argument("--continue",dest="trace",action="store_true",help="follow the first return along connected local parameter paths")
    parser.add_argument("--continuation-steps",type=int,default=12)
    args = parser.parse_args()
    if (args.catalog and args.case or not (.001 < min(args.horizon,args.lag_horizon)
            <= max(args.horizon,args.lag_horizon) <= 1000 and 24 <= args.samples <= 500
            and args.verify >= 1 and args.de_rounds >= 1 and args.de_generations >= 1 and args.de_popsize >= 2
            and 4 <= args.continuation_steps <= 40)):
        parser.error("invalid search budgets or conflicting input modes")
    ranked = campaign(args)
    if args.trace:
        continuation(args,ranked)


if __name__ == "__main__":
    main()
