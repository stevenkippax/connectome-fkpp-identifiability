"""Discrete signed-work search just beyond destabilization of the all-one wall."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, f, logit, sigmoid, sigmoid_difference, solve_flow, solve_pair_tail,
)
from falsify_k2_level_continuation import Q_FLOOR, Q_SLOPE_FLOOR, _sign_brackets
from falsify_k2_two_interval import paired_sample, shoot
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import _event, _negative, _regime_facts, _slope_metrics, _usable

SCOUT = SolverSettings(1e-12, 1e-14, "auto")
REPLAYS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Design:
    case: AttackCase
    epsilon: float
    wall_threshold: float
    family: str
    check_tau: float | None = None


def design(index, r, ratio, a, x, epsilon, family, horizon):
    threshold = r*a/(r+a)
    case = AttackCase(f"wall-threshold-{index:04d}", float(r), float(r*ratio),
                      (float(a), float(-threshold*(1+epsilon))), tuple(map(float, x)), horizon)
    return Design(case, float(epsilon), float(threshold), family)


def designs(seed, count, horizon):
    eps = (.001, .03, .3, 1., 3., .003, .01, .1, .6, 1.2, 2.)
    ratios = (1.03, 1.08, 1.2, 1.5, 2., 3.08, 4.4, 7.5, 12., 22., 40.)
    states = ((.05,.18), (.03,.12), (.08,.2), (.05,.27), (.12,.18), (.10,.09), (.37,.65),
              (.64,.48), (.85,.92), (.95,.99), (.15,.70), (.70,.15))
    rates = (.001, .0017, .0025, .004, .008, .015)
    growth = (2.5, 4., 6., 8., 12.)
    seen = set()
    rng = np.random.default_rng(seed)
    index = 0
    for epsilon in eps[:count]:
        point = (.0025, 3.08, 6., states[0], epsilon)
        seen.add(point)
        yield design(index, *point, "epsilon axis", horizon)
        index += 1
    while index < count:
        family = ("coupling ratio", "initial state", "full discrete grid")[index%3]
        epsilon = float(rng.choice(eps))
        if family == "coupling ratio":
            point = (.0025, float(rng.choice(ratios)), 6., states[0], epsilon)
        elif family == "initial state":
            point = (.0025, 3.08, 6., states[rng.integers(len(states))], epsilon)
        else:
            point = (float(rng.choice(rates)), float(rng.choice(ratios)), float(rng.choice(growth)),
                     states[rng.integers(len(states))], epsilon)
        # Once a one-axis pool is exhausted it may draw from the full grid.
        if point in seen:
            point = (float(rng.choice(rates)), float(rng.choice(ratios)), float(rng.choice(growth)),
                     states[rng.integers(len(states))], epsilon)
            family = "full discrete grid"
        if point not in seen:
            seen.add(point)
            yield design(index, *point, family, horizon)
            index += 1


def plunge_designs(seed, count, horizon):
    proposed = (15., 10.)
    magnitudes = np.linspace(12., 25., 27)
    log_deficits = np.linspace(8., 11.5, 15)
    grid = [(float(m), float(c)) for m in magnitudes for c in log_deficits
            if .65 <= c/m <= .75 and (m, c) != proposed]
    if count > 1 + len(grid):
        raise ValueError(f"plunge grid has only {1 + len(grid)} distinct designs")
    rng = np.random.default_rng(seed)
    points = [proposed, *(grid[i] for i in rng.permutation(len(grid))[:max(0,count-1)])]
    rho, a = .01, .03
    threshold = rho*a/(rho+a)
    for index, (magnitude, log_deficit) in enumerate(points[:count]):
        case = AttackCase(f"prover-plunge-{index:04d}",rho,.02,(a,-magnitude),
                          (.93,-math.expm1(-log_deficit)),horizon)
        yield Design(case,magnitude/threshold-1,threshold,"prover plunge",70.)


def _alignment(uvel, vvel, delta):
    all_vel = np.r_[uvel, vvel]
    return {"velocity_u": uvel, "velocity_v": vvel,
            "componentwise_aligned": bool(min(abs(all_vel))>1e-9 and np.all(np.sign(uvel)==np.sign(vvel))),
            "one_common_velocity_sign": bool(np.min(all_vel)>1e-9 or np.max(all_vel)<-1e-9),
            "both_velocity_vectors_against_delta": bool(np.max(np.sign(delta[0])*all_vel)<-1e-9)}


def _point(values):
    return {key: float(val) if np.isfinite(val) else None for key, val in values.items()}


def _parameters(item, z1, alpha2):
    case = item.case
    facts = _regime_facts(case, z1, alpha2)
    eqs = facts["equilibria"]
    delta = np.array(facts["delta"])
    return {**facts, "two_stable_interior": all(e is not None and e["stable"] for e in eqs),
            "delta_relative_component_margin": float(min(abs(delta))/max(1e-300,np.linalg.norm(delta))),
            "alpha2_box_margin": float(50-np.max(abs(alpha2))),
            "scan2_alignment": _alignment(np.asarray(facts["scan2_logit_velocity_u"]),
                                          np.asarray(facts["scan2_logit_velocity_v"]), delta)}


def _candidate_time(case, alpha2, pair, t):
    z, zv, gap = paired_sample(pair, t)
    metrics = _slope_metrics(case, alpha2, z, zv, gap)
    delta = case.rho1/case.rho2*alpha2-np.asarray(case.alpha1)
    return {"tau": float(t), **_point(metrics), "state_gap": gap,
            "tail_alignment": _alignment(np.asarray(case.alpha1)-case.rho1*f(z), alpha2-case.rho2*f(zv), delta),
            "resolved": bool(_usable(metrics)), "negative_resolved": bool(_negative(metrics))}


def scout(item, horizon, samples):
    case = item.case
    row = {"case": case._asdict(), "epsilon": item.epsilon, "wall_threshold": item.wall_threshold,
           "family": item.family, "horizon": horizon}
    first, shot, speed, heterogeneity = shoot(case, SCOUT, False)
    if np.max(abs(shot.alpha)) > 50:
        return {**row, "status": "fitted growth outside box", "alpha2": shot.alpha}
    facts = _parameters(item, first.z, shot.alpha)
    row.update(alpha2=shot.alpha, **facts, initial_speed=speed, heterogeneity=heterogeneity,
               scan2_logit_defect=np.max(abs(shot.residual)), pre_method=first.method,
               shoot_method=shot.flow.method, rtol=SCOUT.rtol, atol=SCOUT.atol)
    if not facts["both_interior_regime"] or not facts["two_stable_interior"]:
        return {**row, "status": "two stable interior equilibria unresolved"}
    if not facts["strict_same_sign"]:
        return {**row, "status": "outside strict same-sign delta"}
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, first.z, horizon,
                           SCOUT, dense_output=True)
    def measure(t):
        return _slope_metrics(case, shot.alpha, *paired_sample(pair, t))

    grid = np.unique(np.r_[np.geomspace(.001, horizon, samples), np.linspace(.001,min(horizon,5.),samples//2),
                           np.linspace(max(.001,.05*horizon),horizon,samples//2)])
    if item.check_tau is not None and item.check_tau <= horizon:
        grid = np.unique(np.r_[grid,item.check_tau])
    values = measure(grid)
    turns = [brentq(lambda t: float(measure(t)["Q_slope"]), *edge, xtol=1e-11)
             for edge in _sign_brackets(grid, values["Q_slope"], Q_SLOPE_FLOOR/10)]
    grid = np.unique(np.r_[grid, turns])
    values = measure(grid)
    usable = _usable(values)
    # Refine angular minima separately from extrema of unnormalized work.
    normalized = values["relative_Q"]

    def relative_objective(t):
        sample = measure(t)
        return float(sample["relative_Q"]) if _usable(sample) else 2.

    minima = [minimize_scalar(relative_objective, bounds=(grid[i-1],grid[i+1]), method="bounded",
                             options={"xatol": 3e-7}).x
              for i in range(1,len(grid)-1)
              if usable[i-1:i+2].all() and normalized[i]<min(normalized[i-1],normalized[i+1])]
    grid = np.unique(np.r_[grid, minima])
    values = measure(grid)
    valid = np.flatnonzero(_usable(values))
    negative = np.flatnonzero(_negative(values))
    best = min(valid,key=lambda i:values["relative_Q"][i]) if len(valid) else None
    lowest_negative = min(negative,key=lambda i:values["relative_Q"][i]) if len(negative) else None
    brackets = []
    for edge in _sign_brackets(grid, values["Q"], Q_FLOOR):
        margins = [float(measure(t)["Q"]) for t in edge]
        try:
            event = _event(case, measure, edge)
            z,zv,gap = paired_sample(pair,event["tau"])
            event.update(state_gap=gap, u3=sigmoid(z), v3=sigmoid(zv))
        except FAILURES as error:
            event = {"resolved": False, "error": str(error)}
        brackets.append({"bracket": edge, "Q_bracket": margins, "event": event})
    if item.check_tau is not None:
        row["check_point"] = (_candidate_time(case,shot.alpha,pair,item.check_tau)
                              if item.check_tau <= horizon else None)
        if len(valid):
            i = min(valid,key=lambda i:values["Q"][i])
            row["raw_minimum"] = _candidate_time(case,shot.alpha,pair,grid[i])
    return {**row, "status":"eligible", "post_method":pair.method, "post_rhs_calls":pair.nfev,
            "samples":len(grid), "usable_samples":len(valid), "negative_samples":len(negative),
            "raw_negative_samples":int(np.count_nonzero(values["Q"]<0.)),
            "minimum": _candidate_time(case, shot.alpha, pair, grid[best]) if best is not None else None,
            "negative_minimum": _candidate_time(case,shot.alpha,pair,grid[lowest_negative])
                if lowest_negative is not None else None,
            "negative_sign_brackets":brackets,
            "last_sample":_candidate_time(case,shot.alpha,pair,horizon)}


def replay(item, row):
    case = item.case
    times = [p["tau"] for p in (row["minimum"],row["negative_minimum"]) if p is not None]
    times.extend(row[key]["tau"] for key in ("check_point","raw_minimum") if row.get(key) is not None)
    edges = [b["bracket"] for b in row["negative_sign_brackets"]]
    times.extend(t for edge in edges for t in edge)
    end = 1+max(times)
    out = []
    for config in REPLAYS:
        try:
            first, shot, _, _ = shoot(case, config, False)
            start = logit(case.u0)
            u = solve_flow(case.rho1,case.alpha1,start,end,config,dense_output=True)
            v = solve_flow(case.rho2,shot.alpha,start,end,config,dense_output=True)
            def measure(t):
                z,zv = u.at(1+t), v.at(1+t)
                return _slope_metrics(case,shot.alpha,z,zv,sigmoid_difference(zv,z))

            samples = []
            for t in sorted(set(times)):
                detail = measure(t)
                samples.append({"tau":float(t), **_point(detail), "negative_resolved":bool(_negative(detail))})
            events = []
            for left,right in edges:
                margins = [float(measure(left)["Q"]),float(measure(right)["Q"])]
                checked = {"bracket":[left,right], "Q_bracket":margins}
                if min(margins)<0<max(margins):
                    event = _event(case,measure,(left,right))
                    t = 1+event["tau"]
                    z,zv = u.at(t),v.at(t)
                    event.update(state_gap=sigmoid_difference(zv,z), u3=sigmoid(z), v3=sigmoid(zv))
                    checked["event"] = event
                events.append(checked)
            out.append({"requested_method":config.method,"actual_methods":[u.method,v.method],
                        "rtol":config.rtol,"atol":config.atol, "alpha2":shot.alpha,
                        "scan2_logit_defect":np.max(abs(u.at(1.)-v.at(1.))),
                        **_parameters(item,first.z,shot.alpha), "samples":samples,"brackets":events})
        except FAILURES as error:
            out.append({"requested_method":config.method,"rtol":config.rtol,"atol":config.atol,"error":str(error)})
    return out


def campaign(seed, count, horizon, samples, verify, aligned_only, plunge=False):
    counts = Counter()
    eligible = []
    minimum_by_alignment = {}
    design_source = plunge_designs if plunge else designs
    for item in design_source(seed,count,horizon):
        counts["designed"] += 1
        try:
            row = scout(item,horizon,samples)
        except FAILURES as error:
            reason = "growth box failure" if "bounds" in str(error) else "shot or solver error"
            row = {"case":item.case._asdict(),"epsilon":item.epsilon,"wall_threshold":item.wall_threshold,
                   "family":item.family,"status":reason,"error":str(error)}
        counts[row["status"]] += 1
        emit({"kind":"threshold study", **row})
        if row["status"]=="eligible":
            counts["aligned_eligible"] += row["strict_aligned_decreasing"]
            counts["negative_Q_cases"] += row["negative_samples"]>0
            counts["sign_brackets"] += len(row["negative_sign_brackets"])
            counts["usable_Q_samples"] += row["usable_samples"]
            if row["minimum"] is not None:
                m = row["minimum"]["relative_Q"]
                key = "scan2 aligned against delta" if row["strict_aligned_decreasing"] else "other scan2 velocity"
                minimum_by_alignment[key] = min(m,minimum_by_alignment.get(key,math.inf))
                if not aligned_only or row["strict_aligned_decreasing"]:
                    eligible.append((item,row))
    ranked = sorted(eligible,key=lambda pair:(pair[1]["negative_samples"]==0,pair[1]["minimum"]["relative_Q"]))
    for item,row in ranked[:verify]:
        checks = replay(item,row)
        confirmed = len(checks)==2 and all(c.get("two_stable_interior") and c.get("strict_same_sign")
                    and (not aligned_only or c.get("strict_aligned_decreasing"))
                    and any(x["negative_resolved"] for x in c.get("samples",[])) for c in checks)
        counts["independently_confirmed_negative_Q_cases"] += confirmed
        emit({"kind":"unreset replay","case":item.case._asdict(),"epsilon":item.epsilon,"scout_minimum":row["minimum"],
              "negative_confirmed":confirmed,"replays":checks})
    emit({"kind":"summary","seed":seed,"horizon":horizon,"counts":dict(counts),
          "minimum_by_alignment":minimum_by_alignment,
          "minimum_relative_Q":min((row["minimum"]["relative_Q"] for _,row in eligible),default=None),
          "scout_rtol":SCOUT.rtol,"scout_atol":SCOUT.atol})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,help="number of designs (default 96, or 1 in plunge mode)")
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--horizon",type=float,default=1000.)
    parser.add_argument("--samples",type=int,default=144)
    parser.add_argument("--verify",type=int,default=3)
    parser.add_argument("--require-aligned",action="store_true",help="rank and replay only the aligned subset")
    parser.add_argument("--prover-plunge",action="store_true",help="start with Antigravity's plunge seed")
    args=parser.parse_args()
    count = args.count if args.count is not None else (1 if args.prover_plunge else 96)
    if not (0<=count<=4096 and args.samples>=24 and args.verify>=0 and .001<=args.horizon<=1000):
        parser.error("invalid count, sample size, replay budget or horizon")
    try:
        campaign(args.seed,count,args.horizon,args.samples,args.verify,args.require_aligned,args.prover_plunge)
    except ValueError as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
