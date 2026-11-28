"""Independently integrate mean logit diffusion between verified K2 spatial returns."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from falsify_k2_async_intersections import _refine, _trajectory_callbacks, _verify
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_clock_ratio_continuation import SEEDS, common_coordinate_enclosure, decode, seed_input
from falsify_k2_flow import logit, sigmoid
from falsify_k2_lag_sign import FAILURES, SETTINGS, STATE_ATOL
from falsify_k2_phase_clock import _guard_windows, _solve
from falsify_k2_two_rho import emit


EXTRA = {
    "fast": ((1.0673604510800239, 1.5121277635917487),
             ((-11.5504792177987, 4.868945773669325), (-12.067160902830752, 9.49561839279583)),
             (.8022926807704096, .9868087149078862),
             ((.29768021320477, .31565127693785), (.45411928305938, .84652606787219))),
    "cubic-all-above": ((.04148036419903125, .1580588082854847),
                        ((-.23580374740694565, -.25256459052981456), (-.23089423967519782, -.29458033645276527)),
                        (.9711167665211895, .9649439304125198),
                        ((12.294097818307682, 11.359445779094095), (13.927137581081325, 12.876164376383876))),
}


def reference(name, settings):
    rates, growth, start, clocks = EXTRA[name] if name in EXTRA else SEEDS[name]
    if start is None:
        # Replay the original base shot to determine its shared scan at time one.
        start = _solve(rates[0], growth[0], SEEDS["cubic"][2], 1., settings, dense=False)[0].y[:, -1]
    return {"name": name, "rates": rates, "growth": growth, "start": start, "clock_seeds": clocks}


def _product(first, second):
    multiples = np.outer(first, second)
    return np.array([np.min(multiples), np.max(multiples)])


def _difference(first, second):
    return np.array([first[0]-second[1], first[1]-second[0]])


def _sign(bounds):
    return "positive" if bounds[0]>0 else "negative" if bounds[1]<0 else "unresolved"


def _crossings(case, settings, checked):
    seeds = np.asarray(case["clock_seeds"])
    lower, upper = _guard_windows(seeds)
    horizon = np.max(upper)
    solved = [_solve(r, a, case["start"], horizon, settings) for r,a in zip(case["rates"], case["growth"])]
    paths = [sol.sol for sol,_ in solved]
    velocities = [lambda t, path=sol.sol, field=field: field(path(t)) for sol,field in solved]
    _, physical, origins, gap, tangent = _trajectory_callbacks(*paths,*velocities,logits=False)
    events = []
    for lo, hi, t in zip(lower, upper, seeds):
        clock = _refine(lo, hi, t, gap, tangent, STATE_ATOL/64)
        jac = tangent(clock)
        speed = np.linalg.norm(jac, axis=0)
        angle = -float(np.linalg.det(jac)/np.prod(speed))
        distance = float(np.max(abs(gap(clock))))
        states = np.array([path(t) for path,t in zip(paths,clock)])
        if (distance>STATE_ATOL/16 or min(speed)<=1e-8 or abs(angle)<=2e-7
                or np.any(clock<=lo+.02*(hi-lo)) or np.any(clock>=hi-.02*(hi-lo))
                or np.min(np.minimum(states,1-states))<1e-7):
            raise ValueError("lost a resolved transverse return in its seeded time window")
        if checked:
            enclosure, _ = _verify(clock,horizon,physical,gap,tangent,origins,STATE_ATOL,1e-7,2e-7,1e-8)
            if enclosure is None:
                enclosure = common_coordinate_enclosure(clock,lo,hi,paths,jac)
            if enclosure is None:
                raise ValueError("no independently bracketed crossing")
            bounds = np.array([enclosure[key] for key in ("elapsed_bounds_u","elapsed_bounds_v")])
        else:
            bounds = np.column_stack((clock, clock))
        events.append({"times": clock, "time_bounds": bounds, "states": states, "state": np.mean(states,axis=0),
                       "angle": angle, "position_defect": distance})
    if np.any(events[0]["time_bounds"][:,1] >= events[1]["time_bounds"][:,0]):
        raise ValueError("return times coalesce within their clock brackets")
    return events, paths, velocities


def _means(path, rho, clocks, bounds):
    def fbar(t):
        x = path(t)
        z = logit(x)
        return 2.*np.sinh((z[0]-z[1])/2)**2*(np.sum(x)-1.)

    def integrate(fn, a, b):
        return quad(fn, a, b, epsabs=3e-13, epsrel=2e-12)

    t1,t2 = clocks
    first, error_first = integrate(fbar, 0., t1)
    late, error_late = integrate(fbar, t1, t2)
    a1, a2 = first/t1, (first+late)/t2
    p = (t2-t1)/t2*(a1-late/(t2-t1))
    means_bounds=[]
    for moment, uncertainty, interval in zip((first,first+late),(error_first,error_first+error_late),bounds):
        edge, edge_error = integrate(lambda t: abs(fbar(t)), *interval) if interval[0]<interval[1] else (0.,0.)
        radius = edge+10.*(uncertainty+edge_error)
        means_bounds.append(_product([moment-radius,moment+radius],1./interval[::-1]))
    p_bounds = _difference(*means_bounds)
    weighted_bounds = rho*_product(bounds[0],p_bounds)
    return {"early_integral": first, "late_integral": late, "quadrature_errors": [error_first,error_late],
            "A1": a1, "A2": a2, "P": p, "P_bounds": p_bounds, "weighted_P": rho*t1*p,
            "weighted_P_bounds": weighted_bounds}


def _phase_samples(start, events, paths):
    charts = []
    for path, interval in zip(paths, events[-1]["time_bounds"]):
        end = interval[1]
        time = np.linspace(0., end, 161)
        chart = _inverse_chart(path, -1., time, path(time), 1)
        if chart is None:
            raise ValueError("lost the monotone graph for intervening-crossing checks")
        charts.append(chart)
    coordinates = [start[1], *(event["state"][1] for event in events)]
    fractions = np.r_[np.geomspace(.0001,.03,12), np.linspace(.04,.96,81), 1.-np.geomspace(.03,.0001,12)]
    pieces = []
    for upper, lower, event in zip(coordinates, coordinates[1:], events):
        grid = upper+(lower-upper)*fractions
        ordinate = np.array([[chart[2](-q)[1] for q in grid] for chart in charts])
        phase = ordinate[1]-ordinate[0]
        resolved = phase[abs(phase)>4*STATE_ATOL]
        if len(resolved)<8 or np.any(resolved*event["angle"]>=0):
            raise ValueError("unresolved or additional phase crossing inside a claimed consecutive segment")
        pieces.append({"node1_interval":[lower,upper],"phase_range":[np.min(phase),np.max(phase)],
                       "resolved_samples":len(resolved)})
    return pieces


def evaluate(case, settings, *, checked=True):
    events, paths, velocities = _crossings(case,settings,checked)
    times = np.array([event["times"] for event in events])
    bounds = np.array([event["time_bounds"] for event in events])
    grid = np.linspace(0., 1., 161 if checked else 81)
    speed_max = np.array([np.max([velocity(t) for t in stop*grid])
                          for velocity,stop in zip(velocities,times[-1])])
    if np.max(speed_max)>=-1e-9:
        raise ValueError("the two orbits are not strictly decreasing at all sampled times")
    phase = _phase_samples(case["start"],events,paths) if checked else None
    rows = [_means(path,rho,clocks,brackets) for path,rho,clocks,brackets in
            zip(paths,case["rates"],times.T,bounds.transpose(1,0,2))]
    u,v = rows
    weighted = v["weighted_P"]-u["weighted_P"]
    drift = float(np.mean(logit(events[1]["state"])-logit(case["start"])))
    clock_ratio = times[0,1]/times[1,1]-times[0,0]/times[1,0]
    rhs = drift*clock_ratio
    midpoint = np.sum([case["start"], *[event["state"] for event in events]],axis=1)-1.
    p_diff = _difference(v["P_bounds"],u["P_bounds"])
    weighted_diff = _difference(v["weighted_P_bounds"],u["weighted_P_bounds"])
    return {"case":case,"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,
            "events":events,"paths":rows,"node_speed_maxima":speed_max,"midpoint_margins":midpoint,
            "consecutive_phase_checks":phase,"first_diffusion_exposures":times[0]*case["rates"],
            "rate_only_difference":case["rates"][1]*v["P"]-case["rates"][0]*u["P"],
            "clock_ratio_v_minus_u":clock_ratio,"mean_logit_change":drift,"lhs":weighted,"rhs":rhs,
            "identity_defect":weighted-rhs,"P_v_minus_P_u":v["P"]-u["P"],"P_difference_bounds":p_diff,
            "weighted_difference_bounds":weighted_diff,"signs":{"P_u":_sign(u["P_bounds"]),
            "P_v":_sign(v["P_bounds"]),"P_v_minus_P_u":_sign(p_diff),"weighted_v_minus_u":_sign(weighted_diff)}}


def _vary(case, offset, name):
    r = np.asarray(case["rates"])
    return {**case,"name":name,"growth":np.asarray(case["growth"])+r[:,None]*offset[:4].reshape(2,2),
            "start":sigmoid(logit(case["start"])+offset[4:])}


def _archive_cases(file, limit):
    with file.open() as stream:
        runs = [item for line in stream if (item := json.loads(line))["stage"] == "ray" and item["accepted"]]
    starts = {name: seed_input(name)[0] for name in {run["origin"]["family"] for run in runs}}
    for rank in (1, 2, 4):
        for index, run in enumerate(runs):
            ray = run["origin"]
            name = ray["family"]
            points = run["path"][1:]
            if len(points)<rank or limit == 0:
                continue
            point = points[-rank]
            shapes, start = decode(starts[name]+point["parameter"]*np.asarray(ray["direction"]))
            rates = np.asarray(SEEDS[name][0])
            yield {"name":f"{name}-archive-ray{ray['ray']}-row{index}-{rank}","rates":rates,
                   "growth":shapes*rates[:,None],"start":start,"clock_seeds":np.asarray(point["clocks"])/rates}
            limit -= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=0,help="additional branch-local perturbations")
    parser.add_argument("--seed",type=int,default=20261230)
    parser.add_argument("--archive",type=Path,help="optionally replay selected saved continuation rays")
    parser.add_argument("--archive-count",type=int,default=72)
    parser.add_argument("--case",help="explicit JSON with rates, growth, start and clock_seeds")
    args = parser.parse_args()
    if not (0<=args.count<=512 and 0<=args.archive_count<=200):
        parser.error("use a search budget from 0 to 512")
    if args.case:
        case = json.loads(args.case)
        for settings in SETTINGS:
            emit({"stage":"replay",**evaluate(case,settings)})
        return
    names = ("slow","short","fast","turn","uniform","cubic-tail","cubic-all-above")
    references = []
    for name in names:
        for settings in SETTINGS:
            try:
                row = evaluate(reference(name,settings),settings)
                emit({"stage":"reference",**row})
                if settings is SETTINGS[0]:
                    references.append(row["case"])
            except FAILURES as error:
                emit({"stage":"reference rejected","name":name,"method":settings.method,"error":str(error)})
    if not (args.count or args.archive) or not references:
        return
    rng = np.random.default_rng(args.seed)
    counts = Counter()
    candidates = []
    proposals = list(_archive_cases(args.archive,args.archive_count)) if args.archive else []
    for index in range(args.count):
        source = references[index % len(references)]
        width = (.002,.013,.055,.16)[(index//len(references))%4]
        offset = rng.normal(size=6)*width
        if index%3 == 0:
            offset[4:] = offset[4]
        proposals.append(_vary(source,offset,f"{source['name']}-variation-{index:03d}"))
    for candidate in proposals:
        try:
            row = evaluate(candidate,SETTINGS[0],checked=False)
        except FAILURES as error:
            counts[str(error)] += 1
            continue
        side = "above" if row["midpoint_margins"][-1]>0 else "below" if row["midpoint_margins"][0]<0 else "crosses"
        counts[side] += 1
        counts["both returns same side"] += int(np.prod(row["midpoint_margins"][1:])>0)
        for key, value in row["signs"].items():
            counts[f"{key} {value}"] += 1
        candidates.append((side,row))
    reviewed = set()
    for side in ("above","below","crosses"):
        in_sector = [row for which,row in candidates if which==side]
        if not in_sector:
            continue
        for select in (lambda row:row["paths"][0]["P"],lambda row:row["paths"][1]["P"],
                       lambda row:row["P_v_minus_P_u"],lambda row:row["lhs"]):
            champion = min(in_sector,key=select)
            name = champion["case"]["name"]
            if name in reviewed:
                continue
            reviewed.add(name)
            for settings in SETTINGS:
                try:
                    emit({"stage":"finalist","side":side,**evaluate(champion["case"],settings)})
                except FAILURES as error:
                    emit({"stage":"finalist rejected","name":name,"method":settings.method,"error":str(error)})
    emit({"stage":"summary","attempts":len(proposals),"counts":counts})


if __name__ == "__main__":
    main()
