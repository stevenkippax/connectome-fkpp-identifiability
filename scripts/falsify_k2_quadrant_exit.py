"""Continue ordered scan fits toward an actual Q3-to-Q2 logit transition."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f, logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS, _first_return, _original_paths
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_pocket_clock_zero import SECOND_POCKET
from falsify_k2_ratio_clock import _fixed_scan2
from falsify_k2_regime_a import _normalize
from falsify_k2_scan_gateway import WALL_DOWNCROSS
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import _interior_equilibrium_reports


SCHUR = AttackCase("high-r-negative-Schur", 2.6223557564737976, 4.383244622063718,
                   (-.21357193115903664, -.16174152336034867), (.13514569247254687, .010032516251607908), 30.)
LIFT = WALL_DOWNCROSS._replace(name="high-wall-slow-growth", alpha1=(WALL_DOWNCROSS.alpha1[0],
                                                                  WALL_DOWNCROSS.alpha1[1]+.8))
SEEDS = (SCHUR, WALL_DOWNCROSS, LIFT)
BRIDGES = (
    SCHUR._replace(name="Schur-midpoint", alpha1=(-.26,-.11), u0=(.59,.45)),
    SCHUR._replace(name="Schur-midpoint-tilt", alpha1=(-.24,-.084), u0=(.57,.475)),
    SCHUR._replace(name="Schur-mixed-interior", alpha1=(-.42,.4), u0=(.84,.93)),
    SCHUR._replace(name="Schur-upper-interior", alpha1=(-.42,.44), u0=(.92,.97)),
    SECOND_POCKET,
)
STRADDLE = 1e-9


def _spectrum(rho, a):
    return float(np.linalg.eigvalsh([[a[0]-rho, rho], [rho, a[1]-rho]])[-1])


def _roots(t, values, fn, floor):
    rows = []
    for lo, hi in _sign_brackets(t, values, floor):
        endpoints = [float(fn(lo)), float(fn(hi))]
        zero = brentq(fn, lo, hi, xtol=4e-14)
        rows.append({"time": float(zero), "bracket": [lo, hi], "bracket_values": endpoints,
                     "direction": "up" if endpoints[1] > 0 else "down"})
    return rows


def _fit(case, settings):
    result, facts = _normalize(case, settings)
    if result is None:
        raise NumericalError(facts["screened"])
    chart, a, b, delta, z = result
    r, s = chart.rho1, chart.rho2
    g = b-a-(s-r)*f(z)
    u, v = a-r*f(z), b-s*f(z)
    if not (delta[0]-delta[1]>STRADDLE and delta[1]>STRADDLE and g[0]>STRADDLE and g[1]<-STRADDLE
            and max(*u,*v)<-STRADDLE and max(abs(np.r_[a,b]))<=50.):
        raise NumericalError("outside strict ordered decreasing straddle")
    return chart, a, b, delta, z, g


def _margin_window(times, gaps, lower, upper, fn):
    local = np.unique(np.r_[lower, times[(times>lower)&(times<upper)], upper])
    if len(local)<2:
        return None
    scores = gaps(local)
    index = int(np.argmax(scores))
    time = float(local[index])
    if 0<index<len(local)-1:
        refined = minimize_scalar(lambda t:-fn(t), bounds=(local[index-1],local[index+1]), method="bounded")
        if fn(refined.x)>fn(time):
            time = float(refined.x)
    return time, float(fn(time))


def diagnose(case, settings, samples, *, geometry=False):
    chart, a, b, delta, z_scan, g = _fit(case, settings)
    r, s = chart.rho1, chart.rho2
    initial = logit(chart.u0)
    flows = [solve_flow(rho, alpha, initial, 1+case.tau, settings, dense_output=True)
             for rho,alpha in zip((r,s),(a,b))]

    def states(t):
        return [flow.at(1+t) for flow in flows]

    def gap(t):
        u,v=states(t)
        return v-u

    scan_fit = float(np.max(np.abs(gap(0.))))
    if scan_fit>1e-9:
        raise NumericalError("original scan-2 misalignment")
    floor = max(1e-10,64*scan_fit)
    grid = np.unique(np.r_[np.geomspace(1e-7,case.tau,samples),
                           np.linspace(1e-7,min(8.,case.tau),samples),
                           np.linspace(1e-7,case.tau,samples)])
    values = gap(grid)
    departure = []
    for node in (0,1):
        valid = np.flatnonzero(np.abs(values[node])>floor)
        departure.append({"time":float(grid[valid[0]]), "gap":float(values[node,valid[0]])} if len(valid) else None)
    if not all(departure) or not departure[0]["gap"]>floor or not departure[1]["gap"]<-floor:
        raise NumericalError("no resolved post-scan Q4 departure")

    def forcing(t, path):
        return float((b[1]-a[1])-(s-r)*f(states(t)[path])[1])

    events = []
    for i in (0,1):
        for row in _roots(grid,values[i],lambda t:float(gap(t)[i]),floor):
            t = row["time"]
            u,v = states(t)
            U,V=a-r*f(u),b-s*f(v)
            event_gap=v-u
            row.update(node=i, logit_gap=event_gap.tolist(), state_u=sigmoid(u).tolist(), state_v=sigmoid(v).tolist(),
                       slope=float((V-U)[i]), wall_margin=float(np.min(sigmoid(-np.abs(np.r_[u,v])))),
                       g1_u=forcing(t,0), g1_v=forcing(t,1), strictly_decreasing=bool(max(*U,*V)<-1e-10))
            if abs(row["slope"])>1e-10:
                events.append(row)
    events.sort(key=lambda row:row["time"])
    entries = []
    for index,event in enumerate(events):
        if not (event["node"]==0 and event["direction"]=="down" and event["logit_gap"][1]<-floor
                and event["strictly_decreasing"]):
            continue
        following = events[index+1] if index+1<len(events) else None
        upper = following["time"] if following else case.tau
        true_exit = bool(following and following["node"]==1 and following["direction"]=="up"
                         and following["logit_gap"][0]<-floor and following["strictly_decreasing"])
        best = _margin_window(grid, lambda tt:gap(tt)[1], event["time"], upper, lambda tt:float(gap(tt)[1]))
        inside = _margin_window(grid, lambda tt:gap(tt)[1]/np.maximum(np.linalg.norm(gap(tt),axis=0),floor),
                                event["time"],upper,lambda tt:float(gap(tt)[1]/max(np.linalg.norm(gap(tt)),floor)))
        checks = gap(event["time"]+(upper-event["time"])*np.linspace(.02,.98,49))
        entries.append({"entry":event,"next_event":following,"true_exit":true_exit,"until":upper,
                        "best_remaining_node1":best,"best_normalized_remaining_node1":inside,
                        "Q3_interior_sign_samples":int(np.count_nonzero(np.max(checks,axis=0)<-floor))})

    up1=[row for row in events if row["node"]==1 and row["direction"]=="up"]
    growth = np.array([forcing(t,1) for t in grid])
    g1_events = _roots(grid,growth,lambda t:forcing(t,1),1e-9)
    wall = [[_spectrum(rho,alpha),_spectrum(rho,-alpha)] for rho,alpha in zip((r,s),(a,b))]
    interior = _interior_equilibrium_reports(b,s,wall[1])[1]
    mid = np.linspace(0.,1.,121)
    history = [np.sum(sigmoid(flow.at(mid)),axis=0) for flow in flows]
    folded = [[float(min(row)),float(max(row))] for row in history]
    scale = max(np.max(np.linalg.norm(values,axis=0)),1e-8)
    M = np.minimum(-values[0],values[1])/scale
    active=(grid>=max(.001,4*max(row["time"] for row in departure)))&(np.linalg.norm(values,axis=0)>max(1e-7,1e-3*scale))
    best_score=float(max(M[active])) if np.any(active) else None
    yx= sigmoid(z_scan)
    p=sigmoid_prime(z_scan)
    schur=g[0]+p[1]**2/(p[0]*(p[0]+(yx[0]-yx[1])**2))*g[1]
    qa=delta[1]*(a-r*f(z_scan))[0]-delta[0]*(a-r*f(z_scan))[1]
    result={"case":case._asdict(),"normalized_case":chart._asdict(),"alpha2":b.tolist(),"delta":delta.tolist(),
            "method":settings.method,"rtol":settings.rtol,"atol":settings.atol,"scan2_fit_defect":scan_fit,
            "scan2_x":yx.tolist(),"scan2_g":g.tolist(),"scan2_W_A":float(qa),"scan2_Schur":float(schur),
            "history_sum_ranges":folded,"history_crosses_midpoint":any(lo<1<hi for lo,hi in folded),
            "scan2_p":p.tolist(),"wall_spectra":wall,"rival_both_walls_unstable":min(wall[1])>0.,
            "rival_interior_equilibrium":interior,
            "scan2_departure":departure,"horizon":case.tau,"exit_episodes":entries,"all_gap_events":events,
            "node1_upcrossings":up1,"terminal_gap":values[:,-1].tolist(),
            "rival_g1_events":g1_events,"rival_g1_max":float(max(growth)),
            "best_joint_quadrant_score":best_score,"logit_gap_floor":floor,
            "logit_gap_peak":float(scale),"samples":len(grid)}
    if geometry:
        try:
            callbacks, info = _original_paths(case,settings,False)
            result["geometry"] = _first_return(callbacks,info,case.tau,max(samples,180)) if callbacks else None
        except FAILURES as error:
            result["geometry_error"]=str(error)
    return result


def _vary(anchor, base_z, point, horizon, forward=False):
    da1, du, da0, shear, r_shift, s_shift = point
    rates=(anchor.alpha1[0]+da0,anchor.alpha1[1]+da1)
    r=anchor.rho1*np.exp(r_shift)
    s=r+(anchor.rho2-anchor.rho1)*np.exp(s_shift)
    if forward:
        start=sigmoid(logit(anchor.u0)+du+shear*np.array([-1.,1.]))
        return anchor._replace(rho1=float(r),rho2=float(s),alpha1=rates,u0=tuple(start),tau=horizon)
    target=sigmoid(base_z+du+shear*np.array([-1.,1.]))
    direction=np.array(rates)*target*(1-target)/r-(target-target[::-1])
    return _fixed_scan2(anchor.name,float(r),float(s),target,direction,horizon)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="raw AttackCase JSON")
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--samples",type=int,default=115)
    parser.add_argument("--horizon",type=float,default=30.)
    parser.add_argument("--replay-horizon",type=float,default=75.)
    parser.add_argument("--random",type=int,default=4)
    parser.add_argument("--steps",type=int,default=1,help="local recentering rounds in the growth/occupancy plane")
    parser.add_argument("--radius",type=float,default=1.)
    parser.add_argument("--replay",type=int,default=1)
    parser.add_argument("--only-seeds",action="store_true")
    parser.add_argument("--bridges",action="store_true",help="use forward midpoint and upper-interior scan-1 designs")
    parser.add_argument("--forward-perturb",action="store_true",help="perturb initial occupancy directly instead of inverse shooting")
    args=parser.parse_args()
    if not (args.samples>=48 and 1<=args.horizon<=args.replay_horizon<=1000 and 0<=args.random<=30
            and 0<=args.steps<=3 and 0<args.radius<=2.5 and 1<=args.replay<=4):
        parser.error("invalid bounded search budget")
    anchors=tuple(AttackCase(**json.loads(row)) for row in args.case) or (BRIDGES if args.bridges else SEEDS)
    rng=np.random.default_rng(args.seed)
    counts, probes = Counter(), {}
    spaces=[]
    for anchor in anchors:
        data,_=_normalize(anchor,SETTINGS[0])
        if data is None:
            spaces.append(None)
        else:
            chart,*_,z=data
            width=np.array([.32,.56,.24,.13,.17,.33]) if anchor.rho1>=1 else np.array([.55,.48,.45,.095,.24,.33])
            spaces.append((chart,z,args.radius*width))

    def run_one(index, normalized):
        key=index,tuple(normalized)
        if key in probes:
            return
        counts["attempts"]+=1
        case=None
        try:
            chart,z,width=spaces[index]
            if np.any(normalized):
                case=_vary(chart,z,width*np.array(normalized),args.horizon,args.forward_perturb)
            else:
                base=anchors[index]
                case=base._replace(alpha1=tuple(base.alpha1),u0=tuple(base.u0),tau=args.horizon)
            row=diagnose(case,SETTINGS[0],args.samples)
        except (TypeError,*FAILURES) as error:
            counts[str(error)]+=1
            probes[key]=(case,None)
            return
        probes[key]=(case,row)
        counts["ordered_straddling"]+=1
        counts["prehistory_crosses_midpoint"]+=row["history_crosses_midpoint"]
        counts["rival_both_walls_unstable"]+=row["rival_both_walls_unstable"]
        counts["at_least_one_Q3_entry"]+=bool(row["exit_episodes"])
        counts["at_least_one_node1_upcross"]+=bool(row["node1_upcrossings"])
        counts["any_actual_Q3_exit_up_node1"]+=any(e["true_exit"] for e in row["exit_episodes"])

    def q3_margin(row):
        return max((episode["best_normalized_remaining_node1"][1]
                    for episode in row["exit_episodes"] if episode["best_normalized_remaining_node1"]),default=-np.inf)

    def crossing_margin(row):
        return max((-event["logit_gap"][0]/row["logit_gap_peak"] for event in row["node1_upcrossings"]),default=-np.inf)

    objectives=(("Q3-exit-margin",q3_margin),("node1-zero-node0-margin",crossing_margin),
                ("joint-quadrant-score",lambda row:row["best_joint_quadrant_score"]
                 if row["best_joint_quadrant_score"] is not None else -np.inf))

    coupled=[(.5,.5,0.,.5,0.,0.),(.5,-.5,0.,.5,0.,0.),(-.5,.5,0.,-.5,0.,0.),
             (-.5,-.5,0.,-.5,0.,0.),(1.,.35,-.65,.8,0.,0.),(1.,-.35,.65,.8,0.,0.),
             (.8,.65,-.45,.65,.55,-.4),(.8,-.65,.45,.65,-.55,.4)]
    for index in range(len(anchors)):
        run_one(index,np.zeros(6))
        if not args.only_seeds:
            for point in (*coupled,*rng.uniform(-1.,1.,size=(args.random,6))):
                run_one(index,point)
            if anchors[index].name == SCHUR.name and spaces[index] is not None:
                chart,z,width=spaces[index]
                # Prescribe new scan occupations on both sides of the midpoint. At
                # high occupancies, shape the mixed rates and shear together so both velocities can remain negative.
                for occupancy, rate1, rate0, shear in ((.475,-.13,-.24,.008),(.505,-.20,-.28,.012),
                                                         (.89,.323,-.36,.070),(.93,.35,-.34,.071)):
                    shift=[rate1-chart.alpha1[1],logit(occupancy)-np.mean(z),
                           rate0-chart.alpha1[0],shear,0.,0.]
                    run_one(index,np.array(shift)/width)
    for step in range(0 if args.only_seeds else args.steps):
        valid=[(key,row) for key,(_,row) in probes.items() if row]
        for _,objective in objectives[:2]:
            options=[(key,row) for key,row in valid if np.isfinite(objective(row))]
            if options:
                (index,point),_=max(options,key=lambda entry:objective(entry[1]))
                for direction in coupled[:4]:
                    run_one(index,np.clip(np.array(point)+np.array(direction)/2**(step+1),-1.,1.))

    valid=[(key,row) for key,(_,row) in probes.items() if row]
    emit({"stage":"summary","counts":dict(counts),"nominated_horizon":args.replay_horizon})
    finalists={key:["control"] for key,_ in valid if not any(key[1])}
    for label,objective in objectives:
        ordered=sorted((entry for entry in valid if np.isfinite(objective(entry[1]))),
                       key=lambda entry:objective(entry[1]),reverse=True)
        for key,_ in ordered[:args.replay]:
            finalists.setdefault(key,[]).append(label)
    for key,row in valid:
        if any(e["true_exit"] for e in row["exit_episodes"]):
            finalists.setdefault(key,[]).append("actual-exit-scout")
    for key,labels in finalists.items():
        c,scout=probes[key]
        reports=[]
        for settings in SETTINGS:
            try:
                reports.append(diagnose(c._replace(tau=args.replay_horizon),settings,max(220,args.samples),geometry=True))
            except FAILURES as error:
                reports.append({"method":settings.method,"error":str(error)})
        exits=[[e for e in row.get("exit_episodes",()) if e["true_exit"]] for row in reports]
        verified=bool(all(exits) and abs(exits[0][0]["entry"]["time"]-exits[1][0]["entry"]["time"])<1e-5
                      and abs(exits[0][0]["next_event"]["time"]-exits[1][0]["next_event"]["time"])<1e-5)
        emit({"stage":"dual-replay","objectives":labels,"params":key[1],"verified_Q3_to_Q2":verified,
              "scout":scout,"original_replays":reports})


if __name__=="__main__":
    main()
