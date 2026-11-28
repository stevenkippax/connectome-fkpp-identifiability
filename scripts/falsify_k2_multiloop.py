"""Trace elementary loops and incremental original-clock lag on decreasing K2 pairs."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from falsify_k2_async_intersections import _solver_agreement, _trajectory_callbacks, _verify
from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import fields as clock_density, perturb
from falsify_k2_clock_lag import _inverse_chart
from falsify_k2_clock_warp import NEGATIVE, SECOND
from falsify_k2_flow import f, initial_velocity, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow
from falsify_k2_lag_sign import FAILURES, SEEDS, SETTINGS, _original_paths
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


STATE_ATOL = 1e-11
LOGIT_STATE_ATOL = 1e-10
ANGLE_FLOOR = 1e-6
WALL_FLOOR = 1e-7
SPEED_FLOOR = 1e-9
ANCHORS = (*SEEDS[:-1], NEGATIVE, SECOND, UPWARD_POCKET)


def near_uniform_case(name, r, s, q, speed, d, k):
    z = float(logit(q)) + .5*d*np.array([1.,-1.])
    alpha = speed+r*f(z)+k*d**3*np.array([1.,-1.])
    return AttackCase(name,r,s,tuple(alpha.tolist()),tuple(sigmoid(z).tolist()),12.)


def near_uniform_controls():
    for d in (.2,.08):
        yield near_uniform_case(f"same-sign-forcing-double-d{d:g}",.7,1.4,.8,-1.5,d,-.045)
        for k in (0.,-.014):
            yield near_uniform_case(f"q75-d{d:g}-k{k:g}",.3,.7,.75,-.8,d,k)


def near_uniform_proposals(count, rng):
    mesh = [(float(q),float(k)) for q in np.linspace(.695,.825,14) for k in
            (-.04,-.027,-.020,-.014,-.010,-.007,-.004,-.002,0.,.002,.005,.010,.018,.028,.04)]
    for i in rng.permutation(len(mesh))[:count]:
        q,k = mesh[i]
        yield near_uniform_case(f"qk-{i:03d}-q{q:g}-k{k:g}",.3,.7,q,-.8,.2,k)


def _shared_fields(z, case, meta):
    r,s = case.rho1,case.rho2
    a,b,d = (np.asarray(meta[key]) for key in ("normalized_alpha1","normalized_alpha2","delta"))
    mixing = f(z)
    base,rival = a-r*mixing,b-s*mixing
    g = d+(1-r/s)*rival
    p = sigmoid_prime(z)
    return {"state":sigmoid(z),"g":g,"W_A":float(d[1]*base[0]-d[0]*base[1]),
            "p_difference":float(p[0]-p[1]),"base_logit_velocity":base,"rival_logit_velocity":rival,
            "strict_straddling":bool(g[0]>1e-9 and g[1]<-1e-9)}


def _sign(interval):
    return "positive" if interval[0] > 0. else "negative" if interval[1] < 0. else "indeterminate"


def _loop(left, right, y_sign, probes):
    prev = np.array([left["t_u"],left["t_v"]])
    end = np.array([right["t_u"],right["t_v"]])
    lag = right["clock_lag"]-left["clock_lag"]
    a,b = left["clock_lag_bounds"],right["clock_lag_bounds"]
    bounds = [b[0]-a[1],b[1]-a[0]]
    elapsed = end-prev
    # Clock intervals must also separate in each trajectory.
    separated = all(right[f"elapsed_bounds_{axis}"][0]>left[f"elapsed_bounds_{axis}"][1] for axis in ("u","v"))
    return {"phase_sign": "positive" if y_sign > 0 else "negative", "from":prev,"to":end,
            "incremental_times":elapsed,"incremental_lag":lag,"incremental_lag_bounds":bounds,
            "lag_sign":_sign(bounds),"separated":separated,
            "phase_probes":len(probes),"phase_gap_range":[min(probes),max(probes)]}


def study(case, settings, samples, *, evidence_times=None):
    callbacks, meta = _original_paths(case,settings,False)
    if callbacks is None or not (meta["strict_delta_order"] and meta["scan2_independent_decreasing"]):
        return {**meta,"status":"outside strict decreasing Regime A"}
    paths, physical, origins, gap, tangent = _trajectory_callbacks(*callbacks,logits=True)
    scan2 = _shared_fields(paths[0](0.),case,meta)
    duration = case.tau
    time = np.unique(np.r_[0.,np.linspace(0.,duration,samples),np.geomspace(1e-8,duration,samples)])
    charts = [_inverse_chart(path,-1,time,path(time),1) for path in paths]
    if any(chart is None for chart in charts):
        return {**meta,"status":"unresolved decreasing chart"}
    u,v = charts
    low, high = max(u[0][0],v[0][0]),min(u[0][-1],v[0][-1])
    if high-low < 1e-7:
        return {**meta,"status":"unresolved shared-coordinate span"}
    floor = max(4*STATE_ATOL,8*float(np.max(abs(origins[1]-origins[0]))))

    @lru_cache(maxsize=4096)
    def probe(position):
        try:
            tu,zu = u[2](position)
            tv,zv = v[2](position)
        except ValueError:
            return None
        x1 = float(sigmoid(-position))
        u0,v0 = float(sigmoid(zu)),float(sigmoid(zv))
        wall = min(u0,v0,x1,1-u0,1-v0,1-x1)
        fu,fv = callbacks[2](tu),callbacks[3](tv)
        if wall<=WALL_FLOOR or np.max(np.r_[fu,fv]) >= -SPEED_FLOOR:
            return None
        return {"position":float(position),"x1":x1,"y":float(sigmoid_difference(zv,zu)),
                "derivative":float(fv[0]/fv[1]-fu[0]/fu[1]),"clocks":(tu,tv),"wall":wall}

    @lru_cache(maxsize=2048)
    def fixed_bounds(position, logit_bound):
        if logit_bound:
            start,end = position-LOGIT_STATE_ATOL,position+LOGIT_STATE_ATOL
        else:
            x1 = float(sigmoid(-position))
            start,end = -logit(x1+STATE_ATOL),-logit(x1-STATE_ATOL)
        if not low < start < end < high:
            return None
        try:
            entries = np.array([[chart[2](start),chart[2](end)] for chart in charts])
        except ValueError:
            return None
        if logit_bound:
            phase = [float(sigmoid_difference(entries[1,1,1]-LOGIT_STATE_ATOL,entries[0,0,1]+LOGIT_STATE_ATOL)),
                     float(sigmoid_difference(entries[1,0,1]+LOGIT_STATE_ATOL,entries[0,1,1]-LOGIT_STATE_ATOL))]
        else:
            phase = [float(sigmoid_difference(entries[1,1,1],entries[0,0,1]))-2*STATE_ATOL,
                     float(sigmoid_difference(entries[1,0,1],entries[0,1,1]))+2*STATE_ATOL]
        return entries[:,:,0],phase

    def fixed_verify(root, edge, direction, logit_bound):
        # A monotone common-coordinate interval couples the two clocks.
        # Bounds propagate STATE_ATOL through each inverse without independent
        # two-time face tests on nearly parallel trajectories.
        narrowed = []
        for point,expected in zip(edge,(direction,-direction)):
            bound = fixed_bounds(point,logit_bound)
            if bound is None or _sign(bound[1])!=("positive" if expected>0 else "negative"):
                return None
            inner = root["position"]
            for _ in range(15):
                mid = (point+inner)/2
                candidate = fixed_bounds(mid,logit_bound)
                if candidate is not None and _sign(candidate[1])==_sign(bound[1]):
                    point,bound = mid,candidate
                else:
                    inner = mid
            narrowed.append((point,bound))
        velocities = [callback(t) for callback,t in zip(callbacks[2:],root["clocks"])]
        scaled = float(np.linalg.det(np.column_stack(velocities))/np.prod([np.linalg.norm(x) for x in velocities]))
        slopes = [probe(q)["derivative"] for q in np.linspace(narrowed[0][0],narrowed[1][0],7)]
        if abs(scaled)<1e-9 or min(direction*value for value in slopes)<=0.:
            return None
        clocks = np.asarray(root["clocks"])
        earliest,latest = narrowed[0][1][0][:,0],narrowed[1][1][0][:,1]
        states = [path(t) for path,t in zip(physical,clocks)]
        departure = np.max(abs(np.asarray(states)-origins),axis=1)
        if min(earliest)<=0. or max(latest)>=duration or min(departure)<=32*STATE_ATOL:
            return None
        gap_vector = gap(clocks)
        if np.max(abs(gap_vector))>STATE_ATOL/4.:
            return None
        if logit_bound:
            state_bounds = [np.column_stack((sigmoid(path(t1)-LOGIT_STATE_ATOL),sigmoid(path(t0)+LOGIT_STATE_ATOL)))
                            for path,t0,t1 in zip(paths,earliest,latest)]
        else:
            state_bounds = [np.column_stack((path(t1)-STATE_ATOL,path(t0)+STATE_ATOL))
                            for path,t0,t1 in zip(physical,earliest,latest)]
        wall = min(float(np.min(np.minimum(x[:,0],1-x[:,1]))) for x in state_bounds)
        if wall<=WALL_FLOOR:
            return None
        return {"t_u":float(clocks[0]),"t_v":float(clocks[1]),"clock_lag":float(clocks[1]-clocks[0]),
                "clock_lag_bounds":[float(earliest[1]-latest[0]),float(latest[1]-earliest[0])],
                "scaled_det":scaled,"physical_gap":gap_vector,"state_u":states[0],"state_v":states[1],
                "state_bounds_u":state_bounds[0],"state_bounds_v":state_bounds[1],
                "elapsed_bounds_u":[earliest[0],latest[0]],"elapsed_bounds_v":[earliest[1],latest[1]],
                "minimum_wall_distance":wall,"departure_inf":departure,"verification":"fixed-coordinate",
                "coordinate_error_chart":"logit" if logit_bound else "physical",
                "coordinate_error_floor":LOGIT_STATE_ATOL if logit_bound else STATE_ATOL,
                "verified_phase_coordinate_bracket":[float(sigmoid(-q)) for q,_ in narrowed],
                "verified_phase_sign_bounds":[entry[1][1] for entry in narrowed],"sampled_phase_slopes":slopes}

    def later_t17(left,right):
        a,b,d = (np.asarray(meta[key]) for key in ("normalized_alpha1","normalized_alpha2","delta"))

        def phase(x):
            position = -logit(x)
            tu,zu = u[2](position)
            tv,zv = v[2](position)
            return tu,tv,zu,zv,float(sigmoid_difference(zv,zu))

        valid = []
        for x1 in np.linspace(right["coordinate"],left["coordinate"],34):
            try:
                row = clock_density(float(x1),phase,a,b,d,case.rho1,case.rho2)
            except FAILURES:
                continue
            valid.append({key:row[key] for key in ("x1","y","t17_N","t17_normalized","t17_density")})
        return {"evaluated":len(valid),"minimum_N":min(valid,key=lambda point:point["t17_N"],default=None),
                "maximum_N":max(valid,key=lambda point:point["t17_N"],default=None),
                "negative_N":sum(row["t17_N"]<0 for row in valid)}

    fraction = np.unique(np.r_[np.geomspace(1e-9,.12,samples//2),np.linspace(.001,.999,samples),
                                1.-np.geomspace(1e-9,.05,samples//2)])
    positions = (low+(high-low)*fraction).tolist()
    turns = []
    for a,b in zip(positions,positions[1:]):
        left,right=probe(a),probe(b)
        if left is None or right is None or left["derivative"]*right["derivative"]>=0.:
            continue
        try:
            t = float(brentq(lambda q:probe(float(q))["derivative"],a,b,xtol=8e-14))
        except (ValueError,TypeError):
            continue
        turns.append(t)
    maybe_tangent = [point for q in set(turns) if (point := probe(q)) is not None
                     and abs(point["y"])<=floor and min(point["clocks"])>.001]
    tangent_positions = {row["position"] for row in maybe_tangent}
    positions = sorted(set(positions+turns))
    origin = {"t_u":0.,"t_v":0.,"clock_lag":0.,"clock_lag_bounds":[0.,0.],
              "elapsed_bounds_u":[0.,0.],"elapsed_bounds_v":[0.,0.]}
    previous = origin
    prior = None
    loops, events, rejected, valid = [],[],[],[]
    signs = []
    departure = np.sign(meta["scan2_W_A"])
    for q in positions:
        point = probe(q)
        if point is None:
            if prior is not None:
                previous = prior = None
                signs = []
            continue
        valid.append(point)
        if point["position"] in tangent_positions:
            previous = prior = None
            signs = []
            continue
        if abs(point["y"])<=floor:
            continue
        if prior is None and previous is origin and point["y"]*departure<=0.:
            previous = None
        if prior is not None and prior["y"]*point["y"]<0.:
            edge = (prior["position"],point["position"])
            try:
                root = probe(float(brentq(lambda k:probe(float(k))["y"],*edge,xtol=7e-14)))
                event,reason = _verify(np.asarray(root["clocks"]),duration,physical,gap,tangent,origins,
                                       STATE_ATOL,WALL_FLOOR,ANGLE_FLOOR,1e-8)
                if event is None:
                    event = fixed_verify(root,edge,np.sign(prior["y"]),False)
                if event is None or _sign(event["clock_lag_bounds"])=="indeterminate":
                    event = fixed_verify(root,edge,np.sign(prior["y"]),True) or event
            except (ValueError,ArithmeticError,TypeError,np.linalg.LinAlgError):
                event,reason = None,"inverse bracket unresolved"
            bracket = {"coordinate_bracket":[prior["x1"],point["x1"]],"phase_bracket":[prior["y"],point["y"]]}
            if event is None or event["scaled_det"]*prior["y"]>=0.:
                rejected.append({**bracket,"reason":reason or "incompatible tangent orientation"})
                previous = None
            else:
                shared = _shared_fields(paths[0](event["t_u"]),case,meta)
                event.update(bracket,coordinate=root["x1"],previous_loop_resolved=previous is not None,shared=shared)
                events.append(event)
                if previous is not None:
                    loop = _loop(previous,event,prior["y"],signs)
                    if loop["separated"]:
                        if previous is not origin and loop["phase_sign"]=="positive":
                            loop["t17"] = later_t17(previous,event)
                            loop["left_straddling"] = previous["shared"]["strict_straddling"]
                            loop["left_variance_ordered"] = previous["shared"]["p_difference"]>1e-9
                        loops.append(loop)
                previous = event
            signs = []
        signs.append(point["y"])
        prior = point

    after = [point for point in valid if events and point["x1"]<events[0]["coordinate"]]
    first = events[0] if events else None
    trace_check = [path(evidence_times).tolist() for path in paths] if evidence_times is not None else None
    return {**meta,"status":"traced","scan2_fields":scan2,"events":events,"loops":loops,"fixed_clock_logits":trace_check,
            "rejected":rejected,"near_tangencies":maybe_tangent,
            "phase_sign_floor":floor,"phase_probes":len(valid),"mesh_phase_points":len(positions),
            "eligible_interval":[valid[-1]["x1"],valid[0]["x1"]] if valid else None,
            "after_first_probes":len(after),"after_first_coordinate_span":first["coordinate"]-after[-1]["x1"] if after else 0.,
            "after_first_elapsed":[after[-1]["clocks"][0]-first["t_u"],after[-1]["clocks"][1]-first["t_v"]] if after else None}


def archive_cases(paths, limit, rng):
    candidates = {}
    for path in paths:
        with Path(path).open() as data:
            for line in data:
                row = json.loads(line)
                if row.get("status")!="qualified positive loop" and not row.get("intersections"):
                    continue
                if "case" not in row or "rho1" not in row["case"]:
                    continue
                event = row.get("first_return") or row["intersections"][0]
                case = AttackCase(**row["case"])
                key = case.rho1,case.rho2,*case.alpha1,*case.u0
                candidates.setdefault(key,(abs(event["scaled_det"]),case))
    ordered = sorted(candidates.values(),key=lambda item:item[0])
    take = min(limit,len(ordered))
    fixed = min((take+1)//2,len(ordered))
    selected = ordered[:fixed]+[ordered[i] for i in rng.choice(np.arange(fixed,len(ordered)),size=take-fixed,replace=False)]
    return len(ordered),[case for _,case in selected]


def _replay(case, scout, samples):
    rows = []
    evidence_times = np.unique([0.,*(t for event in scout["events"] for axis in ("u","v")
                                    for t in (event[f"t_{axis}"],*event[f"elapsed_bounds_{axis}"]))])
    for settings in SETTINGS:
        try:
            rows.append(study(case,settings,max(2*samples,192),evidence_times=evidence_times))
        except FAILURES as exc:
            rows.append({"method":settings.method,"status":"error","error":str(exc)})
    events,loops = scout["events"],scout["loops"]
    both = all(row["status"]=="traced" and len(row["events"])==len(events) and len(row["loops"])==len(loops)
               for row in rows)
    logit_difference = float(np.max(abs(np.asarray(rows[0]["fixed_clock_logits"])
                                        -np.asarray(rows[1]["fixed_clock_logits"])))) if both else None
    logit_control = (both and (logit_difference < LOGIT_STATE_ATOL
                     or not any(event.get("coordinate_error_chart")=="logit" for row in rows for event in row["events"])))
    agree = (both and all(_solver_agreement(a,b) and _solver_agreement(a,old)
                          for a,b,old in zip(rows[0]["events"],rows[1]["events"],events))
             and all(a["phase_sign"]==b["phase_sign"]==old["phase_sign"]
                     and a["lag_sign"]==b["lag_sign"]==old["lag_sign"]
                     for a,b,old in zip(rows[0]["loops"],rows[1]["loops"],loops)) and logit_control)
    return {"case":case._asdict(),"agreed":bool(agree),"cross_solver_fixed_clock_logit_difference":logit_difference,
            "results":rows}


def coincidence_controls():
    for settings in SETTINGS:
        for name,initial,a,b,r,s in (
            ("uniform matched original",(.72,.72),(-.7,-.7),(-.7,-.7),.12,.32),
            ("proportional original fields",(.72,.83),(-.7,-.4),(-1.4,-.8),.12,.24),
            ("matched invariant anti-diagonal",(.25,.75),(.7,-.7),None,.15,.20),
        ):
            case = AttackCase(name,r,s,a,initial,4.)
            z0 = logit(initial)
            if b is None:
                _,shot,_,_ = shoot(case,settings,False)
                b = shot.alpha
            u = solve_flow(r,a,z0,4.,settings,dense_output=True)
            v = solve_flow(s,b,z0,4.,settings,dense_output=True)
            ts = np.linspace(0.,2.,21)
            u_values,v_values = sigmoid(u.at(ts)),sigmoid(v.at(ts/2 if "proportional" in name else ts))
            if "anti-diagonal" in name:
                relation = max(np.max(abs(np.sum(x,axis=0)-1)) for x in (u_values,v_values))
                alpha_residual = float(abs(sum(b)))
            else:
                relation = np.max(abs(u_values-v_values))
                alpha_residual = None
            physical = sigmoid(u.at(1.))
            reference_velocity = initial_velocity(r,np.asarray(a),logit(physical))
            emit({"stage":"coincidence-control","case":case._asdict(),"method":settings.method,"alpha2":b,
                  "scan2_defect":np.max(abs(sigmoid(u.at(1.))-sigmoid(v.at(1.)))),"relation_defect":relation,
                  "anti_diagonal_growth_symmetry_defect":alpha_residual,"base_velocity_at_scan2":reference_velocity})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[])
    parser.add_argument("--archive",action="append",default=[])
    parser.add_argument("--archive-limit",type=int,default=72)
    parser.add_argument("--count",type=int,default=30,help="local perturbations of the named controls")
    parser.add_argument("--near-uniform",action="store_true",help="use the cubic-contrast double-loop controls and a bounded q,k grid")
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--horizon",type=float,default=60.)
    parser.add_argument("--seed",type=int,default=20261213)
    parser.add_argument("--verify",type=int,default=3)
    args = parser.parse_args()
    if not (0<=min(args.count,args.archive_limit) and 24<=args.samples<=512 and .01<=args.horizon<=1000 and args.verify>=1):
        parser.error("invalid search budget")
    rng = np.random.default_rng(args.seed)
    records,archive = archive_cases(args.archive,args.archive_limit,rng)
    if args.case:
        proposals = [AttackCase(**json.loads(raw)) for raw in args.case]
    elif args.near_uniform:
        proposals = [*near_uniform_controls(),*near_uniform_proposals(args.count,rng)]
    else:
        proposals = [*ANCHORS,*archive]
    for i in range(args.count if not args.case and not args.near_uniform else 0):
        anchor = ANCHORS[i%len(ANCHORS)]
        position = rng.uniform(-1.,1.,6)*np.array([.18,.28,.105,.12,.26,.25])
        proposals.append(perturb(anchor,position,f"loop-near-{anchor.name}-{i:02d}"))
    counts,candidates,seen = Counter(),[],set()
    coverage = []
    for case in proposals:
        key = case.rho1,case.rho2,*case.alpha1,*case.u0
        if key in seen:
            continue
        seen.add(key)
        totals = case._replace(tau=args.horizon)
        counts["unique_attempted"] += 1
        try:
            row = study(totals,SETTINGS[0],args.samples)
        except FAILURES as exc:
            emit({"stage":"scout-error","case":totals._asdict(),"error":str(exc)})
            counts["numerically_unresolved"] += 1
            continue
        counts[row["status"]] += 1
        emit({"stage":"scout",**row})
        if row["status"] != "traced":
            continue
        counts["qualifying_phase_probes"] += row["phase_probes"]
        counts["after_first_phase_probes"] += row["after_first_probes"]
        counts["cases_probed_after_first"] += row["after_first_probes"]>0
        counts["cases_with_returns"] += bool(row["events"])
        counts["cases_with_multireturns"] += len(row["events"])>=2
        counts["strict_straddling_traces"] += row["scan2_fields"]["strict_straddling"]
        counts["strict_straddling_multireturns"] += row["scan2_fields"]["strict_straddling"] and len(row["events"])>=2
        counts["unresolved_crossings"] += len(row["rejected"])
        counts["near_tangencies"] += len(row["near_tangencies"])
        counts["later_elementary_loops"] += sum(min(loop["from"])>0 for loop in row["loops"])
        counts["later_positive_y_loops"] += sum(min(loop["from"])>0 and loop["phase_sign"]=="positive" for loop in row["loops"])
        counts.update(f"{loop['phase_sign']}_phase_{loop['lag_sign']}_increment" for loop in row["loops"])
        if row["after_first_probes"]:
            coverage.append((row["after_first_coordinate_span"],*row["after_first_elapsed"]))
        if row["events"]:
            candidates.append((totals,row))
    pick = {case.name:(case,row) for case,row in candidates if len(row["events"])>=2}
    for sign in ("positive","negative"):
        best = sorted(((case,row) for case,row in candidates if row["loops"] and row["loops"][0]["phase_sign"]==sign),
                      key=lambda item:item[1]["after_first_coordinate_span"],reverse=True)
        for case,row in best[:args.verify]:
            pick.setdefault(case.name,(case,row))
    for case,row in pick.values():
        report = _replay(case,row,args.samples)
        counts["agreed_replays"] += report["agreed"]
        counts["confirmed_multireturns"] += bool(report["agreed"] and len(row["events"])>=2)
        emit({"stage":"replay",**report})
    coincidence_controls()
    emit({"stage":"summary","counts":dict(counts),"archive_available":records,"archive_selected":len(archive),
          "horizon":args.horizon,"max_after_first_coordinate_span":max((x[0] for x in coverage),default=None),
          "max_after_first_elapsed_u":max((x[1] for x in coverage),default=None),
          "max_after_first_elapsed_v":max((x[2] for x in coverage),default=None)})


if __name__ == "__main__":
    main()
