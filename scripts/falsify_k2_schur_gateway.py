"""Test the nonlinear T21 scan-2 Schur gateway on original K2 trajectories."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f, initial_velocity, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_ratio_clock import _fixed_scan2
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit


WALL = 1e-5
GROWTH_CAP = 3.5
Q_RANGE = (.05,.25)
SCHUR_FLOOR = 2e-11


def design(index, construction, q, r, ratio, height, start_contrast, terminal_contrast, horizon):
    """Reconstruct a nonuniform history, with growth measured in original units."""
    signs = np.array([1.,-1.])
    target = logit(q)+terminal_contrast*signs
    x = sigmoid(target)
    if not min(x)>=Q_RANGE[0] or not max(x)<=Q_RANGE[1]:
        raise ValueError("prescribed scan-2 state outside requested box")
    slow = np.exp(-2*r)
    contrast_guess = 2*r*(terminal_contrast-slow*start_contrast)/(1-slow)
    guess = -height+contrast_guess*signs
    s = r*ratio
    name = f"T21-{construction}-{index:04d}"
    if construction=="forward-target":
        initial = logit(q)+height+start_contrast*signs
        x0 = sigmoid(initial)
        if min(*x0,*(1-x0))<=WALL or sum(x0)>=.998:
            raise ValueError("designed scan-1 state outside below-diagonal history box")
        shot = shoot_alpha(r,initial,target,guess,SETTINGS[0],alpha_bound=GROWTH_CAP)
        case = AttackCase(name,r,s,tuple(shot.alpha),tuple(x0),horizon)
    else:
        physical_speed = x*(1-x)*(guess-r*f(target))
        case = _fixed_scan2(name,r,s,x,physical_speed/r,horizon)
    return case, x


def fit(case, settings, target=None):
    r,s = case.rho1,case.rho2
    alpha = np.asarray(case.alpha1)
    if not (1<=r<=5 and 1.5<=s/r<=4 and .08<=max(abs(alpha))<=GROWTH_CAP):
        raise ValueError("outside the original rate or order-one growth box")
    base, rival, speed, heterogeneity = shoot(case,settings,False)
    kappa = r/s
    delta = kappa*rival.alpha-alpha
    order = np.argsort(-delta)
    a,b,delta,z = (arr[order] for arr in (alpha,rival.alpha,delta,base.z))
    x = sigmoid(z)
    p = x*(1-x)
    spread = x[0]-x[1]
    w = p[1]**2/(p[0]*(p[0]+spread**2))
    jac11 = (p[0]+spread**2)/p[1]
    g = b-a-(s-r)*f(z)
    u,v = a-r*f(z),b-s*f(z)
    schur = g[0]+w*g[1]
    relative = schur/max(1e-30,abs(g[0])+abs(w*g[1]))
    proxy_time = (g[0]-g[1])/(2*r*abs(schur)) if schur<-SCHUR_FLOOR else None
    target_error = float(np.max(abs(sigmoid(base.z)-target))) if target is not None else None
    qualifies = (min(x)>=Q_RANGE[0]-1e-10 and max(x)<=Q_RANGE[1]+1e-10 and abs(spread)<.012
                 and delta[0]>delta[1]+1e-10 and delta[1]>1e-10 and g[0]>1e-10 and g[1]<-1e-10
                 and max(*u,*v)<-1e-9 and min(speed,heterogeneity)>1e-7 and max(abs(b))<=50
                 and (target_error is None or target_error<5e-9))
    return {"case":case._asdict(),"target":target,"target_error":target_error,"method":settings.method,
            "rtol":settings.rtol,"atol":settings.atol,"alpha2":rival.alpha,"node_order":order,
            "scan2":x,"scan2_spread":spread,"scan2_fit_logit_defect":float(np.max(abs(rival.residual))),
            "initial_spread":float(abs(np.diff(case.u0)[0])),"delta":delta,"g":g,"u_logit_speed":u,"v_logit_speed":v,
            "Schur":float(schur),"relative_Schur":float(relative),"weight":float(w),"A11":float(jac11),
            "damping_time":float(1/(r*jac11)),"approximate_downcross_time":proxy_time,
            "qualifies_scan":bool(qualifies),"Schur_negative":bool(schur<-SCHUR_FLOOR)}


def signed_events(times, values, fn, floor):
    events=[]
    active=np.flatnonzero(abs(values)>floor)
    for left,right in zip(active,active[1:]):
        if values[left]*values[right]>=0:
            continue
        bounds=[float(times[left]),float(times[right])]
        root=brentq(fn,*bounds,xtol=2e-13)
        events.append({"time":root,"bracket":bounds,"bracket_values":[values[left],values[right]],
                       "upward":bool(values[right]>0)})
    return events


def first_history(flow, alpha):
    if max(alpha)<=0:
        return {"maximum_sum":float(sum(sigmoid(flow.at(0.)))),"time":0.,"bound":"negative growth at both nodes"}
    times = np.linspace(0.,1.,97)

    def derivative(t):
        x=sigmoid(flow.at(t))
        return float(alpha@(x*(1-x)))

    values=np.array([derivative(t) for t in times])
    roots=signed_events(times,values,derivative,1e-12)
    candidates=np.r_[times,[hit["time"] for hit in roots]]
    sums=np.sum(sigmoid(flow.at(candidates)),axis=0)
    maximum=int(np.argmax(sums))
    return {"maximum_sum":float(sums[maximum]),"time":float(candidates[maximum]),"bound":"sampled with derivative roots"}


def trajectory(case, settings, report, samples):
    raw=(np.asarray(case.alpha1),np.asarray(report["alpha2"]))
    start=logit(case.u0)
    r,s=case.rho1,case.rho2
    if min(*case.u0,*(1-np.asarray(case.u0)))<=WALL or sum(case.u0)>=.999:
        return {"status":"scan-1 initial state outside requested box"}
    paths=[solve_flow(rho,alpha,start,1+case.tau,settings,dense_output=True) for rho,alpha in zip((r,s),raw)]
    history=[first_history(path,alpha) for path,alpha in zip(paths,raw)]
    if max(row["maximum_sum"] for row in history)>=1-1e-6:
        return {"status":"below-midpoint history guard failed","history":history}
    order=report["node_order"]
    a,b=(alpha[order] for alpha in raw)
    u,v=(lambda t, path=path: path.at(1+t)[order] for path in paths)
    z_u,z_v = u(0.),v(0.)
    mismatch=float(np.max(abs(z_v-z_u)))
    if mismatch>2e-10:
        return {"status":"independent original scan-2 alignment failed","original_scan2_logit_defect":mismatch}
    floor=max(2e-11,32*mismatch)
    time_pad=min(.03,max(2e-7,4*floor/min(abs(report["g"]))))
    duration=case.tau
    t_d=report["damping_time"]
    times=np.unique(np.r_[0.,np.linspace(0.,duration,samples),np.geomspace(1e-8,duration,samples),
                          t_d*np.geomspace(.001,min(15,duration/t_d),samples//2)])

    def gap(t):
        return v(t)-u(t)

    def g1(t):
        return float(b[1]-a[1]-(s-r)*f(v(t))[1])

    gap_values=gap(times)
    forcing=np.array([g1(t) for t in times])
    maxima=[(float(times[0]),forcing[0]),(float(times[-1]),forcing[-1])]
    for index in np.flatnonzero((forcing[1:-1]>forcing[:-2])&(forcing[1:-1]>=forcing[2:]))+1:
        peak=minimize_scalar(lambda t:-g1(t),method="bounded",bounds=(times[index-1],times[index+1]),
                             options={"xatol":1e-11})
        maxima.append((float(peak.x),g1(peak.x)))
    forcing_grid=np.unique(np.r_[times,[peak[0] for peak in maxima]])
    forcing_events=signed_events(forcing_grid,np.array([g1(t) for t in forcing_grid]),g1,5e-11)
    for hit in forcing_events:
        hit["rival_state"]=sigmoid(v(hit["time"]))
    first_up=next((event for event in forcing_events if event["upward"]),None)
    max_g=max(maxima,key=lambda item:item[1])
    post=times>time_pad
    gap_events=[]
    for node in range(2):
        observed=signed_events(times[post],gap_values[node,post],lambda t:float(gap(t)[node]),floor)
        for event in observed:
            at=event["time"]
            za,zb=u(at),v(at)
            slope=float((b-s*f(zb)-a+r*f(za))[node])
            wall=float(np.min(sigmoid(-abs(np.r_[za,zb]))))
            event.update(logit_gap=gap(at),rival_g1=g1(at),state_u=sigmoid(za),state_v=sigmoid(zb),
                         slope=slope,wall_distance=wall,
                         resolved_interior=bool(wall>1e-7 and abs(slope)>2e-9))
        gap_events.append(observed)
    down=next((event for event in gap_events[0] if not event["upward"] and event["resolved_interior"]),None)
    g_time=first_up["time"] if first_up else None
    positive_departure=np.flatnonzero(post&(gap_values[0]>floor))
    tail_decreasing=all(np.max(np.column_stack([initial_velocity(rho,alpha,point) for point in path(times).T]))<0
                        for rho,alpha,path in zip((r,s),(a,b),(u,v)))
    proxy=report["approximate_downcross_time"]
    perron=float(np.linalg.eigvalsh(np.array([[b[0]-s,s],[s,b[1]-s]]))[-1])
    g_limit=float(report["delta"][1]+(1-r/s)*perron) if perron<0 else None
    return {"status":"qualified original trajectory" if tail_decreasing and positive_departure.size else "post-scan guard failed",
            "history":history,"original_scan2_logit_defect":mismatch,"time_pad":time_pad,"gap_floor":floor,
            "terminal_logit_gap":gap_values[:,-1],"gap_minmax_after_pad":[[float(np.min(row[post])),float(np.max(row[post]))] for row in gap_values],
            "first_positive_departure":[float(times[positive_departure[0]]),float(gap_values[0,positive_departure[0]])] if positive_departure.size else None,
            "gap_events":gap_events,"first_downcross0":down,"first_up_g1":first_up,"g1_events":forcing_events,
            "g1_maximum":{"time":max_g[0],"value":max_g[1]},"g1_terminal":float(forcing[-1]),
            "zero_wall_rival_perron_rate":perron,"zero_wall_g1_limit":g_limit,
            "damping_over_first_up":t_d/g_time if g_time else None,
            "approximate_downcross_over_first_up":proxy/g_time if proxy is not None and g_time else None,
            "damping_over_observed_horizon":t_d/duration,"approximate_downcross_over_observed_horizon":proxy/duration if proxy is not None else None,
            "downcross_before_first_up":bool(down and first_up and down["time"]<g_time and down["rival_g1"]<-5e-11),
            "downcross_with_no_observed_up":bool(down and not first_up and down["rival_g1"]<-5e-11)}


def parameters(rng,index):
    if index<40:
        q=(.08,.15,.22,.12,.18)[(index//8)%5]
        r=(1.,2.,3.5,5.)[(index//2)%4]
        ratio=2.5 if (index//4)%2 else 3.5
        height=.5 if (index//2)%2 else .82
        d=.62 if (index//4)%2 else .95
        c=0.
    else:
        q=float(rng.uniform(.056,.244))
        r=float(rng.uniform(1.,5.))
        ratio=float(rng.uniform(1.5,4.))
        height=float(rng.uniform(.15,min(1.45,-logit(q)-.03)))
        d=float(rng.uniform(.12,1.42))
        c=0. if index%4!=0 else float(rng.uniform(-.017,.017))
    construction="backward-target" if index%2 else "forward-target"
    return construction,q,r,ratio,height,d,c


def replay(case,target,samples):
    checks=[]
    for settings in SETTINGS:
        try:
            report=fit(case,settings,target)
            checks.append({**report,"trajectory":trajectory(case,settings,report,samples) if report["qualifies_scan"] else {}})
        except FAILURES as error:
            checks.append({"method":settings.method,"error":str(error)})
    sector=all(item.get("qualifies_scan") and item.get("Schur_negative") and
               item.get("trajectory",{}).get("status")=="qualified original trajectory" for item in checks)
    events=[item.get("trajectory",{}).get("first_downcross0") for item in checks]
    first_up=[item.get("trajectory",{}).get("first_up_g1") for item in checks]
    same_down=bool(sector and all(events) and abs(events[0]["time"]-events[1]["time"])<1e-6)
    same_up=bool(sector and all(first_up) and abs(first_up[0]["time"]-first_up[1]["time"])<1e-6)
    return {"case":case._asdict(),"checks":checks,"verified_sector":sector,"verified_downcross":same_down,
            "verified_g1_up":same_up,"verified_ordering":bool(same_down and same_up and all(
                row["trajectory"]["downcross_before_first_up"] for row in checks))}


def run(seed,count,samples,finalists,horizon):
    rng=np.random.default_rng(seed)
    counts, results=Counter(),[]
    for index in range(count):
        params=parameters(rng,index)
        counts[params[0]+" attempts"]+=1
        try:
            case,target=design(index,*params,horizon)
            report=fit(case,SETTINGS[0],target)
        except FAILURES:
            counts[params[0]+" construction or fit errors"]+=1
            continue
        counts["fitted"]+=1
        if not report["qualifies_scan"]:
            counts["outside strict scan sector"]+=1
            continue
        if not report["Schur_negative"]:
            counts["Schur nonnegative"]+=1
            continue
        try:
            tail=trajectory(case,SETTINGS[0],report,samples)
        except FAILURES:
            counts["trajectory errors"]+=1
            continue
        counts[tail["status"]]+=1
        if tail["status"]=="qualified original trajectory":
            results.append((case,target,report,tail))
            counts["g1_up"]+=tail["first_up_g1"] is not None
            counts["delta_z0_down"]+=tail["first_downcross0"] is not None
            counts["down_before_up"]+=tail["downcross_before_first_up"]
            counts["down_without_observed_up"]+=tail["downcross_with_no_observed_up"]
        emit({"kind":"scout","construction":params[0],**report,"trajectory":tail})
    chosen={}
    for key,filter_by,score in (
        ("actual node-0 downcross",lambda row:row[3]["first_downcross0"] is not None,lambda row:row[3]["first_downcross0"]["time"]),
        ("smallest predicted-time ratio",lambda row:row[3]["first_up_g1"] is not None,lambda row:row[3]["approximate_downcross_over_first_up"]),
        ("smallest damping ratio",lambda row:row[3]["first_up_g1"] is not None,lambda row:row[3]["damping_over_first_up"]),
        ("most negative relative Schur",lambda row:True,lambda row:row[2]["relative_Schur"]),
        ("nearest g1 without observed up",lambda row:row[3]["first_up_g1"] is None,lambda row:-row[3]["g1_maximum"]["value"]),
    ):
        for row in sorted(filter(filter_by,results),key=score)[:finalists]:
            chosen.setdefault(row[0].name,(row,[]))[1].append(key)
    for (case,target,_,_),labels in chosen.values():
        check=replay(case,target,max(240,2*samples))
        counts["verified_replays"]+=check["verified_sector"]
        counts["verified_downcross"]+=check["verified_downcross"]
        counts["verified_g1_up"]+=check["verified_g1_up"]
        counts["verified_ordering"]+=check["verified_ordering"]
        emit({"kind":"replay","reasons":labels,**check})
    emit({"kind":"summary","seed":seed,"counts":counts})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20261224)
    parser.add_argument("--count",type=int,default=192)
    parser.add_argument("--samples",type=int,default=110)
    parser.add_argument("--horizon",type=float,default=16.)
    parser.add_argument("--finalists",type=int,default=2)
    parser.add_argument("--case",help="replay one original AttackCase JSON")
    args=parser.parse_args()
    if min(args.count,args.finalists)<0 or args.samples<32 or not 4<=args.horizon<=40:
        parser.error("invalid case count, sampling or horizon")
    if args.case:
        emit({"kind":"replay",**replay(AttackCase(**json.loads(args.case)),None,max(240,args.samples))})
    else:
        run(args.seed,args.count,args.samples,args.finalists,args.horizon)


if __name__=="__main__":
    main()
