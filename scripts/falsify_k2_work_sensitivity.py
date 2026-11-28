"""Search upward K·y zeros on the scan-constrained infinitesimal K2 branch."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.optimize import brentq, differential_evolution

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, initial_velocity, logit, sigmoid, sigmoid_difference,
    sigmoid_prime, solve_constrained, solve_flow,
)
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import _event, _slope_metrics


SCOUT = SolverSettings(1e-12, 1e-14, "auto")
REPLAYS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)
INITIAL_FLOOR = 1e-8
WALL_FLOOR = 1e-7
VECTOR_FLOOR = 1e-8
P_FLOOR = 1e-16
J_RATIO_FLOOR = 1e-9
BALANCE = AttackCase("balance", .001, .002250046315746529, (3.7803728534517362, .4748456142883185),
                     (.004897422870352031, .001457735630228775), 16.532742913090708)
SEEDS = (
    BALANCE,
    AttackCase("level-return", .0025, .0077, (6., .32), (.05,.18), 12.),
    AttackCase("both-moving", .005814974893409488, .008368559083935972, (.3939146528397208,.19328469412721064),
               (.010476902852837155,.0012405417675484024), 24.04),
    AttackCase("mixed-plunge", .01,.02, (.03,-15.), (.93,.9999546000702375), 30.),
    AttackCase("mixed-wall-threshold", .0025,.0077, (6.,-.002501457725947521), (.05,.18), 339.),
    AttackCase("mixed-interior", .17547888270240236,.610846949612748, (-.8200660799064746,.22245347319900513),
               (.4118196202660086,.8596866209374964), 2.),
)


def _dot(x, y):
    return np.sum(x*y, axis=0)


def _lap(x):
    return x-x[::-1]


def metrics(z, w, rho, alpha, h):
    """Fields and slope limits in physical occupancies."""
    shape = (2,) + (1,)*(z.ndim-1)
    a, h = alpha.reshape(shape), h.reshape(shape)
    p = sigmoid_prime(z)
    contrast = sigmoid_difference(z[0],z[1])
    lap = np.stack((contrast,-contrast))
    one_minus_twice_x = -np.tanh(z/2)
    force = a*p-rho*lap
    k = h*p-lap
    y = p*w
    jf_k = a*one_minus_twice_x*k-rho*_lap(k)
    jk_force = h*one_minus_twice_x*force-_lap(force)
    jk_k = h*one_minus_twice_x*k-_lap(k)
    j = _dot(jf_k+jk_force,y)
    k2 = _dot(k,k)
    norm_imbalance = 2*_dot(y,jk_k)
    with np.errstate(divide="ignore",invalid="ignore"):
        normalized = j/k2
        relative_balance = norm_imbalance/k2
    return {"P":_dot(k,y),"P_slope":k2+j,"j":j,"K_squared":k2,"j_over_K_squared":normalized,
            "P_slope_over_K_squared":1.+normalized,
            "norm_imbalance":norm_imbalance,"norm_imbalance_over_K_squared":relative_balance,
            "wall_margin":np.min(sigmoid(-abs(z)),axis=0),"y_norm":np.linalg.norm(y,axis=0),
            "force_norm":np.linalg.norm(force,axis=0),"F":force,"K":k,"y":y}


def _finite_point(values):
    return {key: value if np.ndim(value) else float(value) if np.isfinite(value) else None
            for key,value in values.items()}


def _root(measure, edge):
    p_at = lambda t: float(measure(t)["P"])
    signed = [p_at(t) for t in edge]
    if not signed[0] < -P_FLOOR < P_FLOOR < signed[1]:
        return None
    elapsed = float(brentq(p_at,*edge,xtol=5e-13))
    row = measure(elapsed)
    issues = []
    if row["P_slope"] <= max(1e-14,1e-9*row["K_squared"]):
        issues.append("unresolved upward slope")
    if min(row["y_norm"],row["force_norm"],np.sqrt(row["K_squared"])) < VECTOR_FLOOR:
        issues.append("unresolved field or sensitivity")
    if row["wall_margin"] < WALL_FLOOR:
        issues.append("near occupancy wall")
    return {"tau":elapsed,"bracket":list(edge),"P_bracket":signed,"issues":issues,"resolved":not issues,
            **_finite_point(row)}


def _trajectory(case, horizon, settings, unreset):
    rho, alpha, start = case.rho1,np.asarray(case.alpha1),np.asarray(case.u0)
    if not (.001 <= rho <= 1000 and np.max(abs(alpha)) <= 50 and np.all((1e-5 <= start) & (start <= 1-1e-5))):
        raise ValueError("outside parameter box")
    initial = logit(start)
    speed = float(np.linalg.norm(initial_velocity(rho,alpha,initial)))
    heterogeneity = float(abs(start[0]-start[1])+abs(alpha[0]-alpha[1]))
    if min(speed,heterogeneity) < INITIAL_FLOOR:
        raise NumericalError("initial equilibrium or uniform exclusion")
    first = solve_flow(rho,alpha,initial,1.,settings,sensitivities=True)
    h = branch_derivative(first)
    shot_jacobian = float(np.linalg.cond(first.sensitivity[:,1:]))
    if not np.isfinite(shot_jacobian) or shot_jacobian > 1e8:
        raise NumericalError("unresolved scan-2 sensitivity Jacobian")
    if unreset:
        solution = solve_flow(rho,alpha,initial,1+horizon,settings,sensitivities=True,dense_output=True)

        def response(t):
            columns = solution.sensitivity_at(1+t)
            return columns[:,0]+np.einsum("ij...,j->i...",columns[:,1:],h)

        def evaluate(t):
            return metrics(solution.at(1+t),response(t),rho,alpha,h)

        scan2_defect = float(np.max(abs(response(0.))))
    else:
        solution = solve_constrained(rho,alpha,first.z,h,horizon,settings,dense_output=True)

        def evaluate(t):
            return metrics(solution.at(t),solution.sensitivity_at(t)[:,0],rho,alpha,h)

        scan2_defect = float(np.max(abs(first.sensitivity[:,0]+first.sensitivity[:,1:]@h)))
    return evaluate, {"case":case._asdict(),"initial_speed":speed,"initial_heterogeneity":heterogeneity,
                      "scan2_logit_sensitivity_defect":scan2_defect,"scan2_jacobian_condition":shot_jacobian,
                      "scan2_state":sigmoid(first.z),"alpha_prime":h,"requested_method":settings.method,
                      "actual_methods":[first.method,solution.method],"rtol":settings.rtol,"atol":settings.atol,
                      "original_unreset":unreset}


def locate(case, horizon, samples, settings=SCOUT, *, unreset=False):
    measure, info = _trajectory(case,horizon,settings,unreset)
    grid = np.unique(np.r_[np.geomspace(.001,horizon,samples),np.linspace(.001,horizon,samples),
                          np.linspace(.001,min(horizon,4.),max(12,samples//3))])
    slope = measure(grid)["P_slope"]
    turns = [brentq(lambda t: float(measure(t)["P_slope"]),*edge,xtol=5e-13)
             for edge in _sign_brackets(grid,slope,1e-14)]
    grid = np.unique(np.r_[grid,turns])
    p = measure(grid)["P"]
    events = [event for edge in _sign_brackets(grid,p,P_FLOOR) if (event := _root(measure,edge)) is not None]
    return {**info,"events":events,"mesh_size":len(grid)}


def _infinite_replay(case, event):
    rows = []
    for settings in REPLAYS:
        try:
            measure, info = _trajectory(case,event["bracket"][1],settings,True)
            checked = _root(measure,event["bracket"])
            rows.append({**info,"event":checked})
        except FAILURES as exc:
            rows.append({"requested_method":settings.method,"error":str(exc)})
    events = [row.get("event") for row in rows]
    agree = (all(event is not None and event["resolved"] for event in events)
             and abs(events[0]["tau"]-events[1]["tau"]) <= 2e-6*(1+event["tau"])
             and abs(events[0]["j_over_K_squared"]-events[1]["j_over_K_squared"]) <= 1e-5
             and all(row["scan2_logit_sensitivity_defect"]<=1e-8 for row in rows))
    return {"stage":"infinitesimal-replay","case":case._asdict(),"scout_event":event,"agreed":bool(agree),
            "positive_verified":bool(agree and min(x["j_over_K_squared"] for x in events)>J_RATIO_FLOOR),
            "nonnegative_reproduced":bool(agree and min(x["j"] for x in events)>=0.),
            "results":rows}


def _finite_replay(case, event, epsilon, args):
    rows = []
    case = case._replace(rho2=case.rho1+epsilon,tau=event["tau"])
    lower = max(.001,event["tau"]*.75)
    upper = min(args.horizon,event["tau"]*1.28+.03)
    for settings in REPLAYS:
        try:
            _, shot, speed, _ = shoot(case,settings,False)
            initial = logit(case.u0)
            u = solve_flow(case.rho1,case.alpha1,initial,1.+upper,settings,dense_output=True)
            v = solve_flow(case.rho2,shot.alpha,initial,1.+upper,settings,dense_output=True)

            def measure(t):
                x,z = u.at(1+t),v.at(1+t)
                return _slope_metrics(case,shot.alpha,x,z,sigmoid_difference(z,x))

            grid = np.unique(np.r_[np.linspace(lower,upper,80),event["tau"]])
            turns = [brentq(lambda t: float(measure(t)["Q_slope"]),*edge,xtol=5e-13)
                     for edge in _sign_brackets(grid,measure(grid)["Q_slope"],1e-17)]
            grid = np.unique(np.r_[grid,turns])
            candidates = [_event(case,measure,edge)
                          for edge in _sign_brackets(grid,measure(grid)["Q"],1e-17)
                          if measure(edge[1])["Q"]>0]
            actual = min((row for row in candidates if row["resolved"]),
                         key=lambda row:abs(row["tau"]-event["tau"]),default=None)
            info = {"method":settings.method,"rtol":settings.rtol,"atol":settings.atol,"actual_methods":[u.method,v.method],
                    "alpha2":shot.alpha,"initial_speed":speed,
                    "scan2_shot_logit_defect":float(np.max(abs(shot.residual))),
                    "scan2_logit_defect":float(np.max(abs(u.at(1.)-v.at(1.)))),
                    "alpha2_minus_alpha1_over_epsilon":(shot.alpha-np.asarray(case.alpha1))/epsilon}
            if actual is not None:
                actual.update(J_u_over_epsilon_squared=actual["J_u"]/epsilon**2,
                              J_v_over_epsilon_squared=actual["J_v"]/epsilon**2,
                              norm_imbalance_over_epsilon_cubed=(
                                  actual["D_v_norm_sq"]-actual["D_u_norm_sq"])/epsilon**3)
            rows.append({**info,"event":actual})
        except FAILURES as exc:
            rows.append({"method":settings.method,"error":str(exc)})
    return {"stage":"finite-original-replay","case":case._asdict(),"epsilon":epsilon,
            "infinitesimal_tau":event["tau"],"results":rows}


def _perturb(case, shift):
    shift = np.asarray(shift)
    r = float(np.clip(case.rho1*np.exp(shift[0]),.001,50.))
    alpha = tuple(np.clip(np.asarray(case.alpha1)*np.exp(shift[1:3]),-50.,50.).tolist())
    start = tuple(sigmoid(np.clip(logit(case.u0)+shift[3:5],*logit([1e-5,1-1e-5]))).tolist())
    return case._replace(name=f"probe-{case.name}",rho1=r,rho2=r+.001,alpha1=alpha,u0=start)


def designs(seed, count):
    rng = np.random.default_rng(seed)
    width = np.array([.85,.42,.55,.85,.95])
    for index in range(count):
        anchor = SEEDS[(0,0,1,2,3,4,5)[index%7]]
        yield _perturb(anchor,width*rng.uniform(-1.,1.,5))._replace(name=f"{anchor.name}-{index:03d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="original AttackCase JSON (repeatable)")
    parser.add_argument("--count",type=int,default=84)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--horizon",type=float,default=52.)
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--verify",type=int,default=2)
    parser.add_argument("--de-generations",type=int,default=0)
    parser.add_argument("--de-popsize",type=int,default=3)
    parser.add_argument("--finite",action="store_true",help="also replay finite epsilon at the closest nonpositive event")
    args = parser.parse_args()
    if not (0 <= args.count <= 2048 and 24 <= args.samples <= 1000 and .002 <= args.horizon <= 1000
            and 1 <= args.verify <= 12 and args.de_generations >= 0 and args.de_popsize >= 2):
        parser.error("invalid search budgets")
    counts, failed, ranked = Counter(), Counter(), []
    checked, final = set(), []

    def review(case, event, mode, *, finite_control=False):
        key = (case.rho1,tuple(case.alpha1),tuple(case.u0),event["tau"])
        if key in checked:
            return
        checked.add(key)
        result = _infinite_replay(case,event)
        emit(result)
        if result["agreed"]:
            final.append({"case":case._asdict(),"tau":event["tau"],
                          "j_over_K_squared":event["j_over_K_squared"],"mode":mode})
        if result["nonnegative_reproduced"] or (finite_control and result["agreed"]):
            for epsilon in (.001,.0001):
                emit(_finite_replay(case,event,epsilon,args))

    def collect(case):
        mode = "mixed" if case.alpha1[0]*case.alpha1[1]<0 else "positive_or_reflection"
        counts[f"{mode}_attempted"] += 1
        try:
            row = locate(case,args.horizon,args.samples)
        except FAILURES as exc:
            failed[f"{mode}_failed"] += 1
            emit({"stage":"error","case":case._asdict(),"error":str(exc)})
            return None
        valid = [event for event in row["events"] if event["resolved"]]
        counts[f"{mode}_resolved_upward"] += len(valid)
        counts[f"{mode}_nonnegative_j"] += sum(event["j"]>=0 for event in valid)
        ranked.extend((event["j_over_K_squared"],case,event,mode) for event in valid)
        emit({"stage":"scout","mode":mode,**row})
        if not counts["first_nonnegative_review"]:
            first = next((event for event in valid if event["j"]>=0.),None)
            if first is not None:
                counts["first_nonnegative_review"] += 1
                review(case,first,mode)
        return max((event["j_over_K_squared"] for event in valid),default=None)

    for case in [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else (*SEEDS,*designs(args.seed,args.count)):
        collect(case)
    if args.de_generations:
        for i, mode in enumerate(("positive_or_reflection","mixed")):
            seed = max((row for row in ranked if row[3]==mode),key=lambda row:row[0],default=None)
            if seed is None:
                continue
            width = np.array([.80,.40,.55,.80,.85])
            rng = np.random.default_rng(args.seed+i)
            population = rng.uniform(-1.,1.,size=(args.de_popsize*5,5))
            population[0] = 0.
            def objective(point):
                score = collect(_perturb(seed[1],width*point))
                return 5. if score is None else -score
            differential_evolution(objective,[(-1.,1.)]*5,maxiter=args.de_generations,init=population,
                                   seed=args.seed+i,workers=1,polish=False)
    ordered = sorted(ranked,key=lambda row:row[0],reverse=True)
    finalists = ordered[:args.verify]+[row for row in ordered if row[2]["j"]>=0.][:args.verify]
    for mode in ("mixed","positive_or_reflection"):
        best = next((row for row in ordered if row[3]==mode),None)
        if best is not None:
            finalists.append(best)
    for _,case,event,mode in finalists:
        review(case,event,mode,finite_control=args.finite and not final)
    emit({"stage":"summary","counts":dict(counts),"failures":dict(failed),"verified":final,
          "initial_floor":INITIAL_FLOOR,"wall_floor":WALL_FLOOR,"vector_floor":VECTOR_FLOOR,"P_sign_floor":P_FLOOR,
          "relative_j_sign_floor":J_RATIO_FLOOR})


if __name__ == "__main__":
    main()
