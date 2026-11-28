"""Search for a shared predecessor of two genuine, later K2 matches.

The fitted pair shares its input at old t=0 and its target at old t=1.
The reverse IVPs stop at the first state-wall or rescaled parameter bound.
A predecessor at old t=-ell fixes the canonical new rates ell*rho,
growth ell*alpha, and last scan offset 1/ell.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, SolverSettings, logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_max_pairing import OLD_PAIR
from falsify_k2_two_interval import LEVEL_RETURN, shoot
from falsify_k2_two_rho import emit, extra_cases, finalists

WALL = 1e-5
DOP = SolverSettings(1e-12, 1e-14, "DOP853", max_rhs_evaluations=22_000)
RADAU = SolverSettings(1e-13, 1e-15, "Radau", max_rhs_evaluations=60_000)
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)


def laplace(u):
    return u-u[::-1]


def drift(u, rho, alpha):
    return alpha*u*(1-u)-rho*laplace(u)


@dataclass(frozen=True)
class Backward:
    case: AttackCase
    alpha: np.ndarray
    alpha2: np.ndarray
    target: np.ndarray
    scan2_defect: float
    span: tuple
    stop: str
    dense: object
    paired: bool

    def states(self, elapsed):
        vals = self.dense(elapsed)
        u, w = vals[:2], vals[2:]
        if self.paired:
            return u, u+w, w
        return u, w, w-u


def reverse(case, horizon, settings=DOP, *, paired=True):
    r, s, a, x = case.rho1, case.rho2, np.asarray(case.alpha1), np.asarray(case.u0)
    if np.min(np.minimum(x, 1-x)) <= WALL:
        raise ValueError("later common scan at state wall")
    base, shot, _, _ = shoot(case._replace(tau=1.), settings, False)
    b = shot.alpha
    # There can be no admissible canonical first or last interval outside
    # this time band, independently of the reverse-flow state wall.
    t_min = max(.001, .001/r)
    rate_limit = min(1000/s, 1000., 50/max(1e-300, np.max(abs(a)), np.max(abs(b))))
    end = min(horizon, rate_limit)
    if not end > t_min:
        raise ValueError("empty rescaled time box")
    evaluations = 0

    def rhs(_t, vals):
        nonlocal evaluations
        evaluations += 1
        if evaluations > settings.max_rhs_evaluations:
            raise NumericalError("backward RHS budget")
        u, w = vals[:2], vals[2:]
        base_drift = -drift(u, r, a)
        if paired:
            p = u*(1-u)
            change_p = w*(1-2*u-w)
            dw = s*laplace(w)+(s-r)*laplace(u)-(b-a)*p-b*change_p
        else:
            dw = -drift(w, s, b)
        return np.r_[base_drift, dw]

    def wall(_t, vals):
        u, w = vals[:2], vals[2:]
        v = u+w if paired else w
        return min(*u, *v, *(1-u), *(1-v))-WALL

    wall.terminal = True
    wall.direction = -1
    initial = np.r_[x, np.zeros(2) if paired else x]
    sol = solve_ivp(rhs, (0., end), initial, method=settings.method, events=wall, dense_output=True,
                    rtol=settings.rtol, atol=settings.atol)
    if not sol.success:
        raise NumericalError(sol.message)
    stop = "state wall" if sol.status==1 else ("rescaled parameter box" if end==rate_limit else "horizon")
    return Backward(case, a, b, base.z, float(np.max(abs(shot.residual))),
                    (t_min, float(sol.t[-1])), stop, sol.sol, paired)


def root_event(path, coordinate, bracket):
    i, j = coordinate, 1-coordinate

    def residual(t):
        return float(path.states(t)[2][i])

    limits = tuple(map(float, bracket))
    qa, qb = map(residual, limits)
    if not (qa < 0 < qb or qb < 0 < qa):
        raise NumericalError("selected coordinate does not retain its strict bracket")
    ell = brentq(residual, *limits, xtol=3e-13)
    u, v, delta = path.states(ell)
    r, s = ell*path.case.rho1, ell*path.case.rho2
    a, b = ell*path.alpha, ell*path.alpha2
    speed = float(np.linalg.norm(drift(u, r, a)))
    other_speed = float(np.linalg.norm(drift(v, s, b)))
    heterogeneity = float(abs(u[0]-u[1])+abs(a[0]-a[1]))
    rate_box = (.001 <= r < s <= 1000 and .001 <= 1/ell <= 1000
                and max(np.max(abs(a)), np.max(abs(b))) <= 50)
    wall_distance = float(min(*u, *v, *(1-u), *(1-v)))
    sign = 1 if qb > 0 else -1
    slope = float((drift(u, path.case.rho1, path.alpha)-drift(v, path.case.rho2, path.alpha2))[i])
    contrast_floor = max(2e-13, 2e-10*max(abs(qa), abs(qb)))
    normalized = abs(delta[j])/(max(speed, 1e-6)*min(1., 1/ell)*(s-r))
    log_lip_bound = ell*max(2*path.case.rho1+max(abs(path.alpha)), 2*path.case.rho2+max(abs(path.alpha2)))
    return {
        "coordinate": i, "other_coordinate": j, "orientation": sign, "elapsed": ell,
        "bracket": limits, "bracket_values": [qa, qb], "slope": slope,
        "predecessor_u": u, "predecessor_v": v, "gap": delta,
        "other_gap": float(delta[j]), "normalized_other_gap": float(normalized),
        "other_logit_gap": float(np.log1p(delta[j]/u[j])-np.log1p(-delta[j]/(1-u[j]))),
        "rescaled": {"rho1": r, "rho2": s, "alpha1": a, "alpha2": b, "tau": 1/ell},
        "initial_speed": speed, "second_initial_speed": other_speed, "heterogeneity": heterogeneity,
        "flow_log_amplification_bound": float(log_lip_bound), "wall_distance": wall_distance,
        "resolved": bool(rate_box and wall_distance > WALL+1e-12 and min(speed, other_speed, heterogeneity)>1e-8
                         and slope*sign>0 and abs(slope)*ell>contrast_floor),
    }


def scan(path, samples):
    lo, hi = path.span
    if hi <= lo:
        return []
    t = np.unique(np.r_[np.linspace(lo, hi, samples), np.geomspace(lo, hi, samples//2)])
    # Add sign-bracketed extrema so a small positive or negative excursion
    # between two same-sign samples has a chance to be resolved.
    u, v, d = path.states(t)
    dr = drift(u, path.case.rho1, path.alpha[:, None])-drift(v, path.case.rho2, path.alpha2[:, None])
    turns = []
    for i in (0, 1):
        def derivative(tau):
            u_t, v_t, _ = path.states(tau)
            return float((drift(u_t, path.case.rho1, path.alpha)-drift(v_t, path.case.rho2, path.alpha2))[i])
        for k in np.flatnonzero(dr[i, :-1]*dr[i, 1:]<0):
            turns.append(brentq(derivative, t[k], t[k+1], xtol=2e-12))
    if turns:
        t = np.unique(np.r_[t, turns])
        d = path.states(t)[2]
    out = []
    for i in (0, 1):
        useful = np.flatnonzero(abs(d[i])>max(2e-13, 1e-11*float(np.max(abs(d[i])))))
        for j, k in zip(useful, useful[1:]):
            if d[i,j]*d[i,k]<0:
                out.append(root_event(path, i, (t[j], t[k])))
    return sorted(out, key=lambda hit: (hit["coordinate"], hit["elapsed"]))


def study(case, horizon, samples, settings=DOP):
    try:
        path = reverse(case, horizon, settings)
        hits = scan(path, samples)
        return {"case": case._asdict(), "span": path.span, "stop": path.stop, "alpha2": path.alpha2,
                "later_scan2_logit_defect": path.scan2_defect, "events": hits}
    except FAILURES as error:
        return {"case": case._asdict(), "error": str(error), "events": []}


def replay(case, event, horizon, *, forward=True):
    records = []
    for settings in (DOP, RADAU):
        try:
            path = reverse(case, horizon, settings, paired=False)
            if not path.span[0] <= event["bracket"][0] < event["bracket"][1] <= path.span[1]:
                raise NumericalError("independent reverse path left the bracket's box")
            actual = root_event(path, event["coordinate"], event["bracket"])
            info = {"method": settings.method, "rtol": settings.rtol, "atol": settings.atol, "event": actual,
                    "scan2_logit_defect": path.scan2_defect, "alpha2": path.alpha2,
                    "root_shift": actual["elapsed"]-event["elapsed"]}
            if forward:
                rs = actual["rescaled"]
                r, s, a, b, tau = (rs[key] for key in ("rho1", "rho2", "alpha1", "alpha2", "tau"))
                initial = logit(actual["predecessor_u"])
                U = solve_flow(r, a, initial, 1+tau, settings, dense_output=True)
                V = solve_flow(s, b, initial, 1+tau, settings, dense_output=True)
                fit = shoot_alpha(s, initial, U.at(1.), b, settings)
                V_refit = solve_flow(s, fit.alpha, initial, 1+tau, settings)
                gap = V_refit.z-U.z
                middle_gap = V.at(1.)-U.at(1.)
                info["forward"] = {
                    "original_alpha2": b, "refit_alpha2": fit.alpha, "refit_middle_defect": fit.residual,
                    "base_middle_roundtrip": U.at(1.)-logit(case.u0), "base_last_roundtrip": U.z-path.target,
                    "original_middle_gap": middle_gap, "original_last_gap": V.z-U.z,
                    "refit_original_last_gap": gap,
                    "candidate": bool(actual["resolved"] and abs(actual["other_gap"])<2e-11
                                      and max(abs(middle_gap))<2e-9 and max(abs(gap))<2e-9
                                      and max(abs(V.z-U.z))<2e-9),
                }
            records.append(info)
        except FAILURES as error:
            records.append({"method": settings.method, "error": str(error)})
    return records


def same_branch(old, old_row, next_row):
    coord = old["coordinate"]
    before, after = ([e for e in row["events"] if e["coordinate"]==coord] for row in (old_row, next_row))
    i = next((n for n,e in enumerate(before) if e["elapsed"]==old["elapsed"]), None)
    if i is None or [e["orientation"] for e in before] != [e["orientation"] for e in after]:
        return None
    proposed = after[i]
    tolerance = max(.025, .32*old["elapsed"])
    siblings = [abs(e["elapsed"]-old["elapsed"]) for n,e in enumerate(before) if n!=i]
    if siblings:
        tolerance = min(tolerance, .40*min(siblings))
    if proposed["resolved"] and abs(proposed["elapsed"]-old["elapsed"]) < tolerance:
        return proposed
    return None


def coordinates(case):
    return np.array([math.log(case.rho1), math.log(case.rho2-case.rho1), *case.alpha1, *logit(case.u0)])


def case_at(case, parameters):
    r, gap = np.exp(parameters[:2])
    return case._replace(rho1=float(r), rho2=float(r+gap), alpha1=tuple(parameters[2:4]),
                         u0=tuple(expit(parameters[4:6])), tau=1.)


def refine(case, evaluate, horizon, axis, left, right):
    qa, ra, ea = left
    qb, rb, eb = right
    cases = [case_at(case, q) for q in (qa, qb)]
    signed_checks = [replay(trial, event, horizon, forward=False)
                     for trial, event in zip(cases, (ea, eb))]
    verified = all("event" in result and result["event"]["resolved"]
                   and result["event"]["orientation"] == event["orientation"]
                   and abs(result["root_shift"]) < max(1e-7, 1e-5*event["elapsed"])
                   and abs(result["event"]["other_gap"]) > 2e-12
                   and np.signbit(result["event"]["other_gap"]) == np.signbit(event["other_gap"])
                   for checks,event in zip(signed_checks,(ea,eb)) for result in checks)
    best = min([left,right], key=lambda item: abs(item[2]["other_gap"]))
    if verified:
        for _ in range(30):
            mid = (qa+qb)/2
            rr = evaluate(case_at(case, mid))
            event = same_branch(ea, ra, rr)
            if event is None or same_branch(event, rr, rb) is None:
                break
            if abs(event["other_gap"]) < abs(best[2]["other_gap"]):
                best = mid, rr, event
            if abs(event["other_gap"]) < 5e-13:
                break
            if np.signbit(event["other_gap"]) == np.signbit(ea["other_gap"]):
                qa,ra,ea = mid,rr,event
            else:
                qb,rb,eb = mid,rr,event
    trial = case_at(case, best[0])
    return {"kind": "signed continuation bracket", "axis": axis, "initial_parameters": [left[0],right[0]],
            "independent_endpoint_signs_verified": verified, "endpoint_replays": signed_checks,
            "best_case": trial._asdict(), "best_event": best[2],
            "best_forward_replays": replay(trial,best[2],horizon) if verified else []}


def follow(row, hit, evaluate, horizon):
    case = AttackCase(**row["case"])
    origin = coordinates(case)
    axes = ("log_rho1", "log_rate_gap", "alpha0", "alpha1", "logit_u0", "logit_u1")
    best = row, hit
    for i, (name, width) in enumerate(zip(axes, (.32,.32,.34,.34,.45,.45))):
        rows = []
        for side in (-1, 1):
            prev_q, prev_row, prev = origin, row, hit
            for step in range(1, 5):
                q = origin.copy()
                q[i] += width*step*side/4
                next_row = evaluate(case_at(case, q))
                event = same_branch(prev, prev_row, next_row)
                if event is None:
                    rows.append({"parameter": q[i], "status": "lost branch",
                                 "root_times": [e["elapsed"] for e in next_row["events"]]})
                    break
                rows.append({"parameter": q[i], "event": event})
                if event["normalized_other_gap"]<best[1]["normalized_other_gap"]:
                    best = next_row, event
                if (min(abs(event["other_gap"]), abs(prev["other_gap"]))>2e-12
                        and event["other_gap"]*prev["other_gap"]<0):
                    emit(refine(case, evaluate, horizon, name, (prev_q,prev_row,prev), (q,next_row,event)))
                prev_q,prev_row,prev = q,next_row,event
        emit({"kind": "branch continuation", "seed": row["case"], "axis": name, "points": rows})
    return best


def connect_opposite(events, evaluate, horizon, count):
    """Try nearby opposite signs as a continuation, without splicing roots."""
    scale = np.array([1., 1., 2., 2., 1.7, 1.7])
    groups = {}
    for row, hit in events:
        if abs(hit["other_gap"])>2e-12:
            case = AttackCase(**row["case"])
            key = hit["coordinate"], hit["orientation"], hit["other_gap"]>0
            groups.setdefault(key, []).append((coordinates(case), row, hit))
    nearest = []
    for (coordinate, orientation, positive), entries in groups.items():
        if not positive:
            continue
        opposite = groups.get((coordinate, orientation, False), [])
        for a, row_a, hit_a in entries:
            for b, row_b, hit_b in opposite:
                distance = float(np.linalg.norm((b-a)/scale)+abs(math.log(hit_b["elapsed"]/hit_a["elapsed"])))
                nearest.append((distance, (a,row_a,hit_a), (b,row_b,hit_b)))
    connected = 0
    for distance,left,right in sorted(nearest,key=lambda item:item[0])[:count]:
        base = AttackCase(**left[1]["case"])
        q0, q1 = left[0], right[0]
        q_prev, row_prev, event_prev = left
        outcome = "lost branch"
        for step in range(1, 11):
            theta = step/10
            q_next = q0+theta*(q1-q0)
            row_next = right[1] if step==10 else evaluate(case_at(base,q_next))
            event = same_branch(event_prev, row_prev, row_next)
            if event is None:
                break
            if event["other_gap"]*event_prev["other_gap"]<0:
                emit(refine(base, evaluate, horizon, "nearest-opposite line", (q_prev,row_prev,event_prev),
                            (q_next,row_next,event)))
                outcome = "continued to a sign bracket"
                connected += 1
                break
            if step==10:
                outcome = "different root at far endpoint"
            q_prev, row_prev, event_prev = q_next,row_next,event
        emit({"kind": "connection test", "left": left[1]["case"], "right": right[1]["case"],
              "distance": distance, "outcome": outcome, "checked_segment": step})
    return connected


def cases(seed, count):
    yield OLD_PAIR
    yield LEVEL_RETURN
    yield from extra_cases()
    rng = np.random.default_rng(seed)
    axis = np.r_[np.geomspace(.008, 1.1, 5), .3]
    for r, (a,x) in zip(axis, (((.6,1.4),(.22,.64)), ((1.,-1.),(.28,.65)), ((1.1,-.3),(.64,.22)),
                              ((.6,.8),(.24,.6)), ((-.6,.8),(.55,.35)), ((-1.08,1.55),(.006,.000027)))):
        yield AttackCase(f"seed-shape-{r:g}", float(r), float(r+.18), a, x, 1.)
    for i in range(count):
        r = 10**rng.uniform(-2.3,.2)
        s = r+10**rng.uniform(-2.5,.15)
        x = expit(rng.uniform(-3.4,3.4,2))
        if i%3==0:
            a = rng.uniform(-5.,5.,2)
        elif i%3==1:
            a = r*laplace(x)/(x*(1-x))+rng.uniform(-1.2,1.2,2)
        else:
            a = rng.choice([-1,1])*rng.uniform(.1,4.2,2)
        yield AttackCase(f"backward-{i:04d}", float(r), float(s), tuple(a), tuple(x), 1.)


def run(seed, count, horizon, samples, continue_count, connect_count, only, input_finalists):
    history = {}

    def evaluate(case):
        key = (case.rho1,case.rho2,*case.alpha1,*case.u0)
        if key not in history:
            history[key] = study(case, horizon, samples)
        return history[key]

    for case in (*cases(seed,count), *finalists(input_finalists)):
        if not only or case.name in only:
            emit({"kind": "chart", **evaluate(case)})

    def ranked():
        return sorted(((row,event) for row in history.values() for event in row["events"] if event["resolved"]),
                      key=lambda item:item[1]["normalized_other_gap"])

    seeds = ranked()[:continue_count]
    for row, event in seeds:
        follow(row, event, evaluate, horizon)
    connected = connect_opposite(ranked(), evaluate, horizon, connect_count)
    best = ranked()
    for row, event in best[:min(4,len(best))]:
        emit({"kind": "original IVP replay", "scout": row, "selected": event,
              "replays": replay(AttackCase(**row["case"]),event,horizon)})
    emit({"kind": "summary", "studies": len(history), "accepted": sum("error" not in r for r in history.values()),
          "resolved_coordinate_events": len(best), "minimum_normalized_other_defect": (
              best[0][1]["normalized_other_gap"] if best else None), "opposite_sign_lines_connected": connected,
          "horizon": horizon,
          "rtol": DOP.rtol, "atol": DOP.atol})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--random-count",type=int,default=220)
    parser.add_argument("--horizon",type=float,default=22.)
    parser.add_argument("--samples",type=int,default=110)
    parser.add_argument("--continue-count",type=int,default=5)
    parser.add_argument("--connect-count",type=int,default=4)
    parser.add_argument("--only",action="append",default=[])
    parser.add_argument("--finalists")
    args=parser.parse_args()
    if min(args.random_count,args.continue_count,args.connect_count)<0 or args.samples<24 or not .001<args.horizon<=1000:
        parser.error("invalid sampling, continuation or horizon")
    run(args.seed,args.random_count,args.horizon,args.samples,args.continue_count,args.connect_count,args.only,args.finalists)


if __name__=="__main__":
    main()
