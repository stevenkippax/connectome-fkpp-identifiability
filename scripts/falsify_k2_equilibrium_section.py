"""Test the base-trajectory potential section at the other model's equilibrium."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, differential_evolution

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, SolverSettings, f, logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_regime_a import _normalize
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import _interior_equilibrium_reports, _wall_growth


SETTINGS = (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau"))
FAILURES = (NumericalError, ArithmeticError, ValueError, np.linalg.LinAlgError)
SIGN_FLOOR = 1e-9
W_FLOOR = 1e-10
RATIO_BOX = (1.01, 1.2)
SEED = AttackCase("mixed-interior-066", .20698085790874357, .43624475269900187,
                  (-2.163859997355937, 1.6924339242616044), (.0266052273809469, .11197068118128518), 20.)
SIBLING = SEED._replace(name="mixed-interior-066-gap-1.4", rho2=.5279503106151052)


def _potential(x, delta):
    return float(delta @ (x*x*(.5-x/3)))


def _component_gaps(x, y, delta):
    d = y - x
    m = (x + y) / 2
    return delta * d * (m * (1 - m) - d*d / 12)


def _margins(delta, p, g, w):
    return {"delta_order": float(delta[0] - delta[1]), "delta_small": float(delta[1]),
            "p0_minus_p1": float(p[0] - p[1]), "g0": float(g[0]), "minus_g1": float(-g[1]),
            "W_A_scan2": float(w)}


def _inside(margins):
    return all(value > (W_FLOOR if key == "W_A_scan2" else SIGN_FLOOR) for key, value in margins.items())


def _equilibrium(a, rho):
    return _interior_equilibrium_reports(a, rho, _wall_growth(a, rho))[1]


def _stable(eq):
    return eq is not None and eq["stable"] and min(np.minimum(eq["u_star"], 1-np.asarray(eq["u_star"]))) > 1e-8


def _competition(delta, a, b, r, s, z, x, v_star):
    p = sigmoid_prime(z)
    diffusion = f(z)
    lv = a - r * diffusion
    fv = (b - s * diffusion) * p
    fu = lv * p
    weighted = delta * p
    c_prime = float(weighted @ fu)
    if c_prime >= -1e-10 or max(fu) >= -1e-9 or min(np.minimum(x, 1-x)) <= 1e-7:
        return None
    terms = [float(delta[1] * lv[0]), float(delta[0] * lv[1])]
    w = terms[0] - terms[1]
    d0, d1 = b * (1 - 2 * v_star) - s
    _, modes = np.linalg.eigh(np.array([[d0, s], [s, d1]]))
    principal = modes[:, -1]
    principal *= np.sign(principal[0])
    v_limit_slope = float(principal[0] / ((delta * v_star * (1-v_star)) @ principal))
    u_slope = float(fu[0]/c_prime)
    det = float(fu[0] * fv[1] - fu[1] * fv[0])
    return {"W_A": w, "W_A_terms": terms, "relative_W_A": w / max(sum(map(abs, terms)), 1e-300),
            "base_velocity": fu.tolist(), "other_field_at_U": fv.tolist(),
            "base_logit_velocity": lv.tolist(), "competition_p": p.tolist(),
            "field_determinant": det, "determinant_identity_residual": det - p[0]*p[1]*w*s/r,
            "potential_rate_u": c_prime, "potential_gap_components_vstar_minus_U": _component_gaps(x,v_star,delta).tolist(),
            "section_derivative_u": u_slope, "section_derivative_v_limit": v_limit_slope,
            "section_gap_right_derivative": v_limit_slope-u_slope}


def evaluate(case, settings, horizon, *, replay=False):
    inputs, meta = _normalize(case, settings)
    row = {**meta, "method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
           "section_horizon": horizon, "original_pair_replay": replay}
    if inputs is None:
        return {**row, "status": row["screened"]}
    _, a, b, delta, matched = inputs
    r, s = case.rho1, case.rho2
    order = list(meta["node_order"])
    direction = -1 if meta["reflected"] else 1
    b_raw = direction * b[order]
    rstar = float(delta[0] / delta[1])
    p = sigmoid_prime(matched)
    zvel = a - r * f(matched)
    g = (b - a) - (s - r) * f(matched)
    margins = _margins(delta, p, g, delta[1] * zvel[0] - delta[0] * zvel[1])
    eqs = [_equilibrium(rate, rho) for rate,rho in ((a,r),(b,s))]
    row.update(alpha2_original=b_raw.tolist(), r_star=rstar, near_equal=RATIO_BOX[0] <= rstar <= RATIO_BOX[1],
               p_scan2=p.tolist(), g_scan2=g.tolist(), qualification_margins=margins, equilibria=eqs)
    if not _inside(margins):
        return {**row, "status": "outside requested scan-2 signs"}
    if not all(_stable(eq) for eq in eqs):
        return {**row, "status": "two stable interior equilibria unresolved"}
    u_star, v_star = [np.asarray(eq["u_star"]) for eq in eqs]
    cstar = _potential(v_star, delta)
    c_u_star = _potential(u_star, delta)
    c_scan2 = _potential(sigmoid(matched), delta)
    row.update(c_star=cstar, c_u_star=c_u_star, c_scan2=c_scan2,
               section_margins=[c_scan2-cstar, cstar-c_u_star])
    if min(row["section_margins"]) <= 1e-12:
        return {**row, "status": "equilibrium potential outside base descent"}
    z0 = logit(case.u0)
    u = solve_flow(r, case.alpha1, z0, 1 + horizon, settings, dense_output=True)

    def state(t):
        return direction * u.at(1 + t)[order]

    def defect(t):
        return float(sum(_component_gaps(v_star,sigmoid(state(t)),delta)))

    grid = np.r_[0., np.geomspace(.001,horizon,64)]
    left = float(grid[0])
    fl = defect(left)
    right = fr = None
    for elapsed in grid[1:]:
        right, fr = float(elapsed), defect(float(elapsed))
        if fl * fr < 0:
            break
        if fr == 0 and elapsed < horizon:
            continue
        left, fl = right, fr
    if not fl > 0 > fr:
        return {**row, "status": "no resolved section bracket", "last_section_defect": fr}
    time = float(brentq(defect, left, right, xtol=5e-13))
    z = state(time)
    x = sigmoid(z)
    competition = _competition(delta, a, b, r, s, z, x, v_star)
    if competition is None:
        return {**row, "status": "unresolved section motion"}
    w = competition["W_A"]
    row.update(status="qualified section", elapsed_u=time, section_bracket=[left,right], section_bracket_values=[fl,fr],
               section_defect=defect(time), U=x.tolist(), S=float(v_star[0]-x[0]), gap=(v_star-x).tolist(),
               **competition, negative_W_A=w < -W_FLOOR,
               end_distance_u=float(np.max(abs(sigmoid(state(horizon))-u_star))))
    if replay:
        v = solve_flow(s, b_raw, z0, 1 + horizon, settings, dense_output=True)
        actual_u = state(0.)
        actual_v = direction * v.at(1.)[order]
        p_actual = sigmoid_prime(actual_u)
        vu = a - r * f(actual_u)
        vv = b - s * f(actual_u)
        actual = _margins(delta, p_actual, vv-vu, delta[1]*vu[0]-delta[0]*vu[1])
        physical = np.r_[p_actual*vu, sigmoid_prime(actual_v)*(b-s*f(actual_v))]
        match_defect = float(np.max(abs(actual_u-actual_v)))
        row.update(actual_methods=[u.method,v.method], unreset_scan2_logit_defect=match_defect,
                   unreset_scan2_margins=actual,
                   original_qualified=bool(match_defect < 1e-8 and _inside(actual) and max(physical) < -1e-9),
                   end_distance_v=float(np.max(abs(sigmoid(direction*v.z[order])-v_star))))
    return row


def geometry_seeds(path, counts):
    seen = set()
    with Path(path).open() as records:
        for line in records:
            row = json.loads(line)
            if row.get("kind") != "case":
                continue
            counts["geometry_records"] += 1
            if not row.get("scan2_target_pattern"):
                continue
            delta = row["delta"]
            u = row["scan2_logit_velocity_u"]
            x = np.asarray(row["scan2_state"])
            if not _inside(_margins(delta, x*(1-x), row["scan2_g_v"], delta[1]*u[0]-delta[0]*u[1])):
                continue
            counts["geometry_stored_scan_signs"] += 1
            case = AttackCase(**row["case"])
            key = (case.rho1, case.rho2, tuple(case.alpha1), tuple(case.u0))
            if key not in seen:
                seen.add(key)
                yield case


def _score(row):
    if row["status"] == "qualified section":
        ratio = row["r_star"]
        excess = max(0., RATIO_BOX[0]-ratio, ratio-RATIO_BOX[1])
        if excess:
            return 1.2 + np.tanh(excess) + .16*row["relative_W_A"]
        return row["relative_W_A"]
    if "qualification_margins" in row:
        loss = sum(max(0.,-x) for x in row["qualification_margins"].values())
        return 3. + np.tanh(loss)
    return 4.5


def _de_case(anchor, raw, width):
    if not np.any(raw):
        return anchor
    perturb = width * np.asarray(raw)
    r = float(np.clip(anchor.rho1*np.exp(perturb[0]), .001, 5.))
    s = r + (anchor.rho2-anchor.rho1)*np.exp(perturb[1])
    a = np.asarray(anchor.alpha1)*np.exp(perturb[2:4])
    x = sigmoid(np.clip(logit(anchor.u0)+perturb[4:6], *logit([1e-5,1-1e-5])))
    return anchor._replace(name=f"de-{anchor.name}",rho1=r,rho2=float(max(.001+r, min(s,30.))),
                           alpha1=tuple(a.tolist()),u0=tuple(x.tolist()))


def search(anchor, args, counts, index, observe=None):
    radius = .74**index
    width = radius*np.array([.9, 1.3, .85, .75, 1.8, 1.6])
    rng = np.random.default_rng(args.seed + 1301*index)
    population = rng.uniform(-1.,1.,size=(args.de_popsize*6,6))
    population[0] = 0.
    best = None

    def objective(point):
        nonlocal best
        case = _de_case(anchor, point, width)
        counts["de_evaluated"] += 1
        try:
            row = evaluate(case, SETTINGS[0], args.horizon)
        except FAILURES:
            counts["de_failed_fit_or_solver"] += 1
            return 5.
        counts[f"de_{row['status']}"] += 1
        score = _score(row)
        if row["status"] == "qualified section":
            counts["de_near_equal"] += row["near_equal"]
            counts["de_near_equal_negative_W_A"] += row["near_equal"] and row["negative_W_A"]
            if observe is not None and row["near_equal"]:
                observe(case, row)
            if best is None or score < best[0]:
                best = (score,case,row)
        return score

    differential_evolution(objective, [(-1.,1.)]*6, init=population, seed=args.seed+1301*index,
                           maxiter=args.de_generations, polish=False, workers=1)
    return best


def _replay(case, horizon):
    rows = []
    for settings in SETTINGS:
        try:
            rows.append(evaluate(case,settings,horizon,replay=True))
        except FAILURES as exc:
            rows.append({"method": settings.method, "status": "unresolved original solve", "error": str(exc)})
    both = all(row.get("original_qualified") and row["status"] == "qualified section" for row in rows)
    time_defect = abs(rows[0]["elapsed_u"]-rows[1]["elapsed_u"]) if both else None
    agree = both and time_defect <= 2e-7*(1 + abs(rows[0]["elapsed_u"]))
    return {"results": rows, "both_originals_qualified": bool(both),
            "confirmed_negative_W_A": bool(agree and all(row["negative_W_A"] for row in rows)),
            "confirmed_near_equal": bool(agree and all(row["near_equal"] for row in rows)),
            "section_time_agreement": time_defect}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=[], help="original AttackCase JSON (repeatable)")
    parser.add_argument("--geometry", help="existing normalized matched-geometry JSONL")
    parser.add_argument("--horizon",type=float,default=24.)
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--de-generations",type=int,default=0)
    parser.add_argument("--de-rounds",type=int,default=3)
    parser.add_argument("--de-popsize",type=int,default=3)
    parser.add_argument("--verify",type=int,default=2)
    args = parser.parse_args()
    if not (.001 < args.horizon <= 1000 and args.de_generations >= 0 and args.de_rounds >= 1
            and args.de_popsize >= 2 and args.verify >= 1):
        parser.error("invalid section horizon or search budget")
    counts, ranked = Counter(), []
    controls = [AttackCase(**json.loads(raw)) for raw in args.case] if args.case else [SEED,SIBLING]
    for case in controls:
        result = _replay(case,args.horizon)
        emit({"stage":"control","case":case._asdict(),**result})
        counts["control_verified_negative_W_A"] += result["confirmed_negative_W_A"]
        counts["control_verified_near_equal_negative_W_A"] += (
            result["confirmed_negative_W_A"] and result["confirmed_near_equal"])
        if result["both_originals_qualified"]:
            row = result["results"][0]
            ranked.append((_score(row),case,row))
    if args.geometry:
        for case in geometry_seeds(args.geometry,counts):
            counts["geometry_refits"] += 1
            try:
                row = evaluate(case,SETTINGS[0],args.horizon)
            except FAILURES as exc:
                counts["geometry_failed_fit_or_solver"] += 1
                emit({"stage":"geometry-error","case":case._asdict(),"error":str(exc)})
                continue
            counts[f"geometry_{row['status']}"] += 1
            if row["status"] == "qualified section":
                ranked.append((_score(row),case,row))
                counts["geometry_near_equal"] += row["near_equal"]
                counts["geometry_negative_W_A"] += row["negative_W_A"]
                counts["geometry_near_equal_negative_W_A"] += row["near_equal"] and row["negative_W_A"]
                emit({"stage":"geometry-section",**row})
    if args.de_generations and ranked:
        anchor = min(ranked,key=lambda item:item[0])[1]
        for index in range(args.de_rounds):
            best = search(anchor,args,counts,index)
            if best is None:
                break
            ranked.append(best)
            anchor = best[1]
            emit({"stage":"de-round","round":index+1,"score":best[0],"best":best[2]})
    replays = set()
    for _, case, row in sorted(ranked,key=lambda item:item[0]):
        key = (case.rho1,case.rho2,tuple(case.alpha1),tuple(case.u0))
        if key in replays:
            continue
        replays.add(key)
        result = _replay(case,args.horizon)
        counts["verified_negative_W_A"] += result["confirmed_negative_W_A"]
        counts["verified_near_equal_negative_W_A"] += result["confirmed_negative_W_A"] and result["confirmed_near_equal"]
        emit({"stage":"finalist","case":case._asdict(),"scout":row,**result})
        if len(replays) >= args.verify:
            break
    emit({"stage":"summary","counts":dict(counts),"near_equal_ratio_box":RATIO_BOX})


if __name__ == "__main__":
    main()
