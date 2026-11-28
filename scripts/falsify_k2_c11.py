"""Attack infinitesimal C11 on the ordered-positive beta sector of K2.

The sign of H_i=p_i(h_i-f_i) is computed through h_i-f_i. Root replays
propagate the full variational IVP from its original initial condition.
Elapsed times are measured from scan 2 unless named otherwise.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize_scalar
from scipy.special import expit

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (
    NumericalError, SolverSettings, branch_derivative, f_and_jacobian, initial_velocity, logit,
    sigmoid, sigmoid_prime, solve_constrained, solve_flow,
)
from falsify_k2_max_pairing import OLD_PAIR, zfield
from falsify_k2_two_interval import LEVEL_RETURN
from falsify_k2_two_rho import emit

SCOUT = SolverSettings(1e-12, 1e-14, "DOP853")
RETIGHTEN = (SCOUT, SolverSettings(1e-13, 1e-15, "Radau"))
FAILURES = (NumericalError, ValueError, ArithmeticError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Path:
    case: AttackCase
    h: np.ndarray
    beta: np.ndarray
    horizon: float
    tail: object
    speed: float
    heterogeneity: float

    def data(self, t):
        z = self.tail.at(t)
        g = self.h.reshape((2,)+(1,)*(z.ndim-1))-self.tail.f_at(t)
        return z, g, self.tail.sensitivity_at(t)[:, 0]


def canonical(case, settings, horizon):
    r, a, z = case.rho1, np.asarray(case.alpha1), logit(case.u0)
    u = np.asarray(case.u0)
    if not 1e-3 <= r <= 1000 or np.max(abs(a)) > 50 or np.min(np.minimum(u, 1-u)) < 1e-5*(1-1e-9):
        raise ValueError("outside campaign box")
    speed = float(np.linalg.norm(initial_velocity(r, a, z)))
    heterogeneity = float(abs(u[0]-u[1])+abs(a[0]-a[1]))
    if min(speed, heterogeneity) < 1e-8:
        raise NumericalError("initial degeneracy")
    first = solve_flow(r, a, z, 1., settings, sensitivities=True)
    h = branch_derivative(first)
    beta = r*h-a
    scan2 = first.z
    if np.max(beta) < 0.:
        a, z, scan2, h, beta = -a, -z, -scan2, -h, -beta
    if beta[0] > beta[1]:
        a, z, scan2, h, beta = (value[::-1] for value in (a, z, scan2, h, beta))
    if min(beta[0], beta[1]-beta[0]) <= 1e-10*(1+max(abs(beta))):
        return None, {"case": case._asdict(), "status": "outside ordered-positive beta", "beta": beta}
    canonical_case = case._replace(alpha1=tuple(a), u0=tuple(sigmoid(z)))
    contrast = (a[0]-a[1])/2
    low_rate = np.mean(a)+contrast**2/(r+math.hypot(r, contrast))
    initial_f = f_and_jacobian(scan2)[0]
    g20 = float(h[0]-initial_f[0])
    info = {"case": canonical_case._asdict(), "beta": beta, "alpha_prime": h, "g0_at_scan2": g20,
            "initial_speed": speed, "heterogeneity": heterogeneity,
            "low_wall_g0_limit": float((beta[0]+low_rate)/r) if low_rate<0 else None}
    if g20 >= -1e-11*(1+abs(h[0])+abs(initial_f[0])):
        return None, {**info, "status": "no resolved negative initial H0"}
    tail = solve_constrained(r, a, scan2, h, horizon, settings, dense_output=True)
    return Path(canonical_case, h, beta, horizon, tail, speed, heterogeneity), info


def _timeline(horizon, count):
    return np.unique(np.r_[0., np.geomspace(1e-5, horizon, count),
                          np.linspace(0., min(4., horizon), count//2),
                          np.linspace(0., horizon, count//2)])


def _crossings(path, t, g, threshold):
    def logit_force(tau):
        return float(path.h[0]-path.tail.f_at(tau)[0])

    use = np.flatnonzero(abs(g[0]) > threshold)
    switches = []
    for i, j in zip(use, use[1:]):
        if np.signbit(g[0, i]) == np.signbit(g[0, j]):
            continue
        bounds = [float(t[i]), float(t[j])]
        root = brentq(logit_force, *bounds, xtol=3e-12)
        z, force, w = path.data(root)
        jac = f_and_jacobian(z)[1]
        speed = np.asarray(path.case.alpha1)-path.case.rho1*path.tail.f_at(root)
        slope = float(-(jac@speed)[0])
        slope_min = 1e-10*(1+np.linalg.norm(path.h))/max(1., root)
        direction = "up" if g[0, j] > 0 else "down"
        switches.append({"tau": root, "absolute_time": 1+root, "bracket": bounds,
                         "g0_bracket": [float(g[0, i]), float(g[0, j])], "direction": direction,
                         "g0_slope": slope, "g1": float(force[1]), "w_at_boundary": w,
                         "resolved": bool(abs(slope)>slope_min and (slope>0)==(direction=="up"))})
    return switches


def _minima(path, t, low, high):
    def ratio(tau):
        w = path.tail.sensitivity_at(tau)[:, 0]
        return float(w[1]/max(1e-300, np.hypot(*w)))

    def raw(tau):
        return float(path.tail.sensitivity_at(tau)[1, 0])

    t = np.unique(np.r_[low, t[(t>low)&(t<high)], high])
    w = path.tail.sensitivity_at(t)[:, 0]
    raw_values = w[1]
    ratios = raw_values/np.maximum(1e-300, np.hypot(*w))
    # Captures locally narrow dips using the underlying dense solution.
    result = {}
    for name, objective, values in (("direction", ratio, ratios), ("raw", raw, raw_values)):
        times = [t[int(np.argmin(values))]]
        for j in range(1, len(t)-1):
            if values[j]<values[j-1] and values[j]<values[j+1]:
                candidate = minimize_scalar(objective, bounds=(t[j-1], t[j+1]), method="bounded",
                                            options={"xatol": 1e-7})
                times.append(candidate.x)
        tau = min(times, key=objective)
        z, g, w = path.data(tau)
        result[name] = {"tau": float(tau), "w": w, "g": g, "H": sigmoid_prime(z)*g,
                        "ratio": ratio(tau), "w1": float(w[1])}
    return result


def examine(case, settings=SCOUT, horizon=48., samples=112):
    path, row = canonical(case, settings, horizon)
    if path is None:
        return row
    t = _timeline(horizon, samples)
    _, g, _ = path.data(t)
    scale = max(1., float(np.max(abs(path.h))), float(np.max(abs(g[0]))))
    threshold = 5e-11*scale
    local_maxima = []
    for i in range(1, len(t)-1):
        if g[0,i]>g[0,i-1] and g[0,i]>g[0,i+1] and abs(g[0,i])<.1*scale:
            opt = minimize_scalar(lambda tau: path.tail.f_at(tau)[0]-path.h[0], bounds=(t[i-1], t[i+1]),
                                  method="bounded", options={"xatol": 1e-8})
            local_maxima.append((float(opt.x), float(-opt.fun)))
    if local_maxima:
        t = np.unique(np.r_[t, [tau for tau, _ in local_maxima]])
        _, g, _ = path.data(t)
    switches = _crossings(path, t, g, threshold)
    first_up = next((hit for hit in switches if hit["direction"]=="up" and hit["resolved"]), None)
    row.update(switches=switches, g1_min_sampled=float(np.min(g[1])),
               g0_max_sampled=float(np.max(g[0])), horizon=horizon,
               unresolved_zero_contacts=[(tau, value) for tau, value in local_maxima if abs(value)<=threshold],
               method=settings.method, rtol=settings.rtol, atol=settings.atol)
    if first_up is None:
        row.update(status="no resolved upward H0",
                   pre=_minima(path, t, 1e-5, horizon))
        return row
    tau = first_up["tau"]
    first_down = next((hit for hit in switches if hit["tau"]>tau and hit["direction"]=="down"
                       and hit["resolved"]), None)
    end = first_down["tau"] if first_down is not None else horizon
    unqualified = (any(hit["tau"]<tau for hit in switches)
                   or np.min(g[1, t<=end])<=0)
    row.update(status="additional or unresolved switch" if unqualified else "qualifies",
               upward=first_up, first_down=first_down,
               pre=_minima(path, t, min(1e-5, tau/2), tau),
               post=_minima(path, t, tau, end),
               pre_box=_minima(path, t, .001, tau) if tau>=.001 else None,
               post_box=_minima(path, t, max(tau,.001), end) if end>=.001 else None,
               entire_tail=_minima(path, t, tau, horizon) if end<horizon else None)
    return row


def original_replay(row):
    case = AttackCase(**row["case"])
    desired = {f"{name}_{kind}": metrics["tau"] for name in ("pre", "post", "pre_box", "post_box")
               for kind, metrics in (row.get(name) or {}).items()}
    desired["named_tau"] = case.tau
    if "upward" in row:
        desired["scout_crossing"] = row["upward"]["tau"]
        maximum = max(max(desired.values()), row["upward"]["bracket"][1])
    else:
        maximum = max(desired.values())
    outs = []
    for settings in RETIGHTEN:
        r, a, z0 = case.rho1, np.asarray(case.alpha1), logit(case.u0)
        try:
            scan = solve_flow(r, a, z0, 1., settings, sensitivities=True)
            h = branch_derivative(scan)
            all_times = solve_flow(r, a, z0, 1+maximum, settings, sensitivities=True, dense_output=True)
            def measurements(tau):
                t = 1+tau
                z = all_times.at(t)
                w = all_times.sensitivity_at(t)
                w = w[:, 0]+w[:, 1:]@h
                g = h-all_times.f_at(t)
                return {"tau": tau, "w": w, "g": g, "H": zfield(h, 1., z)}
            items = {name: measurements(tau) for name, tau in desired.items()}
            if "upward" in row:
                bounds = row["upward"]["bracket"]
                tau = brentq(lambda t: h[0]-all_times.f_at(1+t)[0], *bounds, xtol=3e-12)
                items["matched_crossing"] = measurements(tau)
                items["crossing_bracket"] = [measurements(t) for t in bounds]
            outs.append({"method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
                         "alpha_prime": h, "beta": r*h-a, "initial_H0": measurements(0.)["H"][0],
                         "scan2_w": measurements(0.)["w"], "checks": items})
        except FAILURES as error:
            outs.append({"method": settings.method, "error": str(error)})
    return outs


def _families(seed, count, local):
    yield OLD_PAIR
    yield LEVEL_RETURN
    x_ref, a_ref = 1-np.asarray(LEVEL_RETURN.u0)[::-1], -np.asarray(LEVEL_RETURN.alpha1)[::-1]
    x0, a0 = np.asarray(OLD_PAIR.u0), np.asarray(OLD_PAIR.alpha1)
    for i, t in enumerate(np.linspace(.035, .965, 30)):
        rho = float(np.exp((1-t)*np.log(OLD_PAIR.rho1)+t*np.log(LEVEL_RETURN.rho1)))
        yield AttackCase(f"controls-bridge-{i}", rho, rho+.001, tuple((1-t)*a0+t*a_ref),
                         tuple((1-t)*x0+t*x_ref), 1.)
    rng = np.random.default_rng(seed)
    for i in range(local):
        rho = OLD_PAIR.rho1*10**rng.uniform(-1.5, .85)
        a = a0*np.exp(rng.normal(0., .75, 2))
        u = expit(logit(x0)+rng.normal(0., 1.35, 2))
        yield AttackCase(f"old-neighbor-{i}", rho, rho+.001, tuple(a), tuple(u), 1.)
    for i in range(count):
        family = i%4
        x1 = expit(rng.uniform(-4.5, 3.))
        if family == 0:  # fast-slow
            rho = 10**rng.uniform(-3., .4)
            a = np.array([rng.uniform(4., 40.), rng.uniform(-3., 4.)])
            x0 = expit(np.clip(logit([x1])[0]-(a[0]-a[1])*rng.uniform(.14, 1.35), -11.5, 11.5))
        elif family == 1:  # mixed
            rho = 10**rng.uniform(-1.3, 1.7)
            a = np.array([rng.uniform(1., 40.), -rng.uniform(.5, 40.)])
            x0 = rng.uniform(1e-5, x1)
        elif family == 2:  # comparable
            rho = 10**rng.uniform(-3., 1.5)
            a = rng.uniform(-10., 10., 2)
            x0 = expit(rng.uniform(-5.5, 5.5))
        else:  # ordered-negative growth at both nodes
            rho = 10**rng.uniform(-3., .6)
            a = -np.sort(10**rng.uniform(-1.4, 1.5, 2))
            x0 = expit(rng.uniform(-4.5, 5.9))
        yield AttackCase(f"switch-family-{family}-{i}", rho, rho+.001, tuple(a), (x0, x1), 1.)


def run(seed, count, local, horizon, samples, generations, controls_only, targeted=False, late=0):
    history = {}

    def inspect(case, *, report=False):
        key = (case.rho1, *case.alpha1, *case.u0)
        if key not in history:
            try:
                history[key] = examine(case, horizon=horizon, samples=samples)
            except FAILURES as error:
                history[key] = {"case": case._asdict(), "status": "numerical error", "error": str(error)}
        row = history[key]
        if report or (row["status"]=="qualifies" and min(row[key]["direction"]["ratio"] for key in ("pre","post")) < 0):
            emit({"kind": "case", **row})
        return row

    if controls_only:
        cases = [OLD_PAIR, LEVEL_RETURN]
    else:
        cases = _families(seed, count, local)
    for i, case in enumerate(cases):
        inspect(case, report=i<2)
    if generations and not controls_only:
        for j, region in enumerate(("pre", "post")):
            bounds = [(-2.8, .45), (-15., -.04), (-20., -.06), (-4.8, 4.8), (-4.8, 4.8)]
            initial = "latinhypercube"
            if targeted:
                bounds = [(-3., 1.6), (.05, 45.), (-25., -.01), (-11.5, 11.5), (-11.5, 11.5)]
                viable = [row for row in history.values() if row["status"]=="qualifies"
                          and row["case"]["alpha1"][0]>0>row["case"]["alpha1"][1]
                          and row.get(region+"_box") is not None]
                viable.sort(key=lambda row: row[region+"_box"]["direction"]["ratio"])
                entries = [row["case"] for row in viable[:6]]
                if entries:
                    vectors = np.array([[np.log10(case["rho1"]), *case["alpha1"], *logit(case["u0"])] for case in entries])
                    rng = np.random.default_rng(seed+300+j)
                    lo, hi = np.asarray(bounds).T
                    initial = [np.clip(v, lo, hi) for v in vectors]
                    for k in range(24-len(initial)):
                        center = vectors[k%len(vectors)]
                        perturbation = rng.normal(size=5)*[.40, 4.0, .7, .9, 1.1]
                        initial.append(np.clip(center+perturbation, lo, hi))
                    initial = np.asarray(initial)

            def objective(x):
                r, a0, a1, x0, x1 = map(float, x)
                r = 10**r
                c = AttackCase(f"optimize-{region}", r, r+.001, (a0, a1), tuple(expit([x0,x1])), 1.)
                row = inspect(c)
                measures = row.get(region+"_box")
                if row["status"]!="qualifies" or measures is None:
                    strength = row.get("low_wall_g0_limit")
                    return 1.4 if strength is None else 1.2+min(1., abs(strength)/10)
                return measures["direction"]["ratio"]
            opt = differential_evolution(objective, bounds, seed=seed+(region=="post"),
                                         maxiter=generations, popsize=4, polish=False, tol=0., atol=0., init=initial)
            emit({"kind": "optimization", "region": region, "evaluations": int(opt.nfev), "objective": float(opt.fun)})
    late_choices = [(key, row) for key, row in history.items()
                    if row["status"]=="no resolved upward H0" and (row.get("low_wall_g0_limit") or 0.)>0.]
    late_choices.sort(key=lambda item: item[1]["pre"]["direction"]["ratio"])
    for key, row in late_choices[:late]:
        case = AttackCase(**row["case"])
        try:
            extended = examine(case, horizon=min(1000., 4*horizon), samples=2*samples)
        except FAILURES as error:
            emit({"kind": "late replay error", "case": row["case"], "error": str(error)})
            continue
        history[key] = extended
        emit({"kind": "late replay", **extended})
    qualified = [row for row in history.values() if row["status"]=="qualifies"]
    replay_cache = {}
    for region in ("pre", "post", "pre_box", "post_box"):
        eligible = sorted((row for row in qualified if row.get(region) is not None),
                          key=lambda row: row[region]["direction"]["ratio"])
        for rank, row in enumerate(eligible[:2]):
            if id(row) not in replay_cache:
                replay_cache[id(row)] = original_replay(row)
            emit({"kind": "replay", "region": region, "rank": rank+1,
                  "scout": row, "unreset": replay_cache[id(row)]})
    if controls_only:
        old = next((r for r in history.values() if r["case"]["name"]==OLD_PAIR.name),None)
        if old is not None and "pre" in old:
            emit({"kind":"control replay","scout":old,"unreset":original_replay(old)})
    statuses = {}
    for row in history.values():
        tag = row["status"]
        statuses[tag] = statuses.get(tag, 0)+1
    emit({"kind": "summary", "seed": seed, "studies": len(history), "statuses": statuses,
          "negative_pre": sum(row["pre"]["direction"]["ratio"]<0 for row in qualified),
          "negative_post": sum(row["post"]["direction"]["ratio"]<0 for row in qualified),
          "horizon": horizon, "scout_rtol": SCOUT.rtol, "scout_atol": SCOUT.atol})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--random-count", type=int, default=260)
    parser.add_argument("--local-count", type=int, default=180)
    parser.add_argument("--horizon", type=float, default=48.)
    parser.add_argument("--samples", type=int, default=112)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--targeted", action="store_true", help="seed optimization around qualified mixed-growth cases")
    parser.add_argument("--late", type=int, default=0, help="extend this many still-negative H0 cases with positive limits")
    args = parser.parse_args()
    if min(args.random_count,args.local_count,args.generations,args.late)<0 or args.samples<24 or not .1<=args.horizon<=1000:
        parser.error("invalid sample counts or horizon")
    run(args.seed,args.random_count,args.local_count,args.horizon,args.samples,args.generations,args.controls_only,
        targeted=args.targeted,late=args.late)


if __name__ == "__main__":
    main()
