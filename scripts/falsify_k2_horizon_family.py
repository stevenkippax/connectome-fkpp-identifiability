"""Perturb the two-sided restart while following one finite node-0 valley."""

import argparse
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc

from falsify_k2_finite_horizon_shooting import Curve, FAILS, TAIL, pair_report, profile, replay
from falsify_k2_flow import NumericalError, logit, sigmoid
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_rho import emit


SCALES = np.array([6., 4.5, .65, .55, .7])
SPACINGS = (.11431646, .26, .55)
DOMAIN = np.array([.04, .65])


def declining_wall():
    """Find which fitted coefficients turn when one initial speed approaches zero."""
    x = .98
    for y in (.06, .10, .18, .26, .40):
        for fraction in (.815, .93, .995):
            r = fraction*4*y*(1-y)/(x-y)
            for eta in (.0005, .004, .015):
                case = TAIL._replace(name="declining wall", rho1=r, rho2=r+eta,
                                     alpha1=(-30., -4.), u0=(x, y))
                design = dict(y=y, fraction=fraction, r=r, eta=eta, case=case._asdict())
                try:
                    curve, result = profile(case, eta, (.08, 1.55), 36)
                    turns = [[dict(T=t, change=np.sign(curve.point(t+1e-4)["slope"][i]-
                                                       curve.point(t-1e-4)["slope"][i]))
                              for t in times] for i, times in enumerate(result["turns"])]
                    emit(dict(**design, count=result["accepted_equal_coordinate_slices"],
                              turns=turns, closest=result["closest"], intersections=result["hits"]))
                except FAILS as error:
                    emit(dict(**design, error=str(error)))


def family(parameters, spacings=SPACINGS):
    changes = SCALES * parameters
    case = TAIL._replace(alpha1=tuple(np.asarray(TAIL.alpha1)+changes[:2]),
                         u0=tuple(sigmoid(logit(TAIL.u0)+changes[2:4])))
    eta = .01 * np.exp(changes[4])
    curve = Curve(case, eta, DOMAIN[1])
    grid = np.r_[DOMAIN[0], .075, .105, .135, .168, .21, .27, .36, .49, DOMAIN[1]]
    slopes = [curve.point(t)["slope"][0] for t in grid]
    roots = _sign_brackets(grid, slopes, 2e-7)
    if len(roots) != 1 or not (slopes[0] < 0 < slopes[-1]):
        return curve.case, eta, None, []
    valley = brentq(lambda t: curve.point(t)["slope"][0], *roots[0], xtol=6e-12)
    pairs = []
    for tau in spacings:
        lo, hi = valley/(1.+tau), valley
        if lo <= DOMAIN[0] or hi*(1.+tau) >= DOMAIN[1]:
            continue

        def residual(early):
            return curve.point(early*(1.+tau))["beta"][0]-curve.point(early)["beta"][0]

        if not residual(lo) < -1e-6 or not residual(hi) > 1e-6:
            continue
        early = brentq(residual, lo, hi, xtol=6e-12)
        row = pair_report(curve, early, early*(1.+tau))
        end_slopes = [point["slope"][0] for point in row["points"]]
        if row["inside"] and row["separate"] and end_slopes[0] < -1e-5 and end_slopes[1] > 1e-5:
            pairs.append({**row, "coordinate": 0, "requested_tau": tau, "valley": valley,
                          "companion_secant": row["beta_gap"][1]/(row["clocks"][1]-row["clocks"][0]),
                          "early_clock_search": [lo, hi]})
    return curve.case, eta, valley, pairs


def connect(parameters, tau):
    """Resolve a parameter bracket while retaining the same clock valley."""
    @lru_cache(maxsize=32)
    def at(fraction):
        p = fraction*parameters
        case, eta, valley, rows = family(p, (tau,))
        if not rows:
            raise NumericalError(f"valley or original guards failed at fraction {fraction:.9g}")
        return {"fraction": fraction, "parameters": p, "case": case, "eta": eta, "row": rows[0],
                "residual": rows[0]["companion_secant"], "valley": valley}

    chain = [at(t) for t in np.linspace(0., 1., 9)]
    for before, after in zip(chain, chain[1:]):
        if abs(after["valley"]-before["valley"]) > .05:
            raise NumericalError("valley jump exceeded 0.05 under continuation")
        if before["residual"]*after["residual"] < 0. and min(abs(before["residual"]),abs(after["residual"])) > 2e-8:
            left, right = before["fraction"], after["fraction"]
            fraction = brentq(lambda t: at(t)["residual"], left, right, xtol=3e-11)
            hit = at(fraction)
            emit({"stage": "connected opposite signs", "tau": tau, "path": chain,
                  "fraction_bracket": [left,right], "signed_bracket": [before["residual"],after["residual"]],
                  "hit": hit})
            for stage, item in (("negative or positive endpoint", before), ("opposite endpoint", after),
                                ("candidate fixed coordinate", hit)):
                emit({"stage": stage, "parameters": item["parameters"],
                      **replay(item["case"], item["eta"], item["row"])})
            emit({"stage": "joint independent two-clock refit", "parameters": hit["parameters"],
                  **replay(hit["case"], hit["eta"], hit["row"], candidate=True)})
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=80, help="joint designs in a fixed Sobol sequence")
    parser.add_argument("--declining-wall", action="store_true", help="test the low-occupancy starter with one almost stopped node")
    args = parser.parse_args()
    if not 0 <= args.count <= 256:
        parser.error("count must be between 0 and 256")
    if args.declining_wall:
        declining_wall()
        return
    joint = (2.*qmc.Sobol(5,scramble=True,seed=37261).random_base2(8)-1.)[:args.count]
    local = .35*np.vstack((np.eye(5),-np.eye(5)))
    designs = np.vstack((np.zeros(5),local,joint))
    counts, closest, high = Counter(), {}, {}
    candidates = []
    for parameters in designs:
        try:
            case, eta, valley, pairs = family(parameters)
            counts["integrated"] += 1
        except FAILS as error:
            counts["unresolved"] += 1
            emit({"stage": "unresolved", "parameters": parameters, "error": str(error)})
            continue
        counts["resolved valleys"] += valley is not None
        counts["admissible families"] += bool(pairs)
        counts["admissible pairs"] += len(pairs)
        for row in pairs:
            tau, secant = row["requested_tau"], row["companion_secant"]
            item = {"parameters": parameters.copy(), "case": case, "eta": eta, "row": row}
            counts["positive" if secant > 0 else "negative"] += 1
            if secant > 2e-8:
                candidates.append((parameters.copy(),tau))
            if tau not in closest or abs(secant)<abs(closest[tau]["row"]["companion_secant"]):
                closest[tau] = item
            if tau not in high or secant>high[tau]["row"]["companion_secant"]:
                high[tau] = item
            emit({"stage": "scout", "parameters": parameters, "case": case._asdict(), "eta": eta, "row": row})
    for parameters, tau in candidates[:12]:
        try:
            counts["connected checks"] += 1
            if connect(parameters, tau):
                counts["connected sign brackets"] += 1
                break
        except FAILS as error:
            emit({"stage": "unresolved connection", "parameters": parameters, "tau": tau, "error": str(error)})
    emit({"stage": "summary", "counts": dict(counts)})
    if not counts["connected sign brackets"] and closest:
        item = min(closest.values(),key=lambda entry: abs(entry["row"]["companion_secant"]))
        emit({"stage": "closest companion secant", "parameters": item["parameters"], "row": item["row"],
              **replay(item["case"], item["eta"], item["row"])})
        emit({"stage": "highest signed companion secants", "items": list(high.values())})


if __name__ == "__main__":
    main()
