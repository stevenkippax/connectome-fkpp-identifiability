"""Balance D-field squares on an independently refitted upward Q=0 branch."""

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, logit, sigmoid, sigmoid_difference, sigmoid_prime, solve_flow
from falsify_k2_level_continuation import NUMERICAL_FAILURES, Q_FLOOR, _sign_brackets
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit
from falsify_k2_work_slope import SETTINGS, _event, _slope_candidate, _slope_metrics


@dataclass(frozen=True)
class Edge:
    source: str
    anchor: AttackCase
    offset: tuple
    fraction: tuple
    clock: tuple

    def case(self, fraction):
        return _slope_candidate(self.anchor, fraction*np.asarray(self.offset))

    def hint(self, fraction):
        return float(np.interp(fraction, self.fraction, self.clock))


EDGES = {
    "projection": Edge(
        "remote-work-projection.jsonl row 4",
        AttackCase("projection-E1-min", .001133304265185042, .002506113848921656,
                   (3.3704909773087226, .5714224861447417), (.010386966393435141, .0025326822484726826),
                   11.792194824125627),
        (-.7142150321447078, -.24489249540006364, .3006931035059357, -.4871626583388572,
         -.8504721886662459, -.46363698119823815),
        (.6000000000000001, .8), (14.069400750709663, 14.871804207238592),
    ),
    "sharp": Edge(
        "remote-sharp-slope-energy.jsonl row 13",
        AttackCase("slope-slope-verified-joint", .0012561411630262094, .0026061540004708545,
                   (4.06475327424235, .3714629807051895), (.009298573893617173, .006404477796454426),
                   17.51152744734943),
        (-.33510691866685793, -.1886239648217607, .23138627683368723, .2747411779772958,
         -.2494008434181008, -.45628335751069216),
        (.4, .6000000000000001), (16.072986352657818, 15.421057717760133),
    ),
}


def fields(case, alpha2, z, zv, gap, q_slope):
    """Compute peak-scale controls and the norm-square difference directly."""
    da = alpha2-np.asarray(case.alpha1)
    dr = case.rho2-case.rho1
    spread = sigmoid_difference(z[0], z[1])
    spread_change = gap[0]-gap[1]
    d_u = da*sigmoid_prime(z)-dr*np.array([spread, -spread])
    d_change = da*(sigmoid(-z)-sigmoid(zv))*gap-dr*np.array([spread_change, -spread_change])
    d_v = d_u+d_change
    squares = float(d_u@d_u), float(d_v@d_v)
    mean = (squares[0]+squares[1])/2
    imbalance = float(d_change@(2*d_u+d_change))
    return {"D_u": d_u, "D_v": d_v, "D_change": d_change,
            "D_u_norm_sq": squares[0], "D_v_norm_sq": squares[1], "mean_D_squared": mean,
            "endpoint_imbalance": imbalance, "relative_endpoint_imbalance": imbalance/mean,
            "direct_norm_square_subtraction": squares[1]-squares[0],
            "common_J_at_balance": q_slope-mean, "relative_common_J_at_balance": (q_slope-mean)/mean}


def evaluate(edge, fraction, settings):
    case, hint = edge.case(fraction), edge.hint(fraction)
    _, shot, speed, heterogeneity = shoot(case, settings, False)
    if min(*case.alpha1, *shot.alpha) <= 0 or max(*case.alpha1, *shot.alpha) > 50:
        raise NumericalError("positive-growth box lost along the branch")
    radius = max(.35, .085*hint)
    lower, upper = max(.001, hint-radius), hint+radius
    initial = logit(case.u0)
    u = solve_flow(case.rho1, case.alpha1, initial, 1+upper, settings, dense_output=True)
    v = solve_flow(case.rho2, shot.alpha, initial, 1+upper, settings, dense_output=True)
    mismatch = float(np.max(abs(v.at(1.)-u.at(1.))))
    if mismatch > 2e-11 or min(speed, heterogeneity) <= 1e-6:
        raise NumericalError("unresolved scan-2 fit or degenerate initial condition")

    def states(t):
        z, zv = u.at(1+t), v.at(1+t)
        return z, zv, sigmoid_difference(zv, z)

    def measure(t):
        return _slope_metrics(case, shot.alpha, *states(t))

    grid = np.unique(np.r_[np.linspace(lower, upper, 19), hint])
    values = measure(grid)
    roots = _sign_brackets(grid, values["Q"], Q_FLOOR)
    if len(roots) != 1:
        raise NumericalError("local clock window did not isolate one Q crossing")
    root = _event(case, measure, roots[0])
    if (not root["resolved"] or root["direction"] != "up" or root["gap"] < 1e-7 or
            root["mean_D_squared"] < 1e-8 or root["Q_slope"] < 1e-9):
        raise NumericalError("local Q crossing lost its resolved upward branch margins")
    if min(float(measure(t)["Q_slope"]) for t in root["bracket"]) < 1e-9:
        raise NumericalError("Q slope lost its positive local bracket margin")
    z, zv, gap = states(root["tau"])
    return {**root, **fields(case, shot.alpha, z, zv, gap, root["Q_slope"]),
            "case": case._replace(tau=root["tau"])._asdict(), "alpha2": shot.alpha,
            "fraction": fraction, "hint": hint, "clock_window": [lower, upper],
            "scan2_u": sigmoid(u.at(1.)), "scan2_v": sigmoid(v.at(1.)), "scan2_logit_mismatch": mismatch,
            "u3": sigmoid(z), "v3": sigmoid(zv), "scan3_physical_gap": gap,
            "initial_speed": speed, "initial_heterogeneity": heterogeneity,
            "method": settings.method, "rtol": settings.rtol, "atol": settings.atol}


def solve(edge, settings):
    cache = {}

    def on_branch(fraction):
        if fraction not in cache:
            cache[fraction] = evaluate(edge, fraction, settings)
        return cache[fraction]

    left, right = edge.fraction
    chain = [on_branch(float(fraction)) for fraction in np.linspace(left, right, 5)]
    clock_ratios = [abs(b["tau"]-a["tau"])/min(a["tau"], b["tau"]) for a, b in zip(chain, chain[1:])]
    if max(clock_ratios) > .06:
        raise NumericalError("clock changes too rapidly between branch checks")
    values = [row["relative_endpoint_imbalance"] for row in chain]
    if min(abs(values[0]), abs(values[-1])) <= 1e-9 or values[0]*values[-1] >= 0:
        raise NumericalError("original trajectories did not preserve the signed imbalance bracket")
    transitions = [i for i in range(4) if values[i]*values[i+1] < 0]
    if len(transitions) != 1:
        raise NumericalError("imbalance does not have a unique sampled sign reversal")
    i = transitions[0]
    f0, f1 = chain[i]["fraction"], chain[i+1]["fraction"]
    fraction = brentq(lambda f: on_branch(f)["relative_endpoint_imbalance"], f0, f1, xtol=2e-9)
    event = on_branch(fraction)
    return {"method": settings.method, "rtol": settings.rtol, "atol": settings.atol,
            "inputs": [chain[0], chain[-1]], "fraction_bracket": [f0, f1],
            "trace": [{key: item[key] for key in ("fraction", "tau", "Q_bracket", "Q_slope", "M",
                                                  "relative_endpoint_imbalance", "gap")} for item in chain],
            "evaluations": len(cache), "balance": event}


def qualified(event):
    return abs(event["relative_endpoint_imbalance"]) < 2e-10 and abs(event["relative_Q"]) < 2e-10


def compare(edge):
    results = []
    for settings in SETTINGS:
        try:
            results.append(solve(edge, settings))
        except NUMERICAL_FAILURES as error:
            results.append({"method": settings.method, "error": str(error)})
    replay = []
    if all("balance" in item for item in results):
        first, second = [item["balance"] for item in results]
        delta_fraction, delta_tau = abs(first["fraction"]-second["fraction"]), abs(first["tau"]-second["tau"])
        for settings, other in zip(SETTINGS, (second, first)):
            try:
                replay.append(evaluate(edge, other["fraction"], settings))
            except NUMERICAL_FAILURES as error:
                replay.append({"method": settings.method, "error": str(error)})
        agreement = (delta_fraction < 2e-5 and delta_tau < 2e-6 and
                     all("error" not in row and qualified(row) for row in (first, second, *replay)))
    else:
        delta_fraction = delta_tau = None
        agreement = False
    return {"source": edge.source, "anchor": edge.anchor._asdict(), "offset": edge.offset,
            "archive_fraction_bracket": edge.fraction, "archive_clock_hints": edge.clock,
            "independent": results, "cross_replays": replay, "solver_fraction_difference": delta_fraction,
            "solver_tau_difference": delta_tau, "independently_verified_balance": agreement}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", choices=tuple(EDGES), default="projection")
    args = parser.parse_args()
    emit(compare(EDGES[args.edge]))


if __name__ == "__main__":
    main()
