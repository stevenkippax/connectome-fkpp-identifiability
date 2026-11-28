"""Independently replay a finite signed clock density using physical Taylor IVPs."""

import argparse
from functools import lru_cache
import json

from mpmath import mp

from falsify_k2_clock_precision import _clocks, _shot
from falsify_k2_level_precision import _velocity, taylor_flow


WITNESS = {
    "name": "negative-finite-density",
    "rho1": "0.012820710701495656",
    "rho2": "0.012830710701495656",
    "alpha1": ("-1.9524685276489826", "1.953482147984981"),
    "u0": ("0.8596830461896148", "0.9968425757015177"),
}
Q = ".99503"
CLOCKS = ("2.98095507", "2.98191589")


def _arrive(orbit, field, q, upper, goal):
    lo, hi = mp.mpf(0), upper
    top, bottom = orbit(lo)[1], orbit(hi)[1]
    if not bottom < q < top:
        raise ValueError("fixed coordinate must lie strictly inside the bracketed decreasing orbit")
    t = hi*(top-q)/(top-bottom)
    for _ in range(30):
        state = orbit(t)
        defect = state[1]-q
        speed = field(state)[1]
        if not speed < 0:
            raise ArithmeticError("node-1 velocity is not strictly decreasing at the arrival")
        update = defect/speed
        if abs(update) <= goal:
            return t, state
        if defect > 0:
            lo = t
        else:
            hi = t
        trial = t-update
        t = trial if lo < trial < hi else (lo+hi)/2
    raise ArithmeticError("fixed-coordinate clock did not converge")


def _terms(u, v, fields, r, s, a, b, delta):
    kappa = r/s
    U, V = [tuple(dx/(x*(1-x)) for dx, x in zip(field(state), state))
            for field, state in zip(fields, (u, v))]
    p = u[1]*(1-u[1])
    y = v[0]-u[0]
    g_u = tuple((bb-aa)-(s-r)*(x-u[1-i])/(x*(1-x))
                for i, (aa, bb, x) in enumerate(zip(a, b, u)))
    g_v = tuple((bb-aa)-(s-r)*(x-v[1-i])/(x*(1-x))
                for i, (aa, bb, x) in enumerate(zip(a, b, v)))
    g0 = delta[0]+(1-kappa)*V[0]
    f0 = [(x[0]-x[1])/(x[0]*(1-x[0])) for x in (u, v)]
    positive = g0*(delta[1]+r*y/p)
    subtracted = (1-kappa)*(-V[1])*r*(f0[1]-f0[0])
    direct = g0*(V[1]-U[1])+(1-kappa)*(-V[1])*(V[0]-U[0])
    N = positive-subtracted
    return {"y": y, "g_u": g_u, "g_v": g_v, "g0_identity_defect": g0-g_v[0],
            "base_logit_velocity": U, "rival_logit_velocity": V,
            "positive": positive, "subtracted": subtracted, "N": N, "N_direct": direct,
            "formula_defect": N-direct, "A": subtracted/positive if positive else None}


def replay(case, q_text, guesses, digits):
    with mp.workdps(digits+12):
        r = mp.mpf(case["rho1"])
        s = mp.mpf(case["rho2"]) if "rho2" in case else r+mp.mpf(case["eta"])
        a, start = (tuple(map(mp.mpf, case[k])) for k in ("alpha1", "u0"))
        q = mp.mpf(q_text)
        if not 0 < r < s or not (len(a) == len(start) == 2 and all(0 < x < 1 for x in start)):
            raise ValueError("require ordered positive diffusion and two interior initial values")
        goal = mp.power(10, -digits+3)
        b, u_scan, v_scan, defect = _shot(start, r, s, a, goal)
        raw_delta = tuple(r/s*bi-ai for ai, bi in zip(a, b))
        if raw_delta[0]*raw_delta[1] <= 0:
            raise ValueError("positive-y chart requires strict same-sign delta")
        sign = 1 if raw_delta[0] > 0 else -1
        order = tuple(sorted((0, 1), key=lambda i: sign*raw_delta[i], reverse=True))

        def oriented(vector):
            return tuple(sign*vector[i] for i in order)

        def state(raw):
            return tuple(raw[i] if sign > 0 else 1-raw[i] for i in order)

        delta, aa, bb = map(oriented, (raw_delta, a, b))
        if not delta[0] > delta[1] > 0:
            raise ValueError("same-sign delta is not strictly ordered")
        fields = (lambda value: _velocity(value, r, aa), lambda value: _velocity(value, s, bb))

        def original(rho, alpha):
            @lru_cache(maxsize=128)
            def at(elapsed):
                return state(taylor_flow(start, rho, alpha, 1+elapsed))
            return at

        orbits = original(r, a), original(s, b)
        clocks, iterations = _clocks(orbits, fields, tuple(map(mp.mpf, guesses)), goal)
        at_return = [path(t) for path, t in zip(orbits, clocks)]
        return_defect = max(abs(v-u) for u, v in zip(*at_return))
        q_top = min(state(u_scan)[1], state(v_scan)[1])
        q_return = sum(point[1] for point in at_return)/2
        if not q_return < q < q_top or return_defect > goal:
            raise ArithmeticError("unresolved geometric return or fixed q not inside its phase loop")

        def at_q(target, upper):
            arrivals = [_arrive(path, field, target, late, goal)
                        for path, field, late in zip(orbits, fields, upper)]
            times, states = zip(*arrivals)
            return times, states

        arrivals, uv = at_q(q, clocks)
        values = _terms(*uv, fields, r, s, aa, bb, delta)
        fixed_coordinate_defect = max(abs(point[1]-q) for point in uv)
        bracket_width = min((q_top-q_return)/1000, q_return/1000)
        upper = tuple(t+max(mp.mpf(".01"), t/20) for t in clocks)
        samples = []
        for endpoint in (q_return+bracket_width, q_return-bracket_width):
            _, xy = at_q(endpoint, upper)
            samples.append({"q": endpoint, "y": xy[1][0]-xy[0][0]})
        if not (samples[0]["y"] > 0 > samples[1]["y"] and values["y"] > 0):
            raise ArithmeticError("expected positive-y loop or transverse return did not reproduce")
        scan_terms = _terms(state(u_scan), state(v_scan), fields, r, s, aa, bb, delta)
        uvel, vvel = [field(x) for field, x in zip(fields, at_return)]
        determinant = uvel[0]*vvel[1]-uvel[1]*vvel[0]
        lag = clocks[1]-clocks[0]

        def decimal(value):
            if isinstance(value, dict):
                return {key: decimal(v) for key, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [decimal(v) for v in value]
            if isinstance(value, mp.mpf):
                return mp.nstr(value, digits)
            return value

        return decimal({
            "name": case.get("name", "finite-density"), "digits": digits, "working_dps": mp.dps,
            "rho1": r, "rho2": s, "eta": s-r, "alpha1": a, "alpha2": b, "u0": start,
            "scan2_defect": defect, "node_order": order, "reflected": bool(sign < 0), "delta": delta,
            "scan2_q": q_top, "scan2_g_u": scan_terms["g_u"], "scan2_g_v": scan_terms["g_v"],
            "scan2_physical_u": state(u_scan), "fixed_q": q, "fixed_q_arrival_times": arrivals,
            "fixed_q_states": uv, "fixed_coordinate_defect": fixed_coordinate_defect, **values,
            "geometric_clocks": clocks, "return_iterations": iterations, "geometric_state_u": at_return[0],
            "geometric_state_v": at_return[1], "geometric_defect": return_defect,
            "geometric_phase_bracket": samples, "geometric_lag": lag,
            "geometric_tangent_sine": determinant/(mp.hypot(*uvel)*mp.hypot(*vvel)),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="raw JSON with rho1, rho2 or eta, alpha1 and u0")
    parser.add_argument("--q", default=Q)
    parser.add_argument("--clocks", nargs=2, default=CLOCKS, metavar=("T_U", "T_V"),
                        help="elapsed geometric return guesses measured after scan 2")
    parser.add_argument("--digits", nargs="+", type=int, default=(32, 48))
    args = parser.parse_args()
    if any(digits < 25 for digits in args.digits):
        parser.error("use at least 25 requested digits")
    case = json.loads(args.case, parse_float=str) if args.case else WITNESS
    for digits in args.digits:
        print(json.dumps(replay(case, args.q, args.clocks, digits), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
