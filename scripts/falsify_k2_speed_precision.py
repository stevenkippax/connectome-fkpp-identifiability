"""Replay the speed-tie-3391 C12a orbit using arbitrary-precision physical Taylor IVPs."""

import argparse
from functools import lru_cache
import json

from mpmath import mp

from falsify_k2_level_precision import _velocity, taylor_flow


RHO = "0.004120355245370179"
ALPHA = ("-2.531593436850118", "-2.531671434867502")
START = ("0.001722457336831833", "0.0017062591794915938")


def replay(dps):
    with mp.workdps(dps):
        rho = mp.mpf(RHO)
        rates = tuple(-mp.mpf(a) for a in ALPHA)
        initial = tuple(1 - mp.mpf(x) for x in START)
        a, b = mp.mpf(0), mp.mpf(1)

        @lru_cache(maxsize=32)
        def orbit(t):
            state = taylor_flow(initial, rho, rates, t)
            velocity = _velocity(state, rho, rates)
            logit_velocity = tuple(v / (x * (1 - x)) for v, x in zip(velocity, state))
            return state, velocity, logit_velocity

        def speed_gap(t):
            _, _, velocity = orbit(t)
            return abs(velocity[0]) - abs(velocity[1])

        bracket = tuple(map(mp.mpf, (".57", ".60")))
        bracket_gaps = tuple(map(speed_gap, bracket))
        endpoint_gaps = (speed_gap(a), speed_gap(b))
        if not (bracket_gaps[0] < 0 < bracket_gaps[1] and endpoint_gaps[0] < 0 < endpoint_gaps[1]):
            raise ArithmeticError("speed gap does not bracket a fastest-coordinate switch")

        tie = mp.findroot(speed_gap, bracket, tol=mp.power(10, -(dps - 16)), verify=False)
        if not (bracket[0] < tie < bracket[1] and abs(speed_gap(tie)) <= mp.power(10, -(dps - 9))):
            raise ArithmeticError("unresolved interior speed tie")

        x_a, x_b = (orbit(t)[0] for t in (a, b))
        logit = lambda x: mp.log(x) - mp.log1p(-x)
        chord = tuple((logit(y) - logit(x)) / (b - a) for x, y in zip(x_a, x_b))
        chord_norm = max(map(abs, chord))
        end_norm = max(map(abs, orbit(b)[2]))

        def report(x):
            return mp.nstr(x, dps)

        def point(t):
            state, velocity, logit_velocity = orbit(t)
            return {"t": report(t), "state": list(map(report, state)), "physical_velocity": list(map(report, velocity)),
                    "logit_velocity": list(map(report, logit_velocity)), "speed_gap": report(speed_gap(t))}

        return {
            "name": "speed-tie-3391", "dps": dps, "rho": RHO, "original_alpha": ALPHA, "original_u0": START,
            "reflected_alpha": list(map(report, rates)), "bracket": list(map(report, bracket)),
            "bracket_speed_gaps": list(map(report, bracket_gaps)),
            "a": point(a), "tie": point(tie), "b": point(b), "logit_chord": list(map(report, chord)),
            "terminal_logit_speed": report(end_norm), "logit_chord_norm": report(chord_norm),
            "speed_to_chord_ratio": report(end_norm / chord_norm),
            "secant_margin": report(chord_norm - end_norm),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dps", type=int, nargs="+", default=(40, 60))
    args = parser.parse_args()
    if any(dps < 35 for dps in args.dps):
        parser.error("use at least 35 working decimal digits for this tie")
    for dps in args.dps:
        print(json.dumps(replay(dps)), flush=True)


if __name__ == "__main__":
    main()
