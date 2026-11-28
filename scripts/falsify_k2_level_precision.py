"""Check a signed potential crossing by Taylor integration of the physical K2 ODE."""

from mpmath import mp


WITNESSES = {
    "post": {
        "rho1": ".0025", "rho2": ".0077", "alpha1": ("6", ".32"), "u0": (".05", ".18"),
        "bracket": ("4.5", "5.3"), "alpha2_guess": ("6.014329624271412", ".31074301717562763"),
        "before_match": False,
    },
    "pre": {
        "rho1": ".31", "rho2": "1.07", "alpha1": ("2.2", "-.7"), "u0": (".64", ".19"),
        "bracket": (".58", ".66"), "alpha2_guess": ("5.28465552321185", "-3.35553989274231"),
        "before_match": True,
    },
}


def _velocity(state, rho, alpha):
    x, y = state
    spread = x - y
    return (-rho * spread + alpha[0] * x * (1 - x),
            rho * spread + alpha[1] * y * (1 - y))


def _square_coefficient(coefficients, n):
    exchange_pairs = sum(coefficients[k] * coefficients[n - k] for k in range((n + 1) // 2))
    return 2 * exchange_pairs + (coefficients[n // 2] ** 2 if n % 2 == 0 else 0)


def _taylor_step(state, rho, alpha, step, order):
    xs, ys = [state[0]], [state[1]]
    for n in range(order):
        spread = xs[n] - ys[n]
        scale = step / (n + 1)
        xs.append(scale * (-rho * spread + alpha[0] * (xs[n] - _square_coefficient(xs, n))))
        ys.append(scale * (rho * spread + alpha[1] * (ys[n] - _square_coefficient(ys, n))))
    tail = max(mp.fsum(abs(value) for value in series[-4:]) for series in (xs, ys))
    return (mp.fsum(xs), mp.fsum(ys)), tail


def taylor_flow(state, rho, alpha, duration, *, order=None):
    """Propagate in the active mpmath context with adaptive local Taylor steps."""
    state, alpha = (tuple(map(mp.mpf, pair)) for pair in (state, alpha))
    rho, duration = mp.mpf(rho), mp.mpf(duration)
    order = max(26, mp.dps // 2 + 8) if order is None else order
    if duration < 0 or order < 8:
        raise ValueError("Taylor propagation requires duration >= 0 and order >= 8")
    local_tolerance = mp.power(10, 7 - mp.dps)
    step = 1 / (1 + 2 * abs(rho) + max(map(abs, alpha)))
    elapsed = mp.mpf(0)
    while elapsed < duration:
        step = min(step, duration - elapsed)
        next_state, tail = _taylor_step(state, rho, alpha, step, order)
        target = local_tolerance * min(step, 1)
        if tail <= target:
            state, elapsed = next_state, elapsed + step
        growth = (target / tail) ** (mp.mpf(1) / (order - 4)) if tail else mp.mpf(2)
        step *= max(mp.mpf("0.2"), min(mp.mpf(2), mp.mpf("0.85") * growth))
        if elapsed < duration and elapsed + step == elapsed:
            raise ArithmeticError("Taylor propagation step fell below working precision")
    return state


def _level_difference(u, v, gap, rates):
    spread_u, spread_v = u[0] - u[1], v[0] - v[1]
    return -gap * (spread_v - spread_u) * (spread_v + spread_u) / 2 + mp.fsum(
        rate * (y - x) * ((x + y) / 2 - (x**2 + x * y + y**2) / 3)
        for rate, x, y in zip(rates, u, v)
    )


def _level_velocity(state, rho, alpha, gap, rates):
    x, y = state
    gradient_x = -gap * (x - y) + rates[0] * x * (1 - x)
    gradient_y = gap * (x - y) + rates[1] * y * (1 - y)
    dx, dy = _velocity(state, rho, alpha)
    return gradient_x * dx + gradient_y * dy


def check_level_crossing(rho1, rho2, alpha1, u0, bracket, alpha2_guess, *, dps=45, order=None,
                         before_match=False):
    """Shoot the match at t=1, then refine a bracket for H(v)-H(u).

    The bracket gives elapsed times after t=1 by default, or absolute times in
    (0, 1) when before_match=True.
    Decimal strings preserve stated input values. Output values are decimal strings.
    This is a numerical check using an adaptive Taylor tail estimate.
    """
    with mp.workdps(dps + 14):
        rho1, rho2 = mp.mpf(rho1), mp.mpf(rho2)
        alpha1, u0, alpha2_guess = (tuple(map(mp.mpf, pair)) for pair in (alpha1, u0, alpha2_guess))
        left, right = map(mp.mpf, bracket)
        if not (0 < rho1 < rho2 and 0 < left < right and all(0 < x < 1 for x in u0)):
            raise ValueError("require ordered positive rates, a positive ordered bracket and interior u0")
        if before_match and right >= 1:
            raise ValueError("a before-match bracket must lie strictly inside (0, 1)")

        def flow(state, rho, alpha, duration):
            return taylor_flow(state, rho, alpha, duration, order=order)

        u1 = flow(u0, rho1, alpha1, 1)

        def scan2_defect(a, b):
            return tuple(v - u for u, v in zip(u1, flow(u0, rho2, (a, b), 1)))

        goal = mp.power(10, -(dps + 2))
        alpha2 = tuple(mp.findroot(scan2_defect, alpha2_guess, tol=goal**2, maxsteps=16))
        v1 = flow(u0, rho2, alpha2, 1)
        residual = tuple(v - u for u, v in zip(u1, v1))
        if max(map(abs, residual)) > goal:
            raise ArithmeticError("scan-2 shooting did not converge to the required precision")

        gap = rho2 - rho1
        rates = tuple(b - a for a, b in zip(alpha1, alpha2))
        origin = 0 if before_match else 1
        base_u, base_v = (u0, u0) if before_match else (u1, v1)
        ul, vl = flow(base_u, rho1, alpha1, left), flow(base_v, rho2, alpha2, left)

        def sample(offset):
            u, v = flow(ul, rho1, alpha1, offset - left), flow(vl, rho2, alpha2, offset - left)
            value = _level_difference(u, v, gap, rates)
            slope = _level_velocity(v, rho2, alpha2, gap, rates) - _level_velocity(u, rho1, alpha1, gap, rates)
            return value, slope

        f_left, f_right = sample(left)[0], sample(right)[0]
        if not f_left * f_right < 0:
            raise ValueError(f"level does not have opposite signs in the bracket: {f_left}, {f_right}")
        lower, upper = left, right
        offset = (lower + upper) / 2
        for _ in range(4 * dps + 20):
            value, slope = sample(offset)
            if value == 0 or (slope and abs(value / slope) <= goal * max(1, offset)):
                break
            if f_left * value > 0:
                lower = offset
            else:
                upper = offset
            newton = offset - value / slope if slope else offset
            offset = newton if lower < newton < upper else (lower + upper) / 2
        else:
            raise ArithmeticError("level crossing did not converge to the required precision")

        # Reintegrate both trajectories from their original initial state for the reported root.
        time = origin + offset
        u_cross = flow(u0, rho1, alpha1, time)
        v_cross = flow(u0, rho2, alpha2, time)
        state_gap = tuple(v - u for u, v in zip(u_cross, v_cross))
        gap_norm = mp.hypot(*state_gap)
        fields = {
            "alpha2": alpha2, "time_bracket": (origin + left, origin + right),
            "bracket_levels": (f_left, f_right), "scan2_u": u1, "scan2_v": v1,
            "scan2_residual": residual, "scan2_max_abs_residual": max(map(abs, residual)),
            "crossing_time": time, "crossing_u": u_cross, "crossing_v": v_cross,
            "crossing_state_gap": state_gap, "crossing_gap_norm": gap_norm,
            "level_residual": _level_difference(u_cross, v_cross, gap, rates),
            "level_slope": (_level_velocity(v_cross, rho2, alpha2, gap, rates)
                            - _level_velocity(u_cross, rho1, alpha1, gap, rates)),
        }
        if not before_match:
            fields.update(tau=offset, tau_bracket=(left, right), scan3_time=time,
                          scan3_u=u_cross, scan3_v=v_cross, scan3_state_gap=state_gap, scan3_gap_norm=gap_norm)
        return {"dps": dps, "before_match": before_match, **{
            key: [mp.nstr(entry, dps, min_fixed=-4) for entry in value]
            if isinstance(value, tuple) else mp.nstr(value, dps, min_fixed=-4)
            for key, value in fields.items()
        }}


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", choices=WITNESSES, help="named input pair (default: post)")
    parser.add_argument("--before-match", action=argparse.BooleanOptionalAction, default=None,
                        help="interpret the bracket as absolute times in (0, 1)")
    parser.add_argument("--bracket", nargs=2, metavar=("LEFT", "RIGHT"),
                        help="decimal endpoints for the signed level bracket")
    parser.add_argument("--dps", type=int, default=45, help="decimal digits to report")
    parser.add_argument("--order", type=int, help="override the adaptive-step Taylor series order")
    args = parser.parse_args()
    name = args.witness or ("pre" if args.before_match else "post")
    inputs = WITNESSES[name].copy()
    if args.before_match is not None and args.before_match != inputs["before_match"]:
        if args.bracket is None:
            parser.error("set --bracket when changing the named witness's time interval")
        inputs["before_match"] = args.before_match
    if args.bracket is not None:
        inputs["bracket"] = tuple(args.bracket)
    result = check_level_crossing(**inputs, dps=args.dps, order=args.order)
    print(json.dumps({"witness": name, "inputs": inputs, **result}, indent=2))


if __name__ == "__main__":
    main()
