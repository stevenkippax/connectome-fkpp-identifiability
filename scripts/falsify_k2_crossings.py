"""Numerical sign and integral diagnostics for dense K2 trajectories.

Callbacks take a scalar time and return a mapping of consistently named scalar
or vector fields. Time is normalized so the first two scans are at 0 and 1.
This module uses only the standard library and is independent of the ODE solver.
"""

import math
import sys
from functools import lru_cache


_EPS = sys.float_info.epsilon
_AUXILIARY_FIELDS = {
    "u", "v", "f_u", "f_v", "spread_difference", "logit_velocity_u", "logit_velocity_v",
}


def _vector(value):
    if hasattr(value, "__iter__") and getattr(value, "ndim", 1) != 0:
        return tuple(float(component) for component in value)
    return (float(value),)


def _difference(a, b):
    return tuple(right - left for left, right in zip(a, b, strict=True))


def _with_derived_fields(sample, t):
    fields = {name: _vector(value) for name, value in sample(t).items()}
    for name, key_u, key_v in (
        ("delta", "u", "v"),
        ("delta_dot", "u_dot", "v_dot"),
        ("f_difference", "f_u", "f_v"),
        ("logit_velocity_delta", "logit_velocity_u", "logit_velocity_v"),
    ):
        if name not in fields and key_u in fields and key_v in fields:
            fields[name] = _difference(fields[key_u], fields[key_v])
    for name, key in (("rank_u", "u"), ("rank_v", "v"), ("forcing_gap", "forcing"),
                      ("rank_u_dot", "u_dot"), ("rank_v_dot", "v_dot"), ("forcing_gap_dot", "forcing_dot")):
        if name not in fields and key in fields:
            left, right = fields[key]
            fields[name] = (left - right,)
    return fields


def _sign(value, floor):
    if not math.isfinite(value):
        return None
    if abs(value) <= floor:
        return 0
    return 1 if value > 0.0 else -1


def _finite(value):
    return value if math.isfinite(value) else None


def _grid(a, b, samples, extra_times):
    width = b - a
    uniform = {a + width * (i / samples) for i in range(1, samples)}
    edge_distances = [math.ldexp(width, -k) for k in range(4, 43, 2)]
    uniform.update(a + dx for dx in edge_distances)
    uniform.update(b - dx for dx in edge_distances)
    uniform.update(extra_times)
    return [a, *sorted(t for t in uniform if a < t < b), b]


def _zero_edge(evaluate, known_nonzero, known_zero):
    """Approach the first raw zero from the corresponding bracket side."""
    for _ in range(128):
        middle = known_nonzero + (known_zero - known_nonzero) / 2.0
        if middle in (known_zero, known_nonzero):
            return known_zero
        value = evaluate(middle)
        if not math.isfinite(value):
            return None
        if value == 0.0:
            known_zero = middle
        else:
            known_nonzero = middle
    return known_zero


def _localize(evaluate, a, b, fa, fb, floor, root_xtol):
    """Bisect using raw values after establishing opposite trusted signs."""
    increasing = fa < fb
    for _ in range(256):
        middle = a + (b - a) / 2.0
        if middle in (a, b):
            break
        fm = evaluate(middle)
        if not math.isfinite(fm):
            return None, [a, b], "nonfinite_in_bracket"
        if fm == 0.0:
            left = evaluate(math.nextafter(middle, a))
            right = evaluate(math.nextafter(middle, b))
            if not math.isfinite(left) or not math.isfinite(right):
                return None, [a, b], "nonfinite_in_bracket"
            if left == 0.0 or right == 0.0:
                zero_band = [_zero_edge(evaluate, a, middle), _zero_edge(evaluate, b, middle)]
                if None in zero_band:
                    return None, [a, b], "nonfinite_in_bracket"
                return None, zero_band, "rounded_zero_plateau"
            if (left < 0.0) == increasing and (right > 0.0) == increasing:
                return middle, [middle, middle], "isolated_zero"
            if (left > 0.0) == (right > 0.0):
                if (left > 0.0) == (fa > 0.0):
                    a, fa = math.nextafter(middle, b), right
                else:
                    b, fb = math.nextafter(middle, a), left
                continue
            return None, [a, b], "ambiguous_zero"
        if (fm > 0.0) == (fa > 0.0):
            a, fa = middle, fm
        else:
            b, fb = middle, fm
    # Keep bisecting after root_xtol so a narrower raw-zero plateau is found.
    residual_bound = max(2.0 * floor, 8.0 * _EPS * max(abs(fa), abs(fb)))
    if max(abs(fa), abs(fb)) > residual_bound or (b - a > root_xtol and math.nextafter(a, b) != b):
        return None, [a, b], "unresolved_at_time_tolerance"
    return a + (b - a) / 2.0, [a, b], "localized"


def _slope(evaluate, root, a, b, floor, increasing, derivative):
    """Check slope consistency at two scales, allowing for amplitude noise."""
    radius = 0.8 * min(root - a, b - root)
    if radius <= 0.0 or root - radius / 2.0 == root or root + radius / 2.0 == root:
        return {"value": None, "error": None, "transverse": None}
    outer = (evaluate(root + radius) - evaluate(root - radius)) / (2.0 * radius)
    inner = (evaluate(root + radius / 2.0) - evaluate(root - radius / 2.0)) / radius
    value = derivative(root) if derivative is not None else inner
    error = 2.0 * max(abs(inner - outer), abs(value - inner)) + 2.0 * floor / radius
    transverse = None
    if math.isfinite(value) and math.isfinite(error):
        transverse = value > error if increasing else value < -error
    return {"value": _finite(value), "error": _finite(error), "transverse": transverse}


def _trend(values, floor):
    low, high = math.inf, -math.inf
    up = down = False
    for value in values:
        if not math.isfinite(value):
            return "unresolved_nonfinite"
        up |= value - low > 2.0 * floor
        down |= high - value > 2.0 * floor
        low, high = min(low, value), max(high, value)
    if up and down:
        return "nonmonotone"
    if up:
        return "nondecreasing_within_floor"
    if down:
        return "nonincreasing_within_floor"
    return "constant_within_floor"


def _scan(evaluate, grid, atol, rtol, root_xtol, derivative, component):
    all_values = [evaluate(t) for t in grid]
    finite_values = [abs(value) for value in all_values if math.isfinite(value)]
    floor = atol + rtol * max(finite_values, default=0.0)
    crossings = []
    previous = None
    reliable_samples = nonfinite_samples = zero_samples = 0
    first_sign = last_sign = None
    for t, value in zip(grid[1:-1], all_values[1:-1]):
        sign = _sign(value, floor)
        if sign is None:
            nonfinite_samples += 1
            previous = None
            continue
        if sign == 0:
            zero_samples += 1
            continue
        reliable_samples += 1
        first_sign = sign if first_sign is None else first_sign
        last_sign = sign
        if previous is not None and sign != previous[2]:
            left, left_value, left_sign = previous
            root, localization, status = _localize(evaluate, left, t, left_value, value, floor, root_xtol)
            slope = _slope(evaluate, root, left, t, floor, sign > 0, derivative) if root is not None else None
            crossings.append({
                "bracket": [left, t], "bracket_values": [left_value, value],
                "orientation": [left_sign, sign], "localization": localization,
                "root": root, "status": status, "slope": slope,
            })
        previous = (t, value, sign)
    return {
        "component": component, "floor": floor, "first_sign": first_sign, "last_sign": last_sign,
        "reliable_samples": reliable_samples, "below_floor_samples": zero_samples,
        "nonfinite_samples": nonfinite_samples, "trend": _trend(all_values, floor),
        "endpoint_values": [_finite(all_values[0]), _finite(all_values[-1])],
        "sign_change_count": sum(crossing["status"] != "nonfinite_in_bracket" for crossing in crossings),
        "roots": [crossing["root"] for crossing in crossings if crossing["root"] is not None],
        "crossings": crossings,
    }


def _joint_samples(sample, field, grid, components):
    """Record near-zero vectors at sampled points and at each estimated root."""
    minima = []
    for t in grid[1:-1]:
        values = sample(t)[field]
        if all(math.isfinite(value) for value in values):
            minima.append((max(map(abs, values)), t))
    minimum = min(minima, default=None)
    near_roots = []
    for component in components:
        for root in component["roots"]:
            values = sample(root)[field]
            signs = [_sign(value, item["floor"]) for value, item in zip(values, components, strict=True)]
            near_roots.append({
                "time": root, "crossing_component": component["component"],
                "values": [_finite(value) for value in values], "all_below_floor": all(s == 0 for s in signs),
            })
    return {"minimum_sampled_inf_norm": minimum, "values_at_roots": near_roots}


def analyze_crossings(sample, stop, *, atol=1e-10, field_atol=None, rtol=1e-10,
                      samples=64, refine=1, extra_times=(), root_xtol=1e-12):
    """Scan open pre/post/full windows and return componentwise sign diagnostics.

    A trusted sign exceeds ``field_atol.get(field, atol) + rtol*max(abs(field))``
    componentwise within its window. Calibrate the absolute floors to ODE and
    subtraction error. Points within the floor have no trusted sign. Exact
    window endpoints never supply a bracket sign. The full window includes 1
    in its interior, so a forcing crossing there may appear only in that window.
    State difference, sensitivity and f-difference report the two open
    windows only. A finite opposite-sign bracket can span a plateau but it
    cannot localize an isolated root there. ``slope.transverse`` records
    whether the numerical slope check resolves a nonzero derivative with the
    expected sign. Touches and features narrower than the grid can evade
    detection. Recheck candidate witnesses with larger ``samples*refine``,
    dense solver breakpoints in ``extra_times``, and a fresh, tighter integration.

    Supply ``u`` and ``v`` to derive ``delta`` and the two trajectory rank gaps.
    The contrast ``forcing_gap`` is the first forcing component minus the
    second. Optional derivative fields have the corresponding ``_dot`` suffix.
    Additional named numerical fields are scanned unless they end in ``_dot``.
    """
    stop = float(stop)
    field_atol = {} if field_atol is None else field_atol
    if not math.isfinite(stop) or stop < 1.0 or samples < 2 or refine < 1:
        raise ValueError("Use a finite stop >= 1, at least two samples, and refine >= 1")
    tolerances = (atol, rtol, root_xtol, *field_atol.values())
    if any(not math.isfinite(tol) or tol < 0.0 for tol in tolerances):
        raise ValueError("Crossing tolerances must be finite and nonnegative")
    path = lru_cache(maxsize=None)(lambda t: _with_derived_fields(sample, t))
    windows = {"pre": (0.0, 1.0), "full": (0.0, stop)}
    if stop > 1.0:
        windows["post"] = (1.0, stop)
    extra_times = tuple(extra_times)
    grids = {name: _grid(a, b, samples * refine, extra_times) for name, (a, b) in windows.items() if name != "full"}
    grids["full"] = sorted(set().union(*grids.values()))
    initial = path(0.0)
    series, joint = {}, {}
    for field, vector in initial.items():
        if field in _AUXILIARY_FIELDS or field.endswith("_dot"):
            continue
        series[field] = {}
        for window, grid in grids.items():
            if window == "full" and field in ("delta", "sensitivity", "f_difference"):
                continue
            components = []
            for i in range(len(vector)):
                derivative_field = f"{field}_dot"
                derivative = (lambda t: path(t)[derivative_field][i]) if derivative_field in initial else None
                components.append(_scan(lambda t: path(t)[field][i], grid,
                                        field_atol.get(field, atol), rtol, root_xtol, derivative, i))
            series[field][window] = components
            if field in ("delta", "sensitivity"):
                joint.setdefault(field, {})[window] = _joint_samples(path, field, grid, components)
    endpoint_derivatives = {
        field: [[_finite(value) for value in path(t)[field]] for t in (0.0, 1.0)]
        for field in ("delta_dot", "sensitivity_dot") if field in initial
    }
    return {"windows": windows, "series": series, "joint": joint, "endpoint_derivatives": endpoint_derivatives}


def _quadrature_node(sample, t):
    fields = _with_derived_fields(sample, t)
    delta = fields["delta"]
    if "spread_difference" in fields:
        spread, = fields["spread_difference"]
    else:
        u0, u1 = fields["u"]
        v0, v1 = fields["v"]
        rank_u, rank_v = u0 - u1, v0 - v1
        spread = (delta[0] - delta[1]) * (rank_u + rank_v)
    values = (spread, *delta)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Nonfinite quadrature input at t={t}")
    return values


def _simpson(a, middle, b, width):
    return tuple((x + 4.0 * y + z) * width / 6.0 for x, y, z in zip(a, middle, b, strict=True))


def _quadrature_pass(node, grid, atol, rtol, max_depth):
    """Adaptive Simpson with a componentwise local error budget."""
    integrals, errors, masses = [], [], []
    all_converged = True
    stack = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        fa, fm, fb = node(a), node(a + (b - a) / 2.0), node(b)
        stack.append((a, b, fa, fm, fb, _simpson(fa, fm, fb, b - a), 0))
    while stack:
        a, b, fa, fm, fb, whole, depth = stack.pop()
        width = b - a
        center = a + width / 2.0
        fl, fr = node(a + width / 4.0), node(b - width / 4.0)
        left, right = _simpson(fa, fl, fm, width / 2.0), _simpson(fm, fr, fb, width / 2.0)
        split = tuple(l + r for l, r in zip(left, right, strict=True))
        corrections = tuple((new - old) / 15.0 for new, old in zip(split, whole, strict=True))
        budgets = tuple(atol * width + rtol * abs(value) for value in split)
        converged = all(abs(corr) <= budget for corr, budget in zip(corrections, budgets, strict=True))
        if not converged and depth < max_depth and a < center < b:
            stack.append((center, b, fm, fr, fb, right, depth + 1))
            stack.append((a, center, fa, fl, fm, left, depth + 1))
            continue
        all_converged &= converged
        integrals.append(tuple(x + corr for x, corr in zip(split, corrections, strict=True)))
        errors.append(tuple(map(abs, corrections)))
        masses.append(tuple((abs(x) + 4.0 * abs(l) + 2.0 * abs(y) + 4.0 * abs(r) + abs(z)) * width / 12.0
                            for x, l, y, r, z in zip(fa, fl, fm, fr, fb, strict=True)))

    return tuple(tuple(math.fsum(values) for values in zip(*items, strict=True))
                 for items in (integrals, errors, masses)), all_converged


def integrate_comparisons(sample, *, atol=1e-11, rtol=1e-8, panels=8, breakpoints=(), max_depth=15):
    """Integrate signed coordinate areas and v-minus-u squared spread on [0, 1].

    Provide ``u`` and ``v`` or ``delta`` and ``spread_difference``. Differences
    supplied explicitly can preserve precision lost in subtracting rounded
    states. Two adaptive Simpson passes use different meshes and budgets. Each
    error estimate is the greater of the refinement change and the fine pass's
    local error sum, plus a roundoff allowance. It estimates quadrature error
    for the supplied dense interpolants. Supply their knots in ``breakpoints``
    and tighten the ODE solve separately when a small signed area matters.
    """
    if (panels < 2 or max_depth < 0 or not math.isfinite(atol) or not math.isfinite(rtol)
            or atol <= 0.0 or rtol < 0.0):
        raise ValueError("Use at least two panels, nonnegative max_depth and rtol, and positive finite atol")
    node = lru_cache(maxsize=None)(lambda t: _quadrature_node(sample, t))
    knots = {t for t in breakpoints if 0.0 < t < 1.0}
    coarse_grid = sorted(knots | {i / panels for i in range(panels + 1)})
    fine_grid = sorted(knots | {i / (2 * panels + 1) for i in range(2 * panels + 2)})
    (coarse_value, _, _), coarse_ok = _quadrature_pass(node, coarse_grid, atol, rtol, max_depth)
    (fine_value, fine_error, fine_mass), fine_ok = _quadrature_pass(node, fine_grid, atol / 4, rtol / 4, max_depth)
    results = []
    for coarse, value, local_error, mass in zip(coarse_value, fine_value, fine_error, fine_mass, strict=True):
        error = max(local_error, abs(value - coarse)) + 32.0 * _EPS * mass
        converged = fine_ok and coarse_ok and error <= atol + rtol * abs(value)
        results.append({"value": value, "error": error, "converged": converged,
                        "sign": _sign(value, error) if converged else None})
    return {"spread_difference": results[0], "coordinate_areas": results[1:], "evaluations": node.cache_info().misses}


def _velocity_floor(fields, values, atol, rtol):
    velocities = [fields.get("logit_velocity_u", values), fields.get("logit_velocity_v", values), values]
    return [atol + rtol * max((abs(v) for v in row if math.isfinite(v)), default=0.0)
            for row in zip(*velocities, strict=True)]


def match_velocity_patterns(sample, times=(0.0, 1.0), *, match_atol=1e-9,
                            velocity_atol=1e-10, velocity_rtol=1e-10):
    """Classify logit velocity difference signs and changes at supplied scans.

    Pass ``delta`` or ``u`` and ``v`` for the state match check. Endpoints with
    absent or unreliable data retain their measurements but do not form a
    matched pattern. Supply component logit velocities when available so that
    the tolerance accounts for the cancellation scale of their subtraction.
    """
    tolerances = (match_atol, velocity_atol, velocity_rtol)
    if any(not math.isfinite(tol) or tol < 0.0 for tol in tolerances):
        raise ValueError("Matching tolerances must be finite and nonnegative")
    endpoints = []
    for t in map(float, times):
        fields = _with_derived_fields(sample, t)
        delta = fields.get("delta")
        residual = max(map(abs, delta)) if delta is not None and all(map(math.isfinite, delta)) else None
        values = fields["logit_velocity_delta"]
        floors = _velocity_floor(fields, values, velocity_atol, velocity_rtol)
        coordinate_order = _sign(values[0] - values[1], sum(floors))
        endpoints.append({"time": t, "match_inf_norm": residual,
                          "matched": None if residual is None else residual <= match_atol,
                          "delta": [_finite(value) for value in values], "floor": floors,
                          "coordinate_order": coordinate_order,
                          "signs": [_sign(value, floor) for value, floor in zip(values, floors, strict=True)]})
    comparisons = []
    for start, end in zip(endpoints[:-1], endpoints[1:], strict=True):
        comparable = start["matched"] and end["matched"] and None not in start["delta"] + end["delta"]
        changes = _difference(start["delta"], end["delta"]) if comparable else None
        change_signs = reversals = opposite = None
        if comparable:
            change_signs = [_sign(change, a + b) for change, a, b in zip(changes, start["floor"], end["floor"], strict=True)]
            changes = [_finite(change) for change in changes]
            reversals = [a * b == -1 for a, b in zip(start["signs"], end["signs"], strict=True)]
            if None not in change_signs:
                opposite = change_signs[0] * change_signs[1] == -1
        comparisons.append({"times": [start["time"], end["time"]],
                            "sign_pattern": [start["signs"], end["signs"]] if comparable else None,
                            "changes": changes, "change_signs": change_signs,
                            "sign_reversals": reversals, "opposite_change_signs": opposite})
    return {"endpoints": endpoints, "comparisons": comparisons}
