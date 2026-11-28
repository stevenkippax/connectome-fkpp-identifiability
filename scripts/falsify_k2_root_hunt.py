"""Local two-component zero searches using the direct-state K2 scout."""

from collections import Counter
import math
import random

import numpy as np
from scipy.optimize import least_squares

from falsify_k2_cases import AttackCase
from falsify_k2_search import ScoutFailure, score, velocity


_TARGETS = {
    "R3": ("du0", "du1", "R3"),
    "Y3": ("y0", "y1", "Y3_scaled"),
    "C3a": ("ja0", "ja1", "C3a_scaled"),
    "C3b": ("ib0", "ib1", "C3b_scaled"),
}
_CHARTS = (
    ("alpha1", AttackCase("rates-mixed-reversing", .08, .33, (4., -3.), (.22, .68), .35)),
    ("u0", AttackCase("states-mixed-reversing", .40, .90, (1.4, -.7), (.20, .65), .75)),
    ("alpha1", AttackCase("rates-mixed-aligned", .80, 1.70, (-1.5, .8), (.30, .65), .65)),
    ("u0", AttackCase("states-mixed-aligned", .25, .85, (.85, -1.25), (.68, .23), 1.15)),
    ("alpha1", AttackCase("rates-common-sign", .30, 1.10, (.72, 1.5), (.40, .58), 1.)),
    ("u0", AttackCase("states-common-sign", 1.10, 2.40, (-1.45, -.85), (.62, .23), .45)),
)
_BOUNDS = {"alpha1": (-5., 5.), "u0": (.15, .85)}
_MARGIN_FLOORS = {"initial_speed": .025, "homogeneity_gap": .12, "minimum_wall_distance": .02}


def _evaluate(case, target):
    finite = target not in ("C3b", "Y3")
    values = score(case, finite=finite).scores
    k0, k1, normalized = _TARGETS[target]
    vector = (values[k0], values[k1])
    margins = {
        "initial_speed": math.hypot(*velocity(np.asarray(case.u0), case.rho1, np.asarray(case.alpha1))),
        "homogeneity_gap": abs(case.u0[0] - case.u0[1]) + abs(case.alpha1[0] - case.alpha1[1]),
        "minimum_wall_distance": values["min_wall"],
    }
    metric = values[normalized]
    if not all(map(math.isfinite, (*vector, *margins.values(), metric))):
        raise ScoutFailure("nonfinite vector, margin or normalized defect")
    initial_rank = case.u0[0] - case.u0[1]
    match_rank = values["match_rank"]
    return {
        "case": case._asdict(), "vector": vector, "defect": math.hypot(*vector),
        "normalized_defect": metric, "margins": margins,
        "admissible": all(margins[key] >= floor for key, floor in _MARGIN_FLOORS.items()),
        "alpha2": (values["alpha20"], values["alpha21"]) if finite else None,
        "match_error": values["match_error"] if finite else None,
        "initial_rank": initial_rank, "match_rank": match_rank,
        "terminal_rank": values["terminal_rank"],
        "initial_mixed_rates": case.alpha1[0] * case.alpha1[1] < 0,
        "rank_reversal_by_match": initial_rank * match_rank < 0,
    }


def _attack(target, index, field, chart, start, max_nfev, root_atol):
    evaluations, failures = {}, Counter()
    best = None
    scale = 1.

    def inspect(vector):
        nonlocal best
        key = tuple(map(float, vector))
        if key not in evaluations:
            case = chart._replace(name=f"local-root-{target}-{index}-{chart.name}", **{field: key})
            try:
                record = _evaluate(case, target)
            except (ScoutFailure, np.linalg.LinAlgError, OverflowError, FloatingPointError) as exc:
                failures[str(exc)] += 1
                record = None
            evaluations[key] = record
            if record is not None and record["admissible"] and (best is None or record["defect"] < best["defect"]):
                best = record
        return evaluations[key]

    def residual(vector):
        record = inspect(vector)
        if record is None:
            return np.full(2 + len(_MARGIN_FLOORS), 16.)
        guard = [4. * max(0., 1.25 - record["margins"][key] / floor) ** 2
                 for key, floor in _MARGIN_FLOORS.items()]
        return np.array([record["vector"][0] / scale, record["vector"][1] / scale, *guard])

    initial = inspect(start)
    final = None
    optimizer = None
    if initial is not None:
        # A fixed per-start scale keeps the objective directed at the vector zero.
        scale = max(initial["defect"], 1e-4)
        solution = least_squares(residual, start, jac="3-point", bounds=_BOUNDS[field],
                                 max_nfev=max_nfev, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        final = inspect(solution.x)
        optimizer = {"success": bool(solution.success), "status": int(solution.status),
                     "message": solution.message, "nfev": int(solution.nfev), "cost": float(solution.cost)}

    accepted = sum(record is not None and record["admissible"] for record in evaluations.values())
    failed = sum(failures.values())
    return {
        "target": target, "start": index, "chart": chart.name, "varied": field,
        "bounds": _BOUNDS[field], "margin_floors": _MARGIN_FLOORS, "root_atol": root_atol,
        "evaluated": len(evaluations), "accepted": accepted, "failed": failed,
        "rejected_margins": len(evaluations) - accepted - failed, "failure_reasons": dict(failures),
        "initial": initial, "final": final, "best_admissible": best, "optimizer": optimizer,
        "candidate": best is not None and best["defect"] <= root_atol,
        "best": {} if best is None else {target: (best["defect"], best["case"])},
    }


def root_hunt(seed, starts=6, max_nfev=24, emit=None, *, targets=tuple(_TARGETS), root_atol=1e-8):
    """Run seeded least-squares attacks with fixed separated rates and scan widths.

    The residual's first two entries are the actual sought vector, scaled by
    one constant per start. Guard terms increase smoothly when a trajectory
    approaches exclusion floors. Candidate status requires both the raw defect
    threshold and the admissibility margins, independent of SciPy's status.
    Candidate vectors use scout accuracy and require a separate replay.
    """
    targets = tuple(targets)
    if starts < 0 or max_nfev < 1 or not math.isfinite(root_atol) or root_atol <= 0:
        raise ValueError("Use nonnegative starts, positive max_nfev and positive finite root_atol")
    if any(target not in _TARGETS for target in targets):
        raise ValueError(f"Targets must be drawn from {tuple(_TARGETS)}")
    rng = random.Random(seed)
    batches = []
    for index in range(starts):
        field, chart = _CHARTS[index % len(_CHARTS)]
        lower, upper = _BOUNDS[field]
        radius = .01 * (upper - lower)
        start = tuple(value + rng.uniform(-radius, radius) for value in getattr(chart, field))
        for target in targets:
            batch = _attack(target, index, field, chart, start, max_nfev, root_atol)
            batches.append(batch)
            if emit is not None:
                emit(batch)
    return batches
