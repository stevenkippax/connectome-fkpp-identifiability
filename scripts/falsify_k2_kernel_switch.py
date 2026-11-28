"""Reproduce a negative two-interval determinant on switched K2 generators.

The states are prescribed independently on successive blocks. They do not
form a trajectory of a single Fisher–KPP equation.
"""

import argparse
from decimal import Decimal
import json

from mpmath import mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from falsify_k2_flow import f_and_jacobian, logit


RHO = "1"
EARLY = (("1", ("0.003", "0.00003")),)
LATE = (("0.525", ("0.00003", "0.003")), ("0.175", ("0.85", "0.03")))
EXAMPLES = {
    "basic": (RHO, EARLY, LATE),
    "ordered-reflection": (RHO, EARLY, (LATE[0], ("0.175", ("0.15", "0.97")))),
    "same-sector": ("2", EARLY, (("1.08", ("0.02", "0.019")), ("0.12", ("0.85", "0.03")))),
}


def _generator(rho, interval):
    duration, occupancy = interval
    generator = -float(rho)*f_and_jacobian(logit(tuple(map(float, occupancy))))[1]
    return generator, float(duration)


def _compose(rho, intervals):
    total_p, total_k = np.eye(2), np.zeros((2, 2))
    augmented = np.zeros((4, 4))
    augmented[:2, 2:] = np.eye(2)
    for block in intervals:
        augmented[:2, :2], duration = _generator(rho, block)
        value = expm(duration*augmented)
        p, k = value[:2, :2], value[:2, 2:]
        total_p, total_k = p@total_p, k+p@total_k
    return total_p, total_k


def _forced_ode(rho, early, late, tau):
    identity = np.eye(2)
    value = np.zeros((2, 2))
    # The late inhomogeneous system starts with -K_early.
    for intervals, forcing, initial_sign in ((early, 1., 1.), (late, 1./tau, -1.)):
        value = initial_sign*value
        for block in intervals:
            generator, duration = _generator(rho, block)
            flow = solve_ivp(
                lambda _, y: (generator@y.reshape(2, 2)+forcing*identity).ravel(),
                (0., duration), value.ravel(), method="DOP853", rtol=1e-13, atol=1e-15,
            )
            if not flow.success:
                raise RuntimeError(flow.message)
            value = flow.y[:, -1].reshape(2, 2)
    return value


def _precision_check(rho, early, late):
    """Use exact decimal states and an unaugmented matrix exponential."""
    with mp.workdps(70):
        rho = mp.mpf(rho)
        tau = sum(mp.mpf(duration) for duration, _ in late)
        row_sums = []

        def compose(intervals):
            total_p, total_k = mp.eye(2), mp.zeros(2)
            for duration, (x, y) in intervals:
                duration, x, y = map(mp.mpf, (duration, x, y))
                p, q, spread_squared = x*(1-x), y*(1-y), (x-y)**2
                generator = rho*mp.matrix([
                    [-(spread_squared+q)/p, q/p],
                    [p/q, -(spread_squared+p)/q],
                ])
                assert generator[0, 1] > 0 and generator[1, 0] > 0
                sums = [-rho*spread_squared/p, -rho*spread_squared/q]
                assert max(sums) < 0
                row_sums.append([mp.nstr(value, 35) for value in sums])
                p_block = mp.expm(duration*generator)
                k_block = generator**-1*(p_block-mp.eye(2))
                total_p, total_k = p_block*total_p, k_block+p_block*total_k
            return total_p, total_k

        _, k_early = compose(early)
        p_late, k_late = compose(late)
        matrix = k_late/tau-p_late*k_early
        return mp.nstr(mp.det(matrix), 55), row_sums


def _ordering(blocks):
    states = [tuple(map(Decimal, state)) for _, state in blocks]

    def signs(values):
        return [int(value > 0) - int(value < 0) for value in values]

    def reversals(sequence):
        nonzero = [sign for sign in sequence if sign]
        return sum(left != right for left, right in zip(nonzero, nonzero[1:]))

    diagonal = signs(x-y for x, y in states)
    anti_diagonal = signs(x+y-1 for x, y in states)
    increments = [signs(right[node]-left[node] for left, right in zip(states, states[1:])) for node in (0, 1)]
    diagonal_count, anti_count = reversals(diagonal), reversals(anti_diagonal)
    increment_count = sum(map(reversals, increments))
    return {
        "diagonal_signs": diagonal, "anti_diagonal_signs": anti_diagonal,
        "coordinate_increment_signs": increments, "diagonal_reversals": diagonal_count,
        "anti_diagonal_reversals": anti_count, "total_coordinate_increment_reversals": increment_count,
        "passes_order_restrictions": max(diagonal_count, anti_count, increment_count) <= 1,
    }


def replay(rho=RHO, early=EARLY, late=LATE):
    exact_tau = sum(Decimal(duration) for duration, _ in late).normalize()
    tau = float(exact_tau)
    _, k_early = _compose(rho, early)
    p_late, k_late = _compose(rho, late)
    matrix = k_late/tau-p_late@k_early
    direct = _forced_ode(rho, early, late, tau)
    determinant, row_sums = _precision_check(rho, early, late)
    singular = np.linalg.svd(matrix, compute_uv=False)
    return {
        "rho": rho, "early": early, "late": late, "tau": str(exact_tau),
        "ordering": _ordering((*early, *late)),
        "generator_row_sums": row_sums, "L": matrix.tolist(),
        "det_block_exponential": float(np.linalg.det(matrix)),
        "det_direct_dop853": float(np.linalg.det(direct)),
        "direct_matrix_gap_inf": float(np.max(np.abs(matrix-direct))),
        "det_at_70_dps": determinant, "singular_values": singular.tolist(),
        "condition_number": float(singular[0]/singular[1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", choices=tuple(EXAMPLES), default="basic")
    args = parser.parse_args()
    print(json.dumps(replay(*EXAMPLES[args.witness]), allow_nan=False, indent=2))
