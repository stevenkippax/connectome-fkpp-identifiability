"""Replay the weighted Track A pairing on the level-return witness."""

import json

import numpy as np
from mpmath import mp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_flow import SolverSettings, branch_derivative, logit, sigmoid, sigmoid_prime, solve_constrained, solve_flow
from falsify_k2_level_precision import taylor_flow


RHO, END = .0025, 7.
ALPHA, START = np.array([6., .32]), np.array([.05, .18])
LAPLACIAN = np.array([[1., -1.], [-1., 1.]])
SETTINGS = (SolverSettings(method="DOP853", rtol=1e-12, atol=1e-14),
            SolverSettings(method="Radau", rtol=1e-13, atol=1e-15))


def _physical_sample(rho, alpha, initial, end, settings):
    """Integrate the polynomial field and physical parameter derivatives from t=0."""
    def rhs(_time, state):
        u, sensitivities = state[:2], state[2:].reshape(2, 3)
        p = u * (1 - u)
        lap = LAPLACIAN @ u
        jac = np.diag(alpha * (1 - 2 * u)) - rho * LAPLACIAN
        parameter_rhs = np.column_stack((-lap, np.diag(p)))
        return np.r_[alpha * p - rho * lap, (jac @ sensitivities + parameter_rhs).ravel()]

    sol = solve_ivp(rhs, (0., end), np.r_[initial, np.zeros(6)], method=settings.method,
                    rtol=settings.rtol, atol=settings.atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    at_match = sol.sol(1.)[2:].reshape(2, 3)
    alpha_prime = np.linalg.solve(at_match[:, 1:], -at_match[:, 0])

    def sample(time):
        state = sol.sol(time)
        u = state[:2]
        y = state[2:].reshape(2, 3) @ np.r_[1., alpha_prime]
        H = u * (1 - u) * alpha_prime - LAPLACIAN @ u
        dy = (np.diag(alpha * (1 - 2 * u)) - rho * LAPLACIAN) @ y + H
        return u, y, H, dy

    return alpha_prime, sample


def _logit_replay(rho, alpha, initial, end, settings):
    incoming = solve_flow(rho, alpha, logit(initial), 1., settings, sensitivities=True)
    alpha_prime = branch_derivative(incoming)
    tail = solve_constrained(rho, alpha, incoming.z, alpha_prime, end - 1., settings)
    p = sigmoid_prime(tail.z)
    y = p * tail.sensitivity[:, 0]
    H = p * (alpha_prime - tail.f)
    return alpha_prime, sigmoid(tail.z), y, H


def _end_report(alpha_prime, u, y, H):
    return {"alpha_prime": alpha_prime.tolist(), "u_7": u.tolist(), "y_7": y.tolist(),
            "H_7": H.tolist(), "weighted_pairing": float(y @ H)}


def _crossings(sample, grid, field_index, component):
    roots = []
    for left, right in zip(grid, grid[1:]):
        f_left, f_right = (sample(at)[field_index][component] for at in (left, right))
        if f_left * f_right >= 0:
            continue
        time = brentq(lambda t: sample(t)[field_index][component], left, right, xtol=1e-14)
        u, y, H, dy = sample(time)
        roots.append({"bracket": [float(left), float(right)], "bracket_values": [float(f_left), float(f_right)],
                      "time": time, "direction": "- to +" if f_left < 0 else "+ to -",
                      "u": u.tolist(), "y": y.tolist(), "H": H.tolist(), "dy": dy.tolist()})
    return roots


def _oriented_report(rho, alpha, start, settings):
    # Reflection changes the sign of beta, and the node swap orders the resulting positive entries.
    alpha, initial = -alpha[::-1], 1 - start[::-1]
    alpha_prime, sample = _physical_sample(rho, alpha, initial, 15., settings)
    beta = rho * alpha_prime - alpha
    if not 0 < beta[0] < beta[1]:
        raise ArithmeticError("symmetry did not put the witness in the positive ordered beta case")
    grid = np.linspace(1., END, 601)
    H_grid = np.array([sample(time)[2] for time in grid])
    # The common scan is a prescribed y=0. Omit it from interior y crossing detection.
    return {"alpha": alpha.tolist(), "u0": initial.tolist(), "beta": beta.tolist(),
            "H_at_1": H_grid[0].tolist(), "H_at_7": H_grid[-1].tolist(),
            "H_grid_minima": np.min(H_grid, axis=0).tolist(),
            "H_crossings": [_crossings(sample, grid, 2, index) for index in (0, 1)],
            "y_crossings": [_crossings(sample, grid[1:], 1, index) for index in (0, 1)],
            "later_y0_crossings_to_15": _crossings(sample, np.linspace(END, 15., 801), 1, 0),
            **_end_report(alpha_prime, *sample(END)[:3])}


def _finite_differences(alpha_prime, *, dps=43):
    """Independently refit both rates and differentiate the unreset Taylor endpoints."""
    with mp.workdps(dps):
        rho = mp.mpf(".0025")
        alpha = tuple(map(mp.mpf, ("6", ".32")))
        initial = tuple(map(mp.mpf, (".05", ".18")))
        target = taylor_flow(initial, rho, alpha, 1)
        end = taylor_flow(initial, rho, alpha, 7)
        p = tuple(u * (1 - u) for u in end)
        lap = end[0] - end[1]
        result = []
        for step in map(mp.mpf, ("1e-4", "1e-5", "1e-6", "1e-7")):
            endpoints, fits, errors = [], [], []
            for shift in (-step, step):
                shifted_rho = rho + shift

                def mismatch(a, b):
                    other = taylor_flow(initial, shifted_rho, (a, b), 1)
                    return tuple(v - u for v, u in zip(other, target))

                guess = tuple(a + shift * float(h) for a, h in zip(alpha, alpha_prime))
                fit = tuple(mp.findroot(mismatch, guess))
                fits.append(fit)
                errors.append(max(map(abs, mismatch(*fit))))
                endpoints.append(taylor_flow(initial, shifted_rho, fit, 7))
            h = tuple((plus - minus) / (2 * step) for minus, plus in zip(*fits))
            y = tuple((plus - minus) / (2 * step) for minus, plus in zip(*endpoints))
            H = (p[0] * h[0] - lap, p[1] * h[1] + lap)
            result.append({"step": mp.nstr(step, 5), "alpha_prime": [mp.nstr(value, 24) for value in h],
                           "y_7": [mp.nstr(value, 24) for value in y],
                           "max_scan2_defect": mp.nstr(max(errors), 8),
                           "weighted_pairing": mp.nstr(mp.fdot(y, H), 24)})
        return result


def replay():
    replays = {}
    for settings in SETTINGS:
        alpha_prime, physical = _physical_sample(RHO, ALPHA, START, END, settings)
        physical_report = _end_report(alpha_prime, *physical(END)[:3])
        physical_report["unreset_y_at_1"] = physical(1.)[1].tolist()
        replays[settings.method] = {"rtol": settings.rtol, "atol": settings.atol,
            "physical_unreset": physical_report,
            "logit_constrained": _end_report(*_logit_replay(RHO, ALPHA, START, END, settings)),
            "positive_ordered_beta": _oriented_report(RHO, ALPHA, START, settings)}
    alpha_prime = replays["Radau"]["physical_unreset"]["alpha_prime"]
    return {"rho": RHO, "alpha": ALPHA.tolist(), "u0": START.tolist(), "tau": END-1.,
            "tolerance_replays": replays, "finite_differences": _finite_differences(alpha_prime)}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
