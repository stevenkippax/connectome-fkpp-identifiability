"""Use the small-state linear approximation to select nonlinear pairing tests."""

from itertools import product

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize, root

from falsify_k2_cases import AttackCase


LAPLACIAN = np.array([[1., -1.], [-1., 1.]])
RATE_DIRECTIONS = (np.diag([1., 0.]), np.diag([0., 1.]))


def _model(rho, difference, ratio):
    # The common reaction shift cancels from the implicit derivative and Perron direction.
    mean = -(.15 + abs(difference) / 2)
    alpha = np.array([mean + difference / 2, mean - difference / 2])
    start = 2e-5 * np.array([max(ratio, 1.), max(1. / ratio, 1.)])
    return alpha, start, np.diag(alpha) - rho * LAPLACIAN


def _branch_derivative(matrix, start):
    def derivative(direction):
        return expm_frechet(matrix, direction, compute_expm=False) @ start

    rates = np.column_stack([derivative(direction) for direction in RATE_DIRECTIONS])
    return np.linalg.solve(rates, -derivative(-LAPLACIAN))


def _pairing_score(params):
    rho, difference, ratio = params
    _, start, matrix = _model(rho, difference, ratio)
    h = _branch_derivative(matrix, start)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    q = np.abs(eigenvectors[:, -1])
    p = np.outer(q, q)
    other = np.eye(2) - p
    separation = eigenvalues[-1] - eigenvalues[0]
    g = h - (LAPLACIAN @ q) / q
    first = np.dot(q * q, g)
    second = np.dot(q, g)

    # Strip the common Perron exponential while resolving the decaying mode.
    times = np.array([6., 9., 14., 22., 35., 55., 90., 150., 260., 450., 780.])
    decay = np.exp(-separation * times)
    match = np.exp(eigenvalues[-1]) * (p + np.exp(-separation) * other) @ start
    slow, fast = p @ match, other @ match
    perturbation = np.diag(h) - LAPLACIAN
    projection_derivative = (other @ perturbation @ p + p @ perturbation @ other) / separation
    states = slow + decay[:, None] * fast
    scaled_tangent = (first * times[:, None] * slow
                      + np.trace(other @ perturbation) * (times * decay)[:, None] * fast
                      + (1 - decay[:, None]) * (projection_derivative @ match))
    forces = h - (states @ LAPLACIAN) / states
    values = np.sum(scaled_tangent * forces, axis=1) * np.exp(eigenvalues[-1] * times)
    index = np.argmin(values)
    return float(values[index]), float(times[index]), float(first * second), first, second, h


def _finite_report(case, h):
    r, s, tau = case.rho1, case.rho2, case.tau
    a = np.array(case.alpha1)
    start = np.array(case.u0)
    model = np.diag(a) - r * LAPLACIAN
    match = expm(model) @ start

    def residual(b):
        return (expm(np.diag(b) - s * LAPLACIAN) @ start - match) / match

    sol = root(residual, a + (s - r) * h, tol=1e-10)
    if np.max(np.abs(residual(sol.x))) > 1e-9:
        raise RuntimeError(f"linear matching failed: {sol.message}")
    other = np.diag(sol.x) - s * LAPLACIAN
    u = expm(model * tau) @ match
    v = expm(other * tau) @ match
    y = expm_frechet(model * tau, (np.diag(h) - LAPLACIAN) * tau, compute_expm=False) @ match
    return {
        "alpha2": sol.x.tolist(),
        "I1": float(y @ (h - (LAPLACIAN @ u) / u)),
        "I2a": float((v - u) @ (sol.x - a - (s - r) * (LAPLACIAN @ v) / v)),
        "I2b": float((v - u) @ (sol.x - a - (s - r) * (LAPLACIAN @ u) / u)),
    }


def select_seeds():
    """Scan a small deterministic grid and locally refine its most negative point."""
    # Swapping nodes sends (difference, ratio) to (-difference, 1/ratio) and preserves the scores.
    grid = product(np.geomspace(.01, 5, 13), np.linspace(0, 5, 11), np.geomspace(.04, 25, 17))
    _, best_grid = min((_pairing_score(point)[0], point) for point in grid)
    opt = minimize(lambda point: _pairing_score(point)[0], best_grid, method="Nelder-Mead",
                   bounds=((.01, 5), (0, 5), (.04, 25)), options={"maxfev": 220})
    for label, point in (("refined", opt.x), ("grid", best_grid)):
        rho, difference, ratio = map(float, point)
        score, tau, asymptotic, first, second, h = _pairing_score(point)
        if score >= 0:
            continue
        alpha, start, _ = _model(rho, difference, ratio)
        case = AttackCase(f"linear-seed-{label}", rho, rho + min(.01, .5 * rho), tuple(alpha), tuple(start), tau)
        yield case, {"asymptotic_score": asymptotic, "perron_velocity_factor": float(first),
                     "forcing_projection": float(second), **_finite_report(case, h)}


if __name__ == "__main__":
    import json

    for case, linear in select_seeds():
        print(json.dumps({"case": case._asdict(), "linear": linear}))
