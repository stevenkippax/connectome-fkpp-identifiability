"""Logit-space integration and matching for the two-node Fisher–KPP scan."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, expm1, log, log1p
from numbers import Integral
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import expit


class NumericalError(RuntimeError):
    """An integration or matching attempt did not meet its numerical criteria."""


@dataclass(frozen=True)
class SolverSettings:
    rtol: float = 1e-12
    atol: float = 1e-14
    method: str = "auto"
    max_step: float = np.inf
    max_rhs_evaluations: int = 100_000
    first_step: float | None = None


DEFAULT_SETTINGS = SolverSettings()


def logit(u):
    u = np.asarray(u, dtype=float)
    if not np.all((0 < u) & (u < 1)):
        raise ValueError("initial occupancies must lie strictly between zero and one")
    return np.log(u) - np.log1p(-u)


def sigmoid(z):
    return expit(z)


def sigmoid_prime(z):
    tail = np.exp(-np.abs(z))
    return tail / (1 + tail) ** 2


def _softplus(x):
    return max(0.0, x) + log1p(exp(-abs(x)))


def _sigmoid_shift(z, shift):
    """Evaluate sigmoid(z + shift) - sigmoid(z) with the supplied shift."""
    if shift >= 0:
        return exp(-_softplus(-z - shift) - _softplus(z)) * -expm1(-shift)
    return exp(-_softplus(-z) - _softplus(z + shift)) * expm1(shift)


def sigmoid_difference(z_other, z_base):
    """Subtract occupancies without rounding the two sigmoids separately."""
    z_other, z_base = np.broadcast_arrays(z_other, z_base)
    shift = z_other - z_base
    high = np.maximum(z_other, z_base)
    low = np.minimum(z_other, z_base)
    scale = np.exp(-np.logaddexp(0, -high) - np.logaddexp(0, low))
    return np.sign(shift) * -np.expm1(-np.abs(shift)) * scale


def _from_phase(x):
    return np.stack((x[0], x[0] + x[1]))


def _to_phase(z):
    return np.array((z[0], z[1] - z[0]))


def _row_sum(log_p, quotient):
    if log_p < -700 and quotient != 0:
        return exp(log_p + 2 * log(abs(quotient)))
    return exp(log_p) * quotient * quotient


def _phase_terms(x, jacobian=False, *, ordinary_jacobian=False):
    """Evaluate f and optionally its Jacobian at (z0, z1 - z0)."""
    z0, gap = x
    z1 = z0 + gap
    log_u0, log_u1 = -_softplus(-z0), -_softplus(-z1)
    log_q0, log_q1 = -_softplus(z0), -_softplus(z1)
    change = -expm1(-abs(gap))
    if gap >= 0:
        f0 = -change * (exp(gap + log_q1) + exp(log_u1))
        f1 = change * (exp(gap + log_u0) + exp(log_q0))
    else:
        f0 = change * (exp(-gap + log_u1) + exp(log_q1))
        f1 = -change * (exp(-gap + log_q0) + exp(log_u0))
    values = np.array([f0, f1])
    if not jacobian:
        return values, None

    # The diagonal plus off-diagonal of row i is p_i * f_i**2. Using
    # that identity preserves the derivative along (1, 1) in the tails.
    sum0 = _row_sum(log_u0 + log_q0, f0)
    sum1 = _row_sum(log_u1 + log_q1, f1)
    if z0 >= 0 and z1 >= 0:
        log_ratio = -gap + 2 * (log_u1 - log_u0)
    elif z0 <= 0 and z1 <= 0:
        log_ratio = gap + 2 * (log_q1 - log_q0)
    else:
        log_ratio = (log_u1 + log_q1) - (log_u0 + log_q0)
    ratio = exp(log_ratio)
    reciprocal = exp(-log_ratio)
    if ordinary_jacobian:
        derivative = np.array([[sum0 + ratio, -ratio], [-reciprocal, sum1 + reciprocal]])
    else:
        derivative = np.array([[sum0, -ratio], [sum1 - sum0, sum1 + reciprocal + ratio]])
    return values, derivative


def f_and_jacobian(z):
    """Return f and its analytic derivative with respect to ordinary logits."""
    return _phase_terms(_to_phase(np.asarray(z, dtype=float)), jacobian=True, ordinary_jacobian=True)


def f(z):
    return _phase_terms(_to_phase(np.asarray(z, dtype=float)))[0]


def initial_velocity(rho, alpha, z):
    return sigmoid_prime(z) * (np.asarray(alpha) - rho * f(z))


def _softplus_shift(x, shift):
    """Evaluate softplus(x + shift) - softplus(x) from a resolved shift."""
    if abs(shift) < 0.5:
        return log1p(exp(-_softplus(-x)) * expm1(shift))
    if shift < 0:
        return -_softplus_shift(x + shift, -shift)
    return _softplus(-_softplus(-x) + shift + log(-expm1(-shift)))


def _exp_shift(exponent, shift):
    if shift >= 0:
        return exp(exponent + shift) * -expm1(-shift)
    return exp(exponent) * expm1(shift)


def _f_change(x, displacement):
    """Evaluate f at phase x + displacement minus f at x."""
    z0, gap = x
    shift0, gap_shift = displacement
    z1 = z0 + gap
    shift1 = shift0 + gap_shift
    changes = []
    for zj, gap_ij, shift_i, shift_j, shift_gap_ij in (
        (z1, -gap, shift0, shift1, -gap_shift),
        (z0, gap, shift1, shift0, gap_shift),
    ):
        # f_i = 1 - 2u_j + exp(gap_ij) u_j - exp(-gap_ij) (1-u_j).
        # Use the smaller softplus difference when deriving each exponent shift.
        if zj >= 0:
            sp_shift = _softplus_shift(-zj, -shift_j)
            positive_shift = shift_gap_ij - sp_shift
            negative_shift = -shift_i - sp_shift
        else:
            sp_shift = _softplus_shift(zj, shift_j)
            positive_shift = shift_i - sp_shift
            negative_shift = -shift_gap_ij - sp_shift
        positive = _exp_shift(gap_ij - _softplus(-zj), positive_shift)
        negative = _exp_shift(-gap_ij - _softplus(zj), negative_shift)
        changes.append(positive - negative - 2 * _sigmoid_shift(zj, shift_j))
    return np.array(changes)


def _method(settings, duration, rho, alpha):
    if settings.method in ("DOP853", "Radau"):
        return settings.method
    if settings.method != "auto":
        raise ValueError("method must be auto, DOP853 or Radau")
    # Both diffusion and reaction can leave a fast mode after the transient.
    return "Radau" if duration * max(2 * rho, np.max(np.abs(alpha))) >= 3000 else "DOP853"


def _integrate(rhs, y0, duration, rho, alpha, settings, dense_output, jacobian=None):
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("duration must be positive and finite")
    if rho < 0 or not np.isfinite(rho):
        raise ValueError("rho must be nonnegative and finite")
    if not isinstance(settings.max_rhs_evaluations, Integral) or settings.max_rhs_evaluations <= 0:
        raise ValueError("max_rhs_evaluations must be a positive integer")
    method = _method(settings, duration, rho, alpha)
    alternatives = {"DOP853": "Radau", "Radau": "DOP853"}
    attempts = (method, alternatives[method]) if settings.method == "auto" else (method,)
    failures = []
    for method in attempts:
        options = {"jac": jacobian} if method == "Radau" and jacobian is not None else {}
        evaluations = 0

        def bounded_rhs(t, state):
            nonlocal evaluations
            if evaluations >= settings.max_rhs_evaluations:
                raise NumericalError(
                    f"{settings.max_rhs_evaluations:,} RHS evaluations exhausted "
                    f"while evaluating elapsed time {t:.8g} of {duration:.8g}"
                )
            evaluations += 1
            return rhs(t, state)

        try:
            result = solve_ivp(
                bounded_rhs,
                (0.0, duration),
                y0,
                method=method,
                rtol=settings.rtol,
                atol=settings.atol,
                dense_output=dense_output,
                max_step=settings.max_step,
                first_step=None if settings.first_step is None else min(duration,settings.first_step),
                **options,
            )
        except (ArithmeticError, NumericalError, ValueError) as error:
            failures.append(f"{method}: {error}")
            continue
        if result.success and np.all(np.isfinite(result.y[:, -1])):
            return result.y[:, -1], result.sol, method, evaluations
        failures.append(f"{method}: {result.message}")
    raise NumericalError("; ".join(failures))


def _at(dense, t):
    if dense is None:
        raise ValueError("call the solver with dense_output=True before evaluating interior times")
    return dense(t)


def _decode_sensitivity(state, columns):
    return _from_phase(state[2:].reshape((2, columns, *state.shape[1:])))


def _restart_origin(phase, rho, alpha):
    initial_f = _phase_terms(phase)[0]
    velocity = alpha - rho * initial_f
    # A large quotient near rest can inject enough subtraction noise to
    # dominate the small forcing, especially in the variational equation.
    large_quotient = np.max(np.abs(initial_f)) >= 100
    near_rest = np.max(np.abs(velocity)) <= 0.1 * np.max(np.abs(alpha))
    return (phase if large_quotient and near_rest else None), initial_f, _to_phase(velocity)


def _restore_origin(state, dense, origin):
    if origin is None:
        return state, dense

    def restore(values):
        values = values.copy()
        values[:2] += origin.reshape((2,) + (1,) * (values.ndim - 1))
        return values

    def restored_dense(t):
        return restore(dense(t))

    return restore(state), restored_dense if dense is not None else None


@dataclass(frozen=True)
class FlowResult:
    z: np.ndarray
    sensitivity: np.ndarray | None
    f: np.ndarray
    method: str
    nfev: int
    _dense: Callable | None = field(repr=False)

    def at(self, t):
        """Ordinary logits at times measured from the start of this integration."""
        return _from_phase(_at(self._dense, t))

    def sensitivity_at(self, t):
        if self.sensitivity is None:
            raise ValueError("this flow has no integrated sensitivities")
        return _decode_sensitivity(_at(self._dense, t), self.sensitivity.shape[1])

    def f_at(self, t):
        """Diffusion quotient at elapsed times, with the integrated gap retained."""
        x = _at(self._dense, t)[:2]
        if x.ndim == 1:
            return _phase_terms(x)[0]
        return np.array([_phase_terms(phase)[0] for phase in x.T]).T


def _flow(rho, alpha, z0, duration, settings, dense_output, columns, alpha_prime=None):
    alpha = _vector(alpha, "alpha")
    x0 = _to_phase(_vector(z0, "z0"))
    alpha_phase = _to_phase(alpha)
    origin = None
    if alpha_prime is not None:
        origin, initial_f, initial_velocity_phase = _restart_origin(x0, rho, alpha)
        initial_forcing = _to_phase(alpha_prime - initial_f)
    centered = origin is not None
    initial = np.concatenate((np.zeros(2) if centered else x0, np.zeros(2 * columns)))
    phase_alpha_jacobian = np.array([[1.0, 0.0], [-1.0, 1.0]])

    def rhs(_t, state):
        phase = state[:2] + origin if centered else state[:2]
        f_value, df = _phase_terms(phase, jacobian=bool(columns))
        if centered and max(abs(state[0]), abs(state[1])) <= 0.25:
            # Both formulas describe the same ODE. Using the displacement
            # formula near the anchor retains residuals far below |f(x0)|.
            change = _to_phase(_f_change(origin, state[:2]))
            velocity = initial_velocity_phase - rho * change
            forcing = initial_forcing - change
        else:
            phase_f = _to_phase(f_value)
            velocity = alpha_phase - rho * phase_f
            forcing = -phase_f if alpha_prime is None else _to_phase(alpha_prime - f_value)
        if not columns:
            return velocity
        sensitivity = state[2:].reshape(2, columns)
        derivative = -rho * (df @ sensitivity)
        derivative[:, 0] += forcing
        if alpha_prime is None:
            derivative[:, 1:] += phase_alpha_jacobian
        return np.concatenate((velocity, derivative.ravel()))

    def jacobian(_t, state):
        return -rho * _phase_terms(state[:2], jacobian=True)[1]

    state, dense, method, nfev = _integrate(
        rhs, initial, duration, rho, alpha, settings, dense_output, jacobian if not columns else None
    )
    state, dense = _restore_origin(state, dense, origin)

    sensitivity = _decode_sensitivity(state, columns) if columns else None
    return FlowResult(_from_phase(state), sensitivity, _phase_terms(state[:2])[0], method, nfev, dense)


def _vector(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must have two finite components")
    return value


def solve_flow(rho, alpha, z0, duration, settings=DEFAULT_SETTINGS, *, sensitivities=False, dense_output=False):
    """Integrate z and optionally dz/d(rho, alpha0, alpha1), with z0 fixed."""
    return _flow(rho, alpha, z0, duration, settings, dense_output, 3 if sensitivities else 0)


def branch_derivative(flow):
    """Differentiate the two-scan matching condition at the supplied endpoint."""
    sensitivity = flow.sensitivity
    if sensitivity is None or sensitivity.shape != (2, 3):
        raise ValueError("branch differentiation requires the three parameter sensitivities")
    try:
        result = np.linalg.solve(sensitivity[:, 1:], -sensitivity[:, 0])
    except np.linalg.LinAlgError as error:
        raise NumericalError("singular shooting Jacobian") from error
    if not np.all(np.isfinite(result)):
        raise NumericalError("non-finite matching branch derivative")
    return result


def solve_constrained(rho, alpha, z_at_one, alpha_prime, duration, settings=DEFAULT_SETTINGS, *, dense_output=False):
    """Integrate a constrained logit sensitivity with w(1) = 0."""
    alpha_prime = _vector(alpha_prime, "alpha_prime")
    return _flow(rho, alpha, z_at_one, duration, settings, dense_output, 1, alpha_prime)


@dataclass(frozen=True)
class ShootingResult:
    alpha: np.ndarray
    flow: FlowResult
    residual: np.ndarray
    evaluations: int


def shoot_alpha(
    rho, z0, target_z, alpha_guess, settings=DEFAULT_SETTINGS, *, alpha_bound=50.0, match_tol=None
):
    """Match the scan at t = 1 with a variational Jacobian and a bounded search."""
    target_z = _vector(target_z, "target_z")
    alpha_guess = _vector(alpha_guess, "alpha_guess")
    if not np.isfinite(alpha_bound) or alpha_bound <= 0:
        raise ValueError("alpha_bound must be positive and finite")
    rounding_floor = 8 * np.finfo(float).eps * max(1.0, np.linalg.norm(target_z, ord=np.inf))
    if match_tol is None:
        match_tol = max(rounding_floor, 4 * settings.atol, 2 * settings.rtol)
    if not np.isfinite(match_tol) or match_tol <= 0:
        raise ValueError("match_tol must be positive and finite")
    polish_tol = min(match_tol, max(rounding_floor, settings.atol / 4))

    last_alpha = None
    last_flow = None
    evaluations = 0

    def evaluate(alpha):
        nonlocal last_alpha, last_flow, evaluations
        if last_alpha is None or not np.array_equal(alpha, last_alpha):
            last_flow = solve_flow(rho, alpha, z0, 1.0, settings, sensitivities=True)
            last_alpha = alpha.copy()
            evaluations += 1
        return last_flow

    def residual(alpha):
        return evaluate(alpha).z - target_z

    def jacobian(alpha):
        return evaluate(alpha).sensitivity[:, 1:]

    guess = np.clip(alpha_guess, -alpha_bound, alpha_bound)
    guess_flow = evaluate(guess)
    mismatch = guess_flow.z - target_z
    mismatch_norm = np.linalg.norm(mismatch, ord=np.inf)
    for _ in range(5):
        if mismatch_norm <= polish_tol:
            break
        try:
            trial = guess - np.linalg.solve(guess_flow.sensitivity[:, 1:], mismatch)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(trial)) or np.any(np.abs(trial) > alpha_bound):
            break
        trial_flow = evaluate(trial)
        trial_mismatch = trial_flow.z - target_z
        trial_norm = np.linalg.norm(trial_mismatch, ord=np.inf)
        if trial_norm >= mismatch_norm:
            break
        guess, guess_flow = trial, trial_flow
        mismatch, mismatch_norm = trial_mismatch, trial_norm
    if mismatch_norm <= match_tol:
        return ShootingResult(guess, guess_flow, mismatch, evaluations)

    result = least_squares(
        residual,
        guess,
        jac=jacobian,
        bounds=(-alpha_bound, alpha_bound),
        x_scale="jac",
        ftol=None,
        xtol=max(8 * np.finfo(float).eps, settings.rtol / 8),
        gtol=None,
        max_nfev=40,
    )
    flow = evaluate(result.x)
    mismatch = flow.z - target_z
    mismatch_norm = np.linalg.norm(mismatch, ord=np.inf)
    if mismatch_norm > match_tol:
        detail = "no matching alpha found in bounds"
        if np.any(np.abs(result.x) >= alpha_bound * (1 - 1e-8)):
            detail += " (bounded search reached the boundary)"
        raise NumericalError(f"{detail}: max logit mismatch {mismatch_norm:.3g} exceeds {match_tol:.3g}")
    return ShootingResult(result.x, flow, mismatch, evaluations)


@dataclass(frozen=True)
class PairResult:
    z_base: np.ndarray
    z_other: np.ndarray
    logit_difference: np.ndarray
    utility_difference: np.ndarray
    f_base: np.ndarray
    f_other: np.ndarray
    f_difference: np.ndarray
    method: str
    nfev: int
    _dense: Callable | None = field(repr=False)

    @property
    def log_abs_utility_difference(self):
        """Log magnitude of each occupancy change, including subnormal changes."""
        return _log_abs_sigmoid_shift(self.z_base, self.logit_difference)

    def base_at(self, t):
        """Base logits at elapsed times since the common restart."""
        return _from_phase(_at(self._dense, t)[:2])

    def logit_difference_at(self, t):
        """Integrated logit difference at elapsed times since the common restart."""
        return _from_phase(_at(self._dense, t)[2:])

    def contrast_difference_at(self, t):
        """Return (zv0-zv1)-(zu0-zu1) directly from the integrated phase gap."""
        return -_at(self._dense, t)[3]

    def difference_at(self, t):
        """Occupancy difference at elapsed times since the common restart."""
        return _pair_difference(_at(self._dense, t))


def _pair_difference(state):
    z_base = _from_phase(state[:2])
    logit_difference = _from_phase(state[2:])
    high = z_base + np.maximum(logit_difference, 0.0)
    low = z_base + np.minimum(logit_difference, 0.0)
    scale = np.exp(-np.logaddexp(0, -high) - np.logaddexp(0, low))
    return np.sign(logit_difference) * -np.expm1(-np.abs(logit_difference)) * scale


def _log_abs_sigmoid_shift(z_base, logit_difference):
    high = z_base + np.maximum(logit_difference, 0.0)
    low = z_base + np.minimum(logit_difference, 0.0)
    with np.errstate(divide="ignore"):
        log_change = np.log(-np.expm1(-np.abs(logit_difference)))
    return log_change - np.logaddexp(0, -high) - np.logaddexp(0, low)


def solve_pair_tail(
    rho1, alpha1, rho2, alpha2, z_at_one, duration, settings=DEFAULT_SETTINGS, *, dense_output=False
):
    """Integrate the base and its finite logit difference from common scan 2."""
    alpha1 = _vector(alpha1, "alpha1")
    alpha2 = _vector(alpha2, "alpha2")
    if not 0 <= rho1 < rho2:
        raise ValueError("paired flow requires 0 <= rho1 < rho2")
    alpha_phase = _to_phase(alpha1)
    alpha_difference = alpha2 - alpha1
    alpha_difference_phase = _to_phase(alpha_difference)
    rho_difference = rho2 - rho1
    x0 = _to_phase(_vector(z_at_one, "z_at_one"))
    origin, initial_f, initial_velocity = _restart_origin(x0, rho1, alpha1)
    initial_forcing = _to_phase(alpha_difference - rho_difference * initial_f)
    centered = origin is not None
    initial = np.concatenate((np.zeros(2) if centered else x0, np.zeros(2)))

    def rhs(_t, state):
        phase = state[:2] + origin if centered else state[:2]
        phase_f_difference = _to_phase(_f_change(phase, state[2:]))
        if centered and max(abs(state[0]), abs(state[1])) <= 0.25:
            change = _to_phase(_f_change(origin, state[:2]))
            velocity = initial_velocity - rho1 * change
            forcing = initial_forcing - rho_difference * change
        else:
            phase_f = _to_phase(_phase_terms(phase)[0])
            velocity = alpha_phase - rho1 * phase_f
            forcing = alpha_difference_phase - rho_difference * phase_f
        difference_velocity = forcing - rho2 * phase_f_difference
        return np.concatenate((velocity, difference_velocity))

    def jacobian(_t, state):
        phase = state[:2] + origin if centered else state[:2]
        _, jac1 = _phase_terms(phase, jacobian=True)
        _, jac2 = _phase_terms(phase + state[2:], jacobian=True)
        return np.block([[-rho1 * jac1, np.zeros((2, 2))], [rho1 * jac1 - rho2 * jac2, -rho2 * jac2]])

    state, dense, method, nfev = _integrate(
        rhs, initial, duration, rho2, np.maximum(np.abs(alpha1), np.abs(alpha2)), settings, dense_output, jacobian
    )
    state, dense = _restore_origin(state, dense, origin)
    phase = state[:2]
    displacement = state[2:]
    f_base = _phase_terms(phase)[0]
    f_difference = _f_change(phase, displacement)
    return PairResult(
        _from_phase(phase),
        _from_phase(phase + displacement),
        _from_phase(displacement),
        _pair_difference(state),
        f_base,
        f_base + f_difference,
        f_difference,
        method,
        nfev,
        dense,
    )
