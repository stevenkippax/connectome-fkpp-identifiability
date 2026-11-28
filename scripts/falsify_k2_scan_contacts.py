"""Replay two scan-2 contact tests for matched K2 fields in physical coordinates."""

from functools import lru_cache

from mpmath import mp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_flow import logit, shoot_alpha, sigmoid, solve_flow
from falsify_k2_lag_sign import evaluate as finite_return
from falsify_k2_level_precision import taylor_flow
from falsify_k2_pocket_clock_zero import SECOND_POCKET
from falsify_k2_ratio_clock import _velocity
from falsify_k2_two_rho import emit
from falsify_k2_work_sensitivity import REPLAYS, _trajectory


def _diagonal_metrics(r, s, a, b):
    delta = [r/s*bi-ai for ai, bi in zip(a, b)]
    g = [bi-ai for ai, bi in zip(a, b)]
    return dict(delta=delta, delta_ratio=delta[0]/delta[1], g=g,
                forcing_sum=sum(g), W_A=delta[1]*a[0]-delta[0]*a[1])


def diagonal(q_text, settings):
    r, s, q = .05, .15, float(q_text)
    target = np.full(2, q)
    a = r*np.array([-.62, -.34])/(q*(1-q))
    backward = solve_ivp(lambda _, x: _velocity(x, r, a), (1., 0.), target, method=settings.method,
                         rtol=settings.rtol, atol=settings.atol)
    if not backward.success:
        raise ArithmeticError(backward.message)
    start = backward.y[:, -1]
    z0 = logit(start)
    b = shoot_alpha(s, z0, logit(target), a, settings).alpha
    ends = [sigmoid(solve_flow(rho, alpha, z0, 1., settings).z) for rho, alpha in ((r, a), (s, b))]
    errors = [float(max(abs(end-target))) for end in ends]
    speeds = [float(np.linalg.norm(_velocity(start, rho, alpha))) for rho, alpha in ((r, a), (s, b))]
    if (max(errors) > 2e-13 or min(speeds) < 1e-8 or min(*start, *(1-start)) < 1e-5 or
            any(abs(start[0]-start[1])+abs(alpha[0]-alpha[1]) < 1e-8 for alpha in (a, b))):
        raise ArithmeticError("unresolved diagonal scan or excluded input")
    return dict(test="diagonal", q=q_text, method=settings.method, rtol=settings.rtol, atol=settings.atol,
                rho1=r, rho2=s, alpha1=a, alpha2=b, u0=start, start_speeds=speeds,
                physical_scan2_errors=errors, **_diagonal_metrics(r, s, a, b))


def diagonal_taylor(q_text, digits):
    with mp.workdps(digits+12):
        r, s, q = map(mp.mpf, (".05", ".15", q_text))
        target = (q, q)
        a = tuple(r*mp.mpf(d)/(q*(1-q)) for d in ("-.62", "-.34"))
        start = taylor_flow(target, -r, tuple(-ai for ai in a), 1)

        @lru_cache(maxsize=40)
        def residual(b0, b1):
            return tuple(x-q for x in taylor_flow(start, s, (b0, b1), 1))

        goal = mp.power(10, -digits)
        b = tuple(mp.findroot(residual, a, tol=goal**2, maxsteps=15))
        errors = [max(abs(x-q) for x in taylor_flow(start, r, a, 1)), max(map(abs, residual(*b)))]
        if max(errors) > goal:
            raise ArithmeticError("unresolved Taylor diagonal shot")
        def decimal(value):
            if isinstance(value, (tuple, list)):
                return [decimal(x) for x in value]
            return mp.nstr(value, digits)
        values = dict(rho1=r, rho2=s, alpha1=a, alpha2=b, u0=start,
                      physical_scan2_errors=errors, **_diagonal_metrics(r, s, a, b))
        return dict(test="diagonal", q=q_text, method="physical Taylor", digits=digits,
                    **{key: decimal(v) for key, v in values.items()})


def _det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def coincident_rate_limit(settings):
    """Locate the finite-time first-order phase zero after removing the common scan."""
    case = SECOND_POCKET
    bracket = (.70, .75)
    measure, info = _trajectory(case, bracket[1], settings, unreset=True)
    def phase(t):
        row = measure(t)
        return _det(row["F"], row["y"])
    signs = [phase(t) for t in bracket]
    tau = brentq(phase, *bracket, xtol=1e-14)
    row = measure(tau)
    force, y = row["F"], row["y"]
    z = solve_flow(case.rho1, case.alpha1, logit(case.u0), 1+tau, settings).z
    jac = np.diag(np.array(case.alpha1)*(1-2*sigmoid(z)))-case.rho1*np.array([[1., -1.], [-1., 1.]])
    derivative = _det(jac@force, y)+_det(force, jac@y+row["K"])
    lag_coefficient = -np.dot(force, y)/np.dot(force, force)
    return dict(test="coincident-rate limit", tau=tau, phase_bracket=bracket, endpoint_signs=signs,
                phase_at_root=phase(tau), phase_derivative=derivative, physical_F=force, physical_y=y,
                lag_per_diffusion_gap=lag_coefficient, **info)


def main():
    for q in (".15", ".72"):
        for settings in REPLAYS:
            emit(diagonal(q, settings))
        for digits in (32, 48):
            emit(diagonal_taylor(q, digits))
    for settings in REPLAYS:
        emit(coincident_rate_limit(settings))
        for factor in (.1, .02, .01):
            r, s0 = SECOND_POCKET.rho1, SECOND_POCKET.rho2
            case = SECOND_POCKET._replace(rho2=r+factor*(s0-r), tau=3.)
            row = finite_return(case, settings, 110, require_w_reversal=True)
            emit(dict(test="finite gap", factor=factor, **row))


if __name__ == "__main__":
    main()
