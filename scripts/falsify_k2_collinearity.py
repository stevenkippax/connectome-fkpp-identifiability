"""Test Track A's C7a collinearity barrier on the parallel-jump two-scan match."""

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import SolverSettings, f, logit, solve_flow
from falsify_k2_two_interval import shoot
from falsify_k2_two_rho import emit, extra_cases


def replay(settings):
    case = next(c for c in extra_cases() if c.name == "parallel-jump")
    first, fit, speed, heterogeneity = shoot(case, settings, False)
    alpha = np.asarray(case.alpha1)
    delta = (case.rho1 / case.rho2) * fit.alpha - alpha
    # All times in the reported bracket are elapsed since scan 2.
    bracket = (2.0, 4.0)
    full = solve_flow(
        case.rho1, alpha, logit(case.u0), 1 + bracket[-1], settings, dense_output=True
    )
    tail = solve_flow(case.rho1, alpha, first.z, bracket[-1], settings, dense_output=True)

    def measure(z):
        v = alpha - case.rho1 * f(z)
        return v[0] * delta[1] - v[1] * delta[0]

    def root_value(tau):
        return measure(full.at(1 + tau))

    margins = [root_value(s) for s in bracket]
    tau = brentq(root_value, *bracket, xtol=1e-14, rtol=1e-15)
    other = solve_flow(case.rho2, fit.alpha, logit(case.u0), 1 + tau, settings, dense_output=True)
    opposite = other.at(1 + tau)
    u = full.at(1 + tau)
    emit(
        dict(
            case=case._asdict(),
            alpha2=fit.alpha,
            kappa=case.rho1 / case.rho2,
            scaled_rate_difference=delta,
            rtol=settings.rtol,
            atol=settings.atol,
            method=settings.method,
            speed=speed,
            heterogeneity=heterogeneity,
            bracket=bracket,
            bracket_values=margins,
            tau=tau,
            independent_restarted_tau=brentq(lambda t: measure(tail.at(t)), *bracket),
            at_root=root_value(tau),
            scan2_max_logit_mismatch=np.max(abs(first.z - other.at(1.0))),
            base_scan2_logit_velocity=alpha - case.rho1 * f(first.z),
            base_root_logit_velocity=alpha - case.rho1 * f(u),
            unreset_scan3_logit_gap=opposite - u,
        )
    )


if __name__ == "__main__":
    for solver in (SolverSettings(1e-12, 1e-14, "DOP853"), SolverSettings(1e-13, 1e-15, "Radau")):
        replay(solver)
