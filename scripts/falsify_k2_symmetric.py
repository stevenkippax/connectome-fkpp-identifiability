"""High-precision checks on the complementary K2 slice with zero reference rates."""

import json
import math

from mpmath import mp


def _centered_state(d0, rho, rate, t):
    k = mp.hypot(2 * rho, rate)
    equilibrium = rate / (2 * (k + 2 * rho))
    delta = d0 - equilibrium
    return equilibrium + delta * mp.exp(-k * t) / (1 - rate / k * delta * mp.expm1(-k * t))


def _rate_sensitivity(d0, rho):
    """Derivative of d(1) with respect to the scalar rate at rate zero."""
    decay = mp.exp(-2 * rho)
    return -mp.expm1(-2 * rho) / (2 * rho) * (mp.mpf(1) / 4 - d0**2 * decay)


def evaluate_complementary(rho1, rho2, x="0.3", tau="1", *, dps=100, digits=45):
    """Match scan 2 and return the residual and jump magnitudes as decimal strings.

    Supply decimal strings for input parameters to preserve their stated values.
    The centered state d = x - 1/2 retains exponentially small scan displacements.
    """
    with mp.workdps(dps):
        rho1, rho2, x, tau = (mp.mpf(value) for value in (rho1, rho2, x, tau))
        half = mp.mpf(1) / 2
        if not (0 < rho1 < rho2 and 0 < x < 1 and x != half and tau > 0):
            raise ValueError("require 0 < rho1 < rho2, 0 < x < 1 with x != 1/2, and tau > 0")
        d0 = x - half
        d1 = d0 * mp.exp(-2 * rho1)
        gap = rho2 - rho1

        # Solve for a2/d1 so the matching defect is relative to the small scan signal.
        initial_guess = -mp.expm1(-2 * gap) / _rate_sensitivity(d0, rho2)

        def relative_mismatch(rate_scale):
            return _centered_state(d0, rho2, rate_scale * d1, 1) / d1 - 1

        rate_scale = mp.findroot(relative_mismatch, (initial_guess / 2, initial_guess * 2))
        rate2 = rate_scale * d1
        final_time = 1 + tau
        u_final = d0 * mp.exp(-2 * rho1 * final_time)
        residual = _centered_state(d0, rho2, rate2, final_time) - u_final

        # At the common scan, the scalar velocity difference is a2*p - 2*gap*d1.
        # The constrained derivative at rho1 is a'(rho1)*p - 2*d1.
        scan_p = half**2 - d1**2
        rate_sensitivity = _rate_sensitivity(d0, rho1)
        rate_derivative = 2 * d1 / rate_sensitivity
        velocity_jump = d1 * (rate_scale * scan_p - 2 * gap)
        velocity_derivative = 2 * d1 * (scan_p / rate_sensitivity - 1)

        sqrt2 = mp.sqrt(2)
        speed0 = sqrt2 * abs(2 * rho1 * d0)
        normalization = max(speed0, mp.mpf("1e-6")) * min(1, tau) * gap
        result = {
            "rho1": rho1,
            "rho2": rho2,
            "tau": tau,
            "u0": (x, 1 - x),
            "alpha1": (0, 0),
            "alpha2": (rate2, -rate2),
            "alpha_prime_rho1": (rate_derivative, -rate_derivative),
            "scan2_relative_defect": abs(relative_mismatch(rate_scale)),
            "scan3_signed_first_coordinate_residual": residual,
            "c0_R3": sqrt2 * abs(residual) / normalization,
            "c3a_velocity_jump_norm": sqrt2 * abs(velocity_jump),
            "c3b_velocity_derivative_norm": sqrt2 * abs(velocity_derivative),
        }
        return {
            key: [mp.nstr(entry, digits, min_fixed=-5) for entry in value]
            if isinstance(value, tuple) else mp.nstr(value, digits, min_fixed=-5)
            for key, value in result.items()
        }


def complementary_max_pairings(times, dps):
    """C6a on the stiff 40/39 scalar flow, differentiating the closed Riccati solution."""
    with mp.workdps(dps):
        rho, rate, d0 = map(mp.mpf, ("40", "39", "-0.38"))
        def partials(t):
            dr=mp.diff(lambda r: _centered_state(d0,r,rate,t),rho)
            da=mp.diff(lambda a: _centered_state(d0,rho,a,t),rate)
            return dr, da
        dr, da = partials(1)
        h = -dr/da
        rows = []
        for tau in times:
            t=1+mp.mpf(str(tau))
            d=_centered_state(d0,rho,rate,t)
            dr,da=partials(t)
            y=dr+h*da
            forcing=h*(mp.mpf(".25")-d*d)-2*d
            rows.append(dict(tau=float(tau),y=mp.nstr(y,28),forcing=mp.nstr(forcing,28),
                             max_product=mp.nstr(y*forcing,28)))
        return dict(dps=dps,alpha_prime_offset=mp.nstr(h-rate/rho,28),samples=len(rows),
                    strictly_positive=sum(mp.mpf(row["max_product"])>0 for row in rows),rows=rows)

def representative_checks():
    """Repeat each check at two independent working precisions."""
    cases = (("resolved", "12", "12.001", (90, 140)), ("stiff", "999.999", "1000", (1800, 2000)))
    return {
        name: {dps: evaluate_complementary(rho1, rho2, dps=dps) for dps in precisions}
        for name, rho1, rho2, precisions in cases
    }


def _integrate_scaled_response(d0, rho, rate, times, *, method, rtol, atol):
    from scipy.integrate import solve_ivp

    d0, rho, rate = (float(value) for value in (d0, rho, rate))

    def rhs(t, state):
        q = state[0]
        d = d0 * math.exp(-2 * rho * t) + rate * q
        return [-2 * rho * q + .25 - d * d]

    solution = solve_ivp(rhs, (0, max(times)), [0], t_eval=times, method=method, rtol=rtol, atol=atol)
    if not solution.success:
        raise RuntimeError(f"{method} scaled response failed: {solution.message}")
    return tuple(mp.mpf(float(value)) for value in solution.y[0])


def evaluate_complementary_ode(rho1, rho2, x="0.3", tau="1", *, method, rtol, atol):
    """Shoot using the scalar response ODE and retain its exponential scale in mpmath."""
    with mp.workdps(80):
        rho1, rho2, x, tau = (mp.mpf(value) for value in (rho1, rho2, x, tau))
        half = mp.mpf(1) / 2
        if not (0 < rho1 < rho2 and 0 < x < 1 and x != half and tau > 0):
            raise ValueError("require 0 < rho1 < rho2, 0 < x < 1 with x != 1/2, and tau > 0")
        d0 = x - half
        exp1 = mp.exp(-2 * rho1)
        d1 = d0 * exp1
        gap = rho2 - rho1
        final_time = 1 + tau
        solver = {"method": method, "rtol": rtol, "atol": atol}

        target = -d0 * mp.expm1(-2 * gap)
        rate2 = mp.mpf(0)
        for iteration in range(1, 11):
            q_at_scan, q_at_end = _integrate_scaled_response(
                d0, rho2, rate2, (1, float(final_time)), **solver
            )
            updated_rate = exp1 * target / q_at_scan
            if abs(updated_rate - rate2) <= abs(updated_rate) * mp.mpf("1e-15"):
                rate2 = updated_rate
                break
            rate2 = updated_rate
        else:
            raise RuntimeError(f"{method} scaled rate iteration failed at rho={rho2}")

        # Stable form of d0*(exp(-2*rho2*T) - exp(-2*rho1*T)) + rate2*q(T).
        residual = d0 * mp.exp(-2 * rho1 * final_time) * mp.expm1(-2 * gap * final_time)
        residual += rate2 * q_at_end
        (q_reference,) = _integrate_scaled_response(d0, rho1, 0, (1,), **solver)
        scan_p = half**2 - d1**2
        rate_derivative = 2 * d1 / q_reference
        velocity_jump = rate2 * scan_p - 2 * gap * d1
        velocity_derivative = rate_derivative * scan_p - 2 * d1
        sqrt2 = mp.sqrt(2)
        normalization = max(sqrt2 * abs(2 * rho1 * d0), mp.mpf("1e-6")) * min(1, tau) * gap

        # q(t) is driven by 0 <= x(t)*(1-x(t)) <= 1/4, hence q <= 1/(8*rho2).
        # When a2 underflows in the double RHS, bound the resulting omission in d**2.
        underflow = float(rate2) == 0
        omitted_d = abs(rate2) / (8 * rho2) if underflow else mp.mpf(0)
        return {
            "method": method,
            "rtol": rtol,
            "atol": atol,
            "rate_iterations": iteration,
            "rate_underflow_in_double_rhs": underflow,
            "omitted_rhs_term_bound": mp.nstr(omitted_d * (2 * abs(d0) + omitted_d), 16),
            "alpha2": [mp.nstr(rate, 16, min_fixed=-5) for rate in (rate2, -rate2)],
            "scan3_signed_first_coordinate_residual": mp.nstr(residual, 16, min_fixed=-5),
            "c0_R3": mp.nstr(sqrt2 * abs(residual) / normalization, 16, min_fixed=-5),
            "c3a_velocity_jump_norm": mp.nstr(sqrt2 * abs(velocity_jump), 16, min_fixed=-5),
            "c3b_velocity_derivative_norm": mp.nstr(sqrt2 * abs(velocity_derivative), 16, min_fixed=-5),
        }


def representative_ode_checks():
    """Run both scalar ODE methods on each representative case."""
    cases = (("resolved", "12", "12.001"), ("stiff", "999.999", "1000"))
    methods = (("DOP853", 1e-12, 1e-14), ("Radau", 1e-13, 1e-15))
    return {
        name: {method: evaluate_complementary_ode(rho1, rho2, method=method, rtol=rtol, atol=atol)
               for method, rtol, atol in methods}
        for name, rho1, rho2 in cases
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ode", action="store_true", help="cross-check by integrating the scalar response ODE")
    args = parser.parse_args()
    print(json.dumps(representative_ode_checks() if args.ode else representative_checks(), indent=2))
