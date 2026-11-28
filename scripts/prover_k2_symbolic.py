"""Explore the exact m=2-constrained scan-3 curve gamma(rho) = u_{rho, alpha(rho)}(t3)
as rho varies from 0 to 50 on K2, AND check C1 vs <y, H> near u*=(0.01, 0.02)!

Owned by Antigravity on branch track-a/k2-two-rho-prover.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root


def logit(u):
    return np.log(u / (1.0 - u))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fkpp_k2_rhs(t, u, rho, alpha):
    u0, u1 = u
    return [
        -rho * (u0 - u1) + alpha[0] * u0 * (1.0 - u0),
        -rho * (u1 - u0) + alpha[1] * u1 * (1.0 - u1),
    ]


def fkpp_k2_jac(u, rho, alpha):
    u0, u1 = u
    return np.array([
        [-rho + alpha[0] * (1.0 - 2.0 * u0), rho],
        [rho, -rho + alpha[1] * (1.0 - 2.0 * u1)],
    ])


def integrate_k2_sens(u0, rho, alpha, t_end):
    def rhs(t, st):
        u = st[0:2]
        Sa = st[2:6].reshape(2, 2)
        sr = st[6:8]
        J = fkpp_k2_jac(u, rho, alpha)
        du = np.array(fkpp_k2_rhs(t, u, rho, alpha))
        p = u * (1.0 - u)
        dSa = J @ Sa + np.diag(p)
        Lu = np.array([u[0] - u[1], u[1] - u[0]])
        dsr = J @ sr - Lu
        return np.concatenate([du, dSa.ravel(), dsr])

    y0 = np.concatenate([u0, np.zeros(4), np.zeros(2)])
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="BDF", rtol=1e-10, atol=1e-12)
    assert sol.success, sol.message
    st = sol.y[:, -1]
    return st[0:2], st[2:6].reshape(2, 2), st[6:8]


def solve_alpha_for_m2(u0, u1_target, rho, alpha_init):
    """Find unique alpha(rho) such that u_{rho, alpha}(1) = u1_target using Newton with exact Sa."""
    alpha = np.array(alpha_init, dtype=float)
    for it in range(30):
        u1, Sa, _ = integrate_k2_sens(u0, rho, alpha, 1.0)
        res = u1 - u1_target
        if np.linalg.norm(res) < 1e-12:
            return alpha, True
        step = np.linalg.solve(Sa, res)
        # damped Newton
        lam = 1.0
        while lam > 1e-4:
            a_try = alpha - lam * step
            try:
                u_try, _, _ = integrate_k2_sens(u0, rho, a_try, 1.0)
                if np.all((u_try > 1e-12) & (u_try < 1 - 1e-12)) and np.linalg.norm(u_try - u1_target) < np.linalg.norm(res):
                    alpha = a_try
                    break
            except Exception:
                pass
            lam *= 0.5
        else:
            alpha = alpha - 0.25 * step
    u1, _, _ = integrate_k2_sens(u0, rho, alpha, 1.0)
    return alpha, (np.linalg.norm(u1 - u1_target) < 1e-10)


def trace_gamma_curves():
    print("=== 1. Tracing gamma(rho) = u_{rho, alpha(rho)}(1 + tau) for rho in [0, 30] ===")
    cases = [
        ("growing_both",       np.array([0.2, 0.4]),  np.array([0.5, 0.7]),  1.0),
        ("crossing_rank",      np.array([0.2, 0.6]),  np.array([0.7, 0.5]),  1.0),
        ("mixed_sign_opp",     np.array([0.3, 0.7]),  np.array([0.6, 0.4]),  1.0),
        ("efflux_drop",        np.array([0.8, 0.2]),  np.array([0.6, 0.5]),  1.0),
        ("near_0_small",       np.array([0.02, 0.05]),np.array([0.04, 0.03]),1.0),
        ("skew_large_tau",     np.array([0.2, 0.6]),  np.array([0.7, 0.5]),  4.0),
        ("skew_small_tau",     np.array([0.2, 0.6]),  np.array([0.7, 0.5]),  0.2),
        ("same_u0_diff_u1",    np.array([0.4, 0.4]),  np.array([0.7, 0.5]),  1.0),
        ("diff_u0_same_u1",    np.array([0.2, 0.8]),  np.array([0.5, 0.5]),  1.0),
    ]
    rhos = np.concatenate([[0.0], np.geomspace(0.05, 25.0, 25)])
    for name, u0, u1_t, tau in cases:
        a = logit(u1_t) - logit(u0)  # exact at rho = 0
        pts = []
        alphas = []
        ok_all = True
        for rho in rhos:
            if rho == 0.0:
                a_sol = a.copy()
                ok = True
            else:
                a_sol, ok = solve_alpha_for_m2(u0, u1_t, rho, a)
            if not ok:
                ok_all = False
                break
            a = a_sol
            u3, _, _ = integrate_k2_sens(u0, rho, a, 1.0 + tau)
            pts.append(u3)
            alphas.append(a.copy())
        pts = np.array(pts)
        alphas = np.array(alphas)
        diffs = np.diff(pts, axis=0)
        # Check monotonicity of u3_0, u3_1, u3_0 - u3_1, u3_0 + u3_1, z3_0 - z3_1, |u3_0 - u3_1|
        zpts = logit(pts)
        def mono_tag(arr):
            d = np.diff(arr)
            if np.all(d > -1e-12): return "INC"
            if np.all(d < 1e-12):  return "DEC"
            # count sign changes
            s = np.sign(d[np.abs(d) > 1e-11])
            sc = int(np.sum(s[:-1] * s[1:] < 0)) if len(s) > 1 else 0
            return f"NON({sc})"
        # Also check total turning angle of tangent vector gamma'(rho)!!
        ang = np.unwrap(np.arctan2(diffs[:, 1], diffs[:, 0]))
        total_turn_deg = np.degrees(ang[-1] - ang[0])
        max_turn_span = np.degrees(np.max(ang) - np.min(ang))
        # Check if curve stays in a half-plane relative to gamma'(0)
        v0 = diffs[0] / np.linalg.norm(diffs[0])
        proj_d = diffs @ v0
        print(f"{name:16s} (n={len(pts):2d}, ok={ok_all}): "
              f"u0={mono_tag(pts[:,0]):6s} u1={mono_tag(pts[:,1]):6s} "
              f"u0-u1={mono_tag(pts[:,0]-pts[:,1]):6s} u0+u1={mono_tag(pts[:,0]+pts[:,1]):6s} "
              f"z0-z1={mono_tag(zpts[:,0]-zpts[:,1]):6s} | "
              f"turn={total_turn_deg:+6.1f}deg (span={max_turn_span:5.1f}deg) "
              f"min(d.v0)={np.min(proj_d):.2e} "
              f"a_end=({alphas[-1,0]:+.1f},{alphas[-1,1]:+.1f}) "
              f"u3_end=({pts[-1,0]:.3f},{pts[-1,1]:.3f})")


def test_c1_near_small_equilibrium():
    """CRITICAL TEST: Check if C1 (<y(t3), alpha'-f(u(t3))> > 0) can FAIL near
    an interior equilibrium u* ~ (0.01, 0.02) where sym(P^{-1} M) is indefinite!"""
    print("\n=== 2. Testing C1 vs <y, H> near u* = (0.01, 0.02) ===")
    u_star = np.array([0.01, 0.02])
    rho = 1.0
    p_star = u_star * (1.0 - u_star)
    Lu_star = np.array([u_star[0] - u_star[1], u_star[1] - u_star[0]])
    f_star = Lu_star / p_star
    alpha = rho * f_star  # exact equilibrium!
    print(f"u* = {u_star}, alpha = {alpha}")

    # Perturb u0 slightly away from u* in various directions and integrate to large tau
    min_I1 = np.inf
    min_yH = np.inf
    worst_I1 = None
    for angle in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        for eps in [1e-4, 2e-3]:
            u0 = u_star + eps * np.array([np.cos(angle), np.sin(angle)])
            if np.any(u0 <= 1e-5) or np.any(u0 >= 1 - 1e-5):
                continue
            for tau in [0.5, 5.0, 25.0]:
                t_eval = np.array([0.0, 1.0, 1.0 + tau])
                def rhs(t, st):
                    u = st[0:2]
                    Sa = st[2:6].reshape(2, 2)
                    sr = st[6:8]
                    J = fkpp_k2_jac(u, rho, alpha)
                    du = np.array(fkpp_k2_rhs(t, u, rho, alpha))
                    p = u * (1.0 - u)
                    dSa = J @ Sa + np.diag(p)
                    Lu = np.array([u[0] - u[1], u[1] - u[0]])
                    dsr = J @ sr - Lu
                    return np.concatenate([du, dSa.ravel(), dsr])
                sol = solve_ivp(rhs, (0.0, 1.0 + tau), np.concatenate([u0, np.zeros(4), np.zeros(2)]),
                                t_eval=t_eval, method="BDF", rtol=1e-11, atol=1e-13)
                if not sol.success:
                    continue
                U = sol.y[0:2].T
                Sa = sol.y[2:6].T.reshape(-1, 2, 2)
                sr = sol.y[6:8].T
                ap = -np.linalg.solve(Sa[1], sr[1])
                y3 = Sa[2] @ ap + sr[2]
                u3 = U[2]
                p3 = u3 * (1.0 - u3)
                Lu3 = np.array([u3[0] - u3[1], u3[1] - u3[0]])
                g3 = ap - Lu3 / p3
                H3 = p3 * g3
                I1 = float(np.dot(y3, g3))
                yH = float(np.dot(y3, H3))
                if I1 < min_I1:
                    min_I1 = I1
                    worst_I1 = (angle, eps, tau, u0, y3, g3, I1, yH)
                if yH < min_yH:
                    min_yH = yH

    print(f"min I1 = <y3, g3> = {min_I1:.6e}")
    print(f"min yH = <y3, H3> = {min_yH:.6e}")
    if worst_I1 is not None:
        angle, eps, tau, u0, y3, g3, I1, yH = worst_I1
        print(f"worst I1 witness: angle={angle:.3f}, eps={eps}, tau={tau}, u0={u0}")
        print(f"  y3={y3}, g3={g3}, I1={I1:.6e}, yH={yH:.6e}")


if __name__ == "__main__":
    trace_gamma_curves()
    test_c1_near_small_equilibrium()
