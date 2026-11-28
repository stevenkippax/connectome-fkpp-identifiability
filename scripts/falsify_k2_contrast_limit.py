"""Scout later geometric returns near equal node logits using the cubic contrast variation."""

import argparse

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import f, logit, sigmoid
from falsify_k2_two_rho import emit


def _weight(rate, t):
    return -np.expm1(-2*rate*t)/(2*rate)


def chart(r, s, q, drift, horizon):
    """h'=-2 rho h+B+rho[p(t)-1/3], with the second B fitted at scan 2."""
    rates = np.array([r, s])
    center = logit(q)
    def rhs(t, integral):
        x = sigmoid(center+drift*t)
        return x*(1-x)-1/3-2*rates*integral
    ivp = solve_ivp(rhs, (0., 1+horizon), np.zeros(2), dense_output=True,
                    method="DOP853", rtol=1e-12, atol=1e-14)
    if not ivp.success:
        raise ArithmeticError(ivp.message)
    base_b = r*(1/3-q*(1-q))
    slope = _weight(r, 1.)/_weight(s, 1.)
    first = ivp.sol(1.)
    intercept = (r*first[0]-s*first[1])/_weight(s, 1.)

    def coefficients(t):
        ir, is_ = ivp.sol(1+t)
        ws = _weight(s, 1+t)
        linear = slope*ws-_weight(r, 1+t)
        constant = base_b*linear+intercept*ws+s*is_-r*ir
        return constant, 2*linear

    def delta_sign(k):
        br = base_b+2*k
        return np.sign(r/s*(slope*br+intercept)-br)
    return coefficients, delta_sign


def finite_case(r, s, q, drift, k, d, horizon):
    z = logit(q)+np.array([.5*d, -.5*d])
    growth = drift+r*f(z)+k*d**3*np.array([1., -1.])
    return AttackCase("cubic-contrast", r, s, tuple(growth), tuple(sigmoid(z)), horizon)


def scout(r, s, q, drift, horizon, d):
    coefficients, delta_sign = chart(r, s, q, drift, horizon)
    ts = np.unique(np.r_[np.geomspace(.001, horizon, 105), np.linspace(.001, horizon, 120)])
    y0, yk = coefficients(ts)
    active = abs(yk) > 1e-8
    breakpoints = -y0[active]/yk[active]
    # Sample the intervals cut out by the values of k admitting a phase contact.
    knots = np.unique(np.quantile(breakpoints, np.linspace(0, 1, 18)))
    candidates = np.unique(np.r_[(knots[1:]+knots[:-1])/2, -.045, -.014, 0.])
    found = []
    for k in candidates:
        orientation = delta_sign(k)
        signed = orientation*(y0+k*yk)
        crossings = np.flatnonzero(signed[:-1]*signed[1:]<0)
        if len(crossings) < 2:
            continue
        def phase(t):
            a, b = coefficients(t)
            return orientation*(a+k*b)
        roots = [brentq(phase, ts[i], ts[i+1], xtol=1e-13) for i in crossings]
        ends = np.r_[0., roots]
        signs = [float(phase((left+right)/2)) for left, right in zip(ends[:-1], ends[1:])]
        wall = sigmoid(-abs(logit(q)+drift*(1+roots[-1])))
        score = min(abs(np.array(signs)))*d**3*wall*(1-wall)
        found.append(dict(case=finite_case(r,s,q,drift,k,d,horizon)._asdict(), r=r, s=s, q=q, drift=drift,
                          k=float(k), logit_gap=d, elapsed_roots=roots, signed_phase_midpoints=signs,
                          later_positive=any(x>0 for x in signs[1:]), estimated_physical_margin=score))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--logit-gap", type=float, default=.2)
    args = ap.parse_args()
    if not (0 <= args.count <= 5000 and .005 <= args.logit_gap <= .3):
        ap.error("use 0–5000 scout designs and an initial logit gap in [.005,.3]")
    rng = np.random.default_rng(args.seed)
    inputs = [(.7,1.4,.8,-1.5), (.3,.7,.75,-.8)]
    for _ in range(args.count):
        r = 10**rng.uniform(-1.8,.45)
        s = r*(1+10**rng.uniform(-.8,.8))
        inputs.append((r,s,sigmoid(rng.uniform(-2.5,4.)), -10**rng.uniform(-.65,.55)))
    all_rows = []
    for r,s,q,drift in inputs:
        horizon = min(48., (15.+logit(q))/-drift-1)
        all_rows.extend(scout(r,s,q,drift,horizon,args.logit_gap))
    ranked = sorted(all_rows, key=lambda row: row["estimated_physical_margin"], reverse=True)
    for label, subset in (("multiple returns",ranked), ("later positive phase",[x for x in ranked if x["later_positive"]])):
        for row in subset[:4]:
            emit(dict(stage="contrast-limit lead", selection=label, **row))
    emit(dict(stage="summary", design_count=len(inputs), contrast_profiles_with_two_roots=len(ranked),
              profiles_with_later_positive=sum(x["later_positive"] for x in ranked)))


if __name__ == "__main__":
    main()
