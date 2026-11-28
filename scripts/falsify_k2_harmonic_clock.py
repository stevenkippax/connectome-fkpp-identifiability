"""Test harmonic-mean bounds on the T26 clock vector of declining K2 orbits."""

import argparse
import json

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, branch_derivative, f, logit, sigmoid, solve_flow
from falsify_k2_initial_clock_operator import CONTROLS, FAILS
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_phase_clock import _solve
from falsify_k2_two_rho import emit


def evaluate(case, settings):
    r = float(case.rho1)
    a,x = np.asarray(case.alpha1),np.asarray(case.u0)
    z = logit(x)
    initial = r*f(z)-a
    reflected = np.max(initial)<-1e-9
    if reflected:
        a,x,z,initial = -a,1-x,-z,-initial
    if (not .001<=r<=1000 or np.max(abs(a))>50 or np.min(initial)<=1e-9
            or np.min(np.r_[x,1-x])<1e-5):
        raise ValueError("require strict declining initial velocity and in-box parameters")
    if (abs(x[0]-x[1])+abs(a[0]-a[1])<1e-8
            or np.linalg.norm(x*(1-x)*initial)<1e-8):
        raise ValueError("excluded homogeneous or stationary initial state")

    original = solve_flow(r,a,z,1.,settings,sensitivities=True,dense_output=True)
    H = r*branch_derivative(original)-a
    if min(H)<=0 or np.linalg.cond(original.sensitivity[:,1:])>1e8:
        raise NumericalError("unresolved positive H or growth sensitivity")
    flow, physical_speed = _solve(r,a,x,1.,settings)

    def w(t):
        state = flow.sol(t)
        return -physical_speed(state)/(state*(1-state))

    time = np.unique(np.r_[0.,np.linspace(0.,1.,161),np.geomspace(1e-7,1.,35)])
    sampled = np.array([w(t) for t in time]).T
    if np.min(sampled)<=1e-10 or not np.all(np.isfinite(sampled)):
        raise NumericalError("unresolved strict decrease along independent physical orbit")
    inverse_speed, quad_error = quad_vec(lambda t: 1./w(t),0.,1.,epsabs=2e-12,epsrel=2e-12)
    harmonic = 1./inverse_speed

    def reverse(u, value):
        t = 1.-u
        x_t = flow.sol(t)
        vx = -physical_speed(x_t)
        if min(vx)<=0:
            raise NumericalError("unresolved speed in Doob ratio")
        c = vx[1]/vx[0]
        cross = r*c
        rate = cross+r/c
        logD,T01 = value[:2]
        inv = 1./w(t)
        return np.r_[-rate,cross-rate*T01,np.exp(logD)*inv,np.array([1.-T01,T01])*inv]

    ivp = solve_ivp(reverse,(0.,1.),np.zeros(6),method=settings.method,rtol=settings.rtol,atol=settings.atol)
    if not ivp.success:
        raise NumericalError(ivp.message)
    log_det,_,*last = ivp.y[:,-1]
    integrals,row = np.asarray(last).reshape(2,2)
    direction = integrals[::-1]/np.max(integrals)
    reconstructed = direction/(row@direction)
    if np.max(abs(reconstructed-H))>5e-8*max(1.,np.max(abs(H))):
        raise NumericalError("physical Doob reconstruction and logit fixed-endpoint derivative disagree")
    states = flow.sol(time)
    variance = states*(1-states)
    speed_switches = _sign_brackets(time,sampled[0]-sampled[1],1e-10)
    return dict(case=case._asdict(),oriented_alpha=a,oriented_start=x,reflected=bool(reflected),method=settings.method,
                rtol=settings.rtol,atol=settings.atol,H=H,M=np.max(initial),w0=initial,w1=sampled[:,-1],
                sampled_speed_max=np.max(sampled,axis=1),sampled_speed_min=np.min(sampled,axis=1),
                harmonic=harmonic,quadrature_error=quad_error,coordinate_excess=H-harmonic,
                max_harmonic_excess=np.max(H)-np.max(harmonic),initial_max_excess=np.max(H)-np.max(initial),
                reconstructed_H=reconstructed,H_reconstruction_defect=reconstructed-H,
                ratio_H=float(H[0]/H[1]),ratio_Doob=float(integrals[1]/integrals[0]),D0=np.exp(log_det),
                weighted_inverse_speeds=integrals,Doob_row_integral=row,
                original_endpoint_defect=np.max(abs(flow.y[:,-1]-sigmoid(original.z))),
                variance_order_brackets=_sign_brackets(time,variance[0]-variance[1],1e-10),
                speed_switch_brackets=speed_switches,terminal_state=flow.y[:,-1])


def controls():
    yield from CONTROLS
    yield AttackCase("slow-node-speeds-up",.1,.101,(-2.,-.1),(.45,.55),1.)
    for r,x in ((.01,(.999,.98)),(.15,(.999,.98)),(.5,(.999,.98)),(.05,(.999,.85))):
        z = logit(x)
        baseline = r*f(z)
        lo,hi = max(1e-8,np.max(baseline)-50),np.min(baseline)+50
        speed = brentq(lambda w:solve_flow(r,baseline-w,z,1.,SETTINGS[0]).z[0],lo,hi,xtol=1e-12)
        yield AttackCase(f"tied-variance-swap-{r:g}",r,r+.001,tuple(baseline-speed),x,1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="explicit AttackCase JSON")
    args = parser.parse_args()
    cases = (AttackCase(**json.loads(raw)) for raw in args.case) if args.case else controls()
    for case in cases:
        for settings in SETTINGS:
            try:
                emit({"stage":"replay",**evaluate(case,settings)})
            except FAILS as exc:
                emit({"stage":"unresolved","case":case._asdict(),"method":settings.method,"error":str(exc)})


if __name__ == "__main__":
    main()
