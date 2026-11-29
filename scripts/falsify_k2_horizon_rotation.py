"""Integrate the companion-coordinate gap between two finite endpoint fits.

Set h = r * (b_s - alpha) / (s - r) - alpha and solve for h_0(A) = h_0(B).
If K is the rival logit growth Jacobian, m = K_00 / K_01 and w the base logit
decline speed, the two integrated terms are m' * (h_0 - h_0(A)) and
(h_0 - w_0) / K_01. Their difference is checked against h_1(B) - h_1(A).
The second row provides the same check with n = K_10 / K_11 and
the corresponding drag (h_1 - w_1) / K_11.
"""

import argparse
from bisect import bisect_left
from functools import lru_cache
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_finite_horizon_shooting import Curve, FAILS, REBOUND, pair_report
from falsify_k2_flow import NumericalError, f, logit
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_two_rho import emit


EARLY = .9026962743453675
SEED_B = 1.3889127557091538
LATE = REBOUND._replace(name="rebound-.2-peak",rho1=.2,rho2=.201)
PEAK = (LATE,.001,1.73,(2.01,2.65),2.25)
REFERENCES = (
    (REBOUND,.0001,EARLY,(.99,1.8),SEED_B),
    (REBOUND,.001,EARLY,(.99,1.8),SEED_B),
    (REBOUND,.005,.855,(.96,1.8),1.15),
    (REBOUND,.01,.83,(.94,1.65),1.05),
    PEAK,
)


def rival_variation(curve, point):
    """Physical growth Jacobian and its derivative along the refitted growth curve."""
    s = curve.s
    b = point["growth"]
    db = (curve.eta/curve.r)*point["slope"]

    def rhs(t,y):
        x = y[:2]
        K,dK = y[2:].reshape(2,2,2)
        p = x*(1.-x)
        F = b*p-s*(x-x[::-1])
        J = np.diag(b*(1.-2.*x)-s)+np.array([[0.,s],[s,0.]])
        dstate = K@db
        dJ = db*(1.-2.*x)-2.*b*dstate
        return np.r_[F,(J@K+np.diag(p)).ravel(),
                     (J@dK+dJ[:,None]*K+np.diag((1.-2.*x)*dstate)).ravel()]

    settings = curve.settings
    solution = solve_ivp(rhs,(0.,point["T"]),np.r_[curve.x0,np.zeros(8)],method=settings.method,
                         atol=settings.atol,rtol=settings.rtol)
    if not solution.success:
        raise NumericalError(solution.message)
    end = solution.y[:,-1]
    x = end[:2]
    K,dK_growth = end[2:].reshape(2,2,2)
    dK = rhs(point["T"],end)[2:6].reshape(2,2)+dK_growth
    # Row conversion from physical to logits cancels from both ratios.
    ratios = K[:,0]/K[:,1]
    slopes = (dK[:,0]-ratios*dK[:,1])/K[:,1]
    logit_K = K/(x*(1.-x))[:,None]
    return logit_K,ratios,slopes,x


class PhysicalCurve(Curve):
    """Independent original-state Newton fit using the requested physical IVP method."""

    def point(self,T):
        T = float(T)
        if T in self.points:
            return self.points[T]
        index = bisect_left(self.times,T)
        neighbors = self.times[max(0,index-1):index+1]
        b = self.alpha.astype(float, copy=True)
        if neighbors:
            near = self.points[min(neighbors,key=lambda t:abs(t-T))]
            b = near["growth"]+(self.eta/self.r)*(T-near["T"])*near["slope"]
        target = self.base.sol(T)
        variance = target*(1.-target)
        offdiag = np.array([[0.,self.s],[self.s,0.]])

        def dynamics(x):
            return np.diag(b*(1.-2.*x)-self.s)+offdiag

        def rhs(t,y):
            x,K = y[:2],y[2:].reshape(2,2)
            p = x*(1.-x)
            return np.r_[b*p-self.s*(x-x[::-1]),(dynamics(x)@K+np.diag(p)).ravel()]

        def jac(t,y):
            x,K = y[:2],y[2:].reshape(2,2)
            J = dynamics(x)
            full = np.zeros((6,6))
            full[:2,:2] = J
            full[2:,2:] = np.kron(J,np.eye(2))
            for node in range(2):
                full[2+2*node:4+2*node,node] = -2.*b[node]*K[node]
                full[2+3*node,node] += 1.-2.*x[node]
            return full

        initial = np.r_[self.x0,np.zeros(4)]
        for _ in range(8):
            sol = solve_ivp(rhs,(0.,T),initial,method=self.settings.method,jac=jac,
                            rtol=self.settings.rtol,atol=self.settings.atol)
            if not sol.success:
                raise NumericalError(sol.message)
            end = sol.y[:,-1]
            K = end[2:].reshape(2,2)
            defect = np.max(abs(end[:2]-target))
            delta = np.linalg.solve(K,end[:2]-target)
            if defect<4e-14 and np.max(abs(delta))<3e-11:
                break
            b -= delta*min(1.,7./np.max(abs(delta)))
        else:
            raise NumericalError("independent physical horizon fit did not converge")
        condition = float(np.linalg.cond(K))
        if condition>1e8 or min(variance)<1e-9:
            raise NumericalError("unresolved growth Jacobian or terminal collapse")
        beta = self.r*(b-self.alpha)/self.eta
        slope = np.linalg.solve(K,self.r*(target-target[::-1])-variance*beta)
        row = {"T":T,"growth":b,"beta":beta,"slope":slope,"state":target,
               "condition":condition,"fit_defect":defect}
        self.points[T] = row
        self.times.insert(index,T)
        return row


def equal_later(curve,A,window,guess):
    target = curve.point(A)["beta"][0]
    lo,hi = max(A*1.091,window[0]),window[1]
    grid = np.unique(np.r_[np.linspace(lo,hi,17),np.clip(guess,lo,hi)])
    residual = lambda t:float(curve.point(t)["beta"][0]-target)
    brackets = _sign_brackets(grid,[residual(t) for t in grid],2e-9)
    if not brackets:
        raise NumericalError("no separated finite equal-component-0 root in requested later window")
    roots = [(brentq(residual,*edge,xtol=6e-12),edge) for edge in brackets]
    B,edge = min(roots,key=lambda pair:abs(pair[0]-guess))
    return B,edge,[residual(t) for t in edge]


def evaluate(case,eta,A,window,guess,settings,order,samples,*,allow_nondeclining=False):
    if eta<=0:
        raise ValueError("this diagnostic requires a faster rival")
    handle = (PhysicalCurve(case,eta,window[1],settings) if settings.method=="Radau"
              else Curve(case,eta,window[1],settings,logit_replay=True))
    start_mix = f(logit(handle.x0))
    initial_velocity = handle.alpha-handle.r*start_mix
    base_declining = bool(np.max(initial_velocity)<-1e-9)
    if not (base_declining or allow_nondeclining):
        raise ValueError("the original base is outside the strictly declining cone")
    B,clock_bracket,clock_signs = equal_later(handle,A,window,guess)
    pair = pair_report(handle,A,B)
    if not pair["inside"] or not pair["separate"]:
        raise NumericalError("equal component pair is outside the canonical separated scan box")
    baseline = handle.point(A)["beta"][0]-handle.alpha[0]

    @lru_cache(maxsize=256)
    def at(T):
        point = handle.point(T)
        state = point["state"]
        fitted_K,(m,n),(m_prime,n_prime),rival_state = rival_variation(handle,point)
        mix = handle.base.f_at(T) if handle.logit_replay else f(logit(state))
        wr = handle.r*mix-handle.alpha
        h = point["beta"]-handle.alpha
        offset = h[0]-baseline
        d = h-wr
        K01,K11 = fitted_K[:,1]
        if min(K01,K11)<=0:
            raise NumericalError("unresolved positive growth response in column 1")
        row_defects = abs(fitted_K@point["slope"]+d)
        return {"T":T,"h":h,"h_prime":point["slope"],"offset":offset,"m":m,"m_prime":m_prime,"n":n,"n_prime":n_prime,
                "rotation_density":m_prime*offset,"rotation_ibp_density":-m*point["slope"][0],
                "drag_density":d[0]/K01,"h_minus_w":d,"active_gap":h[0]-h[1],"K01":K01,
                "rotation1_density":n_prime*offset,"rotation1_ibp_density":-n*point["slope"][0],
                "drag1_density":d[1]/K11,"K11":K11,
                "growth":point["growth"],"base_state":state,"physical_fit_defect":np.max(abs(state-rival_state)),
                "first_row_identity_defect":row_defects[0],"second_row_identity_defect":row_defects[1],
                "shot_state_defect":point["fit_defect"],"K_condition":point["condition"],
                "initial_rival_logit_velocity":point["growth"]-handle.s*start_mix}

    names = ("rotation_density","rotation_ibp_density","drag_density",
             "rotation1_density","rotation1_ibp_density","drag1_density")
    quadratures,quadrature_points = [],[]
    for n in (order,2*order):
        nodes,weights = leggauss(n)
        ts = A+(B-A)*(1+nodes)/2
        data = [at(t) for t in ts]
        quadrature_points.extend(data)
        quadratures.append((B-A)/2*(weights@np.array([[p[key] for key in names] for p in data])))

    grid = np.linspace(A,B,samples)
    points = [at(t) for t in grid]
    extrema = {}
    changes = {}
    for key,func in (("m_prime",lambda q:q["m_prime"]),("n_prime",lambda q:q["n_prime"]),
                     ("h0_prime",lambda q:q["h_prime"][0]),
                     ("h1_prime",lambda q:q["h_prime"][1]),("active_gap",lambda q:q["active_gap"]),
                     ("h0_minus_w0",lambda q:q["h_minus_w"][0]),("h1_minus_w1",lambda q:q["h_minus_w"][1])):
        signed = np.array([func(point) for point in points])
        extrema[key] = [float(min(signed)),float(max(signed))]
        changes[key] = [{"time":brentq(lambda t:func(at(t)),*edge,xtol=3e-8),"bracket":edge,
                         "signs":[func(at(t)) for t in edge]}
                        for edge in _sign_brackets(grid,signed,1e-8*max(1.,np.max(abs(signed))))]
    h_turns = [at(event["time"]) for event in changes["h0_prime"]]
    offsets = [at(t)["offset"] for t in grid]+[point["offset"] for point in h_turns]
    if max(offsets)<2e-8 and min(offsets)<-1e-6:
        shape = "valley"
    elif min(offsets)>-2e-8 and max(offsets)>1e-6:
        shape = "peak"
    else:
        shape = "mixed-or-flat"
    rotation,ibp,drag,rotation1,ibp1,drag1 = quadratures[-1]
    gap = pair["beta_gap"][1]
    mesh = list(at.cache_info()[:2])
    refinement = np.abs(quadratures[1]-quadratures[0])
    checked_points = points+quadrature_points
    margin = -np.array([p["active_gap"] for p in checked_points])
    rival_max_velocity = max(np.max(p["initial_rival_logit_velocity"]) for p in checked_points)
    row1 = {"rotation":rotation1,"rotation_ibp":ibp1,"drag":drag1,"rotation_minus_drag":rotation1-drag1,
            "companion_gap":gap,"rotation_over_drag":rotation1/drag1 if abs(drag1)>1e-12 else None,
            "closure_defect":rotation1-drag1-gap,"ibp_defect":rotation1-ibp1,
            "quadrature_by_order":[{"order":n,"rotation":values[3],"rotation_ibp":values[4],"drag":values[5],
                                    "rotation_minus_drag":values[3]-values[5],"closure_defect":values[3]-values[5]-gap}
                                   for n,values in zip((order,2*order),quadratures)],
            "quadrature_refinement":refinement[3:],"minimum_sampled_drag_numerator":min(p["h_minus_w"][1] for p in checked_points),
            "component1_maximal_at_A":bool(points[0]["active_gap"]<=0),"component1_maximal_at_B":bool(points[-1]["active_gap"]<=0),
            "component1_maximal_throughout_samples":bool(np.min(margin)>=0),
            "component1_max_margin_range":[np.min(margin),np.max(margin)],
            "worst_identity_defect":max(p["second_row_identity_defect"] for p in points)}
    original = dict(case=handle.case._asdict(),eta=eta,method=settings.method,rtol=settings.rtol,atol=settings.atol,
                    fit_chart="logit" if handle.logit_replay else "physical",
                    A=A,B=B,shape=shape,equal_component_defect=pair["beta_gap"][0],clock_root_bracket=clock_bracket,
                    clock_root_signs=clock_signs,canonical=pair["canonical"],state_separation=pair["physical_spacing"],
                    A_data=at(A),B_data=at(B),h0_turns=h_turns,offset_range=[min(offsets),max(offsets)],
                    sampled_ranges=extrema,sign_reversals=changes,rotation=rotation,rotation_ibp=ibp,drag=drag,
                    rotation_minus_drag=rotation-drag,companion_gap=gap,rotation_over_drag=rotation/drag if abs(drag)>1e-12 else None,
                    closure_defect=rotation-drag-gap,ibp_defect=rotation-ibp,orders=[order,2*order],
                    quadrature_refinement=refinement[:3],event_samples=samples,second_row=row1,
                    base_initially_declining=base_declining,allow_nondeclining=allow_nondeclining,
                    initial_base_logit_velocity=initial_velocity,
                    maximum_sampled_initial_rival_logit_velocity=rival_max_velocity,
                    rival_initially_declining_throughout_samples=bool(rival_max_velocity<-1e-9),
                    worst_orbit_fit_defect=max(p["physical_fit_defect"] for p in points),
                    worst_first_row_defect=max(p["first_row_identity_defect"] for p in points),evaluated_points=mesh[1])
    return original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",help="explicit AttackCase JSON")
    parser.add_argument("--gaps",type=float,nargs="+",default=(.001,))
    parser.add_argument("--first",type=float,default=EARLY)
    parser.add_argument("--later",type=float,default=SEED_B)
    parser.add_argument("--window",type=float,nargs=2,default=(.99,1.8))
    parser.add_argument("--order",type=int,default=10)
    parser.add_argument("--samples",type=int,default=21)
    parser.add_argument("--solver",choices=("both","DOP853","Radau"),default="both")
    parser.add_argument("--allow-nondeclining",action="store_true",help="include a base outside the initial declining cone")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--peak",action="store_true",help="use the .2 rebound and a late equal-coordinate peak slice")
    group.add_argument("--reference-set",action="store_true",help="evaluate the four finite valley slices and one peak")
    args = parser.parse_args()
    if (args.peak or args.reference_set) and args.case:
        parser.error("choose either a named preset or an explicit case")
    case = AttackCase(**json.loads(args.case)) if args.case else LATE if args.peak else REBOUND
    A,window,guess = PEAK[2:] if args.peak else (args.first,args.window,args.later)
    if not (0<A<window[1] and 4<=args.order<=28 and 12<=args.samples<=81 and 1<=len(args.gaps)<=8):
        parser.error("invalid bounded quadrature or horizon controls")
    cases = REFERENCES if args.reference_set else [(case,eta,A,window,guess) for eta in args.gaps]
    for case,eta,A,window,guess in cases:
        for settings in SETTINGS:
            if args.solver not in ("both",settings.method):
                continue
            try:
                row = evaluate(case,eta,A,window,guess,settings,args.order,args.samples,
                               allow_nondeclining=args.allow_nondeclining)
                emit(dict(stage="rotation decomposition",**row))
            except FAILS as issue:
                emit(dict(stage="unresolved",case=case._asdict(),eta=eta,method=settings.method,error=str(issue)))


if __name__=="__main__":
    main()
