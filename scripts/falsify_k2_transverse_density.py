"""Test the signed clock density at a transverse first return as the two rates coalesce."""

import argparse
from collections import Counter
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, differential_evolution, minimize_scalar

from falsify_k2_cases import AttackCase
from falsify_k2_clock_density import audit as finite_audit
from falsify_k2_flow import logit, sigmoid, sigmoid_prime, solve_flow
from falsify_k2_pocket_clock_zero import SECOND_POCKET
from falsify_k2_regime_a import UPWARD_POCKET
from falsify_k2_two_rho import emit
from falsify_k2_work_sensitivity import FAILURES, REPLAYS, _trajectory


LEADS = (
    SECOND_POCKET, UPWARD_POCKET,
    AttackCase("large-A", .019171253225805113, .03332597550169855, (-2.4428400238882215, 1.9192865301813447),
               (.9114424654659051, .9952366433391764), 10.),
    AttackCase("fixed-rates", .07889434918264862, .13714445879544124, (-1.175546896473844, 2.9728435697598368),
               (.9822296930062318, .9974890176443374), 10.),
)


def evaluate(case, settings, samples, *, verify=False):
    r = case.rho1
    measure, info = _trajectory(case, case.tau, settings, unreset=verify)
    a = np.asarray(case.alpha1)
    start = logit(case.u0)
    flow = solve_flow(r, a, start, 1+case.tau, settings, dense_output=True)
    delta = np.asarray(info["alpha_prime"])-a/r
    if min(abs(delta)) < 1e-8 or delta[0]*delta[1] <= 0:
        raise ValueError("outside the same-sign offset sector")
    sign = np.sign(delta[0])
    order = np.argsort(-sign*delta)
    delta = sign*delta[order]

    def fields(t):
        values = measure(t)
        z = sign*flow.at(1+t)[order]
        x, p = sigmoid(z), sigmoid_prime(z)
        force = sign*values["F"][order]
        y = sign*values["y"][order]
        g = sign*values["K"][order]/p
        vz = force/p
        phase = y[0]-force[0]/force[1]*y[1]
        a00 = (p[1]+(x[0]-x[1])**2)/p[0]
        positive = g[0]*(delta[1]+r*phase/p[1])
        subtracted = -vz[1]*a00*phase/p[0]
        numerator = positive-subtracted
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = subtracted/positive
            density = -numerator/(delta[0]*vz[1])
        return dict(phase=phase, g=g, force=force, y=y, vz=vz, x=x, p=p, positive=positive,
                    subtracted=subtracted, N=numerator, A=ratio, density=density)

    initial = fields(0.)
    g = initial["g"]
    if max(initial["vz"]) >= -1e-8 or g[0] <= 1e-9 or g[1] >= -1e-9:
        raise ValueError("scan 2 lacks strict decreasing, straddling velocities")
    times = np.unique(np.r_[np.geomspace(.001, case.tau, samples), np.linspace(.001, case.tau, samples)])
    sampled = fields(times)
    guarded = (np.min(sampled["p"],axis=0)>1e-7) & (np.max(sampled["vz"],axis=0)<-1e-7)
    usable = np.flatnonzero(guarded & (abs(sampled["phase"])>1e-9))
    if not len(usable) or sampled["phase"][usable[0]] < 0:
        raise ValueError("no resolved positive departure")
    switch = next(((i,j) for i,j in zip(usable,usable[1:]) if sampled["phase"][j] < 0), None)
    if switch is None or not np.all(guarded[:switch[1]+1]):
        raise ValueError("no bracketed positive-gap first return in the interior")
    left, right = times[list(switch)]
    root = brentq(lambda t:fields(t)["phase"], left, right, xtol=3e-14)
    inside = np.linspace(0.,root,2*samples+1)
    point = fields(inside)
    if np.min(point["positive"]) <= 1e-11 or np.min(point["phase"][1:-1]) <= 0.:
        raise ValueError("unresolved denominator or sign within elementary loop")
    at_peak = int(np.argmax(point["A"]))
    peak = inside[at_peak]
    if 0 < at_peak < len(inside)-1:
        peak = minimize_scalar(lambda t:-fields(t)["A"],bounds=(inside[at_peak-1],inside[at_peak+1]),
                               method="bounded",options={"xatol":1e-12}).x
    highest = fields(peak)
    end = fields(root)
    projected = -end["force"]@end["y"]/(end["force"]@end["force"])
    beta = delta[1]/delta[0]
    theta = -initial["vz"][1]/(r*delta[0])
    rhoA = 1+(initial["x"][0]-initial["x"][1])**2/initial["p"][1]
    inputs = dict(rho=case.rho1, alpha=case.alpha1, u0=case.u0, horizon=case.tau)
    row = dict(limit_parameters=inputs, method=settings.method, rtol=settings.rtol, atol=settings.atol,
               unreset=verify, delta_hat=delta, node_order=order, reflected=bool(sign<0),
               scan2_g_hat=g, scan2_x=initial["x"], scan2_p=initial["p"],
               g0_over_delta0=g[0]/delta[0], beta=beta, theta=theta, rho_A=rhoA,
               boundary_test_margin=theta/beta-2+theta/rhoA,
               bracket=[left,right], bracket_phases=[fields(left)["phase"],fields(right)["phase"]],
               tau=root, projected_lag=projected, peak_tau=peak, peak_q=highest["x"][1],
               max_A=highest["A"], N_at_peak=highest["N"], min_sampled_N=min(point["N"]),
               positive_term_at_peak=highest["positive"], subtracted_term_at_peak=highest["subtracted"],
               negative_N_samples=int(np.count_nonzero(point["N"]<0)), sample_count=len(inside),
               scan2_sensitivity_defect=info["scan2_logit_sensitivity_defect"])
    if verify:
        integrals = []
        for n in (32,64):
            xi, w = leggauss(n)
            integrals.append(root/2*(w@fields(root/2*(1+xi))["density"]))
        row.update(gauss_integrals=integrals, quadrature_change=abs(integrals[1]-integrals[0]),
                   lag_identity_defect=integrals[1]-projected)
    return row


def varied(anchor, offset):
    r = anchor.rho1*np.exp(offset[0])
    a = np.array(anchor.alpha1)*np.exp(offset[1:3])
    u0 = sigmoid(logit(anchor.u0)+offset[3:])
    return anchor._replace(rho1=r, rho2=r*1.001, alpha1=tuple(a), u0=tuple(u0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations",type=int,default=3)
    ap.add_argument("--samples",type=int,default=80)
    ap.add_argument("--seed",type=int,default=20261227)
    ap.add_argument("--replay",type=int,default=2)
    ap.add_argument("--case",help="replay one base trajectory as JSON with rho1, alpha1 and u0")
    ap.add_argument("--eta",type=float,nargs="+",help="also refit finite pairs with these diffusion increments")
    ap.add_argument("--q",type=float,help="a fixed node-1 occupancy for both finite replays")
    args = ap.parse_args()
    if not (0<=args.generations<=20 and 40<=args.samples<=400 and 1<=args.replay<=15):
        ap.error("invalid search or replay budget")
    if args.eta and (not args.case or not .0 < (args.q or 0.) < 1. or min(args.eta) <= 0):
        ap.error("finite replay requires a base case, positive increments and a common q in (0,1)")
    if args.case:
        raw = json.loads(args.case)
        case = AttackCase(raw.get("name","explicit"),raw["rho1"],raw["rho1"],tuple(raw["alpha1"]),
                          tuple(raw["u0"]),raw.get("tau",10.))
        for settings in REPLAYS:
            try:
                emit(dict(stage="original transverse-density replay",**evaluate(case,settings,args.samples,verify=True)))
            except FAILURES as exc:
                emit(dict(stage="unresolved limit",method=settings.method,error=str(exc)))
            for eta in args.eta or ():
                fitted = case._replace(rho2=case.rho1+eta)
                try:
                    audit = finite_audit(fitted,settings,args.samples,refine=True,endpoints=True,scout_ratio_x=args.q)
                    emit(dict(stage="finite transverse-density replay",eta=eta,case=fitted._asdict(),method=settings.method,
                              **{k:audit.get(k) for k in ("status","rtol","atol","alpha2","delta","scan2","first_return",
                                  "same_scout_ratio_coordinate","t17_A_maximum","t17_sign_brackets","t17_clock")}))
                except FAILURES as exc:
                    emit(dict(stage="unresolved finite replay",eta=eta,method=settings.method,error=str(exc)))
        return
    leads, counts, seen = [], Counter(), set()
    for i, anchor in enumerate(LEADS):
        def objective(offset):
            case = varied(anchor,offset)
            key = (case.rho1,*case.alpha1,*case.u0)
            try:
                row = evaluate(case,REPLAYS[0],args.samples)
            except FAILURES as exc:
                if key not in seen:
                    counts[str(exc)] += 1
                    seen.add(key)
                return 2.
            if key not in seen:
                seen.add(key)
                leads.append((row,case))
                counts["resolved loops"] += 1
                counts["negative N samples"] += row["negative_N_samples"]
                counts["density points"] += row["sample_count"]
                counts["positive boundary-test margin"] += int(row["boundary_test_margin"]>0)
            return -np.tanh(row["max_A"])
        objective(np.zeros(5))
        if args.generations:
            differential_evolution(objective,[(-.65,.65),(-.33,.33),(-.33,.33),(-.8,.8),(-.8,.8)],
                                   seed=args.seed+i, popsize=3, maxiter=args.generations, polish=False,
                                   workers=1, x0=np.zeros(5),atol=0.,tol=0.)
    selected = sorted(leads,key=lambda pair:pair[0]["max_A"],reverse=True)[:args.replay]
    named = [(None, SECOND_POCKET)]
    seen.clear()
    for _,case in selected+named:
        key=(case.rho1,*case.alpha1,*case.u0)
        if key in seen:
            continue
        seen.add(key)
        for settings in REPLAYS:
            try:
                emit(dict(stage="original transverse-density replay",**evaluate(case,settings,args.samples,verify=True)))
            except FAILURES as exc:
                emit(dict(stage="unresolved replay",case=case._asdict(),method=settings.method,error=str(exc)))
    emit(dict(stage="summary",counts=counts,highest_scout_A=max((p[0]["max_A"] for p in leads),default=None)))


if __name__=="__main__":
    main()
