"""Search for two different horizons requiring the same fitted rival growth vector.

At horizon T the base model (r, alpha) and the rival (s, b_s(T)) share both
occupancies. A return of b_s at A < B therefore matches both models at 0, A
and B. beta = r * (b_s - alpha) / (s - r) scales growth differences when the
rates are close. The reported canonical parameters rescale A to scan time 1.
"""

import argparse
from bisect import bisect_left
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, least_squares

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f, logit, shoot_alpha, sigmoid, sigmoid_difference, solve_flow
from falsify_k2_lag_sign import FAILURES, SETTINGS
from falsify_k2_level_continuation import _sign_brackets
from falsify_k2_phase_clock import _solve
from falsify_k2_scan_curve import chord_candidates
from falsify_k2_search import ScoutFailure, solve_to_match
from falsify_k2_two_rho import emit


REBOUND = AttackCase("rebound-.02",.02,.021,(-25.,-4.),(.9997,.91),1.)
LOW = REBOUND._replace(name="rebound-.001",rho1=.001,rho2=.002)
TAIL = AttackCase("two-sided-restart",.014711821433303317,.015711821433303317,
                  (-27.809883724857077,-5.694225447161046),(.00007100827507887237,.10235458831322918),1.)
MAIN_SEEDS = ((.9009442663295073,1.4247572815533982),(.9026962743453675,1.3889127557091538))
TAIL_SEED = (.09686681965903102,.49626013414134265)
LOW_SEED = (1.0826931697969142,1.529011456284879)
GAPS = (.0001,.0005,.001,.002,.005,.01)
SLOWER = (-.018,-.015,-.01,-.005,-.002,-.001,-.0005,-.0001)
FAILS = (*FAILURES,ScoutFailure)


class Curve:
    def __init__(self, case, eta, horizon, settings=SETTINGS[0], *, logit_replay=False, base=None, initial_guess=None):
        self.r,self.eta,self.s = case.rho1,eta,case.rho1+eta
        self.case = case._replace(rho2=self.s)
        self.alpha,self.x0 = np.asarray(case.alpha1),np.asarray(case.u0)
        self.z0 = logit(self.x0)
        self.settings = settings
        self.logit_replay = logit_replay
        self.times,self.points = [],{}
        self.initial_guess = self.alpha if initial_guess is None else np.asarray(initial_guess)
        if base is not None:
            self.base = base
        elif logit_replay:
            self.base = solve_flow(self.r,self.alpha,self.z0,horizon,settings,dense_output=True)
        else:
            self.base = _solve(self.r,self.alpha,self.x0,horizon,settings)[0]

    def point(self, T):
        T = float(T)
        if T in self.points:
            return self.points[T]
        index = bisect_left(self.times,T)
        neighbors = self.times[max(0,index-1):index+1]
        guess = self.initial_guess
        if neighbors:
            nearest = self.points[min(neighbors,key=lambda t:abs(t-T))]
            guess = nearest["growth"]+(self.eta/self.r)*(T-nearest["T"])*nearest["slope"]
        if self.logit_replay:
            z = self.base.at(T)
            x = sigmoid(z)
            shot = shoot_alpha(T*self.s,self.z0,z,T*guess,self.settings,alpha_bound=180.*T,match_tol=8e-13)
            growth = shot.alpha/T
            p = x*(1.-x)
            sensitivity = shot.flow.sensitivity*p[:,None]
            defect = np.max(abs(sigmoid_difference(shot.flow.z,z)))
        else:
            x = self.base.sol(T)
            p = x*(1.-x)
            growth = T*guess
            for _ in range(12):
                value,dr,K = solve_to_match(T*self.s,growth,self.x0)
                residual = value-x
                correction = np.linalg.solve(K,residual)
                if np.max(abs(correction))<2e-11 and np.max(abs(residual))<4e-14:
                    break
                growth -= correction*min(1.,7.*T/np.max(abs(correction)))
                if max(abs(growth))>180.*T:
                    raise NumericalError("rival shot left raw growth envelope")
            else:
                raise NumericalError("physical horizon shot did not converge")
            defect = max(abs(residual))
            growth /= T
            sensitivity = np.column_stack((dr,K))
        K = sensitivity[:,1:]
        condition = float(np.linalg.cond(K))
        if condition>1e8 or min(p)<1e-9:
            raise NumericalError("terminal collapse or ill-conditioned horizon shot")
        beta = self.r*(growth-self.alpha)/self.eta
        slope = np.linalg.solve(T*K,self.r*(x-x[::-1])-p*beta)
        gap_slope = -self.r*np.linalg.solve(K,sensitivity[:,0])-beta
        result = {"T":T,"growth":growth,"beta":beta,"slope":slope,"log_eta_slope":gap_slope,
                  "state":x,"condition":condition,"fit_defect":float(defect)}
        self.points[T] = result
        self.times.insert(index,T)
        return result


def pair_report(curve, A, B):
    first,last = (curve.point(t) for t in (A,B))
    tau = (B-A)/A
    beta_gap = last["beta"]-first["beta"]
    physical_drop = np.linalg.norm(last["state"]-first["state"],ord=np.inf)
    original = curve.x0
    start_velocity = original*(1-original)*curve.alpha+curve.r*(original[::-1]-original)
    rival_velocity = original*(1-original)*first["growth"]+curve.s*(original[::-1]-original)
    speeds = A*np.array([np.linalg.norm(start_velocity),np.linalg.norm(rival_velocity)])
    state_motion = np.linalg.norm(first["state"]-original,ord=np.inf)
    tangent = np.column_stack((-first["slope"],last["slope"]))
    angle = float(np.linalg.det(tangent)/max(np.prod(np.linalg.norm(tangent,axis=0)),1e-300))
    if curve.s>curve.r:
        canonical = {"r":A*curve.r,"s":A*curve.s,"alpha":A*curve.alpha,"rival_alpha":A*first["growth"],"tau":tau}
    else:
        canonical = {"r":A*curve.s,"s":A*curve.r,"alpha":A*first["growth"],"rival_alpha":A*curve.alpha,"tau":tau}
    canonical["relabeled"] = curve.s<curve.r
    heterogeneity = [abs(original[0]-original[1])+abs(growth[0]-growth[1])
                     for growth in (canonical["alpha"],canonical["rival_alpha"])]
    inside = (.001<=canonical["r"]<canonical["s"]<=1000 and .001<=tau<=1000
              and max(abs(np.r_[canonical["alpha"],canonical["rival_alpha"]]))<=50.
              and min(np.r_[original,1.-original])>=1e-5 and min(speeds)>1e-8
              and min(heterogeneity)>1e-8)
    separate = tau>.09 and min(physical_drop,state_motion)>5e-4
    return {"clocks":[A,B],"beta_gap":beta_gap,"beta_gap_norm":float(np.linalg.norm(beta_gap)),
            "points":[first,last],"canonical":canonical,"inside":bool(inside),"separate":bool(separate),
            "physical_spacing":physical_drop,"initial_to_middle_spacing":state_motion,
            "canonical_initial_speeds":speeds,"canonical_heterogeneity":heterogeneity,
            "determinant":float(np.linalg.det(tangent)),"tangent_sine":angle}


def make_equal(curve, coordinate, bounds):
    @lru_cache(maxsize=256)
    def at(q):
        A,B = [brentq(lambda t:curve.point(t)["beta"][coordinate]-q,lo,hi,xtol=8e-12)
               for lo,hi in bounds]
        result = pair_report(curve,A,B)
        s = np.array([point["slope"] for point in result["points"]])
        companion_slope = float(np.diff(s[:,1-coordinate]/s[:,coordinate])[0]) if min(abs(s[:,coordinate]))>1e-12 else None
        return {**result,"coordinate":coordinate,"level":q,"windows":bounds,"companion_slope":companion_slope}
    return at


def profile(case, eta, domain, samples):
    curve = Curve(case,eta,domain[1])
    grid = np.linspace(*domain,samples)
    path = [curve.point(T) for T in grid]
    vectors = np.array([point["beta"] for point in path])
    slopes = np.array([point["slope"] for point in path])
    turns = [[brentq(lambda t:curve.point(t)["slope"][i],lo,hi,xtol=5e-12)
              for lo,hi in _sign_brackets(grid,slopes[:,i],2e-7)] for i in range(2)]
    closest,crossings = [],[]
    matched_slices = 0
    for node in range(2):
        edges = [domain[0],*turns[node],domain[1]]
        values = [curve.point(t)["beta"][node] for t in edges]
        for first in range(len(edges)-2):
            for last in range(first+1,len(edges)-1):
                a,b = values[first:first+2],values[last:last+2]
                lo,hi = max(min(a),min(b)),min(max(a),max(b))
                if hi-lo<=1e-6:
                    continue
                windows = (edges[first:first+2],edges[last:last+2])
                equal = make_equal(curve,node,windows)
                levels = lo+(hi-lo)*np.r_[.005,np.linspace(.03,.97,13),.995]
                seed = TAIL_SEED if case is TAIL else LOW_SEED if case is LOW else MAIN_SEEDS[1]
                for offset in (-.045,-.019,0.,.019,.045):
                    anchor = seed[0]+offset
                    if windows[0][0]<anchor<windows[0][1]:
                        special = curve.point(anchor)["beta"][node]
                        if lo<special<hi:
                            levels = np.unique(np.r_[levels,special])
                matched = [equal(q) for q in levels]
                for left,right in list(zip(matched,matched[1:])):
                    u,v = left["companion_slope"],right["companion_slope"]
                    if u is not None and v is not None and u*v<0.:
                        t = brentq(lambda q:equal(q)["companion_slope"],left["level"],right["level"],xtol=8e-11)
                        matched.append(equal(t))
                matched.sort(key=lambda row:row["level"])
                matched_slices += sum(row["inside"] and row["separate"] for row in matched)
                acceptable = [row for row in matched if row["inside"] and row["separate"]]
                if acceptable:
                    closest.append(min(acceptable,key=lambda row:row["beta_gap_norm"]))
                companion = lambda row: float(row["beta_gap"][1-node])
                for left,right in zip(matched,matched[1:]):
                    if not all(row["inside"] and row["separate"] for row in (left,right)):
                        continue
                    if companion(left)*companion(right)<0. and min(abs(companion(left)),abs(companion(right)))>4e-7:
                        q = brentq(lambda v:companion(equal(v)),left["level"],right["level"],xtol=8e-12)
                        hit = equal(q)
                        if hit["separate"] and hit["inside"]:
                            crossings.append({**hit,"level_bracket":[left["level"],right["level"]],
                                              "signed_bracket":[companion(left),companion(right)]})
    chords = []
    for ids,windows,guess in chord_candidates(grid,vectors):
        if ids[1]-ids[0]>1 and (guess[1]-guess[0])/guess[0]>.09:
            trial = two_coordinate_root(curve,guess,windows)
            if trial["inside"] and trial["separate"] and trial["beta_gap_norm"]<2e-7:
                chords.append(trial)
    return curve,{"case":curve.case._asdict(),"eta":eta,"domain":domain,"turns":turns,
        "curve_points":len(curve.times),"accepted_equal_coordinate_slices":matched_slices,
        "closest":min(closest,key=lambda row:row["beta_gap_norm"],default=None),"hits":[*crossings,*chords]}


def two_coordinate_root(curve, guess, windows):
    def fun(times):
        a,b = [curve.point(t) for t in times]
        return b["beta"]-a["beta"]

    def jac(times):
        a,b = [curve.point(t) for t in times]
        return np.column_stack((-a["slope"],b["slope"]))

    windows = np.asarray(windows)
    lo,hi = windows[:,0],windows[:,1]
    result = least_squares(fun,np.clip(guess,lo+1e-9,hi-1e-9),jac=jac,bounds=(lo,hi),
                           gtol=1e-13,ftol=None,xtol=4e-13,max_nfev=24)
    return {**pair_report(curve,*result.x),"windows":windows,"root_box_interior":bool(
        np.min(np.minimum(result.x-lo,hi-result.x)/(hi-lo))>1e-5)}


def anchored_slice(curve, A, later_guess, turns, node):
    """Track the later root on the same coordinate lobe as diffusion increments."""
    edges = [curve.times[0],*turns[node],curve.times[-1]]
    target = curve.point(A)["beta"][node]
    candidates = []
    for lo,hi in zip(edges,edges[1:]):
        lo = max(lo,A*1.091)
        if not lo<hi:
            continue
        fun = lambda t:float(curve.point(t)["beta"][node]-target)
        if fun(lo)*fun(hi)<0.:
            B = float(brentq(fun,lo,hi,xtol=7e-12))
            data = pair_report(curve,A,B)
            if data["inside"] and data["separate"]:
                candidates.append({**data,"coordinate":node,"windows":((A,A),(lo,hi))})
    return min(candidates,key=lambda row:abs(row["clocks"][1]-later_guess),default=None)


def replay(case, eta, row, *, candidate=False):
    reports = []
    for settings in SETTINGS:
        try:
            A,B = row["clocks"]
            curve = Curve(case,eta,max(1.06*B,A+.015),settings,logit_replay=True)
            if candidate:
                windows = [(max(.001,A-.012),A+.012),(max(A*1.09,B-.018),B+.018)]
                data = two_coordinate_root(curve,(A,B),windows)
                A,B = data["clocks"]
            elif "coordinate" in row:
                coordinate = row["coordinate"]
                target = curve.point(A)["beta"][coordinate]
                lo,hi = max(A*1.091,B-.008),B+.008
                fun = lambda t:curve.point(t)["beta"][coordinate]-target
                if fun(lo)*fun(hi)>=0.:
                    raise NumericalError("independent finite coordinate bracket vanished")
                B = float(brentq(fun,lo,hi,xtol=8e-12))
            data = pair_report(curve,A,B)
            b = data["points"][0]["growth"]
            original = [solve_flow(rate,alpha,curve.z0,B,settings,dense_output=True)
                        for rate,alpha in ((curve.r,curve.alpha),(curve.s,b))]
            physical = [_solve(rate,alpha,curve.x0,B,settings)[0].sol
                        for rate,alpha in ((curve.r,curve.alpha),(curve.s,b))]
            zs = [v.at([A,B]) for v in original]
            out = [path([A,B]) for path in physical]
            physical_gap = (out[1]-out[0]).T
            reports.append({**data,"method":settings.method,"logit_defects":(zs[1]-zs[0]).T,
                            "physical_defects":physical_gap,
                            "physical_defects_high_minus_low":physical_gap*np.sign(eta),
                            "stable_logit_to_physical_defects":sigmoid_difference(zs[1],zs[0]).T})
        except FAILS as error:
            reports.append({"method":settings.method,"error":str(error)})
    verified = (candidate and all("error" not in item and item["inside"] and item["separate"]
                and item["beta_gap_norm"]<3e-7 and np.max(abs(item["physical_defects"]))<2e-10
                and abs(item["tangent_sine"])>1e-5 for item in reports)
                and np.max(abs(np.array(reports[0]["clocks"])-reports[1]["clocks"]))<1e-5)
    return {"case":case._replace(rho2=case.rho1+eta)._asdict(),"eta":eta,
            "candidate":candidate,"verified":verified,"reports":reports}


def carry_diffusion_bracket(case, node, early_time, previous, current):
    lower,left = previous
    upper,right = current
    if lower*upper<=0.:
        return None
    signed = [item["beta_gap"][1-node] for item in (left,right)]
    same_slope = np.sign(left["points"][1]["slope"][node])==np.sign(right["points"][1]["slope"][node])
    if signed[0]*signed[1]>=0. or min(map(abs,signed))<4e-7 or not same_slope:
        return None
    low,high = sorted((left["clocks"][1],right["clocks"][1]))
    lo,hi = max(early_time*1.091,low-.024),high+.024

    def residual(gap, return_pair=False):
        curve = Curve(case,gap,hi)
        q = curve.point(early_time)["beta"][node]
        later = brentq(lambda t:curve.point(t)["beta"][node]-q,lo,hi,xtol=7e-12)
        pair = pair_report(curve,early_time,later)
        if not pair["inside"] or not pair["separate"]:
            raise NumericalError("continued diffusion bracket left the admissible clock windows")
        return pair if return_pair else pair["beta_gap"][1-node]

    root = brentq(residual,lower,upper,xtol=5e-13)
    return {"stage":"candidate across diffusion","eta_bracket":[lower,upper],"signed_bracket":signed,
            **replay(case,root,residual(root,True),candidate=True)}


def fold_branch(spacings):
    A = MAIN_SEEDS[1][0]
    previous = .001
    nodes,weights = np.polynomial.legendre.leggauss(5)
    for tau in sorted(set(spacings),reverse=True):
        B = float(np.nextafter(A+A*tau,np.inf))

        def run(settings=SETTINGS[0], reference=None):
            exact = reference is not None
            base = None
            guess = None
            if exact:
                base = solve_flow(REBOUND.rho1,REBOUND.alpha1,logit(REBOUND.u0),B,settings,dense_output=True)
                guess = reference["points"][0]["growth"]

            @lru_cache(maxsize=32)
            def evaluate(eta):
                curve = Curve(REBOUND,eta,B,settings,logit_replay=exact,base=base,initial_guess=guess)
                row = pair_report(curve,A,B)
                if tau<=.004 and not exact:
                    times = A+(B-A)*(nodes+1.)/2.
                    mean = weights@np.array([curve.point(t)["slope"] for t in times])/2.
                else:
                    mean = row["beta_gap"]/(B-A)
                return curve,row,mean

            if exact:
                center = reference["eta"]
                for width in (4e-8,4e-7,4e-6):
                    scan = np.array([center-width,center+width])
                    values = [evaluate(eta)[2][0] for eta in scan]
                    brackets = _sign_brackets(scan,values,1e-7)
                    if brackets:
                        break
            else:
                scan = np.unique(np.r_[.0001,.0005,.001,.002,.003,.004,.005,.007,.01,previous])
                values = [evaluate(eta)[2][0] for eta in scan]
                brackets = _sign_brackets(scan,values,1e-7)
            if not brackets:
                return {"method":settings.method,"error":"shared-coordinate branch not bracketed",
                        "eta_intervals":scan,"mean_node0_slopes":values}
            lo,hi = min(brackets,key=lambda interval:abs(np.mean(interval)-previous))
            eta = float(brentq(lambda gap:evaluate(gap)[2][0],lo,hi,xtol=1e-12))
            curve,row,mean = evaluate(eta)
            slopes = [point["slope"][0] for point in row["points"]]
            turn = None
            if slopes[0]*slopes[1]<0.:
                turn = (reference["node0_turn_between_scans"] if exact
                        else brentq(lambda t:curve.point(t)["slope"][0],A,B,xtol=7e-12))
            result = {**row,"eta":eta,"method":settings.method,"eta_bracket":[lo,hi],
                      "mean_node0_slopes_at_bracket":[evaluate(lo)[2][0],evaluate(hi)[2][0]],
                      "beta_gap_per_clock":row["beta_gap"]/(B-A),"mean_slope_by_integral":mean,
                      "node0_turn_between_scans":turn,"node0_endpoint_slopes":slopes,
                      "distinct_at_resolution":row["physical_spacing"]>1e-8}
            result["broad_nonlocal_guard"] = result.pop("separate")
            result["short_scan_admissible"] = bool(row["inside"] and result["distinct_at_resolution"] and turn is not None)
            if exact:
                if tau<=.004:
                    times = A+(B-A)*np.array([.5*(1.-np.sqrt(.6)),.5,.5*(1.+np.sqrt(.6))])
                    result["mean_slope_by_integral"] = np.array([5.,8.,5.])@np.array(
                        [curve.point(t)["slope"] for t in times])/18.
                b = row["points"][0]["growth"]
                physical = [_solve(rate,alpha,curve.x0,B,settings)[0].sol([A,B])
                            for rate,alpha in ((curve.r,curve.alpha),(curve.s,b))]
                logit_paths = [solve_flow(rate,alpha,curve.z0,B,settings,dense_output=True).at([A,B])
                               for rate,alpha in ((curve.r,curve.alpha),(curve.s,b))]
                result.update(physical_defects=(physical[1]-physical[0]).T,
                              logit_defects=(logit_paths[1]-logit_paths[0]).T)
            return result

        scout = run()
        if "eta" in scout:
            previous = scout["eta"]
        replays = []
        if "eta" in scout and (abs(tau-.18)<1e-8 or tau<=.001000001):
            for settings in SETTINGS:
                try:
                    replays.append(run(settings,scout))
                except FAILS as error:
                    replays.append({"method":settings.method,"error":str(error)})
        emit({"stage":"short separated fold branch","case":REBOUND._asdict(),"requested_tau":tau,
              "scout":scout,"replays":replays})


def low_rate_anchor():
    """Continue the failed fixed-horizon shots beyond the study box to locate their roots."""
    A = LOW_SEED[0]
    z0 = logit(LOW.u0)
    alpha = A*np.asarray(LOW.alpha1)
    targets = {}
    for settings in SETTINGS:
        flow = solve_flow(A*LOW.rho1,alpha,z0,1.,settings,sensitivities=True)
        target = flow.z.copy()
        previous_growth = alpha
        for i in range(1,21):
            s = LOW.rho1 + i*.0005
            if settings.method == "DOP853":
                guess = previous_growth - A*.0005*np.linalg.solve(flow.sensitivity[:,1:],flow.sensitivity[:,0])
            elif i in targets:
                guess = targets[i]
            else:
                continue
            shot = shoot_alpha(A*s,z0,target,guess,settings,alpha_bound=500*A,match_tol=8e-13)
            previous_growth,flow = shot.alpha,shot.flow
            if i in (2,10,20):
                targets[i] = shot.alpha.copy()
                emit({"stage":"fixed low-rate anchor","method":settings.method,"A":A,"raw_r":LOW.rho1,
                      "raw_s":s,"canonical_rates":[A*LOW.rho1,A*s],"canonical_base_growth":alpha,
                      "canonical_rival_growth":shot.alpha,"initial_state":LOW.u0,
                      "inside_growth_box":bool(np.max(abs(shot.alpha))<=50),
                      "logit_fit_defect":np.max(abs(shot.residual)),"condition":np.linalg.cond(flow.sensitivity[:,1:])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps",type=float,nargs="+",default=GAPS)
    parser.add_argument("--samples",type=int,default=41)
    parser.add_argument("--neighbors",type=int,default=3)
    parser.add_argument("--slower",action="store_true",help="also continue the main anchor for slower rival rates")
    parser.add_argument("--fixed-only",action="store_true")
    parser.add_argument("--pair",nargs=4,metavar=("ANCHOR","GAP","A","B"))
    parser.add_argument("--match-coordinate",type=int,choices=(0,1))
    parser.add_argument("--fold-branch",action="store_true")
    parser.add_argument("--low-rate-anchor",action="store_true",help="audit the unresolved small-rate fits at the fixed first horizon")
    parser.add_argument("--fold-spacings",type=float,nargs="+",default=(.3,.18,.06,.012,.003,.001))
    args = parser.parse_args()
    if args.low_rate_anchor:
        low_rate_anchor()
        return
    if min(args.gaps)<=0. or args.samples<19 or not 0<=args.neighbors<=4:
        parser.error("positive gaps, at least 19 samples and at most four nearby histories required")
    if args.fold_branch:
        if not all(.001<=tau<=.45 for tau in args.fold_spacings):
            parser.error("use normalized fold spacings in [.001,.45]")
        fold_branch(args.fold_spacings)
        return
    neighbors = (REBOUND._replace(name="rebound-x1-.907",u0=(.9997,.907)),
                 REBOUND._replace(name="rebound-x1-.913",u0=(.9997,.913)),
                 REBOUND._replace(name="rebound-a1--3.9",alpha1=(-25.,-3.9)),
                 REBOUND._replace(name="rebound-r-.021",rho1=.021))
    if args.pair:
        catalog = {case.name:case for case in (REBOUND,LOW,TAIL,*neighbors)}
        try:
            case = catalog[args.pair[0]]
            eta,A,B = map(float,args.pair[1:])
        except (KeyError,ValueError):
            parser.error("use a named anchor and numeric gap and clocks")
        if not (0.<A<B and 0.<case.rho1+eta and eta!=0.):
            parser.error("ordered positive clocks and distinct positive diffusion rates required")
        row = {"clocks":[A,B]}
        if args.match_coordinate is not None:
            row["coordinate"] = args.match_coordinate
        emit({"stage":"explicit replay",**replay(case,eta,row)})
        return
    if args.match_coordinate is not None:
        parser.error("--match-coordinate requires --pair")
    counts,closest,fixed_best = Counter(),None,None
    leaders = {}
    gaps = sorted(set(args.gaps))
    fixed = ((REBOUND,MAIN_SEEDS),(LOW,(LOW_SEED,)),(TAIL,(TAIL_SEED,)))

    def requested_gaps(case):
        return sorted([*gaps,*SLOWER] if args.slower and case is REBOUND else gaps)

    for case,pairs in fixed:
        for eta in requested_gaps(case):
            curve = Curve(case,eta,max(pair[1] for pair in pairs))
            for clocks in pairs:
                try:
                    row = pair_report(curve,*clocks)
                    b = row["points"][0]["growth"]
                    out = _solve(curve.s,b,curve.x0,clocks[1],SETTINGS[0])[0].sol(clocks)
                    physical_gap = (out-curve.base.sol(clocks)).T*np.sign(eta)
                    emit({"stage":"fixed horizon pair","case":curve.case._asdict(),"eta":eta,
                          "physical_defects_high_minus_low":physical_gap,**row})
                    if row["inside"] and row["separate"] and (fixed_best is None or row["beta_gap_norm"]<fixed_best[0]):
                        fixed_best = row["beta_gap_norm"],case,eta,row
                    if eta<0. and row["inside"] and row["separate"]:
                        key = "slower rival fixed-pair closest"
                        if key not in leaders or row["beta_gap_norm"]<leaders[key][0]:
                            leaders[key] = row["beta_gap_norm"],case,eta,row
                except FAILS as error:
                    counts["unresolved fixed pairs"] += 1
                    emit({"stage":"unresolved fixed","case":case._asdict(),"eta":eta,
                          "clocks":clocks,"error":str(error)})
    if not args.fixed_only:
        for case in (REBOUND,*neighbors[:args.neighbors],LOW,TAIL):
            domain = (.075,.66) if case is TAIL else (.52,2.93)
            previous = [None,None]
            for eta in requested_gaps(case):
                try:
                    curve,result = profile(case,eta,domain,args.samples)
                    seed = TAIL_SEED if case is TAIL else LOW_SEED if case is LOW else MAIN_SEEDS[1]
                    rows = [anchored_slice(curve,seed[0],seed[1] if last is None else last[1]["clocks"][1],
                                           result["turns"],node) for node,last in enumerate(previous)]
                    result["anchored_equal_coordinates"] = rows
                    counts["profiles"] += 1
                    counts["slices"] += result["accepted_equal_coordinate_slices"]
                    counts["anchored_slices"] += sum(row is not None for row in rows)
                    emit({"stage":"profile",**result})
                    for item in result["hits"]:
                        counts["candidate_hits"] += 1
                        emit({"stage":"candidate",**replay(case,eta,item,candidate=True)})
                    for item in (result["closest"],*rows):
                        if item and (closest is None or item["beta_gap_norm"]<closest[0]):
                            closest = item["beta_gap_norm"],case,eta,item
                        if item:
                            stage = "slower" if eta<0. else case.name
                            key = stage+" closest equal-coordinate slice"
                            if key not in leaders or item["beta_gap_norm"]<leaders[key][0]:
                                leaders[key] = item["beta_gap_norm"],case,eta,item
                    for node,(prior,row) in enumerate(zip(previous,rows)):
                        if prior is not None and row is not None:
                            try:
                                candidate = carry_diffusion_bracket(case,node,seed[0],prior,(eta,row))
                            except FAILS as error:
                                counts["unresolved continuity bracket"] += 1
                                emit({"stage":"unresolved continuity","case":case._asdict(),"eta":eta,"error":str(error)})
                                continue
                            if candidate is not None:
                                counts["cross_eta_brackets"] += 1
                                emit(candidate)
                    previous = [None if row is None else (eta,row) for row in rows]
                except FAILS as error:
                    counts["unresolved profiles"] += 1
                    previous = [None,None]
                    emit({"stage":"unresolved","case":case._asdict(),"eta":eta,"error":str(error)})
    emit({"stage":"summary","counts":counts})
    seen = set()
    rechecks = (("nearest equal-coordinate slice",closest),("closest fixed pair",fixed_best),
                *((key,leaders.get(key)) for key in ("slower closest equal-coordinate slice",
                    "slower rival fixed-pair closest","rebound-.02 closest equal-coordinate slice")))
    for label,item in rechecks:
        if item is not None:
            _,case,eta,row = item
            key = case,eta,*row["clocks"]
            if key not in seen:
                seen.add(key)
                emit({"stage":"near-miss replay","label":label,**replay(case,eta,row)})


if __name__ == "__main__":
    main()
