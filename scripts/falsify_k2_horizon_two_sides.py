"""Search intersections of earlier and later horizon-response arcs on one orbit."""

import argparse
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

from falsify_k2_cases import AttackCase
from falsify_k2_flow import NumericalError, f_and_jacobian, logit, sigmoid, solve_flow
from falsify_k2_initial_clock_operator import AUTO, FAILS, barrier_designs
from falsify_k2_lag_sign import SETTINGS
from falsify_k2_two_rho import emit


EYE = np.eye(2)
L = np.array([[1.,-1.],[-1.,1.]])
CONTROLS = (
    AttackCase("rebound-.2",.2,.201,(-25.,-4.),(.9997,.91),2.),
    AttackCase("rebound-.02",.02,.021,(-25.,-4.),(.9997,.91),2.),
    AttackCase("tied-variance-flip",.05,.051,(-5.02214181599426,-12.538030646000728),(.999,.85),2.),
    AttackCase("variance-flip-high-lambda",.9093681432957165,.9103681432957165,
               (-15.13480614981772,14.357632130780372),(.9996647327247125,.9999898194435491),2.),
    AttackCase("variance-flip-near-contact",.0015000000000000007,.0025000000000000005,
               (-9.023454925382604,-8.995415605647876),(.9997026353970307,.9998909739537403),2.),
    AttackCase("high-wall-speed-tie",.8,.801,(-7.99407564136472,0.),(.95,.995),2.),
    AttackCase("almost-homogeneous-on-wall",.012,.013,(-2.52,-2.53),(.0020,.0019),2.),
)


def solve_matrices(rhs, bounds, settings):
    result = solve_ivp(rhs,bounds,np.zeros(12),method=settings.method,
                       rtol=settings.rtol,atol=settings.atol,dense_output=True)
    if not result.success:
        raise NumericalError(result.message)
    return result.sol


def arc_pair(center, limit, generator, settings):
    def before(t, state):
        A = generator(t)
        V, _, _ = state.reshape(3,2,2)
        return np.r_[(-(V+EYE)@A).ravel(), (-V-EYE).ravel(), V.ravel()]

    def after(t, state):
        A = generator(t)
        V,K,E = state.reshape(3,2,2)
        return np.r_[(A@(V+EYE)).ravel(),(A@K+EYE).ravel(),(A@E+V).ravel()]

    earlier = solve_matrices(before,(center,center-limit[0]),settings)
    later = solve_matrices(after,(center,center+limit[1]),settings)
    return earlier,later


def evaluate_arc(duration, center, propagator, w_center, *, earlier):
    sign = -1 if earlier else 1
    V,K,E = propagator(center+sign*duration).reshape(3,2,2)
    K_scaled = K/duration
    if np.linalg.cond(K_scaled)>1e7:
        raise NumericalError("ill-conditioned arc growth sensitivity")
    shift = np.linalg.solve(K_scaled,E@w_center/duration)
    h = w_center+shift
    # V=U-I. Keep the cancellation at a small duration in E and V.
    correction = -E-duration*V if earlier else duration*V-E
    derivative = np.linalg.solve(K_scaled,correction@h/duration)/duration
    return shift, derivative


def duration_bounds(case, center):
    r = case.rho1
    growth = max(map(abs,case.alpha1))
    limit = min(1000./r,50./growth if growth else np.inf)
    left_floor = .001/r
    left_cap = min(center,limit)
    return np.array([left_floor,.001*left_floor]), np.array([left_cap,min(case.tau-center,1000.*left_cap)])


def model_at(case, settings, *, physical=False):
    r, a = case.rho1,np.asarray(case.alpha1)
    if not physical:
        flow = solve_flow(r,a,logit(case.u0),case.tau,settings,dense_output=True)
        def values(t):
            x = flow.at(t)
            f,J = f_and_jacobian(x)
            return sigmoid(x),r*f-a,-r*J,x
        return values

    def rhs(_, x):
        return a*x*(1.-x)-r*(L@x)

    sol = solve_ivp(rhs,(0.,case.tau),case.u0,method=settings.method,
                    rtol=settings.rtol,atol=settings.atol,dense_output=True)
    if not sol.success:
        raise NumericalError(sol.message)

    def values(t):
        x = sol.sol(t)
        p = x*(1.-x)
        if min(p)<1e-9:
            raise NumericalError("physical occupancy below replay floor")
        w = r*(L@x)/p-a
        offdiag = r*p[::-1]/p
        return x,w,np.array([[-offdiag[0]-r*(x[0]-x[1])**2/p[0],offdiag[0]],
                             [offdiag[1],-offdiag[1]-r*(x[0]-x[1])**2/p[1]]]),logit(x)
    return values


def arc_data(case, center, values, settings):
    floor, cap = duration_bounds(case,center)
    if np.any(cap<=floor):
        raise ValueError("no positive in-box durations on both sides")
    w = values(center)[1]
    left,right = arc_pair(center,cap,lambda t:values(t)[2],settings)
    def pre(d):
        return evaluate_arc(d,center,left,w,earlier=True)

    def post(d):
        return evaluate_arc(d,center,right,w,earlier=False)

    def measures(lengths):
        x,v1 = pre(lengths[0])
        y,v2 = post(lengths[1])
        return x,y,v1,v2
    return floor,cap,w,measures,pre,post


def local_refine(case, center, w, floor, cap, measures, seed):
    scale = max(np.linalg.norm(w),1e-10)
    def fun(v):
        earlier,later,_,_ = measures(v)
        return (earlier-later)/scale
    def jac(v):
        _,_,dx,dy = measures(v)
        return np.column_stack((dx,-dy))/scale
    fit = least_squares(fun,seed,jac=jac,bounds=(floor,cap),
                        gtol=2e-13,ftol=2e-13,xtol=2e-13,max_nfev=30)
    x,y,dx,dy = measures(fit.x)
    gap = np.linalg.norm(x-y)
    move = max(np.linalg.norm(x),np.linalg.norm(y))
    transverse = np.linalg.det(np.column_stack((dx,dy)))
    d1,d2 = fit.x
    return {"case":case._asdict(),"center":center,"durations":fit.x,"times":[center-d1,center,center+d2],
            "w_center":w,"pre":w+x,"post":w+y,"pre_shift":x,"post_shift":y,"gap":gap,
            "relative_to_w":gap/scale,"gap_over_arc_motion":gap/max(move,1e-14),
            "arc_motion_over_w":move/scale,"canonical_rho":case.rho1*d1,
            "canonical_alpha":np.asarray(case.alpha1)*d1,
            "canonical_tau":d2/d1,"ratio_post_pre":d2/d1,"determinant":transverse,"derivatives":[dx,dy],
            "transverse_signed_sine":transverse/max(np.linalg.norm(dx)*np.linalg.norm(dy),1e-30),
            "internal":bool(np.all(fit.x-floor>1e-5)&np.all(cap-fit.x>1e-5)),
            "floor":floor,"cap":cap,"least_squares_evals":fit.nfev}


def crossing_seeds(X,Y,a,b):
    dx,dy = np.diff(X,axis=0)[:,None,:],np.diff(Y,axis=0)[None,:,:]
    diff = Y[None,:-1,:]-X[:-1,None,:]
    cross = lambda u,v:u[...,0]*v[...,1]-u[...,1]*v[...,0]
    det = cross(dx,dy)
    valid = abs(det)>1e-20
    t = cross(diff,dy)/np.where(valid,det,1.)
    s = cross(diff,dx)/np.where(valid,det,1.)
    for i,j in zip(*np.nonzero(valid&(t>=0)&(t<=1)&(s>=0)&(s<=1))):
        yield np.array([a[i]+t[i,j]*(a[i+1]-a[i]), b[j]+s[i,j]*(b[j+1]-b[j])])


def projected_crossings(pre, post, durations, projected=None):
    # Match one coordinate on each chronological monotone segment; then
    # bracket the remaining signed difference on the shared coordinate range.
    for coord in (0,1):
        other = 1-coord
        streams = []
        for curve, times in zip((pre,post),durations):
            rates = [curve(t)[1][coord] for t in times]
            turns = [brentq(lambda t:curve(t)[1][coord],l,r,xtol=1e-12)
                     for l,r,p,q in zip(times[:-1],times[1:],rates[:-1],rates[1:]) if p*q<0]
            points = sorted(set([times[0],*turns,times[-1]]))
            streams.append([(l,r,curve(l)[0][coord],curve(r)[0][coord])
                            for l,r in zip(points[:-1],points[1:])])
        for m in streams[0]:
            for n in streams[1]:
                low,high = max(min(m[2:]),min(n[2:])),min(max(m[2:]),max(n[2:]))
                if high-low<1e-11:
                    continue

                def residual(q):
                    lengths = [brentq(lambda t:curve(t)[0][coord]-q,p[0],p[1],xtol=1e-12)
                               for curve,p in zip((pre,post),(m,n))]
                    x = pre(lengths[0])[0][other]
                    y = post(lengths[1])[0][other]
                    return x-y,np.array(lengths)

                if projected is not None and coord==0 and low<projected[0]<high and m[2]<m[3] and n[2]<n[3]:
                    residual_value,lengths = residual(projected[0])
                    projected[1].append((float(residual_value),lengths))
                grid = np.linspace(low+1e-8*(high-low),high-1e-8*(high-low),15)
                marks = [residual(q)[0] for q in grid]
                for l,r,p,q in zip(grid[:-1],grid[1:],marks[:-1],marks[1:]):
                    if p*q<0 and min(abs(p),abs(q))>1e-11:
                        root = brentq(lambda v:residual(v)[0],l,r,xtol=1e-12)
                        yield residual(root)[1],{"coordinate":coord,"equal_value_bracket":[l,r],
                                                "signed_residual_bracket":[p,q]}


def scout(case, centers, sample_count, center_window, projection_level):
    values = model_at(case,AUTO)
    center_floor = .001/case.rho1
    if case.tau<=1.001*center_floor:
        raise ValueError("no center fits both normalized rate floors")
    settings = SETTINGS[0]
    rows, projected_rows = [], []
    lower,upper = center_floor,case.tau-.001*center_floor
    if center_window is not None:
        lower,upper = max(lower,center_window[0]),min(upper,center_window[1])
    if upper<=lower:
        raise ValueError("center range has no feasible overlap")
    for center in np.linspace(lower,upper,centers+2)[1:-1]:
        floor, cap, w, measures, pre, post = arc_data(case,center,values,settings)
        if min(w)<=1e-9:
            continue
        durations = [np.unique(np.r_[np.geomspace(lo,hi,sample_count),np.linspace(lo,hi,sample_count)])
                     for lo,hi in zip(floor,cap)]
        # The very short later limit is lawful, but cannot by itself win the
        # separate nonlocal score or establish an intersection.
        X = np.asarray([pre(d)[0] for d in durations[0]])
        Y = np.asarray([post(d)[0] for d in durations[1]])
        differences = np.linalg.norm(X[:,None,:]-Y[None,:,:],axis=2)
        moved = np.maximum(np.linalg.norm(X,axis=1)[:,None],np.linalg.norm(Y,axis=1)[None,:])
        metric = differences/np.maximum(moved,1e-14)
        seeds = [(d,None) for d in crossing_seeds(X,Y,*durations)]
        if np.min(metric)<.3 or projection_level is not None:
            projected = (projection_level,[]) if projection_level is not None else None
            seeds.extend(projected_crossings(pre,post,durations,projected))
            if projected is not None:
                for residual,d in projected[1]:
                    state = values(center-d[0])[0]
                    if min(np.minimum(state,1.-state))>=1e-5 and .001<=d[1]/d[0]<=1000.:
                        projected_rows.append({"center":center,"durations":d,"residual":residual})
        ratio = durations[1][None,:]/durations[0][:,None]
        in_box = (ratio>=.001)&(ratio<=1000.)
        if not np.any(in_box):
            continue
        i,j = np.unravel_index(np.argmin(np.where(in_box,metric,np.inf)),metric.shape)
        seeds.append((np.array([durations[0][i],durations[1][j]]),None))
        real = in_box&(np.minimum(durations[0][:,None],durations[1][None,:])>=.05)
        if np.any(real):
            i,j = np.unravel_index(np.argmin(np.where(real,metric,np.inf)),metric.shape)
            seeds.append((np.array([durations[0][i],durations[1][j]]),None))
        for seed,bracket in seeds:
            start_state = values(center-seed[0])[0]
            if np.min(np.minimum(start_state,1.-start_state))<1e-5:
                continue
            row = local_refine(case,center,w,floor,cap,measures,seed)
            row["projection_sign_bracket"] = bracket
            a,c,b = row["times"]
            x,w_at_a,_,_ = values(a)
            row["occupancies_at_times"] = [x,values(c)[0],values(b)[0]]
            row["valid"] = bool(np.min(np.minimum(x,1.-x))>=1e-5 and min(w_at_a)>1e-9
                                and .001<=row["ratio_post_pre"]<=1000.)
            rows.append(row)
    return rows, projected_rows


def replay(scout_row, settings):
    case = AttackCase(**scout_row["case"])
    center = scout_row["center"]
    values = model_at(case,settings)
    floor,cap,w,measures,_,_ = arc_data(case,center,values,settings)
    row = local_refine(case,center,w,floor,cap,measures,scout_row["durations"])
    left,c,right = row["times"]
    w_a = values(left)[1]
    x_a,x_c = values(left)[0],values(c)[0]
    r = case.rho1
    a = np.asarray(case.alpha1)
    physical_values = model_at(case,settings,physical=True)
    checks, physical_checks = [], []
    for start, length in ((left,c-left),(c,right-c)):
        x0 = values(start)[0]
        if start == left and np.min(np.minimum(x0,1.-x0))<1e-5:
            raise NumericalError("canonical initial state outside initial box")
        fresh = solve_flow(r*length,a*length,values(start)[3],1.,settings,sensitivities=True)
        w_end = r*f_and_jacobian(fresh.z)[0]-a
        checks.append(np.linalg.solve(fresh.sensitivity[:,1:],w_end))
        try:
            x0_phys = physical_values(start)[0]
        except NumericalError:
            continue

        def rhs(_, y):
            x,K = y[:2],y[2:].reshape(2,2)
            p = x*(1.-x)
            J = np.diag(a*(1.-2.*x))-r*L
            return np.r_[a*p-r*(L@x),(J@K+np.diag(p)).ravel()]

        independent = solve_ivp(rhs,(0.,length),np.r_[x0_phys,np.zeros(4)],method=settings.method,
                                rtol=settings.rtol,atol=settings.atol)
        if not independent.success:
            raise NumericalError(independent.message)
        xt = independent.y[:2,-1]
        pt = xt*(1.-xt)
        if min(pt) < 1e-9:
            continue
        K = independent.y[2:,-1].reshape(2,2)/pt[:,None]
        wt = r*(L@xt)/pt-a
        physical_checks.append(np.linalg.solve(K/length,wt))
    row.update({"method":settings.method,"origins":[x_a,x_c],"w_at_a":w_a,
                "independently_restarted_pre_post":checks,"restarted_gap":np.linalg.norm(checks[0]-checks[1]),
                "restart_defect":max(np.linalg.norm(q-v) for q,v in zip(checks,(row["pre"],row["post"]))),
                "physical_pre_post":physical_checks,
                "physical_gap":np.linalg.norm(physical_checks[0]-physical_checks[1]) if len(physical_checks)==2 else None,
                "physical_restart_defect":max(np.linalg.norm(q-v) for q,v in zip(physical_checks,(row["pre"],row["post"])))
                    if len(physical_checks)==2 else None})
    return row


def replay_projection(case, row, level, settings):
    center = row["center"]
    values = model_at(case,settings)
    floor,cap,w,_,pre,post = arc_data(case,center,values,settings)
    durations = [brentq(lambda t:curve(t)[0][0]-level,max(lo,.98*d),min(hi,1.02*d),xtol=1e-12)
                 for d,curve,lo,hi in zip(row["durations"],(pre,post),floor,cap)]
    x,dx = pre(durations[0])
    y,dy = post(durations[1])
    emit({"stage":"projected-match-replay","case":case._asdict(),"method":settings.method,
          "center":center,"durations":durations,"w_center":w,"pre_shift":x,"post_shift":y,
          "residual":x[1]-y[1],"actual_determinant":np.linalg.det(np.column_stack((dx,dy))),
          "projected_residual_slope":dx[1]/dx[0]-dy[1]/dy[0]})


def rebound_variants(seed, count):
    rng = np.random.default_rng(seed)
    for i in range(count):
        r = .02*np.exp(rng.uniform(-1.0,1.4))
        a = (-25.*np.exp(rng.uniform(-.15,.13)),-4.*np.exp(rng.uniform(-.45,.45)))
        x = (1.-.0003*np.exp(rng.uniform(-1.,1.)),rng.uniform(.86,.96))
        yield AttackCase(f"rebound-variant-{i:03d}",r,r+.001,a,x,2.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",default=[],help="exact original AttackCase JSON; tau is total path horizon")
    parser.add_argument("--count",default=0,type=int,help="additional seeded declining designs")
    parser.add_argument("--centers",default=9,type=int)
    parser.add_argument("--center-window",nargs=2,type=float)
    parser.add_argument("--projection-level",type=float,help="track this common component-0 shift on increasing arcs")
    parser.add_argument("--rebound-variants",type=int,default=0)
    parser.add_argument("--samples",default=24,type=int)
    parser.add_argument("--seed",default=20261231,type=int)
    args = parser.parse_args()
    cases = [AttackCase(**json.loads(s)) for s in args.case] if args.case else list(CONTROLS)
    cases.extend(barrier_designs(args.seed,args.count))
    cases.extend(rebound_variants(args.seed,args.rebound_variants))
    rows, transverse, projections = [], [], []
    for case in cases:
        try:
            candidates, projected = scout(case,args.centers,args.samples,args.center_window,args.projection_level)
        except FAILS as error:
            emit({"stage":"error","case":case._asdict(),"error":str(error)})
            continue
        eligible = [row for row in candidates if row["valid"]]
        best = min(eligible,key=lambda row:row["gap_over_arc_motion"],default=None)
        roots = [row for row in eligible if row["internal"] and row["relative_to_w"]<1e-9
                 and row["gap_over_arc_motion"]<1e-5 and row["arc_motion_over_w"]>1e-6
                 and abs(row["transverse_signed_sine"])>1e-4]
        emit({"stage":"scout","case":case._asdict(),"eligible":len(eligible),"transverse_roots":len(roots),"best":best})
        if projected:
            projections.append((case,min(projected,key=lambda q:abs(q["residual"]))))
            emit({"stage":"projected-match-range","case":case._asdict(),"level":args.projection_level,
                  "count":len(projected),"minimum":min(projected,key=lambda q:q["residual"]),
                  "maximum":max(projected,key=lambda q:q["residual"])})
        rows.extend(eligible)
        transverse.extend(roots)
        for found in roots[:3]:
            emit({"stage":"crossing-candidate","row":found})
    for case, point in sorted(projections,key=lambda p:abs(p[1]["residual"]))[:2]:
        for settings in SETTINGS:
            try:
                replay_projection(case,point,args.projection_level,settings)
            except FAILS as error:
                emit({"stage":"projected-match-replay-error","case":case._asdict(),"method":settings.method,
                      "error":str(error)})
    if not rows:
        return
    key = lambda q:q["gap_over_arc_motion"]
    finalists = sorted(transverse,key=key)[:4]+[min(rows,key=key)]
    for subset in ([row for row in rows if min(row["durations"])>=.05],
                   [row for row in rows if row["internal"] and row["arc_motion_over_w"]>1e-6]):
        if subset:
            finalists.append(min(subset,key=key))
    seen = set()
    for candidate in finalists:
        signature = (candidate["case"]["name"],candidate["center"],*candidate["durations"])
        if signature in seen:
            continue
        seen.add(signature)
        for settings in SETTINGS:
            try:
                emit({"stage":"replay","data":replay(candidate,settings)})
            except FAILS as error:
                emit({"stage":"replay-error","case":candidate["case"],"method":settings.method,"error":str(error)})


if __name__=="__main__":
    main()
