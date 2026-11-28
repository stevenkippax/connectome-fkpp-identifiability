"""Replay a nearly tangent first geometric return with physical Taylor IVPs."""

import argparse
from functools import lru_cache
import json

from mpmath import mp

from falsify_k2_level_precision import _velocity, taylor_flow


RHO1 = "0.1312650517428685"
RHO2_REFERENCE = "0.1785491357164557"
ALPHA_REFERENCE = ("-4.676307636654071", "2.1290599034980984")
START = ("0.0012727163835445131", "0.011617056788524831")
ENDPOINT_RHO2 = "0.13417680748488295"
ENDPOINT_ALPHA = ("-7.7625587368187405", "2.1290599034980984")
ENDPOINT_FRACTION = "0.5068031819661458"
ENDPOINT_CLOCKS = ("0.08141488698840077", "0.08142152685833147")
UNIFORM_CONTROLS = {
    "reference": ((".7", "1.4", ".8", "-1.5", "-.045"),
                  ((".402", ".047"), ("4.72", "1.23"))),
    "late": ((".04148036419903125", ".1580588082854847", ".975418790076384",
              "-.26573679158323227", ".0041160149395750205"),
             (("8.7", ".32"), ("14.82", "1.41"))),
}


def _det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _inf(v):
    return max(map(abs, v))


def _input(fraction):
    r = mp.mpf(RHO1)
    if fraction == "endpoint":
        return r, mp.mpf(ENDPOINT_RHO2), tuple(map(mp.mpf,ENDPOINT_ALPHA)), tuple(map(mp.mpf,ENDPOINT_CLOCKS))
    t = mp.mpf(fraction)
    s = r + (mp.mpf(RHO2_REFERENCE)-r)*mp.exp(-mp.mpf("5.5")*t)
    alpha = (mp.mpf(ALPHA_REFERENCE[0])*mp.exp(t), mp.mpf(ALPHA_REFERENCE[1]))
    time = mp.mpf(ENDPOINT_CLOCKS[0])-mp.mpf(".96")*(t-mp.mpf(ENDPOINT_FRACTION))
    if time <= mp.mpf(".001"):
        raise ValueError("provide a fraction with a nontrivial expected third-scan time")
    return r,s,alpha,(time,time+mp.mpf(".000004"))


def _diffusion_gap(factor):
    scale = mp.mpf(factor)
    if not 0 < scale <= 1:
        raise ValueError("the diffusion-gap factor must be in (0,1]")
    r = mp.mpf(RHO1)
    s = r + scale * (mp.mpf(RHO2_REFERENCE)-r)
    guess = mp.mpf(".726") - mp.mpf(".29")*scale
    return r, s, tuple(map(mp.mpf, ALPHA_REFERENCE)), (guess, guess+mp.mpf(".0026")*scale)


def _shot(start, r, s, a, goal):
    match = taylor_flow(start,r,a,1)

    @lru_cache(maxsize=40)
    def end(b0, b1):
        return taylor_flow(start,s,(b0,b1),1)

    def defect(b0, b1):
        return tuple(v-u for u,v in zip(match,end(b0,b1)))

    b = tuple(mp.findroot(defect,a,tol=goal**2,maxsteps=14,verify=False))
    fitted = end(*b)
    residual = _inf(defect(*b))
    if residual > goal:
        raise ArithmeticError("scan-2 shot did not converge")
    return b, match, fitted, residual


def _clocks(orbits, fields, start, goal):
    times = mp.matrix(start)
    minimum = max(mp.mpf(".001"),min(start)/3)
    upper = max(start)*2
    for step in range(16):
        u,v = [path(t) for path,t in zip(orbits,times)]
        uvel,vvel = [field(x) for field,x in zip(fields,(u,v))]
        jac = mp.matrix([[uvel[0],-vvel[0]],[uvel[1],-vvel[1]]])
        residual = mp.matrix([a-b for a,b in zip(u,v)])
        update = mp.lu_solve(jac,residual)
        if _inf(update) <= goal and _inf(residual) <= goal:
            return tuple(times), step
        trial = times-update
        if not all(minimum < t < upper for t in trial):
            raise ArithmeticError("clock Newton left the nontrivial local return")
        times = trial
    raise ArithmeticError("clock Newton did not converge")


def _inverse_node1(orbits, fields, clocks, x, goal):
    states, times = [], []
    for orbit,field,initial_time in zip(orbits,fields,clocks):
        time = initial_time
        for _ in range(15):
            state = orbit(time)
            change = (state[1]-x)/field(state)[1]
            if abs(change) <= goal:
                break
            time -= change
            if time <= 0:
                raise ArithmeticError("inverse clock left the post-scan orbit")
        else:
            raise ArithmeticError("inverse clock did not converge")
        states.append(state)
        times.append(time)
    return states[1][0]-states[0][0], tuple(times)


def initial_bound(case, digits):
    """Refit the base clock to the rival endpoint and probe equal-occupancy gaps."""
    with mp.workdps(digits+12):
        r, s = (mp.mpf(case[key]) for key in ("rho1", "rho2"))
        start, b = (tuple(map(mp.mpf, case[key])) for key in ("u0", "alpha2"))
        goal = mp.power(10, -digits+3)
        a, end, _, defect = _shot(start, s, r, b, goal)
        delta = [r/s*bi-ai for ai, bi in zip(a,b)]
        speed = [-v/(x*(1-x)) for v,x in zip(_velocity(start,s,b),start)]
        order = sorted((0,1), key=lambda i:delta[i], reverse=True)

        def callbacks(rate,growth):
            @lru_cache(maxsize=40)
            def orbit(t):
                state = taylor_flow(start,rate,growth,t)
                return tuple(state[i] for i in order)
            return orbit, lambda x:_velocity(x,rate,tuple(growth[i] for i in order))

        u, v = callbacks(r,a), callbacks(s,b)
        axis = order[1]
        samples = []
        for numerator in (() if "clocks" in case else (1,2,4,6,7)):
            fraction = mp.mpf(numerator)/8
            q = start[axis]+fraction*(end[axis]-start[axis])
            gap, times = _inverse_node1((u[0],v[0]),(u[1],v[1]),(fraction,fraction),q,goal)
            samples.append([mp.nstr(x,digits) for x in (q,gap,*times)])
        unit_ratio = r/s+max(delta)/max(speed)
        row = dict(case=case,digits=digits,alpha1=[mp.nstr(x,digits) for x in a],
                   scan2_defect=mp.nstr(defect,digits),order=order,
                   Rmax_over_Rloop=mp.nstr(unit_ratio,digits),
                   phase_samples_q_gap_uclock_vclock=samples)
        if "clocks" in case:
            orbits, fields = (u[0],v[0]), (u[1],v[1])
            clocks,_ = _clocks(orbits,fields,tuple(map(mp.mpf,case["clocks"])),goal)
            if not all(0 < t < 1 for t in clocks):
                raise ArithmeticError("early return lies outside the fitted transit")
            ux, vx = (orbit(t) for orbit,t in zip(orbits,clocks))
            error = _inf(tuple(x-y for x,y in zip(ux,vx)))
            width = (start[axis]-ux[1])/1000
            signs = [_inverse_node1(orbits,fields,clocks,ux[1]+sign*width,goal)[0]
                     for sign in (1,-1)]
            if error>goal or width<=0 or signs[0]*signs[1]>=0:
                raise ArithmeticError("early common-state return lacks a resolved phase bracket")
            row["early_return"] = dict(clocks=[mp.nstr(t,digits) for t in clocks],
                                       phase_bracket=[mp.nstr(x,digits) for x in signs],
                                       state_defect=mp.nstr(error,digits),
                                       Rmax_over_Rloop=mp.nstr(unit_ratio*clocks[0]/clocks[1],digits))
        return row


def finite_horizon_fits(case, digits):
    """Refit a fixed, distinct rival rate to each horizon using physical Taylor flows."""
    with mp.workdps(digits+12):
        r, s = (mp.mpf(case[key]) for key in ("rho1", "rho2"))
        x, alpha = (tuple(map(mp.mpf, case[key])) for key in ("u0", "alpha1"))
        first, last = map(mp.mpf, case["times"])
        if not (min(r,s) > 0 and r != s and 0 < first < last and len(x) == len(alpha) == 2):
            raise ValueError("use distinct positive rates and two ordered positive horizons")
        goal = mp.power(10,-digits+3)

        def refit(t):
            fitted, target, _, defect = _shot(x, t*r, t*s, tuple(t*a for a in alpha), goal)
            return tuple(b/t for b in fitted), target, defect

        b_first, scan2, defect2 = refit(first)
        b_last, scan3, defect3 = refit(last)
        rival3 = taylor_flow(x,s,b_first,last)
        restarted = taylor_flow(scan2,s,b_first,last-first)
        delta = tuple(v-u for u,v in zip(scan3,rival3))
        restart_error = _inf(tuple(v-y for v,y in zip(rival3,restarted)))
        if restart_error > goal:
            raise ArithmeticError("the unreset and restarted third scans disagree")
        tau = last/first-1
        growth1, growth2 = (tuple(first*v for v in a) for a in (alpha,b_first))
        low, high = sorted((first*r,first*s))
        if s < r:
            growth1, growth2 = growth2, growth1
            delta = tuple(-v for v in delta)
        velocity0 = _velocity(x,low,growth1)
        box = (mp.mpf(".001") <= low < high <= 1000 and
               max(_inf(growth1),_inf(growth2)) <= 50 and
               all(mp.mpf(".00001") <= q <= 1-mp.mpf(".00001") for q in x) and
               mp.mpf(".001") <= tau <= 1000 and mp.hypot(*velocity0) >= mp.mpf("1e-8") and
               abs(x[0]-x[1])+abs(growth1[0]-growth1[1]) >= mp.mpf("1e-8"))
        fmt = lambda value: mp.nstr(value,digits)
        vector = lambda values: [fmt(value) for value in values]
        return dict(case=case, digits=digits, normalized_box=bool(box), rival_is_lower_rate=bool(s<r),
                    normalized=dict(rho1=fmt(low),rho2=fmt(high),alpha1=vector(growth1),
                                    alpha2=vector(growth2),u0=vector(x),tau=fmt(tau)),
                    growth_at_first=vector(b_first),growth_at_last=vector(b_last),
                    scaled_growth_difference=vector(r*(v-u)/(s-r) for u,v in zip(b_first,b_last)),
                    shot_defects=vector((defect2,defect3)),third_state_delta=vector(delta),
                    third_state_norm=fmt(mp.hypot(*delta)),third_restart_defect=fmt(restart_error))


def uniform_loops(gap_text, digits, family="reference"):
    """Replay two consecutive common points on one nearly homogeneous pair."""
    with mp.workdps(digits+12):
        d = mp.mpf(gap_text)
        if not 0 < d <= mp.mpf(".25"):
            raise ValueError("use initial logit gaps in (0,.25]")
        parameters, guesses = UNIFORM_CONTROLS[family]
        r, s, q, drift, k = map(mp.mpf, parameters)
        center = mp.log(q/(1-q))
        start = tuple(1/(1+mp.exp(-center-sign*d/2)) for sign in (1, -1))
        a = tuple(drift+r*(x-start[1-i])/(x*(1-x))+sign*k*d**3
                  for i, (x, sign) in enumerate(zip(start, (1, -1))))
        goal = mp.power(10, -digits+3)
        b, u2, v2, defect = _shot(start, r, s, a, goal)
        delta = tuple(r/s*bi-ai for ai, bi in zip(a, b))
        order = sorted((0, 1), key=lambda i: delta[i], reverse=True)

        def ordered(values):
            return tuple(values[i] for i in order)

        def tail(initial, rho, growth):
            @lru_cache(maxsize=64)
            def path(t):
                return ordered(taylor_flow(initial, rho, growth, t))
            return path

        orbits = (tail(u2, r, a), tail(v2, s, b))
        fields = (lambda x: _velocity(x, r, ordered(a)), lambda x: _velocity(x, s, ordered(b)))
        scan = ordered(u2)
        scan_f = tuple(field(scan) for field in fields)
        g = tuple((y-x)/(q0*(1-q0)) for q0, x, y in zip(scan, *scan_f))
        previous_lag = mp.mpf(0)
        previous_clocks = (mp.mpf(0), mp.mpf(0))
        loops = []
        for time, correction in guesses:
            guess = mp.mpf(time)
            clocks, _ = _clocks(orbits, fields, (guess, guess+mp.mpf(correction)*d**2), goal)
            state = orbits[0](clocks[0])
            u = ordered(taylor_flow(start, r, a, 1+clocks[0]))
            v = ordered(taylor_flow(start, s, b, 1+clocks[1]))
            difference = _inf(tuple(y-x for x, y in zip(u, v)))
            width = min((scan[1]-state[1])/1000, state[1]/10000)
            signs = tuple(_inverse_node1(orbits, fields, clocks, state[1]+side*width, goal)[0]
                          for side in (1, -1))
            if difference > goal or signs[0]*signs[1] >= 0 or min(t-t0 for t,t0 in zip(clocks,previous_clocks)) <= 0:
                raise ArithmeticError("unresolved original geometric return or phase bracket")
            lag = clocks[1]-clocks[0]
            loops.append(dict(clocks=clocks, lag=lag, lag_over_squared_gap=lag/d**2,
                              incremental_lag=lag-previous_lag, phase_endpoints=signs,
                              ordered_physical_state=state, original_defect=difference))
            previous_clocks, previous_lag = clocks, lag
        t1u, t1v = loops[0]["clocks"]
        t2u, t2v = loops[1]["clocks"]
        r_new, s_new = r*t1u, s*t1v
        a_new, b_new = tuple(t1u*ai for ai in a), tuple(t1v*bi for bi in b)
        times = (t2u/t1u, t2v/t1v)
        # Reuse the first common traversal as the unit time of each field.
        # Reintegrate both normalized fields from the very same physical state.
        second_u, second_v = taylor_flow(u2,r_new,a_new,1), taylor_flow(u2,s_new,b_new,1)
        third_u, third_v = taylor_flow(u2,r_new,a_new,times[0]), taylor_flow(u2,s_new,b_new,times[0])
        scan2_residual = _inf(tuple(v-u for u,v in zip(second_u,second_v)))
        scan3_gap = tuple(v-u for u,v in zip(third_u,third_v))
        speed = mp.hypot(*_velocity(u2,r_new,a_new))
        if scan2_residual > goal or not (0 < r_new < s_new and min(times)>1):
            raise ArithmeticError("first-traversal time normalization failed")
        calibrated = dict(rho1=r_new,rho2=s_new,alpha1=a_new,alpha2=b_new,u0=u2,
                          tau=times[0]-1,original_scan2_residual=scan2_residual,third_clocks=times,
                          third_clock_difference=times[1]-times[0],third_state_gap=scan3_gap,
                          third_gap_norm=mp.hypot(*scan3_gap),initial_speed=speed,
                          initial_heterogeneity=abs(u2[0]-u2[1])+abs(a_new[0]-a_new[1]),
                          R3=mp.hypot(*scan3_gap)/(max(speed, mp.mpf("1e-6"))*min(1,times[0]-1)*(s_new-r_new)))

        # Compare the original clocks to the mean-logit expansion. The
        # logistic reference starts one unit before the elapsed return clocks.
        def mean_occupancy(elapsed):
            z = center + drift
            return (mp.log1p(mp.exp(z + drift*elapsed))-mp.log1p(mp.exp(z)))/(drift*elapsed)

        predicted = (t2u/t1u)*(mean_occupancy(t2u)-mean_occupancy(t1u))/drift
        measured = (times[1]-times[0])/((s-r)*d**2)
        mean_clock = dict(predicted=predicted, measured=measured, residual=measured-predicted)

        def decimal(value):
            if isinstance(value, dict):
                return {key:decimal(v) for key, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [decimal(v) for v in value]
            return mp.nstr(value, digits)

        return dict(logit_gap=gap_text, digits=digits, family=family, node_order=order, **decimal(dict(
            rho1=r, rho2=s, alpha1=a, alpha2=b, u0=start, scan2_defect=defect,
            ordered_delta=ordered(delta), scan2_g=g, loops=loops, calibrated=calibrated,
            mean_clock=mean_clock)))


def replay(fraction, digits, *, gap_factor=False):
    with mp.workdps(digits+12):
        r,s,a,guess = _diffusion_gap(fraction) if gap_factor else _input(fraction)
        start = tuple(map(mp.mpf,START))
        goal = mp.power(10,-digits+3)
        b, u_scan, v_scan, fit_defect = _shot(start,r,s,a,goal)
        raw_delta = tuple(r/s*beta-alpha for alpha,beta in zip(a,b))
        reflect = raw_delta[0] < 0 and raw_delta[1] < 0
        direction = -1 if reflect else 1
        order = tuple(sorted((0,1),key=lambda i: direction*raw_delta[i],reverse=True))

        def vector(x):
            return tuple(direction*x[i] for i in order)

        def state(x):
            return tuple(1-x[i] if reflect else x[i] for i in order)

        delta = vector(raw_delta)
        aa, bb = vector(a), vector(b)
        fields = (lambda x: _velocity(x,r,aa), lambda x: _velocity(x,s,bb))

        def tail(rho, alpha, initial):
            @lru_cache(maxsize=80)
            def orbit(t):
                return state(taylor_flow(initial,rho,alpha,t))
            return orbit

        orbits = (tail(r,a,u_scan),tail(s,b,v_scan))
        clocks, iterations = _clocks(orbits,fields,guess,goal)
        u = state(taylor_flow(start,r,a,1+clocks[0]))
        v = state(taylor_flow(start,s,b,1+clocks[1]))
        direct_defect = _inf(tuple(x-y for x,y in zip(u,v)))
        velocities = tuple(field(x) for field,x in zip(fields,(u,v)))
        fu,fv = velocities
        determinant = _det(fu,fv)
        scaled_det = determinant/(mp.hypot(*fu)*mp.hypot(*fv))
        phase_slope = fv[0]/fv[1]-fu[0]/fu[1]
        lag_slope = 1/fv[1]-1/fu[1]
        lag = clocks[1]-clocks[0]
        scan = state(u_scan)
        scan_velocities = tuple(field(scan) for field in fields)
        p = tuple(x*(1-x) for x in scan)
        g = tuple((v0-u0)/p0 for u0,v0,p0 in zip(*scan_velocities,p))
        w = lambda x,field: delta[1]*field[0]/(x[0]*(1-x[0]))-delta[0]*field[1]/(x[1]*(1-x[1]))
        w_scan, w_return = w(scan,scan_velocities[0]),w(u,fu)
        departure = min(_inf(tuple(x-y for x,y in zip(origin,terminal)))
                        for origin,terminal in zip((state(u_scan),state(v_scan)),(u,v)))
        half_width = min((scan[1]-u[1])/1000,abs(lag)*min(abs(fu[1]),abs(fv[1]))/16)
        if not half_width > goal:
            raise ArithmeticError("phase bracket collapsed below working precision")
        positions = (u[1]+half_width,u[1]-half_width)
        phase_points = [_inverse_node1(orbits,fields,clocks,x,goal) for x in positions]
        phases = tuple(row[0] for row in phase_points)
        brackets = tuple((phase_points[0][1][i],phase_points[1][1][i]) for i in (0,1))
        earlier_index = int(lag < 0)
        later_index = 1-earlier_index
        separation = brackets[later_index][0]-brackets[earlier_index][1]
        pre = []
        for fraction_of_clock in map(mp.mpf,(".08",".3",".65")):
            fixed = orbits[0](clocks[0]*fraction_of_clock)[1]
            phase, times = _inverse_node1(orbits,fields,tuple(t*fraction_of_clock for t in clocks),fixed,goal)
            pre.append((fixed,phase,times))
        strict = (delta[0] > delta[1] > 0 and mp.mpf("1.01") <= delta[0]/delta[1] <= mp.mpf("1.2")
                  and p[0] > p[1] and g[0] > 0 > g[1]
                  and w_scan > 0 > w_return and scaled_det < 0
                  and max(*scan_velocities[0],*scan_velocities[1],*fu,*fv) < 0
                  and min(clocks) > mp.mpf(".001") and departure > mp.mpf("1e-6")
                  and direct_defect < goal and phases[0] > goal > -goal > phases[1]
                  and all(row[1] > goal for row in pre) and separation > goal)

        def simplify(value):
            if isinstance(value,(tuple,list)):
                return [simplify(item) for item in value]
            return mp.nstr(value,digits) if isinstance(value,type(mp.mpf(1))) else value

        row = {"fraction": fraction, "digits": digits, "qualified": strict, "rho1":r,"rho2":s,
               "alpha1":a,"alpha2":b,"u0":start,"normalized_scan2":scan,"delta":delta,
               "ratio":delta[0]/delta[1],"scan2_p":p,"scan2_g":g,"scan2_W_A":w_scan,
               "scan2_defect":fit_defect,"clocks":clocks,"lag":lag,"lag_over_spacing":lag/min(clocks),
               "clock_iterations":iterations,"root_state_u":u,"root_state_v":v,"original_event_defect":direct_defect,
               "phase_coordinate_bracket":positions,"phase_signed_endpoints":phases,"clock_brackets":brackets,
               "disjoint_clock_margin":separation,"pre_return_probes":pre,"departure_inf":departure,
               "physical_velocities":velocities,"return_W_A":w_return,
               "scaled_det":scaled_det,"clock_jacobian_determinant":-determinant,
               "phase_slope":phase_slope,"lag_spatial_derivative":lag_slope}
        if gap_factor:
            base, rival = scan_velocities
            jump = tuple(v0-u0 for u0,v0 in zip(base,rival))
            coefficients = tuple(beta-alpha for alpha,beta in zip(aa,bb))
            derivative_on_base = tuple(
                (coefficients[i]*(1-2*scan[i])-(s-r))*base[i]+(s-r)*base[1-i] for i in (0,1))
            jump_norm = mp.hypot(*jump)
            row.update(diffusion_gap_factor=fraction, scan2_physical_velocities=scan_velocities,
                       scan2_physical_jump=jump, jump_norm=jump_norm,
                       contact_determinant=_det(base,derivative_on_base),
                       lag_over_diffusion_gap=lag/(s-r), lag_over_jump=lag/jump_norm,
                       lag_over_squared_jump=lag/jump_norm**2)
        return {key:simplify(value) for key,value in row.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fractions",nargs="+",help="endpoint and/or exact ray fractions")
    modes.add_argument("--gap-factors",nargs="+",help="shrink only s-r on the second-pocket reference")
    modes.add_argument("--leg-case",help="decimal JSON with rho1,rho2,u0 and alpha2; optional clocks seed an early return")
    modes.add_argument("--finite-horizon-case",help="decimal JSON with rho1,rho2,alpha1,u0 and two elapsed times")
    modes.add_argument("--uniform-gaps",nargs="+",help="initial logit gaps for the fixed-rate, two-return control")
    parser.add_argument("--uniform-family",choices=UNIFORM_CONTROLS,default="reference",
                        help="double-return family for --uniform-gaps")
    parser.add_argument("--digits",type=int,nargs="+",default=(32,48))
    args = parser.parse_args()
    if any(digits < 28 or digits > 100 for digits in args.digits):
        parser.error("use 28–100 requested decimal digits")
    if args.finite_horizon_case:
        case = json.loads(args.finite_horizon_case,parse_float=str)
        for digits in args.digits:
            print(json.dumps(finite_horizon_fits(case,digits)),flush=True)
        return
    if args.leg_case:
        case = json.loads(args.leg_case,parse_float=str)
        for digits in args.digits:
            print(json.dumps(initial_bound(case,digits)),flush=True)
        return
    if args.uniform_gaps:
        for gap in args.uniform_gaps:
            for digits in args.digits:
                print(json.dumps(uniform_loops(gap,digits,args.uniform_family)),flush=True)
        return
    for fraction in args.gap_factors or args.fractions or ("endpoint",):
        results = []
        for digits in args.digits:
            try:
                row = replay(fraction,digits,gap_factor=bool(args.gap_factors))
            except (ValueError,ArithmeticError,ZeroDivisionError) as exc:
                row = {"fraction":fraction,"digits":digits,"error":str(exc),"qualified":False}
            print(json.dumps(row),flush=True)
            results.append(row)
        if len(results) > 1 and all(row.get("qualified") for row in results):
            with mp.workdps(max(args.digits)+4):
                difference = max(abs(mp.mpf(row["lag"])-mp.mpf(results[0]["lag"])) for row in results[1:])
            print(json.dumps({"fraction":fraction,"cross_precision_lag_difference":mp.nstr(difference,12)}),flush=True)


if __name__ == "__main__":
    main()
