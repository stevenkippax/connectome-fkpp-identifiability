"""At two fixed clocks, vary node-1 growth and refit the initial node-0 occupancy."""
import argparse

import numpy as np
from mpmath import mp
from scipy.optimize import brentq

from falsify_k2_clock_precision import _shot, finite_horizon_fits
from falsify_k2_finite_horizon_shooting import Curve, FAILS, SETTINGS, TAIL, pair_report, replay
from falsify_k2_flow import solve_flow
from falsify_k2_two_rho import emit


CLOCKS = (".15959903093343253", ".17784382728340177")
R = ".014711821433303317"
DIFFUSION_GAP = ".01"
GROWTH_ZERO = "-27.809883724857077"
OCCUPANCY_ONE = ".10235458831322918"
A, B = map(float, CLOCKS)
ETA = float(DIFFUSION_GAP)


def fit(growth, start):
    case = TAIL._replace(alpha1=(TAIL.alpha1[0], growth), u0=(start, TAIL.u0[1]))
    curve = Curve(case, ETA, B)
    return case, pair_report(curve, A, B)


def stationary_start():
    y = TAIL.u0[1]
    r, a = TAIL.rho1, TAIL.alpha1[0]
    x = brentq(lambda x: a*x*(1-x)+r*(y-x), 1e-5, .003, xtol=1e-17)
    neutral = r*(y-x)/(y*(1-y))
    return np.array([x, y]), np.array([a, neutral])


def precision_controls():
    """Refit the equal coefficient at high precision independently of binary64."""
    with mp.workdps(48):
        r = mp.mpf(R)
        s = r+mp.mpf(DIFFUSION_GAP)
        y = mp.mpf(OCCUPANCY_ONE)
        for growth, seed in (("-.5", ".00005511"), (".5", ".000053365")):
            a = tuple(map(mp.mpf, (GROWTH_ZERO, growth)))

            def difference(x):
                fitted = []
                for T in map(mp.mpf, CLOCKS):
                    b, _, _, _ = _shot((x, y), T*r, T*s, tuple(T*value for value in a), mp.mpf("1e-38"))
                    fitted.append(b[0]/T)
                return fitted[1]-fitted[0]

            dx = mp.mpf("1e-8")
            lo, hi = mp.mpf(seed)-dx, mp.mpf(seed)+dx
            if difference(lo)*difference(hi) >= 0:
                raise ArithmeticError("high-precision occupancy bracket lost its sign change")
            x = mp.findroot(difference, (lo, hi), tol=mp.mpf("1e-35"))
            if not lo < x < hi:
                raise ArithmeticError("high-precision fit left the occupancy bracket")
            case = dict(alpha1=[GROWTH_ZERO, growth], rho1=R, rho2=str(s),
                        u0=[mp.nstr(x, 42), OCCUPANCY_ONE], times=CLOCKS)
            emit(finite_horizon_fits(case, 36))


def equilibrium_response():
    """Compare the response predicted by the stationary linearization to finite fits."""
    x, alpha = stationary_start()
    r = TAIL.rho1
    s = r+ETA
    p = x*(1-x)
    jacobian = np.diag(alpha*(1-2*x)-r) + r*np.array([[0., 1.], [1., 0.]])
    eigenvalues, basis = np.linalg.eigh(jacobian)

    def ratio(T):
        return (s/r)*np.expm1(T*eigenvalues)/np.expm1((s/r)*T*eigenvalues)

    expected = ((basis*(ratio(B)-ratio(A)))@basis.T)*p[None,:]/p[:,None]
    case = TAIL._replace(u0=tuple(x))
    for step in (1e-3, 1e-4, 1e-5):
        columns = []
        for direction in np.eye(2):
            growth_differences = []
            for sign in (-1, 1):
                curve = Curve(case._replace(alpha1=tuple(alpha+sign*step*direction)), ETA, B)
                growth_differences.append(curve.point(B)["growth"]-curve.point(A)["growth"])
            columns.append((growth_differences[1]-growth_differences[0])/(2*step))
        observed = np.column_stack(columns)
        emit(dict(stage="equilibrium response", step=step, x=x, alpha=alpha, eigenvalues=eigenvalues,
                  expected=expected, observed=observed, error=np.max(abs(observed-expected)),
                  singular_values=np.linalg.svd(expected, compute_uv=False), determinant=np.linalg.det(expected)))


def growth_jacobian_control():
    """Test whether the fixed-horizon growth-fit Jacobian keeps its orientation."""
    x = np.array([.9477961523021041, .5125672965840684])
    r, s = .5766259807145465, 1.699869290246371
    first, last = 1., 1.8250840105942796
    equilibrium_growth = r*(x-x[::-1])/(x*(1-x))
    mixed_growth = np.array([-3.8779578817704667, 5.4389991415564225])
    for settings in SETTINGS:
        def evaluate(fraction):
            a = equilibrium_growth+fraction*(mixed_growth-equilibrium_growth)
            case = TAIL._replace(rho1=r, rho2=s, alpha1=tuple(a), u0=tuple(x))
            curve = Curve(case, s-r, last, settings, logit_replay=True)
            responses = []
            for t in (first, last):
                b = curve.point(t)["growth"]
                growth_jacobians = [
                    solve_flow(t*rate, t*growth, curve.z0, 1., settings, sensitivities=True).sensitivity[:, 1:]
                    for rate, growth in ((r, a), (s, b))
                ]
                responses.append(np.linalg.solve(growth_jacobians[1], growth_jacobians[0]))
            derivative = responses[1]-responses[0]
            return dict(method=settings.method, fraction=fraction, case=case._asdict(),
                        derivative=derivative, growth_jacobian_determinant=np.linalg.det(derivative),
                        **pair_report(curve, first, last))

        bracket = (.01, 1.)
        ends = [evaluate(fraction) for fraction in bracket]
        for endpoint in ends:
            emit(dict(stage="growth-Jacobian bracket", **endpoint))
        margin = "growth_jacobian_determinant"
        if ends[0][margin]*ends[1][margin] < 0:
            root = brentq(lambda fraction: evaluate(fraction)[margin], *bracket, xtol=2e-11)
            emit(dict(stage="growth-Jacobian zero", **evaluate(root)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--precision-controls", action="store_true")
    controls.add_argument("--equilibrium-response", action="store_true")
    controls.add_argument("--growth-jacobian", action="store_true")
    args = parser.parse_args()
    if args.precision_controls:
        precision_controls()
        return
    if args.equilibrium_response:
        equilibrium_response()
        return
    if args.growth_jacobian:
        growth_jacobian_control()
        return

    starts = np.geomspace(1e-5, .003, 25)
    rechecks = []
    best = {}
    x_eq, alpha_eq = stationary_start()
    neutral = alpha_eq[1]
    emit(dict(stage="stationary control", growth=neutral, start=x_eq[0]))
    prior = {}
    near_equilibrium = neutral+np.array([-.1, -.01, -.001, .001, .01, .1])
    growth_samples = np.unique(np.r_[np.arange(-16., 13., .5), TAIL.alpha1[1], near_equilibrium])
    for growth in growth_samples:
        left = None
        current = {}
        for start in starts:
            try:
                case, row = fit(growth, start)
                value = row['beta_gap'][0]
                if left is not None and left[1]*value < 0:
                    root = brentq(lambda x: fit(growth, x)[1]['beta_gap'][0], left[0], start, xtol=1e-16)
                    case, row = fit(growth, root)
                    if row['inside']:
                        gap = row['beta_gap'][1]
                        slopes = [p['slope'][0] for p in row['points']]
                        key = tuple(int(np.sign(v)) for v in slopes)
                        current.setdefault(key, []).append((growth, root, gap))
                        emit(dict(stage='fit', growth=growth, start=root, gap=gap, slopes=slopes,
                                  speeds=row['canonical_initial_speeds'], movement=row['physical_spacing'],
                                  divided_gap=gap/(growth-neutral)))
                        if growth in (-.5, .5):
                            rechecks.append((abs(gap), case, row))
                        side = int(np.sign(gap))
                        if side not in best or abs(gap) < best[side][0]:
                            best[side] = abs(gap), case, row
                left = start, value
            except FAILS:
                left = None
        for key, group in current.items():
            if len(group)==1 and len(prior.get(key, []))==1 and group[0][2]*prior[key][0][2]<0:
                emit(dict(stage='candidate sign bracket', endpoints=[prior[key][0],group[0]]))
        prior = current
    for _, case, row in [*rechecks, *best.values()]:
        emit(dict(stage="closest", **replay(case, ETA, row)))


if __name__ == '__main__':
    main()
