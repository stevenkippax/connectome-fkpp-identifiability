"""Check the endpoint/chord operator on prescribed piecewise-constant velocity generators."""

import argparse

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from falsify_k2_two_rho import emit

IDENTITY = np.eye(2)


def coefficients(state):
    """Unscaled K2 logit row losses and transition rates, in node order."""
    x, y = np.asarray(state).T
    p, q = x*(1-x), y*(1-y)
    return np.stack(((x-y)**2/p, (x-y)**2/q, q/p, p/q),axis=-1)


def operator(blocks):
    """Compose the exact exponential and its time integral by 2x2 interpolation."""
    p = np.broadcast_to(IDENTITY, (*blocks[0][0].shape[:-1],2,2)).copy()
    total = np.zeros_like(p)
    width = 0.
    for raw, t in blocks:
        a,b,c,d = np.moveaxis(raw,-1,0)
        q = np.stack((a+c,-c,-d,b+d),axis=-1).reshape(p.shape)
        spread = np.hypot(a+c-b-d,2*np.sqrt(c*d))
        high = (a+b+c+d+spread)/2
        low = (a*b+a*d+b*c)/high
        dt = np.asarray(t)[...,None,None]
        lo, hi = low*t, high*t
        exp_lo,exp_hi = np.exp(-lo),np.exp(-hi)
        avg_lo = np.ones_like(lo)
        np.divide(-np.expm1(-lo),lo,out=avg_lo,where=lo!=0)
        avg_hi = -np.expm1(-hi)/hi
        basis = (q-low[...,None,None]*IDENTITY)/spread[...,None,None]
        step = exp_lo[...,None,None]*IDENTITY + (exp_hi-exp_lo)[...,None,None]*basis
        mean = avg_lo[...,None,None]*IDENTITY + (avg_hi-avg_lo)[...,None,None]*basis
        total += dt*mean@p
        p = step@p
        width = width+t
    avg = total / np.asarray(width)[...,None,None]
    return np.linalg.solve(np.swapaxes(avg,-1,-2),np.swapaxes(p,-1,-2)).swapaxes(-1,-2)


def replay(blocks):
    out = []
    for method, rtol, atol in [('DOP853',1e-12,1e-14),('Radau',1e-13,1e-15)]:
        state = np.r_[IDENTITY.ravel(), np.zeros(4)]
        propagator = np.eye(4)
        for raw,t in blocks:
            a,b,c,d = raw
            gen = np.block([[np.array([[-a-c,c],[d,-b-d]]),np.zeros((2,2))],[IDENTITY,np.zeros((2,2))]])
            propagator = expm(t*gen) @ propagator
            ivp=solve_ivp(lambda time,z:(gen@z.reshape(4,2)).ravel(), (0.,t), state,
                          method=method, rtol=rtol, atol=atol)
            if not ivp.success:
                raise ArithmeticError(ivp.message)
            state = ivp.y[:,-1]
        width = sum(t for _,t in blocks)
        P,S=state[:4].reshape(2,2),state[4:].reshape(2,2)
        value=np.linalg.solve((S/width).T,P.T).T
        exact=np.linalg.solve(propagator[2:,:2].T/width,propagator[:2,:2].T).T
        out.append(dict(method=method, operator=value, norm=np.linalg.norm(value,ord=np.inf),
                        exponential_norm=np.linalg.norm(exact,ord=np.inf)))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=0)
    parser.add_argument('--blocks',type=int,default=3)
    parser.add_argument('--seed',type=int,default=20261128)
    parser.add_argument('--ordered',action='store_true',help='require both prescribed coordinates to increase across blocks')
    args=parser.parse_args()
    if args.count < 0 or not 2 <= args.blocks <= 12:
        parser.error('choose a nonnegative count and 2 to 12 blocks')
    if args.count==0:
        cases={'suggested sequence':[(2*coefficients((.85,.03)),.12),(2*coefficients((.02,.019)),1.08)],
               'general positive system':[(np.array([.5,25.,.03,24.]),.16),(np.array([2.,.002,.1,.08]),9.3)],
               'increasing prescribed states':[(coefficients(x),t) for x,t in
                                              zip(((.6,.0001),(.95,.05),(.999,.8)),(.001,.005,.7))]}
        for name,blocks in cases.items():
            emit(dict(case=name, checks=replay(blocks)))
        return
    rng=np.random.default_rng(args.seed)
    best=None
    n_excess=0
    for start in range(0,args.count,1000):
        n=min(1000,args.count-start)
        states=[1/(1+np.exp(-rng.uniform(-11.45,11.45,(n,2)))) for _ in range(args.blocks)]
        if args.ordered:
            states=list(np.sort(states,axis=0))
        durations=[10**rng.uniform(-3.,1.4,n) for _ in states]
        result=operator([(coefficients(x),t) for x,t in zip(states,durations)])
        norms=np.max(np.sum(abs(result),axis=-1),axis=-1)
        n_excess+=np.count_nonzero(norms>1+1e-8)
        j=np.argmax(norms)
        if best is None or norms[j]>best['norm']:
            best=dict(norm=norms[j],states=[x[j] for x in states],durations=[t[j] for t in durations],matrix=result[j])
    checks=replay([(coefficients(x),t) for x,t in zip(best['states'],best['durations'])])
    emit(dict(prescribed_state_sequences=args.count, blocks=args.blocks, ordered=args.ordered, seed=args.seed, excess=n_excess,
              best=best, checks=checks))


if __name__=='__main__':
    main()
