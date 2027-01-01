#!/usr/bin/env python3
"""Finite-reference transport, fixed dimensional field, zero background.

Python 3.9+, standard library and the companion verify_finite_reference.py.
Matched units L=U_*=4*pi*G=1. Here a=Lambda/L^2 and t=tau/L^2.
The exact load rho=(1-r^2)_+^6/M, M=1024/45045, has h=1/r outside.
The reference is manufactured once by pushforward at (1.25,0.7). Its
fixed radial cell masses are supplied to the inverse, with a third radius
reserved for a check. This exercises the conditional inverse. It is not
a physical source registration, a field fit or a global existence test.
"""
from math import exp, fsum, hypot, sinh, sqrt, tanh
from verify_finite_reference import inner, at, quadrature, require

M = float(inner.full[2])
EDGES = (0.3, 0.6, 0.9)


def cdf(x):
    """Fraction of the field load inside radius x."""
    if x <= 0.5:
        return at(inner.lo[2], x)/M
    return 1-at(inner.hi[2], 1-x)/M


def invert_unit(func, value, derivative=False):
    """Invert a strictly increasing function on [0,1] by bisection."""
    lo, hi = 0., 1.
    for _ in range(54):
        x = (lo+hi)/2
        v = func(x)
        if (v[0] if derivative else v) < value:
            lo = x
        else:
            hi = x
    return (lo+hi)/2


def nodes(n):
    # Composite Simpson, n panels per length unit. Match the join at r=1.
    return [(r, w*r*r, inner.potential(r)/M)
            for r, w in quadrature(0., 16., 16*n) if r]


def transport(data, a, t):
    """T is the tilted mean of the axial coordinate Z at Y=y e_3.
    Its two derivatives are covariances with -h/(2t) and
    (r^2 - 2*y*Z + 2*a*h)/(4*t^2). Compute angular moments exactly.
    """
    table = [(r, w*exp(-(r*r+2*a*h)/(4*t)), h) for r, w, h in data]

    def evaluate(y):
        norm = num = h1 = zh = z2 = q = zq = 0.
        for r, b, h in table:
            x = y*r/(2*t)
            if x == 0:
                w, ez, ez2 = b, 0., r*r/3
            else:
                w = b*sinh(x)/x
                if x < 0.04:
                    z = x*x
                    ratio = 1/3+z*(-1/45+z*(2/945-z/4725))
                else:
                    ratio = (1/tanh(x)-1/x)/x
                ez, ez2 = r*x*ratio, r*r*(1-2*ratio)
            v = w*ez
            p = r*r+2*a*h
            norm += w
            num += v
            h1 += w*h
            zh += v*h
            z2 += w*ez2
            q += w*p
            zq += v*p
        mu = num/norm
        var = z2/norm-mu*mu
        da = (mu*h1-zh)/(norm*2*t)
        dt = ((zq-mu*q)/norm-2*y*var)/(4*t*t)
        require(var > 0, "strict radial derivative")
        return mu, da, dt
    return evaluate


def fractions(T):
    require(T(1.)[0] > EDGES[-1], "unresolved support in this control")
    return [cdf(invert_unit(T, edge, True)) for edge in EDGES]


def shells(values):
    return [b-a for a, b in zip([0.]+values, values+[1.])]


def predict(data, values):
    # Recover the two preimage radii from the first two cumulative masses.
    y1, y2 = [invert_unit(cdf, v) for v in values[:2]]
    a, t = 1., 1.
    for step in range(20):
        T = transport(data, a, t)
        u, ua, ut = T(y1)
        v, va, vt = T(y2)
        r1, r2 = u-EDGES[0], v-EDGES[1]
        det = ua*vt-ut*va
        require(abs(det) > 1e-7, "degenerate two-radius response")
        err = hypot(r1, r2)
        if err < 5e-14:
            return a, t, det, step
        da, dt = (ut*r2-vt*r1)/det, (va*r1-ua*r2)/det
        f = 1.
        for _ in range(24):
            na, nt = a+f*da, t+f*dt
            if 0.3 < nt < 1.5 and na > 0:
                trial = transport(data, na, nt)
                if hypot(trial(y1)[0]-EDGES[0], trial(y2)[0]-EDGES[1]) < err:
                    break
            f /= 2
        else:
            raise AssertionError("step failure")
        a, t = na, nt
    raise AssertionError("inverse did not converge")


def derivative_check(data, a, t):
    x, eps = .38, 1e-5
    _, da, dt = transport(data, a, t)(x)
    def val(v, s):
        return transport(data, v, s)(x)[0]
    num_a = (val(a+eps, t)-val(a-eps, t))/(2*eps)
    num_t = (val(a, t+eps)-val(a, t-eps))/(2*eps)
    return max(abs(da-num_a), abs(dt-num_t))



def witness(reference, grid):
    """Two fixed kernels on one manufactured source. All inputs normalized."""
    a = 1.25
    alternate = fractions(transport(grid, a, 1.05))
    plus = shells(reference)
    minus = shells(alternate)
    # Construct one joint source on shell x transverse side before
    # applying the two registration rules. A cell in the selected half
    # keeps its own index. In the other half use the selected marginal.
    source = [[v/2 for v in row] for row in (plus, minus)]

    def register(side):
        s = source[side]
        marginal = [v/fsum(s) for v in s]
        m = [0.0]*len(s)
        for i, row in enumerate(source):
            for j, mass in enumerate(row):
                weights = ([float(k == j) for k in range(len(s))]
                           if side == i else marginal)
                require(abs(fsum(weights)-1) < 2e-14 and min(weights)>=0, "weights")
                for k, w in enumerate(weights):
                    m[k] += w*mass
        require(abs(fsum(m)-1) < 2e-14, "source mass")
        return [fsum(m[:k]) for k in range(1, len(m))]

    print("Two conservative allocations on the same manufactured source")
    for side, target, t0 in [(0, reference, .70), (1, alternate, 1.05)]:
        vals = register(side)
        require(max(abs(u-v) for u, v in zip(vals, target))<2e-14,"marginal")
        fit_a, fit_t, _, _ = predict(nodes(48), vals)
        test = abs(fractions(transport(nodes(48), fit_a, fit_t))[2]-vals[2])
        print(f"side={side} mass=1 a={fit_a:.8f} t={fit_t:.8f} check={test:.2e}")
        require(abs(fit_a-a)<1e-6 and abs(fit_t-t0)<1e-6 and test<1e-9,"allocation")
    # The two rules agree for the whole domain and under coarsening.
    print(f"Four-cell total variation={fsum(abs(u-v) for u,v in zip(plus,minus))/2:.10f}")
    require(fsum(abs(u-v) for u,v in zip(plus,minus))>.01,"distinct registrations")



def main():
    print("Manufactured source transport in matched units, zero background")
    print("a=1.25, t=0.7, h=1/r for r>=1. Reference fixed before inversion.")
    truth = transport(nodes(96), 1.25, 0.7)
    values = fractions(truth)
    identity = [cdf(y) for y in EDGES]
    print("radius      load mass    reference mass    difference")
    for x, u, v in zip(EDGES, identity, values):
        print(f"{x:4.1f}    {u:15.11f}   {v:15.11f}    {v-u:.10f}")
    s, s0 = shells(values), shells(identity)
    require(min(s+s0) > 0 and abs(sum(s)-1)<1e-14, "normalized masses")
    err = fsum(abs(x-y) for x, y in zip(s, s0))
    print(f"Self-reference discrepancy in four shell masses, L1={err:.10f}")
    require(err > 0.05, "identity reference not distinguished")
    print("panels/unit   recovered a   recovered t  sqrt(t)      det      steps")
    for n in (24, 48):
        data = nodes(n)
        a, t, det, count = predict(data, values)
        print(f"{n:6d}   {a:14.10f} {t:13.10f} {sqrt(t):.10f} {det:.5e} {count:3d}")
        require(max(abs(a-1.25),abs(t-.7)) < 1e-6, "pair recovery")
    held = abs(fractions(transport(data, a, t))[2]-values[2])
    check = derivative_check(data, a, t)
    print(f"Held-out cumulative mass error at 0.9={held:.3e}")
    print(f"Covariance derivative vs centred differences at 0.38={check:.3e}")
    require(held < 1e-9 and check < 2e-8, "held-out or derivative check")
    witness(values, nodes(96))
    print("PASS")


if __name__ == "__main__":
    main()
