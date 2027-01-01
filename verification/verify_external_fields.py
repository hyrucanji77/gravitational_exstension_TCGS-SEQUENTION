#!/usr/bin/env python3
"""One spherical Gaussian reference, two aligned external fields.

Leading, zero-gain coefficients in a common physical chart. All examples
are synthetic. The scan is discrete, the two roots are bracketed separately.
No external packages are required. The fourth radial moment is withheld.
"""
from decimal import Decimal as D, localcontext
from math import exp, expm1, sqrt, atan, fsum, pi, cos

def check(test, explanation):
    if not test:
        raise ArithmeticError(explanation)


def eigen(y):
    # mu and mu+y mu' without a floor, beta=0.45.
    z = y + .45*y**3
    a = -expm1(-z)
    return a, a+exp(-z)*y*(1+1.35*y*y)


def coefficients(y, x):
    """Per transverse axis, axial, trace, radial fourth coefficients."""
    a,b = eigen(y)
    w = 1/sqrt(1+x*b)
    ell = (b-a)/a
    if ell*w*w < .05:
        axial = (1+ell)*w**3*fsum((-ell*w*w)**i/(2*i+3) for i in range(16))
    else:
        axial = b/(b-a)*(w-atan(w*sqrt(ell))/sqrt(ell))
    trace = w/(1+x*a)
    fourth = trace*(10-2/(1+x*a)-1/(1+x*b))
    return (trace-axial)/2, axial, trace, fourth


def differences(pair, x):
    return tuple(v-u for u,v in zip(*(coefficients(y,x) for y in pair)))


def ratio(pair, x):
    dp,dz,_,_ = differences(pair,x)
    return dz/dp


def nodes(n):
    """Gauss-Legendre on [0,1], no use of closed-form responses."""
    for i in range(n):
        z = cos(pi*(i+.75)/(n+.5))
        for _ in range(30):
            u,v = 1.,z
            for k in range(2,n+1):
                u,v = v,((2*k-1)*z*v-(k-1)*u)/k
            d = n*(z*v-u)/(z*z-1)
            if abs(v/d)<2e-16:
                break
            z -= v/d
        else:
            raise ArithmeticError("Legendre root")
        yield (1+z)/2, 1/((1-z*z)*d*d)


def angular(y,x,rule):
    # Fourier calculation. A radial fourth-moment derivative brings
    # down 10 - 2 sigma^2 |k|^2 before integration of the radial Gaussian.
    a,b = eigen(y)
    parts = []
    for z,w in rule:
        c = a+(b-a)*z**2
        h = 1+x*c
        m = w/h**1.5
        parts.append((m*a*(1-z*z)/(2*c), m*b*z*z/c, m, m*(10-3/h)))
    return tuple(map(fsum,zip(*parts)))


def verify_formula():
    rule = list(nodes(48))
    gap = 0.
    # Include an isotropic limit and a probe of the small-anisotropy code.
    for y in (.1,.2,.4,.6,1.,1.2,1.8,2.,3.,4.,5.):
        for x in (0.,.05,.14,.5,.77,1.,5.):
            m = coefficients(y,x)
            q = angular(y,x,rule)
            check(abs(2*m[0]+m[1]-m[2])<1.e-14,"trace identity")
            gap = max(gap,max(abs(p-r) for p,r in zip(m,q)))
    check(gap < 2.e-13, "angular quadrature")
    print("Closed form vs angular quadrature, max absolute gap < 2e-13")
    # Isotropic flux gives three equal variances at every smoothing width.
    for x in (.05,.5,5.):
        p,z,t,_ = coefficients(5.,x)
        check(max(abs(p-z), abs(t-(1+x)**(-1.5))) < 1e-14, "isotropic")


def precise(x):
    """High-precision sign check on the additional pair.

    For ell*w^2<0.568 the decreasing alternating series has remainder
    bounded by the first omitted term. Decimal arithmetic checks brackets.
    """
    def values(y):
        e = (-y-D('.45')*y**3).exp()
        a = 1-e
        b = a+e*y*(1+D('1.35')*y*y)
        w = 1/(1+x*b).sqrt()
        l = (b-a)/a
        p = l*w*w
        check(p<D('.568'), "series argument")
        axial = (1+l)*w**3*sum((-p)**i/(2*i+3) for i in range(160))
        check((1+l)*w**3*p**160/323<D('1e-40'), "series tail")
        return (w/(1+x*a)-axial)/2,axial
    dp,dz = (v-u for u,v in zip(values(D("1.2")),values(D(2))))
    return dz+D("1.93")*dp,dp


def two_roots():
    print("Additional pair (1.2, 2.0), target R=-1.93")
    roots = []
    with localcontext() as ctx:
        ctx.prec=55
        for a,b in [('.139','.141'),('.772','.773')]:
            lo,hi = D(a),D(b)
            u,p = precise(lo)
            v,q = precise(hi)
            check(u*v<0 and min(p,q)>D(".006"), "ambiguity bracket")
            print("bracket",a,b,"signed numerator",f"{u:.7E}",f"{v:.7E}")
            for _ in range(55):
                mid = (lo+hi)/2
                m,_ = precise(mid)
                if m*u<0:
                    hi=mid
                else:
                    lo=mid
            x = float((hi+lo)/2)
            dp,dz,dt,d4 = differences((1.2,2.),x)
            check(dp>0 and abs(dz/dp+1.93)<1e-11,"root vs closed form")
            roots.append((x,dp,dz,d4))
            print(f"x={x:.12f}  dI_perp={dp:.10f}  R={dz/dp:.9f}  dK/dI_perp={d4/dp:.9f}")
    (_,p,z,h),(_,q,w,g)=roots
    check(abs(z-w*p/q)<1.e-12 and abs(h-g*p/q)>.01, "fourth moment check")
    print(f"alpha2/alpha1 for equal second moments={p/q:.9f}")


def main():
    verify_formula()
    print("R=dI_parallel/dI_perp. 1001 log-spaced x between 0.05 and 5.")
    print("y1 y2    R(.05)     R(.50)     R(5)        min abs(dI_perp)   min step")
    for pair in [(.2,.6),(.4,1.),(1.8,3.)]:
        xx=[.05*100.**(j/1000) for j in range(1001)]
        rr=[ratio(pair,x) for x in xx]
        steps=[v-u for u,v in zip(rr,rr[1:])]
        den=[differences(pair,x)[0] for x in xx]
        check(min(steps)>0 or max(steps)<0,"sampled ratio change")
        check(min(den)>0 or max(den)<0, "sampled denominator sign")
        print(f"{pair[0]:.1f} {pair[1]:.1f}  {rr[0]:10.6f} {rr[500]:10.6f} {rr[-1]:10.6f}"
              f"   {min(map(abs,den)):.6e}    {min(map(abs,steps)):.4e}")
    turn = (1.2,2.)
    r = [ratio(turn,.05*100.**(j/1000)) for j in range(1001)]
    check(max(r)>max(r[0],r[-1]),"turning example")
    print(f"1.2 2.0  {r[0]:10.6f} {r[500]:10.6f} {r[-1]:10.6f}   turns inside sample")
    two_roots()
    print("Second-moment signal coefficient at x=.5, both fields Newtonian")
    p,z,_,_ = differences((4.,5.),.5)
    check(max(abs(p),abs(z)) < 1.e-12, "Newtonian limit")
    print("max absolute difference < 1.e-12")
    print("PASS")


if __name__ == '__main__':
    main()
