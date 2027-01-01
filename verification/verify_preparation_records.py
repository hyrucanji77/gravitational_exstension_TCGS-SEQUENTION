#!/usr/bin/env python3
"""Manufactured Shadow responses, exact zero-gain coefficients and transfer.

No external packages. The limiting coefficient test uses matched units
4*pi*G=1 and f=(1-r^2)_+^6. The two-field control imports the companion
radial solver and uses G/D=1 with finite masses 1 and 2. A separate test
checks transfer of dimensionless lengths across objects.
"""
from math import exp, fsum, pi, sqrt, sinh
from fractions import Fraction as Q


def check(test, message):
    if not test:
        raise ArithmeticError(message)


def nodes(n):
    """Gauss-Legendre rule on [0,1] via Newton iteration."""
    from math import cos
    for j in range(n):
        x = cos(pi*(j+.75)/(n+.5))
        for _ in range(30):
            a, b = 1., x
            for k in range(2, n+1):
                a, b = b, ((2*k-1)*x*b-(k-1)*a)/k
            der = n*(x*b-a)/(x*x-1)
            if abs(b/der) < 2e-16:
                break
            x -= b/der
        else:
            raise ArithmeticError("Legendre roots")
        yield (1+x)/2, 1/((1-x*x)*der**2)


def f(r):
    return (1-r*r)**6


def df(r):
    return -12*r*(1-r*r)**5


def lap(r):
    return -36*(1-r*r)**5+120*r*r*(1-r*r)**4


def dlap(r):
    return 600*r*(1-r*r)**4-960*r**3*(1-r*r)**3


def records(q, alpha, tau):
    """Forward, via polar Gaussian convolution over the source ball."""
    def d(x):
        def integrand(s):
            z = x*s/(2*tau)
            return s*s*f(s)*exp(-(x*x+s*s)/(4*tau))*sinh(z)/z
        return alpha*fsum(w*integrand(s) for s, w in q)/(2*sqrt(pi)*tau**1.5)

    def cumulative(r):
        # Integral of c over B_r = 4*pi*r^2*f(r)*psi'(r).
        return 4*pi*f(r)*r**3*fsum(w*t*t*d(t*r) for t, w in q)

    return [cumulative(r) for r, _ in q]


def invert(q, loads):
    """Use the measured cumulative response and radial integration by parts."""
    # I0 = -int grad f . grad psi, I1 = int grad Delta f . grad psi
    values = [(r, w*y/f(r)) for (r, w), y in zip(q, loads)]
    i0 = -fsum(df(r)*w for r, w in values)
    i1 = fsum(dlap(r)*w for r, w in values)
    measured = i1/i0
    upper = fsum(w*r*r*df(r)**2 for r, w in q)/fsum(w*r*r*f(r)**2 for r, w in q)
    check(0 < measured < upper, "record out of range")

    # Independent evaluation with the half-line reflected heat kernel.
    def shape(tau):
        def heat(r):
            return fsum(w*s*f(s)*(exp(-(r-s)**2/(4*tau))-exp(-(r+s)**2/(4*tau)))
                        for s, w in q)/(r*sqrt(4*pi*tau))
        g = [(r, 4*pi*r*r*w*heat(r)) for r, w in q]
        c = fsum(w*f(r) for r, w in g)
        return -fsum(w*lap(r) for r, w in g)/c, c

    lo, hi = .01, 2.
    check(shape(lo)[0] > measured > shape(hi)[0], "bracketing")
    for _ in range(48):
        mid = .5*(lo+hi)
        if shape(mid)[0] > measured:
            lo = mid
        else:
            hi = mid
    tau = .5*(lo+hi)
    return i0/shape(tau)[1], tau, measured, upper


def across():
    """Algebraic controls with G=1. Inputs are constructed in matched units."""
    def source(m, acc, D, b, zeta, selector, nu):
        product = D*b*zeta
        length2 = m/acc/product
        a = selector/length2
        theta = nu*a
        C = theta/product
        return C, m*C/acc, theta/a

    one = source(Q(3), Q(2), Q(6,5), Q(7,4), Q(3,2), Q(5), Q(1,4))
    two = source(Q(12), Q(2), Q(5,4), Q(1,3), Q(2), Q(5), Q(1,4))
    bad = source(Q(12), Q(2), Q(5,4), Q(1,3), Q(2), Q(10), Q(1,8))
    changed = source(Q(12), Q(8), Q(5,4), Q(1,3), Q(2), Q(5), Q(1,4))
    check(one[1:] == two[1:] == changed[1:], "common parameters")
    check(4*two[0] == one[0] == changed[0], "acceleration scale")
    check(two[:2] == bad[:2] and two[2] != bad[2], "width false positive")
    print("Mass x4, fixed a*: C2/C1 =", two[0]/one[0])
    print("Mass x4, a* x4: C2/C1 =", changed[0]/one[0])
    print("Same tau, doubled Lambda: nu2/nu1 =", bad[2]/one[2], "pair rejected")


def finite_comparison():
    """Two complete synthetic fields with independently fixed homology.
    The inverse uses only their measured masses and radial profiles.
    """
    from bisect import bisect_left
    from math import comb
    from verify_finite_amplitude import Discretization, R

    coeff = [(-1)**j*comb(6,j)/(3+2*j) for j in range(7)]
    def cdf(r):
        if r >= R:
            return 1.
        x = r/R
        return min(1., fsum(c*x**(3+2*j) for j,c in enumerate(coeff))/fsum(coeff))

    def make_records(n):
        forward = Discretization(n, cdf=cdf)
        return [forward.solve(1.25*t)[0] for t in (1.,2.)]

    def measured(t, fine, coarse):
        # Form the normalized load from each of the two forward solutions.
        m = [0.]+[a+(a-b)/3 for a,b in zip(fine[1::2],coarse)]
        n = len(m)-1
        dx = R/n
        r = [i*dx for i in range(4*n+1)]
        # Integrate the radial field using one-sided or centered Simpson.
        field = [0.]+[m[j]/r[j]**2 for j in range(1,n+1)]
        h = [0.]*n+[1/s for s in r[n:]]
        h[n-1] = h[n]+dx*(5*field[n-1]+8*field[n]-1/r[n+1]**2)/12
        for j in range(n-2,-1,-1):
            h[j] = h[j+2]+dx*(field[j]+4*field[j+1]+field[j+2])/3

        def quantile(q):
            j = bisect_left(m,q)
            # Local cubic interpolation of the cumulative fraction.
            a,b,c,d = m[j-2:j+2]
            lo,hi=0.,1.
            for _ in range(53):
                z=.5*(lo+hi)
                y = (b+z*(c-b)+z*(z-1)*(d-2*c+b)/2
                     +(z-1)*z*(z-2)*(d-3*c+3*b-a)/6)
                if y < q:
                    lo=z
                else:
                    hi=z
            return (j-1+z)*dx

        radii=[quantile(q) for q in (.2,.8,.5)]
        def transported(a, tau):
            # Independent reflected kernel at trial width, with true t
            # from total mass and no knowledge of the reference profile.
            weights = [s*exp(-a*t*u/(2*tau)) for s,u in zip(r,h)]
            weights[-1] *= .5
            vals = []
            for y in radii:
                num,den=[],[]
                for s,w in zip(r,weights):
                    v = exp(-(s-y)**2/(4*tau))
                    u = exp(-(s+y)**2/(4*tau))
                    den.append(w*(v-u))
                    num.append(s*w*(v+u))
                vals.append(fsum(num)/fsum(den)-2*tau/y)
            return vals
        return transported

    def solve_pair(one,two):
        def match(a,tau):
            return [x-y for x,y in zip(one(a,tau),two(a,tau))]
        a,tau = 1.,.8
        for i in range(12):
            u,v,w = match(a,tau)
            d=1.e-5
            def diff(l,r):
                return [(x-y)/(2*d) for x,y in zip(l,r)]
            A,C,_ = diff(match(a+d,tau),match(a-d,tau))
            B,D,_ = diff(match(a,tau+d),match(a,tau-d))
            det=A*D-B*C
            check(abs(det)>1.e-6, "quantile derivative")
            if max(abs(u),abs(v)) < 1.e-12:
                break
            a,tau=a-(D*u-B*v)/det,tau-(A*v-C*u)/det
            check(min(a,tau)>0,"positive iterates")
        check(max(abs(u),abs(v)) < 1.e-12, "recovery residual")
        return a,tau,w,det

    print("Two finite masses 1,2; match .20 and .80 quantiles, hold out .50.")
    print("fine N    alpha        tau        held-out radius gap   determinant")
    coarse=make_records(96)
    for n in (192,384):
        fine=make_records(n)
        op=[measured(t,high,low) for t,high,low in zip((1.,2.),fine,coarse)]
        a,tau,w,det=solve_pair(*op)
        print(f"{n:4d}   {a:.9f}  {tau:.9f}  {abs(w):.4e}         {det:.5e}")
        err=max(abs(a-1.25),abs(tau-1.))
        check(err < 2.e-4 and abs(w) < 1.e-5, "paired finite fields")
        coarse=fine
    check(err < 2.e-6 and abs(w) < 3.e-8, "paired refinement")



def main():
    print("Exact response coefficients on a manufactured homologous family")
    print("nodes   input alpha,tau     recovered alpha,tau         I1/I0      upper")
    for n in (16, 32):
        q = list(nodes(n))
        for alpha, tau in [(1.25,.7),(.75,.065)]:
            loads = records(q, alpha, tau)
            a, t, ratio, upper = invert(q, loads)
            print(f"{n:2d}    {alpha:.4f} {tau:.4f}     {a:.10f} {t:.10f}   {ratio:.8f} {upper:.8f}")
            check(max(abs(a-alpha), abs(t-tau)) < 1e-8, "response inversion")
    finite_comparison()
    across()
    print("PASS")


if __name__ == "__main__":
    main()
