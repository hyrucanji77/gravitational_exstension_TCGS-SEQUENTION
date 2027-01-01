#!/usr/bin/env python3
"""Exact checks of the restricted exterior expansion of the flux displacement.

Run under Python 3.9+ with only the standard library. The radial calculation
uses truncated series in x=1/r with Laurent-polynomial coefficients in k and
tau over the rationals. The projected calculation uses the radial Laplacian
on each spherical harmonic, including its logarithmic partner. The numerical
example is bounded by rational intervals, then rounded. No input files,
fitting, measured data or nonlinear boundary solver are involved.
"""
from fractions import Fraction as Q
from math import isqrt

MAX = 8


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


# A monomial is x^i k^j tau^l. No negative powers of x are used.
def mono(i=0, j=0, l=0, c=1):
    return {(i,j,l): Q(c)} if c and i <= MAX else {}


def add(*args):
    out = {}
    for a in args:
        for key,value in a.items():
            out[key] = out.get(key, Q(0)) + value
    return {key:value for key,value in out.items() if value}


def mul(*args):
    out = mono()
    for a in args:
        terms = []
        for (i,j,l),u in out.items():
            for (n,m,s),v in a.items():
                if i+n <= MAX:
                    terms.append(mono(i+n,j+m,l+s,u*v))
        out = add(*terms)
    return out


def scale(a, factor):
    return mul(a,mono(c=factor))


def coefficient(a, degree):
    return {key:value for key,value in a.items() if key[0] == degree}


def describe(a):
    if not a:
        return "0"
    return " + ".join(f"({u}) k^{j} tau^{l}" for (_,j,l),u in sorted(a.items()))


def radial_second(a):
    return add(*(mono(i+2,j,l,c*i*(i+1)) for (i,j,l),c in a.items()))


def transverse_second(a):
    return add(*(mono(i+2,j,l,-i*c) for (i,j,l),c in a.items()))


def laplacian(a):
    return add(radial_second(a),scale(transverse_second(a),2))


def heat(a):
    out = term = a
    for n in range(1,MAX//2+1):
        term = mul(laplacian(term),mono(l=1,c=Q(1,n)))
        out = add(out,term)
    return out


def exp_series(a):
    check(all(i > 0 for i,_,_ in a), "exp input must have no constant term")
    out = term = mono()
    for n in range(1,MAX+1):
        term = scale(mul(term,a),Q(1,n))
        out = add(out,term)
    return out


def log_series(a):
    z = add(a,mono(c=-1))
    check(all(i > 0 for i,_,_ in z), "log input must have unit constant")
    out,term = {},mono()
    for n in range(1,MAX+1):
        term = mul(term,z)
        out = add(out,scale(term,Q((-1)**(n+1),n)))
    return out


def radial_residual(w):
    # Evaluate phi = 2 tau log(exp(tau Delta) exp(w/(2 tau))) directly.
    f = mul(w,mono(l=-1,c=Q(1,2)))
    check(log_series(exp_series(f)) == f, "series round trip")
    phi = mul(mono(l=1,c=2),log_series(heat(exp_series(f))))
    tangential = add(mono(),transverse_second(phi))
    radial = add(mono(),radial_second(phi))
    jac = mul(radial,tangential,tangential)
    # For a radial lower-order field the nonlinear flux terms at order
    # eight are odd and have zero spherical mean. Keep the radial part.
    return add(laplacian(w),mono(),scale(jac,-1))


def verify_mean():
    print("Exact radial residual, x=1/r, k=gamma*m")
    w = mono(i=1,j=1,c=-1)
    expected = (
        mono(i=2,j=2,l=-1,c=Q(1,8)),
        mono(i=3,j=3,l=-2,c=Q(1,40)),
        add(mono(i=4,j=2,c=Q(1,8)),mono(i=4,j=4,l=-3,c=Q(17,2880))),
    )
    for degree,name,target in zip((2,3,4),("gamma*b","gamma*d","gamma*B0"),expected):
        order = degree+4
        original = radial_residual(w)
        check(all(i >= order for i,_,_ in original), "earlier term did not cancel")
        base = coefficient(original,order)
        # Determine the new coefficient by direct unit perturbation in h.
        shift = radial_residual(add(w,mono(i=degree,c=-1)))
        response = coefficient(add(shift,scale(original,-1)),order)
        check(response == mono(i=order,l=1,c=degree*(degree-1)*(degree+1)*(degree+2)),
              "unexpected radial coefficient response")
        (_,j,l),gain = next(iter(response.items()))
        chosen = {(degree,kk-j,tt-l):-v/gain for (_,kk,tt),v in base.items()}
        check(chosen == target,"incorrect "+name)
        print(f"x^{order} before correction: {describe(base)}; response: {describe(response)}")
        print(f"  {name} = {describe(chosen)}")
        w = add(w,scale(chosen,-1))
    check(not radial_residual(w), "radial residual through x^8")
    print("Mean residual through x^8: 0")


# Input is (plain coefficient, log coefficient) multiplying r^p Y_j.
def lap_pair(p,j,pair):
    plain,log = pair
    multiplier = p*(p+1)-j*(j+1)
    return (plain*multiplier+(2*p+1)*log, log*multiplier)


def twice(j,pair):
    return lap_pair(-6,j,lap_pair(-4,j,pair))


def verify_projections():
    print("Projected bilaplacian (plain multiplier, log-to-plain multiplier)")
    for j,m,l in ((0,360,-342),(1,280,-306),(3,0,-126),(5,0,198)):
        check(twice(j,(1,0)) == (m,0) and twice(j,(0,1)) == (l,m),
              "projected multiplier")
        print(f"  degree {j}: {m}, {l}")
    # -3(t.n - 2T[n,n,n]) = 3/5 t.n + 6 H3, omitting gamma^2 m^3.
    # Normalize B,L by gamma*m^3/tau and divide out the angular tensors.
    forcing1 = -3*(1-2*Q(3,5))
    forcing3 = Q(6)
    for j,plain,log,forcing in ((1,-Q(3,1400),0,forcing1),
                                (3,0,Q(1,21),forcing3),
                                (5,0,0,Q(0))):
        a,b = twice(j,(plain,log))
        check(a+forcing == b == 0, "angular residual")
        if j in (3,5):
            check(twice(j,(17,log)) == (a,b), "homogeneous coefficient")
    print("B1/(gamma*m^3/tau) = -3/1400 t.n, L1=0")
    print("L3/(gamma*m^3/tau) = H3/21, L5=0; B3 and B5 undetermined at this order")


def exp_minus_bounds(x):
    # Sum exp(x) through x^80/80!, then bound the tail by a geometric sum.
    check(0 < x < 82,"Taylor interval")
    term = total = Q(1)
    for j in range(1,81):
        term *= x/j
        total += term
    tail = term*x/81/(1-x/82)
    return 1/(total+tail), 1/total


def sqrt_bounds(x):
    d = 10**55
    n = isqrt(x.numerator*d*d//x.denominator)
    return Q(n,d), Q(n+1,d)


def rounded(interval,n=15):
    lo,hi = interval
    check(lo <= hi and round(lo*10**n) == round(hi*10**n), "ambiguous rounding")
    q = round(lo*10**n)
    return ("-" if q<0 else "")+str(abs(q)//10**n)+"."+str(abs(q)%10**n).zfill(n)


def verify_example():
    y,beta = Q(9,5),Q(9,20)
    # E=exp(-y-beta*y^3), mu=1-E, mu'=p E, 2mu'+y mu''=q E.
    p = 1+3*beta*y*y
    q = 2*p+y*(6*beta*y-p*p)
    lo,hi = exp_minus_bounds(y+beta*y**3)
    check(y*p>1 and q<0 and 0<lo<hi<1,"comparison signs")
    d0,d1 = 1+(y*p-1)*lo,1+(y*p-1)*hi
    s0,s1 = sqrt_bounds(d0)[0],sqrt_bounds(d1)[1]
    a0,a1 = p*lo/((1-lo)*s1),p*hi/((1-hi)*s0)
    b0,b1 = q*hi/(d0*s0),q*lo/(d1*s1)
    trace = (2*a0+b0,2*a1+b1)
    harmonic = (b0-3*a1,b1-3*a0)
    l3 = (harmonic[0]/21,harmonic[1]/21)
    b1coef = (-3*trace[1]/1400,-3*trace[0]/1400)
    check(l3[1]<0<b1coef[0],"nonzero example")
    print("Rational enclosures rounded at beta=0.45, delta=0, y_e=1.8")
    print("  gamma=m=tau=a_*=1")
    print("  A2 =",rounded((a0,a1))," B2 =",rounded((b0,b1)))
    print("  t.n =",rounded(trace),"z")
    print("  H3 =",rounded(harmonic),"(z^3 - 3z/5)")
    print("  B1 =",rounded(b1coef),"z")
    print("  L3 =",rounded(l3),"(z^3 - 3z/5)")
    check(Q(1,8)+Q(17,2880) == Q(377,2880), "mean example")
    print("  B0 = 377/2880 =",rounded((Q(377,2880),)*2))


if __name__ == "__main__":
    verify_mean()
    verify_projections()
    verify_example()
    print("PASS")
