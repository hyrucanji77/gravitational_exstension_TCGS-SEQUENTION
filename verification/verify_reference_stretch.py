#!/usr/bin/env python3
"""Two-preparation sensitivity with a mass-preserving radial stretch.

Matched linear flux, G/D=1 and the true pair (alpha,tau)=(1.25,1).
Uses only the Python standard library. This independent radial discretization
uses the reflected Gaussian and a fourth-order potential for the forward
problem. The q=.2 and .8 equations fit the unstretched model. The median
is withheld. A local fit of two quantiles need not match the whole measure.
All numerical tests use synthetic data. No continuum error is certified.
"""
from bisect import bisect_left
from math import comb, exp, fsum
from operator import mul

ALPHA, TAU = 1.25, 1.
R = 6.
QUANTILES = (.2,.8,.5)
CASES = ((1,0.),(1,.0001),(1,.001),(1,.01),(8,0.),(8,.001),(16,0.),(16,.001))


def check(test, message):
    if not test:
        raise ArithmeticError(message)


# The density is proportional to (1-x^2)^6 on 0 <= x <= 1.
COEFF = [(-1)**j * comb(6,j)/(2*j+3) for j in range(7)]
NORM = fsum(COEFF)


def cdf(x):
    if x >= 1:
        return 1.
    return min(1., fsum(w*x**(2*j+3) for j,w in enumerate(COEFF))/NORM)


def bisect(func, y, lo, hi):
    for _ in range(54):
        mid = (lo+hi)/2
        if func(mid) < y:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def quantile(m, q, dx):
    """Interpolate six neighbouring cumulative load fractions."""
    j = bisect_left(m,q)
    v = m[j-3:j+3]
    check(len(v)==6, "quantile too close to boundary")
    levels = [v[0]]
    for k in range(1,6):
        v = [(b-a)/k for a,b in zip(v,v[1:])]
        levels.append(v[0])

    def interp(x):
        z = levels[5]
        for k in range(4,-1,-1):
            z = levels[k]+(x-k)*z
        return z
    return (j-3 + bisect(interp,q,2.,3.))*dx


def dot(a,b):
    return sum(map(mul,a,b))


def image(r,s,tau):
    a = exp(-(r-s)**2/(4*tau))
    b = exp(-(r+s)**2/(4*tau))
    return s*(a-b), s*s*(a+b)


class Grid:
    """Tabulate true-width radial heat kernels and integrate Poisson loads."""
    def __init__(self,n):
        self.dx = R/n
        # Use an interior grid up to 6.125, covering every stretched input.
        self.k = k = round(6.125/self.dx)
        self.x = x = [i*self.dx for i in range(4*n+1)]
        check(x[k]>=R*1.01,"insufficient source domain")
        self.kernel = []
        for r in x[1:k+1]:
            den,num = map(list,zip(*(image(r,s,TAU) for s in x)))
            den[-1] *= .5
            num[-1] *= .5
            self.kernel.append((den[:k],num[:k],den[k:],num[k:]))

    def potential(self,m):
        k,x,dx = self.k,self.x,self.dx
        # Newton field is the enclosed fraction divided by radius squared.
        f = [0.]+[m[j]/x[j]**2 for j in range(1,k+1)]
        u = [0.]*k + [1/r for r in x[k:]]
        u[k-1] = u[k]+dx*(5*f[k-1]+8*f[k]-1/x[k+1]**2)/12
        for j in range(k-2,-1,-1):
            u[j] = u[j+2]+dx*(f[j]+4*f[j+1]+f[j+2])/3
        return u

    def record(self,mass,dilation):
        width = R*(1+dilation)
        factor = -ALPHA*mass/(2*TAU)
        tail = [exp(factor/r) for r in self.x[self.k:]]
        tails = [(dot(d,tail),dot(u,tail)) for _,_,d,u in self.kernel]
        m = [cdf(r/width) for r in self.x[:self.k+1]]
        for _ in range(100):
            h = self.potential(m)
            g = [exp(factor*v) for v in h[:self.k]]
            z = [0.]
            for r,(d,u,_,_),(d0,u0) in zip(self.x[1:],self.kernel,tails):
                radius = (dot(u,g)+u0)/(dot(d,g)+d0)-2*TAU/r
                z.append(cdf(radius/width))
            check(z[-1]==1. and min(b-a for a,b in zip(z,z[1:]))>-1.e-12,
                  "invalid enclosure")
            gap = max(abs(a-b) for a,b in zip(m,z))
            m = z
            if gap < 2.e-13:
                break
        check(gap < 2.e-13,"radial fixed point")
        radii = [quantile(m,q,self.dx) for q in QUANTILES]
        h = [mass*v for v in self.potential(m)]

        def trial(alpha,tau):
            weights = [exp(-alpha*v/(2*tau)) for v in h]
            # Simpson heat integration for the three trial radii.
            weights = [w*(1 if i==0 or i==len(h)-1 else 4 if i%2 else 2)
                       for i,w in enumerate(weights)]
            out = []
            for r in radii:
                dn,up = zip(*(image(r,s,tau) for s in self.x))
                out.append(dot(weights,up)/dot(weights,dn)-2*tau/r)
            return out
        return trial


def solve(first,second,eps):
    def residual(a,tau):
        return [x-y for x,y in zip(first(a,tau),second(a,tau))]

    def jac(a,tau):
        def diff(da,dt):
            l = residual(a+da,tau+dt)
            r = residual(a-da,tau-dt)
            return [(x-y)/(2*(da+dt)) for x,y in zip(l,r)]
        A,C,_ = diff(1.e-5,0.)
        B,D,_ = diff(0.,1.e-5)
        det = A*D-B*C
        check(abs(det)>1.e-6,"singular comparison")
        return lambda x,y: ((D*x-B*y)/det,(A*y-C*x)/det)

    ref = [R*bisect(cdf,q,0.,1.) for q in QUANTILES]
    # At the true pair, mismatched reference quantiles differ by -eps*r0.
    known = residual(ALPHA,TAU)
    defect = max(abs(z+eps*r) for z,r in zip(known,ref))
    check(defect<1.e-6,"true pair stretch identity")
    if eps==0:
        da,dt = jac(ALPHA,TAU)(*ref[:2])
        susceptibility = da/ALPHA,dt/TAU
    else:
        susceptibility = None
    # Fit only the two nonmedian equations, allowing damping for positivity.
    a,tau = 1.,.8
    for _ in range(20):
        x,y,w = residual(a,tau)
        if max(abs(x),abs(y))<1.e-12:
            break
        da,dt = jac(a,tau)(x,y)
        scale = 1.
        while min(a-scale*da,tau-scale*dt)<.025:
            scale *= .5
            check(scale>1.e-7,"step stalled")
        a,tau = a-scale*da,tau-scale*dt
    check(max(abs(x),abs(y))<1.e-12,"two-quantile solver")
    if eps==0.:
        check(max(abs(a-ALPHA),abs(tau-TAU))<1.e-5,"matched baseline")
    else:
        check(abs(w)>5.e-6,"stretch undetected on median")
    return (a,tau,abs(w)),defect,susceptibility


def main():
    print("Synthetic radial stretch, alpha=1.25, tau=1, G/D=1")
    print("Mass pairs (M,2M), second radius multiplied by 1+eps.")
    print("Matched q=.20,.80. Median withheld. N panels per 6 units.")
    print("  N   M       eps       alpha          tau        median gap    true gap error")
    previous = {}
    for n in (96,192,384):
        grid = Grid(n)
        # The exact same mass-16 record serves in two separate comparisons.
        cache = {}
        def data(mass,dilation):
            key = mass,dilation
            if key not in cache:
                cache[key] = grid.record(mass,dilation)
            return cache[key]
        slopes = {}
        current = {}
        for t,eps in CASES:
            ans,defect,sensitivity = solve(data(t,0.),data(2*t,eps),eps)
            current[t,eps] = ans
            a,tau,w = ans
            print(f"{n:3d}  {t:2d}  {eps:8.4f}    {a:.9f}    {tau:.9f}   {w:.4e}    {defect:.3e}")
            if sensitivity:
                slopes[t] = sensitivity
                print("    d(log alpha,log tau)/deps at zero: %.5f %.5f"%sensitivity)
        check(slopes[1][1]<slopes[8][1]<0.<slopes[16][1],
              "change of sign in the width response")
        check(abs(slopes[16][1])>abs(slopes[8][1]),
              "nonmonotone absolute sensitivity")
        if previous:
            for i,name in enumerate(("alpha","tau","withheld gap")):
                worst = max(abs(val[i]-previous[key][i]) for key,val in current.items())
                print(f"    Max change in {name} since previous mesh: {worst:.3e}")
                if n==384:
                    check(worst<1.e-6,"refinement")
        previous = current
    print("PASS")


if __name__ == "__main__":
    main()
