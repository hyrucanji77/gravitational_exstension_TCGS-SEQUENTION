#!/usr/bin/env python3
"""Finite-reference second variation, 4*pi*G=1 in matched coordinates Y.

Python 3.9+, standard library. Manufactured radial profiles are compact C^5
functions. The first check inverts their central second response. The second
computes the actual heat-log Jacobian for prescribed fields t u_1, where
-Delta u_1 = F. These fields agree with the coupled branch to first order.
The calculation tests its second density coefficient, not a nonlinear
coupled solution at finite amplitude or an empirical calibration. A final
control manufactures an exactly compatible finite pair under linear flux
and checks its mass transport and heat-log exterior separately.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
from math import comb, exp, expm1, fsum, log, pi, sinh, sqrt, tanh

P = 6
TAU = 0.7
ALPHA = 1.25  # Lambda / U_*


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def multiply(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for j, c in enumerate(a):
        for k, d in enumerate(b):
            out[j+k] += c*d
    return out


def primitive(poly):
    return [Fraction(0)] + [Fraction(c, j+1) for j, c in enumerate(poly)]


def at(poly, x):
    return fsum(float(c)*x**j for j, c in enumerate(poly))


def reverse(poly):
    """Coefficients of p(1-x) from p(x)."""
    return [(-1)**j*sum(comb(k, j)*poly[k] for k in range(j, len(poly)))
            for j in range(len(poly))]


class Bump:
    """A polynomial on [left, left+1] in the local variable r-left."""
    def __init__(self, left, base):
        self.left = left
        self.base = base
        poly = [1]
        for _ in range(P):
            poly = multiply(poly, base)
        self.lo, self.hi, self.full = {}, {}, {}
        for j in range(1, 3):
            poly = multiply(poly, [left, 1])
            self.lo[j] = primitive(poly)
            self.hi[j] = primitive(reverse(poly))
            self.full[j] = sum(self.lo[j])
            require(self.full[j] == sum(self.hi[j]), "primitive mismatch")
        self.scale = Fraction(1)

    def __call__(self, r):
        x = r-self.left
        return float(self.scale)*at(self.base, x)**P if 0 <= x <= 1 else 0.

    def potential(self, r):
        """u(r)=r^(-1) integral_0^r s^2 F(s) ds + integral_r^infty s F(s) ds."""
        x = r-self.left
        if x <= 0:
            return float(self.scale*self.full[1])
        if x >= 1:
            return float(self.scale*self.full[2])/r
        # Integrate from the closer endpoint to control cancellation.
        if x <= 0.5:
            m = at(self.lo[2], x)
            tail = float(self.full[1])-at(self.lo[1], x)
        else:
            m = float(self.full[2])-at(self.hi[2], 1-x)
            tail = at(self.hi[1], 1-x)
        return float(self.scale)*(m/r+tail)


inner = Bump(0, [1, 0, -1])    # (1-r^2)^6 on 0<=r<=1
outer = Bump(2, [0, 4, -4])   # C [4(r-2)(3-r)]^6 on 2<=r<=3
outer.scale = inner.full[2]/outer.full[2]
require(inner.full[2] == outer.scale*outer.full[2], "unequal masses")


def quadrature(a, b, n):
    """Composite Simpson nodes as pairs (radius, coefficient)."""
    require(n > 0 and n % 2 == 0, "even node interval count required")
    step = (b-a)/n
    for j in range(n+1):
        w = 1 if j in (0, n) else (4 if j % 2 else 2)
        yield a+j*step, w*step/3


def samples(profile, n):
    return [(r*r, w*r*r*profile(r))
            for r, w in quadrature(profile.left, profile.left+1, n)]


def weighted(data, tau):
    return fsum(w*exp(-s/(4*tau)) for s, w in data)


def ratio(data, tau):
    return weighted(data[1], tau)/weighted(data[0], tau)


def second(data, tau, alpha):
    # 4*pi times the normalized three-dimensional Gaussian.
    return alpha*weighted(data, tau)/(2*sqrt(pi)*tau**1.5)


def recover(data, central, combined):
    q = (combined-central)/central  # M_inner/M_outer = 1
    require(0 < q < 1, "outside the identifiable interval")
    lo, hi = 3/(4*log(1/q)), 9/(4*log(1/q))
    require(ratio(data, lo) <= q <= ratio(data, hi), "bracketing failure")
    for _ in range(65):
        mid = 0.5*(lo+hi)
        if ratio(data, mid) < q:
            lo = mid
        else:
            hi = mid
    tau = 0.5*(lo+hi)
    alpha = central/second(data[0], tau, 1.)
    return tau, alpha


def heat_samples(n):
    # At R=14 the omitted Gaussian carries an exp(-70) factor.
    out = []
    end = 14.
    for a, b in [(0., 1.), (1., 2.), (2., 3.), (3., end)]:
        count = int(b-a)*n
        for r, w in quadrature(a, b, count):
            h = w*r*r*exp(-r*r/(4*TAU))
            u = inner.potential(r)
            out.append((r*r, h, u, u+outer.potential(r)))
    den = 2*sqrt(pi)*TAU**1.5
    require(abs(fsum(v[1] for v in out)/den-1) < 5e-12, "heat mass")
    require(abs(fsum(v[0]*v[1] for v in out)/(den*6*TAU)-1) < 5e-12,
            "heat second moment")
    return out


def finite_coefficient(grid, t, slot):
    # In radial symmetry T(0)=0. DT(0) = E_t[r^2]/(6*tau) times I.
    # At zero, rho_t=t F(0) det DT. Subtract the Gaussian moments
    # analytically, using expm1 for small t, to evaluate (det DT-1)/t.
    factor = -ALPHA*t/(2*TAU)
    delta = [(row[0], row[1]*expm1(factor*row[slot])) for row in grid]
    norm = 2*sqrt(pi)*TAU**1.5 + fsum(d for _, d in delta)
    z = fsum((s/(6*TAU)-1)*d for s, d in delta)/norm
    require(1+z > 0, "Jacobian eigenvalue")
    return z*(3+3*z+z*z)/t


def finite_pair(n):
    """Push a compact finite mass through a nontrivial gradient map.

    In the exactly linear field law rho=f/(integral r^2 f), giving h=1/r
    outside the unit ball. Define the reference by pushing rho through T.
    This is a compatible pair by construction, not a predicted source.
    """
    mass = float(inner.full[2])
    samples = []
    for r, w in quadrature(0., 14., 14*96):
        if r > 0:
            u = inner.potential(r)/mass
            samples.append((r, w*r*r*exp(-r*r/(4*TAU)-ALPHA*u/(2*TAU))))

    def transform(y):
        # Angular integration under a tilted spherical measure. Its axial
        # mean and variance give T(y) and 2*tau*T'(y), respectively.
        acc = []
        for r, w in samples:
            z = y*r/(2*TAU)
            if z == 0:
                weight, mean, second = w, 0., 1/3
            else:
                weight = w*sinh(z)/z
                if z < .05:
                    mean = z*(1/3+z*z*(-1/45+z*z*(2/945-z*z/4725)))
                else:
                    mean = 1/tanh(z)-1/z
                second = 1-2*mean/z
            acc.append((weight, weight*r*mean, weight*r*r*second))
        norm, num, sq = map(fsum, zip(*acc))
        mu = num/norm
        return mu, (sq/norm-mu*mu)/(2*TAU)

    knots, density = [], []
    for j in range(n+1):
        r = j/n
        q, dq = transform(r)
        require(dq > 0 and (not knots or q > knots[-1]), "gradient map")
        jac = dq*(q/r if r > 0 else dq)**2
        knots.append(q)
        density.append(inner(r)/(mass*jac))

    # Integrate s(q) q^2 in reference radius by pieces of quadratic
    # interpolation on the nonuniform q-grid. No Jacobian derivative in
    # this independent integral. Compare to the exact mass on each shell.
    values = [q*q*d for q, d in zip(knots, density)]
    integral, err = 0., 0.
    for j in range(0, n, 2):
        a, b, c = knots[j:j+3]
        h, k = b-a, c-b
        f, g, ell = values[j:j+3]
        integral += (h+k)/6*((2-k/h)*f+(h+k)**2/(h*k)*g+(2-h/k)*ell)
        exact = at(inner.lo[2], (j+2)/n)/mass
        err = max(err, abs(integral-exact))
    return knots[-1], err


def exterior_phi(r, nodes, alpha, tau):
    """Direct radial heat integral, with high precision for the r^-6 term.

    For r>=24 and tau=0.7, s=r+2 sqrt(tau) z exceeds 1 on |z|<=10.
    Here h(s)=1/s exactly. The omitted Gaussian tails and reflected radial
    kernel are suppressed by exp(-100) or smaller; refine the trapezoid
    separately. Normalize by the same sampled Gaussian applied to unity.
    """
    total, norm = Decimal(0), Decimal(0)
    width = 2*tau.sqrt()
    for k in range(-10*nodes, 10*nodes+1):
        z = Decimal(k)/nodes
        w = (-z*z).exp()
        if abs(k) == 10*nodes:
            w /= 2
        s = r+width*z
        require(s > 1, "exterior radius")
        norm += w
        total += w*s/r*(-alpha/(2*tau*s)).exp()
    return 2*tau*(total/norm).ln()


def tail_pair(r, s1, s2):
    # S(r)=-r*phi(r)=alpha-alpha^2/(2r^3)-3*tau*alpha^2/r^5+O(r^-6).
    # The combination 32*S(2r)-S(r) cancels tau at this order.
    z = 32*s2-s1
    a = 2*z/(31+(31**2-6*z/r**3).sqrt())
    return a, r**5*(a-a*a/(2*r**3)-s1)/(3*a*a)


def single_source():
    print("One compatible finite-amplitude pair (reference manufactured by pushforward)")
    print("rho=f/(1024/45045), linear flux, h=1/R for R>=1")
    radius, e1 = finite_pair(96)
    _, e2 = finite_pair(192)
    print(f"T(1)={radius:.10f}, max enclosed mass errors at 96,192: {e1:.3e}, {e2:.3e}")
    require(e2 < 1e-7 and e2*10 < e1, "enclosed mass consistency")
    print("Analytic exterior evaluated directly, no continuation from noisy data")
    print("    R       abs(alpha_R-alpha)  tau_R          abs(tau_R-tau)")
    with localcontext() as ctx:
        ctx.prec = 60
        alpha, tau = Decimal(str(ALPHA)), Decimal(str(TAU))
        radii = [Decimal(24*2**j) for j in range(10)]
        series = [[-r*exterior_phi(r, m, alpha, tau) for r in radii] for m in (8, 12)]
        change, prev = Decimal(0), Decimal(1)
        for j, r in enumerate(radii[:-1]):
            pairs = [tail_pair(r, x[j], x[j+1]) for x in series]
            a, t = pairs[-1]
            err = abs(t-tau)
            change = max(change, abs(t-pairs[0][1]))
            require(err < prev, "tail estimates")
            prev = err
            print(f"{int(r):6d}       {abs(a-alpha):.3e}           {t:.10f}   {err:.3e}")
        print(f"Maximum tail tau refinement change = {change:.3e}")
        require(change < Decimal("1e-16"), "tail quadrature refinement")
        require(err < Decimal("1e-4") and abs(a-alpha) < Decimal("1e-23"),
                "tail recovery")


def main():
    print("Manufactured finite reference in matched coordinates (4*pi*G=1)")
    print(f"tau={TAU}, alpha={ALPHA}, C={outer.scale}, M_Y/(4*pi)={inner.full[2]}")
    data = [samples(profile, 512) for profile in (inner, outer)]
    fine = [samples(profile, 1024) for profile in (inner, outer)]
    for d in data:
        require(abs(fsum(w for _, w in d)-float(inner.full[2])) < 2e-13,
                "mass quadrature")
    print("tau             normalized ratio")
    previous = 0.
    for tau in (0.02, 0.1, 0.25, 0.7, 1., 5., 50., 1e4, 1e8):
        q = ratio(data, tau)
        require(previous < q < 1, "monotonicity")
        require(3-1e-7 <= -4*tau*log(q) <= 9+1e-7, "support bound")
        print(f"{tau:12.4g}    {q:.12g}")
        previous = q
    require(ratio(data, .02) < 1e-20 and 1-previous < 2e-8, "endpoints")
    c1, cg = [second(d, TAU, ALPHA) for d in fine]
    z = cg/c1
    print(f"C[f]={c1:.12f} C[f+g]={c1+cg:.12f} q={z:.12f}")
    print(f"tau bracket [{3/(4*log(1/z)):.10f},{9/(4*log(1/z)):.10f}]")
    tau, alpha = recover(data, c1, c1+cg)
    print(f"Recovered tau={tau:.12f}, sqrt(tau)={sqrt(tau):.12f}, alpha={alpha:.12f}")
    require(max(abs(tau-TAU), abs(alpha-ALPHA)) < 2e-12, "inversion")
    grid, grid2 = heat_samples(256), heat_samples(512)
    print("Direct heat-log determinant for prescribed t u_1 (not a finite-t coupled solve)")
    print(" t              C_t[f]          C_t[f+g]        max coeff error    tau_t          alpha_t")
    prev, change = None, 0.
    for j in (0, 4, 8, 12, 16, 20):
        t = 2.**(-j)
        c, d = [finite_coefficient(grid2, t, k) for k in (2, 3)]
        change = max(change, abs(c-finite_coefficient(grid, t, 2)),
                     abs(d-finite_coefficient(grid, t, 3)))
        err = max(abs(c-c1), abs(d-c1-cg))
        if prev is not None:
            require(14 < prev/err < 18, "expected first-order convergence")
        prev = err
        tau, alpha = recover(data, c, d)
        print(f"{t:12.6g}   {c:.12f}  {d:.12f}  {err:.4e}         {tau:.10f}   {alpha:.10f}")
    print(f"Maximum coefficient refinement change = {change:.3e}")
    require(change < 1e-12, "heat quadrature refinement")
    require(err < 1e-9 and max(abs(tau-TAU), abs(alpha-ALPHA)) < 1e-6,
            "small-amplitude limit")
    single_source()
    print("PASS")


if __name__ == "__main__":
    main()
