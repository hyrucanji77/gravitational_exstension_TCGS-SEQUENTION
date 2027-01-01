#!/usr/bin/env python3
"""Supercritical matched response in three dimensions.

Use Python 3.9+ with the standard library. Dimensionless manufactured data
have eta=2 and tau=1 in matched coordinates, with K=sqrt(log(2)). The
excess equation here is *linearized*. No nonlinear solution, data fit,
regularization of the pole or physical calibration is assumed.
"""
from fractions import Fraction as F
from math import cos, exp, expm1, fsum, log, pi, sin, sqrt

ETA = 2.0
K2 = log(ETA)
K = sqrt(K2)
P = 8


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def beta_radial(power):
    """Exact integral from 0 to 1 of r^2 (1-r^2)^power dr."""
    value = F(1, 3)
    for j in range(1, power+1):
        value *= F(2*j, 2*j+3)
    return value


# Unit-mass bump psi=C(1-r^2)_+^8. The factorization fixes all signs.
NORM = 1/(4*pi*float(beta_radial(P)))


def bump(r):
    return NORM*max(0., 1-r*r)**P


def laplacian(r):
    z = max(0., 1-r*r)
    return NORM*(-6*P*z**(P-1)+4*P*(P-1)*r*r*z**(P-2))


def source(r):
    return laplacian(r)+K2*bump(r)


def simpson(a, b, n):
    if n <= 0 or n % 2:
        raise ValueError("Simpson subdivision count must be positive and even")
    h = (b-a)/n
    return [(a+i*h, h*(1 if i in (0, n) else (4 if i % 2 else 2))/3)
            for i in range(n+1)]


def sinc(z):
    return sin(z)/z if z else 1.


def compact_transform(f, n):
    sample = [(r, 4*pi*r*r*w*f(r)) for r,w in simpson(0, 1, n)]
    return lambda q: fsum(v*sinc(q*r) for r,v in sample)


def resolvent_kernel(n):
    """Double integral of the compatible source vs -sin(K|x-y|)/(8 pi K).

    Integrate the relative angle analytically. Split at s=r to avoid a
    nonsmooth diagonal and use symmetry to integrate 0 <= s <= r <= 1.
    """
    def primitive(r):
        z = K*r
        return (sin(z)-z*cos(z))/K2

    def inner(r):
        return fsum(w*s*source(s)*(primitive(r+s)-primitive(r-s))
                    for s,w in simpson(0, r, n))

    return -2*pi/K*fsum(w*r*source(r)*inner(r) for r,w in simpson(0, 1, n))


def x_over_expm1(x):
    return x/expm1(x) if x else 1.


def real_space(n):
    """Regular Fourier quotient, integrated density, and direct heat test.

    For x=q^2-K^2 the source has transform -x psi_hat. Rearranging gives
    rho_hat=source_hat-[x/expm1(x)] psi_hat. The second term decays rapidly
    and is inverted by 3D radial Fourier quadrature. Separating the compact
    term makes the high-frequency cutoff error in the correction tiny.
    """
    psi_hat = compact_transform(bump, n)
    samples = [(q, w*q*q*x_over_expm1(q*q-K2)*psi_hat(q)/(2*pi*pi))
               for q,w in simpson(0, 10, 4*n)]

    def correction(r):
        return fsum(v*sinc(q*r) for q,v in samples)

    integrals = []
    for a,b,num in [(0, 1, n), (1, 20, 3*n)]:
        for r,w in simpson(a, b, num):
            integrals.append((r, w*(source(r)-correction(r))))

    def heat(r):
        if r == 0:
            return fsum(v*s*s*exp(-s*s/4) for s,v in integrals)/(2*sqrt(pi))
        return fsum(v*s*(exp(-(s-r)**2/4)-exp(-(s+r)**2/4))
                    for s,v in integrals)/(2*sqrt(pi)*r)

    mass = 4*pi*fsum(v*s*s for s,v in integrals)
    error = max(abs(correction(r)+ETA*heat(r)) for r in (0, .25, .5, 1, 2, 5, 9))
    return mass, error


def clipped_shell(psi_hat, eps, n):
    """epsilon times the truncated squared L2 norm of the incompatible
    linear density in epsilon<||q|-K|<K/2. Use t=epsilon/||q|-K| on both
    sides. The coefficient tends to |psi_hat(K)|^2/(4 pi^2) at tau=1.
    """
    def term(t, sign):
        shift = sign*eps/t
        q = K+shift
        denom = -expm1(-shift*(q+K))
        return (eps*q*psi_hat(q)/(t*denom))**2

    # Dyadic panels resolve the narrow interval at the low-t endpoint.
    left = 2*eps/K
    blocks = []
    while left < 1:
        right = min(2*left, 1.)
        blocks.append(fsum(w*(term(t, 1)+term(t, -1))
                           for t,w in simpson(left, right, n)))
        left = right
    return fsum(blocks)/(2*pi*pi)


def main():
    print("Supercritical matched diagnostic: eta=2, tau=1")
    print(f"K={K:.12f}, exclusion radius pi/K={pi/K:.12f}")
    psi_hat = compact_transform(bump, 256)
    h_hat = compact_transform(source, 256)
    target = float(beta_radial(2*P)/(beta_radial(P)**2))/(4*pi)
    check(abs(psi_hat(0)-1) < 1e-12 and abs(h_hat(0)-K2) < 1e-11, "mass check")
    check(psi_hat(K) >= sinc(K) > 0, "spherical lower bound")
    print(f"Positive unit bump: trace {psi_hat(K):.12f}, lower bound {sinc(K):.12f}")
    print(f"Compatible compact source: trace {h_hat(K):.3e}, input mass {h_hat(0):.12f}")
    err = max(abs(h_hat(q)-(K2-q*q)*psi_hat(q))
              for q in (0., K/2, K-1e-5, K, K+1e-5, 2*K, 3.0, 7.0))
    check(err < 1e-10, "compact factorization")
    print(f"Maximum sampled factorization error {err:.3e}")
    print(f"Exact compatible Helmholtz quotient norm squared {target:.12f}")
    for n in (128, 256):
        pair = resolvent_kernel(n)
        mass, heat_error = real_space(n)
        print(f"n={n:3d}  kernel pairing {pair:.12f}  M={mass:.12f}  M/M0={mass/h_hat(0):.12f}")
        print(f"       max |rho-eta H rho-source| {heat_error:.3e}")
    check(abs(pair-target)<5e-8, "resolvent norm")
    check(abs(mass+K2)<1e-7 and heat_error<1e-8, "real-space inversion")
    limit = psi_hat(K)**2/(4*pi*pi)
    print("Incompatible bump: eps times the truncated shell squared norm")
    for eps in (.01, .001, .0001, .00001):
        value = clipped_shell(psi_hat, eps, 64)
        print(f"  eps={eps:.5f}: {value:.10f}")
    print(f"  exact limit: {limit:.10f}")
    check(abs(value-limit)<limit*0.0001, "pole asymptotic")
    print("PASS")


if __name__ == "__main__":
    main()
