#!/usr/bin/env python3
"""Checks of the critical anisotropic inverse, using Python 3.9+ only.

Coordinates are Y, tau = 1. All data are mathematical tests. The compact
test is a tangent vector to the compatible data. The Fourier test checks
the exact, finite heat transformation, independently of the nonlinear
Jacobian equation. Neither test presupposes a nonlinear global solution.
"""
from fractions import Fraction as Q
from itertools import product
from math import cos, erf, erfc, exp, expm1, factorial, fsum, pi, sin, sqrt


def check(condition, message):
    if not condition:
        raise AssertionError(message)


# For each polynomial times (1-x^2-2y^2-3z^2)_+^m, the common volume
# factor pi/sqrt(6) is suppressed. The substitution to the unit ball and
# the Dirichlet integral leave rational values for all monomials.
def monomial(index, m):
    if any(j % 2 for j in index):
        return Q(0)
    a, b, c = (j // 2 for j in index)
    n = a + b + c + m + 2
    val = Q(4**(m+2) * factorial(n) * factorial(m),
            factorial(2*n) * 2**b * 3**c)
    for i in (a, b, c):
        val *= Q(factorial(2*i), factorial(i))
    return val


def integrate(poly, m, shift=(0, 0, 0)):
    return sum((c * monomial(tuple(i+j for i, j in zip(a, shift)), m)
                for a, c in poly.items()), Q(0))


def derivative(poly, alpha):
    out = {}
    for powers, coef in poly.items():
        if any(i < j for i, j in zip(powers, alpha)):
            continue
        for i, j in zip(powers, alpha):
            coef *= factorial(i) // factorial(i-j)
        out[tuple(i-j for i, j in zip(powers, alpha))] = coef
    return out


def rank(rows):
    a = [list(map(Q, row)) for row in rows]
    n = 0
    for col in range(len(a[0])):
        i = next((i for i in range(n, len(a)) if a[i][col]), None)
        if i is None:
            continue
        a[i], a[n] = a[n], a[i]
        pivot = a[n][col]
        a[n] = [x / pivot for x in a[n]]
        for j in range(n+1, len(a)):
            t = a[j][col]
            a[j] = [x - t*y for x, y in zip(a[j], a[n])]
        n += 1
    return n


def compact_test():
    one = (0, 0, 0)
    xyz = [(1,0,0), (0,1,0), (0,0,1)]
    diag = [(2,0,0), (0,2,0), (0,0,2)]
    off = [(1,1,0), (1,0,1), (0,1,1)]
    harmonics = [{i: 1} for i in [one]+xyz+off]
    harmonics += [{diag[i]: 1, diag[2]: -1} for i in (0,1)]
    jets = [one] + xyz + off + diag
    # Integral of H times a derivative of zeta by integration by parts.
    matrix = [[(-1)**sum(a) * integrate(derivative(H, a), 10)
               for a in jets] for H in harmonics]
    ranks = [rank([row[:j] for row in matrix]) for j in (1, 4, 10)]
    check(ranks == [1, 4, 9], "Harmonic jet ranks")
    check(all(sum(row[-3:]) == 0 for row in matrix), "Laplacian kernel")
    # Dual compact probes can also be obtained from H times zeta.
    gram = [[sum(c*integrate(H, 10, a) for a, c in G.items())
             for H in harmonics] for G in harmonics]
    check(rank(gram) == 9, "Compact harmonic Gram rank")

    # The source s'(SY)/rho_bar = -2 Delta zeta is now integrated directly
    # using its polynomial formula. This does not use integration by parts.
    def source_integral(H):
        return (240 * integrate(H, 9)
                - 720 * sum(b*b*integrate(H, 8, a)
                            for b, a in zip((1, 2, 3), diag)))

    zeta = monomial(one, 10)
    check(zeta == Q(4**12 * factorial(12)*factorial(10), factorial(24)),
          "Compact integral")
    moments = [source_integral(H) for H in harmonics]
    check(all(j == 0 for j in moments), "Nonzero harmonic obstruction")
    trace = source_integral({a: 1 for a in diag})
    check(trace == -12*zeta, "Trace normalization")
    kprime = float(zeta)/(2*sqrt(6))
    print("Compact anisotropic tangent, tau=1")
    print("Harmonic ranks through degrees 0, 1, 2:", *ranks)
    print("Jet kernel: Laplacian. Compact harmonic Gram rank:", rank(gram))
    print("Nine harmonic source moments:", *moments)
    print(f"Integral of zeta = ({zeta}) pi/sqrt(6)")
    print("Trace source moment / integral of zeta =", trace/zeta)
    print(f"k' = integral of zeta / (2 pi) = {kprime:.14g}")


# Independent heat test. With E_t = erf(r/(2 sqrt(t)))/r and
# G_a = exp(-sum x_i^2/(4 a_i)), f = -E_1/4 + G_(1,2,3)/8.
# H E_1 = E_2 and H G_(1,2,3) = G_(2,3,4)/2.
POINTS = ((0., 0., 0.), (1., 0., 0.), (0., 0., 1.), (1., -2., 0.5))


def E(r, t):
    return erf(r/(2*sqrt(t)))/r if r else 1/sqrt(pi*t)


def exact_fields(x):
    r2 = sum(t*t for t in x)
    r = sqrt(r2)
    a0 = (1., 2., 3.)
    a1 = (2., 3., 4.)
    f = -E(r, 1)/4 + exp(-sum(t*t/(4*a) for t, a in zip(x, a0)))/8
    g1 = exp(-sum(t*t/(4*a) for t, a in zip(x, a1)))/16
    u = -E(r, 2)/4 + g1
    lap = (pi*exp(-r2/8)/(8*pi)**1.5
           + g1*sum(t*t/(4*a*a)-1/(2*a) for t, a in zip(x, a1)))
    return u-f, u, lap


def simpson(n, limit):
    check(n % 2 == 0, "Simpson grid must be even")
    h = limit/n
    return [(i*h, h*(1 if i in (0,n) else 4 if i % 2 else 2)/3)
            for i in range(n+1)]


def mass_integral(n):
    # Use the complementary error function to avoid tail cancellation.
    grid = simpson(n, 32.)
    radial = pi*fsum(w*r*(erfc(r/sqrt(8))-erfc(r/2)) for r, w in grid)
    def volume(widths):
        answer = 1.
        for a in widths:
            answer *= 2*fsum(w*exp(-x*x/(4*a)) for x, w in grid)
        return answer
    return radial + volume((2,3,4))/16 - volume((1,2,3))/8


def kernel(q):
    # Fourier multiplier for K, q = |xi|^2.
    return q/expm1(q) if q else 1.


def radial_inverse(x, n):
    # Radial inverse Fourier integration. The measure t^2 dt cancels the
    # Coulomb singularity in -Khat*dhat/t^2, including its endpoint value.
    r = sqrt(sum(a*a for a in x))
    vals = []
    for t, weight in simpson(n, 8.):
        q = t*t
        sinc = sin(t*r)/(t*r) if t*r else 1.
        d = pi*exp(-q)*(-expm1(-q)/q if q else 1.)
        w = weight*sinc*d/(2*pi*pi)
        K = kernel(q)
        vals.append((q*w, -K*w, q*K*w))
    return tuple(map(fsum, zip(*vals)))


def triaxial_inverse(n):
    # Cosine inversion on the positive octant. The factor (exp(-q)-1)/q
    # regularizes the inverse Laplacian at the origin.
    grid = simpson(n, 8.)
    scale = (4*pi)**1.5*sqrt(6)/(8*pi**3)
    axes = [[(s*s, w*exp(-(i+1)*s*s), [cos(s*x[i]) for x in POINTS])
             for s, w in grid] for i in range(3)]
    ans = [[[], [], []] for _ in POINTS]
    for a, wa, ca in axes[0]:
        sums = [[[], [], []] for _ in POINTS]
        for b, wb, cb in axes[1]:
            for c, wc, cc in axes[2]:
                q = a+b+c
                d_over_q = expm1(-q)/q if q else -1.
                w = scale*wa*wb*wc*d_over_q
                K = kernel(q)
                for j, (d, u, lap) in enumerate(sums):
                    v = w*ca[j]*cb[j]*cc[j]
                    d.append(q*v)
                    u.append(-K*v)
                    lap.append(q*K*v)
        for j in range(len(POINTS)):
            for k in range(3):
                ans[j][k].append(fsum(sums[j][k]))
    return [tuple(map(fsum, row)) for row in ans]


def inverse_test():
    print("\nFinite heat transformation, tau=1")
    prev = None
    for n in (48, 80):
        mass = mass_integral(8*n)
        check(abs(mass-pi) < 2e-12, "Mass integral")
        fields = [tuple(a+b for a, b in zip(radial_inverse(p, 4*n), row))
                  for p, row in zip(POINTS, triaxial_inverse(n))]
        reference = [exact_fields(p) for p in POINTS]
        error = [max(abs(a[i]-b[i]) for a, b in zip(fields, reference))
                 for i in range(3)]
        print(f"n={n}  integral d = {mass:.14g}  k = {mass/(2*pi):.14g}")
        print("Maximum absolute errors in d, u, Delta u:",
              *(f"{t:.4e}" for t in error))
        if prev is not None:
            change = max(abs(a-b) for t, u in zip(fields, prev)
                         for a, b in zip(t, u))
            print(f"Maximum absolute change on refinement: {change:.4e}")
            check(change < 2e-9, "Refinement sensitivity")
            check(max(error) < 2e-12, "Inverse discrepancy")
        prev = fields
    print("Point                         d                    u              Delta u")
    for p, row in zip(POINTS, fields):
        print(f"{str(p):<21s}", *(f"{t:19.12f}" for t in row))
    print("PASS")


if __name__ == "__main__":
    compact_test()
    inverse_test()
