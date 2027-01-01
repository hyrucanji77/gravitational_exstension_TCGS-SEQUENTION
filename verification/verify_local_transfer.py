#!/usr/bin/env python3
"""Local displacement transfer checks for Gravitational Extensions, version 1.1.

Python 3.9+ standard library only. The quadratic tensor calculation uses
exact rational elimination. The remaining checks use dimensionless test
fields, not fitted inputs, and floating-point arithmetic.
"""

from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import exp, expm1, fsum, prod, sqrt

AXES = range(3)
PAIRS = tuple(combinations_with_replacement(AXES, 2))
BETA = 0.45
Y1, Y2 = 1.8, 2.5


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def quadratic_rank():
    """B_ijk=B_ikj maps to coefficients of sum_ijk B_ijk K_ij q_k.

    Each row selects one coordinate of q and one independent entry of the
    symmetric Hessian K. A mixed entry of K has both off-diagonal positions
    equal to one. Overall sign and dimensional prefactors are suppressed.
    """
    triples = [(i, j, k) for i in AXES for j, k in PAIRS]
    col = {triple: j for j, triple in enumerate(triples)}
    mat = []
    for c in AXES:
        for a, b in PAIRS:
            row = [Fraction(0) for _ in triples]
            for i, j, k in product(AXES, repeat=3):
                if k == c and (min(i, j), max(i, j)) == (a, b):
                    row[col[(i, min(j, k), max(j, k))]] += 1
            mat.append(row)
    rank = 0
    det = Fraction(1)
    for j in range(len(triples)):
        pivot = next((i for i in range(rank, len(mat)) if mat[i][j]), None)
        if pivot is None:
            continue
        if pivot != rank:
            mat[pivot], mat[rank] = mat[rank], mat[pivot]
            det *= -1
        value = mat[rank][j]
        det *= value
        for i in range(rank + 1, len(mat)):
            ratio = mat[i][j]/value
            mat[i] = [u-ratio*v for u, v in zip(mat[i], mat[rank])]
        rank += 1
    check(len(mat) == len(triples) == rank == 18, "quadratic response lost rank")
    print(f"Quadratic response on symmetric Hessians: exact rank {rank}/18, |det|={abs(det)}")


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def scale(t, v):
    return tuple(t*x for x in v)


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b))


def length(v):
    return sqrt(dot(v, v))


def difference(a, b):
    return add(a, scale(-1., b))


def law(y):
    rem = exp(-y-BETA*y**3)
    return 1-rem, (1+3*BETA*y*y)*rem


def flux(p):
    return scale(law(length(p))[0], p)


def tangent(p, v):
    y = length(p)
    mu, slope = law(y)
    return add(scale(mu, v), scale(slope*dot(p, v)/y, p))


def integral_increment(p, v, n=256):
    # Simpson quadrature for the tangent integrated along the field segment.
    samples = [scale(1 if j in (0, n) else 4 if j % 2 else 2,
                     tangent(add(p, scale(j/n, v)), v)) for j in range(n+1)]
    return tuple(fsum(c)/(3*n) for c in zip(*samples))


def split_check():
    p = (0., 0., Y1)
    q = (0.12, -0.08, 0.17)
    r = (-0.05, 0.11, -0.06)
    qr = add(q, r)
    u = integral_increment(p, qr)
    u_split = add(integral_increment(p, q), integral_increment(add(p, q), r))
    exact = difference(flux(add(p, qr)), flux(p))
    err1, err2 = length(difference(u, u_split)), length(difference(u, exact))
    # Adding two tangents evaluated at different starting points does not
    # reproduce a single frozen tangent at the original starting point.
    defect = length(difference(tangent(p, qr),
                               add(tangent(p, q), tangent(add(p, q), r))))
    check(max(err1, err2) < 1e-12 and defect > 1e-4, "field split check failed")
    print(f"Integrated tangent: split error {err1:.3e}, flux-difference error {err2:.3e}")
    print(f"Starting-point tangent: split defect {defect:.10f}")


def endpoint_check():
    # q = h e_1. The e_3 component of A q is zero. Subtracting two close
    # values of mu is avoided by rationalizing y-y1 and using expm1.
    mu1, slope1 = law(Y1)
    print("h          secant / quadratic   endpoint / quadratic    endpoint / secant")
    for h in (0.1, 0.01, 0.001, 0.0001):
        y = sqrt(Y1**2+h*h)
        dz = (h*h/(y+Y1))*(1+BETA*(y*y+y*Y1+Y1**2))
        secant = Y1*(1-mu1)*(-expm1(-dz))
        endpoint = tangent((h, 0., Y1), (h, 0., 0.))[2]
        exact2 = slope1*h*h/2
        quadrature = integral_increment((0., 0., Y1), (h, 0., 0.))[2]
        check(abs(quadrature/secant-1) < 1e-12, "secant quadrature mismatch")
        print(f"{h:<10.4g} {secant/exact2:18.10f}  {endpoint/exact2:21.10f}"
              f"  {endpoint/secant:19.10f}")
    check(abs(secant/exact2-1) < 1e-7 and abs(endpoint/exact2-2) < 1e-7,
          "quadratic coefficients do not converge as expected")


def orientation_check():
    """Smooth bounded Gaussian example, nu=Lambda=U_star=a_star=1.

    In Y coordinates exp(w/2)=1+C exp(-sum_i b_i (Y_i-z_i)^2/[4(1-b_i)]).
    The heat convolution multiplies C by sqrt(prod(1-b_i)) and takes each
    precision b_i/(1-b_i) to b_i. All formulas here are analytic.
    """
    mu1, m1 = law(Y1)
    mu2, m2 = law(Y2)
    d1, d2 = mu1+Y1*m1, mu2+Y2*m2
    ratio = mu2/mu1
    alpha = (1+1/ratio)/2
    b = (1+alpha)/2
    theta = alpha/b
    coeff = (b, 0.5, 0.5)
    shift = -2*(Y2-Y1)*sqrt(d1)/theta
    k = sqrt(prod(1-x for x in coeff))
    amplitude = theta/(1-theta)*exp(shift**2/8)/k
    value = amplitude*k*exp(-coeff[2]*shift**2/4)
    frac = value/(1+value)
    new_y = Y1-frac*coeff[2]*shift/sqrt(d1)
    # The Hessian is diagonal at the origin because the shift is axial.
    hess = [-frac*x for x in coeff]
    hess[2] += frac*(1-frac)*(coeff[2]*shift)**2/2
    inherited = [1+x for x in hess]
    mu, mup = law(new_y)
    multipliers = (mu/mu1, mu/mu1, (mu+new_y*mup)/d1)
    extended = [1+u*v for u, v in zip(multipliers, hess)]
    check(abs(new_y-Y2) < 1e-13 and abs(hess[0]+alpha) < 1e-13,
          "Gaussian construction mismatch")
    check(1 < ratio < 2 and 0 < d2 < d1 and min(inherited) > 0,
          "invalid control")
    check(extended[0] < 0 < min(extended[1:]) and prod(extended) < 0,
          "single-axis orientation reversal missing")
    print(f"Gaussian: lambda={ratio:.12f}, alpha={alpha:.12f}, b={b:.12f}, theta={theta:.12f}")
    print(f"z_3={shift:.12f}, C={amplitude:.10f}, attained y={new_y:.12f}, d2/d1={d2/d1:.12f}")
    for label, eigen in (("Original", inherited), ("Extended", extended)):
        print(f"{label} eigenvalues: " + ", ".join(f"{x:.12f}" for x in eigen)
              + f"   determinant {prod(eigen):.12f}")


if __name__ == "__main__":
    quadratic_rank()
    split_check()
    endpoint_check()
    orientation_check()
    print("PASS")
