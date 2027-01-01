#!/usr/bin/env python3
"""Exact finite-amplitude scale recovery from a formal critical exterior.

Run with Python 3.9+ beside verify_anisotropic_exterior.py. Only the
standard library and that companion program are needed. Its Cartesian
differentiation, exponential heat series and full Jacobian generate
test profiles. The inverse uses measured coefficients of h alone and
integrates angular polynomials by the uniform sphere moments.

The tests verify the coefficient identities for formal exteriors.
No global solution, source assignment or physical calibration is inferred.
"""
from fractions import Fraction as Q
from itertools import product
from math import prod

from verify_anisotropic_exterior import (
    AX, LOG, N, ZERO, basis, dot, grad, multipliers, projections, residual,
)


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def odd_product(end):
    return prod(range(1, end + 1, 2))


def mean(polynomial):
    """Sphere average of a polynomial, without a harmonic projector."""
    result = Q(0)
    for (j, power, exponents), factor in polynomial.data.items():
        require((j, power) == (0, 0), "angular coefficient expected")
        if any(i % 2 for i in exponents):
            continue
        numerator = prod(odd_product(i - 1) for i in exponents)
        denominator = odd_product(sum(exponents) + 1)
        result += factor * Q(numerator, denominator)
    return result


def recover(h):
    """Infer scales without taking gamma, tau or the tensor as input."""
    m = mean(h.coeff(1))
    b = h.coeff(2)
    b0 = mean(b)
    b1 = 3 * dot([mean(b * n) for n in N], N)
    b3 = b - b0 - b1
    d0 = mean(h.coeff(4))
    require(m != 0 and b0 > 0, "mass or second-order sign condition")
    require(mean(h.coeff(4, 1)) == 0, "logarithmic monopole")
    require(mean(b1*b3) == 0, "mixed angular moments")
    correction = (136*b0*b0 + 45*mean(b1*b1) + 70*mean(b3*b3)) / (45*m*m)
    tau = d0/b0 - correction
    require(tau > 0, "nonpositive inferred squared length")
    return tau, 8*tau*b0/(m*m), m, b0, d0, b1, b3


def exterior(k, tau, gamma, tensor, u1, u3, v2, v4):
    """Solve the full formal order-eight equation, including its log."""
    u0 = -k*k/(8*tau)
    u = u0 + u1 + u3
    v = k*u0/(5*tau) + k*(u1+u3)/(4*tau) + v2 + v4
    w = -k*basis(1) + u*basis(2) + v*basis(3)
    # The raw forcing comes from exp, convolution, log and determinant.
    # In particular this does not call the reduced angular forcing formula.
    cubic = Q(7, 5)
    raw = residual(w, tau, gamma, tensor, cubic)
    require(raw == basis(8)*raw.coeff(8), "lower orders have not vanished")
    a4 = b4 = ZERO
    for degree, block in enumerate(projections(raw.coeff(8))):
        main, log = multipliers(4, degree)
        if main:
            b4 -= block / (tau * main)
        else:
            a4 -= block / (tau * log)
    w += basis(4) * (b4 + LOG*a4)
    require(not residual(w, tau, gamma, tensor, cubic),
            "uncancelled coefficient of the full residual through order eight")
    return -w/gamma


def translated(h, shift):
    """Taylor re-expansion of h(Y+shift) through inverse radius four."""
    moved = term = h
    for j in range(1, 4):
        term = dot(shift, grad(term)).trim(4)/j
        moved += term
    return moved


def verify(label, h, tau, gamma, tensor, check_shift=False):
    measured, coupling, m, b0, d0, b1, b3 = recover(h)
    require((measured, coupling) == (tau, gamma), "scale mismatch")
    print(f"{label}: m={m}  b0={b0}  d0={d0}")
    print(f"  recovered tau={measured}  gamma={coupling}  nu*U_star={measured/coupling}")
    if not check_shift:
        return
    require(b1 and b3 and h.coeff(4, 1), "mixed tests require nonzero modes")
    # Changing the log reference shifts d by a multiple of the log mode.
    rereferenced = h + Q(4, 9)*basis(4)*h.coeff(4, 1)
    require(recover(rereferenced) == recover(h), "log length changed the result")
    shift = [Q(1, 7), -Q(1, 4), Q(3, 5)]
    moved = translated(h, shift)
    result = recover(moved)
    require(result[:4] == (tau, gamma, m, b0), "translation changed the result")
    require(result[4] != d0 and result[5] == b1 - m*dot(shift, N)
            and result[6] == b3, "unexpected translation of angular data")
    require(not residual(-gamma*moved, tau, gamma, tensor, Q(7, 5)),
            "translated full residual")
    print(f"  shifted d0={result[4]}  recovered tau={result[0]}  gamma={result[1]}")
    print("  log reference, translation and translated full residual passed")


def main():
    x, y, z = N
    keys = sorted({tuple(sorted(idx)) for idx in product(AX, repeat=3)})
    tensor = dict(zip(keys, map(Q, [3, -5, 2, 1, 7, -4, 6, 3, 4, -1])))
    zero_tensor = {key: Q(0) for key in keys}
    radial = exterior(Q(1), Q(1), Q(1), zero_tensor, ZERO, ZERO, ZERO, ZERO)
    require(radial.coeff(4) == basis()*Q(377, 2880), "radial quartic coefficient")
    verify("Spherical", radial, Q(1), Q(1), zero_tensor)
    u1 = x - y/2 + z/3
    u3 = x*y*z + (x*x*x-3*x*y*y)/3 + (5*z*z*z - 3*z)/7
    v2 = x*z-2*y*z+(x*x-y*y)/5
    v4 = x*x*x*x - 6*x*x*y*y + y*y*y*y + y*z*(y*y-z*z)/3
    for k, tau, gamma in [(Q(5, 4), Q(7, 3), Q(3, 2)),
                          (Q(-3, 2), Q(9, 5), Q(2, 7))]:
        h = exterior(k, tau, gamma, tensor, u1, u3, v2, v4)
        verify("Mixed angular modes", h, tau, gamma, tensor, check_shift=(k > 0))
    print("PASS")


if __name__ == "__main__":
    main()
