#!/usr/bin/env python3
"""Zero external field, zero floor. Python 3.9+, standard library only.

This prescribed radial exterior has G = a_* = M = Lambda = U_* = 1,
4*pi*G*rho_bar = 1 and beta = 9/20. It tests the unsmoothed increment
at eta = 1. It is neither a regular global source nor a feedback solution.
The constitutive inverse uses sign-certified bisection with rational bounds.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import permutations
from math import fsum, pi, sqrt

AXES = range(3)


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def det(a):
    return sum((-1)**sum(p[i] > p[j] for i in AXES for j in AXES if i < j)
               * a[0][p[0]]*a[1][p[1]]*a[2][p[2]] for p in permutations(AXES))


def matrix(f):
    return [[f(i,j) for j in AXES] for i in AXES]


def multiply(a,b):
    return matrix(lambda i,j: sum(a[i][k]*b[k][j] for k in AXES))


def jacobian(l):
    return det(matrix(lambda i,j: l[i][j]+int(i == j)))


def trace(l):
    return sum(l[i][i] for i in AXES)


def e2(l):
    return (trace(l)**2-trace(multiply(l,l)))/2


def algebra():
    # Check the polynomial in K/r^3 at general rational directions.
    for a,b,c in [(1,0,0), (2,3,6), (1,-4,8), (-4,4,7)]:
        length = int(sqrt(a*a+b*b+c*c))
        n = [Q(x,length) for x in (a,b,c)]
        require(sum(x*x for x in n) == 1, "direction is not normalized")
        l = matrix(lambda i,j: int(i == j)-3*n[i]*n[j])
        require((trace(l),e2(l),det(l)) == (0,-3,-2), "minor identity")
        for k in [Q(-1,2),Q(1,5),Q(1,2),Q(2,3)]:
            j = jacobian(matrix(lambda i,x: k*l[i][x]))
            require(j == (1-2*k)*(1+k)**2, "Jacobian factorization")
    print("Exact trace, second minor, determinant: 0 -3 -2")
    print("J = (1-2K/r^3)(1+K/r^3)^2; K=1 gives J>0 for r>2^(1/3)")


def angular():
    # h(n) = n_3 = z and b = -1. Leading radial flux has zero divergence.
    # The tangential divergence is d/dz[(1-z^2) sqrt(2-z^2)].
    m = 4096
    def sums(z):
        w = sqrt(2-z*z)
        d = -2*z*w-z*(1-z*z)/w
        return abs(d), z*d, w*(1-z*z)
    def term(i, j):
        z = -1+2*i/m
        return (1 if i == 0 or i == m else 4 if i % 2 else 2)*sums(z)[j]
    norm, pairing, energy = [4*pi/(3*m)*fsum(term(i,j) for i in range(m+1))
                             for j in range(3)]
    require(abs(norm-4*pi*sqrt(2)) < 1e-10, "absolute angular flux")
    require(energy>0 and abs(pairing+energy)<1e-10, "angular energy")
    print("h=z, b=-1: absolute angular coefficient %.12f, energy %.12f"
          % (norm, energy))
    print("Angular integration-by-parts error %.4e" % abs(pairing+energy))


BITS = 256
DEN = 1 << BITS
SCALE = 1 << 400


def sign_of_load(j,r):
    # y=j/DEN, t=y+(9/20)y^3=N/D. 0 <= t <= 1.45.
    # For exp(-t) the alternating partial sums at orders 127 and 128
    # bracket the exact value. Each term is rounded outward in integers
    # with denominator SCALE. No floating-point exponential is used here.
    n, d = j*(20*DEN**2+9*j**2), 20*DEN**3
    lo = hi = low_sum = high_sum = SCALE
    for k in range(1,129):
        v = k*d
        lo,hi = lo*n//v, (hi*n+v-1)//v
        if k % 2:
            low_sum -= hi
            high_sum -= lo
        else:
            if k < 128:
                low_sum += lo
            high_sum += hi
    # Sign of r^2 y (1 - exp(-t)) - 1
    if r*r*j*(SCALE-high_sum) > DEN*SCALE:
        return 1
    if r*r*j*(SCALE-low_sum) < DEN*SCALE:
        return -1
    raise ArithmeticError("unresolved sign, increase precision")


def inverse(r):
    # mu + y mu' > 0 on y > 0 so there is a unique root in the bracket.
    a, b = 0, DEN
    require(sign_of_load(a,r)<0<sign_of_load(b,r), "initial bracket")
    while b-a>1:
        j = (a+b)//2
        if sign_of_load(j,r) < 0:
            a = j
        else:
            b = j
    require(sign_of_load(a,r)<0<sign_of_load(b,r), "final bracket")
    return Decimal(a+b)/(2*DEN)


def radial():
    print("Inversion of y mu(y)=1/r^2 with certified bracket width 2^-256")
    print("      r                 y               r*y         r^6 (J-1)")
    with localcontext() as ctx:
        ctx.prec = 110
        beta = Decimal(9)/20
        n = [Decimal(j)/7 for j in (2,3,6)]
        errors = []
        for r in [2,4,10,100,10000]:
            y = inverse(r)
            f = (-y-beta*y**3).exp()
            mu, slope = 1-f, (1+3*beta*y*y)*f
            # u'=-y. Implicit differentiation of the prescribed load
            # gives u''. Form the physical Hessian and DF separately.
            upp = 2/(r**3*(mu+y*slope))
            h = matrix(lambda i,j: (upp+y/r)*n[i]*n[j] - (y/r)*int(i==j))
            tangent = matrix(lambda i,j: mu*int(i==j) + y*slope*n[i]*n[j])
            df = multiply(tangent,h)
            dv = matrix(lambda i,j: -df[i][j])
            j = jacobian(dv)
            x = Decimal(1)/r**3
            require(j>0, "orientation failure")
            errors.append(max(abs(r*r*y*mu-1),abs(r**6*trace(df)),
                              abs(r**6*(j-1)+3+2*x)))
            print("%7d  %16.12f  %16.12f  %16.12f" % (r,y,r*y,r**6*(j-1)))
        require(max(errors)<Decimal("1e-58"), "constitutive flux or determinant")
        print("Max scaled equation or determinant error %.5e" % max(errors))


if __name__ == "__main__":
    algebra()
    angular()
    radial()
    print("PASS")
