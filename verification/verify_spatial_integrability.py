#!/usr/bin/env python3
"""Spatial gradient test for a homogeneous quadratic displacement in R^3.

Python 3.9+, rational polynomial coefficients. No external dependencies.
Each of 18 columns represents the vector r^(-6) Q(Y) with one nonzero
quadratic monomial. After multiplication by r^8, the skew derivative and
divergence are cubic. We compute both maps on the full sphere identically.
"""
from itertools import combinations, combinations_with_replacement
from fractions import Fraction as F
from math import exp, sqrt

axis = range(3)
pairs = tuple(combinations_with_replacement(axis, 2))
triples = tuple(combinations_with_replacement(axis, 3))
skew = tuple(combinations(axis, 2))


def rank(rows):
    a = [list(map(F, r)) for r in rows]
    i = 0
    for j in range(len(a[0])):
        k = next((t for t in range(i, len(a)) if a[t][j]), None)
        if k is None:
            continue
        a[i], a[k] = a[k], a[i]
        a[i] = [x/a[i][j] for x in a[i]]
        for t in range(i+1, len(a)):
            s = a[t][j]
            a[t] = [x-s*y for x, y in zip(a[t], a[i])]
        i += 1
    return i


def check(x, msg):
    if not x:
        raise ArithmeticError(msg)


def derivative(q, i, j, powers):
    # r^8 (d/dY_j) [r^(-6) Q_i] = r^2 d_j Q_i - 6 Y_j Q_i
    ans = F(0)
    for pair, coeff in zip(pairs, q[6*i:6*i+6]):
        if tuple(sorted(pair+(j,))) == powers:
            ans -= 6*coeff
        for k in (0, 1):
            if pair[k] == j:
                for l in axis:
                    if tuple(sorted((l,l,pair[1-k]))) == powers:
                        ans += coeff
    return ans


def maps(q):
    curl = [derivative(q,i,j,m)-derivative(q,j,i,m)
            for i,j in skew for m in triples]
    div = [sum(derivative(q,i,i,m) for i in axis) for m in triples]
    return curl, div


def basis(a):
    # Q(Y)=|Y|^2 e_a - 4 Y_a Y
    return [int(i==a and j==k)-4*int(tuple(sorted((a,i)))==(j,k))
            for i in axis for j,k in pairs]


def dipole(a):
    return [sum(tuple(sorted((i,i,a)))==m for i in axis) for m in triples]


def main():
    cols = [maps([int(i==j) for i in range(18)]) for j in range(18)]
    c = list(zip(*(a for a,b in cols)))
    d = list(zip(*(b for a,b in cols)))
    rq, rqd = rank(c),rank(c+d)
    check((rq,rqd)==(15,18),'unexpected skew or joint rank')
    fields = [basis(j) for j in axis]
    check(rank(fields)==3,'dependent test directions')
    for j in axis:
        curl, divergence = maps(fields[j])
        check(not any(curl) and divergence==[4*x for x in dipole(j)],'dipole mismatch')
    print('Quadratic vector dimension 18, skew rank',rq,'joint rank',rqd)
    print('Gradient kernel dimension 3, divergence exactly 4 (c.Y) |Y|^2 after scaling')
    y, beta = 1.8,.45
    e = exp(-y-beta*y**3)
    mu = 1-e
    m1 = e*(1+3*beta*y**2)
    m2 = e*(6*beta*y-(1+3*beta*y*y)**2)
    t = mu+y*m1
    a2 = m1/(mu*sqrt(t))
    b2 = (2*m1+y*m2)/(t**1.5)
    print('Dimensionless k=gamma=a_*=1, y_e=1.8, beta=0.45, delta=0')
    print('Transverse skew coefficient (3,1) %.12f' % (3*a2))
    print('Cubic harmonic factor B2-3A2 %.12f' % (b2-3*a2))
    check(3*a2>0 and b2<3*a2,'missed curl or octupole')
    print('PASS')


if __name__ == '__main__':
    main()

