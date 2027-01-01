#!/usr/bin/env python3
"""Exact exterior recovery off criticality. Python 3.9+ standard library.

Import the formal spherical algebra included in this directory. Manufacture
a mixed exterior for the original map and for the local increment. Solve
the full exterior equations through inverse power eight by homogeneous
division. Recover eta, alpha and tau from the field alone.
This checks the coefficient identities, not a global existence claim.
Units have 4*pi*G=1. The cubic flux term is an independent stress test.
"""
from itertools import combinations_with_replacement
from fractions import Fraction as Q
import verify_anisotropic_exterior as a


def verify(eta, alpha, tau, m, increment):
    tensor = dict(zip(combinations_with_replacement(a.AX, 3),
                      map(Q, (3, -5, 2, 1, 7, -4, 6, 3, 4, -1))))
    x, y, z = a.N
    trace, cubic, _ = a.tensor_parts(tensor)
    angular_shape = trace-3*cubic

    def velocity(p):
        quadratic = a.contraction(tensor, p, p)
        return [p[i]-quadratic[i]/(2*alpha)+Q(5, 9)*a.dot(p, p)*p[i]
                for i in a.AX]

    def loads(h):
        w = -alpha*h
        phi = a.tilted_heat(w, tau)
        displacement = a.grad(phi)
        if increment:
            displacement = velocity(displacement)
        jac = [[displacement[i].derivative(j)+int(i == j) for j in a.AX]
               for i in a.AX]
        field = a.div(velocity(a.grad(w)))/alpha
        moved = eta*(a.det(jac)-1)/alpha
        return field, moved

    # Arbitrary decaying homogeneous modes at potential orders 2 through 5.
    h = (m*a.basis(1)+a.basis(2)*(x-2*y+z)/5+a.basis(3)*(x*y+y*z)
         +a.basis(4)*x*y*z + a.basis(5)*(x*x-y*y)*x*y)
    for j in [3, 4, 5, 6]:
        field, moved = loads(h)
        discrepancy = (field-moved).trim(j+2)
        a.check(all(order == j+2 and ell == 0
                    for order, ell, _ in discrepancy.data), "unexpected forcing")
        # This inverts only the leading Poisson operator. It uses neither
        # of the two scale estimators being checked.
        force = discrepancy.coeff(j+2)
        for degree, part in enumerate(a.projections(force, 8)):
            value = j*(j-1)-degree*(degree+1)
            term = part/value if value else a.LOG*part/(1-2*j)
            h += a.basis(j)*term/(1-eta)
    field, moved = loads(h)
    a.check(not (field-moved).trim(8), "exterior series does not solve equations")
    lap = a.lap(h)
    p = a.grad(h)
    mat = [a.grad(item) for item in p]
    B = a.lap(a.dot(p, p))/2 + a.e2(mat)
    P = lap.coeff(5)
    K = a.angular(5, P)
    a.check(a.lap(lap).coeff(7) == K and bool(K), "angular projection")
    a.check(B.coeff(6) == 3*m*m, "Hessian and energy coefficient")
    if increment:
        a.check(P == -m*m*angular_shape,"increment leading term")
        L = field
    else:
        term = next(iter(P.data))
        from_fifth = 1+m*m*angular_shape.data[term]/P.data[term]
        a.check(from_fifth==eta,"independent gain")
        L = field+from_fifth*lap
    a.check(not L.trim(5), "spurious low order")
    A = L.coeff(6).data[(0, 0, a.ORIGIN)]/(3*m*m)
    partial = L-A*B
    a.check(not partial.trim(6), "uncancelled order six")
    term = next(iter(K.data))
    C = -partial.coeff(7).data[term]/K.data[term]
    remainder = partial+C*a.lap(lap)
    a.check(not remainder.trim(7), "vector residual")
    constant = remainder.coeff(8).parity(0)
    found_tau = constant.data[(0,0,a.ORIGIN)]/(90*A*m*m)
    a.check(constant==a.poly(90*A*m*m*found_tau), "even eighth-order term")
    a.check(bool(remainder.parity(1)) == increment, "odd remainder")
    found_eta = C/(found_tau+int(increment)*C)
    found_alpha = A*found_tau/C
    a.check((found_eta,found_alpha,found_tau) == (eta,alpha,tau), "scale inversion")
    print("increment" if increment else "original ", "m", m,
          "gain",found_eta, "alpha",found_alpha, "tau",found_tau,
          "even coefficient", 90*A*m*m*found_tau,
          "residual through order 8 = 0")


if __name__ == "__main__":
    for flag in [False, True]:
        verify(Q(2, 5), Q(3, 2), Q(7, 3), Q(5, 4), flag)
        verify(Q(3, 2), Q(4, 5), Q(9, 7), Q(-2, 3), flag)
    print("PASS")
