#!/usr/bin/env python3
"""Exact exterior checks in three dimensions for the modified critical map.

Python 3.9+, standard library. No observations or fitted inputs. All computations
are rational and formal in inverse radius through order eight. The manufactured
angular data test the equations as functions on the full sphere. They do not
assert that an interior solution exists with those data.

Conventions
  w = -k/r + u/r**2 + v/r**3 + (b + a*log(r/sqrt(tau)))/r**4
  V(p) = p - T[p,p]/(2*gamma) + a cubic test vector
  phi = 2*tau*log(exp(tau*Delta) exp(w/(2*tau)))
  F = det(I + D V(grad phi)) - 1 - div V(grad w)
where D in the determinant is the spatial Jacobian. Thus F is minus the
field-minus-readout residual in the exterior. The log shift by sqrt(tau)
defines the convention for b. Coefficients for h follow by dividing by
-gamma. The direct series evaluation uses the heat operation and the
Jacobian. The second calculation uses angular harmonic projections.
"""
from fractions import Fraction as Q
from itertools import product

AX = (0, 1, 2)
LIMIT = 8
ORIGIN = (0, 0, 0)


def check(test, message):
    if not test:
        raise ArithmeticError(message)


def accumulate(data, j, l, p, value):
    # Basis r^(-j) log(r/sqrt(tau))^l x^p0 y^p1 z^p2 with (x,y,z)=n.
    # The exact quotient z^2 = 1-x^2-y^2 makes equality on S^2 canonical.
    if j > LIMIT or not value:
        return
    x, y, z = p
    if z >= 2:
        accumulate(data, j, l, (x, y, z-2), value)
        accumulate(data, j, l, (x+2, y, z-2), -value)
        accumulate(data, j, l, (x, y+2, z-2), -value)
        return
    key = j, l, p
    data[key] = data.get(key, 0) + value
    if not data[key]:
        del data[key]


class Poly:
    def __init__(self, data):
        self.data = data

    def __bool__(self):
        return bool(self.data)

    def __eq__(self, other):
        return self.data == poly(other).data

    def __add__(self, other):
        out = self.data.copy()
        for (j, l, p), c in poly(other).data.items():
            accumulate(out, j, l, p, c)
        return Poly(out)

    __radd__ = __add__

    def __neg__(self):
        return Poly({key: -c for key, c in self.data.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (int, Q)):
            if not other:
                return Poly({})
            return Poly({key: c*other for key, c in self.data.items()})
        out = {}
        for (j, l, p), c in self.data.items():
            for (k, m, q), d in other.data.items():
                if j+k <= LIMIT:
                    ijk = (p[0]+q[0], p[1]+q[1], p[2]+q[2])
                    accumulate(out, j+k, l+m, ijk, c*d)
        return Poly(out)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (Q(1)/other)

    def trim(self, bound):
        return Poly({key: c for key, c in self.data.items() if key[0] <= bound})

    def coeff(self, j, l=0):
        return Poly({(0, 0, p): c for (k, m, p), c in self.data.items()
                     if (k, m) == (j, l)})

    def parity(self, parity):
        return Poly({key: c for key, c in self.data.items()
                     if sum(key[2]) % 2 == parity})

    def derivative(self, axis):
        # Cartesian differentiation of the radial, logarithmic and angular factors.
        out = {}
        for (j, l, p), c in self.data.items():
            q = list(p)
            q[axis] += 1
            accumulate(out, j+1, l, tuple(q), -(j+sum(p))*c)
            if l:
                accumulate(out, j+1, l-1, tuple(q), l*c)
            if p[axis]:
                q[axis] -= 2
                accumulate(out, j+1, l, tuple(q), p[axis]*c)
        return Poly(out)


def basis(j=0, l=0, p=ORIGIN):
    return Poly({(j, l, p): Q(1)})


def poly(value):
    return value if isinstance(value, Poly) else basis()*Q(value)


N = [basis(p=tuple(int(i == j) for j in AX)) for i in AX]
LOG = basis(l=1)
ONE = basis()
ZERO = Poly({})


def grad(f):
    return [f.derivative(i) for i in AX]


def dot(v, w):
    return sum(p*q for p, q in zip(v, w))


def div(v):
    return sum(v[i].derivative(i) for i in AX)


def lap(f):
    return div(grad(f))


def S(f):
    return lap(f).coeff(2)


def angular(j, f):
    return S(f) + j*(j-1)*f


def D(j, f):
    return [g.coeff(j+1) for g in grad(basis(j)*f)]


def Ddot(j, vec):
    return div([basis(j)*g for g in vec]).coeff(j+1)


def e2(mat):
    return sum(mat[i][i]*mat[j][j] - mat[i][j]*mat[j][i]
               for i, j in [(0, 1), (1, 2), (2, 0)])


def det(mat):
    p, q, r = mat
    return (p[0]*(q[1]*r[2]-q[2]*r[1])
            + p[1]*(q[2]*r[0]-q[0]*r[2])
            + p[2]*(q[0]*r[1]-q[1]*r[0]))


def tilted_heat(w, tau):
    # Only terms through r^-6 can affect the residual through r^-8.
    series = term = ONE
    for j in range(1, 7):
        term = (term*w/(2*tau*j)).trim(6)
        series += term
    heat = term = series
    for j in range(1, 4):
        term = (lap(term)*tau/j).trim(6)
        heat += term
    correction, power = ZERO, ONE
    for j in range(1, 7):
        power = (power*(heat-1)).trim(6)
        correction += ((-1)**(j+1))*power/j
    return 2*tau*correction


def contraction(tensor, a, b):
    return [sum(tensor[tuple(sorted((i, j, l)))] * a[j] * b[l]
                for j, l in product(AX, repeat=2)) for i in AX]


def residual(w, tau, gamma, tensor, cubic=0):
    def V(p):
        q = contraction(tensor, p, p)
        c = cubic*dot(p, p)
        return [p[i] - q[i]/(2*gamma) + c*p[i] for i in AX]
    phi = tilted_heat(w, tau)
    field = div(V(grad(w)))
    moved = V(grad(phi))
    mat = [[moved[i].derivative(j)+int(i == j) for j in AX] for i in AX]
    return det(mat)-1-field


def projections(f, highest=6):
    # Polynomial spectral projectors in the spherical Laplacian. A mode
    # check and reconstruction detect any missing higher-degree harmonic.
    eig = [-j*(j+1) for j in range(highest+1)]
    blocks = []
    for j, val in enumerate(eig):
        y = f
        for i, z in enumerate(eig):
            if i != j:
                y = (S(y)-z*y)/(val-z)
        check(S(y) == val*y, 'projection is not a pure harmonic')
        blocks.append(y)
    check(sum(blocks) == f, 'incomplete angular decomposition')
    return blocks


def multipliers(j, ell):
    # r^-j at potential order j. The second multiplier arises from
    # differentiating the exponent alpha (evaluated at alpha=-j).
    m = j*(j-1)-ell*(ell+1)
    n = (j+2)*(j+1)-ell*(ell+1)
    return m*n, (1-2*j)*n-(2*j+3)*m


def tensor_parts(tensor):
    trace = [sum(tensor[tuple(sorted((i, i, j)))] for i in AX) for j in AX]
    linear = dot(trace, N)
    cubic = dot(N, contraction(tensor, N, N))
    return linear, cubic, cubic-Q(3, 5)*linear


def angular_forcing(k, tau, gamma, tensor, u, v):
    c4 = tau*angular(2, u)+k*k/2
    c5 = tau*angular(3, v)-2*k*u
    c6 = (-3*k*v + dot(D(2, u), D(2, u))/2
          + tau*tau*angular(4, angular(2, u))/2 + 3*tau*k*k)
    hessian = [D(3, g) for g in D(2, u)]
    tn, tnnn, _ = tensor_parts(tensor)
    mixed = Ddot(7, contraction(tensor, N, D(4, c4)))
    f6 = angular(4, c4) - 3*k*k
    f7 = angular(5, c5) + k*(16*u-S(u))
    f8 = (angular(6, c6)+k*(30*v-S(v))+e2(hessian)
          - k*mixed/gamma + k**3*(tn+3*tnnn)/gamma)
    return f6, f7, f8


def exact_case(label, k, tau, gamma, tensor, u1, u3, v2, v4, cancel=False):
    k, tau, gamma = map(Q, [k, tau, gamma])
    tn, _, h3 = tensor_parts(tensor)
    if cancel:
        u3 = -6*k*tau*h3/gamma
    for ell, mode in enumerate([ONE, u1, v2, u3, v4]):
        check(S(mode) == -ell*(ell+1)*mode, 'invalid angular input')
    u0 = -k*k/(8*tau)
    u = u0 + u1 + u3
    v = k*u0/(5*tau) + k*(u1+u3)/(4*tau) + v2 + v4
    w = -k*basis(1)+u*basis(2)+v*basis(3)
    f6, f7, force = angular_forcing(k, tau, gamma, tensor, u, v)
    check(not f6 and not f7, 'equations at degree 6 or 7')
    raw = residual(w, tau, gamma, tensor)
    check(raw == basis(8)*force, 'angular forcing differs from full series')
    z = u1+u3
    odd = -k*k*(25*z+2*S(z))/tau - k**3*(3*tn/5+6*h3)/gamma
    check(odd == force.parity(1), 'odd forcing mismatch')
    modes = projections(force)
    a = b = ZERO
    for ell, block in enumerate(modes):
        lam, mu = multipliers(4, ell)
        if not lam:
            a += -block/(tau*mu)
        else:
            b += -block/(tau*lam)
    check(a == -k*k*u3/(126*tau*tau)-k**3*h3/(21*tau*gamma),
          'logarithmic coefficient')
    check(projections(b)[1] == (21*k*k*u1/tau+3*k**3*tn/(5*gamma))/(280*tau),
          'degree-one constant coefficient')
    check(not modes[5], 'unexpected logarithmic degree-five forcing')
    if cancel:
        check(not a, 'octupole cancellation')
    if label == 'radial lower orders':
        check(projections(b)[0] == -k*k/8 - 17*k**4/(2880*tau**3),
              'radial mean at order four')
    if label == 'mixed modes':
        check(all(modes[j] for j in [0, 1, 2, 3, 4, 6]),
              'manufactured case must exercise every forced degree')
    # Independent homogeneous solutions of degrees 3 and 5 at order 4.
    x, y, z = N
    b3 = x*y*z
    b5 = z*(x*x*x*x - 6*x*x*y*y + y*y*y*y)
    check(S(b3) == -12*b3 and S(b5) == -30*b5, 'homogeneous inputs')
    result = w + basis(4)*(b + b3 + b5 + a*LOG)
    # Include a cubic term to check its cancellation in the exact Jacobian.
    check(not residual(result, tau, gamma, tensor, Q(7, 5)),
          'residual through order eight is nonzero')
    print(label + ': nonzero forcing degrees', [j for j, mode in enumerate(modes) if mode])
    print('  log coefficient degree', '3' if a else 'none')
    print('  exact residual coefficients through inverse power 8 all vanish')
    if label == 'mixed modes':
        # Taylor expansion under an independent translation of the origin.
        shift = [Q(1, 7), -Q(1, 4), Q(3, 5)]
        moved = term = result
        for j in range(1, 4):
            term = dot(shift, grad(term)).trim(4)/j
            moved += term
        check(moved.coeff(2) == u+k*dot(shift, N), 'dipole shift')
        check(moved.coeff(4, 1) == a, 'log coefficient depends on origin')
        check(not residual(moved, tau, gamma, tensor), 'translated series')
        print('  translation check passed for shift (1/7,-1/4,3/5)')


def main():
    x, y, z = N
    # Rational full-symmetry test tensor, with entries ordered by the
    # unordered index triples. The values are algebraic tests only.
    indices = sorted({tuple(sorted(idx)) for idx in product(AX, repeat=3)})
    tensor = dict(zip(indices, map(Q, [3, -5, 2, 1, 7, -4, 6, 3, 4, -1])))
    for j in (2, 3, 4):
        roots = [ell for ell in range(11) if not multipliers(j, ell)[0]]
        check(roots == [j-1, j+1], 'unexpected homogeneous degrees')
        print('inverse order', j, 'homogeneous degrees', roots,
              'log multipliers', [multipliers(j, ell)[1] for ell in roots])
    exact_case('radial lower orders', 1, 1, 1, tensor, ZERO, ZERO, ZERO, ZERO)
    u1 = x - y/2 + z/3
    u3 = x*y*z + (x*x*x-3*x*y*y)/3 + (5*z*z*z - 3*z)/7
    v2 = x*z-2*y*z+(x*x-y*y)/5
    v4 = x*x*x*x - 6*x*x*y*y + y*y*y*y + y*z*(y*y-z*z)/3
    exact_case('mixed modes', Q(5, 4), Q(7, 3), Q(3, 2), tensor, u1, u3, v2, v4)
    exact_case('cancelled resonance', -2, Q(4, 3), Q(5, 2), tensor, u1, u3, v2, v4, True)
    print('PASS')


if __name__ == '__main__':
    main()
