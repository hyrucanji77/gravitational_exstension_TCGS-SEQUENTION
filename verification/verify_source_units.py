#!/usr/bin/env python3
"""Conditional reconstruction of isolated source units. Standard library only.

Every number is a manufactured code-unit control. No observation, physical
calibration or global existence claim is used. The primary finite reference
has eta=0, B=A and m=G*M0/D. The test constructs an exterior potential
through inverse order three directly from the divergence of the original
exponential flux, independently of the tensor formula used for inversion.

f(x)=h(L*x)/U_star, h(Y)=u(A**(1/2)*Y), b=lim |x| f(x).
zeta=U_star/(a_star*L), a=Lambda/L**2, theta=tau/L**2.
The dimensionless pair a,theta is supplied to the units test, not inferred
from the vacuum exterior. A separate source assignment must determine it.
"""
from decimal import Decimal as D, localcontext


BETA = D('0.45')
ZERO, ONE = D(0), D(1)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def close(value, target, tol=D('1e-31')):
    check(abs(value-target) <= tol*max(ONE, abs(target)), 'value mismatch')


def law(y):
    p = 1+3*BETA*y*y
    e = (-y-BETA*y**3).exp()
    return 1-e, p*e, (6*BETA*y-p*p)*e


def metric(y):
    mu, derivative, _ = law(y)
    transverse, longitudinal = mu.sqrt(), (mu+y*derivative).sqrt()
    return (transverse, transverse, longitudinal), mu*longitudinal


def axis_to_y(ratio_sq):
    lo, hi = D('0.001'), D('8')
    for _ in range(190):
        mid = (lo+hi)/2
        mu, derivative, _ = law(mid)
        if 1+mid*derivative/mu > ratio_sq:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def direction(z):
    return ((1-z*z).sqrt(), ZERO, z)


def profile(r, z, coeff):
    # h=m/r+c1*Y3/r^4+c3*Y3^3/r^6. Work with Cartesian derivatives.
    point = tuple(r*n for n in direction(z))
    value = ZERO
    gradient = [ZERO]*3
    hessian = [[ZERO]*3 for _ in range(3)]
    for index, (p, q) in enumerate(((0, 1), (1, 4), (3, 6))):
        weight = coeff[index]/r**q
        y = point[2]
        v = y**p if p else ONE
        d = p*y**(p-1) if p > 1 else D(p)
        dd = p*(p-1)*y**(p-2) if p > 1 else ZERO
        value += weight*v
        for i, yi in enumerate(point):
            gradient[i] += weight*(d*(i == 2) - q*v*yi/r**2)
            for j, yj in enumerate(point):
                hessian[i][j] += weight*(
                    dd*(i == 2)*(j == 2)
                    - q*d*((i == 2)*yj+(j == 2)*yi)/r**2
                    - q*v*(i == j)/r**2+q*(q+2)*v*yi*yj/r**4)
    return value, gradient, hessian


def divergence(r, z, coeff, roots, external, a_star):
    _, gradient, hessian = profile(r, z, coeff)
    # Explicit derivative DF evaluated at the total physical gradient.
    g = [gradient[i]/roots[i]+external*(i == 2) for i in range(3)]
    norm = sum(x*x for x in g).sqrt()
    mu, derivative, _ = law(norm/a_star)
    return sum((mu*(i == j)+derivative*g[i]*g[j]/(a_star*norm))
               *hessian[i][j]/(roots[i]*roots[j])
               for i in range(3) for j in range(3))


def exterior(m, roots, external, a_star):
    # Estimate the two cubic forcing samples using the odd part of the
    # full constitutive divergence for a pure monopole at a very large r.
    # Projection cancels the first even finite-radius error.
    r = D('1e10')
    def force(z):
        def sample(t):
            return divergence(r, t, (m, ZERO, ZERO), roots, external, a_star)
        return r**5*(sample(z)-sample(-z))/2
    # Laplacian of the order-three correction is
    # r^-5 * [4*c1*z+6*c3*z*(1-z^2)]. Solve at z=1 and z=1/2.
    c1 = -force(ONE)/4
    c3 = (-force(ONE/2)-2*c1)*4/9
    return m, c1, c3


def angular(z, y):
    # Dimensionless angular coefficient a_star*(t.n-3*T[n,n,n]).
    mu, first, second = law(y)
    d = mu+y*first
    a2 = first/(mu*d.sqrt())
    b2 = (2*first+y*second)/(d*d.sqrt())
    return (2*a2+b2)*z-3*(3*a2*z*(1-z*z)+b2*z**3)


def quadrature():
    # Four-node Gauss-Legendre exact for both polynomials of degree <=6.
    for sign in (-1, 1):
        x = ((15+sign*2*D(30).sqrt())/35).sqrt()
        weight = (18-sign*D(30).sqrt())/72
        yield -x, weight
        yield x, weight


def dimensionless_data(coeff, roots, L, U):
    # Independent shape is supplied in coordinates X/L. Averaging the two
    # ends of a diameter removes the odd third-order contribution.
    axis = []
    for i, z in [(0, ZERO), (2, ONE)]:
        radius = D(18)
        r = radius*L/roots[i]
        axis.append(radius*sum(profile(r, t, coeff)[0]/U for t in [z, -z])/2)
    samples = []
    for z, weight in quadrature():
        radius = D(15)
        _, _, H = profile(radius*L, z, coeff)
        P_f = radius**5*L**2*sum(H[i][i] for i in range(3))/U
        samples.append((z, weight, P_f))
    return axis, samples


def recover(data, G, M0, external, a, theta):
    (u_perp, u_parallel), samples = data
    y_e = axis_to_y((u_parallel/u_perp)**2)
    roots, determinant = metric(y_e)
    b = u_perp/roots[0]
    numerator = sum(weight*P*angular(z, y_e) for z, weight, P in samples)
    denominator = sum(weight*angular(z, y_e)**2 for z, weight, _ in samples)
    zeta = -numerator/(b*b*denominator)
    check(zeta > 0, 'positive normalization required')
    for z, _, P in samples:
        close(P, -zeta*b*b*angular(z, y_e))
    m = G*M0/determinant
    a_star = external/y_e
    L = (m/(b*zeta*a_star)).sqrt()
    U = m/(b*L)
    return y_e, determinant, b, zeta, L, U, a*L**2, L*theta.sqrt()


def main():
    # Manufactured code units. xi, H and c are used only for an additional
    # consistency check of the shared-length curvature convention.
    c, xi, H = D(10), D('0.05'), D('0.6')
    L, U, b, G = D(2), D('1.2'), D('0.9'), D('0.8')
    a_star, y_e = xi*c*c*H/L, D('1.8')
    external = a_star*y_e
    roots, determinant = metric(y_e)
    m = U*L*b
    M0 = determinant*m/G
    a, nu = D('0.45'), D('0.2')
    theta = a*nu
    coeff = exterior(m, roots, external, a_star)
    data = dimensionless_data(coeff, roots, L, U)
    print('Finite reference, eta=0. All quantities in manufactured code units.')
    print('Exterior h=m/r+(c1*z+c3*z^3)/r^3, z=Y3/r')
    print('m={:.12f} c1={:.12f} c3={:.12f}'.format(*coeff))
    previous = None
    for r in map(D, (12, 24, 48, 96, 192, 384)):
        # Sample additional directions, independently of the two used in
        # manufacturing the exterior and the four used in its inversion.
        error = max(abs(r**5*divergence(r, D(i)/7, coeff, roots, external, a_star))
                    for i in range(-7, 8))
        print('r={:3.0f} max |r^5 div F|={:.8e}'.format(r, error))
        if previous is not None:
            check(D('3.7') < previous/error < D('4.3'), 'convergence failure')
        previous = error
    answer = recover(data, G, M0, external, a, theta)
    true = (y_e, determinant, b, U/(a_star*L), L, U, a*L*L, L*theta.sqrt())
    for got, expected in zip(answer, true):
        close(got, expected)
    print('Input a={:.8f} theta={:.8f} M0={:.12f}'.format(a, theta, M0))
    print('Recovered y_e={:.12f} D={:.12f} b={:.12f} zeta={:.12f}'.format(*answer[:4]))
    print('L={:.12f} U_star={:.12f} Lambda={:.12f} sqrt(tau)={:.12f}'.format(*answer[4:]))
    _, det, mono, zeta, _, _, _, ell = answer
    close(ell, G*M0*theta.sqrt()/(det*c*c*mono*zeta*xi*H))
    close(ell, (a*L*L*nu).sqrt())
    # Coordinate reparametrization f'(x)=f(k*x), L'=kL.
    k = D('2.5')
    data2 = dimensionless_data(coeff, roots, k*L, U)
    alt = recover(data2, G, M0, external, a/k**2, theta/k**2)
    for got, expected in zip(alt, (y_e, det, b/k, zeta/k, k*L, U, a*L**2, ell)):
        close(got, expected)
    print('Coordinate change L -> {:.1f} L gives the same sqrt(tau)={:.12f}'.format(k, alt[-1]))
    # Geometric homothety: the dimensionless shape and a,theta are kept,
    # but the independently given physical units M0,p_e change together.
    scaled = recover(data, G, k*M0, external/k, a, theta)
    for got, expected in zip(scaled, (y_e, det, b, zeta, k*L, U, a*(k*L)**2, k*ell)):
        close(got, expected)
    print('Same dimensionless data, M0 -> {:.1f} M0 and p_e -> p_e/{:.1f} give sqrt(tau)={:.12f}'.format(k, k, scaled[-1]))
    print('PASS')


if __name__ == '__main__':
    with localcontext() as ctx:
        ctx.prec = 80
        main()
