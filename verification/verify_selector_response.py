#!/usr/bin/env python3
"""Recover the selector response from independently evaluated determinants.

The numerical control uses a prescribed trigonometric field on a 2 pi torus,
the constant matched tensor and fixed regularization. Determinants use
Fourier heat sums at positive selector values, without the response formulas
used in the inverse. The test units have 4 pi G rho_bar = 1, so eta = alpha
with alpha = Lambda/U_*. The examples carry no physical calibration.
Python 3.9+ standard library only.
"""

from decimal import Decimal as D, localcontext
from itertools import product
from math import factorial


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def project(y, x):
    return dot(y, x)/dot(x, x)


def remove(y, x):
    scale = project(y, x)
    return [v-scale*u for v, u in zip(y, x)]


def heat_weights(z, nmax):
    # Fourier cosine coefficients of exp(z cos theta). Combine the two
    # opposite frequencies for n > 0. No special-function package needed.
    out = []
    half = z/2
    for n in range(nmax+1):
        term = (half**n if n else D(1))/factorial(n)
        value = term
        k = 0
        while abs(term) > D('1e-105'):
            k += 1
            term *= half*half/(k*(n+k))
            value += term
        out.append(2*value if n else value)
    return out


def field():
    # External field along axis 3. The applied potential is the sum
    # cos x + (3/5) cos(2 y) - (1/4) cos(3 z).
    y, beta = D('1.8'), D('.45')
    e = (-y-beta*y**3).exp()
    mu = 1-e
    para = mu+y*(1+3*beta*y*y)*e
    # Eigenvalues of -D_A on the individual harmonics.
    return (mu, 4*mu, 9*para), (D(1), D('.6'), D('-.25'))


def observe(alpha, tau, bend, eig, amps, h, nmax):
    # Index selectors by r(a) = a + bend*a*(1-a). Both endpoints are fixed.
    # Evaluate all extrema of the independent cosines. The heat function
    # factorizes, first spatial derivatives vanish, and the Jacobian is
    # a product of three scalar derivatives. No selector derivative is used.
    rows = list(product((1, -1), repeat=len(amps)))
    spectra = [heat_weights(-alpha*v/(2*tau), nmax) for v in amps]
    samples = []
    for j in range(5):
        a = j*h
        r = a+bend*a*(1-a)
        axes = []
        for lam, spectrum in zip(eig, spectra):
            damped = [b*(-r*tau*lam*n*n).exp() for n, b in enumerate(spectrum)]
            both = {}
            for sign in (1, -1):
                coefficients = [b*sign**n for n, b in enumerate(damped)]
                value = sum(coefficients)
                require(value > 0, 'positive heat solution')
                curvature = -sum(n*n*b for n, b in enumerate(coefficients))
                both[sign] = 1+r*2*tau*lam*curvature/value
            axes.append(both)
        line = []
        for row in rows:
            det = D(1)
            for axis, sign in zip(axes, row):
                det *= axis[sign]
            require(det > 0, 'orientation at sampled point')
            line.append(det)
        samples.append(line)
    first, second = [], []
    for f in zip(*samples):
        # Forward differences approximate J'(0) and J''(0)/2.
        first.append(dot(f, (-25, 48, -36, 16, -3))/(12*h))
        second.append(dot(f, (35, -104, 114, -56, 11))/(24*h*h))
    return rows, first, second


def infer(eig, amps, rows, first, second):
    # Only the prescribed source, the tangent, and the derivative samples
    # are visible to the reconstruction. All inner products are finite sums
    # over the extrema. In this example the two regressors are independent
    # precisely when more than one distinct harmonic eigenvalue is supplied.
    modes = [[lam*v*s for lam, v, s in zip(eig, amps, row)] for row in rows]
    minus_du = [sum(m) for m in modes]
    alpha_local = project(first, minus_du)
    force_error = max(abs(f-alpha_local*u) for f, u in zip(first, minus_du))
    require(force_error < D('1e-42'), 'first derivative consistency')
    width_column = [-alpha_local*dot(m, eig) for m in modes]
    residual = []
    for m, b in zip(modes, second):
        # At each extremum grad w = 0. Then D_A |grad w|_A^2/2 is
        # tr((A Hess w)^2), and e_2 is the sum of pair products.
        hess = [alpha_local*x for x in m]
        convective = dot(hess, hess)
        e2 = (sum(hess)**2 - convective)/2
        residual.append(b-convective-e2)
    direct = project(residual, width_column)
    clean_column = remove(width_column, first)
    if dot(clean_column, clean_column) < D('1e-55')*dot(width_column, width_column):
        return direct, None
    tau_local = project(remove(residual, first), clean_column)
    offset = project([r-tau_local*u for r, u in zip(residual, width_column)], first)
    error = max(abs(b-tau_local*x-offset*y)
                for b, x, y in zip(residual, width_column, first))
    require(error < D('1e-36'), 'second derivative consistency')
    return direct, (alpha_local, tau_local, tau_local/alpha_local, offset)


def run():
    eig, amps = field()
    print('Triaxial prescribed-source determinant, eight extrema, 4 pi G rho_bar = 1')
    print('eta    tau   bend    local alpha    local tau    tau/alpha    chart offset')
    max_error = D(0)
    max_change = D(0)
    for alpha, tau in ((D('.5'), D('.35')), (D(1), D('.25'))):
        for bend in (D(0), D('.4')):
            recovered = []
            for h, nmax in ((D('2e-15'), 50), (D('1e-15'), 72)):
                data = observe(alpha, tau, bend, eig, amps, h, nmax)
                direct, result = infer(eig, amps, *data)
                require(result is not None, 'two independent columns')
                recovered.append(result)
                if not bend:
                    require(abs(direct-tau) < D('1e-36'), 'affine inversion')
            c = 1+bend
            truth = (c*alpha, c*tau, tau/alpha, -bend/c)
            max_error = max(max_error, *(abs(x-y) for x, y in zip(result, truth)))
            max_change = max(max_change, *(abs(x-y) for x, y in zip(*recovered)))
            print(f'{alpha:.2f}  {tau:.2f}  {bend:.2f}    ' +
                  '   '.join(f'{x:11.8f}' for x in result))
    print(f'Maximum absolute inversion error {max_error:.3E}')
    print(f'Maximum change on step and Fourier refinement {max_change:.3E}')
    require(max(max_error, max_change) < D('1e-36'), 'determinant derivative test')
    data = observe(D('.5'), D('.35'), D('.4'), eig[:1], amps[:1], D('1e-15'), 72)
    direct, result = infer(eig[:1], amps[:1], *data)
    require(result is None, 'single-shell rank loss')
    print('Single shell with unknown chart curvature: rank loss detected')
    print('PASS')


if __name__ == '__main__':
    with localcontext() as ctx:
        ctx.prec = 100
        run()
