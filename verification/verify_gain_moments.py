#!/usr/bin/env python3
"""Finite-source recovery from the matched first variation, Python 3.9+.

Dimensionless manufactured inputs. No data fitting or nonlinear solve.
Each profile is normalized by its own integral. The raw output moments
are computed from the heat mixture before taking any cumulants.
Only the standard library is used.
"""

from decimal import Decimal as D, localcontext
from math import comb


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def convolve(x, y):
    """Unnormalized raw moments of a sum, independent components."""
    return [sum(comb(k, j) * x[j] * y[k-j] for j in range(k+1))
            for k in range(7)]


def point(x):
    return [D(1)] + [x**j for j in range(1, 7)]


def source(n):
    # Independent beta variates with integer exponents. The product
    # density extended by zero is C^4 and compactly supported in X.
    # X = (3 U1 - 1, 2 U2 - 1, 4 U3 - 3), with total mass 7.
    shape = [(6, 12, 3, -1), (9, 7, 2, -1), (7, 15, 4, -3)]
    raw = point(D(0))
    for u, (a, b, scale, shift) in zip(n, shape):
        beta = [D(1)]
        for k in range(1, 7):
            beta.append(beta[-1] * u * scale * (a+k-1)/(a+b+k-1))
        raw = convolve(raw, convolve(beta, point(u*shift)))
    return [7*v for v in raw]


def cumulants(raw):
    """Ordinary cumulants from the moment recurrence, including skewness."""
    m = [value/raw[0] for value in raw]
    c = [D(0)]
    for k in range(1, 7):
        c.append(m[k] - sum(comb(k-1, j-1)*c[j]*m[k-j] for j in range(1, k)))
    return c


def mixture(eta, tau, a, cutoff):
    """Moments of sum_j eta^j N(0, 2 j tau a), with j=0 a point mass."""
    require(0 <= eta < 1 and tau > 0 and a > 0, 'heat mixture domain')
    j, weight, raw = 0, D(1), [D(0)]*7
    while weight > cutoff:
        var = 2*j*tau*a
        term = weight
        raw[0] += term
        for k in (2, 4, 6):
            term *= (k-1)*var
            raw[k] += term
        j += 1
        weight *= eta
    return raw


def differences(raw, eta, tau, a, cutoff):
    output = convolve(raw, mixture(eta, tau, a, cutoff))
    # Independent shift of the output origin tests translation invariance.
    output = convolve(output, point(D('1.375')))
    shift = [x-y for x, y in zip(cumulants(output), cumulants(raw))]
    return output[0]/raw[0], shift


def recover(delta, a):
    d2, d4 = delta[2], delta[4]
    if d2 == 0:
        return None
    require(d2 > 0 and d4 > 3*d2*d2, 'positive subcritical cumulant cone')
    eta = 3*d2*d2/d4
    tau = (d4 - 3*d2*d2)/(6*a*d2)
    return eta, tau


def check_moments():
    y, beta = D('1.8'), D('.45')
    e = (-y-beta*y**3).exp()
    mu, slope = 1-e, y*(1+3*beta*y*y)*e
    directions = [
        ('parallel', (2, -2, 1), 3),
        ('transverse', (2, 1, -2), 3),
        ('oblique', (2, -3, 6), 7),
    ]
    axis = [D(v)/3 for v in directions[0][1]]
    # Choose 4 pi G rho_bar / U_* = 1 in test units. The same s, A and
    # background are used throughout. Lambda = eta in this convention.
    controls = [('.3', '.7'), ('.5', '.7'), ('.5', '.2'),
                ('.7', '.7'), ('.95', '.7')]
    print('Matched first variation, fixed asymmetric compact source')
    print('y_e=1.8, beta=0.45, zero floor, 4 pi G rho_bar/U_*=1 in test units')
    print('direction      Lambda nu   M/M0           Delta k2       Delta k4'
          '       eta recovered  tau recovered')
    errors = [D(0)]*5
    for name, target, length in directions:
        n = [D(v)/length for v in target]
        require(abs(sum(v*v for v in n)-1) < D('1e-80'), 'unit vector')
        a = mu+slope*sum(x*z for x, z in zip(axis, n))**2
        s = source(n)
        require(abs(cumulants(s)[3]) > D('1e-6'), 'asymmetric projected input')
        for lam, nu in controls:
            eta, tau = D(lam), D(lam)*D(nu)
            ratio, delta = differences(s, eta, tau, a, D('1e-80'))
            _, coarse = differences(s, eta, tau, a, D('1e-65'))
            efit, tfit = recover(delta, a)
            sixth = delta[6]*delta[2]/delta[4]**2
            checks = (abs(efit-eta), abs(tfit-tau), abs(ratio-1/(1-eta)),
                      abs(sixth-5*(1+efit)/3),
                      max(abs(delta[k]-coarse[k]) for k in (2, 4, 6)))
            errors = list(map(max, errors, checks))
            require(max(abs(delta[k]) for k in (3, 5)) < D('1e-68'),
                    'unchanged higher odd cumulants')
            print(f'{name:12} {eta:6.2f} {D(nu):.1f} {ratio:13.9f}'
                  f' {delta[2]:14.9f} {delta[4]:15.8f} {efit:13.9f} {tfit:13.9f}')
        # A finite reference with rho_bar=0 has zero gain for any width.
        for test_tau in (D('.02'), D(20)):
            zero = mixture(D(0), test_tau, a, D('1e-60'))
            require(zero == point(D(0)), 'zero-gain identity')
            require(recover([D(0)]*7, a) is None, 'width unidentified at zero gain')
    for label, error in zip(('eta', 'tau', 'mass ratio', 'sixth check',
                             'moment refinement'), errors):
        print(f'Maximum absolute error, {label}: {error:.3E}')
        require(error < D('1e-48'), label)


def check_regulator():
    eta, lam = D('.5'), D('.5')

    def gain(nu, q):
        return 1/(1-eta*(-lam*nu*q).exp())

    print('Sharp limit at fixed Lambda=0.5 and eta=0.5')
    print('nu              resolvent(q=2)      resolvent(q=1/tau)')
    previous = D(1)
    for nu in map(D, ['1', '.1', '.01', '.0001', '1e-8']):
        tau = lam*nu
        low, moving = gain(nu, D(2)), gain(nu, 1/tau)
        print(f'{nu:.1E}          {low:.12f}        {moving:.12f}')
        require(previous < low < 2 and 1 < moving < D('1.3'),
                'fixed and moving wave numbers')
        previous = low
    step, nu, q = D('1e-22'), D('.7'), D(2)
    derivative = (gain(nu*step.exp(), q).ln()
                  - gain(nu*(-step).exp(), q).ln())/(2*step)
    analytic = -lam*nu*q*(gain(nu, q)-1)
    print(f'Logarithmic derivative error: {abs(derivative-analytic):.3E}')
    require(derivative < 0 and abs(derivative-analytic) < D('1e-41'),
            'logarithmic regulator derivative')


if __name__ == '__main__':
    with localcontext() as ctx:
        ctx.prec = 92
        check_moments()
        check_regulator()
        print('PASS')
