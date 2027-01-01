#!/usr/bin/env python3
"""Reproduce the algebraic and scalar checks for Gravitational Extensions, v1.

Run with Python 3.9 or later. No third-party packages or input files are used.
The rational tests are exact. Floating-point tolerances belong only to the
numerical checks. The script neither fits an observation nor solves a nonlinear
isolated boundary problem.
"""

from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import exp, fsum, isclose, sqrt

AXES = range(3)
PAIRS = list(combinations(AXES, 2))
ENTRIES = list(product(AXES, repeat=2))
TRIPLES = list(combinations_with_replacement(AXES, 3))
BETA = Q(9, 20)


def check(condition, message):
    """Keep all checks active even if Python is run with -O."""
    if not condition:
        raise AssertionError(message)


def close(actual, expected, tolerance=3e-13):
    check(isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance),
          f"{actual!r} differs from {expected!r}")


def rank_and_determinant(matrix):
    """Ordinary exact elimination, retaining the signed pivot product."""
    rows = [[Q(v) for v in row] for row in matrix]
    m, n = len(rows), len(rows[0])
    rank, det = 0, Q(1)
    for col in range(n):
        pivot = next((k for k in range(rank, m) if rows[k][col]), None)
        if pivot is None:
            continue
        if pivot != rank:
            rows[rank], rows[pivot] = rows[pivot], rows[rank]
            det = -det
        lead = rows[rank][col]
        det *= lead
        for k in range(rank + 1, m):
            ratio = rows[k][col] / lead
            rows[k] = [u - ratio*v for u, v in zip(rows[k], rows[rank])]
        rank += 1
    return rank, (det if rank == n else Q(0)) if m == n else None


def psd_pivots(matrix):
    """Certify PSD exactly via successive Schur complements."""
    rows = [[Q(v) for v in row] for row in matrix]
    check(rows == [list(c) for c in zip(*rows)], "nonsymmetric certificate")
    pivots = []
    while rows:
        lead = rows[0][0]
        check(lead >= 0, "negative pivot in stability certificate")
        pivots.append(lead)
        if not lead:
            check(not any(rows[0]), "nonzero row with zero diagonal")
            rows = [row[1:] for row in rows[1:]]
        else:
            rows = [[v - row[0]*w/lead for v, w in zip(row[1:], rows[0][1:])]
                    for row in rows[1:]]
    return pivots


def check_vacuum_probes():
    """For normalized N, form y_ij = (NS - SN^T)_ij for i<j."""
    probes = [
        ((1, 0, 0), (0, -1, 0), (0, 0, 0)),
        ((0, 0, 0), (0, 1, 0), (0, 0, -1)),
        ((0, 1, 1), (1, 0, 1), (1, 1, 0)),
    ]
    for s in probes:
        check(sum(s[i][i] for i in AXES) == 0, "nonzero probe trace")
        check(s == tuple(zip(*s)), "nonsymmetric probe")
    rows = [[(i == a)*s[b][j] - (j == a)*s[i][b] for a, b in ENTRIES]
            for s in probes for i, j in PAIRS]
    ranks = [rank_and_determinant(rows[:3*n])[0] for n in (1, 2, 3)]
    identity = [int(i == j) for i, j in ENTRIES]
    check(ranks == [3, 6, 8], "incorrect cumulative probe ranks")
    check(all(sum(x*y for x, y in zip(row, identity)) == 0 for row in rows),
          "scalar not in the kernel")

    # Prove the bound simultaneously for all N. Subtract the orthogonal
    # projection onto trace-free matrices from the weighted Gram matrix.
    weights = [6]*6 + [1]*3
    certificate = [
        [sum(w*r[i]*r[j] for w, r in zip(weights, rows)) - int(i == j)
         + Q(identity[i]*identity[j], 3) for j in range(9)]
        for i in range(9)]
    pivots = psd_pivots(certificate)
    print("Vacuum probes: cumulative ranks", ranks)
    print("Weighted stability certificate: exact PSD pivots",
          ", ".join(map(str, pivots)))


def check_cubic():
    """Map the 10 symmetric components to 10 ordinary monomial coefficients.

    Homogenize t.n - 3T(n,n,n) on the unit sphere to
    (t.x)|x|^2 - 3T(x,x,x), where t_i = sum_j T_ijj.
    """
    index = {triple: k for k, triple in enumerate(TRIPLES)}
    matrix = [[0]*10 for _ in TRIPLES]
    for i, j, k in product(AXES, repeat=3):
        # Sum_j T_ijj x_i times sum_k x_k^2.
        row = index[tuple(sorted((i, k, k)))]
        col = index[tuple(sorted((i, j, j)))]
        matrix[row][col] += 1
        # Sum all ordered triples, thereby retaining the multiplicities.
        slot = index[tuple(sorted((i, j, k)))]
        matrix[slot][slot] -= 3
    rank, det = rank_and_determinant(matrix)
    # Eigenvalues on the trace and trace-free tensor sectors, followed by
    # conversion from symmetric components to monomial coefficients.
    check(rank == 10 and det == Q(-4, 3)**3 * (-3)**7 * 3**6 * 6,
          "cubic coefficient test failed")
    print(f"Cubic obstruction: exact rank {rank}, determinant {det}")


def threshold(y):
    """Sign of 2 mu' + y mu'' after division by (1-delta) exp(-z)."""
    return 2 + 12*BETA*y*y - y*(1 + 3*BETA*y*y)**2


def check_threshold():
    # For 0 <= y <= 1, threshold >= 2-y+(6 beta-9 beta^2)y^2.
    # For y >= 1 its derivative <= -1+(6 beta-45 beta^2)y.
    check(6*BETA - 9*BETA**2 > 0 and 6*BETA - 45*BETA**2 < 0,
          "positive-root uniqueness conditions failed")
    lo, hi = Q(1), Q(2)
    for _ in range(70):
        mid = (lo + hi)/2
        if threshold(mid) > 0:
            lo = mid
        else:
            hi = mid
    left, right = Q("1.16399653139"), Q("1.16399653141")
    check(left < lo < hi < right and threshold(left) > 0 > threshold(right),
          "incorrect threshold bracket")
    print(f"Unique positive threshold: {float(left):.11f} < "
          f"{float((lo+hi)/2):.15f} < {float(right):.11f}")


def radial(y, delta):
    z = y + float(BETA)*y**3
    dz, ddz = 1 + 3*float(BETA)*y*y, 6*float(BETA)*y
    decay = (1 - delta)*exp(-z)
    return 1 - decay, decay*dz, decay*(ddz - dz*dz)


def transformed_flux(q, y, delta, scales):
    """A^{-1/2} F(p_e+A^{-1/2}q), p_e=y e_3 in units a_*=1."""
    p = [q[i]/scales[i] + (y if i == 2 else 0.0) for i in AXES]
    mu = radial(sqrt(fsum(u*u for u in p)), delta)[0]
    return [mu*p[i]/scales[i] for i in AXES]


def check_angular(y, delta, mu, longitudinal, a, b):
    """Differentiate the transformed flux independently of the tensor formula."""
    scales = [sqrt(mu), sqrt(mu), sqrt(longitudinal)]
    step = 2.0**-10
    tensor = {}
    errors = []
    for i, j, k in product(AXES, repeat=3):
        def difference(h):
            values = []
            for s, r in product((-1, 1), repeat=2):
                q = [0.0]*3
                q[j] += s*h
                q[k] += r*h
                values.append(s*r*transformed_flux(q, y, delta, scales)[i])
            return fsum(values)/(4*h*h)

        # Extrapolate the second-order centered stencil.
        numeric = (4*difference(step/2) - difference(step))/3
        key = tuple(sorted((i, j, k)))
        expected = {(0, 0, 2): a, (1, 1, 2): a, (2, 2, 2): b}.get(key, 0.0)
        tensor[i, j, k] = expected
        errors.append(abs(numeric - expected))
    check(max(errors) < 1e-8, "flux differentiation failed")
    lin, cub = b - 7*a, 9*a - 3*b
    root = sqrt(-lin/cub)
    check(0 < root < 1, "unexpected angular zero")
    for t in (-1, -root, -0.5, 0, 0.25, root, 1):
        radius = sqrt(1-t*t)
        n = (0.6*radius, 0.8*radius, t)
        trace = fsum(tensor[i, j, j]*n[i] for i, j in ENTRIES)
        triple = fsum(v*n[i]*n[j]*n[k] for (i, j, k), v in tensor.items())
        close(trace - 3*triple, lin*t + cub*t**3)
    close(lin + cub, 2*(a-b))
    close(lin*root + cub*root**3, 0.0)
    print(f"  a={a:.14f}  b={b:.14f}  max flux Hessian error={max(errors):.2e}")
    print(f"  P(t)={lin:.14f} t + {cub:.14f} t^3")
    print(f"  P(1)={lin+cub:.14f}  positive interior zero={root:.14f}")


def check_mass(mu, longitudinal):
    """eta = 4 pi G rho_bar Lambda / U_*, with B=A unless noted."""
    for eta in (Q(1, 2), Q(0)):
        mass_ratio = 1/(1-eta)
        check(mass_ratio == 1 + eta*mass_ratio, "mass balance failed")
        for s in (0, 0.25, 1, 4):
            # s = nu Lambda k^T A k. eta=0 is a formal uncoupled control.
            gain = float(eta)*exp(-s)
            multiplier = 1/(1-gain)
            close(multiplier, 1 + gain*multiplier)
            check(1 <= multiplier <= float(mass_ratio), "spectral bound failed")
        print(f"  B=A, eta={eta}: M/M0={mass_ratio}")
    eta = 0.5
    fractions = [eta/mu, eta/longitudinal]
    ratios = [1/(1-f) for f in fractions]
    check(abs(ratios[0]-ratios[1]) > 0.1, "directional mismatch absent")
    print(f"  B=I, eta=1/2: implied fractions {fractions[0]:.14f}, {fractions[1]:.14f}")
    print(f"  incompatible M/M0 (transverse, parallel) {ratios[0]:.14f}, {ratios[1]:.14f}")


def check_registration(delta, reference):
    y = 1.8
    mu, mp, mpp = radial(y, delta)
    longitudinal = mu + y*mp
    slope = 2*mp + y*mpp
    close(slope, float(threshold(Q(9, 5)))*(1-mu))
    a = mp/(mu*sqrt(longitudinal))
    b = slope/longitudinal**1.5
    ra = longitudinal/mu
    rq = (2*ra/(1+ra))**2
    gap = 1-rq/ra
    close(gap, ((ra-1)/(ra+1))**2)
    # The V10.16 change map prints x_e, R_A, R_Q and percentage to eight,
    # eight, eight and six decimals, respectively.
    for value, given, tol in zip((y*mu, ra, rq, 100*gap), reference,
                                 (5.1e-9, 5.1e-9, 5.1e-9, 5.1e-7)):
        check(abs(value-given) < tol, "V10.16 registration mismatch")
    print(f"beta={float(BETA)}, y={y}, delta={delta:g}")
    print(f"  mu={mu:.14f}  mu'={mp:.14f}  mu''={mpp:.14f}")
    print(f"  mu+y mu'={longitudinal:.14f}  2 mu'+y mu''={slope:.14f}")
    print(f"  x_e={y*mu:.14f}  R_A={ra:.14f}  R_Q={rq:.14f}  gap={100*gap:.10f}%")
    check_angular(y, delta, mu, longitudinal, a, b)
    check_mass(mu, longitudinal)


def main():
    check_vacuum_probes()
    check_cubic()
    check_threshold()
    check_registration(0.0, (1.77843348, 1.11730392, 1.11387443, 0.306944))
    check_registration(1e-4, (1.77843564, 1.11729205, 1.11386325, 0.306885))
    print("All checks passed.")


if __name__ == "__main__":
    main()
