#!/usr/bin/env python3
"""Radial verification of the weighted moment and dual Jensen identities.

Dimension 3. All coordinates are Y coordinates. Use tau = rho_bar = 1,
linear flux, w = 2 log(1 + exp(-r^2/4)). This is manufactured data:
rho = Delta w, sigma = rho - (J - 1). Both total masses vanish.
The compensating sigma is specified for this identity check only.
No quadrature estimates below are certified error bounds.
"""
from math import exp, expm1, fsum, log1p, pi, sqrt


def simpson(radius, intervals):
    """Composite Simpson nodes and 1D weights, including both endpoints."""
    if intervals <= 0 or intervals % 2:
        raise ValueError("an even positive interval count is required")
    h = radius / intervals
    return [(h * i, h / 3 * (1 if i in (0, intervals) else 4 if i % 2 else 2))
            for i in range(intervals + 1)]


def profile(r, amplitude=1., variance=2.):
    """2 log(1 + A exp(-r^2/(2d))) and Hessian eigenvalues (radial, tangent)."""
    z = amplitude * exp(-r * r / (2 * variance))
    q = z / (1 + z)
    tangent = -2 * q / variance
    radial = tangent + 2 * q * (1 - q) * (r / variance)**2
    return 2 * log1p(z), radial, tangent


def phi_profile(r):
    # Gaussian convolution of exp(w/2) adds 2 to its Gaussian variance.
    return profile(r, 2**(-1.5), 4.)


def series_heat_w(y, depth=52):
    """Independent check from the alternating log expansion after convolution."""
    # A term exp(-k r^2/4) becomes (1+k)^(-3/2) exp(-k y^2/[4(1+k)]).
    # The integrated absolute term bounds sum, even though the input log
    # series is only conditionally convergent at r=0. Euler acceleration
    # sums successive differences of the alternating coefficients.
    values = [2 * exp(-k * y*y / (4*(1+k))) / (k*(1+k)**1.5)
              for k in range(1, depth+1)]
    scale = 0.5
    terms = []
    while values:
        terms.append(scale * values[0])
        values = [a-b for a, b in zip(values, values[1:])]
        scale *= 0.5
    return fsum(terms)


def evaluate(radius, n):
    grid = simpson(radius, n)
    data = [(s, ds * s * profile(s)[0] / (2 * sqrt(pi))) for s, ds in grid]

    def heat_w(y):
        # Radial convolution of w itself with the 3D heat kernel at time 1.
        # The angular integral gives a difference of two Gaussians.
        return fsum(weight * exp(-((s - y) / 2)**2)
                    * (-expm1(-s * y) / y if y else s) for s, weight in data)

    terms = {}
    min_j = float("inf")
    min_gap = float("inf")
    series_error = 0.
    for r, dr in grid:
        area = 4 * pi * r**2 * dr

        def add(name, value):
            terms.setdefault(name, []).append(area * value)

        w, wr, wt = profile(r)
        phi, a, b = phi_profile(r)
        v = r * b
        y = r + v
        j = (1 + a) * (1 + b)**2
        min_j = min(min_j, j)
        e = (1., a + 2*b, 2*a*b + b*b, a*b*b)
        rho = wr + 2*wt
        sigma = rho - fsum(e[1:])  # avoids cancellation in J - 1
        psi_at_y = -phi - v*v/2
        hw_at_y = heat_w(y)
        series_error = max(series_error, abs(hw_at_y - series_heat_w(y)))
        gap = -psi_at_y - hw_at_y
        min_gap = min(min_gap, gap)
        for m in range(4):
            add("I%d" % m, v*v * e[m])
            if m:
                add("P%d" % m, phi * e[m])
        add("mass", rho)
        add("ref_mass", sigma)
        add("ref_second", r*r * sigma)
        add("Q_second_over_6", r*r * (e[2] + e[3]) / 6)
        add("energy", v*v * j)
        add("gap", gap * j)
        add("phi_plus_psi", phi + psi_at_y * j)
        add("w_plus_psi", w + psi_at_y * j)
        add("w_minus_phi", w - phi)
        add("change", phi_profile(y)[0] * j - phi)
        add("heat_mass", hw_at_y * j - w)

    out = {k: fsum(items) for k, items in terms.items()}
    out.update(min_J=min_j, min_gap=min_gap, center_gap=phi_profile(0)[0]-heat_w(0))
    i0, i1, i2, i3 = (out["I%d" % m] for m in range(4))
    s2, energy, gap = (out[k] for k in ("ref_second", "energy", "gap"))
    errors = {
        "mass": out["mass"], "reference": out["ref_mass"],
        "change_of_variables": out["change"], "heat_mass": out["heat_mass"],
        "newton_1": out["P1"] + i0,
        "newton_2": out["P2"] + 3*i1/4,
        "newton_3": out["P3"] + 2*i2/3,
        "newton_4": i3, "energy": energy - (i0+i1+i2),
        "weighted_Q": out["Q_second_over_6"] + i0/3 + i1/12,
        "weighted_poisson": out["w_minus_phi"] + i0/3 + i1/12 - s2/6,
        "dual_change": out["phi_plus_psi"] - i0/2 - i1/4 - i2/6,
        "dual_moment": out["w_plus_psi"] - (energy+s2)/6,
        "virial": s2 + energy + 6*gap,  # M = 0 analytically
        "gap_violation": min(0., min_gap), "heat_series": series_error,
    }
    return out, errors


def main():
    print("Radial verification, tau = rho_bar = 1, manufactured compensated source")
    print("   R    n       int r^2 sigma        int |v|^2 J            int gap"
          "     virial err     max |err|")
    rows = []
    for radius, n in ((18., 36), (18., 72), (18., 144), (24., 384)):
        o, err = evaluate(radius, n)
        rows.append(o)
        print("%4.0f %4d  %18.12f %18.12f %18.12f  %13.3e %13.3e"
              % (radius, n, o["ref_second"], o["energy"], o["gap"],
                 err["virial"], max(map(abs, err.values()))))
    delta = max(abs(rows[-1][k] - rows[-2][k]) for k in
                ("ref_second", "energy", "gap", "I0", "I1", "I2", "center_gap"))
    print("Max refinement change across seven quantities = %.3e" % delta)
    print("Minimum J = %.12f  gap(0) = %.12f  max sampled violation = %.3e"
          % (o["min_J"], o["center_gap"], max(0., -o["min_gap"])))
    print("I0 = %.12f  I1 = %.12f  I2 = %.12f" % (o["I0"], o["I1"], o["I2"]))
    print("Newton max = %.3e  map change = %.3e  heat mass = %.3e"
          % (max(abs(x) for k, x in err.items() if k.startswith("newton")),
             abs(err["change_of_variables"]), abs(err["heat_mass"])))
    print("Max difference from independent log series for H w = %.3e" % err["heat_series"])
    if (delta > 1e-10 or max(map(abs, err.values())) > 1e-10
            or o["min_J"] <= 0 or o["gap"] <= 0 or o["center_gap"] <= 0):
        raise ArithmeticError("radial control failed")
    print("PASS")


if __name__ == "__main__":
    main()
