#!/usr/bin/env python3
"""Enclosed masses in the radial linear sector, finite reference, zero gain.
Standard-library Python 3.9+. All radii are in units sqrt(tau), all masses
are fractions of M0, and fields are in units G*M0/(D*sqrt(tau)). The input
kappa = alpha*G*M0/(D*tau**1.5) is dimensionless. The reference fraction F
is fixed before solving the coupled problem m = F(T_m). Radial Poisson
integration gives u_m(s) = integral_s^infinity m(t) dt/t**2. The tilted heat
measure at r uses weights proportional to

    s**2 exp(-s**2/4-kappa*u_m(s)/2) sinh(z)/z,  z = r*s/2.

The mean of s*(coth(z)-1/z) gives T_m(r). A second calculation uses the
reflected radial Gaussian to check the solution on common grid nodes. The
reported gaps are numerical tests of the discrete equations. They do not
certify continuum errors, global uniqueness or any physical calibration.
"""
from math import exp, fsum, sinh, tanh
from operator import mul

R = 6.0
AMPLITUDES = (1., 10., 40., 80., 160.)


def require(cond, msg):
    if not cond:
        raise ArithmeticError(msg)


def fraction(r):
    """Reference density proportional to [1-(r/R)^2]_+^3."""
    if r >= R:
        return 1.
    x = r/R
    z = x*x
    return x**3 * (105-z*(189-z*(135-35*z)))/16


def langevin(z):
    """Axial mean of a unit vector under the polar tilt exp(z cos(angle))."""
    if z < 0.05:
        u = z*z
        return z*(1/3+u*(-1/45+u*(2/945-u/4725)))
    return 1/tanh(z)-1/z


def distance(a, b):
    require(len(a) == len(b), "mesh mismatch")
    return max(abs(x-y) for x, y in zip(a, b))


def dot(a, b):
    return sum(map(mul, a, b))


class Discretization:
    """r_i=iR/n. Store the angular kernel for the heat-log gradient."""

    def __init__(self, n, extra=18., cdf=fraction):
        self.cdf = cdf
        self.n = n
        self.step = R/n
        count = round((R+extra)/self.step)
        require(n % 2 == count % 2 == 0, "Simpson parity")
        samples = [j*self.step for j in range(1, count+1)]
        self.nodes = samples[:n]
        self.outside = samples[n:]
        self.angular = []
        # Simpson weights. The s=0 terms vanish and step/3 cancels.
        gaussian = [(1 if j == count else 4 if j % 2 else 2)*s*s*exp(-s*s/4)
                    for j, s in enumerate(samples, 1)]
        for r in self.nodes:
            kernel = []
            axial = []
            for s, weight in zip(samples, gaussian):
                z = r*s/2
                val = weight*sinh(z)/z
                kernel.append(val)
                axial.append(val*s*langevin(z))
            require(abs(fsum(axial)/fsum(kernel)-r)<2e-13, "heat of constant")
            self.angular.append((kernel[:n], axial[:n], kernel[n:], axial[n:]))

    def tails(self, kappa):
        weight = [exp(-kappa/(2*s)) for s in self.outside]
        return [(dot(d, weight), dot(u, weight)) for _, _, d, u in self.angular]

    def potential(self, m):
        # Trapezoid for u(r)=1/R + integral_r^R m(s)/s^2 ds.
        # Nonnegative coefficients preserve the order of potential differences.
        values = [0.]*self.n
        values[-1] = v = 1/R
        right = 1/R**2
        for j in range(self.n-2, -1, -1):
            left = m[j]/self.nodes[j]**2
            v += 0.5*self.step*(left+right)
            values[j] = v
            right = left
        return values

    def apply(self, m, kappa, tails):
        tilt = [exp(-0.5*kappa*h) for h in self.potential(m)]
        out = []
        last = 0.
        for r, (den, num, _, _), (d, u) in zip(self.nodes, self.angular, tails):
            t = (dot(num, tilt)+u)/(dot(den, tilt)+d)
            require(t > last and t >= r-1e-12, "radial transfer")
            last = t
            out.append(self.cdf(t))
        require(out[-1] == 1., "exterior saturation")
        return out

    def solve(self, kappa):
        tails = self.tails(kappa)
        # m(0) = 0 is implicit. The endpoints agree, while the interiors
        # of the initial arrays place the mass at opposite extremes.
        low = [0.]*(self.n-1)+[1.]
        high = [1.]*self.n
        for it in range(1, 201):
            lower = self.apply(low, kappa, tails)
            upper = self.apply(high, kappa, tails)
            for a, b, c, d in zip(low, lower, upper, high):
                require(a <= b+2e-13 and b <= c+2e-13 and c <= d+2e-13,
                        "nested numerical bounds")
            low, high = lower, upper
            gap = distance(low, high)
            if gap < 1e-11:
                break
        require(gap < 1e-11, "discrete brackets not closed")
        mid = [(a+b)/2 for a, b in zip(low, high)]
        residual = distance(self.apply(mid, kappa, tails), mid)
        require(residual < 1e-11, "iteration residual")
        return mid, it, gap, residual


def reflected_check(m, kappa, end=27.0):
    """A separate residual operator using Gaussian images and Simpson potential.

    Here m includes m(0). This higher-order validation does not drive the
    order-preserving fixed-point iteration. Integrate the heat on [0,end].
    """
    n = len(m)-1
    step = R/n
    count = round(end/step)
    radii = [j*step for j in range(count+1)]
    field = [0.]+[m[j]/radii[j]**2 for j in range(1, n+1)]
    # Backward Simpson recurrence. The last single panel uses a quadratic
    # interpolant through R-step, R and R+step, where m(R+step)=1 exactly.
    u = [0.]*n+[1/s for s in radii[n:]]
    u[n-1] = u[n]+step/12*(5*field[n-1]+8*field[n]-1/radii[n+1]**2)
    for j in range(n-2, -1, -1):
        u[j] = u[j+2]+step/3*(field[j]+4*field[j+1]+field[j+2])
    densities = [s*exp(-kappa*v/2) for s, v in zip(radii, u)]
    densities[-1] *= 0.5
    # Radial image formula for T=r+2 d(log H)/dr at tau=1.
    # Common trapezoid factors cancel in the ratio.
    result = [0.]
    for r in radii[1:n+1]:
        dn, up = [], []
        for s, weight in zip(radii, densities):
            a, b = exp(-0.25*(r-s)**2), exp(-0.25*(r+s)**2)
            dn.append(weight*(a-b))
            up.append(weight*s*(a+b))
        result.append(fraction(fsum(up)/fsum(dn)-2/r))
    return result


def main():
    print("Zero gain, radial linear flux, prescribed compact reference.")
    print("Density proportional to [1-(r/6)^2]_+^3. Radii in units sqrt(tau).")
    print("All differences use the maximum absolute enclosed mass fraction.")
    print("N counts panels in [0,6]. Heat cutoff 24, image check cutoff 27.")
    print("gap = final separation of the two starts, res = midpoint residual")
    print("change = shared-node difference from N/2")
    print("star = Richardson extrapolation from N/2 and N on the common grid")
    print("image-res = separate residual of star, star-diff = change from prior pair")
    print("  N kappa steps    gap       res       change    star(1)      image-res star-diff")
    prev, ext, old_change, old_residual = {}, {}, {}, {}
    for n in (48, 96, 192, 384):
        disc = Discretization(n)
        for kappa in AMPLITUDES:
            result, it, gap, residual = disc.solve(kappa)
            row = f"{n:3d} {kappa:5.0f} {it:4d}   {gap:.2e}  {residual:.2e}"
            if kappa in prev:
                change = distance(result[1::2], prev[kappa])
                star = [0.]+[a+(a-b)/3 for a, b in zip(result[1::2], prev[kappa])]
                image_res = distance(reflected_check(star, kappa), star)
                mass_one = star[n//12]
                row += f"  {change:.3e}  {mass_one:.10f}  {image_res:.3e}"
                if kappa in ext:
                    delta = distance(star[::2], ext[kappa])
                    row += f" {delta:.3e}"
                    require(3.8 < old_change[kappa]/change < 4.2,
                            "expected second-order mesh trend")
                    require(12 < old_residual[kappa]/image_res < 20,
                            "expected fourth-order residual trend")
                    if n == 384:
                        require(change < 7e-6 and delta < 1.4e-9,
                                "finest mesh changes")
                        require(image_res < 8e-10, "reflected heat check")
                else:
                    row += "     --"
                ext[kappa] = star
                old_change[kappa] = change
                old_residual[kappa] = image_res
            else:
                row += "      --          --          --        --"
            print(row)
            prev[kappa] = result
        del disc
    print("PASS")


if __name__ == "__main__":
    main()
