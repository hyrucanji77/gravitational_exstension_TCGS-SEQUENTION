#!/usr/bin/env python3
"""Check the critical far-field mismatch using the exact nonlinear field and readout.

This manufactured residual uses h(Y)=(1+|Y|^2)^(-1/2), in units where
a_star = U_star = nu = Lambda_0 = 4*pi*G*rho_bar = 1.  It is not a solution.
The radial heat integral is evaluated by quadrature. The angular coefficient
is used only for comparison. No external dependencies or measured inputs.
"""
from decimal import Decimal as D, localcontext


def radial_readout(r, count, cutoff):
    """Compute J - 1 using the 3D radial heat kernel, differentiating inside."""
    # Extend the radial input evenly. Up to a common constant the convolved
    # function d(r) is the integral of (1+t/r) exp(-t^2/4) exp[-h(r+t)/2].
    # A common constant cancels from both log derivatives.
    if count % 2 or count < 2 or r <= cutoff:
        raise ValueError("check quadrature count and evaluation radius")
    d = d1 = d2 = D(0)
    for j in range(count + 1):
        t = D(cutoff) * (2*j-count)/count
        s = r + t
        h = 1 / (1+s*s).sqrt()
        # l(s) = -h(s)/2
        l1 = s*h**3/2
        l2 = (1-2*s*s)*h**5/2
        a = 1+t/r
        a1 = -t/r**2
        a2 = 2*t/r**3
        weight = 1 if j in (0, count) else 4 if j % 2 else 2
        b = weight * (-t*t/4 - h/2).exp()
        d += b*a
        d1 += b*(a1+a*l1)
        d2 += b*(a2+2*a1*l1+a*(l1*l1+l2))
    phi1 = 2*d1/d
    phi2 = 2*(d2/d-(d1/d)**2)
    return (1+phi1/r)**2*(1+phi2)-1


def law(y):
    beta = D("0.45")
    rem = (-y-beta*y**3).exp()
    dy = 1+3*beta*y*y
    return 1-rem, rem*dy, rem*(6*beta*y-dy*dy)


def field_load(r, z, y, scale):
    """Compute 4*pi*G*rho_c = -tr[S^-1 DF(p_e+S^-1 grad h) S^-1 Hess h]."""
    h = 1/(1+r*r).sqrt()
    n = ((1-z*z).sqrt(), D(0), z)
    p = [-r*h**3*n[i]/scale[i] for i in range(3)]
    p[2] += y
    q = sum(pi*pi for pi in p).sqrt()
    mu, mup, _ = law(q)
    total = D(0)
    for i in range(3):
        for j in range(3):
            hess = 3*r*r*h**5*n[i]*n[j] - (h**3 if i == j else 0)
            df = (mu if i == j else 0) + mup*p[i]*p[j]/q
            total += df*hess/(scale[i]*scale[j])
    return -total


def main():
    y = D("1.8")
    mu, m1, m2 = law(y)
    longitudinal = mu + y*m1
    scale = (mu.sqrt(), mu.sqrt(), longitudinal.sqrt())
    a = m1/(mu*scale[2])
    b = (2*m1+y*m2)/scale[2]**3
    zs = [D(-1), D('0.5'), D(1)]
    targets = [-((b-7*a)*z + (9*a-3*b)*z**3) for z in zs]
    print("r^5 [4*pi*G*rho_c - (J_c - 1)] for the smooth trial field")
    print("     r             z=-1            z=1/2             z=1     largest error")
    qerr = D(0)
    old = D('Infinity')
    for rr in (32, 128, 512, 2048, 8192, 32768):
        r = D(rr)
        coarse = radial_readout(r, 128, 18)
        fine = radial_readout(r, 320, 20)
        qerr = max(qerr, abs(fine-coarse)*r**5)
        v = [(field_load(r,z,y,scale)-fine)*r**5 for z in zs]
        error = max(abs(x-t) for x,t in zip(v,targets))
        if error >= old:
            raise ArithmeticError("the maximum error failed to decrease")
        old = error
        print(f"{rr:6d}", *(f"{x:16.10f}" for x in v), f"{error:17.4E}")
    print(" limit", *(f"{t:16.10f}" for t in targets))
    print("Max change after quadrature refinement (scaled) =", f"{qerr:.4E}")
    if old > D("0.0001") or qerr > D("1e-18"):
        raise ArithmeticError("check failed")
    print("PASS")


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 60
        main()
