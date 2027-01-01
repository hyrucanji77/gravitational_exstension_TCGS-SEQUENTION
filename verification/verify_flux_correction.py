#!/usr/bin/env python3
"""Full Jacobian check for the conditional constitutive displacement.

Run with Python 3.9+ (standard library only). The manufactured field is
h(Y) = (1 + r^2)^(-1/2) + b/(1 + r^2), r = |Y|. The unit conventions are
a_* = U_* = Lambda_0 = nu = 4*pi*G*rho_bar = 1. Thus gamma = tau = m = 1.
Each b is prescribed by the test, not fitted to data. Neither profile is
asserted to solve the coupled equations. Quadrature changes are diagnostics,
not certified bounds.

The physical flux is F(p) = mu(|p|) p, beta = 0.45, delta = 0. The external
gradient is p_e = (0,0,1.8). With S = DF(p_e)^(1/2), Y = S^(-1)X, compute
  load = 4*pi*G*rho_c = -div_Y [S^(-1) F(p_e + S^(-1) grad h)],
  phi  = 2 log H exp(-h/2), H = exp(Delta_Y),
  v0   = grad phi,
  v1   = -S^(-1) [F(p_e - S^(-1) grad phi) - F(p_e)].
Both J0 and J1 are full determinants of I + Dv. The target asymptotics
are used only for comparisons, never to compute a density or displacement.
"""
from decimal import Decimal as D, localcontext
from itertools import product

AXES = range(3)
BETA = D("0.45")
EXTERNAL = D("1.8")
ZS = (D(-1), D("0.5"), D(1))
EXTRA = D("-0.5")
RADII = (32, 128, 512, 2048, 8192, 32768, 131072, 524288, 2097152)
COARSE, FINE = (256, 24), (640, 28)


def law(y):
    e = (-y-BETA*y**3).exp()
    d = 1+3*BETA*y*y
    return 1-e, d*e, (6*BETA*y-d*d)*e


def heat_derivatives(r, b, count, cutoff):
    """Differentiate the Gaussian kernel, rather than the trial field.

    Odd radial extension gives H exp(-h/2) proportional to L(r)/r where
    L(r) = int_R s exp[-h(s)/2 - (s-r)^2/4] ds. Differentiate at fixed s
    before substituting t = s-r and truncating to |t| <= cutoff. Simpson's
    common factors drop out in both logarithmic derivatives.
    """
    if count % 2 or count < 2 or r <= cutoff:
        raise ValueError("check radial interval and resolution")
    l0 = l1 = l2 = D(0)
    for j in range(count + 1):
        t = D(cutoff)*(2*j-count)/count
        s = r+t
        f = 1/(1+s*s)
        h = f.sqrt()+b*f
        weight = 1 if j in (0, count) else 4 if j % 2 else 2
        value = weight*s*(-h/2-t*t/4).exp()
        l0 += value
        l1 += value*t/2
        l2 += value*(t*t-2)/4
    return 2*(l1/l0-1/r), 2*(l2/l0-(l1/l0)**2+1/r**2)


def matrix(entry):
    return tuple(tuple(entry(i,j) for j in AXES) for i in AXES)


def det_i_plus(a):
    """Full determinant, with no symmetry assumption on a."""
    (p,q,r), (s,t,u), (v,w,x) = a
    return (1+p)*((1+t)*(1+x)-u*w) - q*(s*(1+x)-u*v) + r*(s*w-(1+t)*v)


def evaluate(r, b, z, phi, scale):
    # Non-axis directions use two nonzero transverse components. Axial
    # symmetry makes the azimuth immaterial. Matrix products need not commute.
    transverse = ((1-z*z)/2).sqrt()
    n = (transverse, transverse, z)
    f = 1/(1+r*r)
    h1 = -r*(f*f.sqrt()+2*b*f*f)
    h2 = (2*r*r-1)*f**2*f.sqrt()+2*b*(3*r*r-1)*f**3
    u = [h1*n[i]/scale[i] for i in AXES]
    u[2] += EXTERNAL
    y = sum(a*a for a in u).sqrt()
    mu, dmu, _ = law(y)
    # Use the physical Hessian contraction to compute the prescribed load.
    load = D(0)
    for i,j in product(AXES, repeat=2):
        hess = (h2-h1/r)*n[i]*n[j] + (h1/r if i == j else 0)
        load -= ((mu if i == j else 0) + dmu*u[i]*u[j]/y)*hess/(scale[i]*scale[j])
    p1, p2 = phi
    v0jac = matrix(lambda i,j: (p2-p1/r)*n[i]*n[j] + (p1/r if i == j else 0))
    p = [-p1*n[i]/scale[i] for i in AXES]
    p[2] += EXTERNAL
    y = sum(a*a for a in p).sqrt()
    mu, dmu, _ = law(y)
    tangent = matrix(lambda i,j: ((mu if i == j else 0) + dmu*p[i]*p[j]/y)
                     / (scale[i]*scale[j]))
    v1jac = matrix(lambda i,j: sum(tangent[i][k]*v0jac[k][j] for k in AXES))
    j0, j1 = det_i_plus(v0jac), det_i_plus(v1jac)
    if min(j0,j1) <= 0 or abs(j0-(1+p2)*(1+p1/r)**2) > D("1e-70"):
        raise ArithmeticError("sampled determinant consistency failure")
    mismatch = load-(j1-1)
    return r**5*(j1-j0), r**5*mismatch, r**6*mismatch


def row(label, values):
    err = f"{values[3]:12.4E}" if values[3] else "           0"
    print(f"{label:>8}", *(f"{x:15.10f}" for x in values[:3]),
          err, *(f"{x:15.10f}" for x in values[4:]))


def main():
    mu, m1, m2 = law(EXTERNAL)
    longitudinal = mu+EXTERNAL*m1
    scale = (mu.sqrt(), mu.sqrt(), longitudinal.sqrt())
    a2, b2 = m1/(mu*scale[2]), (2*m1+EXTERNAL*m2)/scale[2]**3
    exact = [-((b2-7*a2)*z + (9*a2-3*b2)*z**3) for z in ZS]
    print("Trial-field tests at y_e=1.8, beta=0.45, delta=0")
    print("Columns in each triple correspond to z = -1, 1/2, 1.")
    print("C5 = r^5 (J1-J0). E5 = max_z r^5 |load-(J1-1)|. D6 = r^6 [load-(J1-1)].")
    print("Simpson (subintervals, half-width):", COARSE, "and", FINE)
    refine = [D(0)]*3
    extra_refine = [D(0)]*2
    # For a radial profile at b=1/8, odd angular differences cancel the
    # leading, purely radial r^-7 error and isolate the next obstruction.
    def scaled_higher_terms(data,r,b):
        residual = [v[2] for v in data]
        seventh = tuple((v-(24*b-3))*r for v in residual[:3])
        eighth = ((residual[1]-residual[3])*r*r/2,
                  (residual[2]-residual[0])*r*r/2)
        return seventh, eighth
    def odd_target(z):
        trace = (2*a2+b2)*z
        cubic = 3*a2*z*(1-z*z)+b2*z**3
        return -3*(trace-2*cubic)
    odd_limits = [odd_target(z) for z in ZS[1:]]
    for b in (D(0), D(1)/8):
        print(f"\nb = {b}")
        print(f"{'r':>8} {'C5':>15} {'C5':>15} {'C5':>15} {'E5':>12}",
              f"{'D6':>15} {'D6':>15} {'D6':>15}")
        errors = []
        higher = []
        for rr in RADII:
            r = D(rr)
            grids = []
            for params in (COARSE, FINE):
                phi = heat_derivatives(r,b,*params)
                grids.append([evaluate(r,b,z,phi,scale) for z in ZS+(EXTRA,)])
            for low,high in zip(*grids):
                refine = [max(t,abs(v-u)) for t,u,v in zip(refine,low,high)]
            c5,e5,d6 = zip(*grids[1][:3])
            sc,oc = scaled_higher_terms(grids[0],r,b)
            sf,of = scaled_higher_terms(grids[1],r,b)
            extra_refine[0] = max(extra_refine[0],max(abs(x-y) for x,y in zip(sc,sf)))
            if b:
                extra_refine[1] = max(extra_refine[1],max(abs(x-y) for x,y in zip(oc,of)))
            higher.append((rr,sf,of))
            err = (max(abs(x-y) for x,y in zip(c5,exact)), max(map(abs,e5)),
                   max(abs(x-(24*b-3)) for x in d6))
            row(str(rr), (*c5,err[1],*d6))
            errors.append(err)
        row("limit", (*exact,D(0),*([24*b-3]*3)))
        print("Final maximum deviations (C5, E5, D6):", *(f"{x:.5E}" for x in errors[-1]))
        if not all(all(x < y for x,y in zip(cur,prev))
                   for prev,cur in zip(errors,errors[1:])):
            raise ArithmeticError("sampled maximum errors must decrease")
        if max(errors[-1]) > D("1e-4"):
            raise ArithmeticError("far-field tolerance exceeded")
        # The analytic radial d/r^3 coefficient in h is d = -1/2.
        seventh_limit = -60-24*b
        print("D7 = r [D6-(24b-3)], z = -1, 1/2, 1.")
        if b:
            print("O8 = r^2 [D6(z)-D6(-z)]/2, z = 1/2, 1.")
        print(f"{'r':>8} {'D7':>16} {'D7':>16} {'D7':>16}",
              f"{'O8':>16} {'O8':>16}" if b else "")
        for rr,sf,of in higher:
            print(f"{rr:8d}",*(f"{x:16.10f}" for x in sf+(of if b else ())))
        print("   limit",*(f"{x:16.10f}" for x in
                           ([seventh_limit]*3+(odd_limits if b else []))))
        err7 = max(abs(x-seventh_limit) for x in sf)
        print("Final maximum deviation (D7):",f"{err7:.5E}")
        if err7 > D('1e-3'):
            raise ArithmeticError("seventh-order test failed")
        if b:
            err8 = max(abs(x-y) for x,y in zip(of,odd_limits))
            print("Final maximum deviation (O8):",f"{err8:.5E}")
            if err8 > D('1e-4'):
                raise ArithmeticError("odd eighth-order test failed")
    print("\nMaximum quadrature changes for each signed scaled term (orders 5, 5, 6):",
          *(f"{x:.5E}" for x in refine))
    if max(refine) > D("1e-20"):
        raise ArithmeticError("quadrature sensitivity too large")
    print("Maximum quadrature changes for the D7 and O8 columns:",
          *(f"{x:.5E}" for x in extra_refine))
    if max(extra_refine) > D("1e-9"):
        raise ArithmeticError("higher-order quadrature sensitivity too large")
    print("PASS")


if __name__ == "__main__":
    with localcontext() as ctx:
        ctx.prec = 80
        main()
