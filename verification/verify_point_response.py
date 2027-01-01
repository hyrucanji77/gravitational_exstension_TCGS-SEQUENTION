#!/usr/bin/env python3
"""Independent checks of the matched point response in three dimensions.

Python 3.9+ standard library only. X denotes a physical displacement and
R=|A^(-1/2)X|. The dimensionless argument is x=R/sqrt(tau). The delta
input probes the Green kernel of the first variation. All parameter values
used here are numerical diagnostics. No empirical calibration is performed.
"""
from math import ceil, cos, erf, erfc, exp, expm1, fsum, log, pi, sin, sqrt

ROOT_PI = sqrt(pi)
XS = (0.1, 1.0, 2.0, 5.0, 10.0, 20.0)


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def simpson(f, end, n):
    require(n > 0 and n % 2 == 0, "positive even panel count required")
    h = end/n
    mid = fsum((4 if j % 2 else 2) * f(h*j) for j in range(1, n))
    return (h/3)*fsum((f(0.0), mid, f(end)))


def nterms(eta):
    # Each bracket is in [0,1]. Truncate when even the absolute geometric
    # tail of the unnormalised response is below 1e-16.
    require(0 < eta < 1, "series requires 0 < eta < 1")
    return ceil(log(1e-16*(1-eta))/log(eta))


def shape(z):
    return erf(z)-2*z*exp(-z*z)/ROOT_PI


def multipliers(x, eta):
    if eta == 0:
        return (1., 1.)
    jmax = nterms(eta)
    def series(f):
        return fsum(eta**j * f(x/(2*sqrt(j))) for j in range(1, jmax+1))
    return 1+series(erf), 1+series(shape)


def transform(x, eta, force, panels=2048):
    # Invert the smooth part of the Fourier resolvent without using the
    # heat series. If force is true, differentiate the potential kernel.
    def integrand(q):
        sinc = sin(q*x)/q if q else x
        kernel = sinc-x*cos(q*x) if force else sinc
        return kernel * eta/(exp(q*q)-eta)
    return 1+(2/pi)*simpson(integrand, 9., panels)


def integrated_mass(eta, n):
    # Mass of the smooth density in the rescaled Y chart. Add the unit
    # mass of the point source. The physical volume factor has cancelled.
    weights = tuple((eta**j/(2*ROOT_PI*j**1.5), 1/(4*j))
                    for j in range(1, nterms(eta)+1))
    def shell(x):
        x2 = x*x
        return x2*fsum(b*exp(-c*x2) for b, c in weights)
    return [(x, 1+simpson(shell, x, n)) for x in XS+(128.,)]


def root(f, low=0., high=40.):
    require(f(low) <= 0 and f(high) >= 0, "root not bracketed")
    for _ in range(66):
        mid = (low+high)/2
        if f(mid) > 0:
            high = mid
        else:
            low = mid
    return (low+high)/2


def scalar_checks():
    print("Matched first variation. x=R/sqrt(tau), P=potential, F=acceleration")
    require(multipliers(2,0) == (1,1), "zero gain limit")
    ephi = eforce = efour = emass = edouble = 0.
    for eta in (.3, .5, .7):
        fine, coarse = (integrated_mass(eta,n) for n in (4096,2048))
        target = 1/(1-eta)
        print(f"eta={eta:.1f}  mass inside x=128: {fine[-1][1]:.12f}"
              f"  target={target:.12f}  heat terms={nterms(eta)}")
        require(abs(fine[-1][1]-target)<1e-12, "total mass")
        if eta == .5:
            print("     x             P               F           M(<R)/M0")
        for (x,mass),(_,mass0) in zip(fine,coarse):
            edouble = max(edouble, abs(mass-mass0))
            if x not in XS:
                continue
            pot, acc = multipliers(x,eta)
            require(1 <= acc <= pot <= target+1e-14, "invalid monotone ordering")
            emass = max(emass, abs(mass-acc))
            p = transform(x,eta,False)
            g = transform(x,eta,True)
            ephi = max(ephi, abs(p-pot))
            eforce = max(eforce, abs(g-acc))
            efour = max(efour, abs(p-transform(x,eta,False,1024)),
                        abs(g-transform(x,eta,True,1024)))
            if eta == .5:
                print(f"{x:6.1f} {pot:16.12f} {acc:16.12f} {mass:16.12f}")
        half = (1+target)/2
        rp = root(lambda x: multipliers(x,eta)[0]-half)
        rf = root(lambda x: multipliers(x,eta)[1]-half)
        require(rf > rp, "half-response radii")
        print(f"  half of enhancement: x_P={rp:.10f} x_F={rf:.10f}")
    print(f"Maximum Fourier vs series: P {ephi:.3e}, F {eforce:.3e}")
    print(f"Maximum Fourier refinement change {efour:.3e}")
    print(f"Maximum enclosed-mass vs F {emass:.3e}, refinement change {edouble:.3e}")
    require(max(ephi,eforce,efour,emass,edouble)<1e-10, "quadrature check")


def physical_gradient():
    # The actual vector in X need not be parallel to X. G*M0=1.
    y, beta, tau, eta = 1.8,.45,.7,.5
    decay = exp(-y-beta*y**3)
    mu = 1-decay
    d = mu+y*(1+3*beta*y*y)*decay
    diag = (mu,mu,d)
    D = mu*sqrt(d)
    X = (1.,-2.,3.)
    def radius(point):
        return sqrt(fsum(x*x/a for x,a in zip(point,diag)))
    def potential(point):
        r = radius(point)
        return transform(r/sqrt(tau),eta,False)/(D*r)
    def finite_difference(i,h):
        def at(k):
            return potential(tuple(x+k*h if i==j else x for j,x in enumerate(X)))
        return fsum((at(-2),-8*at(-1),8*at(1),-at(2)))/(12*h)
    R = radius(X)
    factor = multipliers(R/sqrt(tau),eta)[1]
    exact = tuple(-factor*x/(D*a*R**3) for x,a in zip(X,diag))
    direct = tuple(finite_difference(i, .001) for i in range(3))
    err = max(abs(a-b) for a,b in zip(direct,exact))
    require(err < 2e-11, "physical gradient")
    print("Anisotropic check, y_e=1.8, beta=.45, floor=0, tau=.7, eta=.5, G*M0=1")
    print("  X=(1,-2,3), gradient:", *(f"{x:.12f}" for x in exact))
    print(f"  Maximum absolute difference from Fourier potential derivative {err:.3e}")
    r = 2*sqrt(tau)
    ratio = sqrt(mu/d)*multipliers(r/sqrt(mu*tau),eta)[1]/multipliers(r/sqrt(d*tau),eta)[1]
    def inward(i):
        def at(h):
            return potential(tuple(r+h if j==i else 0 for j in range(3)))
        h = .001
        return (at(2*h)-8*at(h)+8*at(-h)-at(-2*h))/(12*h)
    require(abs(inward(0)/inward(2)-ratio)<1e-10, "axis ratio")
    print(f"  transverse/parallel at physical r=2 sqrt(tau): {ratio:.12f}"
          f"  feedback-free ratio {sqrt(mu/d):.12f}")


def critical_scaling():
    print("Near-critical bounds at c=x sqrt(-log eta)=2, normalised by (1-eta)")
    c = 2.
    lo_p, lo_g = 1-exp(-c),1-(1+c)*exp(-c)
    print(f"  limiting P={lo_p:.12f} F={lo_g:.12f}")
    for lam in (.1, .01, .001):
        eta, gap = exp(-lam),-expm1(-lam)
        pot, acc = multipliers(c/sqrt(lam),eta)
        p,g = gap*pot,gap*acc
        require(0 <= p-lo_p <= gap and 0 <= g-lo_g <= gap,
                "near-critical estimate")
        print(f"  -log eta={lam:.3f}: P={p:.12f}, F={g:.12f},"
              f" upper error bound={gap:.12f}")
    half = root(lambda c: 1-(1+c)*exp(-c)-.5)
    print(f"  limiting half-height c for F={half:.12f}")


def deficit_integral(eta, tau, panels):
    # Integrate R times the difference from the far limit, in the matched
    # coordinate R. Using erfc avoids subtracting nearly equal numbers.
    terms = [(eta**j, 1/(2*sqrt(j*tau))) for j in range(1,nterms(eta)+1)]
    def moment(R):
        def deficit(z):
            return erfc(z)+2*z*exp(-z*z)/ROOT_PI
        return R * fsum(w*deficit(c*R) for w,c in terms)
    return simpson(moment,128*sqrt(tau),panels)


def sum_rule():
    print("Sum rule and inversion at tau=.7, in matched distance R")
    print(" eta    dimensionless integral  physical integral    eta recovered    tau recovered")
    tau = .7
    change = error = 0.
    for eta in (.3,.5,.7):
        measured_limit = multipliers(128.,eta)[1]
        inferred_eta = 1-1/measured_limit
        coarse = deficit_integral(eta,tau,4096)
        moment = deficit_integral(eta,tau,8192)
        inferred_tau = moment/(3*measured_limit*(measured_limit-1))
        change = max(change,abs(moment-coarse))
        error = max(error,abs(moment/tau-3*eta/(1-eta)**2))
        print(f" {eta:.1f}  {moment/tau:21.12f} {moment:18.12f}"
              f" {inferred_eta:16.12f} {inferred_tau:16.12f}")
        require(abs(inferred_eta-eta)<1e-12 and abs(inferred_tau-tau)<1e-11,
                "recovery from integrated force deficit")
    print(f"  maximum dimensionless error {error:.3e}, physical refinement change {change:.3e}")
    require(error<1e-10 and change<1e-9,"deficit integral")


def reversal():
    # Single matched point probe. Keep the physical radius identical on
    # the two axes. No inputs change as radius varies. A consistent choice
    # is Lambda=U_*=1, nu=.7, 4*pi*G*rho_bar=.95 in comparison units.
    y, beta, tau, eta = 1.8,.45,.7,.95
    decay = exp(-y-beta*y**3)
    mu = 1-decay
    d = mu+y*(1+3*beta*y*y)*decay
    feedback_free = sqrt(mu/d)
    def ratio(t, independent=False):
        # t is r/sqrt(tau) with r the physical, not matched, distance.
        def f(a):
            x = t/sqrt(a)
            return transform(x,eta,True) if independent else multipliers(x,eta)[1]
        return feedback_free*f(mu)/f(d)
    samples = (.1,1.,2.,3.,5.,8.,10.,20.)
    print("Axis reversal at fixed y_e=1.8, beta=.45, floor=0, eta=.95, tau=.7")
    print("  physical r/sqrt(tau), transverse/parallel")
    for t in samples:
        print(f"  {t:7.2f}  {ratio(t):.12f}")
    require(ratio(.1)<1<ratio(3.) and ratio(10.)<1, "axis reversal")
    crossings = (root(lambda t: ratio(t)-1, .1,3.),
                 root(lambda t: 1-ratio(t), 3.,10.))
    print("  two crossings, r/sqrt(tau):", *(f"{t:.12f}" for t in crossings))
    print("  two crossings, r/sqrt(tau*A_parallel):",
          *(f"{t/sqrt(d):.12f}" for t in crossings))
    print("  two crossings, r:", *(f"{t*sqrt(tau):.12f}" for t in crossings))
    error = max(abs(ratio(t,True)-ratio(t)) for t in samples+crossings)
    print(f"  maximum Fourier comparison error {error:.3e}")
    require(error<1e-11, "Fourier cross-check of reversal")


if __name__ == "__main__":
    scalar_checks()
    physical_gradient()
    critical_scaling()
    sum_rule()
    reversal()
    print("PASS")
