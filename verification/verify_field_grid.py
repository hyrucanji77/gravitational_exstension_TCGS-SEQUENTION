#!/usr/bin/env python3
"""Numerical screening of collinear external fields at zero gain.

The two entries of v are the changes in the transverse (per axis) and
parallel Gaussian moment coefficients, stronger field minus weaker field.
Positive amplitude rescaling preserves the oriented direction. Detect
turning by the determinant of v and dv/dx, avoiding division by a
transverse component that may vanish. A finite scan cannot certify the
absence of narrow turns between nodes. The fractions are grid counts.
Standard-library Python 3.9+.
"""
from collections import Counter
from itertools import combinations
from math import atan, exp, expm1, log1p, sqrt


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


def moment_row(y, x):
    """I_perp, I_parallel and derivatives relative to the isotropic limit.

    For nearby Newtonian fields, directly subtracting moments near 1/3
    can create spurious turns. Store deviations from A=I analytically.
    At fixed x this common subtraction cancels exactly between fields.
    """
    damp = exp(-y-.45*y**3)
    da = -damp                     # A_perp - 1
    db = damp*(y*(1+1.35*y*y)-1)  # A_parallel - 1
    ell = (db-da)/(1+da)
    p0 = (1+x)**(-1.5)
    q = x/(1+x)
    log_a, log_b = log1p(q*da), log1p(q*db)
    log_trace = -log_a-.5*log_b
    dtrace = p0*expm1(log_trace)
    p = ell/(1+x*(1+db))
    log_fac = log1p(ell)-1.5*log_b
    if p < .125:
        # Axial integral = p0 exp(log_fac) sum_j (-p)^j/(2j+3).
        tail = 0.
        for j in range(20,0,-1):
            tail = -p*(1/(2*j+3)+tail)
        dz = p0*(expm1(log_fac)/3 + exp(log_fac)*tail)
    else:
        r = sqrt(p)
        dz = p0*(exp(log_fac)*(1-atan(r)/r)/p-1/3)
    du = (dtrace-dz)/2
    # I_i' = -A_ii P / (2(1+x A_ii)), P = 2 I_perp + I_parallel.
    deriv0 = -.5*p0/(1+x)
    pu = deriv0*expm1(log_trace+log1p(da)-log_a)
    pz = deriv0*expm1(log_trace+log1p(db)-log_b)
    return du, dz, pu, pz


def peak():
    # Derivative of the axial tangent is exp(-y-.45 y^3) times b_beta.
    lo, hi = 1., 2.
    for _ in range(60):
        y = (lo+hi)/2
        b = 2-y+5.4*y*y-2.7*y**3-1.8225*y**5
        if b>0:
            lo = y
        else:
            hi = y
    return (lo+hi)/2


def scan(fields, xs):
    table = [[moment_row(y,x) for x in xs] for y in fields]
    turns, half, steps, poles = set(), set(), set(), set()
    for i,j in combinations(range(len(fields)),2):
        signs = halfsigns = stepsigns = transverse = 0
        for m,(first,second) in enumerate(zip(table[i],table[j])):
            a,b,c,d = first
            e,f,g,h = second
            u,z = e-a,f-b
            w = u*(h-d)-z*(g-c)
            sig = 1 if w>0 else 2 if w<0 else 0
            signs |= sig
            if m%2 == 0:
                halfsigns |= sig
            transverse |= 1 if u>0 else 2 if u<0 else 0
            if m:
                cross = prev_u*z-prev_z*u
                check(prev_u*u+prev_z*z>0, "unresolved change of direction")
                stepsigns |= 1 if cross>0 else 2 if cross<0 else 0
            prev_u,prev_z = u,z
        pair = fields[i],fields[j]
        if signs==3:
            turns.add(pair)
        if halfsigns==3:
            half.add(pair)
        if stepsigns==3:
            steps.add(pair)
        if transverse==3:
            poles.add(pair)
    return turns, half, steps, poles


def off_grid():
    # The limits of a discrete screening band cannot be used as cutoffs.
    def difference(x):
        p,q,_,_ = moment_row(1.47,x)
        a,b,_,_ = moment_row(1.51,x)
        return a-p,b-q

    print("Off-grid example (1.47,1.51), target ratio -1.72")
    for x in (.5,1.,2.):
        u,v = difference(x)
        print(f"x={x:.1f}  R={v/u:.6f}")
    for lo,hi in ((.5,1.),(1.,2.)):
        def residual(x):
            u,v = difference(x)
            return v+1.72*u
        sign = residual(lo)
        check(sign*residual(hi)<0,"off-grid bracket")
        for _ in range(48):
            m = (lo+hi)/2
            if sign*residual(m)<0:
                hi=m
            else:
                lo=m
        m=(lo+hi)/2
        u,v=difference(m)
        check(u>0 and abs(v/u+1.72)<1.e-10,"off-grid root")
        print(f"root x={m:.9f}  transverse difference={u:.8f}")


def main():
    fields = [(6+4*i)/100 for i in range(99)]
    xs = [.05*100**(j/1000) for j in range(1001)]
    total = len(fields)*(len(fields)-1)//2
    # Verify the exact derivatives against numerical differences.
    for y in (.06,.8,1.14,1.18,1.46,1.5,2.,3.,3.98):
        for x in (.05,.2,1.,5.):
            h = (1+x)*1.e-5
            u,v = moment_row(y,x-h), moment_row(y,x+h)
            for left,right,exact in zip(u[:2],v[:2],moment_row(y,x)[2:]):
                check(abs((right-left)/(2*h)-exact)<2.e-8*max(abs(exact),1.e-15),
                      "moment derivative")
    turns,half,steps,poles = scan(fields,xs)
    print("y = 0.06 + 0.04 j, j = 0,...,98. Last field = 3.98.")
    print("x = 0.05 * 100^(k/1000), k = 0,...,1000.")
    print(f"Pairs {total}, axial peak y = {peak():.10f}")
    print(f"Both signs of det(v,v') at 1001 widths: {len(turns)} ({100*len(turns)/total:.4f}%)")
    print(f"Same calculation at 501 widths: {len(half)}; changed {len(half^turns)}")
    print(f"Adjacent oriented increments of both signs: {len(steps)}; changed {len(steps^turns)}")
    print(f"Transverse sign changes: {len(poles)}, also turning: {len(poles & turns)}")
    print("Flagged pairs grouped by weaker field")
    for y,n in sorted(Counter(a for a,b in turns).items()):
        big = sorted(b for a,b in turns if a==y)
        print(f"y1={y:.2f}, count={n}, min y2={min(big):.2f}, max y2={max(big):.2f}")
    check(len(turns)==127 and total==4851, "scan count")
    check(turns==half==steps, "grid and oriented turn checks")
    check(len(poles)==2132 and len(poles & turns)==58, "pole counts")
    check(all(1.14<=a<=1.46 and b>=1.50 for a,b in turns), "screening band")
    check(abs(peak()-1.1639965314)<1e-10,"peak location")
    off_grid()
    print("PASS")


if __name__ == "__main__":
    main()
