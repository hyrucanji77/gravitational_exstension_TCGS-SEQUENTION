#!/usr/bin/env python3
"""Outer quantiles and the local precision of a joint stretch fit.

Synthetic matched linear problem from verify_reference_stretch.py.
G/D=1, true (alpha,tau)=(1.25,1), and shape [1-(r/6)^2]_+^6.
All coordinates use the same fixed physical chart. The Jacobian holds
the synthetic fields and measured load radii fixed. The noise assumption
is equal independent errors on radius differences, not on individual
radii or raw masses. A 0.10 standard deviation in log(tau) is a local
relative-error target. The calculation is not a bound on shape errors.
"""
from math import exp, fsum, log, sqrt
import verify_reference_stretch as radial

Q = (.02, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .98)
TRUE = (log(radial.ALPHA), log(radial.TAU), 0.)
R0 = tuple(radial.R * radial.bisect(radial.cdf, q, 0., 1.) for q in Q)
MEDIAN = R0[Q.index(.50)]
check = radial.check


def record(grid, mass, dilation):
    # The existing forward solver evaluates the chosen quantiles when
    # recording the synthetic load. Its trial function needs no globals.
    previous = radial.QUANTILES
    try:
        radial.QUANTILES = Q
        return grid.record(mass, dilation)
    finally:
        radial.QUANTILES = previous


def comparison(one, two):
    def residual(p):
        a, t, eps = exp(p[0]), exp(p[1]), p[2]
        return [(1+eps)*x-y for x, y in zip(one(a,t), two(a,t))]
    return residual


def jacobian(residual, p, step=1.e-4):
    columns = []
    for j in range(3):
        left, right = list(p), list(p)
        left[j] -= step
        right[j] += step
        columns.append([(a-b)/(2*step) for a,b in
                        zip(residual(right),residual(left))])
    return columns


def dot(x,y):
    return fsum(a*b for a,b in zip(x,y))


def norm(x):
    return sqrt(dot(x,x))


def minus(x,c,y):
    return [a-c*b for a,b in zip(x,y)]


def project(x,basis):
    # Modified Gram-Schmidt with one reorthogonalization pass.
    v = list(x)
    for _ in range(2):
        for u in basis:
            v = minus(v,dot(v,u),u)
    return v


def qr(columns):
    q = []
    for col in columns:
        v = project(col,q)
        h = norm(v)
        check(h>1.e-7, "rank-deficient derivative")
        q.append([x/h for x in v])
    return q


def solve(columns, rhs):
    # Least squares for an overdetermined system with just three columns.
    basis = qr(columns)
    result = [0.]*len(columns)
    for j in reversed(range(len(columns))):
        r = dot(basis[j], rhs) - fsum(dot(basis[j],columns[k])*result[k]
                                      for k in range(j+1,len(columns)))
        result[j] = r/dot(basis[j],columns[j])
    return result


def tolerance(columns):
    # After projecting away the alpha and stretch columns, the norm of
    # the remaining log(tau) column is 1/sqrt(((J^T J)^-1)[1,1]).
    a, t, e = columns
    score = norm(project(t, qr([a,e])))
    # Independent check via the squared row norm of the pseudoinverse.
    row = [solve(columns,[float(j==i) for i in range(len(Q))])[1]
           for j in range(len(Q))]
    check(abs(norm(row)*score-1.) < 2.e-11, "conditional precision")
    return .10*score


def three_parameter_fit(residual):
    # Exact synthetic observations for a nonzero stretch, initialized
    # with a different alpha and tau and with no assumed distortion.
    p = (log(1.2),log(.95),0.)
    for _ in range(9):
        r = residual(p)
        step = solve(jacobian(residual,p), r)
        p = minus(p,1.,step)
        if norm(step)<2.e-10:
            break
    fitted = (exp(p[0]),exp(p[1]),p[2])
    check(norm(minus(fitted,1.,(1.25,1.,.001)))<3.e-6, "three-parameter fit")
    check(norm(residual(p))<1.e-7, "joint quantile residual")
    return fitted


def evaluate(n):
    grid = radial.Grid(n)
    one = record(grid,1.,0.)
    stretched = record(grid,2.,.001)
    # Reproduce the original misspecified two-quantile fit. The existing
    # solve() routine accepts the .20,.80,.50 order. Keep .98 out of it.
    def subset(data):
        def trial(a,t):
            v = data(a,t)
            return [v[Q.index(q)] for q in (.20,.80,.50)]
        return trial

    (a,t,median),_,_ = radial.solve(subset(one), subset(stretched),.001)
    switched = comparison(one,stretched)
    residuals = switched((log(a),log(t),0.))
    check(abs(abs(residuals[Q.index(.5)])-median)<1.e-12, "median holdout")
    outer = abs(residuals[Q.index(.98)])
    check(7.7<outer/median<7.9, "outer-quantile signal")
    fitted = three_parameter_fit(switched)
    print("N =",n)
    print("Masses 1,2  stretch 0.1%%  fit ignoring stretch: alpha=%.8f tau=%.8f"%(a,t))
    print("|R(.50)|=%.7e  |R(.98)|=%.7e  ratio=%.5f"%(median,outer,outer/median))
    print("Joint noiseless fit: alpha=%.8f tau=%.8f epsilon=%.9f"%fitted)
    estimates = [median,outer]
    for m in (1,8):
        first = one if m==1 else record(grid,m,0.)
        second = record(grid,2*m,0.)
        comparison0 = comparison(first,second)
        check(norm(comparison0(TRUE)) < 1.e-7, "homologous records")
        columns = jacobian(comparison0,TRUE)
        check(norm(minus(columns[2],1.,R0)) < 1.e-7,"stretch column")
        sig = tolerance(columns)
        half = tolerance(jacobian(comparison0,TRUE,5.e-5))
        check(abs(sig/half-1.)<1.e-6,"jacobian step")
        print("Masses %d,%d  sigma_R=%.8e  relative=%.6f%% of r0(.50)"%
              (m,2*m,sig,100*sig/MEDIAN))
        estimates.append(sig)
    return estimates


def main():
    print("Pure stretch, equal independent noise in each transported radius difference")
    print("Quantiles:", " ".join("%.2f"%q for q in Q))
    print("Unstretched reference r0(.50)=%.10f"%MEDIAN)
    print("Local Jacobian at zero stretch. Target sd(log tau)=0.10")
    coarse = evaluate(192)
    fine = evaluate(384)
    check(max(abs(a/b-1.) for a,b in zip(coarse,fine))<1.e-5,"mesh refinement")
    print("Relative changes on mesh refinement < 1e-5 for both holdouts and both tolerances")
    print("PASS")


if __name__ == "__main__":
    main()
