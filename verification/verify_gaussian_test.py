#!/usr/bin/env python3
"""Critical flux-increment test. Python 3.9+, only the standard library.

All examples use gamma=tau=a_*=1, beta=.45, delta=0, y_e=1.8.
The small-gradient sufficient condition is checked by rational bounds.
The rest is an independent floating-point diagnostic on a prescribed
triaxial field. It is not an existence calculation or an observation.
"""
from fractions import Fraction as F
from itertools import product
from math import cos, exp, factorial, fsum, pi, prod, sqrt


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def uniform_cutoff():
    # No bound on tau or on the amplitude of w is used in this test.
    # epsilon = P Lip(DV) bounds the derivative of V-Id on the gradient ball.
    epsilon = F(1,100)
    P = F(1,120)
    require(P*F(6,5)==epsilon, "uniform flux radius")
    b0 = (4+3*epsilon)/(1-epsilon)
    d0 = 1-b0*epsilon/(1+epsilon)
    b1 = b0/((1-epsilon)*d0)
    delta = 3/b1**2
    require(d0>0 and 0<delta<1, "uniform covariance bounds")
    flux = 1-6*epsilon
    det_upper = (1-delta)*(1+epsilon)/d0
    require(det_upper < F(881,1000) and flux-det_upper>F(59,1000),
            "uniform comparison insufficient")

    # A separate finite rational matrix check uses positive eigenvalues
    # c_i of I+X. Q(X) + (1-delta) sum (c_i-1)^2/c_i is reconstructed
    # from the elementary symmetric polynomials of 1/c_i.
    count = 0
    spectrum = [F(1,4),F(1,3),F(2,5),F(1,2),F(2,3),F(1),F(2),F(5),F(50)]
    for c in product(spectrum,repeat=3):
        x = [1/j for j in c]
        r = sum(x)
        if r>b1:
            continue
        s2 = x[0]*x[1]+x[0]*x[2]+x[1]*x[2]
        s3 = prod(x)
        q = prod(c)-1-sum(j-1 for j in c)
        u = sum((j-1)**2/j for j in c)
        left = (q+(1-delta)*u)*s3
        right = 1-delta*s2-(4-r-delta*(6-r))*s3
        require(left==right and left>=0,"determinant identity")
        count+=1
    print("Uniform in tau, epsilon <= 1/100, P <= 1/120 in these units")
    print("b0 %.12f, d0 %.12f, b1 %.12f, delta %.12f" %
          (float(b0),float(d0),float(b1),float(delta)))
    print("Flux lower %.12f, determinant upper %.12f, gap %.12f" %
          (float(flux),float(det_upper),float(flux-det_upper)))
    print("Additional determinant identity checks on %d rational spectra" % count)


def cutoff():
    beta, y_e, P = F(9,20), F(9,5), F(1,20)
    s, K, b = F(101,100), F(6,5), F(36,1000)
    x, y = y_e - s*P, y_e + s*P
    t = x + beta*x**3
    lower_exp = sum((t**j/F(factorial(j)) for j in range(14)), F(0))
    require(lower_exp > 64 and (1-F(1,64))*s*s > 1, "S bound")
    d = 1 + 3*beta*y*y
    require((1+3*beta*x*x)**2 > 6*beta*y, "mu'' sign")
    K0 = s**3 * (4*d + y*(d*d - 6*beta*x))/64
    require(K0 < K and b*b/(1+b) >= P*P/2, "flux or covariance bound")
    M, m = 1+K*P, 1-2*K*P
    c1 = 2*m-M-K*P
    c2 = (F(1,2)+M*b/3)*M**2*(1+b)
    gap = c1-c2
    require(gap>F(43,1000), "gradient cutoff insufficient")
    print("Exact rational inequalities, gamma=tau=a_*=1, beta=0.45, y_e=1.8")
    print("P <= 1/20, shifted y range",x,y)
    print("Taylor lower sum through 13 > 64, ||S^-1|| <= 101/100")
    print("Lipschitz upper bound %.12f < 6/5" % float(K0))
    print("M <= 1.06, m >= 0.88, covariance b <= 0.036")
    print("Flux lower %.12f, determinant upper %.12f, gap %.12f" %
          (float(c1),float(c2),float(gap)))
    return float(c1),float(c2)


# U=exp(w/2)=1+g, g=A exp(-Y.D.Y/2). H U=1+f, f=B exp(-Y.E.Y/2).
# All matrices D and E are given by their diagonals.
A = .06
D = (.25,1/9,1/16)
E = tuple(d/(1+2*d) for d in D)
B = A/sqrt(prod(1+2*d for d in D))
Y0 = 1.8


def law(y):
    e = exp(-y-.45*y**3)
    return 1-e, (1+1.35*y*y)*e


mu, slope = law(Y0)
Si = (1/sqrt(mu),1/sqrt(mu),1/sqrt(mu+Y0*slope))
I = range(3)


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def gauss(y,d,c):
    v = (d[0]*y[0],d[1]*y[1],d[2]*y[2])
    h = c*exp(-.5*dot(v,y))
    t = h/(1+h)
    p = (-2*t*v[0],-2*t*v[1],-2*t*v[2])
    u = 2*t*(1-t)
    # Symmetric matrix stored in order 11,22,33,23,13,12.
    L = (u*v[0]**2-2*t*d[0],u*v[1]**2-2*t*d[1],u*v[2]**2-2*t*d[2],
         u*v[1]*v[2],u*v[0]*v[2],u*v[0]*v[1])
    return 1+h,p,L


def flux(p):
    r = (-Si[0]*p[0],-Si[1]*p[1],Y0-Si[2]*p[2])
    y = sqrt(dot(r,r))
    a,da = law(y)
    v = (Si[0]*r[0],Si[1]*r[1],Si[2]*r[2])
    V = (-a*v[0],-a*v[1],Si[2]*Y0*mu-a*v[2])
    t = da/y
    dv = (a*Si[0]**2+t*v[0]**2,a*Si[1]**2+t*v[1]**2,a*Si[2]**2+t*v[2]**2,
          t*v[1]*v[2],t*v[0]*v[2],t*v[0]*v[1])
    return V,dv


def cofactor(z):
    a,b,c,d,e,f = z
    return b*c-d*d,a*c-e*e,a*b-f*f,e*f-a*d,d*f-b*e,d*e-c*f


def det(z):
    a,b,c,d,e,f = z
    return a*b*c+2*d*e*f-a*d*d-b*e*e-c*f*f


def trace_xy(u,v):
    return dot(u,v)+2*(u[3]*v[3]+u[4]*v[4]+u[5]*v[5])


def quantities(y):
    u,p,L0 = gauss(y,D,A)
    v,q,L = gauss(y,E,B)
    Vp,Mp = flux(p)
    Vq,Mq = flux(q)
    delta = tuple(p[i]-q[i] for i in I)
    pair = tuple(p[i]+q[i] for i in I)
    nonlinear = dot(pair,tuple(Vp[i]-Vq[i] for i in I))
    # Q(Mq L)=tr(cof(Mq) cof(L))+det(Mq)det(L).
    Q = trace_xy(cofactor(Mq),cofactor(L))+det(Mq)*det(L)
    g = trace_xy(Mp,L0)
    jac_minus_one = trace_xy(Mq,L)+Q
    return (u*v*(dot(p,p)-dot(q,q)), u*v*dot(delta,delta),
            u*v*nonlinear, 2*u*v*Q, 2*u*v*(jac_minus_one-g))


def legendre(n,R):
    # The zeros are determined on [-1,1], then scaled to [0,R].
    z = []
    for k in range(n):
        x = cos(pi*(k+.75)/(n+.5))
        for _ in range(30):
            f,h = 1.,x
            for j in range(2,n+1):
                f,h = h,((2*j-1)*x*h-(j-1)*f)/j
            deriv = n*(f-x*h)/(1-x*x)
            new = x-h/deriv
            if abs(new-x)<2e-16:
                break
            x=new
        z.append((R*(1+x)/2,R/((1-x*x)*deriv**2)))
    require(abs(fsum(t for _,t in z)-R)<1e-11,"quadrature weights")
    return z


def integrate(n,R):
    # The first two axes are reflection invariant. Both axial signs are used.
    gl = legendre(n,R)
    scale = tuple(1/sqrt(e) for e in E)
    vol = 4*prod(scale)
    rows = [[] for _ in range(5)]
    for (x,wx),(y,wy),(z,wz) in product(gl,repeat=3):
        wt = vol*wx*wy*wz
        for sign in (1,-1):
            vals = quantities((scale[0]*x,scale[1]*y,sign*scale[2]*z))
            for row,t in zip(rows,vals):
                row.append(wt*t)
    return tuple(fsum(row) for row in rows)


def exact_sums():
    # Independent Gaussian moments of mu |p|^2, mu |q|^2, mu p.q.
    # The rational factor 1/(1+g) or 1/(1+f) is expanded geometrically.
    def moment(m,n,v,w):
        h = [m*D[i]+n*E[i] for i in I]
        return 4*A**m*B**n*(2*pi)**1.5/sqrt(prod(h))*sum(v[i]*w[i]/h[i] for i in I)
    p2 = fsum((-1)**j*(moment(j,0,D,D)+moment(j,1,D,D)) for j in range(2,22))
    q2 = fsum((-1)**j*(moment(0,j,E,E)+moment(1,j,E,E)) for j in range(2,22))
    pq = moment(1,1,D,E)
    return p2-q2, 2*(p2-pq)


def covariance(y):
    # Conditional second moment from H(U p p^T)/(H U), at a fixed Y.
    v,q,L = gauss(y,E,B)
    cov = [[-q[i]*q[j] for j in I] for i in I]
    for k in range(2,22):
        den = [1+2*k*d for d in D]
        center = [y[i]/den[i] for i in I]
        ht = (-1)**k*A**k*exp(-.5*k*sum(y[i]*D[i]*center[i] for i in I))/sqrt(prod(den))
        for i,j in product(I,repeat=2):
            cov[i][j] += 4*ht*D[i]*D[j]*(center[i]*center[j]+(2/den[i] if i==j else 0))/v
    # Schur condition Cov[p] - 2 L (I+L)^(-1) L >= 0.
    C = tuple(t+(i<3) for i,t in enumerate(L))
    require(det(C)>0 and C[0]>0 and C[0]*C[1]>C[5]**2,"conditional covariance")
    inv = tuple(e/det(C) for e in cofactor(C))
    order = [(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]
    schur = tuple(cov[i][j]-2*(L[k]-(i==j)+inv[k]) for k,(i,j) in enumerate(order))
    require(min(schur[:3])>0 and min(cofactor(schur)[:3])>0 and det(schur)>0,
            "conditional Schur bound")
    return sum(schur[:3]),det(schur)


def main():
    c1,c2 = cutoff()
    uniform_cutoff()
    require(2*A*sqrt(max(D))*exp(-.5)<.05,"prescribed gradient")
    print("\nTriaxial Gaussian input, A=.06, D=diag(1/4,1/9,1/16)")
    print("Gradient upper %.12f" % (2*A*sqrt(max(D))*exp(-.5)))
    for y in [(0,0,0),(1,-2,3),(-3,.5,2),(4,3,-2)]:
        print("Y",y,"conditional Schur trace %.9e determinant %.9e" % covariance(y))
    Sref,Dref = exact_sums()
    print("Gaussian moments S %.12f D %.12f" % (Sref,Dref))
    print(" n  R       S               D              flux           2 int Q        direct residual")
    prev = None
    for n,r in [(19,9),(29,10)]:
        u,v,f,j,t = integrate(n,r)
        d = u+v
        print("%2d %2d" % (n,r), *(f"{x:15.11f}" for x in (u,d,f,j,t)))
        if prev is not None:
            drift = max(abs(i-j) for i,j in zip(prev,(u,d,f,j,t)))
            print("Max grid change %.3e, integration-by-parts discrepancy %.3e" %
                  (drift,abs(t-f-j)))
        prev = (u,d,f,j,t)
    require(0<u<=d<=2*u and f>=c1*u and j>=-c2*u and t>=(c1-c2)*u,"integrated bound")
    require(max(abs(t-f-j),abs(Sref-u),abs(Dref-d))<1e-9 and drift<1e-5,"quadrature check")
    print("PASS")


if __name__=="__main__":
    main()
