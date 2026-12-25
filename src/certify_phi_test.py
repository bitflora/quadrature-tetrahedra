"""Tests for certify_phi.py (F37). usage (from src/): certify_phi_test.py
1. The explicit spaces of the minimal elements, checked in floating point by separate code: nodes rebuilt from the certificate,
   function values at random points, moments by the factorial formula.
2. Wrong inputs: a rule off by 1e-12, an unproven rule or a rule of too low degree must not be proven; a damaged basis function
   must be repaired with a visible shift."""
import copy, glob, json
from itertools import permutations, product
from math import factorial, prod
import numpy as np
from mlcore import monomials
from certify_phi import certify, RES

mm=lambda D:[m for m in product(range(D+1),repeat=4) if sum(m)==D]
for f in sorted(glob.glob('../results/minimal/space_*.json')):
    d=json.load(open(f)); C=json.load(open(('../results/minimal/' if d['n']<40 else '../results/freespace/')+d['rule_certificate'])); D,p,n=d['D'],d['p'],d['n']
    # nodes rebuilt here from the certificate's class values
    cls={'V':(1,'a000'),'Em':(1,'aa00'),'Ep':(2,'ab00'),'F1':(1,'aaa0'),'F3':(2,'aab0'),'I1':(1,'aaaa'),'I4':(2,'aaab'),'I6':(2,'aabb'),'I12':(3,'aabc')}
    u=list(map(float,C['unknowns'])); X=[];W=[];k=0
    for o in C['pattern']:
        nl,t=cls[o]; w=u[k]; v=dict(zip('abc',u[k+1:k+nl])); k+=nl; l='abc'[nl-1]; v[l]=(1-sum(v.get(c,0) for c in t if c not in ('0',l)))/t.count(l); v['0']=0.
        for q in sorted(set(permutations(t))): X.append([v[c] for c in q]); W.append(w)
    X=np.array(X);W=np.array(W); M=np.array(monomials(D,4)); Phi=np.array(d['Phi'])
    ev=lambda P:np.prod(np.asarray(P)[:,None,:]**M[None].astype(float),axis=2)@Phi.T
    A=ev(X); perm=A.argmax(0); assert sorted(perm)==list(range(n))  # node of each basis function, found from its values
    Y=X[perm]; w=W[perm]; r=np.random.default_rng(0); P=r.dirichlet(np.ones(4),300); F=P.copy(); F[:,2]=0; F/=F.sum(1)[:,None]
    B=ev(P); on=Y[:,2]<1e-12; q=mm(p); mv=lambda P,ms:np.array([[prod(x**e for x,e in zip(y,m)) for m in ms] for y in P])
    mean=lambda m:6*prod(map(factorial,m))/factorial(sum(m)+3); qs=mm(p-2); I=np.array([[mean(tuple(a+b for a,b in zip(m,z))) for z in qs] for m in M.tolist()])
    eq=0
    for g in permutations(range(4)):
        at=[int(np.abs(X_-Y).sum(1).argmin()) for X_ in Y[:,list(g)]]; eq=max(eq,np.abs(ev(P[:,list(g)])[:,at]-B).max())
    print(f"degree {p}, {n} nodes, D {D}: weights sum {w@np.ones(n)-1:+.0e} min {w.min():.1e}; nodal {np.abs(A[perm]-np.eye(n)).max():.0e}; P_p {np.abs(B@mv(Y,q)-mv(P,q)).max():.0e}; off-face trace {np.abs(ev(F)[:,~on]).max():.0e} (on-face max {np.abs(ev(F)[:,on]).max():.1f}); accuracy {np.abs(Phi@I-w[:,None]*mv(Y,qs)).max():.0e}; equivariance {eq:.0e}; max |phi| {np.abs(B).max():.1f}")

d=json.load(open(RES+'/best_ML4n62.json')); C=json.load(open(RES+'/cert_ML4n62.json')); D=4+d['kmax']
OUT=[]
def t(n,C,Phi=d['Phi'],D=D):
    try: r,_=certify(C,D,Phi); OUT.append(r['proven']); print(n,'->','proven' if r['proven'] else 'not proven',{k:'%.0e'%v for k,v in r['residual_bounds'].items()},'shift %.1e'%r['max_shift'])
    except (AssertionError,ZeroDivisionError) as e: OUT.append(None); print(n,'-> refused',type(e).__name__)
t('unchanged',C)
for i,what in ((0,'weight'),(2,'node position')):
    B=copy.deepcopy(C); v=B['unknowns'][i]; B['unknowns'][i]=str(float(v)*(1+1e-12)); t(f'{what} {i} off by 1e-12 relative',B)
B=copy.deepcopy(C); B['proven']=False; t('unproven rule',B)
P=copy.deepcopy(d['Phi']); P[30]=[v*1.01 for v in P[30]]; t('one basis function off by 1% (must be repaired, large shift)',C,P)
C2=json.load(open(RES+'/cert_ML4n77.json')); C2['p']=5; t('degree-4 rule claimed as degree 5',C2,[[0]*715]*77,9)
assert OUT == [True, False, False, None, True, False], OUT
print("all as expected")
