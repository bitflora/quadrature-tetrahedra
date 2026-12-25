"""Direct numerical check of the minimal elements ML2n11 and ML3n24 (F36), independent of the general existence theorem:
builds U = P_p + (bubbles x0 x1 x2 x3 r) explicitly, checks unisolvence, conformity and accuracy, and measures the convergence
of the lowest Dirichlet eigenvalue of the unit cube on Kuhn meshes (expected rate 2p).  usage (from src/): minimal_direct.py"""
import json
import numpy as np
from math import factorial,prod
from mlcore import monomials
from freespace_search import ORB
from freespace_opt import nodes
from fem_test import kuhn_mesh
import scipy.sparse as sp, scipy.sparse.linalg as sl
mean=lambda m: 6*prod(map(factorial,m))/factorial(sum(m)+3)
def V(M,X): return np.prod(X[:,None,:]**np.array(M)[None],axis=2)
for name,p in (("ML2n11",2),("ML3n24",3)):
    c=json.load(open(f'../results/minimal/cert_{name}.json')); u=[float(v) for v in c['unknowns']]; k=0; orb=[]
    for o in c['pattern']:
        nl,idx=ORB[o][2],ORB[o][3]; w=u[k]; v=u[k+1:k+nl]; k+=nl; mu=[idx.count(j) for j in range(nl)]; v=v+[(1-sum(a*b for a,b in zip(mu,v)))/mu[-1]]
        orb.append((o,w,[v[i] if i>=0 else 0. for i in idx]))
    X,W=nodes(orb); n=len(X); I=[i for i in range(n) if X[i].min()>1e-12]; D=4+p+1   # bubbles b*r, r in P_{p+1}
    MD=monomials(D,4); R=monomials(D-4,4); Q=monomials(p-2,4)
    A=np.vstack([V([tuple(a+1 for a in r) for r in R],X[I]), np.array([[mean(tuple(a+1+b for a,b in zip(r,q))) for r in R] for q in Q])])
    rhs=np.vstack([np.eye(len(I)), (W[I]*V(Q,X[I]).T)]); B=np.linalg.pinv(A)@rhs
    print(name,n,'nodes: rank of bubble conditions',np.linalg.matrix_rank(A),'of',len(A),'residual %.1e'%abs(A@B-rhs).max())
    # U basis as degree-D polynomials: P_p homogenised + bubbles
    col={m:i for i,m in enumerate(MD)}; rows=[]
    for m in monomials(p,4):
        r=np.zeros(len(MD))
        for t in monomials(D-p,4): r[col[tuple(a+b for a,b in zip(m,t))]]+=factorial(D-p)/prod(map(factorial,t))
        rows.append(r)
    for j in range(len(I)):
        r=np.zeros(len(MD))
        for i,m in enumerate(R): r[col[tuple(a+1 for a in m)]]=B[i,j]
        rows.append(r)
    U=np.array(rows); Vn=U@V(MD,X).T; r=np.linalg.matrix_rank(Vn); Phi=np.linalg.solve(Vn,U)
    ex=max(abs(Phi@np.array([mean(tuple(a+b for a,b in zip(m,q))) for m in MD])-W*V([q],X)[:,0]).max() for q in Q)
    F=np.random.default_rng(0).dirichlet(np.ones(3),200); F=np.hstack([F,np.zeros((200,1))]); off=X[:,3]>1e-12
    print('  dim U',r,'cond %.0f'%np.linalg.cond(Vn),'C3 error %.1e'%ex,'trace of off-face nodes %.1e'%abs(Phi@V(MD,F).T)[off].max())
    # reference stiffness and lowest Dirichlet eigenvalue 3 pi^2 on the cube
    dm=lambda m,a: (m[a],tuple(v-(i==a) for i,v in enumerate(m)))
    S4=np.zeros((4,4,n,n)); Md=np.array(MD)
    E=np.array([[mean(tuple(a+b for a,b in zip(x,y))) for y in monomials(D-1,4)] for x in monomials(D-1,4)]); c1={m:i for i,m in enumerate(monomials(D-1,4))}
    G=[]
    for a in range(4):
        T=np.zeros((len(MD),len(c1)))
        for i,m in enumerate(MD):
            if m[a]: T[i,c1[dm(m,a)[1]]]=m[a]
        G.append(Phi@T)
    for a in range(4):
        for b in range(4): S4[a,b]=G[a]@E@G[b].T
    prev=None
    for N in (2,3,4,6):
        C=np.array(kuhn_mesh(N),float); ne=len(C); assert C.shape==(ne,4,3)
        J=np.concatenate([C,np.ones((ne,4,1))],2); inv=np.linalg.inv(J); gr=inv[:,:3,:].transpose(0,2,1); vol=abs(np.linalg.det(J))/6
        K=np.einsum('e,eax,ebx,abij->eij',vol,gr,gr,S4); xy=np.einsum('na,eax->enx',X,C).reshape(-1,3)
        key=np.round(xy*1e7).astype(np.int64); _,ix,inv_=np.unique(key,axis=0,return_index=True,return_inverse=True); dof=inv_.reshape(ne,n); nd=len(ix)
        KK=sp.csr_matrix((K.ravel(),(np.repeat(dof,n,1).ravel(),np.tile(dof,(1,n)).ravel())),shape=(nd,nd)); M=np.bincount(dof.ravel(),(vol[:,None]*W).ravel(),nd)
        z=xy[ix]; fr=np.where((z.min(1)>1e-9)&(z.max(1)<1-1e-9))[0]; s=1/np.sqrt(M[fr]); H=sp.diags(s)@KK[fr][:,fr]@sp.diags(s); H=(H+H.T)/2
        lam=sl.eigsh(H.tocsc(),k=1,sigma=0,which='LM')[0][0]; e=abs(lam/(3*np.pi**2)-1); print('  N',N,'dofs',len(fr),'rel. error %.2e'%e, '' if prev is None else 'rate %.2f (expect %d)'%(np.log(prev[1]/e)/np.log(N/prev[0]),2*p)); prev=(N,e)
