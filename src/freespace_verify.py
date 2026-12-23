"""Check a freespace_joint.py element by function values at random points (not coefficients) and save it on its own.
usage: freespace_verify.py FILE.jsonl --pattern "..." --out BEST.json"""
import argparse, json
import numpy as np
from itertools import permutations
from freespace_mesh import pick, stiffness
from freespace_search import ORB
a = argparse.ArgumentParser(); a.add_argument("file"); a.add_argument("--pattern"); a.add_argument("--out"); a = a.parse_args()
r = pick(a.file, 0, a.pattern); el, Sl, Phi = stiffness(r); T = el.T; p = T.p; rng = np.random.default_rng(3)
val = lambda P: Phi @ np.prod(P[:, None, :] ** T.M[None].astype(float), axis=2).T
P = rng.dirichlet(np.ones(4), 400); F = P.copy(); F[:, 3] = 0; F /= F.sum(1)[:, None]
A, B = val(P), val(F); off = el.X[:, 3] > 1e-12; dev = 0; g_ = list(permutations(range(4)))
for g, gx in zip(g_, el.gx): dev = max(dev, np.abs(val(P[:, list(g)])[gx] - A).max())
mon = np.array([[np.prod(x ** np.array(m, float)) for m in map(tuple, np.array([m for m in __import__('mlcore').monomials(p, 4)]))] for x in P])
VX = np.array([[np.prod(x ** np.array(m, float)) for m in __import__('mlcore').monomials(p, 4)] for x in el.X])
q = np.array([[np.prod(x ** np.array(m, float)) for m in T.qs] for x in el.X]); w, v = np.linalg.eigh(np.einsum("aaij->ij", Sl) * 1.0)
res = dict(n=el.n, dimU=int(np.linalg.matrix_rank(A, tol=1e-9)), nodal=float(np.abs(val(el.X) - np.eye(el.n)).max()), offface_trace=float(np.abs(B[off]).max()), equivariance=float(dev),
           Pp_reproduction=float(np.abs(A.T @ VX - mon).max()), C3=float(np.abs(Phi @ T.Mom0.T - el.W[:, None] * q).max()), rule=float(np.abs(el.moments()).max()), min_weight_times_n=float(el.W.min() * el.n),
           min_bary=float(el.X[el.X > 1e-12].min()), stiffness_null=[float(x) for x in w[:2] / w[-1]], lebesgue=float(np.abs(A).sum(0).max()))
print(res)
if a.out: json.dump(dict(r, verify=res, monomials="mlcore.monomials(D, 4), D = 4 + kmax, homogeneous", Phi=Phi.tolist(), nodes=el.X.tolist(), weights=el.W.tolist()), open(a.out, "w"))
