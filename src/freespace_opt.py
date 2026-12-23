"""Build and optimize conforming spaces on the node sets of freespace_search.py (F33).

Nodal basis Phi (n x monomials of degree D, homogeneous). Phi = Phi0 + sum_j z_j B_j where
 * Phi0 is the hierarchical (edge, face, cell) minimum-energy extension that reproduces P_p and meets the
   accuracy condition int(Phi_i q) = w_i q(x_i), q in P_{p-2};
 * the B_j span ALL S4-equivariant perturbations of degree D that vanish at every node, have zero moments
   against P_{p-2}, annihilate P_p and keep the face trace a function of that face's nodal values.
So every z gives a valid element (same nodes, weights, conformity, accuracy). The dispersion score
 log( sqrt(lambda_max) * C^(2/p) ) is minimized over z by L-BFGS with Hellmann-Feynman gradients; lambda_max is
replaced by a high power norm over the Bloch spectrum at theta in {0, pi}^3.

usage: freespace_opt.py results/freespace/p5.jsonl --n 72 --kmax 6 --screen     (min-energy score of every solution)
       freespace_opt.py results/freespace/p5.jsonl --n 72 --sol 0 --kmax 6 --out FILE.json
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from itertools import permutations
import numpy as np
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.optimize import minimize
from mlcore import monomials, simplex_integral
from fem_test import kuhn_mesh
from spaceopt import homog_vec, stiffness_monomials
from freespace_search import ORB, basis, resjac, lm

G = list(permutations(range(4)))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")


def directions(n, seed=11):
    """Directions spread over the fundamental domain of the Kuhn mesh's symmetries (axis permutations and inversion)."""
    P = [list(q) for q in permutations(range(3))]; im = lambda d: np.array([s * d[q] for q in P for s in (1, -1)])
    D = [np.array(v, float) / np.linalg.norm(v) for v in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, 0), (1, 1, -1))]
    X = np.random.default_rng(seed).normal(size=(3000, 3)); X /= np.linalg.norm(X, axis=1)[:, None]
    m = np.max([(X @ im(d).T).max(1) for d in D], axis=0)
    while len(D) < n: i = int(np.argmin(m)); D.append(X[i]); m = np.maximum(m, (X @ im(X[i]).T).max(1))
    return np.array(D)


# F33 used 7 directions; the F34 optimizer can exploit so few (error cancels on them only)
DIRS = directions(18)
DCHK = np.random.default_rng(5).normal(size=(40, 3)); DCHK /= np.linalg.norm(DCHK, axis=1)[:, None]


def nodes(orbits):
    X, W, kind = [], [], []
    for o, w, x in orbits:
        idx = ORB[o][3]
        for q in {tuple(idx[i] for i in q): q for q in permutations(range(4))}.values():
            X.append([x[i] for i in q]); W.append(w)
    return np.array(X), np.array(W)


def null(A, tol=1e-10):
    u, s, vt = np.linalg.svd(A, full_matrices=True)
    r = int((s > tol * s[0]).sum())
    return vt[r:]


def equi(rq, rk):
    """Orthonormal basis (s, a, j) of the matrices M with rq(g) M rk(g)^T = M for all g (rq, rk orthogonal)."""
    na, nk = rq[0].shape[0], rk[0].shape[0]
    m = int(round(sum(np.trace(a) * np.trace(b) for a, b in zip(rq, rk)) / len(rq)))    # rank of the Reynolds projector
    if not m: return np.zeros((0, na, nk))
    R = np.random.default_rng(0).normal(size=(min(m + 8, na * nk), na, nk))
    P = lambda R: sum(np.matmul(a @ R, b.T) for a, b in zip(rq, rk)) / len(rq)
    u, s, vt = np.linalg.svd(P(P(R)).reshape(len(R), -1), full_matrices=False)
    assert s[m - 1] > 1e-3 * s[0] and (len(s) == m or s[m] < 1e-8 * s[0]), "not a projector"
    return vt[:m].reshape(-1, na, nk)


def load_rule(path):
    import stiffness_verify
    _, X, W = stiffness_verify.load_rule(path); X, W = np.array(X, float), np.array(W, float)
    return X, W / W.sum()


class Mono:
    """Degree-dependent tables (shared between elements)."""
    def __init__(self, p, kmax, rule=None):
        self.rule = rule
        self.p, self.D = p, 4 + kmax
        self.mons = monomials(self.D, 4); self.col = {m: i for i, m in enumerate(self.mons)}
        M = np.array(self.mons); self.M = M
        self.S = stiffness_monomials(self.mons, os.path.join(CACHE, f"stiff_mon_D{self.D}.npy"))
        Gm = np.full((3, 3), -1 / 3) + np.eye(3) * 4 / 3       # regular tetrahedron: S4-invariant energy
        self.H = np.einsum("ab,abij->ij", Gm, self.S)
        # all six Kuhn tetrahedra have the same metric |det B| B^-1 B^-T in their local vertex order
        Gt = []
        for t in kuhn_mesh(1):
            Bt = (t[1:] - t[0]).T; Bi = np.linalg.inv(Bt); Gt.append(abs(np.linalg.det(Bt)) * Bi @ Bi.T)
        assert np.abs(np.array(Gt) - Gt[0]).max() < 1e-12
        self.SK = np.einsum("ab,abij->ij", Gt[0], self.S)
        self.P = np.array([homog_vec(a, self.D, self.col) for a in monomials(p, 4)])
        self.qs = monomials(p - 2, 4)
        self.Mom = np.array([[float(simplex_integral(tuple(a + b for a, b in zip(m, q)), 3)) for m in self.mons] for q in self.qs])
        self.supp = (M > 0).sum(1)
        self.face = M[:, 3] == 0
        self.B = np.where(self.supp == 4)[0]
        if rule:  # quadrature stiffness and C8 functionals Q(d_a m q) - int(d_a m q), q in P_{p-1}, appended to Mom
            X, W = load_rule(rule); sel = X[None] ** np.arange(self.D + 1)[:, None, None]   # power, point, coordinate
            mon = lambda E: np.prod([sel[np.maximum(E[:, j], 0), :, j] for j in range(4)], axis=0) * (E.min(1) >= 0)[:, None]
            dl = [M[:, j:j + 1] * mon(M - np.eye(4, dtype=int)[j]) for j in range(4)]
            g = np.array([dl[a] - dl[0] for a in (1, 2, 3)])                                 # direction, monomial, point
            Sq = np.einsum("aik,bjk,k->abij", g, g, W / 6, optimize=True)  # S uses volume 1/6
            self.S = Sq; self.SK = np.einsum("ab,abij->ij", Gt[0], Sq)
            I = lambda e: float(simplex_integral(e, 3)) if min(e) >= 0 else 0.0
            c8 = []
            for q in monomials(p - 1, 4):
                qx = np.prod(X ** np.array(q, float), axis=1)
                for a in (1, 2, 3):
                    ex = []
                    for m in self.mons:
                        v = 0.0
                        for j, sg in ((a, 1), (0, -1)):
                            if m[j]: v += sg * m[j] * I(tuple(m[i] + q[i] - (i == j) for i in range(4)))
                        ex.append(v)
                    c8.append(g[a - 1] @ (W * qx) - np.array(ex))
            # orthonormalize the functionals in the energy norm of the cell bubbles (raw values are 1e-6 to 1e-9)
            c8 = np.array(c8); c8 = np.vstack([c8, c8[:, [self.col[(m[1], m[0], m[2], m[3])] for m in self.mons]]])  # a rule may be chiral
            L = np.linalg.cholesky(self.H[np.ix_(self.B, self.B)])
            u, s_, vt = np.linalg.svd(np.linalg.solve(L, c8[:, self.B].T).T, full_matrices=False); keep = s_ > 1e-9 * s_[0] if s_[0] > 1e-12 else s_ < 0
            assert np.abs(c8 - u[:, keep] @ (u[:, keep].T @ c8)).max() < 1e-12, "C8 not enforceable by cell bubbles"
            self.C8 = (u[:, keep] / s_[keep]).T @ c8; self.c8s = s_[keep][-1] / s_[0] if keep.any() else 1.0
        else: self.C8 = np.zeros((0, len(self.mons)))
        self.Mom0 = self.Mom; self.Mom = np.vstack([self.Mom, self.C8])
        self.gm = [np.array([self.col[tuple(m[g[j]] for j in range(4))] for m in self.mons]) for g in G]
        self.F0 = np.where(self.face & (self.supp == 3))[0]


def lowest(A, k2, v=None):
    """Lowest eigenpair of A, known to be near k2: inverse iteration with a Cholesky factor of A - (k2 - 0.02).
    The Rayleigh quotient error is about |A| r^2, so r < 3e-9 is below roundoff."""
    if v is None: v = np.ones(len(A), A.dtype) / len(A) ** .5
    for sh in (.02, .3):
        try: c = cho_factor(A - (k2 - sh) * np.eye(len(A)), check_finite=False)
        except np.linalg.LinAlgError: continue
        for i in range(25):
            y = cho_solve(c, v, check_finite=False); y /= np.linalg.norm(y); r = np.linalg.norm(y - v * (v.conj() @ y)); v = y
            if r < 3e-9: return np.array([np.real(v.conj() @ (A @ v))]), v[:, None]
    return eigh(A, subset_by_index=[0, 0])


class Element:
    def __init__(self, mono, orbits, check=True):
        T = self.T = mono; p = T.p; self.warm = {}
        X, W = nodes(orbits); self.X, self.W = X, W; self.n = n = len(W)
        MX = np.prod(X[:, None, :] ** T.M[None].astype(float), axis=2); self.MX = MX
        self.acc_rule = np.abs(MX.T @ W - np.array([float(simplex_integral(m, 3)) for m in T.mons]))[T.M.max(1) >= 0]
        key = {tuple(np.round(x, 9)): i for i, x in enumerate(X)}
        self.gx = [np.array([key[tuple(np.round(x[list(g)], 9))] for x in X]) for g in G]
        Phi = np.zeros((n, len(T.mons)))
        # vertices and edges: Lagrange interpolation on the edge nodes, homogenized to degree D
        from scipy.special import comb
        for a in range(4):
            for b in range(a):
                on = np.where((X[:, [c for c in range(4) if c not in (a, b)]] < 1e-12).all(1))[0]
                t = X[on, a]; m = len(on) - 1
                V = np.array([[ti ** k * (1 - ti) ** (m - k) for k in range(m + 1)] for ti in t])
                C = np.linalg.inv(V).T  # node x degree-m homogeneous coefficients
                for k in range(m + 1):
                    for l in range(T.D - m + 1):
                        e = [0] * 4; e[a] = k + l; e[b] = T.D - k - l
                        j = T.col[tuple(e)]
                        if min(e[a], e[b]) == 0:  # vertex coefficient: same from every edge
                            Phi[on, j] += C[:, k] * comb(T.D - m, l) / 3.0
                        else:
                            Phi[on, j] += C[:, k] * comb(T.D - m, l)
        # faces
        F0 = T.F0; self.fon = fon = np.where(X[:, 3] < 1e-12)[0]; fint = [i for i in fon if (X[i, :3] > 1e-12).all()]
        Hf = T.H[np.ix_(F0, F0)]  # any S3-invariant positive form
        PF = np.linalg.matrix_rank(T.P[:, T.face], tol=1e-9)
        VF = MX[np.ix_(fon, np.where(T.face)[0])] @ T.P[:, T.face].T
        u, s, vt = np.linalg.svd(VF); rf = int((s > 1e-9 * s[0]).sum())
        assert rf == PF, "face not unisolvent"
        self.sF = s[rf - 1] / s[0]
        QF = u[:, rf:]; self.QF = QF
        pinvF = (vt[:rf].T / s[:rf]) @ u[:, :rf].T
        AF = MX[np.ix_(fint, F0)]
        ed = np.where(T.face & (T.supp <= 2))[0]
        tF = np.zeros((len(fon), len(F0))) + (T.P[:, F0].T @ pinvF).T
        if QF.shape[1]:
            pos = {i: k for k, i in enumerate(fon)}
            rhs = np.array([QF[pos[i]] for i in fint]) - MX[np.ix_(fint, ed)] @ (QF.T @ Phi[np.ix_(fon, ed)]).T
            E = self.minen(Hf, np.zeros((len(F0), QF.shape[1])), AF, rhs)
            tF += QF @ E.T
        self.KF = null(AF) if QF.shape[1] else np.zeros((0, len(F0)))
        for g, gi in zip(G, range(24)):   # image of the face block under coset representatives
            if [v for v in g if v != 3] == [0, 1, 2]:
                fm = T.gm[gi]
                Phi[np.ix_(self.gx[gi][fon], fm[F0])] = tF
        # cell
        B = T.B; iint = np.where(X.min(1) > 1e-12)[0]; rest = np.where(T.supp < 4)[0]
        VP = MX @ T.P.T; u, s, vt = np.linalg.svd(VP); r = int((s > 1e-9 * s[0]).sum())
        assert r == T.P.shape[0] - (T.P.shape[0] - np.linalg.matrix_rank(T.P)), "cell not unisolvent"
        self.sC = s[r - 1] / s[0]; Q = self.Q = u[:, r:]
        pinv = (vt[:r].T / s[:r]) @ u[:, :r].T
        Phi[:, B] = (T.P[:, B].T @ pinv).T
        qv = np.array([np.prod(X ** np.array(q, float), axis=1) for q in T.qs])  # q x n
        AB = np.vstack([MX[np.ix_(iint, B)], T.Mom[:, B]])
        cr = Q.T @ Phi[:, rest]
        rhs = np.vstack([Q[iint] - MX[np.ix_(iint, rest)] @ cr.T, np.vstack([qv * W, np.zeros((len(T.C8), n))]) @ Q - T.Mom[:, rest] @ cr.T])
        HB = T.H[np.ix_(B, B)]; self.HB, self.AB = HB, AB
        c = self.minen(HB, T.H[np.ix_(B, rest)] @ cr.T, AB, rhs)
        Phi[:, B] += Q @ c.T
        self.Phi0 = Phi; self.B, self.rest = B, rest
        if check: self.errs = self.check(Phi)

    @staticmethod
    def minen(H, h, A, rhs):
        """min 1/2 c'Hc + h'c s.t. A c = rhs (A may be rank deficient but consistent)."""
        L = np.linalg.cholesky(H); y0 = np.linalg.solve(L, h)
        AL = np.linalg.solve(L, A.T).T
        # c = L^-T y, min |y + y0|^2 s.t. AL y = rhs
        y = -y0 + np.linalg.pinv(AL, rcond=1e-11) @ (rhs + AL @ y0)
        return np.linalg.solve(L.T, y)

    def check(self, Phi):
        T = self.T; X = self.X
        qv = np.array([np.prod(X ** np.array(q, float), axis=1) for q in T.qs])
        off = 0.0
        for a in range(4):
            c = np.abs(Phi[np.ix_(X[:, a] > 1e-12, T.M[:, a] == 0)]); off = max(off, c.max())
        eq = max(np.abs(Phi[np.ix_(gx, gm)] - Phi).max() for gx, gm in zip(self.gx, T.gm))
        return dict(nodal=float(np.abs(Phi @ self.MX.T - np.eye(self.n)).max()), C8=float(np.abs(Phi @ T.C8.T).max()) if len(T.C8) else 0.0, spurious=self.spurious(Phi), C3=float(np.abs(Phi @ T.Mom0.T - (qv * self.W).T).max()),
                    Pp=float(np.abs((self.MX @ T.P.T).T @ Phi - T.P).max()), offface=float(off), equiv=float(eq), rule=float(np.abs(self.moments()).max()))

    def spurious(self, Phi):
        """Second smallest eigenvalue of the (quadrature) element stiffness relative to the largest: C7 needs > 0."""
        w = np.linalg.eigvalsh(Phi @ self.T.SK @ Phi.T); return float(-w[1] / w[-1])

    def moments(self):
        m2 = monomials(2 * self.T.p - 2, 4)
        return np.array([self.W @ np.prod(self.X ** np.array(m, float), axis=1) - float(simplex_integral(m, 3)) for m in m2])

    def perturbations(self):
        """Basis of all equivariant perturbations: Phi = Phi0 + (sum_j z_j Yz_j) Rr, Yz Frobenius-orthonormal.
        Equivariant maps are found as the range of the Reynolds projector on small representation matrices."""
        T, B, F0, n = self.T, self.B, self.T.F0, self.n
        L = np.linalg.cholesky(self.HB)
        K = null(np.linalg.solve(L, self.AB.T).T); Kb = np.zeros((len(K), len(T.mons))); Kb[:, B] = np.linalg.solve(L.T, K.T).T
        Kd = np.zeros_like(Kb); Kd[:, B] = Kb[:, B] @ self.HB      # dual: Kd Kb^T = 1
        Q = self.Q
        # rows: (g f)[gm] = f; node vector (g v)[gx] = v
        rq = [Q.T @ Q[self.inv(gx)] for gx in self.gx]
        rk = [Kd @ Kb[:, self.inv(gm)].T for gm in T.gm]
        blocks = [np.einsum("ia,saj->sij", Q, equi(rq, rk), optimize=True)] if len(Kb) and Q.shape[1] else []
        self.nb = [len(blocks[0])] if blocks else []
        fun = [Kb]
        if len(self.KF):
            KF = self.KF; QF = self.QF; nk, nf = len(Kb), len(KF)
            c = self.minen(self.HB, T.H[np.ix_(B, F0)] @ KF.T, self.AB, -np.vstack([self.MX[np.ix_(self.X.min(1) > 1e-12, F0)], T.Mom[:, F0]]) @ KF.T)
            g0 = np.zeros((nf, len(T.mons))); g0[:, F0] = KF; g0[:, B] = c.T
            Li = np.linalg.inv(np.linalg.cholesky(g0 @ T.H @ g0.T)); g0 = Li @ g0; KF = g0[:, F0]; KFi = np.linalg.pinv(KF)
            S3 = [i for i, g in enumerate(G) if g[3] == 3]
            q = np.zeros((n, QF.shape[1])); q[self.fon] = QF
            rq = [q.T @ q[self.inv(self.gx[i])] for i in S3]; rk = [(g0[:, self.inv(T.gm[i])][:, F0] @ KFi).T for i in S3]
            M = equi(rq, rk)
            cos = [i for i, g in enumerate(G) if [v for v in g if v != 3] == [0, 1, 2]]
            Y = np.zeros((len(M), n, nk + 4 * nf)); qM = np.einsum("ia,saj->sij", q, M)
            for l, i in enumerate(cos):
                Y[:, self.gx[i], nk + l * nf:nk + (l + 1) * nf] = qM / 2
                gl = np.zeros_like(g0); gl[:, T.gm[i]] = g0; fun.append(gl)
            blocks = [np.concatenate([b, np.zeros((len(b), n, 4 * nf))], axis=2) for b in blocks] + [Y]; self.nb.append(len(Y))
        Rr = self.Rr = np.vstack(fun)
        self.Yz = np.concatenate(blocks) if blocks else np.zeros((0, n, len(Rr)))
        F = np.vstack([self.Phi0, Rr]); A = F @ T.SK @ F.T
        self.S0, self.S1, self.S2 = A[:n, :n], A[n:, :n], A[n:, n:]
        return len(self.Yz)

    def phi(self, z):
        return self.Phi0 + np.tensordot(z, self.Yz, 1) @ self.Rr if len(z) else self.Phi0

    def fit(self, Phi):
        """z of the valid space closest to Phi (energy projection)."""
        H = self.T.H; Y = np.linalg.lstsq(self.Rr @ H @ self.Rr.T, self.Rr @ (H @ (Phi - self.Phi0).T), rcond=1e-12)[0].T
        return np.tensordot(self.Yz, Y, 2)

    def transport(self, Phi):
        """A valid basis on these nodes close to Phi (equivariant because Phi is): no perturbation basis needed."""
        T, B, F0, X = self.T, self.B, self.T.F0, self.X; iint = np.where(X.min(1) > 1e-12)[0]; out = self.Phi0.copy(); fon = self.fon
        if len(self.KF):
            d = Phi[np.ix_(fon, F0)] - self.Phi0[np.ix_(fon, F0)]; tF = self.Phi0[np.ix_(fon, F0)] + self.QF @ (self.QF.T @ d @ self.KF.T) @ self.KF
            for g, gm, gx in zip(G, T.gm, self.gx):
                if [v for v in g if v != 3] == [0, 1, 2]: out[np.ix_(gx[fon], gm[F0])] = tF
        Q, rest = self.Q, self.rest; cr = Q.T @ out[:, rest]; n = self.n
        qv = np.array([np.prod(X ** np.array(q, float), axis=1) for q in T.qs])
        rhs = np.vstack([Q[iint] - self.MX[np.ix_(iint, rest)] @ cr.T, np.vstack([qv * self.W, np.zeros((len(T.C8), n))]) @ Q - T.Mom[:, rest] @ cr.T])
        tgt = (Q.T @ Phi[:, B]).T; new = Q.T @ self.Phi0[:, B]
        c = self.minen(self.HB, -self.HB @ tgt, self.AB, rhs); out[:, B] += Q @ (c.T - new)
        return out

    @staticmethod
    def inv(p):
        r = np.empty_like(p); r[p] = np.arange(len(p)); return r

    def mesh(self):
        X, W = self.X, self.W; n = self.n
        keys, D, sh_ = {}, [], []
        for t in kuhn_mesh(1):
            Px = X @ t; can = np.mod(np.round(Px, 10), 1.0); sh_.append(np.round(Px - can).astype(int))
            D.append([keys.setdefault(tuple(np.round(c * 1e7).astype(np.int64)), len(keys)) for c in can])
        D = np.array(D); nc = self.nc = len(keys); M = np.zeros(nc)
        for d in D: np.add.at(M, d, W / 6)
        self.d, self.sh, self.s = D, np.array(sh_), (1 / np.sqrt(M))[D]   # (6, n), (6, n, 3), (6, n)
        self.ix = (D[:, :, None] * nc + D[:, None, :]).ravel()
        # theta in {0, pi}^3 up to axis permutations (a symmetry of the Kuhn mesh and of the element)
        self.C8 = [self.gather(np.pi * np.array(t)).real for t in (((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)) if not self.T.rule else np.ndindex(2, 2, 2))]

    def gather(self, th):
        return np.exp(1j * (self.sh @ np.asarray(th, float))) * self.s

    def Sl(self, z):
        Y = np.tensordot(z, self.Yz, 1); a = Y @ self.S1
        return self.S0 + a + a.T + Y @ self.S2 @ Y.T, Y

    def ops(self, Ke, C):
        V = (C.conj()[:, :, None] * Ke[None] * C[:, None, :]).ravel(); m = self.nc ** 2
        A = np.bincount(self.ix, V.real, m)
        if np.iscomplexobj(V): A = A + 1j * np.bincount(self.ix, V.imag, m)
        return A.reshape(self.nc, self.nc)

    def evaluate(self, z, ks, dirs=DIRS):
        Ke, _ = self.Sl(z)
        lm_ = max(np.linalg.eigvalsh(self.ops(Ke, C))[-1] for C in self.C8)
        e = {k: max(abs(eigh(self.ops(Ke, self.gather(k * d)), eigvals_only=True, subset_by_index=[0, 0])[0] / k ** 2 - 1) for d in dirs) for k in ks}
        return lm_, e

    def objective(self, z, Ck, ks, q=30, reg=0.0, Ke=None):
        """log sqrt(lmax_q) + (2/p) log C_r; Ck: gather operators per (k, dir)."""
        p = self.T.p
        if Ke is None: Ke, Y = self.Sl(z)
        GS = np.zeros_like(Ke); lam, vec = [], []
        for C in self.C8:
            w, v = eigh(self.ops(Ke, C), subset_by_index=[max(0, self.nc - 40), self.nc - 1], check_finite=False); lam.append(w); vec.append(v)
        lam = np.array(lam); top = lam.max(); r = np.clip(lam / top, 0, None)
        sq = (r ** q).sum(); f = 0.5 * (np.log(top) + np.log(sq) / q)
        wt = 0.5 * r ** (q - 1) / (sq * top)
        for i, C in enumerate(self.C8):
            m = wt[i] > 1e-9 * wt.max()
            if not m.any(): continue
            for c, d in zip(C, self.d):
                u = c[:, None] * vec[i][d][:, m]; GS += (u * wt[i][m]) @ u.T
        es, us = [], []
        for (k, C) in Ck:
            w, v = lowest(self.ops(Ke, C), k * k, self.warm.get(len(es))); self.warm[len(es)] = v[:, 0]; es.append((w[0] / k ** 2 - 1) / k ** (2 * p)); us.append(v[:, 0])
        es = np.array(es); t = 8; mx = np.abs(es).max(); rr = np.abs(es) / mx; sr = (rr ** t).sum()
        f += (2 / p) * (np.log(mx) + np.log(sr) / t)
        we = (2 / p) * rr ** (t - 1) * np.sign(es) / (sr * mx)
        for (k, C), a, v in zip(Ck, we, us):
            U = C * v[self.d]
            GS += (a / k ** (2 * p + 2)) * (U.real.T @ U.real + U.imag.T @ U.imag)
        if z is None: return f
        gz = np.tensordot(self.Yz, 2 * GS @ (self.S1.T + Y @ self.S2), 2)
        return f + reg * (z @ z), gz + 2 * reg * z

    def optimize(self, ks=(2.0, 3.0), z0=None, iters=300, qs=(12, 40, 150), verbose=False):
        Ck = [(k, self.gather(k * d)) for k in ks for d in DIRS]
        z = np.zeros(len(self.Yz)) if z0 is None else z0
        if not len(z): return z
        for q in qs:
            r = minimize(self.objective, z, args=(Ck, ks, q), jac=True, method="L-BFGS-B", options=dict(maxiter=iters, maxcor=30, maxfun=2 * iters))
            z = r.x
            if verbose: print(f"   q={q} f={r.fun:.4f} it {r.nit} {r.message}", flush=True)
        return z


def scores(el, z, ks):
    """Guarded constant C and per-tet cost factor 6 n^2 sqrt(lmax) C^(2/p) (stored element matrices) at each kh."""
    p = el.T.p; lm_, e = el.evaluate(z, ks, DCHK)
    return dict(lmax=float(lm_), nc=el.nc, C={k: float(e[k] / k ** (2 * p)) for k in ks},
                s_n2={k: float(6 * el.n ** 2 * lm_ ** .5 * (e[k] / k ** (2 * p)) ** (2 / p)) for k in ks})


def fmt(r):
    return f"lmax {r['lmax']:.0f} nc {r['nc']} C " + " ".join(f"{v:.2e}" for v in r["C"].values()) + " cost " + " ".join(f"{v:.3g}" for v in r["s_n2"].values())


def load(path, n, pat=None):
    for l in open(path):
        r = json.loads(l)
        if r["n"] == n and (pat is None or pat == " ".join(r["pattern"][1:])):
            yield from ((r, i, s) for i, s in enumerate(r["sols"]))


def one(a):
    p, kmax, ks, sol, iters, verbose = a
    t = time.time()
    try:
        T = Mono(p, kmax); el = Element(T, sol); npar = el.perturbations(); el.mesh()
        r0 = scores(el, np.zeros(npar), ks)
        z = el.optimize(ks, iters=iters, verbose=verbose) if iters else np.zeros(npar)
        r1 = scores(el, z, ks); Phi = el.phi(z); ch = el.check(Phi)
        return dict(n=el.n, p=p, kmax=kmax, npar=el.nb, start=r0, opt=r1, check=ch, orbits=sol, sF=el.sF, sC=el.sC, seconds=time.time() - t), Phi, el
    except (AssertionError, np.linalg.LinAlgError) as ex:
        return dict(error=str(ex)), None, None


def _w(a):
    return one(a)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rules"); ap.add_argument("--n", type=int); ap.add_argument("--pattern"); ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--kmax", type=int, default=6); ap.add_argument("--ks", default="2,3"); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sol", type=int, default=None); ap.add_argument("--top", type=int, default=99); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out")
    a = ap.parse_args(); ks = tuple(float(k) for k in a.ks.split(","))
    L = [s["orbits"] for r, i, s in load(a.rules, a.n, a.pattern) if (a.sol is None or i == a.sol) and i < a.top]
    from multiprocessing import Pool
    if len(L) == 1:
        res = [one((a.p, a.kmax, ks, L[0], a.iters, True))[0]]
    else:
        Mono(a.p, a.kmax)
        with Pool(a.workers) as pool: res = pool.map(_w, [(a.p, a.kmax, ks, s, a.iters, False) for s in L], chunksize=1)
    for i, r in enumerate(res):
        if "error" in r: print(i, r["error"]); continue
        print(i, r["n"], "npar", r["npar"], "| start", fmt(r["start"]), "| opt", fmt(r["opt"]), "| max err %.1e" % max(r["check"].values()), f"{r['seconds']:.0f}s", flush=True)
    if a.out: json.dump([r for r in res if "error" not in r], open(a.out, "w"))


if __name__ == "__main__":
    main()
