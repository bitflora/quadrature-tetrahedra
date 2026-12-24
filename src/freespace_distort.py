"""Optimization of freespace elements on randomly distorted meshes (F35).

Objective: mean over distorted periodic blocks of 1/2 log|lambda|_q, plus (2/p) times the mean over distortion levels and kh of
log rms |lambda_0(k)/k^2 - 1| / k^(2p) (rms over the blocks of that level and directions),
blocks being m^3 Kuhn cells whose vertices are moved at random by up to `jitter` h per axis. The rms is unsigned, so error
cancelling between directions or cells of a regular lattice earns nothing. Value, gradient and exact Hessian in the space parameters;
nodes by the envelope-theorem BFGS of freespace_grad.py. Interior nodes are condensed per element, so one wave vector costs one
Cholesky factor of the skeleton.
usage: freespace_distort.py FILE.jsonl [...] --p 4 --kmax 7 --seconds 100 --blocks 0.1:1033,0.15:1021,0.2:1103 --out OUT.jsonl
       freespace_distort.py FILE.jsonl ... --p 4 --eval --blocks 0.15:5001,...     (score only; the space of the file)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.linalg import eigh, cho_solve, cholesky, solve_triangular
from fem_test import kuhn_mesh
import freespace_grad as fg, freespace_joint as fj
from freespace_newton import newton
from freespace_opt import Element, Mono
from freespace_search import quality

COMP = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def waves(p, m=2, n1=8, n2=4, seed=3):
    """Wave vectors: n1 directions spread over the half sphere at a kh every direction allows, n2 near the four cube diagonals at kh 2."""
    k1 = 1.3 if p == 4 else 1.4; rng = np.random.default_rng(seed); X = rng.normal(size=(4000, 3)); X /= np.linalg.norm(X, axis=1)[:, None]
    X = X[np.abs(X).max(1) * k1 < .92 * np.pi / m]; D = [X[0]]
    while len(D) < n1: D.append(X[np.argmin(np.max(np.abs(X @ np.array(D).T), 1))])
    E = []
    while len(E) < n2:
        v = np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)][len(E) % 4]) + rng.uniform(-.45, .45, 3); v /= np.linalg.norm(v)
        if np.abs(v).max() * 2 < .92 * np.pi / m: E.append(v)
    return [(k1, np.array(D))] + ([(2.0, np.array(E))] if n2 else [])


class Block:
    """Geometry and numbering of one distorted block for the node set of el."""
    def __init__(self, el, jitter, seed, m=2):
        K = np.array(kuhn_mesh(m)) * m; i = np.round(K).astype(int); D = np.random.default_rng(seed).uniform(-jitter, jitter, (m, m, m, 3))
        T = K + D[i[..., 0] % m, i[..., 1] % m, i[..., 2] % m]; B = np.swapaxes(T[:, 1:] - T[:, :1], 1, 2); dt = np.abs(np.linalg.det(B)); Bi = np.linalg.inv(B)
        Gm = dt[:, None, None] * Bi @ np.swapaxes(Bi, 1, 2); self.g = np.array([Gm[:, a, b] for a, b in COMP]).T   # element, component
        P = np.round(np.einsum("ij,ejk->eik", el.X, T), 9); s = np.floor(P / m + 1e-10).astype(int); can = P - m * s; n = el.n; ne = len(T)
        self.ii = np.where(el.X.min(1) > 1e-12)[0]; self.ss = np.where(el.X.min(1) <= 1e-12)[0]; want = el.nc * m ** 3
        for off in (0.0, .137, .311, .479, .713):
            keys = {}; d = np.array([[keys.setdefault(tuple(c), len(keys)) for c in np.round(q * 1e6 + off).astype(np.int64)] for q in can])
            if len(keys) == want: break
        else: raise ValueError("node matching failed")
        self.nc = want; self.ne = ne; self.d = d; sh = s * m; sh[:, self.ii] = 0; self.sh = sh       # interior phases are a gauge
        M = np.zeros(want); np.add.at(M, d, dt[:, None] / 6 * el.W); self.s = (1 / np.sqrt(M))[d]
        g = np.unique(d[:, self.ss]); num = np.zeros(want, int); num[g] = np.arange(len(g)); self.sk = g; self.nk = len(g); self.ds = num[d[:, self.ss]]; self.di = d[:, self.ii]
        r = len(self.ss); self.ix = (self.ds[:, :, None] * self.nk + self.ds[:, None, :]).ravel()
        self.row, self.col = np.repeat(d, n, 1).ravel(), np.tile(d, (1, n)).ravel()
        self.scat = sp.csr_matrix((np.ones(ne * n), (d.ravel(), np.arange(ne * n))), shape=(want, ne * n))

    def stiff(self, Kc):
        """Mass-scaled element matrices without phases."""
        return np.tensordot(self.g, Kc, 1) * self.s[:, :, None] * self.s[:, None, :]


class Factor:
    """Cholesky factor of A(theta) - sigma with element interiors condensed."""
    def __init__(self, b, A, sig):
        i, s = b.ii, b.ss; self.b, self.sig = b, sig; Aii = A[:, i[:, None], i] - sig * np.eye(len(i)); self.Ais = A[:, i[:, None], s]
        self.Vi = np.linalg.inv(Aii) if len(i) else Aii; self.T = self.Vi @ self.Ais; self.S = A[:, s[:, None], s] - np.swapaxes(self.Ais, 1, 2) @ self.T

    def at(self, th):
        b = self.b; ph = np.exp(1j * (b.sh[:, b.ss] @ th)); V = (ph.conj()[:, :, None] * self.S * ph[:, None, :]).ravel(); m = b.nk ** 2
        A = (np.bincount(b.ix, V.real, m) + 1j * np.bincount(b.ix, V.imag, m)).reshape(b.nk, b.nk); A[np.arange(b.nk), np.arange(b.nk)] -= self.sig
        return ph, cholesky(A, lower=True, check_finite=False, overwrite_a=True)

    def solve(self, f, Y):
        b = self.b; ph, L = f; one = Y.ndim == 1; Y = Y[:, None] if one else Y; yi = Y[b.di]; X = np.empty_like(Y)
        r = Y[b.sk].copy(); np.subtract.at(r, b.ds, ph.conj()[:, :, None] * (np.swapaxes(self.T, 1, 2) @ yi)); xs = cho_solve((L, True), r, check_finite=False, overwrite_b=True)
        X[b.sk] = xs; X[b.di] = self.Vi @ yi - self.T @ (ph[:, :, None] * xs[b.ds]); return X[:, 0] if one else X


def apply(b, A, C, v):
    """A v for phase-free element matrices A and phases C."""
    y = np.einsum("eij,ej->ei", A, C * v[b.d]) * C.conj(); return np.bincount(b.d.ravel(), y.real.ravel(), b.nc) + 1j * np.bincount(b.d.ravel(), y.imag.ravel(), b.nc)


def dA(el, b, Me, MeT, C, V):
    """(dA/dz_s) V, array (nc, ns, m); C = phases times mass scaling, Me[e] = sum_c g_ec (S1_c^T + Y S2_c)."""
    ns, n, nr = el.Yz.shape; m = V.shape[1]; U = C[:, :, None] * V[b.d]; cx = np.iscomplexobj(U); R = np.concatenate([U.real, U.imag], 2) if cx else U; c = R.shape[2]; ne = b.ne
    a = el.Yz.reshape(ns * n, nr) @ (MeT @ R).transpose(1, 0, 2).reshape(nr, -1)
    w = (el.YzT @ R.transpose(1, 0, 2).reshape(n, -1)).reshape(ns, nr, ne, c).transpose(2, 1, 0, 3).reshape(ne, nr, ns * c)
    W = a.reshape(ns, n, ne, c).transpose(2, 1, 0, 3) + (Me @ w).reshape(ne, n, ns, c)
    if cx: W = W[..., :m] + 1j * W[..., m:]
    return (b.scat @ (W * C.conj()[:, :, None, None]).reshape(ne * n, ns * m)).reshape(b.nc, ns, m)


class Dist:
    """Objective for one element (fixed nodes). blocks: list of (jitter, seed)."""
    def __init__(self, el, blocks, wv, threads=4, m=2, split=1):
        self.el, self.p = el, el.T.p; self.B = [Block(el, j, s, m) for j, s in blocks]; self.nt = threads; self.jit = [j for j, s in blocks]; seen = set(); self.lb = [not (split > 1 and j in seen or seen.add(j)) for j, s in blocks]   # split: directions dealt out over the blocks, lambda_max on the first block of each jitter
        self.wv = [[(k, D[i % split::split]) for k, D in wv] for i in range(len(blocks))]; self.warm = {}; self.info = []
        S = el.T.S; self.Sc = [S[a, a] if a == b else S[a, b] + S[b, a] for a, b in COMP]

    def tables(self):
        el = self.el; n = el.n; F = np.vstack([el.Phi0, el.Rr]); self.S0, self.S1, self.S2 = [], [], []
        for S in self.Sc:
            A = F @ S @ F.T; self.S0.append(A[:n, :n]); self.S1.append(A[n:, :n]); self.S2.append(A[n:, n:])
        el.YzT = el.Yz.transpose(0, 2, 1).reshape(-1, n)

    def kc(self, z=None, Phi=None):
        if Phi is not None: return np.array([Phi @ S @ Phi.T for S in self.Sc])
        Y = self.Y = np.tensordot(z, self.el.Yz, 1); out = []; self.M = []
        for a, b, c in zip(self.S0, self.S1, self.S2): t = Y @ b; YS = Y @ c; out.append(a + t + t.T + YS @ Y.T); self.M.append(b.T + YS)
        self.M = np.array(self.M); return np.array(out)

    def value(self, Phi): return self.fgh(None, Phi=Phi)[0]

    def fgh(self, z, Phi=None, hess=False, q=60):
        el, p = self.el, self.p; Kc = self.kc(z, Phi); nb = len(self.B); grad = Phi is None; n = el.n; jobs = []; A = [b.stiff(Kc) for b in self.B]
        for ib, b in enumerate(self.B):
            for ik, (k, D) in enumerate(self.wv[ib]): jobs += [(ib, ik, k, D[j], j) for j in range(len(D))]
        with ThreadPoolExecutor(self.nt) as ex:
            fac = dict(zip([(ib, ik) for ib in range(nb) for ik in range(len(self.wv[ib]))], ex.map(lambda t: Factor(self.B[t[0]], A[t[0]], self.wv[t[0]][t[1]][0] ** 2 - .05), [(ib, ik) for ib in range(nb) for ik in range(len(self.wv[ib]))])))

            def low(t):
                ib, ik, k, dv, j = t; b = self.B[ib]; F = fac[ib, ik]; f = F.at(k * dv); C = np.exp(1j * (b.sh @ (k * dv))); v = self.warm.get((ib, ik, j))
                if v is None: v = np.ones(b.nc, complex) / b.nc ** .5
                for _ in range(60):
                    y = F.solve(f, v); y /= np.linalg.norm(y); r = np.linalg.norm(y - v * (v.conj() @ y)); v = y
                    if r < 3e-9: break
                else: raise np.linalg.LinAlgError("inverse iteration")
                self.warm[ib, ik, j] = v; lam = float(np.real(v.conj() @ apply(b, A[ib], C, v))); return lam, v, C * b.s, (f if hess else None)

            def high(ib):
                b = self.B[ib]; G = sp.csr_matrix((A[ib].ravel(), (b.row, b.col)), shape=(b.nc, b.nc))
                if hess: return np.linalg.eigh(G.toarray())
                w, v = spla.eigsh(G, k=16, which="LA", tol=1e-7, v0=self.warm.get(("h", ib))); self.warm["h", ib] = v.sum(1); return w, v
            nl = sum(self.lb); H_ = [ex.submit(high, i) if self.lb[i] else None for i in range(nb)]; L_ = [ex.submit(low, t) for t in jobs]; hi = [h and h.result() for h in H_]; lo = [l.result() for l in L_]
            f = 0.0; ns = len(z) if grad else 0; H = np.zeros((ns, ns)); gz = np.zeros(ns); self.info = []; GSt = np.zeros((6, n, n))
            if grad:
                Me = [np.tensordot(b.g, self.M, 1) for b in self.B]; MeT = [np.ascontiguousarray(np.swapaxes(x, 1, 2)) for x in Me]
                pull = lambda GS: 2 * np.einsum("snr,nr->s", el.Yz, sum(GS[c] @ self.M[c] for c in range(6)), optimize=True)
            second = []
            for ib, b in enumerate(self.B):
                top = np.nan
                if self.lb[ib]: w, v = hi[ib]; top = w[-1]; r = np.clip(w / top, 0, None); S = (r ** q).sum(); f += .5 * (np.log(top) + np.log(S) / q) / nl; g1 = .5 * r ** (q - 1) / (S * top); GS = np.zeros((6, n, n))
                if grad and self.lb[ib]:
                    I = np.where(g1 > 1e-7 * g1[-1])[0]; u = b.s[:, :, None] * v[b.d][:, :, I]; GS += np.einsum("ec,enm->cnm", b.g, (u * g1[I]) @ np.swapaxes(u, 1, 2), optimize=True); gl = pull(GS); gz += gl / nl; GSt += GS / nl
                    if hess: H -= 2 * q * np.outer(gl, gl) / nl; second.append(("h", ib, np.where(g1 > 1e-5 * g1[-1])[0], g1, S, top))
                self.info.append((self.jit[ib], top))
            groups = {}
            for i, t in enumerate(jobs): groups.setdefault((self.jit[t[0]], t[2]), []).append(i)
            for (jt, k), J in groups.items():
                a = np.array([(lo[i][0] / k ** 2 - 1) / k ** (2 * p) for i in J]); ss = (a ** 2).sum(); c = (2 / p) / len(groups); f += c * .5 * np.log(ss / len(a)); self.info.append((jt, k, a))
                if grad:
                    sc = 1 / k ** (2 * p + 2); Ja = np.zeros((len(J), ns))
                    for r_, i in enumerate(J):
                        b = self.B[jobs[i][0]]; U = lo[i][2] * lo[i][1][b.d]; E = np.einsum("ec,en,em->cnm", b.g, U.real, U.real, optimize=True) + np.einsum("ec,en,em->cnm", b.g, U.imag, U.imag, optimize=True)
                        ga = c * a[r_] / ss; GSt += ga * sc * E; Ja[r_] = sc * pull(E)
                        if hess and abs(a[r_]) > .03 * np.abs(a).max(): second.append(("l", jobs[i][0], jobs[i][1], i, ga * sc))
                    u = a @ Ja; gz += c * u / ss
                    if hess: H += c * (Ja.T @ Ja / ss - 2 * np.outer(u, u) / ss ** 2)
            if not grad or not hess: return (f, gz) if grad else (f, None)

            def sec(t):
                b = self.B[t[1]]
                if t[0] == "h":
                    _, ib, I, g1, S, top = t; w, v = hi[ib]; X = np.concatenate([np.tensordot(v.T, dA(el, b, Me[ib], MeT[ib], b.s, v[:, I[j:j + 4]]), 1) for j in range(0, len(I), 4)], 2); h = 0; inI = np.isin(np.arange(len(w)), I); r = np.clip(w / top, 0, None)
                    for a, i in enumerate(I):
                        dl = w[i] - w; near = np.abs(dl) < 1e-6 * top; c = np.where(near, .5 * (q - 1) * r[i] ** (q - 2) / (S * top ** 2), (g1[i] - g1) / np.where(near, 1, dl)); c = np.where(inI, c, 2 * c); x = X[:, :, a]; h = h + (x * c[:, None]).T @ x
                    return h / nl
                _, ib, ik, i, wt = t; lam, v, C, fc = lo[i]; B = dA(el, b, Me[ib], MeT[ib], C, v[:, None])[:, :, 0]; B -= np.outer(v, v.conj() @ B); F = fac[ib, ik]; X = F.solve(fc, B); X -= np.outer(v, v.conj() @ X)
                Q = (B.conj().T @ X).real + (lam - F.sig) * (X.conj().T @ X).real; return -2 * wt * Q
            for h in ex.map(sec, second): H += h
        for c in range(6): H += 2 * np.matmul(GSt[c], el.Yz).reshape(ns, -1) @ np.matmul(el.Yz, self.S2[c]).reshape(ns, -1).T
        return f, gz, .5 * (H + H.T)

    def summary(self):
        """Per distortion level: mean lambda_max over blocks and the cost score 6 n^2 sqrt(lmax) C_rms^(2/p) at each kh (rms over blocks and directions)."""
        out = []
        for jt in dict.fromkeys(self.jit):
            t = float(np.nanmean([x[1] for x in self.info if len(x) == 2 and x[0] == jt])); C = {f"{x[1]:g}": float(np.sqrt((x[2] ** 2).mean())) for x in self.info if len(x) == 3 and x[0] == jt}
            out.append(dict(jitter=jt, lmax=t, C=C, score={k: 6 * self.el.n ** 2 * t ** .5 * c ** (2 / self.p) for k, c in C.items()}))
        return out


CFG = dict(blocks=[(.1, 1033), (.15, 1021), (.2, 1103)], threads=4, n1=8, n2=4, split=1)


def make(el): return Dist(el, CFG["blocks"], waves(el.T.p, n1=CFG["n1"], n2=CFG["n2"]), CFG["threads"], split=CFG["split"])


class DState(fj.State):
    """freespace_joint.State with the distorted-mesh objective."""
    def __init__(self, T, pat, t, ks, Phi=None, iters=15, floor=(5e-3, 5e-3)):
        self.t, self.pat, self.ks = t, pat, ks; mw, mb, md, orb = quality(pat, t); assert mw > floor[0] and mb > floor[1] and md > .01
        self.orbits = orb; el = self.el = Element(T, orb); npar = el.perturbations(); el.mesh(); self.z = el.fit(Phi) if Phi is not None and npar else np.zeros(npar)
        self.D = make(el); self.D.tables(); self.delta = None; self.refine(iters)

    def refine(self, iters, q=60):
        self.z, self.f, self.gz, d = newton(self.el, self.z, None, None, max(2, iters // 8), q, delta=self.delta, fgh=lambda el, z, Ck, ks, q, hess=True: self.D.fgh(z, hess=hess, q=q)); self.delta = max(d, 1e-3); self.Phi = self.el.phi(self.z)


def frozen(T, S, t, q=60):
    el = Element(T, quality(S.pat, t)[3], check=False); el.mesh(); D = make(el); D.warm = {k: v for k, v in S.D.warm.items() if k[0] != "h"}; return D.value(el.transport(S.Phi))


def work(a):
    cfg, args = a; CFG.update(cfg); fg.State, fg.frozen = DState, frozen; t = time.time()
    if cfg.get("space"):    # fixed nodes
        q, kmax, ks = args[:3]; T = Mono(q["p"], kmax, args[5]); S = DState(T, tuple(q["pattern"]), fj.to_par(q["orbits"]), ks, fg.lift(q, T), 0); f0 = S.D.value(np.array(S.el.phi(S.el.fit(fg.lift(q, T))))); S.refine(8 * cfg["space"]); r = fg.pack(T, S, ks, 0, float(np.linalg.norm(S.gz))); r.update(f0=f0, rule=args[5])
    else:
        if cfg.get("ckpt"):     # last accepted step, overwritten in place: a killed run keeps its progress
            def save(T, S, ev, g):
                q = dict(fg.pack(T, S, args[2], ev, g), rule=args[5], blocks=cfg["blocks"], src=args[0].get("src")); path = cfg["ckpt"]
                with open(path + ".tmp", "w") as o: o.write(json.dumps(q) + "\n")
                os.replace(path + ".tmp", path)
            fg.ON_STEP = save
        r = fg.work(args)
    if r: r["blocks"] = cfg["blocks"]; r["seconds"] = time.time() - t; r["src"] = args[0].get("src")
    return r


def score(r, blocks, threads=4, n1=8, n2=4, rule=None):
    """Distorted scores of a stored element on given blocks."""
    T = Mono(r["p"], r["kmax"], rule or r.get("rule")); el = Element(T, r["orbits"], check=False); el.mesh(); Phi = el.transport(np.array(r["Phi"])); assert np.abs(Phi - np.array(r["Phi"])).max() < 1e-6 * np.abs(Phi).max(), "stored space not reproduced"
    D = Dist(el, blocks, waves(r["p"], n1=n1, n2=n2), threads); f = D.value(Phi); return f, D


def line(D):
    s = D.summary(); ks = list(s[0]["score"]); g = {k: float(np.exp(np.mean([np.log(x["score"][k]) for x in s]))) for k in ks}
    return " | ".join(f"jitter {x['jitter']:g} lmax {x['lmax']:.0f} score " + " ".join(f"{v:.1f}" for v in x["score"].values()) for x in s) + " | mean " + " ".join(f"kh {k}: {v:.1f}" for k, v in g.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--p", type=int, required=True); ap.add_argument("--kmax", type=int, default=7); ap.add_argument("--seconds", type=float, default=100)
    ap.add_argument("--blocks", default="0.1:1033,0.15:1021,0.2:1103"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--inner", type=int, default=24); ap.add_argument("--jitter", type=float, default=.3); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--rule"); ap.add_argument("--out"); ap.add_argument("--space", type=int, default=0, help="optimize only the space, this many Newton steps"); ap.add_argument("--split", type=int, default=1); ap.add_argument("--eval", action="store_true"); ap.add_argument("-v", action="store_true"); a = ap.parse_args()
    bl = [(float(x.split(":")[0]), int(x.split(":")[1])) for x in a.blocks.split(",")]; R = []
    for f in a.files:
        for l in open(f): r = json.loads(l); r["src"] = os.path.basename(f); R.append(r)
    R = [r for r in R if r["p"] == a.p]
    if a.eval:
        for r in R: f, D = score(r, bl, a.threads); print(f"{r['src']:28s} n {r['n']} f {f:.4f} {line(D)}", flush=True)
    else:
        L = [(dict(blocks=bl, threads=a.threads, space=a.space, split=a.split, ckpt=f"{a.out}.{r['src']}.{j}.ckpt" if a.out else None), (r, max(a.kmax, r["kmax"]), (2.0,) if a.p == 5 else (1.5, 2.25), a.seconds, a.v, a.rule or r.get("rule"), a.inner, a.jitter * (j > 0), j)) for r in R for j in range(a.repeat)]
        with get_context("spawn").Pool(min(a.workers, len(L)), maxtasksperchild=1) as P:
            for q in P.imap_unordered(work, L, chunksize=1):
                if q:
                    print(f"{q['src']} {q['f0']:.4f} -> {q['f']:.4f} steps {q['evals']} |g| {q['sigma']:.2e} {q['seconds']:.0f}s | regular-lattice {fj.show(q)}", flush=True)
                    if a.out:
                        with open(a.out, "a") as o: o.write(json.dumps(q) + "\n")
