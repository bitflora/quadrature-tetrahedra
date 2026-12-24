"""Time-domain tests on distorted meshes in which direction-dependent errors cannot cancel (F35). A Dirichlet cube eigenvalue
averages the signed dispersion error of (+-a, +-b, +-c); an L2 error of a travelling field does not.
 plane  e^{ik.x} cos(|k| t) on randomly distorted periodic blocks of m^3 Kuhn cells, one wave vector at a time (no boundary):
        a field error that is constant in time (rate p + 1) and a dispersion drift that grows with distance (rate 2p)
 pulse  smooth pulse in the unit cube with Dirichlet walls, reflected twice; exact solution is a finite sine sum (|(a, b, c)| <= 4.5,
        so kh <= 2.8 at N = 5 and 1.8 at N = 8)
Time is exact (closed form, or a Chebyshev expansion of cos(t sqrt(A))), so the error is the element's alone. Error = relative
mass-weighted L2 norm over the nodes, rms over time. cost = (elements) n^2 sqrt(lambda_max), as in cost_compare.py.
usage: freespace_wave.py plane FILE.jsonl --name NAME [--kh 1.2,1.6,2,2.4] [--jitter 0.1,0.2] [--seeds 3] --out OUT.jsonl
       freespace_wave.py pulse FILE.jsonl --name NAME --N 5,6 --meshes jitter0.1,bcc0.1 [--seed 1] --out OUT.jsonl"""
import argparse, json
import numpy as np
import scipy.sparse as sp
from scipy.special import jv
from scipy.sparse.linalg import eigsh, LinearOperator
from freespace_irregular import tets
from freespace_mesh import pick, stiffness

COMP = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


class Op:
    """Mass-scaled matrix-free stiffness. T: tetrahedra (ne, 4, 3); period m or None; free: mask of kept nodes via Dirichlet."""
    def __init__(self, el, Sl, T, m=None, k=None):
        B = np.swapaxes(T[:, 1:] - T[:, :1], 1, 2); dt = np.abs(np.linalg.det(B)); Bi = np.linalg.inv(B); G = dt[:, None, None] * Bi @ np.swapaxes(Bi, 1, 2)
        self.g = [G[:, a, b][:, None] for a, b in COMP]; self.S = [Sl[a, b] if a == b else Sl[a, b] + Sl[b, a] for a, b in COMP]
        P = np.einsum("ij,ejk->eik", el.X, T); s = np.floor(np.round(P, 9) / m + 1e-10) * m if m else 0 * P; C = (P - s).reshape(-1, 3); cnt = []
        for off in (0.0, .137, .311, .479, .713):      # a coordinate on a rounding tie would split a node
            _, ix, d = np.unique(np.round(C * 1e6 + off).astype(np.int64), axis=0, return_index=True, return_inverse=True); cnt.append((len(ix), off, ix, d.ravel()))
        nn, _, ix, d = min(cnt, key=lambda c: c[0]); assert sum(c[0] == nn for c in cnt) >= 2, [c[0] for c in cnt]
        self.X = C[ix]; self.d = d.reshape(len(T), -1); self.nn = nn; M = np.bincount(d, (dt[:, None] / 6 * el.W).ravel(), nn); self.M = M; self.r = 1 / np.sqrt(M)
        self.free = np.ones(nn, bool) if m else ((self.X > 1e-7) & (self.X < 1 - 1e-7)).all(1); self.r[~self.free] = 0
        self.ph = np.exp(1j * (s @ k)) if m else None

    def real(self, w):          # element-wise K w, w (ne, n)
        return sum(g * (w @ S.T) for g, S in zip(self.g, self.S))

    def __call__(self, v):      # v (nn,), complex for Bloch problems
        w = (self.r * v)[self.d]
        if self.ph is None: return self.r * np.bincount(self.d.ravel(), self.real(w).ravel(), self.nn)
        w = w * self.ph; y = (self.real(w.real) + 1j * self.real(w.imag)) * self.ph.conj()
        return self.r * (np.bincount(self.d.ravel(), y.real.ravel(), self.nn) + 1j * np.bincount(self.d.ravel(), y.imag.ravel(), self.nn))

    def top(self):
        c = self.ph is not None; return float(eigsh(LinearOperator((self.nn,) * 2, matvec=lambda v: self(v.ravel()), dtype=complex if c else float), k=1, which="LA", tol=1e-4, return_eigenvectors=False)[0])


def evolve(A, R, v, times):
    """cos(t sqrt(A)) v for each t: cos(z s) = J0(z) + 2 sum (-1)^j J_2j(z) T_j(2 s^2 - 1), s^2 = A / R, z = t sqrt(R)."""
    z = np.array(times) * R ** .5; J = int(z.max() / 2 + 6 * z.max() ** (1 / 3) + 25); a, b = v, 2 / R * A(v) - v; out = [jv(0, x) * a - 2 * jv(2, x) * b for x in z]
    for j in range(2, J):
        a, b = b, 2 * (2 / R * A(b) - b) - a; c = 2 * (-1) ** j * jv(2 * j, z)
        for i in range(len(z)):
            if abs(c[i]) > 1e-18: out[i] = out[i] + c[i] * b
    return out


def dirs(n, seed=11):
    """n directions, spread greedily over the half sphere."""
    X = np.random.default_rng(seed).normal(size=(4000, 3)); X /= np.linalg.norm(X, axis=1)[:, None]; D = [X[0]]
    while len(D) < n: D.append(X[np.argmin(np.max(np.abs(X @ np.array(D).T), 1))])
    return np.array(D)


def distorted(m, jitter, seed):
    from fem_test import kuhn_mesh
    K = np.array(kuhn_mesh(m)) * m; i = np.round(K).astype(int) % m
    return K + np.random.default_rng(9000 + seed).uniform(-jitter, jitter, (m, m, m, 3))[i[..., 0], i[..., 1], i[..., 2]]


def travel(field, drift, waves):
    """Relative L2 error (window average) of e^{ikx} cos(|k|t) after `waves` wavelengths. With v = c0 phi0 + rest and w0 the numerical
    frequency, err^2 / (|v|^2 / 2) = 2 (1 - |c0|^2) + 2 |c0|^2 (1 - cos((w0 - |k|) t)); field = sqrt(2 (1 - |c0|^2)), drift = lambda0 / k^2 - 1."""
    return np.sqrt(field ** 2 + (2 - field ** 2) * (1 - np.cos(np.pi * waves * drift)))


def plane(el, Sl, kh, jitter, seeds, m=2, nd=12, check=0):
    """Field error (constant in time) and dispersion drift (grows with distance) for single directions; kh is |k| h."""
    F, D, tops, dev = [], [], [], []
    for s in range(seeds):
        T = distorted(m, jitter, s); tops.append(Op(el, Sl, T, m, np.zeros(3)).top())
        for u in dirs(nd):
            k = kh * u; A = Op(el, Sl, T, m, k); Ke = sum(g[:, :, None] * S for g, S in zip(A.g, A.S)); n = el.n; f = A.ph * A.r[A.d]; V = f.conj()[:, :, None] * Ke * f[:, None, :]
            H = sp.csc_matrix((V.ravel(), (np.repeat(A.d, n, 1).ravel(), np.tile(A.d, (1, n)).ravel())), shape=(A.nn,) * 2)
            v = np.exp(1j * (A.X @ k)) / A.r; v /= np.linalg.norm(v); w, q = eigsh(H, k=3, sigma=kh ** 2 * (1 - 1e-3)); j = np.argmax(np.abs(q.conj().T @ v)); q = q[:, j] / np.linalg.norm(q[:, j])
            F.append(2 ** .5 * np.linalg.norm(v - q * (q.conj() @ v))); D.append(w[j] / kh ** 2 - 1)
            if len(F) <= check:      # closed form against time stepping, 40 sample times over 8-12 wavelengths
                t = 2 * np.pi / kh * np.linspace(8, 12, 40, endpoint=False); o = evolve(A, 1.01 * tops[-1], v, t); e = np.sqrt(2 * np.mean([np.linalg.norm(x - v * np.cos(kh * y)) ** 2 for x, y in zip(o, t)])); dev.append(float(e / travel(F[-1], D[-1], 10)))
    F, D = np.array(F), np.array(D); r = lambda x: float(np.sqrt((x ** 2).mean()))
    return dict(field=r(F), drift=r(D), drift_mean=float(D.mean()), lambda_max=float(np.mean(tops)), F=F.tolist(), D=D.tolist(), **({"time_check": dev} if check else {}))


def pulse(el, Sl, N, mesh, seed, sigma=.13, x0=(.37, .44, .59), amax=4, ball=4.5, times=(1.7, 1.85, 2.0)):
    T = tets(N, mesh, seed); A = Op(el, Sl, T); a = np.arange(1, amax + 1); c = [np.sin(np.pi * a * x) * np.exp(-(np.pi * a * sigma) ** 2 / 2) for x in x0]; om = np.pi * np.sqrt(a[:, None, None] ** 2 + a[None, :, None] ** 2 + a[None, None, :] ** 2)
    S = [np.sin(np.pi * np.outer(A.X[:, j], a)) * c[j] for j in range(3)]
    def exact(t):
        C = np.cos(om * t) * (om <= np.pi * ball); return np.concatenate([np.einsum("pa,pb,pc,abc->p", *[s[q:q + 20000] for s in S], C, optimize=["einsum_path", (2, 3), (1, 2), (0, 1)]) for q in range(0, len(A.X), 20000)])
    w = np.where(A.free, np.sqrt(A.M), 0); v = w * exact(0.0); R = A.top(); o = evolve(A, 1.01 * R, v, times)
    e = [np.linalg.norm(x - w * exact(t)) / np.linalg.norm(v) for x, t in zip(o, times)]
    return dict(rms=float(np.sqrt(np.mean(np.square(e)))), lambda_max=R, dofs=int(A.free.sum()), elements=len(T), cost=float(len(T) * el.n ** 2 * R ** .5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("test", choices=["plane", "pulse"]); ap.add_argument("file"); ap.add_argument("--name", default=""); ap.add_argument("--kh", default="1.2,1.6,2,2.4"); ap.add_argument("--jitter", default="0.1,0.2")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--N", default="5"); ap.add_argument("--meshes", default="jitter0.1"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--dirs", type=int, default=12); ap.add_argument("--m", type=int, default=2); ap.add_argument("--check", type=int, default=0); ap.add_argument("--out"); a = ap.parse_args()
    r = pick(a.file, 0); el, Sl, _ = stiffness(r)
    if a.test == "plane": J = [(dict(jitter=j, kh=k), lambda j=j, k=k: plane(el, Sl, k, j, a.seeds, a.m, a.dirs, a.check)) for j in map(float, a.jitter.split(",")) for k in map(float, a.kh.split(","))]
    else: J = [(dict(mesh=q, N=N, seed=a.seed), lambda q=q, N=N: pulse(el, Sl, N, q, a.seed)) for q in a.meshes.split(",") for N in map(int, a.N.split(","))]
    for tag, f in J:
        q = dict(test=a.test, element=a.name, n=el.n, p=r["p"], **tag, **f()); print(json.dumps({k: v for k, v in q.items() if k not in 'FD'}), flush=True)
        if a.out:
            with open(a.out, "a") as o: o.write(json.dumps(q) + "\n")
