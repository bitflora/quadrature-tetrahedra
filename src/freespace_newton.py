"""Exact-Hessian trust-region Newton for the space parameters z of freespace_opt.Element (F34).

f(z) = 1/2 log |lambda|_q + (2/p) log |a|_t with a_j = (lambda_0(k_j)/|k_j|^2 - 1)/|k_j|^(2p). K(z) is quadratic in z, so
second-order perturbation theory gives the Hessian: for the lowest pair (A - l)^+ applied to all dA/dz_s v (one Cholesky
factor per wave vector), and the Daleckii-Krein formula for the spectral function sum lambda^q at the corners {0, pi}^3."""
import numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular
from scipy.sparse import csr_matrix
from freespace_opt import lowest


def dA(el, M, C, V):
    """(dA/dz_s V) for all s: array (nc, ns, m). C (6, n), V (nc, m)."""
    ns, n, nr = el.Yz.shape; m = V.shape[1]; cplx = np.iscomplexobj(C) or np.iscomplexobj(V)
    U = (C[:, :, None] * V[el.d]).transpose(1, 0, 2).reshape(n, -1)                 # n x 6m
    parts = [U.real, U.imag] if cplx else [U]; R = np.hstack(parts); c = R.shape[1]
    a = (el.Yz.reshape(ns * n, nr) @ (M.T @ R)).reshape(ns, n, c)
    b = el.YzT @ R                                                                 # (ns * nr, c)
    b = (M @ b.reshape(ns, nr, c))
    W = a + b
    if cplx: W = W[:, :, :c // 2] + 1j * W[:, :, c // 2:]
    # scatter: on the one-cell periodic mesh the nodes of an element repeat (all vertices are one point)
    if not hasattr(el, "scat"): el.scat = csr_matrix((np.ones(6 * n), (el.d.T.ravel(), np.arange(6 * n))), shape=(el.nc, 6 * n))
    W = (W.reshape(ns, n, 6, m) * C.conj().T[None, :, :, None]).transpose(1, 2, 0, 3).reshape(6 * n, ns * m)
    return (el.scat @ W).reshape(el.nc, ns, m)


def fgh(el, z, Ck, ks, q=60, t=8, hess=True):
    p = el.T.p; Ke, Y = el.Sl(z); M = el.S1.T + Y @ el.S2; ns = len(z); n = el.n
    if not hasattr(el, "YzT"): el.YzT = el.Yz.transpose(0, 2, 1).reshape(-1, n)
    GS = np.zeros((n, n)); H = np.zeros((ns, ns))
    # corners
    E = [np.linalg.eigh(el.ops(Ke, C)) if hess else eigh(el.ops(Ke, C), subset_by_index=[max(0, el.nc - 40), el.nc - 1], check_finite=False) for C in el.C8]
    top = max(w[-1] for w, _ in E); S = sum((np.clip(w / top, 0, None) ** q).sum() for w, _ in E); f = .5 * (np.log(top) + np.log(S) / q)
    for (w, v), C in zip(E, el.C8):
        r = np.clip(w / top, 0, None); g1 = .5 * r ** (q - 1) / (S * top); I = np.where(g1 > 1e-7 * .5 / (S * top))[0]
        if not len(I): continue
        for c, d in zip(C, el.d):
            u = c[:, None] * v[d][:, I]; GS += (u * g1[I]) @ u.T
        if hess:
            X = np.tensordot(v.T, dA(el, M, C, v[:, I]), 1)                          # (l, s, i)
            for b, i in enumerate(I):
                dl = w[i] - w; near = np.abs(dl) < 1e-6 * top
                c = np.where(near, .5 * (q - 1) * r[i] ** (q - 2) / (S * top ** 2), (g1[i] - g1) / np.where(near, 1, dl)); inI = np.isin(np.arange(len(w)), I)
                c = np.where(inI, c, 2 * c); x = X[:, :, b]; H += (x * c[:, None]).T @ x
    # lowest pairs
    a, vs, lam = [], [], []
    for j, (k, C) in enumerate(Ck):
        w, v = lowest(el.ops(Ke, C), k * k, el.warm.get(j)); el.warm[j] = v[:, 0]; lam.append(w[0]); vs.append(v[:, 0]); a.append((w[0] / k ** 2 - 1) / k ** (2 * p))
    a = np.array(a); mx = np.abs(a).max(); rr = np.abs(a) / mx; sr = (rr ** t).sum(); f += (2 / p) * (np.log(mx) + np.log(sr) / t)
    ga = (2 / p) * rr ** (t - 1) * np.sign(a) / (sr * mx); J = np.zeros((len(a), ns))
    for j, (k, C) in enumerate(Ck):
        U = C * vs[j][el.d]; s = 1 / k ** (2 * p + 2); GS += ga[j] * s * (U.real.T @ U.real + U.imag.T @ U.imag)
        if hess and rr[j] > .02:
            v = vs[j]; B = dA(el, M, C, v[:, None])[:, :, 0]; c = v.conj() @ B; J[j] = s * c.real
            if abs(ga[j]) * mx > 1e-6:
                A = el.ops(Ke, C); L = cholesky(A - lam[j] * np.eye(el.nc) + (1 + abs(lam[j])) * np.outer(v, v.conj()), lower=True, check_finite=False)
                X = solve_triangular(L, B - np.outer(v, c), lower=True, check_finite=False); H -= 2 * ga[j] * s * ((X.real.T @ X.real) + (X.imag.T @ X.imag))
    gz = np.tensordot(el.Yz, 2 * GS @ M, 2)
    if not hess: return f, gz
    GY = np.matmul(GS, el.Yz) @ el.S2; H += 2 * GY.reshape(ns, -1) @ el.Yz.reshape(ns, -1).T
    glam = gz - J.T @ ga; H -= 2 * q * np.outer(glam, glam)       # d2 (1/2q) log S
    JJ = J.T * np.sqrt((2 / p) * (t - 1) * rr ** (t - 2) / (sr * mx ** 2)); H += JJ @ JJ.T; u = J.T @ ga; H -= t * (p / 2) * np.outer(u, u)
    return f, gz, .5 * (H + H.T)


def newton(el, z, Ck, ks, iters=25, q=60, tol=1e-5, verbose=False, delta=None, fgh=fgh):
    """Trust-region Newton in the metric of z; returns z, f, |g|, radius."""
    f, g, H = fgh(el, z, Ck, ks, q); delta = delta or .1 * max(1, np.linalg.norm(z)); nrej = 0
    w, V = np.linalg.eigh(H); 
    for it in range(iters):
        b = V.T @ g; mu = max(0, -w[0]) * 1.0001 + 1e-9 * abs(w[-1]); s = lambda mu: -b / (w + mu)
        if np.linalg.norm(s(mu)) > delta:
            lo, hi = mu, mu + np.linalg.norm(g) / delta + abs(w[0])
            for _ in range(60):
                mid = .5 * (lo + hi)
                if np.linalg.norm(s(mid)) > delta: lo = mid
                else: hi = mid
            mu = hi
        d = s(mu); pred = -(b @ d + .5 * (w * d) @ d); zn = z + V @ d; fn, _ = fgh(el, zn, Ck, ks, q, hess=False); rho = (f - fn) / max(pred, 1e-300)
        if verbose: print(f"  {it} f {f:.5f} -> {fn:.5f} |g| {np.linalg.norm(g):.2e} pred {pred:.1e} rho {rho:.2f} delta {delta:.2e} neg {int((w < 0).sum())}", flush=True)
        if rho < .25: delta = .3 * min(delta, np.linalg.norm(d))
        elif rho > .7 and np.linalg.norm(d) > .9 * delta: delta *= 2.5
        if fn < f:
            z, done = zn, f - fn < tol; f, g, H = fgh(el, z, Ck, ks, q); w, V = np.linalg.eigh(H); nrej = 0
            if done and rho > .1: break
        else:
            nrej += 1
            if nrej > 6 or pred < tol * .1: break
    return z, f, float(np.linalg.norm(g)), delta
