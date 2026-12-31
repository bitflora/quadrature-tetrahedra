"""Search positive S4-symmetric rules that carry a mass-lumped tetrahedron with a FREE space.

With nodes and positive weights fixed, a degree-p element U containing P_p with the accuracy condition
Q(u q) = int(u q), q in P_{p-2}, exists as soon as (F33)
  1. the rule is exact on P_{2p-2} (needed because P_p is in U; every other function of U can be
     corrected by bubbles vanishing at all nodes),
  2. P_p restricted to a closed edge / face / the cell is determined by the nodes there, and the
     node representation contains that of the P_p bubbles of the edge / face / cell,
  3. the four vertices are nodes (every pattern searched here contains V).
Unlike maxmin.py / mlsearch.py, no space is prescribed. In terms of e2, e3, e4 (elementary symmetric
polynomials of the barycentric coordinates) condition 1 is 9 / 15 / 23 equations for p = 4 / 5 / 6.
Patterns: edge interior nodes (mid, pairs), face orbits (1, 3, 6), interior orbits (1, 4, 6, 12, 24).

usage: freespace_search.py --p 5 --nmax 80 --starts 8192 --out results/freespace_p5.jsonl
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from itertools import product, permutations
from multiprocessing import Pool
import numpy as np
from fractions import Fraction
from mlcore import monomials, simplex_integral

# orbit types: name -> (dim of face, size on the tetrahedron, rep as (free logits, index of logit per coordinate; -1 = zero))
ORB = {"V": (0, 4, 1, (0, -1, -1, -1)),
       "Em": (1, 6, 1, (0, 0, -1, -1)), "Ep": (1, 12, 2, (0, 1, -1, -1)),
       "F1": (2, 4, 1, (0, 0, 0, -1)), "F3": (2, 12, 2, (0, 0, 1, -1)), "F6": (2, 24, 3, (0, 1, 2, -1)),
       "I1": (3, 1, 1, (0, 0, 0, 0)), "I4": (3, 4, 2, (0, 0, 0, 1)), "I6": (3, 6, 2, (0, 0, 1, 1)),
       "I12": (3, 12, 3, (0, 0, 1, 2)), "I24": (3, 24, 4, (0, 1, 2, 3))}
# number of free unknowns = 1 weight + (logits - 1)
S3REP = {"F1": (1, 0, 0), "F3": (1, 0, 1), "F6": (1, 1, 2)}
S4REP = {"I1": (1, 0, 0, 0, 0), "I4": (1, 0, 0, 1, 0), "I6": (1, 0, 1, 1, 0), "I12": (1, 0, 1, 2, 1), "I24": (1, 1, 2, 3, 3)}


def bubble_orbits(d, nv):
    """Orbit names of the monomials of degree d in nv variables (homogeneous, spans P_d)."""
    out = []
    for m in set(tuple(sorted(m, reverse=True)) for m in monomials(d, nv)):
        k = len(set(permutations(m)))
        out.append(("F" if nv == 3 else "I") + str(k))
    return out


def patterns(p, nmax, edge_extra=(0, 1), min_dof=0, max_dof=99, nmin=0):
    neq = len(inv_exps(2 * p - 2))
    need3 = np.sum([S3REP[o] for o in bubble_orbits(p - 3, 3)], axis=0)
    need4 = np.sum([S4REP[o] for o in bubble_orbits(p - 4, 4)], axis=0)
    out = []
    for x in edge_extra:
        ne = p - 1 + x
        edge = ["Em"] * (ne % 2) + ["Ep"] * (ne // 2)
        for f in product(range(2), range(6), range(3)):
            fo = ["F1"] * f[0] + ["F3"] * f[1] + ["F6"] * f[2]
            if not fo or np.any(np.sum([S3REP[o] for o in fo], axis=0) < need3):
                continue
            for i in product(range(2), range(8), range(5), range(4), range(3)):
                io = ["I1"] * i[0] + ["I4"] * i[1] + ["I6"] * i[2] + ["I12"] * i[3] + ["I24"] * i[4]
                if not io or np.any(np.sum([S4REP[o] for o in io], axis=0) < need4):
                    continue
                pat = ["V"] + edge + fo + io
                n = sum(ORB[o][1] for o in pat)
                if n > nmax or n < nmin:
                    continue
                dof = sum(ORB[o][2] for o in pat) - neq
                if min_dof <= dof <= max_dof:
                    out.append((n, dof, tuple(pat)))
    return sorted(out)


def inv_exps(d):
    return [(a, b, c) for a in range(d // 2 + 1) for b in range((d - 2 * a) // 3 + 1) for c in range((d - 2 * a - 3 * b) // 4 + 1)]


_cache = {}


def basis(d):
    """Matrix T so that rows T @ (e2^a e3^b e4^c) are orthonormal on the simplex (normalized measure); exact Gram."""
    if d in _cache:
        return _cache[d]
    E = [{}, {}, {}]
    for k in (2, 3, 4):
        for m in monomials(k, 4):
            if max(m) == 1:
                E[k - 2][m] = 1

    def mul(P, Q):
        R = {}
        for a, u in P.items():
            for b, v in Q.items():
                k = tuple(i + j for i, j in zip(a, b))
                R[k] = R.get(k, 0) + u * v
        return R
    pw = [[{(0, 0, 0, 0): 1}] for _ in range(3)]
    for i in range(3):
        for _ in range(d // (i + 2) * 2 + 1):
            pw[i].append(mul(pw[i][-1], E[i]))
    ex = inv_exps(d)
    mom = {}

    def I(a, b, c):
        if (a, b, c) not in mom:
            P = mul(mul(pw[0][a], pw[1][b]), pw[2][c])
            mom[(a, b, c)] = sum(Fraction(v) * Fraction(simplex_integral(m, 3)) for m, v in P.items())
        return mom[(a, b, c)]
    ex.sort(key=lambda t: 2 * t[0] + 3 * t[1] + 4 * t[2])
    # exact Gram-Schmidt: rows C with C Gm C^T = diag(D)
    Gm = [[I(*(x + y for x, y in zip(u, v))) for v in ex] for u in ex]
    ne, C, Dg = len(ex), [], []
    for i in range(ne):
        r = [Fraction(int(i == j)) for j in range(ne)]
        for c, dg in zip(C, Dg):
            h = sum(c[j] * Gm[j][i] for j in range(ne) if c[j]) / dg
            r = [x - h * y for x, y in zip(r, c)]
        C.append(r)
        Dg.append(sum(r[j] * Gm[j][k] * r[k] for j in range(ne) for k in range(ne) if r[j] and r[k]))
    T = np.array([[float(x) for x in r] for r in C]) / np.sqrt(np.array([float(x) for x in Dg]))[:, None]
    _cache[d] = (ex, T)
    return _cache[d]


def unpack(pat, Z):
    """Z (batch, npar): per orbit, sqrt-mass s then logits differences. Returns mass w_o (sum 1 at solution) and reps."""
    out, k = [], 0
    for o in pat:
        _, size, nl, idx = ORB[o]
        s = Z[:, k]
        L = np.concatenate([Z[:, k + 1:k + nl], np.zeros((len(Z), 1))], axis=1)
        out.append((o, size, s, L, k))
        k += nl
    return out, k


def reps(idx, L):
    act = [i for i in idx if i >= 0]
    mult = np.array([act.count(j) for j in range(L.shape[1])], float)
    M = L.max(1, keepdims=True)
    y = np.exp(L - M)
    y = y / (y * mult).sum(1, keepdims=True)  # coordinate value of each logit class
    return y, mult


def resjac(pat, Z, d, jac=True):
    ex, T = basis(d)
    B, m = len(Z), len(ex)
    R = np.zeros((B, m)); R[:, 0] = -1.0  # T row 0 is the constant 1
    J = np.zeros((B, m, Z.shape[1])) if jac else None
    A = np.array(ex)
    for o, size, s, L, k in unpack(pat, Z)[0]:
        nl, idx = ORB[o][2], ORB[o][3]
        y, mult = reps(idx, L)
        x = np.stack([y[:, i] if i >= 0 else np.zeros(B) for i in idx], 1)
        e = np.stack([sum(x[:, i] * x[:, j] for i in range(4) for j in range(i)),
                      sum(np.prod([x[:, i] for i in range(4) if i != j], axis=0) for j in range(4)), np.prod(x, 1)], 1)
        P = [np.stack([e[:, i] ** q for q in range(d // (i + 2) + 1)], 1) for i in range(3)]
        f = P[0][:, A[:, 0]] * P[1][:, A[:, 1]] * P[2][:, A[:, 2]]
        g = f @ T.T
        R += (s * s)[:, None] * g
        if not jac:
            continue
        J[:, :, k] = (2 * s)[:, None] * g
        if nl > 1:
            df = []
            for i in range(3):
                Ai = A[:, i]
                low = P[i][:, np.maximum(Ai - 1, 0)] * Ai
                o_ = [j for j in range(3) if j != i]
                df.append(low * P[o_[0]][:, A[:, o_[0]]] * P[o_[1]][:, A[:, o_[1]]])
            # de/dx
            de = np.zeros((B, 3, 4))
            for j in range(4):
                r = [x[:, i] for i in range(4) if i != j]
                de[:, 0, j] = r[0] + r[1] + r[2]
                de[:, 1, j] = r[0] * r[1] + r[0] * r[2] + r[1] * r[2]
                de[:, 2, j] = r[0] * r[1] * r[2]
            for l in range(nl - 1):
                # dy_c/dL_l = y_c (delta_cl - mult_l y_l)
                dx = np.stack([(y[:, i] * ((i == l) - mult[l] * y[:, l])) if i >= 0 else np.zeros(B) for i in idx], 1)
                dd = np.einsum("bij,bj->bi", de, dx)
                h = sum(df[i] * dd[:, i:i + 1] for i in range(3))
                J[:, :, k + 1 + l] = (s * s)[:, None] * (h @ T.T)
    return (R, J) if jac else R


def lm(pat, Z, d, iters=250, tol=1e-13):
    mu = np.full(len(Z), 1e-2)
    R, J = resjac(pat, Z, d)
    c = (R * R).sum(1)
    n = Z.shape[1]
    for it in range(iters):
        m = R.shape[1]
        if n <= m:
            H = np.einsum("bki,bkj->bij", J, J) + np.maximum(mu, 1e-14 * np.einsum("bii->b", J @ J.transpose(0, 2, 1)))[:, None, None] * np.eye(n)
            st = np.linalg.solve(H, np.einsum("bki,bk->bi", J, R)[..., None])[..., 0]
        else:
            H = np.einsum("bik,bjk->bij", J, J) + np.maximum(mu, 1e-14 * np.einsum("bii->b", J @ J.transpose(0, 2, 1)))[:, None, None] * np.eye(m)
            st = np.einsum("bki,bk->bi", J, np.linalg.solve(H, R[..., None])[..., 0])
        nr = np.sqrt((st * st).sum(1)); st *= np.minimum(1, 2.0 / np.maximum(nr, 1e-300))[:, None]
        Zn = Z - st
        Rn, Jn = resjac(pat, Zn, d)
        cn = (Rn * Rn).sum(1)
        ok = cn < c
        Z = np.where(ok[:, None], Zn, Z); R = np.where(ok[:, None], Rn, R); J = np.where(ok[:, None, None], Jn, J)
        c = np.where(ok, cn, c)
        mu = np.clip(np.where(ok, mu * 0.2, mu * 4), 1e-16, 1e6)
        if it % 25 == 24:
            # drop finished and hopeless starts
            live = (c > tol ** 2) & (c > 0)
            keep = live & ~((it >= 49) & (c > 1e-3)) & ~((it >= 99) & (c > 1e-5)) & (mu < 1e5) & (np.abs(Z).max(1) < 40)
            done = ~live
            yield Z[done]
            Z, R, J, c, mu = Z[keep], R[keep], J[keep], c[keep], mu[keep]
            if not len(Z):
                return


def quality(pat, z):
    """(min node weight * n, min nonzero barycentric, min node distance), and orbit list."""
    orb = []
    n = sum(ORB[o][1] for o in pat)
    X = []
    for o, size, s, L, _ in unpack(pat, z[None])[0]:
        y, _m = reps(ORB[o][3], L)
        x = [float(y[0, i]) if i >= 0 else 0.0 for i in ORB[o][3]]
        orb.append([o, float(s[0] ** 2 / size), x])
        # exact symmetric images by index pattern
        X += [[x[i] for i in q] for q in {tuple(ORB[o][3][i] for i in q): q for q in permutations(range(4))}.values()]
    X = np.array(X)
    D = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(D, 9)
    return n * min(w for _, w, _ in orb), float(X[X > 0].min()), float(D.min()), orb


def run(a):
    n, dof, pat, p, starts, seed, floor = a
    rng = np.random.default_rng([seed, n, abs(hash_(pat))])
    d = 2 * p - 2
    t = time.time(); sols = []; nconv = 0
    npar = sum(ORB[o][2] for o in pat)
    size = np.array([ORB[o][1] for o in pat], float); 
    for b in range(0, starts, 1024):
        Z = rng.normal(0, 1.3, (1024, npar))
        k = 0
        w0 = rng.dirichlet(np.ones(len(pat)) * 2, 1024)
        for j, o in enumerate(pat):
            Z[:, k] = np.sqrt(w0[:, j]); k += ORB[o][2]
        for S in lm(pat, Z, d):
            nconv += len(S)
            for z in S:
                mw, mb, md, orb = quality(pat, z)
                if mw > floor and mb > floor and md > 1e-3:
                    sols.append((min(mw, 20 * mb), mw, mb, md, orb))
    sols.sort(key=lambda s: -s[0])
    keep = []
    for s in sols:
        key = sorted((o, round(w, 7)) for o, w, _ in s[4])
        if key not in [k for k, _ in keep]:
            keep.append((key, s))
        if len(keep) >= 40:
            break
    return dict(p=p, n=n, dof=dof, pattern=pat, starts=starts, converged=nconv, valid=len(sols), distinct=len(keep), seconds=time.time() - t,
                sols=[dict(minw_n=s[1], minbary=s[2], mindist=s[3], orbits=s[4]) for _, s in keep])


def hash_(pat):
    import zlib
    return zlib.crc32("".join(pat).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=5); ap.add_argument("--nmax", type=int, default=80); ap.add_argument("--nmin", type=int, default=0)
    ap.add_argument("--starts", type=int, default=8192); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--min-dof", type=int, default=0); ap.add_argument("--max-dof", type=int, default=99)
    ap.add_argument("--faces", help="comma list of face orbit strings to keep, e.g. F3F6,F1F3F6")
    ap.add_argument("--edge-extra", default="0,1"); ap.add_argument("--floor", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    P = patterns(a.p, a.nmax, tuple(int(v) for v in a.edge_extra.split(",")), a.min_dof, a.max_dof, a.nmin)
    if a.faces: P = [q for q in P if "".join(o for o in q[2] if o[0] == "F") in a.faces.split(",")]
    print(len(P), "patterns, equations", len(inv_exps(2 * a.p - 2)), flush=True)
    if a.list:
        for q in P: print(q)
        return
    f = open(a.out, "a") if a.out else None
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run, [(n, dof, pat, a.p, a.starts, a.seed, a.floor) for n, dof, pat in P]):
            b = r["sols"][0] if r["sols"] else None
            print(r["n"], "dof", r["dof"], " ".join(r["pattern"][1:]), "conv", r["converged"], "valid", r["valid"], "distinct", r["distinct"],
                  "" if not b else f"best minw*n {b['minw_n']:.3f} minbary {b['minbary']:.4f}", f"{r['seconds']:.0f}s", flush=True)
            if f and r["sols"]:
                f.write(json.dumps(r) + "\n"); f.flush()


if __name__ == "__main__":
    main()
