"""Proof that no mass-lumped degree-p tetrahedron with fewer than N nodes exists (any space, S4-symmetric, positive weights).

Setting. Nodes X (S4-invariant, distinct), weights w > 0, a space U with P_p in U, C0-conforming (the trace on every closed
vertex/edge/face is determined by the nodes on it), and Q(u q) = int(u q) for u in U, q in P_{p-2}.

Necessary conditions (they define the pattern list, see patterns()):
 (1) Q is exact on P_{2p-2}, because P_p P_{p-2} spans it.
 (2) P_p restricted to a closed vertex, edge, face or the cell is injective on the nodes there. So the vertices are nodes;
     every open edge holds >= p-1 nodes; bubbles x0 x1 x2 P_{p-3} are injective on the open-face nodes, so there are at least
     dim P_{p-3}(2D) of them; x0 x1 x2 x3 P_{p-4} is injective on the interior nodes, so there are at least dim P_{p-4}(3D).
 (3) Open-face nodes that form a single F6 orbit are not enough for p >= 5: they lie on the conic e2 = c e1^2, so
     x0 x1 x2 (e2 - c e1^2), a polynomial of degree 5, vanishes on all of them.
 (4) Em, F1 and I1 are single points per edge/face/cell, so each occurs at most once.
A rule with fewer orbits is a rule of a larger pattern with zero weights, so only the maximal patterns need a proof.

Proof for one pattern. The invariants e2^a e3^b e4^c (2a+3b+4c <= 2p-2) span the S4-invariant part of P_{2p-2}. If some
combination f = sum y_i m_i is >= 0 at every admissible node position but has a negative mean, no rule with weights >= 0
exists. An orbit's position runs over a simplex (point, interval or triangle) with rational vertices. On it f is a
polynomial whose Bernstein coefficients are linear in y; if they are >= 0, so is f. The box = product of the orbits'
simplices is bisected until every part has its own f. An LP proposes y, the check is in exact integers. Boxes that violate
the order s_1 <= s_2 <= ... of equal one-parameter orbits are dropped. Nothing uses distinctness or w > 0 beyond w >= 0.

The bisection trees with all y are written to a certificate; minimal_check.py verifies it with separate code.

usage: minimal_prove.py --p 4 --below 44 --out CERT.json [--procs 12] [--limit SECONDS_PER_PATTERN] [--pattern "V Em ..."]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, itertools, json, time
from fractions import Fraction as Fr
from functools import lru_cache
from math import comb, factorial, lcm
from multiprocessing import Pool
import numpy as np
from scipy.optimize import linprog
from certify_freespace import sym_moments
from freespace_search import inv_exps

SIZE = {"V": 4, "Em": 6, "Ep": 12, "F1": 4, "F3": 12, "F6": 24, "I1": 1, "I4": 4, "I6": 6, "I12": 12, "I24": 24}
h, t, q = Fr(1, 2), Fr(1, 3), Fr(1, 4)
# position domain of each orbit: vertices of a simplex, up to permutation of the four barycentric coordinates
DOM = {"V": ((1, 0, 0, 0),), "Em": ((h, h, 0, 0),), "F1": ((t, t, t, 0),), "I1": ((q, q, q, q),),
       "Ep": ((0, 1, 0, 0), (h, h, 0, 0)), "F3": ((0, 0, 1, 0), (h, h, 0, 0)), "I4": ((0, 0, 0, 1), (t, t, t, 0)),
       "I6": ((0, 0, h, h), (q, q, q, q)), "F6": ((0, 0, 1, 0), (0, h, h, 0), (t, t, t, 0)),
       "I12": ((h, h, 0, 0), (0, 0, 0, 1), (0, 0, h, h)), "I24": ((0, 0, 0, 1), (0, 0, h, h), (0, t, t, t), (q, q, q, q))}
DOM = {k: tuple(tuple(Fr(c) for c in v) for v in d) for k, d in DOM.items()}


def patterns(p, below):
    """All orbit patterns with fewer than `below` nodes that pass (2)-(4), and the maximal ones among them."""
    def combos(names, ones, budget):
        rng = [range(min(1, budget // SIZE[o]) + 1) if o in ones else range(budget // SIZE[o] + 1) for o in names]
        return [c for c in itertools.product(*rng) if sum(SIZE[o] * k for o, k in zip(names, c)) <= budget]
    B = below - 1 - 4; need_f, need_c = comb(p - 1, 2) if p >= 3 else 0, comb(p - 1, 3) if p >= 4 else 0; out = []
    for e in combos(("Em", "Ep"), ("Em",), B):
        if e[0] + 2 * e[1] < p - 1: continue
        b1 = B - 6 * e[0] - 12 * e[1]
        for f in combos(("F1", "F3", "F6"), ("F1",), b1):
            if f[0] + 3 * f[1] + 6 * f[2] < need_f or (p >= 5 and f == (0, 0, 1)): continue
            for c in combos(("I1", "I4", "I6", "I12", "I24"), ("I1",), b1 - 4 * f[0] - 12 * f[1] - 24 * f[2]):
                if c[0] + 4 * c[1] + 6 * c[2] + 12 * c[3] + 24 * c[4] >= need_c: out.append(e + f + c)
    top = [a for a in out if not any(a != b and all(x <= y for x, y in zip(a, b)) for b in out)]
    name = lambda a: ["V"] + [o for o, k in zip(("Em", "Ep", "F1", "F3", "F6", "I1", "I4", "I6", "I12", "I24"), a) for _ in range(k)]
    return [name(a) for a in out], [name(a) for a in top]


def setup(p):
    global D, EX, MOM, SCALE
    D = 2 * p - 2; EX = inv_exps(D)
    SCALE = [Fr(8, 3) ** a * 16 ** b * 256 ** c for a, b, c in EX]          # every invariant has maximum 1 on the simplex
    MOM = [m * s for m, s in zip(sym_moments(D), SCALE)]


def pmul(a, b):
    r = {}
    for i, u in a.items():
        for j, v in b.items():
            k = tuple(x + y for x, y in zip(i, j)); r[k] = r.get(k, 0) + u * v
    return r


@lru_cache(maxsize=200000)
def bern(S):
    """Bernstein coefficients (rows) of the scaled invariants (columns) on the simplex S; exact numerators over DEN, float copy."""
    d = len(S); L = lcm(*(c.denominator for v in S for c in v)); unit = [tuple(int(i == j) for i in range(d)) for j in range(d)]
    x = [{unit[j]: int(S[j][i] * L) for j in range(d) if S[j][i]} for i in range(4)]
    e = [{(0,) * d: 1}, {}, {}, {}, {}]
    for xi in x:
        for k in (4, 3, 2, 1):
            for m, v in pmul(e[k - 1], xi).items(): e[k][m] = e[k].get(m, 0) + v
    pw = {k: [{(0,) * d: 1}] for k in (1, 2, 3, 4)}; e[1] = {u: L for u in unit}
    for k in pw:
        while len(pw[k]) <= D // k: pw[k].append(pmul(pw[k][-1], e[k]))
    idx = [m for m in itertools.product(range(D + 1), repeat=d) if sum(m) == D]; cols = []
    for (a, b, c), s in zip(EX, SCALE):
        P = pmul(pmul(pw[2][a], pw[3][b]), pmul(pw[4][c], pw[1][D - 2 * a - 3 * b - 4 * c]))
        cols.append([P.get(m, 0) * s for m in idx])
    den = lcm(*(v.denominator for c in cols for v in map(Fr, c))) * factorial(D)
    mult = [np.prod([factorial(i) for i in m], dtype=object) for m in idx]    # 1 / multinomial = prod m! / D!
    R = [[int(cols[j][i] * den) // factorial(D) * mult[i] for j in range(len(EX))] for i in range(len(idx))]
    T = L ** D * den
    return R, T, np.array([[float(Fr(v, T)) for v in r] for r in R])


def farkas(box):
    """integer y (over 2^30) proving the box empty, or None"""
    B = [bern(S) for S in set(box)]; A = np.vstack([b[2] for b in B]); I = np.array([float(v) for v in MOM])
    s = linprog(I, A_ub=-A, b_ub=np.zeros(len(A)), bounds=[(-1, 1)] * len(I), method="highs")
    if s.status != 0 or s.fun > -1e-7: return None
    y = [round(v * 2 ** 30) for v in s.x]
    m = min(Fr(sum(a * b for a, b in zip(r, y)), T) for R, T, _ in B for r in R)
    if m < 0: y[EX.index((0, 0, 0))] += -(m.numerator // m.denominator)       # the constant invariant shifts f
    return y if sum(a * b for a, b in zip(MOM, y)) < 0 else None


def longest(S):
    return max((sum((a - b) ** 2 for a, b in zip(S[i], S[j])), -i, -j) for i in range(len(S)) for j in range(i + 1, len(S)))


def split(S, i, j):
    m = tuple((a + b) / 2 for a, b in zip(S[i], S[j]))
    return S[:i] + (m,) + S[i + 1:], S[:j] + (m,) + S[j + 1:]


def solve(job):
    """depth-first bisection. Tree in preorder: [orbit, i, j] = bisect edge ij of that orbit's simplex (first child replaces
    vertex i), {"order": [u, v]} = dropped by ordering, {"y": [...]} = Farkas polynomial"""
    p, pat, limit = job; setup(p); t0 = time.time(); st = [tuple(DOM[o] for o in pat)]; tree = []; nb = leaves = 0; mn = 1.0
    full = [float(longest(DOM[o])[0]) if len(DOM[o]) > 1 else None for o in pat]
    pairs = [(i, i + 1) for i in range(len(pat) - 1) if pat[i] == pat[i + 1] and len(DOM[pat[i]]) == 2]
    val = lambda S, o: sorted(v[0] for v in S)                               # coordinate 0 is monotone on every interval domain
    while st:
        if time.time() - t0 > limit: return pat, None, nb, leaves, mn, time.time() - t0
        b = st.pop(); bad = next(((u, v) for u, v in pairs if val(b[u], u)[0] > val(b[v], v)[1]), None)
        if bad: tree.append({"order": list(bad)}); continue
        nb += 1; y = farkas(b)
        if y: tree.append({"y": y}); leaves += 1; continue
        r = [(float(longest(S)[0]) / f) if f else 0 for S, f in zip(b, full)]; k = int(np.argmax(r)); mn = min(mn, r[k] ** .5)
        if r[k] < 1e-24: return pat, None, nb, leaves, mn, time.time() - t0      # shrunk to a point: a rule exists there, or nearly
        _, i, j = longest(b[k]); c1, c2 = split(b[k], -i, -j); tree.append([k, -i, -j])
        st += [b[:k] + (c2,) + b[k + 1:], b[:k] + (c1,) + b[k + 1:]]
    return pat, tree, nb, leaves, mn, time.time() - t0


def main():
    a = argparse.ArgumentParser(); a.add_argument("--p", type=int, required=True); a.add_argument("--below", type=int); a.add_argument("--out"); a.add_argument("--procs", type=int, default=12)
    a.add_argument("--limit", type=float, default=50); a.add_argument("--pattern"); a = a.parse_args()
    every, top = ([a.pattern.split()],) * 2 if a.pattern else patterns(a.p, a.below)
    print(f"degree {a.p}: {len(every)} admissible patterns below {a.below} nodes, {len(top)} maximal", flush=True); done = []
    with Pool(a.procs) as P:
        for pat, tree, nb, lv, mn, dt in P.imap_unordered(solve, [(a.p, x, a.limit) for x in top], chunksize=1):
            print(sum(SIZE[o] for o in pat), " ".join(pat), "EMPTY" if tree else "NOT PROVEN", f"boxes {nb} polynomials {lv} smallest side {mn:.2g} {dt:.1f}s", flush=True)
            if tree: done.append(dict(pattern=pat, tree=tree))
    ok = len(done) == len(top); print("PROVEN" if ok else "INCOMPLETE", f"{len(done)}/{len(top)}")
    if a.out and ok:
        setup(a.p); json.dump(dict(p=a.p, below=a.below, invariants=EX, scale=[str(s) for s in SCALE], patterns=done), open(a.out, "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
