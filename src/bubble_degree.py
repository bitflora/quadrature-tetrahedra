"""Exact check that a symmetric degree-p element needs a bubble of degree >= p + 3 for p = 4..8 (FINDINGS F38).

Theorem and proof: @JfowlerSIAI, GitHub issue 6. This is a separate implementation (python-flint).
Let b = x0 x1 x2 x3, k = p - 2, and suppose every function of U that vanishes on the boundary is b g with deg g <= k.
Then the reproducing kernel K of P_k in L2(b dx) satisfies K(x, y) = 0 for all distinct interior nodes x, y, and
P_{k-1} < R^X < P_k as S4 representations (X = interior nodes). Checked here, with exact arithmetic:
  1. which sets of interior orbits the representations allow (characters);
  2. for every such set, one orbit or pair of orbits on which the kernel conditions have no common solution, even over C.
For (2) the forms are homogeneous in the orbit parameters. If their multiples span all forms of some degree d, they have
no common projective zero. The rank is taken modulo a prime; full rank there implies full rank over Q.

usage: bubble_degree.py [--p 4,5,6,7,8]     (one process per degree)
"""
import argparse
from itertools import permutations, product
from math import factorial, lcm
from multiprocessing import Pool

from flint import fmpq, fmpq_mat, nmod_mat

PRIME = (1 << 61) - 1
S4 = list(permutations(range(4)))
ORBITS = {"C": (0, 0, 0, 0), "I4": (0, 0, 0, 1), "I6": (0, 0, 1, 1), "I12": (0, 0, 1, 2), "I24": (0, 1, 2, 3)}


def mons(d, n):
    return [(d,)] if n == 1 else [(a,) + r for a in range(d, -1, -1) for r in mons(d - a, n - 1)]


def parity(g):
    return (-1) ** sum(g[i] > g[j] for i in range(4) for j in range(i + 1, 4))


def cycle_type(g):
    seen, out = set(), []
    for i in range(4):
        n = 0
        while i not in seen:
            seen.add(i)
            i = g[i]
            n += 1
        if n:
            out.append(n)
    return tuple(sorted(out))


TWO = {(1, 1, 1, 1): 2, (1, 1, 2): 0, (2, 2): 2, (1, 3): -1, (4,): 0}


def multiplicities(points):
    """Multiplicities of (trivial, sign, 2-dim, standard, standard x sign) in the permutation representation on points."""
    pts, tot = set(points), [0] * 5
    for g in S4:
        fix = sum(tuple(x[i] for i in g) == x for x in pts)
        sg, st = parity(g), sum(g[i] == i for i in range(4)) - 1
        for i, c in enumerate((1, sg, TWO[cycle_type(g)], st, st * sg)):
            tot[i] += fix * c
    assert all(t % 24 == 0 for t in tot)
    return tuple(t // 24 for t in tot)


def allowed(k):
    """Multisets of interior orbits X with P_{k-1} < R^X < P_k as representations."""
    lo, hi = multiplicities(mons(k - 1, 4)), multiplicities(mons(k, 4))
    rep = {o: multiplicities(set(permutations(c))) for o, c in ORBITS.items()}
    out = []
    for cnt in product(*(range(hi[0] + 1) for _ in ORBITS)):      # every orbit contains the trivial representation once
        m = [sum(n * rep[o][i] for n, o in zip(cnt, ORBITS)) for i in range(5)]
        if all(a <= b <= c for a, b, c in zip(lo, m, hi)):
            out.append(dict(zip(ORBITS, cnt)))
    return out


def kernel(k):
    """Homogeneous monomials of degree k and the inverse Gram matrix of integral(b u v)."""
    m = mons(k, 4)

    def ip(a, c):
        e = [u + v + 1 for u, v in zip(a, c)]
        num = 6
        for q in e:
            num *= factorial(q)
        return fmpq(num, factorial(sum(e) + 3))
    n = len(m)
    inv = fmpq_mat(n, n, [ip(a, c) for a in m for c in m]).inv()
    return m, [[inv[i, j] for j in range(n)] for i in range(n)]


def form(K, x, y, nv):
    """K(x, y) as an integer form; x[i] is the index of the variable in coordinate i."""
    m, inv = K
    r = {}
    ex = [[tuple(sum(a[q] for q in range(4) if z[q] == v) for v in range(nv)) for a in m] for z in (x, y)]
    for i, u in enumerate(ex[0]):
        for j, v in enumerate(ex[1]):
            e = tuple(s + t for s, t in zip(u, v))
            r[e] = r.get(e, fmpq(0)) + inv[i][j]
    den = lcm(*(int(c.q) for c in r.values()))
    return {e: int((c * den).p) for e, c in r.items() if c != 0}


def pair_forms(K, coords, nv):
    """All distinct forms K(x, y) over pairs x != y of one orbit (up to scaling and order)."""
    out = []
    for y in sorted(set(permutations(coords)) - {coords}):
        f = form(K, coords, y, nv)
        if f not in out:
            out.append(f)
    return out


def spans(forms, shapes, target):
    """Do the multiples f * x^s, s in shapes(f), span all monomials in target?"""
    idx = {e: i for i, e in enumerate(target)}
    rows = []
    for f in forms:
        for s in shapes(f):
            row = [0] * len(idx)
            for e, c in f.items():
                row[idx[tuple(a + t for a, t in zip(e, s))]] = c % PRIME
            rows.append(row)
    return len(rows) >= len(idx) and nmod_mat(len(rows), len(idx), [c for r in rows for c in r], PRIME).rank() == len(idx)


def no_zero(forms, nv, dmax):
    deg = sum(next(iter(forms[0])))
    return next((d for d in range(deg, dmax + 1) if spans(forms, lambda f: mons(d - deg, nv), mons(d, nv))), None)


def bidegrees(dx, dy):
    return [a + c for a in mons(dx, 2) for c in mons(dy, 2)]


def control():
    """ML3n32 (p = 3, k = 1, bubbles of degree p + 2) exists, so there the kernel must be diagonal, with K(x, x) = 1 / (w b(x))."""
    m, inv = kernel(1)

    def K(x, y):
        return sum((inv[i][j] * x[a.index(1)] * y[c.index(1)] for i, a in enumerate(m) for j, c in enumerate(m)), fmpq(0))
    s, h = fmpq(1, 6), fmpq(1, 2)
    return K((s, s, s, h), (s, s, h, s)) == 0 and K((s, s, s, h), (s, s, s, h)) == 1 / (fmpq(9, 70) * s * s * s * h)


def run(p):
    k = p - 2
    K = kernel(k)
    sets = allowed(k)
    done = {}
    for o, nv in (("I6", 2), ("I12", 3)):
        fs = pair_forms(K, ORBITS[o], nv)
        done[o] = no_zero(fs, nv, 6 * k)
    lines = [f"p={p}: {len(sets)} orbit sets allowed; no common zero, shown at degree: I6 {done['I6']}, I12 {done['I12']}"]
    ok = True
    for s in sets:
        name = " + ".join(f"{n} {o}" if n > 1 else o for o, n in s.items() if n)
        hit = next((o for o in ("I6", "I12") if s[o] and done[o]), None)
        if hit is None and p == 4:
            f = form(K, (0, 0, 0, 1), (0, 0, 1, 0), 2)                         # within one I4 orbit (a, a, a, c)
            if s["I4"] == 1 and not s["C"]:
                # exactness on b, b sum(x_i^2): w sum = 1/3 with E_b[x_i^2] = 1/12, so 12 a^2 - 6 a + 2/3 = 0, a = 1/6 (1/3: boundary)
                a, c = fmpq(1, 6), fmpq(1, 2)
                assert 12 * a * a - 6 * a + fmpq(2, 3) == 0 == 12 * fmpq(1, 9) - 2 + fmpq(2, 3)
                v = sum((q * a ** e[0] * c ** e[1] for e, q in f.items()), fmpq(0))
                hit = f"I4 at (1/6, 1/6, 1/6, 1/2), K = {v} x factor" if v != 0 else None
            elif s["I4"] == 1:
                # centroid (t, t, t, t) with 4 t = 3 a + c: a form in (a, c)
                g = form(K, (0, 0, 0, 1), (2, 2, 2, 2), 3)
                h = {}
                for e, q in g.items():
                    h[e[:2]] = h.get(e[:2], 0) + q                            # t enters as t^k, a common factor
                assert len({e[2] for e in g}) == 1
                d = next((d for d in range(4, 13) if spans([f, h], lambda u: mons(d - sum(next(iter(u))), 2), mons(d, 2))), None)
                hit = f"C with I4 (degree {d})" if d else None
            elif s["I4"] == 2:
                g = [form(K, (0, 0, 0, 1), y, 4) for y in ((2, 2, 2, 3), (2, 2, 3, 2))]
                f1, f2 = {e + (0, 0): c for e, c in f.items()}, {(0, 0) + e: c for e, c in f.items()}

                def shapes(u, D):
                    e = next(iter(u))
                    dx, dy = D - e[0] - e[1], D - e[2] - e[3]
                    return bidegrees(dx, dy) if min(dx, dy) >= 0 else []
                d = next((D for D in range(2, 9) if spans([f1, f2] + g, lambda u: shapes(u, D), bidegrees(D, D))), None)
                hit = f"I4 with I4 (bidegree {d})" if d else None
        lines.append(f"  {name}: " + (f"excluded by {hit}" if hit else "NOT EXCLUDED"))
        ok &= hit is not None
    return ok, "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", default="4,5,6,7,8")
    ps = [int(v) for v in ap.parse_args().p.split(",")]
    res = [control()]
    print("control ML3n32: kernel diagonal on its I4 orbit and weight 9/70 recovered:", res[0])
    with Pool(len(ps)) as pool:
        for r in pool.imap(run, ps):
            print(r[1], flush=True)
            res.append(r[0])
    print("theorem verified for p = " + ", ".join(map(str, ps)) if all(res) else "FAILED")
    raise SystemExit(0 if all(res) else 1)
