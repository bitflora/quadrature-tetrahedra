"""Independent checker for the certificates of minimal_prove.py. Shares no code with it; exact arithmetic only (python-flint).

Checked, for a certificate claiming "no degree-p element below N nodes" (setting and conditions (1)-(4): see minimal_prove.py):
 (a) every admissible pattern below N nodes, enumerated here again as multisets, is contained in a proven pattern;
 (b) each tree is replayed from the full position domain: a bisection replaces a simplex by its two halves, so the leaves
     cover the domain; a box dropped by ordering has all s_u > s_v for two equal orbits u < v (relabel them instead);
 (c) at each leaf, f = sum y_i scale_i e2^a e3^b e4^c, made homogeneous with e1 = 1, has only nonnegative coefficients when
     x = sum_k u_k v_k is substituted (v_k the simplex vertices, u_k >= 0), so f >= 0 at all positions in the box;
 (d) the mean of f over the tetrahedron, integrated monomial by monomial, is negative.
A rule with weights >= 0 that is exact on P_{2p-2} would give mean(f) = sum w f(x) >= 0, a contradiction.

usage: minimal_check.py CERT.json [--procs 12] [--selftest]
"""
import argparse, copy, json, random, time
from collections import Counter
from math import factorial, prod
from multiprocessing import Pool
from flint import fmpq, fmpq_mpoly_ctx, Ordering

# orbit: (nodes, open entity dimension, nodes per open entity, position domain).
# Domains: Ep (s,1-s,0,0) s<=1/2; F3 (s,s,1-2s,0) 0<=s<=1/2; F6 (a,b,c,0) a<=b<=c; I4 (s,s,s,1-3s) 0<=s<=1/3;
# I6 (s,s,1/2-s,1/2-s) s<=1/4; I12 (a,a,b,c) b<=c: each is the convex hull of the listed points.
O = {"V": (4, 0, 1, ["1 0 0 0"]), "Em": (6, 1, 1, ["1/2 1/2 0 0"]), "Ep": (12, 1, 2, ["0 1 0 0", "1/2 1/2 0 0"]),
     "F1": (4, 2, 1, ["1/3 1/3 1/3 0"]), "F3": (12, 2, 3, ["0 0 1 0", "1/2 1/2 0 0"]), "F6": (24, 2, 6, ["0 0 1 0", "0 1/2 1/2 0", "1/3 1/3 1/3 0"]),
     "I1": (1, 3, 1, ["1/4 1/4 1/4 1/4"]), "I4": (4, 3, 4, ["0 0 0 1", "1/3 1/3 1/3 0"]), "I6": (6, 3, 6, ["0 0 1/2 1/2", "1/4 1/4 1/4 1/4"]),
     "I12": (12, 3, 12, ["1/2 1/2 0 0", "0 0 0 1", "0 0 1/2 1/2"]), "I24": (24, 3, 24, None)}


def Q(s): return fmpq(*map(int, s.split("/")))


def domain(o): return tuple(tuple(Q(c) for c in v.split()) for v in O[o][3])


def admissible(p, below):
    """multisets of orbits containing V, by depth-first growth"""
    names = [o for o in O if o != "V"]; res = []
    need = {1: p - 1, 2: (p - 1) * (p - 2) // 2, 3: (p - 1) * (p - 2) * (p - 3) // 6}

    def grow(i, pat, n):
        if i == len(names):
            c = [sum(O[o][2] for o in pat if O[o][1] == d) for d in (1, 2, 3)]
            if all(c[d - 1] >= need[d] for d in (1, 2, 3)) and not (p >= 5 and [o for o in pat if O[o][1] == 2] == ["F6"]): res.append(pat)
            return
        k = 0
        while n + k * O[names[i]][0] < below and (k <= 1 or names[i] not in ("Em", "F1", "I1")):
            grow(i + 1, pat + [names[i]] * k, n + k * O[names[i]][0]); k += 1
    grow(0, ["V"], 4)
    return res


X4 = fmpq_mpoly_ctx.get(("x0", "x1", "x2", "x3"), Ordering.lex); U3 = fmpq_mpoly_ctx.get(("u0", "u1", "u2"), Ordering.lex)
x = X4.gens(); u = U3.gens()
E1 = sum(x[1:], x[0]); E2 = x[0] * x[1] + x[0] * x[2] + x[0] * x[3] + x[1] * x[2] + x[1] * x[3] + x[2] * x[3]
E3 = x[0] * x[1] * x[2] + x[0] * x[1] * x[3] + x[0] * x[2] * x[3] + x[1] * x[2] * x[3]; E4 = x[0] * x[1] * x[2] * x[3]


def mean(f): return sum((c * fmpq(6 * prod(factorial(int(e)) for e in m), factorial(sum(map(int, m)) + 3)) for m, c in f.to_dict().items()), fmpq(0))


def nonneg(f, S):
    L = [sum((u[k] * S[k][i] for k in range(len(S))), U3.constant(0)) for i in range(4)]
    return all(c >= 0 for c in f.compose(*L, ctx=U3).to_dict().values())


def check_tree(job):
    p, inv, scale, pat, tree = job; D = 2 * p - 2
    assert all(2 * a + 3 * b + 4 * c <= D for a, b, c in inv)
    B = [E1 ** (D - 2 * a - 3 * b - 4 * c) * E2 ** a * E3 ** b * E4 ** c * Q(s) for (a, b, c), s in zip(inv, scale)]; M = [mean(b) for b in B]
    if any(O[o][3] is None for o in pat): return False, "no domain", 0
    st = [tuple(domain(o) for o in pat)]; leaves = 0
    for node in tree:
        if not st: return False, "tree too long", leaves
        box = st.pop()
        if isinstance(node, list):
            k, i, j = node; S = box[k]
            if not 0 <= i < j < len(S): return False, "bad edge", leaves
            m = tuple((a + b) / 2 for a, b in zip(S[i], S[j]))
            for r in (j, i): st.append(box[:k] + (S[:r] + (m,) + S[r + 1:],) + box[k + 1:])
        elif "order" in node:
            a, b = node["order"]
            if not (a < b and pat[a] == pat[b] and len(box[a]) == 2 and min(v[0] for v in box[a]) > max(v[0] for v in box[b])): return False, "bad ordering", leaves
        else:
            y = node["y"]; leaves += 1
            if len(y) != len(B) or not sum((m * v for m, v in zip(M, y)), fmpq(0)) < 0: return False, "mean not negative", leaves
            f = sum((b * v for b, v in zip(B, y)), X4.constant(0))
            if not all(nonneg(f, S) for S in set(box)): return False, "not nonnegative", leaves
    return (not st), "ok" if not st else "uncovered boxes", leaves


def check(C, procs):
    t0 = time.time(); have = [Counter(d["pattern"]) for d in C["patterns"]]; adm = admissible(C["p"], C["below"])
    miss = [a for a in adm if not any(all(h[o] >= k for o, k in Counter(a).items()) for h in have)]
    with Pool(procs) as P: R = P.map(check_tree, [(C["p"], C["invariants"], C["scale"], d["pattern"], d["tree"]) for d in C["patterns"]], chunksize=1)
    bad = [(d["pattern"], r[1]) for d, r in zip(C["patterns"], R) if not r[0]]; ok = not miss and not bad
    print(f"degree {C['p']}, below {C['below']} nodes: {len(adm)} admissible patterns, {len(miss)} uncovered; {len(R)} trees, {len(bad)} bad; {sum(r[2] for r in R)} polynomials; {time.time() - t0:.0f}s ->",
          "VERIFIED" if ok else f"REJECTED {miss[:2]} {bad[:2]}", flush=True)
    return ok


def selftest(C, procs):
    """damaged certificates must be rejected"""
    rnd = random.Random(1); big = max(range(len(C["patterns"])), key=lambda i: (len(C["patterns"][i]["tree"]) < 100) * len(C["patterns"][i]["tree"])); ok = True
    def dmg(fn):
        D = copy.deepcopy(C); fn(D); return D
    tr = lambda D: D["patterns"][big]["tree"]; leaf = [i for i, n in enumerate(tr(C)) if isinstance(n, dict) and "y" in n]; i = rnd.choice(leaf)
    tests = {"pattern removed": lambda D: D["patterns"].pop(big), "last leaf removed": lambda D: tr(D).pop(), "negated polynomial": lambda D: tr(D)[i].update(y=[-v for v in tr(D)[i]["y"]]),
             "zero polynomial": lambda D: tr(D)[i].update(y=[0] * len(C["invariants"])), "constant lowered": lambda D: tr(D)[i]["y"].__setitem__(C["invariants"].index([0, 0, 0]), tr(D)[i]["y"][C["invariants"].index([0, 0, 0])] - 2 ** 26),
             "claim raised by one orbit": lambda D: D.update(below=C["below"] + 1)}
    if len(leaf) > 1: tests["split replaced by its first leaf"] = lambda D: D["patterns"][big].update(tree=[tr(C)[leaf[0]]])
    for n, fn in tests.items(): print(f"  {n}: ", end=""); ok &= not check(dmg(fn), procs)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cert"); ap.add_argument("--procs", type=int, default=12); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    C = json.load(open(a.cert)); good = check(C, a.procs)
    if a.selftest: s = selftest(C, a.procs); print("selftest", "passed: all damaged certificates rejected" if s else "FAILED"); good &= s
    raise SystemExit(0 if good else 1)
