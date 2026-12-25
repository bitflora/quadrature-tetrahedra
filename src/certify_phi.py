"""Rigorous certificate for the optimized spaces of the free-space elements (F33-F35), or an explicit space on a rule (F37).

Given: a rule proven by certify_freespace.py (true nodes X and weights w inside known balls, exact on P_{2p-2}, S4-invariant,
w > 0) and a float nodal basis Phi_f (n x monomials of degree D, homogeneous; Phi_f = 0 is allowed). Proven: there is an
exact nodal basis Phi* within the reported distance of Phi_f such that U* = span Phi* satisfies
 (N) phi_i(x_j) = delta_ij, so dim U* = n and the nodes are unisolvent;
 (P) sum_i m(x_i) phi_i = m for m in P_p, so P_p in U*;
 (C) phi_i vanishes on every closed face that does not contain x_i: conformity;
 (S) S4-equivariance, so all faces carry the same trace space;
 (A) int(phi_i q) = w_i q(x_i) for q in P_{p-2}.

Construction. (C) holds iff every monomial mu of phi_i has supp(mu) containing supp(x_i); other coefficients are set to 0.
Process the supports s = vertices, edges, faces, cell. Let n_s be the nodes on closed s, Phi_s the coefficients (n_s x
monomials with support exactly s). Given exact lower levels, (P), (N), (A) at level s are
     V^T Phi_s = M      V = P_p|_s at the n_s nodes, M = coefficients of m e1^(D-p) on support s
     Phi_s R = T        R = these monomials at the nodes in open s (cell: also their moments against P_{p-2}),
                        T = delta_ij (cell: w_i q(x_i)) minus the contribution of the lower levels.
They are compatible, V^T T = M R: at a node both sides are m(x_j) minus its lower-support part; for the moments
sum_i w_i m(x_i) q(x_i) = int(m q) because the rule is exact on P_{2p-2}. Hence with G = (V^T V)^-1, H = (R^T R)^-1 R^T
     Phi_1 = Phi_f + V G (M - V^T Phi_f),      Phi* = Phi_1 + (T - Phi_1 R) H
satisfies both exactly: H R = I gives the second, and V^T (T - Phi_1 R) = M R - M R = 0 keeps the first. Only the two Gram
matrices must be invertible, which the arb solves prove for all nodes in the balls. (N), (P), (C), (A) are affine and
S4-stable, so averaging Phi* over S4 gives (S) as well. Everything is evaluated in balls over the true nodes and weights.

As a guard against programming errors, all conditions are evaluated on the final ball matrix: they must contain the exact
value with an error bound below 1e-20.

usage: certify_phi.py NAME [NAME ...] [--procs 5]          results/freespace/best_NAME.json with the matching cert_*.json
       certify_phi.py --rule CERT.json --D 11 --out OUT.json   explicit space on a proven rule, Phi_f = 0
"""
import argparse, glob, hashlib, json, os, time
from itertools import combinations, permutations
from math import factorial, prod
from multiprocessing import Pool
import numpy as np
from flint import arb, arb_mat, fmpq, ctx
from mlcore import monomials
from freespace_search import ORB

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results", "freespace")
S4 = list(permutations(range(4)))


def rule_balls(cert):
    """nodes (4 balls each, structural zeros exact) and weights; order as freespace_opt.nodes"""
    assert cert["proven"] and cert["radius"] == "1e-40"
    u = [arb(s) + arb(0, "2e-40") for s in cert["unknowns"]]                   # 45 printed digits + Krawczyk radius 1e-40
    X, W, k = [], [], 0
    for o in cert["pattern"]:
        nl, idx = ORB[o][2], ORB[o][3]; w, v = u[k], u[k + 1:k + nl]; k += nl; mult = [idx.count(j) for j in range(nl)]
        v = v + [(1 - sum((m * c for m, c in zip(mult, v)), arb(0))) / mult[-1]]; x = [v[i] if i >= 0 else arb(0) for i in idx]
        assert w > 0 and all(x[i] > 0 for i in range(4) if idx[i] >= 0)
        for q in {tuple(idx[i] for i in q): q for q in S4}.values(): X.append([x[i] for i in q]); W.append(w)
    return X, W


def ball(v): return v if isinstance(v, arb) else arb(float(v))


def mean(m): return arb(fmpq(6 * prod(map(factorial, m)), factorial(sum(m) + 3)))
def upper(M): return max((float(abs(v).upper()) for r in M.tolist() for v in r), default=0.0)


def val(x, m):
    v = arb(1)
    for a, b in zip(x, m):
        if b: v = v * a ** b
    return v


def inv_gram(A):
    """(A^T A)^-1 as balls; raises ZeroDivisionError unless invertible for every matrix in the ball"""
    n = A.ncols(); return (A.transpose() * A).solve(arb_mat(n, n, [arb(int(i == j)) for i in range(n) for j in range(n)]), algorithm="precond")


def certify(cert, D, Phi=None, prec=400):
    ctx.prec = prec; t0 = time.time(); p = cert["p"]; X, W = rule_balls(cert); n = len(X); mons = monomials(D, 4); col = {m: k for k, m in enumerate(mons)}
    sup = lambda m: frozenset(i for i in range(4) if m[i]); sX = [frozenset(i for i in range(4) if not x[i].is_zero()) for x in X]
    F = [[arb(0)] * len(mons) for _ in range(n)]; dropped = 0.0
    if Phi is not None:
        for i in range(n):
            for k, m in enumerate(mons):
                if sX[i] <= sup(m): F[i][k] = ball(Phi[i][k])
                else: dropped = max(dropped, abs(float(Phi[i][k])))
    Q = monomials(p - 2, 4); Pp = monomials(p, 4); full = [[arb(0)] * len(mons) for _ in range(n)]
    for d in (1, 2, 3, 4):
        for s in map(frozenset, combinations(range(4), d)):
            I = [i for i in range(n) if sX[i] <= s]; J = [i for i in I if sX[i] == s]
            mu = [m for m in mons if sup(m) == s]; low = [m for m in mons if sup(m) < s]; pm = [m for m in Pp if sup(m) <= s]
            V = arb_mat([[val(X[i], m) for m in pm] for i in I])
            M = arb_mat([[arb(factorial(D - p) // prod(factorial(b - a) for a, b in zip(m, k))) if all(b >= a for a, b in zip(m, k)) else arb(0) for k in mu] for m in pm])
            mom = Q if d == 4 else []
            R = arb_mat([[val(X[j], m) for j in J] + [mean(tuple(a + b for a, b in zip(m, q))) for q in mom] for m in mu]) if J or mom else None
            P0 = arb_mat([[F[i][col[m]] for m in mu] for i in I]); P1 = P0 + V * (inv_gram(V) * (M - V.transpose() * P0))
            if R is not None:
                T = arb_mat([[arb(int(i == j)) for j in J] + [W[i] * val(X[i], q) for q in mom] for i in I])
                if low: T = T - arb_mat([[full[i][col[m]] for m in low] for i in I]) * arb_mat([[val(X[j], m) for j in J] + [mean(tuple(a + b for a, b in zip(m, q))) for q in mom] for m in low])
                P1 = P1 + (T - P1 * R) * (inv_gram(R) * R.transpose())
            for i, r in zip(I, P1.tolist()):
                for m, v in zip(mu, r): full[i][col[m]] = v
    # average over S4
    key = lambda x: tuple(round(float(v.mid()), 9) for v in x); at = {key(x): i for i, x in enumerate(X)}; assert len(at) == n
    avg = [[arb(0)] * len(mons) for _ in range(n)]
    for g in S4:
        cp = [col[tuple(m[k] for k in g)] for m in mons]
        for i in range(n):
            a, b = avg[at[key([X[i][k] for k in g])]], full[i]
            for k, c in enumerate(cp):
                if sX[i] <= sup(mons[k]): a[c] += b[k]
    U = arb_mat([[v / 24 for v in r] for r in avg])
    # guard: evaluate the conditions on the result
    E = arb_mat([[val(x, m) for x in X] for m in mons]); Id = arb_mat([[arb(int(i == j)) for j in range(n)] for i in range(n)])
    tgt = arb_mat([[arb(factorial(D - p) // prod(factorial(b - a) for a, b in zip(m, k))) if all(b >= a for a, b in zip(m, k)) else arb(0) for k in mons] for m in Pp])
    VT = arb_mat([[val(x, m) for x in X] for m in Pp]); Mo = arb_mat([[mean(tuple(a + b for a, b in zip(m, q))) for q in Q] for m in mons])
    res = dict(nodal=upper(U * E - Id), reproduction=upper(VT * U - tgt), accuracy=upper(U * Mo - arb_mat([[W[i] * val(X[i], q) for q in Q] for i in range(n)])))
    Ul = U.tolist(); eq = 0.0
    for g in ((1, 0, 2, 3), (1, 2, 3, 0)):                                      # generators of S4
        cp = [col[tuple(m[k] for k in g)] for m in mons]
        for i in range(n):
            r = Ul[at[key([X[i][k] for k in g])]]; eq = max(eq, max(float(abs(r[c] - v).upper()) for c, v in zip(cp, Ul[i])))
    res["equivariance"] = eq
    out = dict(p=p, n=n, D=D, pattern=cert["pattern"], residual_bounds=res, max_coefficient=upper(U), max_ball_radius=max(float(v.rad()) for r in Ul for v in r))
    if Phi is not None:
        out["max_shift"] = max(float(abs(Ul[i][k] - ball(Phi[i][k])).upper()) for i in range(n) for k in range(len(mons))); out["max_dropped_coefficient"] = dropped
        # sup norm of the change of a nodal function on the tetrahedron: Bernstein coefficients bound it
        bc = [arb(fmpq(prod(map(factorial, m)), factorial(D))) for m in mons]
        out["max_function_shift"] = max(float((abs(Ul[i][k] - ball(Phi[i][k])) * bc[k]).upper()) for i in range(n) for k in range(len(mons)))
    out["proven"] = bool(max(res.values()) < 1e-20); out["seconds"] = round(time.time() - t0, 1)
    return out, U


def job(name):
    f = os.path.join(RES, f"best_{name}.json"); d = json.load(open(f)); best = None
    for c in glob.glob(os.path.join(RES, "cert_*.json")):
        C = json.load(open(c))
        if C["p"] != d["p"] or C["pattern"] != [o[0] for o in d["orbits"]] or C["n"] != d["n"]: continue
        X, W = rule_balls(C); e = max(np.abs(np.array([[float(v.mid()) for v in x] for x in X]) - np.array(d["nodes"])).max(), np.abs(np.array([float(w.mid()) for w in W]) - np.array(d["weights"])).max())
        if best is None or (e, len(c)) < best[:2]: best = (e, len(c), c, C)
    if best is None or best[0] > 1e-11: return name, dict(proven=False, reason=f"no node certificate (closest {best and best[0]})")
    try: r, _ = certify(best[3], 4 + d["kmax"], d["Phi"])
    except ZeroDivisionError: return name, dict(proven=False, reason="Gram matrix not proven invertible")
    r = dict(element=name, rule_certificate=os.path.basename(best[2]), node_shift=float(best[0]), sha256=hashlib.sha256(open(f, "rb").read().replace(b"\r\n", b"\n")).hexdigest(), **r)
    json.dump(r, open(os.path.join(RES, f"certspace_{name}.json"), "w"), indent=1)
    return name, r


def main():
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="*"); a.add_argument("--procs", type=int, default=5); a.add_argument("--rule"); a.add_argument("--D", type=int); a.add_argument("--out"); a = a.parse_args(); ok = True
    if a.rule:
        C = json.load(open(a.rule)); r, U = certify(C, a.D)
        r, U = certify(C, a.D, [[v.mid() for v in x] for x in U.tolist()]); print(r)      # any start is allowed; this one gives tight balls
        if a.out: json.dump(dict(rule_certificate=os.path.basename(a.rule), **r, monomials="mlcore.monomials(D, 4), homogeneous", Phi=[[float(v.mid()) for v in x] for x in U.tolist()]), open(a.out, "w"))
        raise SystemExit(not r["proven"])
    with Pool(a.procs) as P:
        for n, r in P.imap_unordered(job, a.names):
            ok &= r["proven"]; print(n, "PROVEN" if r["proven"] else "NOT PROVEN", {k: v for k, v in r.items() if k in ("reason", "rule_certificate", "node_shift", "residual_bounds", "max_shift", "max_function_shift", "max_dropped_coefficient", "max_coefficient", "seconds")}, flush=True)
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
