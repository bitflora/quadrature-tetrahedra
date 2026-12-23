"""Joint optimization of nodes (along the rule's solution family) and space for freespace elements (F33).

(1+1)-ES in the null space of the rule equations, each trial projected back by Levenberg-Marquardt; the space is
warm-started by energy projection of the parent's space and re-optimized by a few L-BFGS steps.
usage: freespace_joint.py RULES.jsonl --p 4 --kmax 5 --seconds 50 [--nmin --nmax --edge --pattern] --out FILE.jsonl
       freespace_joint.py --resume FILE.jsonl --top 6 ...   (continue the best lines of an earlier output)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from freespace_search import ORB, lm, resjac, quality, reps, unpack
from freespace_opt import Mono, Element, scores, fmt, DIRS
E_ = (AssertionError, np.linalg.LinAlgError, KeyError, ValueError)


def to_par(orbits):
    z = []
    for o, w, x in orbits:
        idx, nl = ORB[o][3], ORB[o][2]
        c = [x[idx.index(j)] for j in range(nl)]
        z += [np.sqrt(w * ORB[o][1])] + [np.log(v / c[-1]) for v in c[:-1]]
    return np.array(z)


def project(pat, t, d):
    for S in lm(pat, t[None].copy(), d, iters=50):
        if len(S): return S[0]
    return None


class State:
    def __init__(self, T, pat, t, ks, Phi=None, iters=15, floor=(5e-3, 5e-3)):
        self.t, self.pat = t, pat
        mw, mb, md, orb = quality(pat, t)
        assert mw > floor[0] and mb > floor[1] and md > 0.01
        self.orbits = orb; el = Element(T, orb); npar = el.perturbations(); el.mesh()
        z = np.zeros(npar)
        if Phi is not None and npar:
            z = el.fit(Phi)  # rows of Phi follow the node order of nodes(orbits)
        self.Ck = [(k, el.gather(k * d)) for k in ks for d in DIRS]; self.el = el; self.ks = ks
        self.z = z; self.refine(iters)

    def refine(self, iters, q=60):
        if len(self.z) and os.environ.get("FS_NEWTON"):
            from freespace_newton import newton
            self.z, self.f, self.gz, self.delta = newton(self.el, self.z, self.Ck, self.ks, max(3, iters // 8), q)
        elif len(self.z):
            r = minimize(self.el.objective, self.z, args=(self.Ck, self.ks, q), jac=True, method="L-BFGS-B", options=dict(maxiter=iters, maxcor=30, maxfun=2 * iters))
            self.z = r.x; self.f = r.fun
        else:
            self.f = self.el.objective(self.z, self.Ck, self.ks, q)[0]
        self.Phi = self.el.phi(self.z)


def work(a):
    pat, starts, p, kmax, ks, seconds, seed, nstart = a
    T = Mono(p, kmax); t0 = time.time(); rng = np.random.default_rng(seed); d = 2 * p - 2
    S = []
    for orb, Phi in starts:
        try: S.append(State(T, pat, to_par(orb), ks, Phi, 0 if Phi is None else 5))
        except E_: pass
        if time.time() - t0 > seconds * .25: break
    if not S: return None
    S.sort(key=lambda s: s.f); S = S[:nstart]; sig = [0.15] * len(S)
    for s in S: s.refine(30)
    ev = 0
    while time.time() - t0 < seconds:
        # successive elimination of the starts
        if len(S) > 1 and time.time() - t0 > seconds * (.3 + .5 * (1 - (len(S) - 1) / nstart)):
            i = int(np.argmax([s.f for s in S])); S.pop(i); sig.pop(i)
        i = ev % len(S); s = S[i]; ev += 1
        J = resjac(pat, s.t[None], d)[1][0]; u, sv, vt = np.linalg.svd(J); N = vt[int((sv > 1e-9 * sv[0]).sum()):]
        if not len(N): s.refine(40); continue
        t = project(pat, s.t + sig[i] * (rng.normal(size=len(N)) @ N) / np.sqrt(len(N)), d); new = None
        if t is not None:
            try: new = State(T, pat, t, ks, s.Phi, 12)
            except E_: pass
        if new is not None and new.f < s.f:
            S[i] = new; sig[i] = min(sig[i] * 1.6, .6)
        else:
            sig[i] = max(sig[i] * .85, 1e-4)
            if ev % 6 == 0: s.refine(12)
    s = min(S, key=lambda s: s.f); s.refine(60)
    return dict(n=s.el.n, p=p, kmax=kmax, pattern=pat, npar=s.el.nb, f=float(s.f), evals=ev, sigma=sig[0], opt=scores(s.el, s.z, ks), check=s.el.check(s.Phi),
                q=quality(pat, s.t)[:3], orbits=s.orbits, sF=s.el.sF, sC=s.el.sC, Phi=s.Phi.tolist())


def show(q):
    return f"{q['n']} {' '.join(q['pattern'][1:])} npar {q['npar']} f {q['f']:.3f} | {fmt(q['opt'])} | minw*n {q['q'][0]:.3f} minb {q['q'][1]:.3f} ev {q['evals']} sig {q['sigma']:.1e} err {max(q['check'].values()):.0e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rules", nargs="*"); ap.add_argument("--resume"); ap.add_argument("--top", type=int, default=6); ap.add_argument("--p", type=int); ap.add_argument("--kmax", type=int)
    ap.add_argument("--ks", default="1.5,2"); ap.add_argument("--seconds", type=float, default=50); ap.add_argument("--nstart", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nmin", type=int, default=0); ap.add_argument("--nmax", type=int, default=999); ap.add_argument("--edge", type=int); ap.add_argument("--pattern"); ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--faces", help="comma list of face orbit strings to keep, e.g. F1F3F3,F3F3"); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--out"); ap.add_argument("--show", type=int, default=15)
    a = ap.parse_args(); ks = tuple(float(k) for k in a.ks.split(",")); L = []
    if a.resume:
        R = [json.loads(l) for l in open(a.resume)]; R.sort(key=lambda r: r["f"] + 2 * np.log(r["n"])); seen = {}
        for r in R:
            if a.nmin <= r["n"] <= a.nmax and (a.pattern is None or " ".join(r["pattern"][1:]) == a.pattern): seen.setdefault(tuple(r["pattern"]), r)
        for r in list(seen.values())[:a.top]:
            Phi = np.array(r["Phi"]) if r["kmax"] == a.kmax else None
            if Phi is None:  # re-homogenize to the new degree
                o, T = Mono(r["p"], r["kmax"]), Mono(a.p, a.kmax); Ph = np.array(r["Phi"]); from spaceopt import homog_vec
                Phi = Ph @ np.array([homog_vec(m, T.D, T.col) for m in o.mons])
            L += [(tuple(r["pattern"]), [(r["orbits"], Phi)], a.p, a.kmax, ks, a.seconds, a.seed + j, 1) for j in range(a.repeat)]
    for f in a.rules:
        for l in open(f):
            r = json.loads(l); q = r["pattern"]; ne = sum((o == "Em") + 2 * (o == "Ep") for o in q); fs = "".join(o for o in q if o[0] == "F")
            if a.nmin <= r["n"] <= a.nmax and (a.edge is None or ne == a.edge) and (a.pattern is None or " ".join(q[1:]) == a.pattern) and (a.faces is None or fs in a.faces.split(",")):
                L.append((tuple(q), [(s["orbits"], None) for s in r["sols"]], a.p, a.kmax, ks, a.seconds, a.seed, a.nstart))
    Mono(a.p, a.kmax); print(len(L), "jobs", flush=True); out = []; f = open(a.out, "a") if a.out else None
    with Pool(a.workers) as P:
        for q in P.imap_unordered(work, L, chunksize=1):
            if q:
                out.append(q)
                if f: f.write(json.dumps(q) + "\n"); f.flush()
    out.sort(key=lambda q: q["f"])
    for q in out[:a.show]: print(show(q), flush=True)
