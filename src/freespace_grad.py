"""Quasi-Newton joint optimization of nodes and space for freespace elements (F34).

F(t) = min_z f(t, z) over the rule's solution manifold {t : rule exact on P_{2p-2}}. At a space optimum the envelope
theorem gives dF/dt = d/dt f(t, fit(Phi)) with Phi held fixed, so a node gradient costs one element build and one
objective call per tangent direction (no re-optimization). BFGS on the manifold with a backtracking line search.
usage: freespace_grad.py FILE.jsonl [...] --p 5 --kmax 7 --top 8 --seconds 100 --out OUT.jsonl"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from multiprocessing import Pool
import numpy as np
from freespace_search import resjac, quality
from freespace_opt import Mono, Element, scores, DIRS
from freespace_joint import State, to_par, show, E_


def project(pat, t, d):
    """Gauss-Newton projection onto the rule manifold (minimum-norm steps); None if it does not converge."""
    t = t.copy()
    for i in range(12):
        R, J = resjac(pat, t[None], d); r = np.linalg.norm(R)
        if not np.isfinite(r) or r > 1: return None
        if r < 2e-12: return t
        t -= np.linalg.lstsq(J[0], R[0], rcond=1e-11)[0]
    return t if np.linalg.norm(resjac(pat, t[None], d)[0]) < 5e-12 else None


def tangent(pat, t, d, N0=None):
    J = resjac(pat, t[None], d)[1][0]; u, s, vt = np.linalg.svd(J); N = vt[int((s > 1e-9 * s[0]).sum()):]
    if N0 is not None and len(N0) == len(N):   # transported frame: closest to the previous one
        a, _, b = np.linalg.svd(N0 @ N.T); N = a @ b @ N
    return N


def frozen(T, S, t, q=60):
    """f at rule t with the space carried over from S.Phi (nearest valid space) and not optimized."""
    el = Element(T, quality(S.pat, t)[3], check=False); el.mesh(); el.warm = dict(S.el.warm); Phi = el.transport(S.Phi)
    return el.objective(None, [(k, el.gather(k * d)) for k in S.ks for d in DIRS], S.ks, q, Ke=Phi @ T.SK @ Phi.T)


def grad(T, S, N, d, h=1e-3):
    """Central differences; the step is large because eigenvalue roundoff leaves about 1e-5 of noise in f."""
    return np.array([(frozen(T, S, project(S.pat, S.t + h * v, d)) - frozen(T, S, project(S.pat, S.t - h * v, d))) / (2 * h) for v in N])


ON_STEP = None    # called with (T, S, number of steps, |g|) after every accepted step (checkpointing)


def run(T, S, seconds, inner=40, tol=2e-4, verbose=False, floor=(5e-3, 5e-3)):
    d = 2 * T.p - 2; t0 = time.time(); N = tangent(S.pat, S.t, d); H = None; g = None; hist = [S.f]; stall = 0; step = .1
    if not len(N): S.refine(400); return S, hist, 0.0
    S.refine(3 * inner)
    while time.time() - t0 < seconds:
        if g is None: g = grad(T, S, N, d)
        if H is None: H = np.eye(len(N)) * step / max(np.linalg.norm(g), 1e-9)
        dz = -H @ g
        if g @ dz > -1e-12: H = None; stall += 1; dz = -g * step / np.linalg.norm(g)
        dz *= min(1, .6 / np.linalg.norm(dz)); a = 1.0; new = None
        while a > 2e-3 and time.time() - t0 < seconds:
            t = project(S.pat, S.t + a * dz @ N, d)
            if t is not None:
                try: new = State(T, S.pat, t, S.ks, S.Phi, inner, floor)
                except E_: new = None
                if new is not None and new.f < S.f + 1e-4 * a * (g @ dz): break
            new = None; a *= .35
        if verbose: print(f"{time.time() - t0:.0f}s f {S.f:.4f} |g| {np.linalg.norm(g):.3f} a {a:.3f} -> {new.f if new else None}", flush=True)
        if new is None:
            S.refine(3 * inner); g = None; stall += 1; step = max(step * .3, 1e-3)
            if stall % 2 == 0: H = None   # first failure: keep the metric, better space
            if stall > 3: break
            continue
        N1 = tangent(S.pat, new.t, d, N); s = N1 @ (new.t - S.t)
        old, S = S, new; gn = grad(T, S, N1, d); y = gn - g; sy = s @ y
        if H is not None and sy > 1e-8 * np.linalg.norm(s) * np.linalg.norm(y):
            r = 1 / sy; I = np.eye(len(s)); H = (I - r * np.outer(s, y)) @ H @ (I - r * np.outer(y, s)) + r * np.outer(s, s)
        N = N1; g = gn; hist.append(S.f)
        if ON_STEP: ON_STEP(T, S, len(hist), float(np.linalg.norm(g)))
        if len(hist) > 6 and hist[-6] - hist[-1] < tol * 5: S.refine(4 * inner); stall += 1; H = None; g = None
        if stall > 3: break
    S.refine(3 * inner); hist.append(S.f)
    return S, hist, float(np.linalg.norm(g)) if g is not None else 0.0


def pack(T, S, ks, ev, g):
    return dict(n=S.el.n, p=T.p, kmax=T.D - 4, pattern=S.pat, npar=S.el.nb, f=float(S.f), evals=ev, sigma=g, opt=scores(S.el, S.z, ks), check=S.el.check(S.Phi),
                q=quality(S.pat, S.t)[:3], orbits=S.orbits, sF=S.el.sF, sC=S.el.sC, Phi=S.Phi.tolist())


def lift(r, T):
    """Coefficients of r's basis in T's (higher) homogeneous degree."""
    Ph = np.array(r["Phi"])
    if r["kmax"] == T.D - 4: return Ph
    if r["kmax"] > T.D - 4: return None
    from spaceopt import homog_vec
    return Ph @ np.array([homog_vec(m, T.D, T.col) for m in Mono(r["p"], r["kmax"]).mons])


def work(a):
    r, kmax, ks, seconds, verbose, rule, inner, jit, seed = a; T = Mono(r["p"], kmax, rule); pat = tuple(r["pattern"])
    if "sols" in r:   # freespace_search.py line: keep the best rule after a short space optimization
        L = []
        for q in r["sols"][:6]:
            try: L.append(State(T, pat, to_par(q["orbits"]), ks, None, 15))
            except E_: pass
        if not L: return None
        S = min(L, key=lambda s: s.f); r = dict(r, orbits=S.orbits, kmax=kmax, Phi=S.Phi)
    try:
        S = State(T, pat, to_par(r["orbits"]), ks, lift(r, T), 10)
        if jit:   # displaced start
            rng = np.random.default_rng(seed); N = tangent(pat, S.t, 2 * T.p - 2)
            for _ in range(20):
                t = project(pat, S.t + jit * (rng.normal(size=len(N)) @ N) / np.sqrt(len(N)), 2 * T.p - 2)
                try: S = State(T, pat, t, ks, S.Phi, 60, (1e-2, 1e-2)); break
                except (TypeError,) + E_: pass
    except E_ as e: return None
    f0 = S.f; S, hist, g = run(T, S, seconds, inner, verbose=verbose)
    out = pack(T, S, ks, len(hist), g); out["f0"] = f0; out["rule"] = rule; return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--p", type=int, required=True); ap.add_argument("--kmax", type=int, required=True)
    ap.add_argument("--ks", default="1.5,2"); ap.add_argument("--seconds", type=float, default=100); ap.add_argument("--top", type=int, default=8); ap.add_argument("--per", type=int, default=1)
    ap.add_argument("--pattern"); ap.add_argument("--nmin", type=int, default=0); ap.add_argument("--nmax", type=int, default=999); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--inner", type=int, default=40); ap.add_argument("--jitter", type=float, default=0.3); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--face", type=int, default=0, help="minimum interior nodes per face"); ap.add_argument("--edge", type=int); ap.add_argument("--skip", nargs="*", default=[], help="outputs whose patterns are left out"); ap.add_argument("--rule", help="stiffness rule used in the objective and as a C8 constraint"); ap.add_argument("--out"); ap.add_argument("-v", action="store_true"); a = ap.parse_args(); ks = tuple(map(float, a.ks.split(","))); assert max(ks) < 3.1, "kh >= pi: aliased branch"
    R = [json.loads(l) for f in a.files for l in open(f)]
    for r in R:
        if "sols" in r: r.update(kmax=a.kmax, f=0.0)
    nf = lambda q: sum({"F1": 1, "F3": 3, "F6": 6}.get(o, 0) for o in q); ne = lambda q: sum({"Em": 1, "Ep": 2}.get(o, 0) for o in q)
    R = [r for r in R if nf(r["pattern"]) >= a.face and (a.edge is None or ne(r["pattern"]) == a.edge) and r["p"] == a.p and r["kmax"] <= a.kmax and a.nmin <= r["n"] <= a.nmax and (not a.pattern or " ".join(r["pattern"][1:]) == a.pattern)]
    done = {tuple(json.loads(l)["pattern"]) for f in a.skip for l in open(f)}; R = [r for r in R if tuple(r["pattern"]) not in done]
    R.sort(key=lambda r: r["f"] + 2 * np.log(r["n"])); by = {}
    for r in R: by.setdefault(tuple(r["pattern"]), []).append(r)
    L = [(r, a.kmax, ks, a.seconds, a.v, a.rule, a.inner, a.jitter * (j > 0), a.seed + j) for rs in list(by.values())[:a.top] for r in rs[:a.per] for j in range(a.repeat)]; Mono(a.p, a.kmax); out = []
    with Pool(min(a.workers, len(L))) as P:
        for q in P.imap_unordered(work, L, chunksize=1):
            if q:
                out.append(q); print(f"{q['f0']:.3f} ->", *([f"null {q['check'].get('spurious', 0):.1e}"] if q['rule'] else []), show(q), flush=True)
                if a.out:
                    with open(a.out, "a") as f: f.write(json.dumps(q) + "\n")
