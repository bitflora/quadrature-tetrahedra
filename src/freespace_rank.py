"""Rank node patterns of freespace_search.py by optimized cost: per pattern, score the minimum-energy space of the
first --pool solutions, then optimize the space of the best --keep of them. Shardable (--shard i/m)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, time
from multiprocessing import Pool
import numpy as np
from freespace_opt import Mono, Element, scores, one, fmt


def work(a):
    r, p, kmax, ks, pool, keep, iters = a
    T = Mono(p, kmax); c = []
    for s in r["sols"][:pool]:
        try:
            el = Element(T, s["orbits"]); npar = el.perturbations(); el.mesh(); q = scores(el, np.zeros(npar), ks)
            c.append((q["lmax"], s["orbits"]))
        except (AssertionError, np.linalg.LinAlgError, KeyError):
            pass
    c.sort(key=lambda t: t[0]); best = None
    for _, o in c[:keep]:
        q = one((p, kmax, ks, o, iters, False))[0]
        if "error" not in q and (best is None or cost(q) < cost(best)): best = q
    if best: best["pattern"] = r["pattern"]
    return best


def cost(q):
    return max(q["opt"]["s_n2"].values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rules", nargs="+"); ap.add_argument("--p", type=int); ap.add_argument("--kmax", type=int); ap.add_argument("--ks", default="1.5,2")
    ap.add_argument("--pool", type=int, default=8); ap.add_argument("--keep", type=int, default=1); ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--nmin", type=int, default=0); ap.add_argument("--nmax", type=int, default=999); ap.add_argument("--edge"); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--out")
    a = ap.parse_args(); ks = tuple(float(k) for k in a.ks.split(","))
    R = [json.loads(l) for f in a.rules for l in open(f)]
    R = [r for r in R if a.nmin <= r["n"] <= a.nmax and (a.edge is None or sum(o[0] == "E" and (1 if o == "Em" else 2) for o in r["pattern"]) == int(a.edge))]
    R.sort(key=lambda r: r["n"]); Mono(a.p, a.kmax); f = open(a.out, "a") if a.out else None
    with Pool(a.workers) as P:
        for q in P.imap_unordered(work, [(r, a.p, a.kmax, ks, a.pool, a.keep, a.iters) for r in R], chunksize=1):
            if not q: continue
            print(q["n"], " ".join(q["pattern"][1:]), "npar", q["npar"], "start", "%.3g" % max(q["start"]["s_n2"].values()), "|", fmt(q["opt"]), f"{q['seconds']:.0f}s", flush=True)
            if f: f.write(json.dumps(q) + "\n"); f.flush()
