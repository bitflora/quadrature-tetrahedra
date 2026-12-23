"""Rewrite an element + spaceopt space as a freespace_joint.py line (start for freespace_grad.py).
usage: freespace_import.py ELEMENT.json SPACE.json --p 4 --kmax 5 --out FILE.jsonl [--rule RULE.json]"""
import argparse, json
import numpy as np
from freespace_opt import Mono, Element, scores, nodes
from freespace_joint import to_par
from freespace_search import quality, ORB
KS = (2.0, 2.75)
MAP = {"V": "V", "E2": "Em", "E": "Ep", "F3": "F1", "F": "F3", "F6": "F6", "C": "I1", "I4": "I4", "I6": "I6", "I12": "I12", "I24": "I24"}


def orbits_of(e):
    names = [MAP[o] for o, k in e["pattern"] for _ in range(k)]; out = []
    for o, x, w in zip(names, e["orbit_representatives_barycentric"], e["weights_per_node"]):
        idx = ORB[o][3]; x = [v for v in x]; cls = {}
        nz = sorted([v for v in x if v > 1e-13]); groups = []
        for v in nz:
            if groups and abs(groups[-1][0] - v) < 1e-9: groups[-1].append(v)
            else: groups.append([v])
        cnt = [idx.count(j) for j in range(ORB[o][2])]; groups.sort(key=len)
        val = {}
        for j in sorted(range(len(cnt)), key=lambda j: cnt[j]):
            g = next(g for g in groups if len(g) == cnt[j]); groups.remove(g); val[j] = g[0]
        out.append([o, w, [val[i] if i >= 0 else 0.0 for i in idx]])
    key = list(ORB); return sorted(out, key=lambda t: key.index(t[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("element"); ap.add_argument("space"); ap.add_argument("--p", type=int); ap.add_argument("--kmax", type=int); ap.add_argument("--rule"); ap.add_argument("--out"); a = ap.parse_args()
    orb = orbits_of(json.load(open(a.element))); sp = json.load(open(a.space)); T = Mono(a.p, a.kmax, a.rule); D0 = sp["D"]
    from spaceopt import homog_vec
    U = np.array(sp["space_rows_homog_D"]) @ np.array([homog_vec(tuple(m), T.D, T.col) for m in sp["monomials"]])
    el = Element(T, orb); npar = el.perturbations(); el.mesh()
    # nodal basis of the space: rows C U with C U(x_i) = I
    Phi = np.linalg.solve((U @ el.MX.T), np.eye(el.n)).T.T if False else np.linalg.inv(U @ el.MX.T).T.T @ U
    print("n", el.n, "direct check", {k: f"{v:.1e}" for k, v in el.check(Phi).items()})
    z = el.fit(Phi); P2 = el.phi(z); print("fit distance", np.abs(P2 - Phi).max() / np.abs(Phi).max()); s = scores(el, z, KS); print(s)
    Ck = [(k, el.gather(k * d)) for k in KS for d in __import__("freespace_opt").DIRS]; f = el.objective(z, Ck, KS, 60)[0]
    pat = tuple(o[0] for o in orb)
    open(a.out, "w").write(json.dumps(dict(rule=a.rule, n=el.n, p=a.p, kmax=a.kmax, pattern=pat, npar=el.nb, f=float(f), opt=s, check=el.check(P2), orbits=orb, Phi=P2.tolist(), q=quality(pat, to_par(orb))[:3])) + "\n")
