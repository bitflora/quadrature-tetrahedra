"""Mesh test (cost_compare.py's eigenproblem and cost model) of elements written by freespace_joint.py.
usage: freespace_mesh.py FILE.jsonl --index 0 --N 2,3,4 --out cost.json     (index in order of increasing objective)"""
import argparse, json
import numpy as np
from cost_compare import assemble_sparse, spectrum
from freespace_opt import Mono, Element


def pick(path, index, pattern=None):
    R = [json.loads(l) for l in open(path)]
    if pattern: R = [r for r in R if " ".join(r["pattern"][1:]) == pattern]
    R.sort(key=lambda r: r["f"] + 2 * np.log(r["n"])); return R[index]


def stiffness(r):
    T = Mono(r["p"], r["kmax"], r.get("rule")); el = Element(T, r["orbits"]); Phi = np.array(r["Phi"])
    Phi = (T.P.T @ np.linalg.lstsq(el.MX @ T.P.T, np.eye(el.n), rcond=1e-11)[0]).T + el.Q @ (el.Q.T @ Phi)  # P_p part exact to roundoff
    return el, np.einsum("ik,abkl,jl->abij", Phi, T.S, Phi, optimize=True), Phi


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--index", type=int, default=0); ap.add_argument("--pattern"); ap.add_argument("--N", default="2,3,4")
    ap.add_argument("--hp", action="store_true", help="double-double Ritz refinement (mesh_hp.py)"); ap.add_argument("--name"); ap.add_argument("--out"); a = ap.parse_args()
    r = pick(a.file, a.index, a.pattern); el, Sl, _ = stiffness(r); rows = []
    ex = np.sort([np.pi ** 2 * (i * i + j * j + k * k) for i in range(1, 12) for j in range(1, 12) for k in range(1, 12)])[:11]
    for N in map(int, a.N.split(",")):
        if a.hp:
            from mesh_hp import refined
            import os
            rows.append(refined(el.X, el.W, Sl, N, a.name or f"ML{r['p']}n{el.n}", os.path.basename(r.get("rule") or "exact"))); print(json.dumps({k: v for k, v in rows[-1].items() if not isinstance(v, list)}), flush=True); continue
        K, M, nd = assemble_sparse(N, el.X, el.W, Sl); low, top = spectrum(K, M, 11, "lanczos")
        err = float(np.abs(low / ex - 1).max()); w = 6 * N ** 3 * el.n ** 2
        rows.append(dict(element=a.name or f"ML{r['p']}n{el.n}", rule=r.get("rule") or "exact", N=N, dofs=nd, rel_error=err, modes=11, lambda_max=float(top), work_per_step=w, cost=float(w * top ** .5)))
        print(json.dumps(rows[-1]), flush=True)
    if a.out: json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
