"""Do optimized elements keep their advantage off the regular mesh? Unit-cube Dirichlet eigenvalues (11 modes) on
 regular    the Kuhn mesh used by every other test
 mirrored   Kuhn cells reflected in alternating directions (another structured mesh of the same tetrahedra)
 jitterX    Kuhn mesh with vertices moved at random by up to X h per axis (boundary vertices stay on the boundary)
usage: freespace_irregular.py FILE.jsonl --index 0 --N 3,4 --meshes regular,mirrored,jitter0.1,jitter0.2 --name NAME --out OUT.json"""
import argparse, json, os
import numpy as np
import cost_compare
from fem_test import kuhn_mesh
from freespace_mesh import pick, stiffness


def tets(N, kind, seed=1):
    K = np.array(kuhn_mesh(N)); h = 1 / N
    if kind == "regular": return K
    if kind == "mirrored":
        c = np.floor(K.mean(1) * N + 1e-9); odd = (c % 2)[:, None, :]; o = c[:, None, :] * h
        return np.where(odd > 0, 2 * o + h - K, K)
    a = float(kind.replace("jitter", "")); rng = np.random.default_rng([seed, N]); D = rng.uniform(-a * h, a * h, (N + 1, N + 1, N + 1, 3))
    for ax in range(3):
        for e in (0, N): D[(slice(None),) * ax + (e,) + (slice(None),) * (2 - ax) + (ax,)] = 0
    i = np.round(K * N).astype(int); return K + D[i[..., 0], i[..., 1], i[..., 2]]


def run(el, Sl, N, kind, seed=1):
    T = tets(N, kind, seed); vol = np.linalg.det(T[:, 1:] - T[:, :1]) / 6; assert abs(np.abs(vol).sum() - 1) < 1e-10
    cost_compare.kuhn_mesh = lambda n: list(T)
    K, M, nd = cost_compare.assemble_sparse(N, el.X, el.W, Sl); low, top = cost_compare.spectrum(K, M, 11, "lanczos")
    ex = np.sort([np.pi ** 2 * (i * i + j * j + k * k) for i in range(1, 12) for j in range(1, 12) for k in range(1, 12)])[:11]
    return dict(mesh=kind, seed=seed, N=N, dofs=nd, rel_error=float(np.abs(low / ex - 1).max()), rms_error=float(np.sqrt(((low / ex - 1) ** 2).mean())), lambda_max=float(top), cost=float(6 * N ** 3 * el.n ** 2 * top ** .5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--index", type=int, default=0); ap.add_argument("--pattern"); ap.add_argument("--N", default="3,4")
    ap.add_argument("--meshes", default="regular,mirrored,jitter0.1,jitter0.2"); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--name"); ap.add_argument("--out"); a = ap.parse_args()
    r = pick(a.file, a.index, a.pattern); el, Sl, _ = stiffness(r); rows = []
    for N in map(int, a.N.split(",")):
        for k in a.meshes.split(","):
            rows.append(dict(element=a.name, n=el.n, **run(el, Sl, N, k, a.seed))); x = rows[-1]; print(f"{a.name:10s} N {N} {k:10s} err {x['rel_error']:.2e} rms {x['rms_error']:.2e} lmax h2 {x['lambda_max'] / N ** 2:.0f} cost {x['cost']:.3g}", flush=True)
    if a.out: json.dump(rows, open(a.out, "w"), indent=1)
