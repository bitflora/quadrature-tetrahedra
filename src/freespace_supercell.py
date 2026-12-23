"""Bloch dispersion constant on randomly distorted periodic blocks of m^3 Kuhn cells (F34): no cancellation that relies on
translation symmetry survives here. Prints C = e/kh^(2p) (rms and max over directions and distortions), lambda_max and the cost score.
usage: freespace_supercell.py FILE.jsonl --index 0 --jitter 0,0.15 --kh 1.5,2.25 [--m 2] [--dirs 6] [--seeds 2]"""
import argparse
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from fem_test import kuhn_mesh


def block(el, Sl, m, a, seed):
    n = len(block1(el, Sl, 1, 0, 0, 0.0)[3]) * m ** 3
    for off in (0.0, .137, .311, .479, .713):      # retry if a coordinate sits on a rounding tie and a node is counted twice
        b = block1(el, Sl, m, a, seed, off)
        if len(b[3]) == n: return b
    raise ValueError("node matching failed")


def block1(el, Sl, m, a, seed, off):
    """Per element: dofs in the periodic block, integer block shifts, stiffness; and the lumped mass. Unit cells, h = 1."""
    K = np.array(kuhn_mesh(m)) * m; i = np.round(K).astype(int); D = np.random.default_rng(seed).uniform(-a, a, (m, m, m, 3)) if a else np.zeros((m, m, m, 3))
    T = K + D[i[..., 0] % m, i[..., 1] % m, i[..., 2] % m]; keys = {}; d, sh, Ke, W = [], [], [], []
    for t in T:
        P = np.round(el.X @ t, 9); s = np.floor(P / m + 1e-10).astype(int); can = P - m * s
        d.append([keys.setdefault(tuple(np.round(c * 1e6 + off).astype(np.int64)), len(keys)) for c in can]); sh.append(s * m)
        B = (t[1:] - t[0]).T; dt = abs(np.linalg.det(B)); Bi = np.linalg.inv(B); Ke.append(dt * np.einsum("ab,abij->ij", Bi @ Bi.T, Sl)); W.append(dt / 6 * el.W)
    d = np.array(d); M = np.zeros(len(keys)); np.add.at(M, d, np.array(W)); return d, np.array(sh), np.array(Ke), 1 / np.sqrt(M)


def matrix(blk, th):
    d, sh, Ke, s = blk; c = np.exp(1j * (sh @ th)) * s[d]; n = d.shape[1]
    V = (c.conj()[:, :, None] * Ke * c[:, None, :]).ravel()
    return sp.csc_matrix((V, (np.repeat(d, n, 1).ravel(), np.tile(d, (1, n)).ravel())), shape=(len(s), len(s)))


def constant(el, Sl, p, kh, a, m=2, nd=6, seeds=2):
    out = {k: [] for k in kh}; top = 0; rng = np.random.default_rng(3); dirs = []
    # near all four cube diagonals in turn (the folded branch k + 2 pi/m must stay above k)
    while len(dirs) < nd:
        v = np.array([(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)][len(dirs) % 4]) + rng.uniform(-.45, .45, 3); v /= np.linalg.norm(v)
        if np.abs(v).max() * max(kh) < .9 * np.pi / m: dirs.append(v)
    for s in range(seeds if a else 1):
        blk = block(el, Sl, m, a, s + 1); top = max(top, spla.eigsh(matrix(blk, np.zeros(3)), k=1, which="LA", return_eigenvectors=False, tol=1e-4)[0])
        for k in kh:
            for v in dirs:
                w = spla.eigsh(matrix(blk, k * v), k=1, sigma=k * k - .05, which="LM", return_eigenvectors=False)[0]; out[k].append((w / k ** 2 - 1) / k ** (2 * p))
    return top, {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    from freespace_mesh import pick, stiffness
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--index", type=int, default=0); ap.add_argument("--pattern"); ap.add_argument("--jitter", default="0,0.15"); ap.add_argument("--kh", default="1.5,2.25")
    ap.add_argument("--m", type=int, default=2); ap.add_argument("--dirs", type=int, default=6); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--name", default=""); a = ap.parse_args()
    r = pick(a.file, a.index, a.pattern); el, Sl, _ = stiffness(r); p = r["p"]
    for j in map(float, a.jitter.split(",")):
        top, o = constant(el, Sl, p, tuple(map(float, a.kh.split(","))), j, a.m, a.dirs, a.seeds)
        print(f"{a.name:10s} n {el.n} jitter {j:g} lmax {top:.0f} | " + " | ".join(f"kh {k:g} C rms {np.sqrt((v ** 2).mean()):.2e} max {np.abs(v).max():.2e} min {v.min():.1e} score {6 * el.n ** 2 * top ** .5 * np.sqrt((v ** 2).mean()) ** (2 / p):.0f}" for k, v in o.items()), flush=True)
