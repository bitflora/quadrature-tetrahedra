"""Why a cube test can flatter an element (F35): a Dirichlet cube mode (a, b, c) superposes the waves (+-a, +-b, +-c), so its
error is close to the SIGNED mean of the interior dispersion error over those four directions. Prints that prediction per mode,
the mean of |error| over the same directions, and max over modes. N = cube cells per side.
usage: freespace_cubepredict.py FILE.jsonl --N 6 --jitter 0.1 --name NAME [--seeds 3]"""
import argparse
import numpy as np, scipy.sparse.linalg as spla
from freespace_mesh import pick, stiffness
from freespace_supercell import block, matrix
MODES = [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 1), (2, 1, 2), (1, 2, 2), (2, 2, 2)]   # the (3,1,1) group needs a bigger block

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--N", type=int, default=6); ap.add_argument("--jitter", type=float, default=.1); ap.add_argument("--name", default=""); ap.add_argument("--seeds", type=int, default=3); a = ap.parse_args()
    el, Sl, _ = stiffness(pick(a.file, 0, None)); E = np.zeros((a.seeds if a.jitter else 1, len(MODES), 4))
    for s in range(len(E)):
        b = block(el, Sl, 2, a.jitter, 100 + s)
        for i, m in enumerate(MODES):
            for j, sg in enumerate(((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1))):
                k = np.pi / a.N * np.array(m) * sg; k2 = k @ k; E[s, i, j] = spla.eigsh(matrix(b, k), k=1, sigma=k2 - .03, which="LM", return_eigenvectors=False)[0] / k2 - 1
    sig = E.mean((0, 2)); ab = np.abs(E).mean((0, 2))
    print(f"{a.name:8s} N {a.N} jitter {a.jitter:g} | signed-mean max {np.abs(sig).max():.2e} rms {np.sqrt((sig ** 2).mean()):.2e} | mean-abs max {ab.max():.2e} | (2,2,2) per direction " + " ".join(f"{v:.1e}" for v in E[:, -1].mean(0)), flush=True)
