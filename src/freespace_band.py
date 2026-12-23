"""Dispersion constant C(kh) = max |e|/kh^(2p) over held-out random directions, and score 6 n^2 sqrt(lmax) C^(2/p), over a kh band.
usage: freespace_band.py FILE.jsonl [...] [--best 5] [--kh 1,1.5,2,2.5,3] [--dirs 40]"""
import argparse, json
import numpy as np
from freespace_opt import Mono, Element


def band(r, kh, nd=40, seed=99):
    T = Mono(r["p"], r["kmax"], r.get("rule")); el = Element(T, r["orbits"], check=False); el.mesh(); Phi = np.array(r["Phi"]); p = T.p
    Phi = (T.P.T @ np.linalg.lstsq(el.MX @ T.P.T, np.eye(el.n), rcond=1e-11)[0]).T + el.Q @ (el.Q.T @ Phi)
    Ke = Phi @ T.SK @ Phi.T; rng = np.random.default_rng(seed); d = rng.normal(size=(nd, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    from scipy.linalg import eigh
    lam = lambda th: np.linalg.eigvalsh(el.ops(Ke, el.gather(th)))[-1]
    corner = max(lam(np.pi * np.array(t)) for t in np.ndindex(2, 2, 2)); rnd = max(lam(rng.uniform(-np.pi, np.pi, 3)) for _ in range(12)); L = max(corner, rnd); out = {}
    for k in kh:
        e = np.array([eigh(el.ops(Ke, el.gather(k * v)), eigvals_only=True, subset_by_index=[0, 0])[0] / k ** 2 - 1 for v in d]); C = np.abs(e).max() / k ** (2 * p)
        out[k] = (float(C), float(6 * el.n ** 2 * L ** .5 * C ** (2 / p)), float(e.min() / k ** (2 * p)))
    return dict(corner=float(corner), random=float(rnd), band=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--best", type=int, default=3); ap.add_argument("--kh", default="1,1.5,2,2.5,3"); ap.add_argument("--dirs", type=int, default=40); a = ap.parse_args()
    R = [json.loads(l) for f in a.files for l in open(f)]; R.sort(key=lambda r: r["f"] + 2 * np.log(r["n"]))
    for r in R[:a.best]:
        b = band(r, tuple(map(float, a.kh.split(","))), a.dirs)
        print(r["n"], " ".join(r["pattern"][1:]), "k", r["kmax"], (r.get("rule") or "exact")[-20:], f"f {r['f']:.3f} lmax {b['corner']:.0f} (random theta {b['random']:.0f}) min w*n {r['q'][0]:.3f} minb {r['q'][1]:.3f} |",
              " ".join(f"kh {k:g}: {c:.2e} {s:.0f}" + ("" if m < -.98 * c else " (sign +)") for k, (c, s, m) in b["band"].items()), flush=True)
