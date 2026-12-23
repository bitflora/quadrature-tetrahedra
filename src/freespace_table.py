"""F34 cost at equal error from the mesh files (log-log interpolation, * = extrapolated from the two nearest meshes)."""
import glob, json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); F = os.path.join(R, "freespace")
ERR = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 3e-9, 1e-9, 3e-10]


def cost(c, e):
    c = sorted(c); x = np.log([q[1] for q in c]); y = np.log([q[2] for q in c]); t = np.log(e)
    i = int(np.clip(np.searchsorted(-x, -t), 1, len(x) - 1)); s = (t - x[i - 1]) / (x[i] - x[i - 1]); return float(np.exp(y[i - 1] + s * (y[i] - y[i - 1]))), not x[-1] <= t <= x[0]


def curves(prefix):
    C = {}
    for f in sorted(glob.glob(os.path.join(F, prefix))):
        for r in json.load(open(f)):
            if r.get("mesh", "regular") in ("regular", "jitter0.1"): C.setdefault(r["element"], {})[r["N"]] = (r["N"], r["rel_error"], r["cost"])
    return {k: list(v.values()) for k, v in C.items()}


if __name__ == "__main__":
    C = {}
    for l in open(os.path.join(F, "fin.log")):   # one JSON row per finished mesh
        if l.startswith("{"): r = json.loads(l); C.setdefault(r["element"], []).append((r["N"], r["rel_error"], r["cost"]))
    g = curves("mesh_ML4n88g_hp*.json"); C.update(g); C.update(curves("mesh_ML5n106_N*.json"))
    C["ML5n107b"] = [c for c in C["ML5n107b"] if c[0] != 5]   # N = 5 is a sign change (1.5e-9, below N = 6)
    C["ML4n88d-SR+A91"] = [(2, 2.66e-3, 3.73e7), (3, 1.02e-5, 1.91e8), (4, 4.41e-7, 6.05e8), (5, 9.75e-8, 1.48e9), (6, 3.03e-8, 3.07e9), (7, 1.06e-8, 5.68e9), (8, 4.14e-9, 9.70e9), (9, 1.76e-9, 1.55e10), (10, 8.10e-10, 2.37e10), (12, 2.07e-10, 4.91e10)]
    old = json.load(open(os.path.join(F, "cost_table_F33.json")))["cost"]; T = {k: {f"{e:g}": cost(c, e) for e in ERR} for k, c in C.items() if len(c) > 1}
    for k in ("ML5n129q+spaceopt_rate_n129q_k6", "ML4n62"): T[k[:10]] = {f"{float(e):g}": tuple(v) for e, v in old[k].items()}
    for k, v in T.items(): print(f"{k:16s}", " ".join(f"{e}:{v[e][0]:.2g}{'*' if v[e][1] else ''}" for e in v))
    json.dump(dict(curves=C, cost=T), open(os.path.join(F, "cost_table_F34.json"), "w"), indent=1)
