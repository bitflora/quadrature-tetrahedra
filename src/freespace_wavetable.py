"""Cost at equal field error for waves that travel L wavelengths, from freespace_wave.py plane (F35).
Work per unit volume and time: 6 n^2 sqrt(lambda_max h^2) / h^4 with h = kh / |k|, |k| = 1 (constant dropped). Per element, jitter and L:
err(kh) = rms over directions and seeds of travel(field, drift, L), log-log interpolation in kh; * = extrapolated beyond kh 1.2-3.
usage: freespace_wavetable.py [--jitter 0.1] [--L 10,100,1000] [--errors 1e-3,1e-4,1e-5] [--out OUT.json]"""
import argparse, glob, json
import numpy as np
from freespace_wave import travel

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jitter", default="0.1,0.2"); ap.add_argument("--L", default="10,100,1000"); ap.add_argument("--errors", default="1e-3,1e-4,1e-5"); ap.add_argument("--out"); a = ap.parse_args()
    names = [l.split()[0] for l in open("../results/freespace/wave_elements.txt")]; D, out = {}, []
    for f in glob.glob("../results/freespace/wave_plane_*.jsonl"):
        for l in open(f): r = json.loads(l); D.setdefault((r["jitter"], r["element"]), {})[r["kh"]] = r
    for j in map(float, a.jitter.split(",")):
        for L in map(float, a.L.split(",")):
            print(f"\njitter {j:g}, {L:g} wavelengths: cost (kh) at error " + ", ".join(a.errors.split(",")))
            for e in names:
                R = [r for _, r in sorted(D[j, e].items())]; x = np.log([r["kh"] for r in R]); y = np.log([np.sqrt(np.mean(travel(np.array(r["F"]), np.array(r["D"]), L) ** 2)) for r in R]); s = []
                for t in map(float, a.errors.split(",")):
                    i = int(np.clip(np.searchsorted(y, np.log(t)) - 1, 0, len(x) - 2)); kh = float(np.exp(x[i] + (np.log(t) - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])))
                    c = 6 * R[0]["n"] ** 2 * R[0]["lambda_max"] ** .5 / kh ** 4; ex = not y[0] <= np.log(t) <= y[-1]; s.append(f"{c:9.2e}{'*' if ex else ' '}({kh:.2f})"); out.append(dict(jitter=j, waves=L, element=e, error=t, kh=kh, cost=c, extrapolated=bool(ex)))
                print(f"  {e:16s}", "  ".join(s))
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
