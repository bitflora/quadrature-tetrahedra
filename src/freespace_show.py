"""List the best lines of freespace_joint.py outputs: freespace_show.py FILE.jsonl [...] [-k 20]"""
import argparse, json
import numpy as np
from freespace_joint import show
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("-k", type=int, default=20); a = ap.parse_args()
R = [json.loads(l) for f in a.files for l in open(f)]
R.sort(key=lambda r: r["f"] + 2 * np.log(r["n"]))
print(len(R), "elements")
for r in R[:a.k]: print(show(r))
