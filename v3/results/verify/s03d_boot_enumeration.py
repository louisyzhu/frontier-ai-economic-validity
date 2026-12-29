# s03d_boot_enumeration.py -- configuration-unit interval under other ways of enumerating the configurations
# (definition 9 indexes rows; the plan text speaks of resampling group labels, which np.unique returns sorted)
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
import vcommon as vc
from vcommon import COLS, ECON, OUT
B = 2000
out = {}
df, g96, g89, t0 = vc.build_grids()
for GRID, g in {"G96": g96, "G89": g89}.items():
    z = np.load(f"{OUT}/oof_{GRID}.npz")
    e, reps = z["e"], list(z["reps"]); n = e.shape[1]
    assert (z["slug"] == g["slug"].to_numpy().astype(str)).all()
    ci = {c: i for i, c in enumerate(COLS)}; ri = {r: i for i, r in enumerate(reps)}
    orders = {"row order (definition 9, used)": np.arange(n),
              "sorted slug": np.argsort(g["slug"].to_numpy().astype(str), kind="stable"),
              "sorted name": np.argsort(g["name"].to_numpy().astype(str), kind="stable"),
              "sorted base key": np.argsort(g["base"].to_numpy().astype(str), kind="stable")}
    out[GRID] = {}
    for A, Bn in [("mean", "f1"), ("f1", "k3"), ("mean", "k3")]:
        d = np.mean([e[ci[t], :, ri[A]] - e[ci[t], :, ri[Bn]] for t in ECON], axis=0)
        row = {}
        for nm, od in orders.items():
            idx = np.random.default_rng(42).integers(0, n, (B, n))
            lim = np.percentile(d[od][idx].mean(axis=1), [2.5, 97.5])
            row[nm] = lim.tolist()
        out[GRID][f"{A}->{Bn}"] = row
        print(GRID, f"{A}->{Bn}", {k: [round(x, 6) for x in v] for k, v in row.items()})
with open(f"{OUT}/res_s03d.json", "w") as fh:
    json.dump(out, fh, indent=1)
