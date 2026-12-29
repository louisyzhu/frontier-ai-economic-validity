# s03b_checks.py -- small independent re-derivations from the saved out-of-fold errors and a random-stream check
import os, sys, json, hashlib
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
import vcommon as vc
from vcommon import COLS, ECON, OTHER, OUT, DATA
out = {}
out["data_sha256"] = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
print("data file sha256:", out["data_sha256"])

# 1. sequential index vectors and one block draw give the same stream?
B = 2000
for m in (96, 89, 21):
    r1, r2, r3 = np.random.default_rng(42), np.random.default_rng(42), np.random.default_rng(42)
    seq = np.array([r1.integers(0, m, m) for _ in range(B)])
    blk = r2.integers(0, m, (B, m))
    cho = np.array([r3.choice(m, m, replace=True) for _ in range(B)])
    print(f"   m = {m}: sequential == block draw: {bool((seq == blk).all())} | sequential == rng.choice: {bool((seq == cho).all())}")
    out[f"stream_m{m}"] = dict(seq_eq_block=bool((seq == blk).all()), seq_eq_choice=bool((seq == cho).all()))

# 2. second derivation of E, F, G, I straight from the saved error arrays with pandas (long format)
for GRID in ("G96", "G89"):
    z = np.load(f"{OUT}/oof_{GRID}.npz")
    e, ystd, reps, cols, dev = z["e"], z["ystd"], list(z["reps"]), list(z["cols"]), z["dev"]
    assert cols == COLS
    p, n, _ = e.shape
    long = pd.DataFrame({"target": np.repeat(cols, n), "row": np.tile(np.arange(n), p), "dev": np.tile(dev, p),
                         "y": ystd.ravel(), **{r: e[:, :, i].ravel() for i, r in enumerate(reps)}})
    long["econ"] = long["target"].isin(ECON)
    mse = long.groupby("target")[reps].mean()
    res = {}
    for A, Bn in [("mean", "f1"), ("f1", "k3"), ("mean", "k3"), ("k3", "raw")]:
        dm = mse[A] - mse[Bn]
        res[f"{A}->{Bn}"] = dict(econ4=float(dm.loc[ECON].mean()), other8=float(dm.loc[OTHER].mean()))
    r2 = {}
    for r in reps:
        sse = long.groupby("target")[r].sum()
        sst = long.groupby("target")["y"].apply(lambda s: ((s - s.mean()) ** 2).sum())
        rr = 1 - sse / sst
        r2[r] = dict(econ4=float(rr.loc[ECON].mean()), other8=float(rr.loc[OTHER].mean()))
    # bootstrap, written a second way: per-row d from the long table, index matrices drawn in one block
    boot = {}
    for A, Bn in [("mean", "f1"), ("f1", "k3"), ("mean", "k3")]:
        d = (long[long["econ"]].assign(diff=lambda t: t[A] - t[Bn]).groupby("row")["diff"].mean()).to_numpy()
        idx = np.random.default_rng(42).integers(0, n, (B, n))
        cfg = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        names = np.unique(dev); G = len(names)
        sums = np.array([d[dev == x].sum() for x in names]); cnts = np.array([(dev == x).sum() for x in names])
        draw = np.random.default_rng(42).integers(0, G, (B, G))
        dv = np.percentile(sums[draw].sum(axis=1) / cnts[draw].sum(axis=1), [2.5, 97.5])
        boot[f"{A}->{Bn}"] = dict(point=float(d.mean()), config=cfg.tolist(), developer=dv.tolist())
    first = json.load(open(f"{OUT}/res_s02_{GRID}.json"))
    gap = 0.0
    for k, v in res.items():
        gap = max(gap, abs(v["econ4"] - first["dmse"][k]["econ4"]), abs(v["other8"] - first["dmse"][k]["other8"]))
    for r in reps:
        gap = max(gap, abs(r2[r]["econ4"] - first["r2_mean_econ4"][r]), abs(r2[r]["other8"] - first["r2_mean_other8"][r]))
    bgap = 0.0
    for k, v in boot.items():
        bgap = max(bgap, np.abs(np.array(v["config"]) - np.array(first["boot"][k]["config"])).max(),
                   np.abs(np.array(v["developer"]) - np.array(first["boot"][k]["developer"])).max())
    print(f"{GRID}: second derivation agrees with the first to {gap:.1e} (contrasts, R2) and {bgap:.1e} (interval limits); "
          f"developers = {len(np.unique(dev))}, rows per developer min {min((dev == x).sum() for x in np.unique(dev))} "
          f"max {max((dev == x).sum() for x in np.unique(dev))}")
    out[GRID] = dict(max_gap_point=float(gap), max_gap_limits=float(bgap), dmse=res, r2=r2, boot=boot)
with open(f"{OUT}/res_s03b.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("saved", f"{OUT}/res_s03b.json")
