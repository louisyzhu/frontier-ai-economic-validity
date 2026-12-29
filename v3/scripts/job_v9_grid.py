"""V9. Specification grid of predictive contrasts under ridge and elastic net. Runs as a background job."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
POOLS = {"eleven": ["mean", "kpa", "f1", "k2", "k3", "k4", "k5"],
         "nonecon8": ["mean", "kpa", "f1", "k2", "k3", "k4"],       # k = 5 is not identified on eight predictors
         "nonecon7": ["mean", "kpa", "f1", "k2", "k3"]}             # k = 4 and 5 are not identified on seven
SAMPLES = [("G96", "random"), ("G96", "group_base"), ("G96", "lodo"), ("G89", "random"), ("G89", "lodo")]
LEARNERS = ["ridge", "elasticnet"]
t0 = time.time()
df = vc.load(); grids = {g: vc.grid(df, g) for g in ("G96", "G89")}
rows, oofs, finfos, missing = [], [], [], []
for pool, reps in POOLS.items():
    targets = vc.PRIMARY if pool == "eleven" else vc.ECON4
    tsets = {"economic4": vc.ECON4, "nonecon8": vc.NONECON8} if pool == "eleven" else {"economic4": vc.ECON4}
    for scale in ("raw", "dateadj"):
        for gname, scheme in SAMPLES:
            G = grids[gname]
            oof, finfo = vc.run_lobo(G, targets, pool, reps, LEARNERS, scheme=scheme, scale=scale)
            meta = dict(item="V9", grid=gname, pool=pool, scale=scale, scheme=scheme, repetition=0)
            for rep in reps[1:]:
                for ln in LEARNERS:
                    for r in vc.contrast_rows(oof, G, "mean", rep, ln, tsets, meta):
                        r["representation"] = rep
                        r["status"] = ("plan" if (gname, rep, pool, scale, scheme) == ("G89", "kpa", "eleven", "raw", "random")
                                       else "v2" if (gname, rep, pool, scale, scheme, ln) == ("G96", "k3", "eleven", "raw", "random", "ridge")
                                       else "post_hoc")
                        rows.append(r)
            for rep in ("k2", "k3", "k4", "k5"):
                if rep not in reps:
                    missing.append(dict(meta, representation=rep, reason="not identified, negative degrees of freedom"))
            hey = {c: int(finfo[c].sum()) for c in finfo.columns if c.startswith("heywood_k")}
            finfo = finfo.assign(grid=gname, pool=pool, scale=scale, scheme=scheme)
            finfos.append(finfo)
            for k, v in meta.items():
                oof.insert(0, k, v)
            oofs.append(oof.drop(columns=["train_sse_fold", "n_train", "best"]))
            print(f"[{time.time()-t0:5.0f}s] {pool} {scale} {gname} {scheme}: kpa counts {finfo.kpa_k.value_counts().to_dict()}, Heywood folds {hey}", flush=True)
C = pd.DataFrame(rows)
C.to_csv(f"{OUT}/v9_spec_grid.csv", index=False)
pd.DataFrame(missing).to_csv(f"{OUT}/v9_missing_cells.csv", index=False)
pd.concat(finfos).to_csv(f"{OUT}/v9_fold_info.csv", index=False)
pd.concat(oofs).to_csv(f"{OUT}/oof_linear_V9.csv.gz", index=False)
P = C[(C.target_set == "economic4")]
summ = []
for dim in ("representation", "pool", "scale", "grid", "scheme", "learner"):
    for lev, s in P.groupby(dim):
        summ.append(dict(dimension=dim, level=lev, n_cells=len(s), median_dmse=float(s.dmse.median()),
                         share_positive=float((s.dmse > 0).mean()), share_base_interval_above_zero=float((s.ci_lo_base_model > 0).mean()),
                         share_developer_interval_above_zero=float((s.ci_lo_developer > 0).mean())))
pd.DataFrame(summ).to_csv(f"{OUT}/v9_summary_by_dimension.csv", index=False)
print(f"[{time.time()-t0:5.0f}s] grid complete: {len(P)} pooled economic cells, {len(C)} rows", flush=True)
