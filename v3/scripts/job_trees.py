"""Tree learners for V1 (G96 and G89) and V12 (reduced capacity). Runs as one background job."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
t0 = time.time()
df = vc.load()
G96, G89 = vc.grid(df, "G96"), vc.grid(df, "G89")
TREES = ["rf", "gbm"]


def run(G, name, reps, targets, tree_grids=None, tag=""):
    oof, finfo = vc.run_lobo(G, targets, "eleven", reps, TREES, tree_grids=tree_grids)
    oof.insert(0, "grid", name)
    oof.to_csv(f"{OUT}/oof_trees_{name}{tag}.csv.gz", index=False)
    print(f"[{time.time()-t0:6.0f}s] {name}{tag}: {len(oof)} rows written", flush=True)
    return oof, finfo


# parallel analysis in fold: if it keeps one factor everywhere, kpa equals f1 and is copied, not refitted
def kpa_all_one(G):
    ks = []
    for tgt in vc.PRIMARY:
        Z = G[[c for c in vc.PRIMARY if c != tgt]].astype(float).values
        for tr, te in vc.outer_splits(G, "random")[0]:
            ks.append(vc.pa_k(vc.zmat(Z[tr]))[0])
    return set(ks)

print("kpa counts selected in fold, G96:", kpa_all_one(G96), "| G89:", kpa_all_one(G89), flush=True)

oof96, _ = run(G96, "G96", ["mean", "f1", "pc1", "k3"], vc.PRIMARY)
mt = vc.metrics_table(oof96)
canon = pd.read_csv(vc.CANON).replace({"rung": {"ii_meanidx": "mean", "iv_kfac": "k3"}})
m = mt.merge(canon, left_on=["target", "representation", "learner"], right_on=["target", "rung", "learner"],
             suffixes=("", "_canon"))
for ln in TREES:
    s = m[m.learner == ln]
    print(f"  canonical check {ln}: rows {len(s)}, max |dev| test_mse {float((s.test_mse - s.test_mse_canon).abs().max()):.2e},"
          f" train_rmse {float((s.train_rmse - s.train_rmse_canon).abs().max()):.2e}", flush=True)
    p = mt[mt.learner == ln].pivot(index="target", columns="representation", values="test_mse")
    print(f"  {ln} pooled economic c5 (mean->k3): {float((p['mean'] - p['k3'])[vc.ECON4].mean()):+.4f}", flush=True)

run(G89, "G89", ["mean", "f1", "k3"], vc.PRIMARY)

reduced = {"rf": {"n_estimators": [300], "max_depth": [1, 2, 3], "min_samples_leaf": [8, 12, 16]},
           "gbm": {"n_estimators": [25, 50, 100], "max_depth": [1, 2], "learning_rate": [0.03]}}
run(G96, "G96", ["mean", "k3"], vc.ECON4, tree_grids=reduced, tag="_reduced")
print(f"[{time.time()-t0:6.0f}s] tree job complete", flush=True)
