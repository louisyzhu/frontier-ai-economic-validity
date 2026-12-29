"""Unplanned follow-up U4 (not in the frozen plan): the tree learners on two further representations.

The frozen plan fits random forest and gradient boosting on the mean index, the one-factor score, the first principal
component and the three-factor scores in pattern form. Their three-factor contrasts reverse sign against the linear
learners. This job fits the same two learners, with the archived grids of settings, on
  k3reg  the three-factor scores in regression form, Z R^-1 Lambda Phi, and
  raw    the eleven standardised predictors,
on the main grid (96 configurations, all eleven predictors, raw scores, random folds, seed 0) for all twelve targets.
The regression form spans the same space as the pattern form, so the comparison shows whether the reversal belongs
to the coordinates of the pattern form or to three factors as such. Output: oof_trees_G96_extra.csv.gz.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
if __name__ == "__main__":
    t0 = time.time(); df = vc.load(); G = vc.grid(df, "G96")
    oof, finfo = vc.run_lobo(G, vc.PRIMARY, "eleven", ["k3reg", "raw"], ["rf", "gbm"])
    oof.insert(0, "grid", "G96")
    oof.to_csv(f"{OUT}/oof_trees_G96_extra.csv.gz", index=False)
    mt = vc.metrics_table(oof)
    mt.insert(0, "grid", "G96"); mt.to_csv(f"{OUT}/u4_metrics_trees_extra.csv", index=False)
    print(f"[{time.time()-t0:6.0f}s] U4 written: {len(oof)} rows; mean test R2 by learner and representation:",
          mt.groupby(["learner", "representation"]).test_r2.mean().round(3).to_dict(), flush=True)
