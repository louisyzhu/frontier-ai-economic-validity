"""Unplanned follow-up U20. H4 under the two tree learners on the repaired base-model rows of U16.

The tree learners of the first runs used the 89 archived rows. This script repeats the plan's own contrast, from the mean
index to the one-factor score on the five economic benchmarks, on the 85 repaired rows, with the grids of the main runs.
Output: u20_trees_repaired.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import v3core as vc
from u16_base_models import rows_of, intervals, contrasts
from v3paths import RESULTS as OUT; SEED = 20261241

if __name__ == "__main__":
    d = rows_of(vc.load())[1]["Gc"]; rows = []
    oof, _ = vc.run_lobo(d, vc.ECON5, "eleven", ["mean", "f1"], ["rf", "gbm"]); oof.to_csv(f"{OUT}/oof_trees_repaired.csv.gz", index=False)
    for ln in ("rf", "gbm"):
        D = contrasts(oof, d, [("mean", "f1")], ln, vc.ECON5)[("mean", "f1")]; Y = np.column_stack([D.mean(1), D])
        for unit, lab in (("base_model", np.arange(len(d)).astype(str)), ("developer", d["developer"].values.astype(str))):
            (lo, hi), u = intervals(Y, lab, SEED)
            for j, t in enumerate(["pooled"] + list(vc.ECON5)):
                rows.append(dict(rows="Gc", n=len(d), learner=ln, contrast="mean->f1", target=t, unit=unit, n_units=u, B=200_000, dmse=Y[:, j].mean(), ci_lo=lo[j], ci_hi=hi[j], status="unplanned"))
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/u20_trees_repaired.csv", index=False); print(T.round(4).to_string(index=False))
