"""Unplanned follow-up U40: how much of each economic benchmark the non-economic benchmarks predict on their own.

U2 gives the held-out R-squared of each economic benchmark when all eleven others are the predictors, three of which
are economic themselves. Here the predictors are the eight non-economic benchmarks, and the seven without
Terminal-Bench Hard, which the plan had counted as economic. Same rows, folds, ridge grid and intervals as U2.
The rows with the pool 'eleven' repeat U2 as a check. Output: u40_academic_predictors.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import v3core as vc, unplanned_followups as uf
from v3paths import RESULTS as OUT


def main():
    G = vc.grid(vc.load(), "G96"); n = len(G); rows = []
    dr = {u: uf.draws_for(G, u) for u in ("configuration", "base_model", "developer")}
    for pool in ("eleven", "nonecon8", "nonecon7"):
        o, _ = vc.run_lobo(G, vc.ECON4, pool, ["raw"], ["ridge"]); SE = np.full((4, n), np.nan); Y = SE.copy()
        for i, t in enumerate(vc.ECON4):
            d = o[o.target == t]; SE[i, d["row"].values] = (d.y_std.values - d.y_pred.values) ** 2; Y[i, d["row"].values] = d.y_std.values
        assert not np.isnan(SE).any()
        p = uf.r2_of(SE, Y, np.arange(n)); boot = {u: np.array([uf.r2_of(SE, Y, ix) for ix in dr[u]]) for u in dr}
        for i, t in enumerate(vc.ECON4):
            r = dict(grid="G96", pool=pool, target=t, r2=p[i])
            for u in dr:
                r[f"ci_lo_{u}"], r[f"ci_hi_{u}"] = np.percentile(boot[u][:, i], [2.5, 97.5])
            rows.append(r)
    D = pd.DataFrame(rows); D["status"] = "unplanned"; D.to_csv(f"{OUT}/u40_academic_predictors.csv", index=False)
    return D


if __name__ == "__main__":
    print(main().round(3).to_string())
