"""Unplanned follow-up U9 (not in the frozen plan): one number, allowed to bend.

If additional linear factors absorb curvature between bounded scales, a single index should close the gap to
multi-factor scores once the learner may bend it. This script predicts every held-out benchmark from the mean index of
the other eleven through an increasing step function (isotonic regression, no tuning), in the folds of the main
analysis, on the reported scale and on normal scores. The out-of-fold predictions are written as one further
representation, bent, of the ridge cells, so that bigB_all.py forms its contrasts with the ridge representations.
Output: oof_bent_U9.csv.gz, u9_metrics.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
import v3core as vc
from u5_transforms import transform

from v3paths import RESULTS as OUT


def main():
    df = vc.load(); rows = []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname).reset_index(drop=True); raw = G[vc.PRIMARY].values.astype(float); n = len(G)
        for scale, X in (("raw", raw), ("normal", transform(raw, "normal"))):
            for j, tgt in enumerate(vc.PRIMARY):
                for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
                    mu, sd = X[tr].mean(0), X[tr].std(0, ddof=0); Z = (X - mu) / sd; idx = np.delete(Z, j, axis=1).mean(1)
                    m = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(idx[tr], Z[tr, j]); pred = m.predict(idx[te])
                    lin = np.polyfit(idx[tr], Z[tr, j], 1); pl = np.polyval(lin, idx[te])
                    for r, a, b, c in zip(te, Z[te, j], pred, pl):
                        rows.append(dict(item="U9", repetition=0, scheme="random", scale=scale, pool="eleven", grid=gname, target=tgt, representation="bent", learner="ridge", fold=f, row=int(r), y_std=a, y_pred=b, y_pred_line=c))
    O = pd.DataFrame(rows); O.to_csv(f"{OUT}/oof_bent_U9.csv.gz", index=False)
    O["se_bent"] = (O.y_std - O.y_pred) ** 2; O["se_line"] = (O.y_std - O.y_pred_line) ** 2; O["y2"] = O.y_std ** 2
    M = O.groupby(["grid", "scale", "target"]).agg(mse_bent=("se_bent", "mean"), mse_line=("se_line", "mean"), var=("y_std", lambda s: float(np.var(s)))).reset_index()
    M["r2_bent"] = 1 - M.mse_bent / M["var"]; M["r2_line"] = 1 - M.mse_line / M["var"]; M["status"] = "unplanned"; M.to_csv(f"{OUT}/u9_metrics.csv", index=False)
    return M


if __name__ == "__main__":
    M = main(); M["set"] = np.where(M.target.isin(vc.ECON4), "economic4", "other8")
    print(M.groupby(["grid", "scale", "set"])[["mse_bent", "mse_line", "r2_bent", "r2_line"]].mean().round(4).to_string())
    print(M[(M.grid == "G96") & (M["scale"] == "raw")].round(3).to_string(index=False))
