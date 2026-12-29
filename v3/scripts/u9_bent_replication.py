"""Unplanned follow-up U9, second part: one average, straight or bent, on the replication data sets of U8.

Statistic and prediction are fixed in the fourth amendment of PLAN_replication.md. Output: u9_bent_replication.csv.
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
from u8_replication import datasets

from v3paths import RESULTS as OUT


def oof(X):
    n, p = X.shape; sl, sb = np.zeros((n, p)), np.zeros((n, p)); y = np.zeros((n, p))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0, ddof=0); sd[sd == 0] = 1; Z = (X - mu) / sd
        for j in range(p):
            m = np.delete(Z, j, axis=1).mean(1); y[te, j] = Z[te, j]
            sl[te, j] = (Z[te, j] - np.polyval(np.polyfit(m[tr], Z[tr, j], 1), m[te])) ** 2
            sb[te, j] = (Z[te, j] - IsotonicRegression(increasing=True, out_of_bounds="clip").fit(m[tr], Z[tr, j]).predict(m[te])) ** 2
    v = y.var(0); return 1 - sl.mean(0) / v, 1 - sb.mean(0) / v, sl, sb


def main():
    rows = []
    for i, (name, X, cols) in enumerate(datasets()):
        X = np.asarray(X, float); V = np.linalg.eigh(np.corrcoef(X, rowvar=False))[1][:, -1]; s = np.sign(V * np.sign(V.sum())); s[s == 0] = 1; X = X * s
        for scale, Y in (("reported", X), ("normal", transform(X, "normal"))):
            rl, rb, sl, sb = oof(Y); d = (sl - sb).mean(1); rng = np.random.default_rng(100 + i); n = len(d)
            bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(5000)])
            rows.append(dict(dataset=name, scale=scale, n_models=n, n_benchmarks=X.shape[1], r2_line=rl.mean(), r2_bent=rb.mean(), gain=rb.mean() - rl.mean(), benchmarks_improved=int((rb > rl).sum()),
                             dmse=d.mean(), dmse_lo=np.percentile(bs, 2.5), dmse_hi=np.percentile(bs, 97.5), B=5000, best_benchmark=cols[int(np.argmax(rb - rl))], best_line=float(rl[np.argmax(rb - rl)]), best_bent=float(rb[np.argmax(rb - rl)]), status="unplanned"))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/u9_bent_replication.csv", index=False); return R


if __name__ == "__main__":
    R = main(); pd.set_option("display.width", 260); print(R.drop(columns=["status", "B"]).round(3).to_string(index=False))
