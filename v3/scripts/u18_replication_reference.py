"""Unplanned follow-up U18. One reference run with 10,000 samples for every table of the replication.

The rule of PLAN_replication.md rests on 1,000 one-dimension samples per table (U8), and the parabola on another 1,000
(U11). The percentiles of the two runs differ in the second digit. This script draws one run of 10,000 samples per table
and computes every statistic on both scales from it: the alignment of the second axis with skewness, the parabola's share
and the second eigenvalue. It also applies condition (c) of the rule to the larger run, so that a reader can see whether
any verdict turns on the number of samples.
Loadings. The plan takes maximum-likelihood loadings of the normal scores where a table has at least five times as many
models as benchmarks and iterated principal axes elsewhere. U8 and U11 used principal axes for every table. This script
follows the plan, so its loadings are those of U15 for the main table.
Output: u18_reference.csv (one row per table, scale and statistic), u18_rule.csv (condition c under both runs).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from numpy.random import default_rng
from scipy import stats
import v3core as vc, u8_replication as u8
from u5_transforms import transform
from v3paths import RESULTS as OUT; SEED, N, M = 20261239, 10_000, 250; STAT = ("axis_skew", "parabola", "eig2")


def three(X, skew):
    """Alignment of the second axis with skewness, share of it that a parabola in the first explains, second eigenvalue."""
    Z = vc.zmat(X); w, V = np.linalg.eigh(np.corrcoef(Z, rowvar=False)); a, b = Z @ V[:, -1], Z @ V[:, -2]
    D = np.column_stack([np.ones_like(a), a, a ** 2]); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    return abs(np.corrcoef(V[:, -2], skew)[0, 1]), 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean())), w[-2]


def block(seed, lam, srt, skew):
    rng = default_rng(seed); n, p = srt.shape; out = np.empty((M, 2, 3))
    for i in range(M):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); Y = np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0)
        out[i] = three(Y, skew), three(transform(Y, "normal"), skew)
    return out


def main():
    U8 = pd.read_csv(f"{OUT}/u8_replication.csv").set_index("dataset"); rows, rule = [], []
    for t, (name, X, cols) in enumerate(u8.datasets()):
        if name.endswith("all 27 tasks"):
            continue                                                        # the same 29 models and 27 tasks as the complete matrix
        X = np.asarray(X, float); n, p = X.shape; w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False)); s = np.sign(V[:, -1] * np.sign(V[:, -1].sum())); s[s == 0] = 1; X = X * s
        skew = stats.skew(X, axis=0); R0 = np.corrcoef(vc.zmat(transform(X, "normal")), rowvar=False); ml = n >= 5 * p; lam = np.clip(vc.ml_fast(R0, 1)[0][:, 0], -0.9975, 0.9975) if ml else u8.paf1(R0); lam = lam * np.sign(lam.sum()); obs = np.array([three(X, skew), three(transform(X, "normal"), skew)])
        R = np.concatenate(Parallel(n_jobs=2)(delayed(block)(SEED * 1000 + 100 * t + b, lam, np.sort(X, axis=0), skew) for b in range(N // M)))
        for i, h in enumerate(("reported", "normal")):
            for j, q in enumerate(STAT):
                rows.append(dict(dataset=name, n_models=n, n_benchmarks=p, scale=h, statistic=q, observed=obs[i, j], ref_p05=np.percentile(R[:, i, j], 5), ref_p50=np.percentile(R[:, i, j], 50), ref_p95=np.percentile(R[:, i, j], 95),
                                 share_of_samples_at_least=(R[:, i, j] >= obs[i, j]).mean(), n_samples=len(R), loadings="maximum likelihood" if ml else "principal axes", status="unplanned"))
        a = R[:, 0, 0]; lo, med, hi = np.percentile(a, [5, 50, 95]); c = bool(obs[0, 0] >= lo and (obs[0, 0] <= hi or med > 0.9))
        rule.append(dict(dataset=name, condition_c_1000_samples=bool(U8.loc[name, "crit_iii"]), condition_c_10000_samples=c, outcome_1000=bool(U8.loc[name, "replicates"]), outcome_10000=bool(U8.loc[name, "crit_i"] and U8.loc[name, "crit_ii"] and c), status="unplanned"))
        print(name, n, p, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(rule)


if __name__ == "__main__":
    T, Q = main(); T.to_csv(f"{OUT}/u18_reference.csv", index=False); Q.to_csv(f"{OUT}/u18_rule.csv", index=False)
    pd.set_option("display.width", 220); print(T.drop(columns="status").round(4).to_string(index=False)); print(Q.to_string(index=False))
