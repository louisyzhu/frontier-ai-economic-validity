"""Unplanned follow-up U36. Does one factor fit the leaderboard worse than it fits the fitted process with one ability?

U13 compares the chi-square of one factor with the one-ability simulations, in which a benchmark is equally reliable for weak and strong
models. This script makes the same comparison for the processes that U23 fitted to the leaderboard, with one ability and with two abilities
that correlate between 0.95 and 0.7. Each simulated table has 96 rows and keeps the observed scores.
Output: u36_fit_of_one_factor.csv, one row per process and scale.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
None; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23"))
import u8_replication as u8, u25_rule_statistics as u25, v3core as vc, fitmix as fm
from v3paths import RESULTS as OUT; H = ("reported", "rank", "normal"); NT, SEED = 2000, 20261238


def chi2_one_factor(T):
    """The chi-square of a model with one factor on each scale, (n - 1) times the discrepancy of the maximum likelihood fit."""
    return [(T.shape[0] - 1) * vc.ml_fast(np.corrcoef(Z, rowvar=False), 1)[2] for Z in u25.on_scales(T, H)]


def main():
    name, X, cols = next(d for d in u8.datasets() if d[0].startswith("AA-96")); X = u25.orient(np.asarray(X, float)); obs = chi2_one_factor(X); rows = []
    for _, q in pd.read_csv(f"{OUT}/u23_fitted_parameters.csv").sort_values("r", ascending=False).iterrows():
        Y = fm.draw_fit(np.array([q[f"theta{i}"] for i in range(28)]), q.r, NT, np.random.default_rng([SEED, int(round(100 * q.r))]))
        D = np.array(Parallel(n_jobs=2, batch_size=50)(delayed(chi2_one_factor)(np.take_along_axis(fm.SX, y.argsort(0).argsort(0), axis=0)) for y in Y))
        for i, h in enumerate(H):
            rows.append(dict(process="one ability" if q.r == 1 else "two abilities", r=q.r, scale=h, observed=obs[i], chi2_p50=np.median(D[:, i]), chi2_p95=np.percentile(D[:, i], 95), chi2_max=D[:, i].max(), share_as_large=(D[:, i] >= obs[i]).mean(), n_tables=NT, status="unplanned"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u36_fit_of_one_factor.csv", index=False); print(D.drop(columns=["status", "n_tables"]).round(4).to_string(index=False))
