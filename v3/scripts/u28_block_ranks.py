"""Unplanned follow-up U28. The block statistic on ranks in simulated tables with an economic factor of known size.

U6 and U6b calibrate the block statistic on the reported scale and on normal scores. The main text now compares the reported
scale with ranks, the alternative that the plan had named as robustness check R2, so this script repeats both on ranks.
  marginals = observed  the populations, seeds and tables of U6b (each benchmark keeps its observed scores), read as ranks
  marginals = normal    the design of U6 for ranks, with loadings from the ranks, unadjusted and date-adjusted
It also compares the upper end of each bootstrap interval of T on ranks with the simulated medians, as U21 does for the other scales.
Output: u28_block_ranks.csv (columns as in u6b_block_summary.csv), u28_developer_limit.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from joblib import Parallel, delayed
import v3core as vc, v7_v11
from u5_transforms import transform
from u6_block_calibration import sigma, RHOS as GRID, REPS, N, P
RHOS = [*GRID, 0.25, 0.30]                                                  # two more steps, because the upper limit for developers lies near 0.20
from v3paths import RESULTS as OUT


def block(X):
    T, t, rank, share, gap = v7_v11.block_stats(np.corrcoef(X, rowvar=False), "factor", 4); return t, share, rank


def one(seed, S, srt):
    L = default_rng(seed).multivariate_normal(np.zeros(P), S, size=N); X = L if srt is None else np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0)
    return block(vc.zmat(transform(X, "rank")))[:2]


def main():
    G = vc.grid(vc.load(), "G96"); raw, days = G[vc.PRIMARY].values.astype(float), G["days"].values; srt = np.sort(raw, 0); rows = []
    load = lambda Z: (lambda l: l * np.sign(l.sum()))(vc.ml_fast(np.corrcoef(Z, rowvar=False), 1)[0][:, 0]); Zr = vc.zmat(transform(raw, "rank")); Zd = vc.date_adjust(Zr, days)
    for i, (marg, adj, lam, s, obs) in enumerate((("observed", "raw", load(vc.zmat(transform(raw, "normal"))), srt, block(Zr)), ("normal", "raw", load(Zr), None, block(Zr)), ("normal", "dateadj", load(Zd), None, block(Zd)))):
        for c, rho in enumerate(RHOS):
            base = 9_000_000 + 10_000 * c if marg == "observed" else 7_500_000 + 100_000 * i + 10_000 * c
            D = np.array(Parallel(n_jobs=2, batch_size=50)(delayed(one)(base + r, sigma(lam, rho), s) for r in range(REPS))); T, sh = D.T; q = np.percentile(T, [2.5, 5, 50, 95, 97.5])
            rows.append(dict(marginals=marg, statistic_scale="rank", scale=adj, rho=rho, n=len(T), T_mean=T.mean(), T_p025=q[0], T_p05=q[1], T_p50=q[2], T_p95=q[3], T_p975=q[4], share_p50=np.median(sh), rate_share_le_005=(sh <= .05).mean(), T_observed=obs[0], share_observed=obs[1], rank_observed=obs[2],
                             p_share_le_observed=(sh <= obs[1] + 1e-12).mean(), p_share_ge_observed=(sh >= obs[1] - 1e-12).mean(), p_T_ge_observed=(T >= obs[0]).mean(), p_T_le_observed=(T <= obs[0]).mean(), status="unplanned"))
        print(marg, adj, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    S = main(); S.to_csv(f"{OUT}/u28_block_ranks.csv", index=False); pd.set_option("display.width", 260); B = pd.read_csv(f"{OUT}/u5_block_bootstrap.csv"); lim = []
    for adj, marg in (("raw", "observed"), ("dateadj", "normal")):
        K = S[(S["scale"] == adj) & (S.marginals == marg)].sort_values("rho")
        for unit in ("configuration", "developer"):
            hi = B[(B.grid == "G96") & (B["transform"] == "rank") & (B["scale"] == adj) & (B.unit == unit)].T_hi.item(); lim.append(dict(transform="rank", dates=adj, unit=unit, T_hi=hi, share_with_that_median=float(np.interp(hi, K.T_p50, K.rho)), beyond_grid=bool(hi > K.T_p50.max()), status="unplanned"))
    pd.DataFrame(lim).to_csv(f"{OUT}/u28_developer_limit.csv", index=False); print(pd.DataFrame(lim))
    print(S[["marginals", "scale", "rho", "T_p05", "T_p50", "T_p95", "rate_share_le_005", "T_observed", "rank_observed", "p_T_ge_observed", "p_T_le_observed"]].round(4).to_string(index=False))
