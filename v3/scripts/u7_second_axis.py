"""Unplanned follow-up U7, second part (not in the frozen plan): the second principal axis under one latent dimension.

On the reported scale the second principal axis of the correlation matrix orders the twelve benchmarks by the skewness
of their scores. This script asks whether one latent dimension with the observed score distributions produces such an
axis. It regenerates the samples of u7_marginal_sim.py from their seeds (same populations, same rank matching) and
records, for every sample and for the data,
  eig1_share, eig2   first eigenvalue's share of total variance and the second eigenvalue of the correlation matrix,
  axis_skew          absolute Pearson correlation between the second eigenvector and the benchmarks' skewness,
  axis_skew_rank     the same with Spearman's coefficient,
both on the simulated reported scale and on the normal scores of the same sample (suffix _normal). It does the same
for multivariate-normal samples from the one-factor population with the loadings of the reported scale (the M0 of V8,
regenerated with fresh seeds), where the skewness values play no role and the correlation shows what chance gives.
Output: u7_second_axis.csv (one row per sample), u7_second_axis_summary.csv, u7_second_axis_observed.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy import stats
import v3core as vc
from u5_transforms import transform
from job_v8_sim import sigma, N, P
from u7_marginal_sim import CONDS, R_LIGHT, setup

from v3paths import RESULTS as OUT


def axis_stats(X, skew, suffix=""):
    R = np.corrcoef(X, rowvar=False); w, V = np.linalg.eigh(R); v2 = V[:, -2]
    return {f"eig1_share{suffix}": float(w[-1] / P), f"eig2{suffix}": float(w[-2]),
            f"axis_skew{suffix}": float(abs(np.corrcoef(v2, skew)[0, 1])), f"axis_skew_rank{suffix}": float(abs(stats.spearmanr(v2, skew).statistic))}


def main():
    raw, Z, lam, sorted_raw, dskew, top_obs = setup(); skew = stats.skew(raw, axis=0)
    Zn = vc.zmat(transform(raw, "normal"))
    obs = dict(**axis_stats(Z, skew), **axis_stats(Zn, skew, "_normal"))
    pd.DataFrame([obs]).to_csv(f"{OUT}/u7_second_axis_observed.csv", index=False)
    rows = []
    for c, rho in CONDS:
        S = sigma("M1", lam, rho, None)
        for r in range(R_LIGHT):
            L = default_rng(8_000_000 + 10_000 * c + r).multivariate_normal(np.zeros(P), S, size=N)
            X = np.take_along_axis(sorted_raw, L.argsort(0).argsort(0), axis=0)
            rows.append(dict(population="observed_marginals", condition=c, rho=rho, replicate=r, **axis_stats(vc.zmat(X), skew), **axis_stats(vc.zmat(transform(X, "normal")), skew, "_normal")))
    # reference: multivariate-normal samples from one factor with the loadings of the reported scale
    lam0 = vc.ml_fast(np.corrcoef(Z, rowvar=False), 1)[0][:, 0]; lam0 = lam0 * np.sign(lam0.sum()); S0 = sigma("M1", lam0, 0.0, None)
    for r in range(R_LIGHT):
        X = default_rng(8_500_000 + r).multivariate_normal(np.zeros(P), S0, size=N)
        rows.append(dict(population="normal_marginals", condition=-1, rho=0.0, replicate=r, **axis_stats(vc.zmat(X), skew), **axis_stats(vc.zmat(transform(X, "normal")), skew, "_normal")))
    A = pd.DataFrame(rows); A.to_csv(f"{OUT}/u7_second_axis.csv", index=False)
    out = []
    for (pop, c, rho), g in A.groupby(["population", "condition", "rho"]):
        for col in [k for k in obs]:
            out.append(dict(population=pop, condition=c, rho=rho, quantity=col, observed=obs[col], mean=float(g[col].mean()), p05=float(g[col].quantile(0.05)), p50=float(g[col].quantile(0.5)),
                            p95=float(g[col].quantile(0.95)), p_ge_observed=float((g[col] >= obs[col]).mean()), p_le_observed=float((g[col] <= obs[col]).mean()), n=len(g)))
    S = pd.DataFrame(out); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u7_second_axis_summary.csv", index=False)
    return obs, S


if __name__ == "__main__":
    obs, S = main(); pd.set_option("display.width", 250)
    print({k: round(v, 3) for k, v in obs.items()})
    print(S.drop(columns=["status"]).round(3).to_string(index=False))
