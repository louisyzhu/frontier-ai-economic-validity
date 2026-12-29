"""Unplanned follow-up U15. One reference for every statistic, and how far it depends on its own assumptions.

A. The one-dimension reference of the 96 configurations with 10,000 samples on all four scales, for the first
   eigenvalue's share, the second eigenvalue, the alignment of the second axis with skewness, the parabola, the
   chi-square of the one-factor model and the mean absolute residual (2,000 samples for the BIC count). Earlier scripts
   drew 1,000 samples per question, and their 95th percentiles differ in the second digit.
B. Variants of the reference on the reported scale, 5,000 samples each. The main reference takes its loadings from the
   normal scores, and its first eigenvalue is smaller than that of the data on the reported scale. "calibrated" shrinks
   all unique variances by one factor, chosen so that the median first eigenvalue equals the observed one. "t3", "t5" and
   "t10" replace the normal dependence by a t copula with 3, 5 and 10 degrees of freedom, which ties extreme scores more
   closely. "t3 calibrated" does both.
Output: u15_reference.csv, u15_variants.csv, u15_bic.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy.stats import skew
from joblib import Parallel, delayed
import v3core as vc
from u12_parabola_scales import rescale, HOWS
from u14_battery_and_rules import axis_stats, bic
from u7_marginal_sim import setup
from v3paths import RESULTS as OUT; SEED, P = 20261236, 12; COLS = list(vc.PRIMARY); IU = np.triu_indices(P, 1)
STAT = ("eig1_share", "eig2", "axis_skew", "parabola", "chi2_one_factor", "mean_abs_residual")


def stats_of(X, sk, h, full=True):
    M = rescale(X, h, COLS); s = axis_stats(M, sk)
    if not full:
        return s
    R = np.corrcoef(vc.zmat(M), rowvar=False); L, _, F = vc.ml_fast(R, 1)[:3]; l = L[:, 0]
    return np.concatenate([s, [(len(X) - 1) * F, np.abs((R - np.outer(l, l))[IU]).mean()]])


def draw(rng, lam, n, df=None):
    L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, len(lam))) * np.sqrt(1 - lam ** 2)
    return L if df is None else L / np.sqrt(rng.chisquare(df, (n, 1)) / df)


def block(seed, m, lam, srt, sk, want_bic):
    rng = default_rng(seed); n = len(srt); out, k = np.empty((m, 4, 6)), []
    for i in range(m):
        Y = np.take_along_axis(srt, draw(rng, lam, n).argsort(0).argsort(0), axis=0); out[i] = [stats_of(Y, sk, h) for h in HOWS]
        if want_bic:
            k.append([bic(np.corrcoef(vc.zmat(rescale(Y, h, COLS)), rowvar=False), n, P) for h in HOWS])
    return out, np.array(k)


def variant(seed, m, lam, srt, sk, df):
    rng = default_rng(seed); n = len(srt)
    return np.array([stats_of(np.take_along_axis(srt, draw(rng, lam, n, df).argsort(0).argsort(0), axis=0), sk, "reported") for _ in range(m)])


def shrink(lam, c):
    return np.sqrt(1 - c * (1 - lam ** 2))


def calibrate(lam, srt, sk, target, df, seed):
    """Factor c on the unique variances at which the median first eigenvalue's share equals the target (common random numbers)."""
    lo, hi = 0.2, 1.0
    for _ in range(14):
        c = (lo + hi) / 2; rng = default_rng(seed); n = len(srt); l = shrink(lam, c)
        m = np.median([axis_stats(np.take_along_axis(srt, draw(rng, l, n, df).argsort(0).argsort(0), axis=0), sk)[0] for _ in range(400)])
        lo, hi = (c, hi) if m > target else (lo, c)
    return (lo + hi) / 2


def main(N=10_000, M=5000):
    raw, _, lam, srt, _, _ = setup(); sk = skew(raw, axis=0); obs = np.array([stats_of(raw, sk, h) for h in HOWS])
    R = Parallel(n_jobs=2)(delayed(block)(SEED * 100 + b, 500, lam, srt, sk, b < 4) for b in range(N // 500)); S = np.concatenate([r[0] for r in R]); K = np.concatenate([r[1] for r in R if len(r[1])])
    rows = [dict(scale=h, statistic=s, observed=obs[i, j], ref_p05=np.percentile(S[:, i, j], 5), ref_p50=np.percentile(S[:, i, j], 50), ref_p95=np.percentile(S[:, i, j], 95), ref_max=S[:, i, j].max(),
                 share_of_samples_at_least=(S[:, i, j] >= obs[i, j]).mean(), n_samples=len(S), status="unplanned") for i, h in enumerate(HOWS) for j, s in enumerate(STAT)]
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/u15_reference.csv", index=False)
    kobs = [bic(np.corrcoef(vc.zmat(rescale(raw, h, COLS)), rowvar=False), len(raw), P) for h in HOWS]
    Q = pd.DataFrame([dict(scale=h, k_bic_observed=kobs[i], share_two_or_more=(K[:, i] >= 2).mean(), share_three_or_more=(K[:, i] >= 3).mean(), k_bic_max=int(K[:, i].max()), n_samples=len(K), status="unplanned") for i, h in enumerate(HOWS)]); Q.to_csv(f"{OUT}/u15_bic.csv", index=False)
    o = obs[0]; c1 = calibrate(lam, srt, sk, o[0], None, SEED + 1); c3 = calibrate(lam, srt, sk, o[0], 3, SEED + 2); spec = [("main", 1.0, None), ("calibrated", c1, None), ("t10", 1.0, 10), ("t5", 1.0, 5), ("t3", 1.0, 3), ("t3 calibrated", c3, 3)]
    V = Parallel(n_jobs=2)(delayed(variant)(SEED * 100 + 50 + i, M, shrink(lam, c), srt, sk, df) for i, (_, c, df) in enumerate(spec)); rows = []
    for (nm, c, df), v in zip(spec, V):
        for j, s in enumerate(STAT):
            rows.append(dict(variant=nm, uniqueness_factor=c, copula="normal" if df is None else f"t with {df} df", statistic=s, observed=o[j], ref_p05=np.percentile(v[:, j], 5), ref_p50=np.percentile(v[:, j], 50), ref_p95=np.percentile(v[:, j], 95), share_of_samples_at_least=(v[:, j] >= o[j]).mean(), n_samples=M, status="unplanned"))
        rows.append(dict(variant=nm, uniqueness_factor=c, copula="normal" if df is None else f"t with {df} df", statistic="eig1_share and eig2 both reached", observed=np.nan, share_of_samples_at_least=((v[:, 0] >= o[0]) & (v[:, 1] >= o[1])).mean(), n_samples=M, status="unplanned"))
    W = pd.DataFrame(rows); W.to_csv(f"{OUT}/u15_variants.csv", index=False)
    return T, Q, W


if __name__ == "__main__":
    T, Q, W = main(); pd.set_option("display.width", 220); print(T.drop(columns="status").round(4).to_string(index=False)); print(Q.to_string(index=False)); print(W.drop(columns="status").round(3).to_string(index=False))
