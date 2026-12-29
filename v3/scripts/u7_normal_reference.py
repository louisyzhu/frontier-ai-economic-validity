"""Unplanned follow-up U7, third part (not in the frozen plan): is one dimension enough once every benchmark is
expressed on normal scores?

u7_marginal_sim.py asks what one latent dimension with the observed score distributions produces on the reported
scale. This script asks the complementary question on normal scores. It draws 1,000 samples of 96 rows from the
one-factor population fitted to the normal scores of the data, passes each sample through the same normal-score
transformation, and records the likelihood-ratio statistic of the one-factor model, the BIC count, the second
eigenvalue and the mean absolute residual correlation, on raw and on date-adjusted normal scores (the latter with the
one-factor loadings of the date-adjusted normal scores). It also writes, for every pair of benchmarks, the Pearson and
the Spearman correlation on the 96 configurations.
Output: u7_normal_reference.csv, u7_pairs.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy import stats
import v3core as vc, v7_v11
from u5_transforms import transform

from v3paths import RESULTS as OUT; P, REPS = 12, 1000


def summary(X):
    n = len(X); R = np.corrcoef(X, rowvar=False); lam, _, F1 = vc.ml_fast(R, 1)[:3]; bic = []
    for k in range(1, 6):
        F = vc.ml_fast(R, k)[2]; bic.append((n - 1) * F + (P * k + P - k * (k - 1) / 2) * np.log(n))
    E = v7_v11.resid_matrix(R, "factor")[np.triu_indices(P, 1)]
    return dict(chi2=(n - 1) * F1, k_bic=int(np.argmin(bic)) + 1, eig2=float(np.linalg.eigvalsh(R)[-2]), mean_abs_resid=float(np.abs(E).mean()))


def main():
    df = vc.load(); rows = []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); raw = G[vc.PRIMARY].values.astype(float); days = G["days"].values; n = len(G)
        N = vc.zmat(transform(raw, "normal"))
        for scale, X in (("raw", N), ("dateadj", vc.date_adjust(N, days))):
            obs = summary(X); lam = vc.ml_fast(np.corrcoef(X, rowvar=False), 1)[0][:, 0]; lam = lam * np.sign(lam.sum())
            rng = default_rng(4_100_000 + (1000 if gname == "G89" else 0) + (1 if scale == "dateadj" else 0)); sims = []
            for _ in range(REPS):
                L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, P)) * np.sqrt(1 - lam ** 2)
                sims.append(summary(vc.zmat(transform(L, "normal"))))
            S = pd.DataFrame(sims)
            for q in obs:
                rows.append(dict(grid=gname, scale=scale, quantity=q, observed=obs[q], ref_p05=S[q].quantile(.05), ref_p50=S[q].quantile(.5), ref_p95=S[q].quantile(.95), ref_max=S[q].max(),
                                 p_ge_observed=float((S[q] >= obs[q]).mean()), rate_two_or_more=float((S.k_bic >= 2).mean()) if q == "k_bic" else np.nan, reps=REPS, status="unplanned"))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/u7_normal_reference.csv", index=False)
    G = vc.grid(df, "G96"); raw = G[vc.PRIMARY].values.astype(float); sk = stats.skew(raw, axis=0); pr = []
    for i in range(P):
        for j in range(i + 1, P):
            pr.append(dict(a=vc.PRIMARY[i], b=vc.PRIMARY[j], pearson=np.corrcoef(raw[:, i], raw[:, j])[0, 1], spearman=stats.spearmanr(raw[:, i], raw[:, j]).statistic, skew_a=sk[i], skew_b=sk[j]))
    Q = pd.DataFrame(pr); Q["gap"] = Q.spearman - Q.pearson; Q["skew_difference"] = (Q.skew_a - Q.skew_b).abs(); Q["status"] = "unplanned"; Q.to_csv(f"{OUT}/u7_pairs.csv", index=False)
    return R, Q


if __name__ == "__main__":
    R, Q = main(); pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False)); print(Q.sort_values("gap", ascending=False).head(12).round(3).to_string(index=False))
    print("corr(gap, skew difference):", round(stats.spearmanr(Q.gap, Q.skew_difference).statistic, 2), "| pairs with Spearman above Pearson:", int((Q.gap > 0).sum()), "of", len(Q))
