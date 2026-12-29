"""Unplanned follow-up U5 (not in the frozen plan): the structural evidence on transformed scores.

Most scores are bounded and several are skewed, and a linear factor model can register curvature between such scales
as additional dimensions. This script repeats the structural analyses of V2 and the block statistic of V7 after three
monotone transformations of each benchmark, applied before standardisation:
  rank    ranks within the grid (the correlation matrix is then the Spearman matrix; the plan's check R2),
  normal  normal scores of the ranks, qnorm((rank - 0.5) / n), which makes every margin normal,
  logit   logit of the ten benchmarks reported as fractions, clipped to [0.005, 0.995]; the other two unchanged.
It reports, for both grids and for raw and date-adjusted scores, the first eigenvalue's share, the count each rule
retains, the fit of one to five factors at the lowest discrepancy over 102 starts, the first factor's share at three
factors, and the block statistic for the economic four. Date adjustment is applied after the transformation.
Output: u5_transforms_rules.csv, u5_transforms_models.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
from scipy.stats import rankdata, norm, chi2 as chi2dist
import v3core as vc
from v2_factor_count import velicer_map, cv_loglik
from v7_v11 import block_stats

from v3paths import RESULTS as OUT
P = 12
FRACTIONS = [c for c in vc.PRIMARY if c not in ("omniscience", "gdpval_elo")]


def transform(X, how):
    X = np.asarray(X, dtype=float).copy(); n = len(X)
    if how == "identity":
        return X
    if how == "rank":
        return np.column_stack([rankdata(X[:, j]) for j in range(X.shape[1])])
    if how == "normal":
        return np.column_stack([norm.ppf((rankdata(X[:, j]) - 0.5) / n) for j in range(X.shape[1])])
    if how == "logit":
        for j, c in enumerate(vc.PRIMARY):
            if c in FRACTIONS:
                p = np.clip(X[:, j], 0.005, 0.995); X[:, j] = np.log(p / (1 - p))
        return X
    raise ValueError(how)


def share(L):
    ssl = (L ** 2).sum(0); return float(ssl.max() / ssl.sum())


def main():
    t0 = time.time(); df = vc.load(); rules, models = [], []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G); assert all(G[c].between(0, 1).all() for c in FRACTIONS)
        for how in ("identity", "rank", "normal", "logit"):
            Z = vc.zmat(transform(G[vc.PRIMARY].values, how))
            for scale, X in (("raw", Z), ("dateadj", vc.date_adjust(Z, G["days"].values))):
                R = np.corrcoef(X, rowvar=False); eig = np.linalg.eigvalsh(R)[::-1]; thr = vc.pa_thresholds(n, P)
                ms = []
                for k in range(1, 6):
                    fa = vc.fa_fit(X, k, None); psilib = np.clip(1 - (fa.loadings_ ** 2).sum(1), 0.005, 1)
                    L, psi, Fb, nbest, nst = vc.ml_multistart(R, k, 0.005, 100, seed=k, extra_starts=[psilib])
                    chi2 = (n - 1) * Fb; dfk = ((P - k) ** 2 - (P + k)) / 2; q = P * k + P - k * (k - 1) / 2
                    ms.append(dict(grid=gname, transform=how, scale=scale, k=k, F_best=Fb, chi2=chi2, df=dfk, p_value=float(chi2dist.sf(chi2, dfk)), BIC=chi2 + q * np.log(n), AIC=chi2 + 2 * q,
                                   RMSEA=float(np.sqrt(max(chi2 - dfk, 0) / (dfk * (n - 1)))), boundary=bool(psi.min() <= vc.HEYWOOD_TOL),
                                   first_factor_share_best=share(L) if k > 1 else 1.0, first_factor_share_package=share(fa.loadings_) if k > 1 else 1.0))
                M = pd.DataFrame(ms); models.append(M)
                cv = cv_loglik(X, reps=20); cvk = int(np.argmax(cv[[f"k{k}" for k in range(1, 6)]].mean().values)) + 1
                T, t, rank, shr, gap = block_stats(R, "factor", 4)
                rules.append(dict(grid=gname, transform=how, scale=scale, eig1_share=float(eig[0] / P), eig2=float(eig[1]), pa_threshold2=float(thr[1]),
                                  k_pa=int((eig > thr).sum()), k_kaiser=int((eig > 1).sum()), k_map=velicer_map(R)[0], k_bic=int(M.loc[M.BIC.idxmin(), "k"]), k_aic=int(M.loc[M.AIC.idxmin(), "k"]),
                                  k_cv=cvk, k_first_not_rejected=int(M[M.p_value >= 0.05].k.min()) if (M.p_value >= 0.05).any() else 0,
                                  chi2_k1=float(M.chi2.iloc[0]), rmsea_k1=float(M.RMSEA.iloc[0]), share_k3_best=float(M.first_factor_share_best.iloc[2]), share_k3_package=float(M.first_factor_share_package.iloc[2]),
                                  boundary_k3=bool(M.boundary.iloc[2]), T_econ=t, block_rank=rank, block_share=shr,
                                  mean_offdiag=float(R[np.triu_indices(P, 1)].mean()), min_offdiag=float(R[np.triu_indices(P, 1)].min())))
        print(gname, round(time.time() - t0, 1), flush=True)
    Rl = pd.DataFrame(rules); Rl["status"] = "unplanned"; Rl.to_csv(f"{OUT}/u5_transforms_rules.csv", index=False)
    Mo = pd.concat(models); Mo["status"] = "unplanned"; Mo.to_csv(f"{OUT}/u5_transforms_models.csv", index=False)
    return Rl


if __name__ == "__main__":
    R = main(); pd.set_option("display.width", 250)
    print(R[["grid", "transform", "scale", "eig1_share", "k_pa", "k_kaiser", "k_map", "k_bic", "k_aic", "k_cv", "k_first_not_rejected", "share_k3_best", "share_k3_package", "boundary_k3", "block_rank", "block_share", "mean_offdiag"]].round(3).to_string(index=False))
