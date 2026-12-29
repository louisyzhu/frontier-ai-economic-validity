"""Unplanned follow-up U5, third part (not in the frozen plan): residual correlation and the shape of the score
distributions.

u5_block_scale.py showed that the block statistic ranks the economic four differently on rank-based scales. This
script documents one reason. For every pair of benchmarks it sets the residual correlation left by the one-factor
model against the absolute difference between the two benchmarks' skewness on the reported scale. If ceiling and
floor effects shape the residuals, pairs with similar skewness have higher residuals and the two quantities correlate
negatively. The reference distribution of that correlation comes from permuting the twelve skewness values over the
benchmarks (a Mantel test, 100,000 permutations, seed 42), which respects the dependence among the 66 pairs.

Output:
  u5_axis.csv    for every benchmark, grid, transformation and scale: its coefficient on the second eigenvector of the
                 correlation matrix (oriented to rise with skewness), its one-factor loading and its weight in the
                 one-factor score
  u5_skew.csv    skewness and excess kurtosis of every benchmark on each grid (reported scale), with its share of
                 configurations within 10% of the observed range from the top and from the bottom
  u5_shape.csv   by grid, transformation and scale: Spearman and Pearson correlation between residual and skewness
                 difference with permutation p-values, mean absolute residual, largest residual, the number of blocks
                 ranked at or above the economic four by their number of economic members; the absolute correlation
                 between the second eigenvector of the correlation matrix and the skewness values, with its permutation
                 p-value; the correlation between skewness and the difference of the two oblimin pattern loadings at
                 two factors; the second eigenvalue; and the share of the one-factor score's weights, R^-1 lambda
                 scaled to sum to one, that falls on Terminal-Bench Hard, Terminal-Bench v2.1 and GDPval together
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

from v3paths import RESULTS as OUT
P = 12; IU = np.triu_indices(P, 1); NPERM = 100_000


def mantel(e, skew, rng):
    """Observed Spearman and Pearson correlation between residuals and skewness differences, with two-sided permutation p."""
    re = stats.rankdata(e)
    def both(s):
        d = np.abs(s[:, None] - s[None, :])[IU]
        return np.corrcoef(re, stats.rankdata(d))[0, 1], np.corrcoef(e, d)[0, 1]
    obs = both(skew); perm = np.array([both(rng.permutation(skew)) for _ in range(NPERM)])
    p = [(1 + np.sum(np.abs(perm[:, i]) >= abs(obs[i]) - 1e-12)) / (NPERM + 1) for i in (0, 1)]
    return obs[0], obs[1], p[0], p[1]


def axis(R, skew, rng):
    """Second eigenvector against skewness: absolute Pearson and Spearman correlation and a permutation p for the first."""
    w, V = np.linalg.eigh(R); v2 = V[:, -2]
    obs = abs(np.corrcoef(v2, skew)[0, 1])
    perm = np.array([abs(np.corrcoef(v2, rng.permutation(skew))[0, 1]) for _ in range(NPERM)])
    v2 = v2 * np.sign(np.corrcoef(v2, skew)[0, 1])          # orient the axis so that it rises with skewness
    return float(w[-2]), float(obs), float(abs(stats.spearmanr(v2, skew).statistic)), float((1 + np.sum(perm >= obs - 1e-12)) / (NPERM + 1)), v2


def main():
    df = vc.load(); rows, sk, ax_rows = [], [], []; AG = [vc.PRIMARY.index(c) for c in ("terminalbenchHard", "terminalbenchV21", "gdpval_elo")]
    E4 = set(v7_v11.E4)
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); raw = G[vc.PRIMARY].values.astype(float); days = G["days"].values
        skew = stats.skew(raw, axis=0); kurt = stats.kurtosis(raw, axis=0)
        lo, hi = raw.min(0), raw.max(0); span = hi - lo
        for j, c in enumerate(vc.PRIMARY):
            sk.append(dict(grid=gname, benchmark=c, skewness=skew[j], excess_kurtosis=kurt[j],
                           share_top_tenth_of_range=float((raw[:, j] >= hi[j] - 0.1 * span[j]).mean()),
                           share_bottom_tenth_of_range=float((raw[:, j] <= lo[j] + 0.1 * span[j]).mean())))
        for how in ("identity", "logit", "rank", "normal"):
            for scale in ("raw", "dateadj"):
                Z = vc.zmat(transform(raw, how)); X = vc.date_adjust(Z, days) if scale == "dateadj" else Z
                R = np.corrcoef(X, rowvar=False); E = v7_v11.resid_matrix(R, "factor"); e = E[IU]
                rs, rp, ps, pp = mantel(e, skew, default_rng(42))
                eig2, ax, axr, axp, v2 = axis(R, skew, default_rng(43))
                lam = vc.ml_fast(R, 1)[0][:, 0]; lam = lam * np.sign(lam.sum()); wts = np.linalg.solve(R, lam); wts = wts / wts.sum()
                for j, c in enumerate(vc.PRIMARY):
                    ax_rows.append(dict(grid=gname, transform=how, scale=scale, benchmark=c, skewness=skew[j], second_axis=float(v2[j]), loading_one_factor=float(lam[j]), weight_one_factor_score=float(wts[j])))
                fa2 = vc.fa_fit(X, 2, "oblimin"); dl = fa2.loadings_[:, 1] - fa2.loadings_[:, 0]
                T, t, rank, share, gap = v7_v11.block_stats_from_E(E, 4)
                members = pd.Series([len(E4 & set(v7_v11.BLOCKS[4][i])) for i in np.argsort(-T)[:rank]]).value_counts()
                rows.append(dict(grid=gname, transform=how, scale=scale, spearman=rs, pearson=rp, p_spearman=ps, p_pearson=pp, permutations=NPERM,
                                 mean_abs_residual=float(np.abs(e).mean()), max_residual=float(e.max()), min_residual=float(e.min()),
                                 eig2=eig2, axis_skew=ax, axis_skew_rank=axr, p_axis_skew=axp,
                                 twofactor_loading_difference_vs_skew=float(abs(np.corrcoef(dl, skew)[0, 1])), twofactor_factor_correlation=float(fa2.phi_[0, 1]),
                                 onefactor_weight_tbhard_tbv21_gdpval=float(wts[AG].sum()), onefactor_weight_max=float(wts.max()), onefactor_weight_max_benchmark=vc.PRIMARY[int(wts.argmax())],
                                 rank_economic4=int(rank), **{f"blocks_at_or_above_with_{m}_economic": int(members.get(m, 0)) for m in range(5)}))
            print(gname, how, flush=True)
    S = pd.DataFrame(rows); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u5_shape.csv", index=False)
    K = pd.DataFrame(sk); K["status"] = "unplanned"; K.to_csv(f"{OUT}/u5_skew.csv", index=False)
    Ax = pd.DataFrame(ax_rows); Ax["status"] = "unplanned"; Ax.to_csv(f"{OUT}/u5_axis.csv", index=False)
    return S, K


if __name__ == "__main__":
    S, K = main(); pd.set_option("display.width", 250)
    print(S.drop(columns=["status", "permutations"]).round(3).to_string(index=False))
    print(K.round(3).to_string(index=False))
