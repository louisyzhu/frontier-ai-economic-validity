"""Unplanned follow-up U5, second part (not in the frozen plan): the block statistic, the grouping and the predictive
test on transformed scores.

u5_transforms.py showed that the rank of the economic block under the block statistic changes when each benchmark is
first passed through a monotone transformation. This script documents that dependence in full, on both grids and on
raw and date-adjusted scores, for four scales of measurement:
  identity  the scores as the leaderboard reports them,
  rank      ranks within the grid (the correlation matrix is the Spearman matrix),
  normal    normal scores of the ranks, qnorm((rank - 0.5) / n),
  logit     logit of the ten benchmarks reported as fractions, clipped to [0.005, 0.995].
For every cell it writes
  u5_block.csv            T, rank and share of the economic four and of the five-benchmark block, one factor removed
  u5_block_all.csv        T of every block of four (for the figure)
  u5_block_pairs.csv      the six residual correlations among the economic four
  u5_block_tops.csv       the three blocks of four with the highest T
  u5_block_bootstrap.csv  bootstrap of T and of the share (B = 2,000, the transformation re-applied in every resample)
  u5_clusters.csv         average-linkage groups at three clusters, with bootstrap shares (B = 2,000)
  u5_loadings.csv         oblimin pattern loadings at two and three factors (96 configurations)
and it runs the held-out prediction under ridge on the transformed scores of both grids (oof_linear_U5.csv.gz).
The transformation is applied to the whole grid before the folds are cut, which is the simplest defensible choice for
a sensitivity analysis: it uses no information about which rows are held out beyond their ranks.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
import v3core as vc, v7_v11
from u5_transforms import transform

from v3paths import RESULTS as OUT
P = 12; B = 2000
HOWS = ("identity", "rank", "normal", "logit")
E4 = [vc.PRIMARY.index(c) for c in vc.ECON4]


def corr(raw, days, how, scale, idx=None):
    """Correlation matrix of the transformed (and optionally date-adjusted) scores of the rows idx."""
    if idx is not None:
        raw, days = raw[idx], days[idx]
    Z = vc.zmat(transform(raw, how))
    return np.corrcoef(vc.date_adjust(Z, days) if scale == "dateadj" else Z, rowvar=False)


def clusters(R, k=3):
    Dm = 1 - R; np.fill_diagonal(Dm, 0)
    return fcluster(linkage(squareform(Dm, checks=False), method="average"), k, criterion="maxclust")


def main():
    t0 = time.time(); df = vc.load()
    blk, allT, pairs, tops, boots, clus, loads, oofs = [], [], [], [], [], [], [], []
    tax = [vc.TAXONOMY[c] for c in vc.PRIMARY]; econ = [c in vc.ECON4 for c in vc.PRIMARY]
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G); raw = G[vc.PRIMARY].values.astype(float); days = G["days"].values
        units = [("configuration", None), ("developer", G["developer"].values.astype(str))]
        for how in HOWS:
            for scale in ("raw", "dateadj"):
                R = corr(raw, days, how, scale); E = v7_v11.resid_matrix(R, "factor")
                row = dict(grid=gname, transform=how, scale=scale)
                for m in (4, 5):
                    T, t, rank, share, gap = v7_v11.block_stats_from_E(E, m)
                    row.update({f"T_m{m}": t, f"rank_m{m}": rank, f"share_m{m}": share, f"n_blocks_m{m}": len(T), f"T_max_m{m}": float(T.max()), f"T_median_m{m}": float(np.median(T))})
                    if m == 4:
                        for i, b in enumerate(v7_v11.BLOCKS[4]):
                            allT.append(dict(grid=gname, transform=how, scale=scale, block=",".join(vc.PRIMARY[j] for j in b), T=float(T[i]), economic=bool(i == v7_v11.POS[4])))
                        for i in np.argsort(-T)[:3]:
                            tops.append(dict(grid=gname, transform=how, scale=scale, T=float(T[i]), block=",".join(vc.PRIMARY[j] for j in v7_v11.BLOCKS[4][i])))
                blk.append(row)
                for a in range(4):
                    for b in range(a + 1, 4):
                        pairs.append(dict(grid=gname, transform=how, scale=scale, a=vc.ECON4[a], b=vc.ECON4[b], residual=float(E[E4[a], E4[b]]), correlation=float(R[E4[a], E4[b]])))
                lab = clusters(R)
                crow = dict(grid=gname, transform=how, scale=scale, ari_taxonomy=adjusted_rand_score(tax, lab), ari_economic=adjusted_rand_score(econ, lab),
                            groups=" | ".join(",".join(c for c, l in zip(vc.PRIMARY, lab) if l == g) for g in sorted(set(lab))))
                for unit, labels in units:
                    rng = default_rng(42)
                    if labels is None:
                        draws = [rng.integers(0, n, n) for _ in range(B)]
                    else:
                        labs, inv = np.unique(labels, return_inverse=True); mem = [np.flatnonzero(inv == g) for g in range(len(labs))]
                        draws = [np.concatenate([mem[g] for g in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
                    res = []; alone = tbh = together = 0
                    for ix in draws:
                        Rb = corr(raw, days, how, scale, ix)
                        res.append(v7_v11.block_stats_from_E(v7_v11.resid_matrix(Rb, "factor"), 4)[1:])
                        if unit == "configuration":
                            lb = clusters(Rb); sets = [set(np.flatnonzero(lb == g)) for g in set(lb)]
                            alone += set(v7_v11.E4) in sets; tbh += set(v7_v11.E5) in sets; together += len(set(lb[E4])) == 1
                    res = np.array(res)
                    boots.append(dict(grid=gname, transform=how, scale=scale, unit=unit, B=B, T_lo=float(np.percentile(res[:, 0], 2.5)), T_hi=float(np.percentile(res[:, 0], 97.5)),
                                      share_lo=float(np.percentile(res[:, 2], 2.5)), share_med=float(np.median(res[:, 2])), share_hi=float(np.percentile(res[:, 2], 97.5)),
                                      share_le_005=float((res[:, 2] <= 0.05).mean()), T_gt_0=float((res[:, 0] > 0).mean())))
                    if unit == "configuration":
                        crow.update(B=B, share_economic4_alone=alone / B, share_economic4_with_tbh_only=tbh / B, share_economic4_in_one_group=together / B)
                clus.append(crow)
                if gname == "G96":
                    X = vc.zmat(transform(raw, how)); X = vc.date_adjust(X, days) if scale == "dateadj" else X
                    for k in (2, 3):
                        fa = vc.fa_fit(X, k, "oblimin")
                        for j, c in enumerate(vc.PRIMARY):
                            for f in range(k):
                                loads.append(dict(grid=gname, transform=how, scale=scale, k=k, benchmark=c, factor=f + 1, loading=float(fa.loadings_[j, f])))
                print(f"[{time.time()-t0:5.0f}s] {gname} {how} {scale}", flush=True)
            if how != "identity":
                Gt = G.copy(); Gt[vc.PRIMARY] = transform(raw, how)
                for scale in ("raw", "dateadj"):
                    oof, _ = vc.run_lobo(Gt, vc.PRIMARY, "eleven", ["mean", "f1", "kpa", "k3", "raw"], ["ridge"], scale=scale)
                    oof.insert(0, "grid", gname); oof.insert(0, "pool", "eleven"); oof.insert(0, "scale", how if scale == "raw" else f"{how}_dateadj")
                    oof.insert(0, "scheme", "random"); oof.insert(0, "repetition", 0); oof.insert(0, "item", "U5")
                    oofs.append(oof)
                print(f"[{time.time()-t0:5.0f}s] {gname} {how} prediction", flush=True)
    for name, rows in (("u5_block", blk), ("u5_block_all", allT), ("u5_block_pairs", pairs), ("u5_block_tops", tops), ("u5_block_bootstrap", boots), ("u5_clusters", clus), ("u5_loadings", loads)):
        d = pd.DataFrame(rows); d["status"] = "unplanned"; d.to_csv(f"{OUT}/{name}.csv", index=False)
    pd.concat(oofs, ignore_index=True).to_csv(f"{OUT}/oof_linear_U5.csv.gz", index=False)
    return pd.DataFrame(blk), pd.DataFrame(boots), pd.DataFrame(clus)


if __name__ == "__main__":
    b, bo, c = main(); pd.set_option("display.width", 250)
    print(b[["grid", "transform", "scale", "T_m4", "rank_m4", "share_m4", "T_m5", "rank_m5", "share_m5"]].round(4).to_string(index=False))
    print(bo.round(3).to_string(index=False))
    print(c[["grid", "transform", "scale", "share_economic4_alone", "share_economic4_in_one_group", "groups"]].to_string(index=False))
