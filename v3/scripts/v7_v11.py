"""V7 (block distinctiveness without a retention rule, label-free grouping) and V11 (planned check R5)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, itertools, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
import v3core as vc

from v3paths import RESULTS as OUT
P = len(vc.PRIMARY)
BLOCKS = {m: np.array(list(itertools.combinations(range(P), m))) for m in (4, 5)}
IND = {m: np.zeros((len(b), P)) for m, b in BLOCKS.items()}
for m, b in BLOCKS.items():
    for r, combo in enumerate(b):
        IND[m][r, combo] = 1.0
E4 = tuple(sorted(vc.PRIMARY.index(x) for x in vc.ECON4)); E5 = tuple(sorted(vc.PRIMARY.index(x) for x in vc.ECON5))
POS = {4: int(np.flatnonzero((BLOCKS[4] == E4).all(1))[0]), 5: int(np.flatnonzero((BLOCKS[5] == E5).all(1))[0])}


def resid_matrix(R, how):
    if how == "factor":
        lam = vc.ml_fast(R, 1)[0][:, 0]
        return R - np.outer(lam, lam)
    w, V = np.linalg.eigh(R)
    return R - w[-1] * np.outer(V[:, -1], V[:, -1])


def block_stats_from_E(E, m):
    M = IND[m]
    T = (np.einsum("bi,bi->b", M @ E, M) - M @ np.diag(E)) / (m * (m - 1))
    t = T[POS[m]]
    return T, float(t), int((T > t).sum() + 1), float((T >= t).mean()), float(t - np.median(T))


def block_stats(R, how, m):
    return block_stats_from_E(resid_matrix(R, how), m)


def prepared(G, scale):
    Z = vc.zmat(G[vc.PRIMARY].values)
    return Z, G["days"].values, scale


def corr_of(Z, days, scale, idx=None):
    if idx is not None:
        Z, days = Z[idx], days[idx]
    X = vc.date_adjust(Z, days) if scale == "dateadj" else Z
    return np.corrcoef(X, rowvar=False)


def v7_main(B=2000):
    t0 = time.time(); df = vc.load(); rows, tops, boots = [], [], []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G)
        units = [("configuration", None), ("base_model", G["base"].values), ("developer", G["developer"].values)]
        if gname == "G89":
            units = units[1:]
        for scale in ("raw", "dateadj"):
            Z, days, _ = prepared(G, scale); R = corr_of(Z, days, scale)
            for how in ("factor", "pc1"):
                for m in (4, 5):
                    T, t, rank, share, gap = block_stats(R, how, m)
                    rows.append(dict(matrix=f"{gname}_{scale}", residual=how, block_size=m, n_blocks=len(T), T_economic=t,
                                     rank=rank, share_at_or_above=share, T_minus_median=gap, T_median=float(np.median(T)),
                                     T_max=float(T.max())))
                    for r in np.argsort(T)[::-1][:5]:
                        tops.append(dict(matrix=f"{gname}_{scale}", residual=how, block_size=m, T=float(T[r]),
                                         block=",".join(vc.PRIMARY[i] for i in BLOCKS[m][r])))
            for unit, labels in units:
                rng = default_rng(42)
                if labels is None:
                    draws = [rng.integers(0, n, n) for _ in range(B)]
                else:
                    labs, inv = np.unique(labels.astype(str), return_inverse=True)
                    mem = [np.flatnonzero(inv == g) for g in range(len(labs))]
                    draws = [np.concatenate([mem[g] for g in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
                both = {4: [], 5: []}
                for ix in draws:                       # one one-factor fit per resample serves both block sizes
                    E = resid_matrix(corr_of(Z, days, scale, ix), "factor")
                    for m in (4, 5):
                        both[m].append(block_stats_from_E(E, m)[1:])
                for m in (4, 5):
                    res = np.array(both[m])
                    rows_b = dict(matrix=f"{gname}_{scale}", residual="factor", block_size=m, unit=unit,
                                  share_lo=float(np.percentile(res[:, 2], 2.5)), share_med=float(np.median(res[:, 2])),
                                  share_hi=float(np.percentile(res[:, 2], 97.5)),
                                  share_le_005=float((res[:, 2] <= 0.05).mean()),
                                  gap_lo=float(np.percentile(res[:, 3], 2.5)), gap_hi=float(np.percentile(res[:, 3], 97.5)))
                    boots.append(rows_b)
            print(f"[{time.time()-t0:4.0f}s] block test {gname} {scale}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/v7_block_test.csv", index=False)
    pd.DataFrame(tops).to_csv(f"{OUT}/v7_top_blocks.csv", index=False)
    pd.DataFrame(boots).to_csv(f"{OUT}/v7_block_bootstrap.csv", index=False)
    # label-free grouping on date-adjusted G96
    G = vc.grid(df, "G96"); Z, days, _ = prepared(G, "dateadj"); n = len(G)
    def clusters(R, k):
        Dm = 1 - R; np.fill_diagonal(Dm, 0)
        return fcluster(linkage(squareform(Dm, checks=False), method="average"), k, criterion="maxclust")
    R = corr_of(Z, days, "dateadj")
    tax = [vc.TAXONOMY[c] for c in vc.PRIMARY]; econ = [c in vc.ECON4 for c in vc.PRIMARY]
    cl = []
    for k in (2, 3, 4, 5):
        lab = clusters(R, k)
        cl.append(dict(cut=k, ari_taxonomy=adjusted_rand_score(tax, lab), ari_economic=adjusted_rand_score(econ, lab),
                       groups=" | ".join(",".join(c for c, l in zip(vc.PRIMARY, lab) if l == g) for g in sorted(set(lab)))))
    pd.DataFrame(cl).to_csv(f"{OUT}/v7_clusters.csv", index=False)
    rng = default_rng(42); co = np.zeros((P, P)); alone = with_tbh = 0
    e4, e5 = set(E4), set(E5)
    for _ in range(B):
        ix = rng.integers(0, n, n); lab = clusters(corr_of(Z, days, "dateadj", ix), 3)
        co += (lab[:, None] == lab[None, :])
        sets = [set(np.flatnonzero(lab == g)) for g in set(lab)]
        alone += e4 in sets; with_tbh += e5 in sets
    C = pd.DataFrame(co / B, index=vc.PRIMARY, columns=vc.PRIMARY); C.to_csv(f"{OUT}/v7_coclustering.csv")
    pd.DataFrame([dict(share_economic4_alone=alone / B, share_economic4_with_tbh_only=with_tbh / B, B=B)]).to_csv(
        f"{OUT}/v7_cluster_shares.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(tops), pd.DataFrame(boots), pd.DataFrame(cl), alone / B, with_tbh / B


def v11_main(B=2000):
    df = vc.load(); D = vc.grid(df, "D409"); Dd = vc.grid(df, "D_dedup9")
    Z = pd.DataFrame(vc.zmat(D[vc.DENSE9].values), columns=vc.DENSE9)
    D = D.assign(**{f"z_{c}": Z[c].values for c in vc.DENSE9})
    lam9 = vc.fa_fit(vc.zmat(Dd[vc.DENSE9].values), 1, None).loadings_[:, 0]
    lam9 = lam9 * np.sign(lam9.sum()); u = lam9 / np.linalg.norm(lam9)
    pairs = []
    for b, g in D.groupby("base"):
        r = g[g.isReasoning.astype(bool)]; nr = g[~g.isReasoning.astype(bool)]
        if len(r) and len(nr):
            pick = lambda s: s.sort_values(["intelligenceIndex", "slug"], ascending=[False, True]).iloc[0]
            a, c = pick(r), pick(nr)
            d = np.array([a[f"z_{x}"] - c[f"z_{x}"] for x in vc.DENSE9])
            pairs.append(dict(base=b, developer=a["developer"], reasoning=a["name"], other=c["name"],
                              **{f"d_{x}": d[i] for i, x in enumerate(vc.DENSE9)}))
    Pm = pd.DataFrame(pairs); Dm = Pm[[f"d_{x}" for x in vc.DENSE9]].values; m = len(Pm)
    def stats(ix):
        mean = Dm[ix].mean(0)
        return np.r_[mean, mean @ u / np.linalg.norm(mean)]
    point = stats(np.arange(m)); out = []
    for unit, labels in (("base_model", None), ("developer", Pm["developer"].values)):
        rng = default_rng(42)
        if labels is None:
            draws = [rng.integers(0, m, m) for _ in range(B)]
        else:
            labs, inv = np.unique(labels.astype(str), return_inverse=True)
            mem = [np.flatnonzero(inv == g) for g in range(len(labs))]
            draws = [np.concatenate([mem[g] for g in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
        bs = np.array([stats(ix) for ix in draws]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for i, name in enumerate(vc.DENSE9 + ["cosine_mean_shift_with_loadings"]):
            out.append(dict(quantity=name, unit=unit, value=point[i], ci_lo=lo[i], ci_hi=hi[i]))
    S = pd.DataFrame(out)
    share = (Dm @ u) ** 2 / (Dm ** 2).sum(1)
    cov = np.cov(Dm, rowvar=False); w, V = np.linalg.eigh(cov); w, V = w[::-1], V[:, ::-1]
    extra = dict(n_pairs=m, n_developers=int(Pm.developer.nunique()), share_along_mean=float(share.mean()),
                 share_q25=float(np.percentile(share, 25)), share_median=float(np.median(share)),
                 share_q75=float(np.percentile(share, 75)), eig_share_1=float(w[0] / w.sum()),
                 eig_share_2=float(w[1] / w.sum()), eig_share_3=float(w[2] / w.sum()),
                 cosine_first_eigvec_with_loadings=float(abs(V[:, 0] @ u)),
                 mean_shift_norm=float(np.linalg.norm(Dm.mean(0))))
    sparse = []
    for c in ("gdpval_elo", "terminalbenchV21", "tauBanking"):
        zc = (df[c] - df[c].mean()) / df[c].std(ddof=0); cnt = 0; diffs = []
        for b, g in df.assign(zc=zc).groupby("base"):
            r = g[g.isReasoning.astype(bool) & g[c].notna()]; nr = g[~g.isReasoning.astype(bool) & g[c].notna()]
            if len(r) and len(nr):
                cnt += 1
                diffs.append(r.sort_values("intelligenceIndex", ascending=False).zc.iloc[0] -
                             nr.sort_values("intelligenceIndex", ascending=False).zc.iloc[0])
        sparse.append(dict(benchmark=c, n_pairs=cnt, mean_shift=float(np.mean(diffs)) if diffs else np.nan))
    Pm.to_csv(f"{OUT}/v11_pairs.csv", index=False); S.to_csv(f"{OUT}/v11_effort_shift.csv", index=False)
    pd.DataFrame([extra]).to_csv(f"{OUT}/v11_effort_summary.csv", index=False)
    pd.DataFrame(sparse).to_csv(f"{OUT}/v11_sparse.csv", index=False)
    pd.DataFrame({"benchmark": vc.DENSE9, "loading_dedup9": lam9}).to_csv(f"{OUT}/v11_loadings9.csv", index=False)
    return S, extra, pd.DataFrame(sparse), lam9


if __name__ == "__main__":
    v7_main(); v11_main()
