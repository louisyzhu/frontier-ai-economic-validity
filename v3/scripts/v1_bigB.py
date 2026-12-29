"""Post-processing, not in the frozen plan: bootstrap limits with B = 200,000.

The frozen plan fixes B = 2,000. A limit that lies within Monte Carlo error of zero can change sign between
bootstrap streams, so for the three main contrasts this script recomputes every interval with B = 200,000 and
estimates the Monte Carlo standard error of each lower limit at B = 2,000 from 100 blocks of 2,000 draws.
It reads the out-of-fold predictions of V1 and refits nothing.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
BBIG, CHUNK = 200_000, 20_000
CONTRASTS = {"mean->f1": ("mean", "f1"), "f1->k3": ("f1", "k3"), "mean->k3": ("mean", "k3")}


def boot(col, groups, rng):
    """BBIG resampled means of col. groups None resamples rows; otherwise whole groups with all their rows."""
    out = []
    if groups is None:
        n = len(col)
        for _ in range(BBIG // CHUNK):
            out.append(col[rng.integers(0, n, (CHUNK, n))].mean(1))
    else:
        labs, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True); g = len(labs)
        gsum = np.bincount(inv, weights=col, minlength=g); gcnt = np.bincount(inv, minlength=g).astype(float)
        for _ in range(BBIG // CHUNK):
            idx = rng.integers(0, g, (CHUNK, g)); out.append(gsum[idx].sum(1) / gcnt[idx].sum(1))
    return np.concatenate(out)


def main():
    df = vc.load(); oof = pd.read_csv(f"{OUT}/oof_linear_V1.csv.gz"); rows = []
    rng = np.random.default_rng(20261227)
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G)
        for ln in ("ridge", "elasticnet"):
            o = oof[(oof.grid == gname) & (oof.learner == ln)]
            for con, (a, b) in CONTRASTS.items():
                D = vc.sq_err_matrix(o, a, ln, vc.PRIMARY, n) - vc.sq_err_matrix(o, b, ln, vc.PRIMARY, n)
                ix = {t: vc.PRIMARY.index(t) for t in vc.PRIMARY}
                sets = {t: [ix[t]] for t in vc.ECON5}
                sets.update({"pooled_economic4": [ix[t] for t in vc.ECON4], "pooled_economic5": [ix[t] for t in vc.ECON5],
                             "pooled_nonecon8": [ix[t] for t in vc.NONECON8]})
                for tname, members in sets.items():
                    col = D[members].mean(0)
                    for unit, groups in (("configuration", None), ("base_model", G["base"].values), ("developer", G["developer"].values)):
                        bs = boot(col, groups, rng); lo, hi = np.percentile(bs, [2.5, 97.5])
                        blocks = np.percentile(bs.reshape(100, 2000), 2.5, axis=1)
                        rows.append(dict(grid=gname, learner=ln, contrast=con, target=tname, unit=unit, B=BBIG, dmse=float(col.mean()), ci_lo=lo, ci_hi=hi,
                                         mcse_lo_at_B2000=float(blocks.std(ddof=1)), share_B2000_blocks_lo_above_zero=float((blocks > 0).mean())))
    R = pd.DataFrame(rows); R["status"] = "post_processing"
    R.to_csv(f"{OUT}/v1_bigB_intervals.csv", index=False)
    # further contrasts on the main grid, drawn from a separate stream so that the table above does not change
    rng2 = np.random.default_rng(20261228); extra = []
    G = vc.grid(df, "G96"); n = len(G); ix = {t: vc.PRIMARY.index(t) for t in vc.PRIMARY}
    for ln in ("ridge", "elasticnet"):
        o = oof[(oof.grid == "G96") & (oof.learner == ln)]
        for con, (a, b) in {"f1->raw": ("f1", "raw"), "k3->raw": ("k3", "raw"), "mean->raw": ("mean", "raw"), "f1->k2": ("f1", "k2"), "f1->k4": ("f1", "k4"), "f1->k5": ("f1", "k5"), "mean->pc1": ("mean", "pc1"), "k3->k3reg": ("k3", "k3reg")}.items():
            D = vc.sq_err_matrix(o, a, ln, vc.PRIMARY, n) - vc.sq_err_matrix(o, b, ln, vc.PRIMARY, n)
            for tname, members in {"pooled_economic4": [ix[t] for t in vc.ECON4], "pooled_nonecon8": [ix[t] for t in vc.NONECON8]}.items():
                col = D[members].mean(0)
                for unit, groups in (("configuration", None), ("base_model", G["base"].values), ("developer", G["developer"].values)):
                    bs = boot(col, groups, rng2); lo, hi = np.percentile(bs, [2.5, 97.5])
                    extra.append(dict(grid="G96", learner=ln, contrast=con, target=tname, unit=unit, B=BBIG, dmse=float(col.mean()), ci_lo=lo, ci_hi=hi))
    X = pd.DataFrame(extra); X["status"] = "post_processing"; X.to_csv(f"{OUT}/v1_bigB_intervals_extra.csv", index=False)
    # the same refinement for the date-adjusted cells of the specification grid (all eleven predictors, random folds)
    o9 = pd.read_csv(f"{OUT}/oof_linear_V9.csv.gz"); rows9 = []
    o9 = o9[(o9.pool == "eleven") & (o9.scale == "dateadj") & (o9.scheme == "random")]
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G)
        for ln in ("ridge", "elasticnet"):
            o = o9[(o9.grid == gname) & (o9.learner == ln)]
            for con, (a, b) in CONTRASTS.items():
                D = vc.sq_err_matrix(o, a, ln, vc.PRIMARY, n) - vc.sq_err_matrix(o, b, ln, vc.PRIMARY, n)
                ix = {t: vc.PRIMARY.index(t) for t in vc.PRIMARY}
                sets = {t: [ix[t]] for t in vc.ECON5}
                sets.update({"pooled_economic4": [ix[t] for t in vc.ECON4], "pooled_economic5": [ix[t] for t in vc.ECON5],
                             "pooled_nonecon8": [ix[t] for t in vc.NONECON8]})
                for tname, members in sets.items():
                    col = D[members].mean(0)
                    for unit, groups in (("configuration", None), ("base_model", G["base"].values), ("developer", G["developer"].values)):
                        bs = boot(col, groups, rng); lo, hi = np.percentile(bs, [2.5, 97.5])
                        blocks = np.percentile(bs.reshape(100, 2000), 2.5, axis=1)
                        rows9.append(dict(grid=gname, scale="dateadj", learner=ln, contrast=con, target=tname, unit=unit, B=BBIG, dmse=float(col.mean()), ci_lo=lo, ci_hi=hi,
                                          mcse_lo_at_B2000=float(blocks.std(ddof=1)), share_B2000_blocks_lo_above_zero=float((blocks > 0).mean())))
    R9 = pd.DataFrame(rows9); R9["status"] = "post_processing"
    R9.to_csv(f"{OUT}/v9_bigB_intervals_dateadj.csv", index=False)
    return R


if __name__ == "__main__":
    main()
