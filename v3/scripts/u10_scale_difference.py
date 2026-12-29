"""Unplanned follow-up U10. Tests of the difference between scales.

The main text compares verdicts across scales. A verdict that holds on one scale and fails on another does not show that
the two scales differ, so this script estimates the differences themselves, with the same rows drawn for both scales.

Part 1, prediction. For each contrast between two summaries, the per-row difference in squared error on the reported
scale minus the same quantity on another scale, from the out-of-fold predictions already written. B = 200,000.
Part 2, structure. In every draw of rows, each statistic is recomputed on the reported scale and on the other three:
the second eigenvalue, the absolute correlation of the second eigenvector with skewness, the block statistic T of the
economic four and the share of blocks with a T at least as large. B = 2,000.
Output: u10_prediction_difference.csv, u10_structure_difference.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from scipy.stats import skew
import v3core as vc, bigB_all as bb, v7_v11
from u5_transforms import transform
from v3paths import RESULTS as OUT; SEED = 20261231
CON = ("mean->f1", "f1->k3", "mean->k3", "mean->raw", "mean->bent", "bent->k3")
SCALES = {"logit": ("raw", "logit"), "rank": ("raw", "rank"), "normal": ("raw", "normal"),
          "logit_dateadj": ("dateadj", "logit_dateadj"), "rank_dateadj": ("dateadj", "rank_dateadj"), "normal_dateadj": ("dateadj", "normal_dateadj")}


def units(G):
    n = len(G)
    return (("configuration", np.arange(n).astype(str)), ("base_model", G["base"].values.astype(str)), ("developer", G["developer"].values.astype(str)))


def prediction(grids, B=200_000, chunk=20_000):
    store = {"G96": {}, "G89": {}}
    for cell, d, full, _ in bb.cells():
        g, pool, scale, scheme, rep, learner, variant = cell
        if g not in store or pool != "eleven" or scheme != "random" or rep != 0 or learner not in ("ridge", "none", "isotonic", "mean") or variant != "archived":
            continue
        for (con, ts, t), v in bb.columns_of(d, len(grids[g]), full).items():
            if con in CON and t == "pooled":
                store[g].setdefault((scale, con, ts), v)
    rows = []; rng = np.random.default_rng(SEED)
    for g, S in store.items():
        keys, cols = [], []
        for sc, (base, other) in SCALES.items():
            for con in CON:
                for ts in ("economic4", "economic5", "nonecon8", "all12"):
                    a, b = S.get((base, con, ts)), S.get((other, con, ts))
                    if a is not None and b is not None:
                        keys.append((sc, con, ts)); cols.append(a - b)
        X = np.column_stack(cols)
        for unit, lab in units(grids[g]):
            _, inv = np.unique(lab, return_inverse=True); u = inv.max() + 1; A = np.zeros((u, len(lab))); A[inv, np.arange(len(lab))] = 1
            s, cnt = A @ X, A.sum(1); M = []
            for _ in range(B // chunk):
                c = rng.multinomial(u, np.full(u, 1 / u), size=chunk).astype(float); M.append(((c @ s) / (c @ cnt)[:, None]).astype(np.float32))
            q = np.percentile(np.concatenate(M), [2.5, 97.5], axis=0)
            for j, k in enumerate(keys):
                rows.append(dict(grid=g, scale=k[0], contrast=k[1], target_set=k[2], unit=unit, B=B, difference=X[:, j].mean(), ci_lo=q[0, j], ci_hi=q[1, j], status="unplanned"))
    return pd.DataFrame(rows)


def structure_stats(X, how):
    """Second axis, second eigenvalue and block statistic of one sample on one scale, with the code of the main analysis."""
    R = np.corrcoef(vc.zmat(transform(X, how)), rowvar=False); w, V = np.linalg.eigh(R)
    _, t, _, share, _ = v7_v11.block_stats_from_E(v7_v11.resid_matrix(R, "factor"), 4)
    return np.array([w[-1] / 12, w[-2], abs(np.corrcoef(V[:, -2], skew(X, axis=0))[0, 1]), t, share])


STAT = ["eig1_share", "eig2", "axis_skew", "T_economic4", "share_economic4"]; HOWS = ["identity", "logit", "rank", "normal"]


def structure(grids, B=2000):
    rows = []
    for g in ("G96", "G89"):
        G = grids[g]; X = G[vc.PRIMARY].values.astype(float); obs = np.array([structure_stats(X, h) for h in HOWS])
        for unit, lab in units(G):
            if unit == "base_model":
                continue
            rng = np.random.default_rng(SEED + (unit == "developer")); _, inv = np.unique(lab, return_inverse=True); u = inv.max() + 1; members = [np.flatnonzero(inv == i) for i in range(u)]
            D = np.empty((B, len(HOWS), len(STAT)))
            for b in range(B):
                while True:
                    idx = np.concatenate([members[i] for i in rng.integers(0, u, u)]); Y = X[idx]
                    if (Y.std(0) > 0).all():
                        break
                D[b] = [structure_stats(Y, h) for h in HOWS]
            for i, h in enumerate(HOWS[1:], 1):
                for j, s in enumerate(STAT):
                    d = D[:, i, j] - D[:, 0, j]; lo, hi = np.percentile(d, [2.5, 97.5])
                    rows.append(dict(grid=g, scale=h, statistic=s, unit=unit, B=B, reported=obs[0, j], other=obs[i, j], difference=obs[i, j] - obs[0, j], ci_lo=lo, ci_hi=hi, share_of_draws_above_zero=(d > 0).mean(), status="unplanned"))
            print(g, unit, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = vc.load(); grids = {g: vc.grid(df, g) for g in ("G96", "G89")}
    P = prediction(grids); P.to_csv(f"{OUT}/u10_prediction_difference.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(P[(P.unit != "base_model") & P.contrast.isin(["mean->f1", "bent->k3", "f1->k3"]) & P.target_set.isin(["economic4", "economic5", "nonecon8"])].round(4).to_string(index=False), flush=True)
    S = structure(grids); S.to_csv(f"{OUT}/u10_structure_difference.csv", index=False)
    print(S.round(3).to_string(index=False))
