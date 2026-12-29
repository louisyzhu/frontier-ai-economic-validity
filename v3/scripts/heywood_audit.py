"""Boundary (Heywood-type) solutions among the in-fold k-factor fits.

For every cell of V1, V6 and V9 this script refits the maximum-likelihood factor model on each training fold
with the independent routine vc.ml_fast and counts the folds in which a uniqueness sits at the optimiser's lower
bound of 0.005. Uniquenesses do not depend on the rotation, so the unrotated fit suffices. The flags that
build_reps wrote into the fold-info tables before 27 December 22:12 UTC used factor_analyzer's
get_uniquenesses(), which is wrong for oblique solutions; this table replaces them.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
KS = {"eleven": (1, 2, 3, 4, 5), "nonecon8": (1, 2, 3, 4), "nonecon7": (1, 2, 3)}


def pool_columns(pool, tgt):
    if pool == "eleven":
        return [c for c in vc.PRIMARY if c != tgt]
    if pool == "nonecon8":
        return [c for c in vc.NONECON8 if c != tgt]
    return [c for c in vc.NONECON8 if c not in (tgt, "terminalbenchHard")]


def cell(G, pool, scale, scheme, seed, targets):
    splits, _ = vc.outer_splits(G, scheme, seed)
    days = G["days"].values
    cnt = {k: [0, 0, 0] for k in KS[pool]}          # folds, boundary folds, optimiser failures
    for tgt in targets:
        Z = G[pool_columns(pool, tgt)].astype(float).values
        for tr, te in splits:
            A = vc.zmat(Z[tr])
            if scale == "dateadj":
                A = vc.date_adjust(A, days[tr])
            R = np.corrcoef(A, rowvar=False)
            for k in KS[pool]:
                L, psi, F, ok = vc.ml_fast(R, k)
                cnt[k][0] += 1; cnt[k][1] += int(psi.min() <= vc.HEYWOOD_TOL); cnt[k][2] += int(not ok)
    return cnt


def main():
    t0 = time.time(); df = vc.load()
    grids = {g: vc.grid(df, g) for g in ("G96", "G89", "G86")}
    cells = []
    for pool in ("eleven", "nonecon8", "nonecon7"):
        targets = vc.PRIMARY if pool == "eleven" else vc.ECON4
        for scale in ("raw", "dateadj"):
            for gname, scheme in (("G96", "random"), ("G96", "group_base"), ("G96", "lodo"), ("G89", "random"), ("G89", "lodo")):
                cells.append((gname, pool, scale, scheme, 0, targets))
    cells.append(("G86", "eleven", "raw", "random", 0, vc.PRIMARY))
    cells += [("G96", "eleven", "raw", "random", s, vc.PRIMARY) for s in range(1, 20)]
    rows = []
    for gname, pool, scale, scheme, seed, targets in cells:
        for k, (n, h, bad) in cell(grids[gname], pool, scale, scheme, seed, targets).items():
            rows.append(dict(grid=gname, pool=pool, scale=scale, scheme=scheme, repetition=seed, k=k, n_folds=n,
                             n_boundary=h, share_boundary=h / n, n_optimiser_failures=bad))
    H = pd.DataFrame(rows); H.to_csv(f"{OUT}/heywood_audit.csv", index=False)
    print(f"[{time.time()-t0:4.0f}s] heywood audit: {len(cells)} cells, {int(H.n_folds.sum())} fits", flush=True)
    return H


if __name__ == "__main__":
    main()
