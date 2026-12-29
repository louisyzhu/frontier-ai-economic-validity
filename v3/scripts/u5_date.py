"""Unplanned follow-up U5, fourth part: release date and distribution facts by scale of measurement.

u5_date.csv: linear R-squared of the one-factor score and of the first principal component on release date, per grid and
scale of measurement (no date adjustment). u5_levels.csv: median, maximum, minimum and number of zeros of every benchmark
on the 96 configurations.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
import v3core as vc
from u5_transforms import transform
from v3paths import RESULTS as OUT


def main():
    df = vc.load(); rows = []
    for g in ("G96", "G89"):
        G = vc.grid(df, g); raw = G[vc.PRIMARY].values.astype(float); d = G["days"].values.astype(float)
        for how in ("identity", "logit", "rank", "normal"):
            Z = vc.zmat(transform(raw, how)); R = np.corrcoef(Z, rowvar=False); lam = vc.ml_fast(R, 1)[0][:, 0]
            f = Z @ np.linalg.solve(R, lam); pc = Z @ np.linalg.eigh(R)[1][:, -1]
            rows.append(dict(grid=g, transform=how, r2_date_one_factor=np.corrcoef(f, d)[0, 1] ** 2, r2_date_first_component=np.corrcoef(pc, d)[0, 1] ** 2, status="unplanned"))
    D = pd.DataFrame(rows); D.to_csv(f"{OUT}/u5_date.csv", index=False)
    G = vc.grid(df, "G96"); L = pd.DataFrame([dict(benchmark=c, median=G[c].median(), maximum=G[c].max(), minimum=G[c].min(), zeros=int((G[c] == 0).sum()), n=len(G)) for c in vc.PRIMARY])
    L.to_csv(f"{OUT}/u5_levels.csv", index=False); return D, L


if __name__ == "__main__":
    D, L = main(); print(D.round(3).to_string(index=False)); print(L.round(3).to_string(index=False))
