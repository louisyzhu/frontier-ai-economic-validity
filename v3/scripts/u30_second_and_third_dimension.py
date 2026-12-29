"""Unplanned follow-up U30. Does a failure of the first check only mean that the second dimension is unstable?

The first check compares the weights of the second dimension on the reported scale with those on ranks. In some tables the second and
the third eigenvalue on ranks lie close together, and the two dimensions can then rotate into each other. A low congruence could reflect
this rotation and not a change of content. For every score table and for ranks and normal scores, this script gives the eigenvalues two to four
and the length of the projection of the reported second dimension (a unit vector of weights) on the plane that the second and third dimensions of
the other scale span. The projection is one if the reported dimension lies in that plane, whatever the rotation within it.
The bootstrap intervals of the congruence itself are in u25_same_dimension.csv.
Output: u30_second_and_third.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import u8_replication as u8
from u5_transforms import transform
from v3paths import RESULTS as OUT


def dims(X):
    w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False)); return w[::-1], V[:, ::-1]


def main():
    rows = []
    for name, X, cols in u8.datasets():
        if name.endswith("all 27 tasks"):
            continue
        X = np.asarray(X, float); v = dims(X)[1][:, 0]; s = np.sign(v * np.sign(v.sum())); s[s == 0] = 1; X = X * s; w0, V0 = dims(X)      # every benchmark points the same way as the first dimension
        for h in ("rank", "normal"):
            w, V = dims(transform(X, h)); c = np.abs(V0[:, 1] @ V)
            rows.append(dict(dataset=name, n_models=X.shape[0], n_benchmarks=X.shape[1], scale=h, eig2_reported=w0[1], eig3_reported=w0[2], eig2=w[1], eig3=w[2], eig4=w[3], congruence_second=c[1], congruence_third=c[2], projection_second_and_third=np.sqrt(c[1] ** 2 + c[2] ** 2), status="unplanned"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    T = main(); T.to_csv(f"{OUT}/u30_second_and_third.csv", index=False); print(T.drop(columns="status").round(2).to_string(index=False))
