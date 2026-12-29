"""Unplanned follow-up U11. Is a model's score on the second axis a curved function of its score on the first?

Principal-component scores are uncorrelated by construction, so a straight line explains none of the second axis. If the
second axis is the bend between easy and hard benchmarks, a parabola in the first-axis score explains much of it (the
horseshoe of ordination methods). The statistic is the R-squared of a quadratic regression of second-axis scores on
first-axis scores, on the reported scale and on normal scores, on every score table of the replication, with the
one-dimension reference of each table (1,000 samples, observed score distributions) for both scales.
Output: u11_second_on_first.csv, u11_points.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import v3core as vc, u8_replication as u8
from u5_transforms import transform
from v3paths import RESULTS as OUT; NREF, SEED = 1000, 20261232


def curve(X):
    """R-squared of second-axis scores on a parabola in first-axis scores; the two score vectors."""
    Z = vc.zmat(X); w, V = np.linalg.eigh(np.corrcoef(Z, rowvar=False)); a = Z @ V[:, -1]; b = Z @ V[:, -2]; a = a * np.sign(V[:, -1].sum())
    D = np.column_stack([np.ones_like(a), a, a ** 2]); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    return 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean())), a, b


if __name__ == "__main__":
    rows, pts = [], []
    for i, (name, X, cols) in enumerate(u8.datasets()):
        X = np.asarray(X, float); n, p = X.shape
        w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False)); s = np.sign(V[:, -1] * np.sign(V[:, -1].sum())); s[s == 0] = 1; X = X * s
        N = transform(X, "normal"); r_rep, a, b = curve(X); r_nor, an, bn = curve(N)
        lam = u8.paf1(np.corrcoef(vc.zmat(N), rowvar=False)); srt = np.sort(X, axis=0); rng = np.random.default_rng(SEED + i); ref = np.empty((NREF, 2))
        for k in range(NREF):
            L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); Y = np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0)
            ref[k] = curve(Y)[0], curve(transform(Y, "normal"))[0]
        q = np.percentile(ref, [5, 50, 95], axis=0)
        rows.append(dict(dataset=name, n_models=n, n_benchmarks=p, r2_reported=r_rep, r2_normal=r_nor, ref_rep_p05=q[0, 0], ref_rep_p50=q[1, 0], ref_rep_p95=q[2, 0],
                         ref_nor_p05=q[0, 1], ref_nor_p50=q[1, 1], ref_nor_p95=q[2, 1], status="unplanned"))
        if name.startswith("AA-96"):
            pts = pd.DataFrame(dict(row=np.arange(n), first_reported=a, second_reported=b, first_normal=an, second_normal=bn))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/u11_second_on_first.csv", index=False); pts.to_csv(f"{OUT}/u11_points.csv", index=False)
    pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))
