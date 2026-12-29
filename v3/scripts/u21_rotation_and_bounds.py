"""Unplanned follow-up U21. Four small checks that the critical readings asked for.

A. Rotation. The oblimin criterion of a two-factor solution can have more than one minimum. This script maps it over
   every pair of rotation angles, on each scale and with and without date adjustment, and lists each minimum with its
   criterion, the correlation of the factors and where the benchmarks load. The published table prints the lowest one.
B. The highest ordinary correlation that the scores of GPQA Diamond and CritPt could have, if both benchmarks put the
   configurations in the same order (both columns sorted). It needs no factor model.
C. The share of a factor specific to the economic four whose median block statistic equals the upper limit of the
   interval over developers, read from the calibration curves of U6 and U6b.
D. The loadings of the four on a factor of their own that a share of 5, 10, 15 and 20% implies.
Output: u21_rotation.csv, u21_rotation_loadings.csv, u21_attainable.csv, u21_developer_limit.csv, u21_specific_loadings.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
import v3core as vc
from u12_parabola_scales import rescale
from v3paths import RESULTS as OUT; COLS = list(vc.PRIMARY); SC = ("reported", "logit", "rank", "normal"); NM = {"reported": "identity", "logit": "logit", "rank": "rank", "normal": "normal"}


def rotate(A, a, b):
    """Pattern loadings and factor correlation for factor axes at angles a and b (columns of T have unit length)."""
    T = np.array([[np.cos(a), np.cos(b)], [np.sin(a), np.sin(b)]]); return A @ np.linalg.inv(T).T, T.T @ T


def crit(A, x):
    s = np.sin(x[1] - x[0])
    if abs(s) < 1e-3:
        return 1e6
    L = rotate(A, *x)[0]; return float((L[:, 0] ** 2 * L[:, 1] ** 2).sum() / 2)


def minima(A, grid=181):
    """Every minimum of the oblimin criterion over the two angles, found from the local minima of a grid and refined."""
    g = np.linspace(0, np.pi, grid, endpoint=False); F = np.array([[crit(A, (a, b)) for b in g] for a in g]); out = []
    for i in range(grid):
        for j in range(grid):
            nb = [F[(i + di) % grid, (j + dj) % grid] for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
            if F[i, j] < 1e5 and F[i, j] <= min(nb):
                r = minimize(lambda x: crit(A, x), [g[i], g[j]], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=4000)); L, P = rotate(A, *r.x)
                s = np.sign(L.sum(0)); s[s == 0] = 1; L = L * s; P = P * np.outer(s, s); o = np.argsort(-np.abs(L[COLS.index("gpqa")])); L, P = L[:, o], P[np.ix_(o, o)]
                if not any(abs(r.fun - f) < 1e-6 and np.abs(L - M).max() < 1e-3 for f, M, _ in out):
                    out.append((r.fun, L, P[0, 1]))
    return sorted(out, key=lambda t: t[0])


def main():
    G = vc.grid(vc.load(), "G96"); X = G[COLS].values.astype(float); days = G["days"].values; rows, load = [], []
    for h in SC:
        Z = vc.zmat(rescale(X, h, COLS))
        for dt, M in (("raw", Z), ("dateadj", vc.date_adjust(Z, days))):
            R = np.corrcoef(M, rowvar=False); L0, psi = vc.ml_multistart(R, 2, 0.005, 100, seed=2)[:2]; h2 = np.sqrt((L0 ** 2).sum(1)); u = 1 - h2 ** 2
            for norm, A in (("Kaiser", L0 / h2[:, None]), ("none", L0)):
                for m, (f, L, phi) in enumerate(minima(A)):
                    L = L * (h2[:, None] if norm == "Kaiser" else 1); top = np.abs(L).argmax(1); g, c = COLS.index("gpqa"), COLS.index("critpt")
                    rows.append(dict(scale=h, dates=dt, normalisation=norm, minimum=m + 1, criterion=f, factor_correlation=phi, on_gpqa_factor=int((top == top[g]).sum()), gpqa_and_critpt_together=bool(top[g] == top[c]), smallest_uniqueness=float(u.min()), boundary=bool(u.min() < 0.0051), status="unplanned"))
                    load += [dict(scale=h, dates=dt, normalisation=norm, minimum=m + 1, benchmark=b, factor_A=L[i, 0], factor_B=L[i, 1]) for i, b in enumerate(COLS)]
    x, y = G["gpqa"].values, G["critpt"].values; r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    att = pd.DataFrame([dict(pair="GPQA Diamond and CritPt", ordinary=r(x, y), rank=r(rankdata(x), rankdata(y)), highest_attainable=r(np.sort(x), np.sort(y)), share_of_attainable=r(x, y) / r(np.sort(x), np.sort(y)), status="unplanned")])
    B = pd.read_csv(f"{OUT}/u5_block_bootstrap.csv"); C, D = pd.read_csv(f"{OUT}/u6_block_summary.csv"), pd.read_csv(f"{OUT}/u6b_block_summary.csv"); lim = []
    for h, s in (("identity", "raw"), ("normal", "raw"), ("identity", "dateadj"), ("normal", "dateadj")):
        for unit in ("configuration", "developer"):
            hi = B[(B.grid == "G96") & (B["transform"] == h) & (B["scale"] == s) & (B.unit == unit)].T_hi.item()
            K = D[D.statistic_scale == {"identity": "reported", "normal": "normal"}[h]] if s == "raw" else C[(C["transform"] == h) & (C["scale"] == s)]
            K = K.sort_values("rho"); lim.append(dict(transform=h, dates=s, unit=unit, T_hi=hi, share_with_that_median=float(np.interp(hi, K.T_p50, K.rho)), beyond_grid=bool(hi > K.T_p50.max()), status="unplanned"))
    lam = np.abs(vc.ml_fast(np.corrcoef(vc.zmat(rescale(X, "normal", COLS)), rowvar=False), 1)[0][:, 0]); e = lam[[COLS.index(b) for b in vc.ECON4]]
    sp = pd.DataFrame([dict(share=s, lowest_loading=np.sqrt(s) * e.min(), highest_loading=np.sqrt(s) * e.max(), status="unplanned") for s in (0.05, 0.1, 0.15, 0.2)])
    return pd.DataFrame(rows), pd.DataFrame(load), att, pd.DataFrame(lim), sp


if __name__ == "__main__":
    R, L, A, D, S = main(); R.to_csv(f"{OUT}/u21_rotation.csv", index=False); L.to_csv(f"{OUT}/u21_rotation_loadings.csv", index=False); A.to_csv(f"{OUT}/u21_attainable.csv", index=False); D.to_csv(f"{OUT}/u21_developer_limit.csv", index=False); S.to_csv(f"{OUT}/u21_specific_loadings.csv", index=False)
    pd.set_option("display.width", 220); print(R.round(4).to_string(index=False)); print(A.round(4).to_string(index=False)); print(D.round(4).to_string(index=False)); print(S.round(3).to_string(index=False))
    q = L[(L.dates == "raw") & (L.normalisation == "Kaiser") & (L.minimum == 1)]; print(q.pivot(index="benchmark", columns="scale", values=["factor_A", "factor_B"]).round(2).to_string())
