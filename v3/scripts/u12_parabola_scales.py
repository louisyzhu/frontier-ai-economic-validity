"""Unplanned follow-up U12. The parabola of U11 on every scale, with intervals.

U11 gives the share of the second axis that a parabola in the first explains on two scales, as point estimates. The
main text compares four scales, so this script adds the other two, the date-adjusted scores and the plan's unit, and
it estimates the uncertainty of the shares and of the differences between scales.

Part 1. The share for G96, G89 and the 409-configuration cut on the reported scale, logits, ranks and normal scores,
        with and without a linear trend in release date.
Part 2. The one-dimension reference of the 96 configurations on all four scales (1,000 samples, the sampler of U11).
Part 3. Paired bootstrap over configurations or developers (B = 10,000). In every draw each scale is recomputed from
        the drawn rows, and the difference between scales comes from the same rows.
Output: u12_parabola_scales.csv, u12_parabola_reference.csv, u12_parabola_bootstrap.csv, u12_benchmarks.csv (mean,
median and best score of each benchmark, its coefficient on the second axis, its skewness on two scales).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata, norm, skew
import v3core as vc, u8_replication as u8
from u11_second_on_first import curve
from v3paths import RESULTS as OUT; SEED = 20261233; NREF, B = 1000, 10_000
HOWS = ("reported", "logit", "rank", "normal")
NOT_FRACTION = ("omniscience", "gdpval_elo")


def quartic(X):
    """As curve(), with a polynomial of degree four. A richer curve can only explain more, so the parabola is a lower bound."""
    _, a, b = curve(X); a = (a - a.mean()) / a.std(); D = np.vander(a, 5); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    return 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean()))


def rescale(X, how, cols):
    X = np.asarray(X, float)
    if how == "reported":
        return X
    if how == "logit":
        Y = X.copy()
        for j, c in enumerate(cols):
            if c not in NOT_FRACTION:
                q = np.clip(X[:, j], 0.005, 0.995); Y[:, j] = np.log(q / (1 - q))
        return Y
    R = rankdata(X, axis=0)
    return R if how == "rank" else norm.ppf((R - 0.5) / len(X))


def shares(X, cols):
    return np.array([curve(rescale(X, h, cols))[0] for h in HOWS])


def points(df):
    """G96, G89 and D409 with their benchmark names, and the release day of every row."""
    out = []
    for g in ("G96", "G89"):
        G = vc.grid(df, g); out.append((g, G, list(vc.PRIMARY)))
    out.append(("D409", vc.grid(df, "D409"), list(vc.DENSE9))); return out


def main():
    df = vc.load(); P = points(df); rows = []
    for g, G, cols in P:
        X = G[cols].values.astype(float)
        for h in HOWS:
            Z = vc.zmat(rescale(X, h, cols)); a = vc.date_adjust(Z, G["days"].values)
            for s, M in (("raw", Z), ("dateadj", a)):
                e = np.linalg.eigvalsh(np.corrcoef(M, rowvar=False)); rows.append(dict(grid=g, n=len(G), p=len(cols), scale=h, date=s, r2=curve(M)[0], r2_quartic=quartic(M), eig2=e[-2], eig3=e[-3], status="unplanned"))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/u12_parabola_scales.csv", index=False)
    u = pd.read_csv(f"{OUT}/u11_second_on_first.csv").set_index("dataset")
    for g, d in (("G96", "AA-96 (main grid)"), ("D409", "AA-409")):
        for h, c in (("reported", "r2_reported"), ("normal", "r2_normal")):
            assert abs(R[(R.grid == g) & (R["scale"] == h) & (R.date == "raw")].r2.item() - u.loc[d, c]) < 1e-9, (g, h)
    G, cols = P[0][1], P[0][2]; X = G[cols].values.astype(float)
    Z = vc.zmat(X); V = np.linalg.eigh(np.corrcoef(Z, rowvar=False))[1][:, -2]; V = V * np.sign(V[cols.index("critpt")])
    pd.DataFrame([dict(benchmark=c, fraction=c not in NOT_FRACTION, mean=X[:, j].mean(), median=np.median(X[:, j]), best=X[:, j].max(), second_axis=V[j], skew_reported=skew(X[:, j]), skew_logit=skew(rescale(X, "logit", cols)[:, j]), status="unplanned") for j, c in enumerate(cols)]).to_csv(f"{OUT}/u12_benchmarks.csv", index=False)
    # reference
    G, cols = P[0][1], P[0][2]; X = G[cols].values.astype(float); n, p = X.shape
    lam = u8.paf1(np.corrcoef(vc.zmat(rescale(X, "normal", cols)), rowvar=False)); srt = np.sort(X, axis=0); rng = np.random.default_rng(SEED); ref = np.empty((NREF, 4))
    for k in range(NREF):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); ref[k] = shares(np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0), cols)
    obs = shares(X, cols); q = np.percentile(ref, [5, 50, 95], axis=0)
    F = pd.DataFrame([dict(grid="G96", scale=h, observed=obs[i], ref_p05=q[0, i], ref_p50=q[1, i], ref_p95=q[2, i], share_of_samples_below=(ref[:, i] < obs[i]).mean(), n_samples=NREF, status="unplanned") for i, h in enumerate(HOWS)])
    F.to_csv(f"{OUT}/u12_parabola_reference.csv", index=False)
    # bootstrap
    rows = []
    for g, G, cols in P[:2]:
        X = G[cols].values.astype(float); obs = shares(X, cols)
        for unit, lab in (("configuration", np.arange(len(G)).astype(str)), ("developer", G["developer"].values.astype(str))):
            _, inv = np.unique(lab, return_inverse=True); m = inv.max() + 1; mem = [np.flatnonzero(inv == i) for i in range(m)]
            rng = np.random.default_rng(SEED + 1 + (unit == "developer")); D = np.empty((B, 4)); b = 0
            while b < B:
                Y = X[np.concatenate([mem[i] for i in rng.integers(0, m, m)])]
                if (Y.std(0) > 0).all():
                    D[b] = shares(Y, cols); b += 1
            for i, h in enumerate(HOWS):
                lo, hi = np.percentile(D[:, i], [2.5, 97.5]); rows.append(dict(grid=g, unit=unit, scale=h, quantity="share", value=obs[i], ci_lo=lo, ci_hi=hi, B=B, status="unplanned"))
                if i:
                    d = D[:, i] - D[:, 0]; lo, hi = np.percentile(d, [2.5, 97.5]); rows.append(dict(grid=g, unit=unit, scale=h, quantity="difference", value=obs[i] - obs[0], ci_lo=lo, ci_hi=hi, B=B, status="unplanned"))
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/u12_parabola_bootstrap.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False)); print(F.round(3).to_string(index=False)); print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
