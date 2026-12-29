"""Unplanned follow-up U13. One dimension with a calendar trend, for the date-adjusted scores.

U12 shows that the parabola explains much less of the second axis once a linear trend in release date is removed. The
one-dimension reference of the paper has no release dates, so it cannot say whether that fall counts against the
reading of the second axis. This script adds the observed release dates to the reference.

Population. A single latent dimension theta_i = g * d_i + sqrt(1 - g^2) * u_i, where d_i is the standardised release day of
configuration i and g is the correlation of the one-factor score with release day on normal scores, divided by the
correlation of that score with its factor. Every benchmark follows theta with its one-factor loading on normal scores
and receives its own observed scores in the order of its simulated ranking. Removing a linear trend in release date
then passes through the same code as the data.

Statistics, on the reported scale, logits, ranks and normal scores, with and without the trend:
  eig1_share, eig2   first eigenvalue's share and second eigenvalue,
  axis_skew          absolute correlation of the second eigenvector with the skewness of the reported scores,
  parabola           R-squared of second-axis scores on a parabola in first-axis scores,
  parabola_unadj     the same with the first-axis scores of the unadjusted data as the predictor,
  T_economic4, share_economic4   the block statistic of the economic four and the share of blocks at least as large,
and, on the reported scale and on normal scores, bic_k, the number of factors that the BIC retains.
Output: u13_calendar_reference.csv (summary), u13_calendar_samples.csv.gz (every sample).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy.stats import skew
from joblib import Parallel, delayed
import v3core as vc, v7_v11
from u12_parabola_scales import rescale, HOWS
from u7_marginal_sim import setup
from v3paths import RESULTS as OUT; NREF, SEED, P = 1000, 20261234, 12
COLS = list(vc.PRIMARY)


def r2_parabola(b, a):
    D = np.column_stack([np.ones_like(a), a, a ** 2]); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    return 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean()))


def bic_k(R, n):
    v = [(n - 1) * vc.ml_fast(R, k)[2] + (P * k + P - k * (k - 1) / 2) * np.log(n) for k in range(1, 6)]
    return int(np.argmin(v)) + 1


def stats_of(X, days, sk, bic=True):
    out = {}
    for h in HOWS:
        Z = vc.zmat(rescale(X, h, COLS)); first = None
        for s, M in (("raw", Z), ("dateadj", vc.date_adjust(Z, days))):
            M = vc.zmat(M); R = np.corrcoef(M, rowvar=False); w, V = np.linalg.eigh(R); a, b = M @ V[:, -1], M @ V[:, -2]
            if first is None:
                first = a
            _, t, _, share, _ = v7_v11.block_stats_from_E(v7_v11.resid_matrix(R, "factor"), 4)
            k = f"{h}|{s}|"
            out.update({k + "eig1_share": w[-1] / P, k + "eig2": w[-2], k + "axis_skew": abs(np.corrcoef(V[:, -2], sk)[0, 1]), k + "parabola": r2_parabola(b, a),
                        k + "parabola_unadj": r2_parabola(b, first), k + "T_economic4": t, k + "share_economic4": share})
            if bic and h in ("reported", "normal"):
                out[k + "bic_k"] = bic_k(R, len(X))
    return out


def one(r, lam, g, d, days, srt, sk):
    rng = default_rng(SEED * 10 + r); n = len(d); th = g * d + np.sqrt(1 - g ** 2) * rng.standard_normal(n)
    L = th[:, None] * lam + rng.standard_normal((n, P)) * np.sqrt(1 - lam ** 2)
    return dict(sample=r, **stats_of(np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0), days, sk))


def main():
    df = vc.load(); G = vc.grid(df, "G96"); raw, _, lam, srt, _, _ = setup(); days = G["days"].values; d = (days - days.mean()) / days.std(); sk = skew(raw, axis=0)
    assert np.array_equal(raw, G[COLS].values.astype(float))
    N = vc.zmat(rescale(raw, "normal", COLS)); R = np.corrcoef(N, rowvar=False); w = np.linalg.solve(R, lam); f = N @ w
    rel = float(np.sqrt(lam @ w)); rd = float(np.corrcoef(f, days)[0, 1]); g = rd / rel
    print(f"score with date {rd:.3f}, score with its factor {rel:.3f}, latent with date {g:.3f}")
    obs = stats_of(raw, days, sk)
    S = pd.DataFrame(Parallel(n_jobs=2, batch_size=10)(delayed(one)(r, lam, g, d, days, srt, sk) for r in range(NREF)))
    S.to_csv(f"{OUT}/u13_calendar_samples.csv.gz", index=False)
    rows = [dict(scale="", date="", statistic="latent_with_date", observed=g, ref_p05=np.nan, ref_p50=np.nan, ref_p95=np.nan, share_of_samples_at_least=np.nan)]
    for k, v in obs.items():
        h, s, q = k.split("|"); c = S[k]
        rows.append(dict(scale=h, date=s, statistic=q, observed=v, ref_p05=c.quantile(.05), ref_p50=c.quantile(.5), ref_p95=c.quantile(.95), share_of_samples_at_least=(c >= v - 1e-12).mean()))
    T = pd.DataFrame(rows); T["n_samples"] = NREF; T["status"] = "unplanned"; T.to_csv(f"{OUT}/u13_calendar_reference.csv", index=False)
    pd.set_option("display.width", 200); print(T.drop(columns=["n_samples", "status"]).round(3).to_string(index=False))
    for h in ("reported", "normal"):
        for s in ("raw", "dateadj"):
            print(h, s, "BIC keeps two or more in", round(100 * (S[f"{h}|{s}|bic_k"] >= 2).mean(), 1), "% of samples")


if __name__ == "__main__":
    main()
