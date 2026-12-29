"""Unplanned follow-up U19. What two abilities that models acquire one after the other would leave in the same analysis.

The one-dimension reference shows that one dimension bends into a second axis. It does not show that a bend comes from one
dimension. A critical reading of this round proposed the case that the paper has to face, two abilities acquired in
sequence, and this script measures it with the paper's own statistics.

Process. Model i solves a share A_i = Phi(1.0 + u_i) of basic tasks and a share B_i = Phi(-1.5 + v_i) of advanced tasks,
where (u, v) is bivariate normal with correlation r. Benchmark j mixes the two kinds of task, with a weight w_j on the
advanced ones that runs from 0 to 1 in equal steps in the order of the skewness of the observed scores. The expected
score (1 - w_j) A_i + w_j B_i is a straight line in both abilities, so no benchmark bends either of them. Noise acts on
the logit of the score. Each benchmark then receives its own observed scores in the order of its simulated ones, the
device of the one-dimension reference, so that every table has the score distributions of the leaderboard. At r = 1 the
two shares order the models alike and there is one ability. Below 1 there are two.
The standard deviation of the noise is set for every r so that the median first eigenvalue equals that of the data.

Each table is then analysed as the leaderboard is, with its own one-dimension reference of 200 samples: the parabola, the
alignment with skewness and the second eigenvalue on both scales, the rule of PLAN_replication.md and the BIC on normal
scores. The share of tables whose second eigenvalue on normal scores exceeds the 95th percentile of its reference is the
power of the change of scale to keep a real second ability.
Output: u19_two_abilities.csv (one row per r and statistic), u19_own_variance.csv, u19_tables.csv.gz (every table).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata, skew
import v3core as vc
from u5_transforms import transform
from u14_battery_and_rules import bic
from v3paths import RESULTS as OUT; SEED = 20261240; COLS = list(vc.PRIMARY); AA, AB = 1.0, -1.5
RS = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.0); NT, NREF = 1000, 200


def stats_of(Y, sk):
    """(..., n, p) tables that share the skewness sk: parabola's share, |r| with skewness, second and first eigenvalue."""
    Z = (Y - Y.mean(-2, keepdims=True)) / Y.std(-2, keepdims=True); n, p = Y.shape[-2:]; w, V = np.linalg.eigh(np.swapaxes(Z, -1, -2) @ Z / n)
    a, b = (Z @ V[..., -1:])[..., 0], (Z @ V[..., -2:-1])[..., 0]; q = a ** 2 - (a ** 2).mean(-1, keepdims=True); q = q - a * ((a * q).sum(-1) / (a * a).sum(-1))[..., None]
    v = V[..., -2] - V[..., -2].mean(-1, keepdims=True); s = sk - sk.mean()
    return (q * b).sum(-1) ** 2 / ((q * q).sum(-1) * (b * b).sum(-1)), np.abs(v @ s) / np.sqrt((v * v).sum(-1) * (s @ s)), w[..., -2], w[..., -1] / p


def shares(rng, r, m):
    t = rng.standard_normal(m); g = lambda: np.sqrt(r) * t + np.sqrt(1 - r) * rng.standard_normal(m); return norm.cdf(AA + g()), norm.cdf(AB + g())


def table(rng, r, sigma, W, srt):
    n, p = srt.shape; A, B = shares(rng, r, n); tau = np.clip(np.outer(A, 1 - W) + np.outer(B, W), 1e-6, 1 - 1e-6)
    return np.take_along_axis(srt, (np.log(tau / (1 - tau)) + sigma * rng.standard_normal((n, p))).argsort(0).argsort(0), axis=0)


def calibrate(r, W, srt, sk, target):
    lo, hi = 0.02, 2.5
    for _ in range(16):
        s = (lo + hi) / 2; rng = np.random.default_rng(SEED + 7); m = np.median([stats_of(table(rng, r, s, W, srt), sk)[3] for _ in range(300)]); lo, hi = (s, hi) if m > target else (lo, s)
    return (lo + hi) / 2


PERM = np.argsort(np.random.default_rng(SEED + 9).random((4000, 12)), axis=1)


def judge(Y, sk, srtN, rng):
    """The paper's statistics for one table, its reference and the rule. srtN holds the sorted normal scores of the leaderboard."""
    n, p = Y.shape; N = transform(Y, "normal"); a, b = [float(x) for x in stats_of(Y, sk)], [float(x) for x in stats_of(N, sk)]
    v2 = np.linalg.eigh(np.corrcoef(Y, rowvar=False))[1][:, -2]; z = lambda s: np.abs((s - s.mean(-1, keepdims=True)) @ (v2 - v2.mean())); pv = (1 + (z(sk[PERM]) >= z(sk[None])[0] - 1e-12).sum()) / (len(PERM) + 1)
    lam = vc.ml_fast(np.corrcoef(vc.zmat(N), rowvar=False), 1)[0][:, 0]; L = rng.standard_normal((NREF, n, 1)) * lam + rng.standard_normal((NREF, n, p)) * np.sqrt(np.clip(1 - lam ** 2, 0, 1)); k = L.argsort(1).argsort(1)
    R, Q = stats_of(np.take_along_axis(np.sort(Y, 0)[None], k, 1), sk), stats_of(np.take_along_axis(srtN[None], k, 1), sk); lo, md, hi = np.percentile(R[1], [5, 50, 95])
    full = pv <= .05 and b[1] < a[1] and a[1] >= lo and (a[1] <= hi or md > .9)
    return [*a[:3], a[3], *b[:3], full, a[0] <= np.percentile(R[0], 95), a[2] > np.percentile(R[2], 95), b[2] > np.percentile(Q[2], 95), b[0] > np.percentile(Q[0], 95), bic(np.corrcoef(vc.zmat(N), rowvar=False), n, p)]


NAMES = ("parabola_reported", "axis_skew_reported", "eig2_reported", "eig1_share_reported", "parabola_normal", "axis_skew_normal", "eig2_normal", "rule_in_full", "parabola_within_reference", "eig2_reported_above_reference", "eig2_normal_above_reference", "parabola_normal_above_reference", "k_bic_normal")


def run(i, r, sigma, W, srt, srtN, sk, part, m):
    rng = np.random.default_rng([SEED, i, part]); return np.array([judge(table(rng, r, sigma, W, srt), sk, srtN, rng) for _ in range(m)], float)


def own_variance(r, m=1_000_000, bins=500):
    """Share of the variance of each ability that no function of the other explains, and the rank correlation of the two."""
    A, B = shares(np.random.default_rng(SEED + 3), r, m)
    def u(x, y):
        g = np.argsort(np.argsort(x)) * bins // m; mu = np.bincount(g, y) / np.bincount(g); return 1 - np.var(mu[g]) / np.var(y)
    return dict(r=r, own_variance_advanced=u(A, B), own_variance_basic=u(B, A), rank_correlation=np.corrcoef(rankdata(A), rankdata(B))[0, 1])


def main():
    X = vc.grid(vc.load(), "G96")[COLS].values.astype(float); srt = np.sort(X, 0); srtN = np.sort(transform(X, "normal"), 0); sk = skew(X, axis=0); W = (rankdata(sk) - 1) / 11
    o = stats_of(X, sk); oN = stats_of(transform(X, "normal"), sk); obs = dict(parabola_reported=o[0], axis_skew_reported=o[1], eig2_reported=o[2], eig1_share_reported=o[3], parabola_normal=oN[0], axis_skew_normal=oN[1], eig2_normal=oN[2])
    sig = Parallel(n_jobs=2)(delayed(calibrate)(r, W, srt, sk, float(o[3])) for r in RS); rows, keep = [], []
    for i, (r, s) in enumerate(zip(RS, sig)):
        D = np.concatenate(Parallel(n_jobs=2)(delayed(run)(i, r, s, W, srt, srtN, sk, k, 50) for k in range(NT // 50))); keep.append(pd.DataFrame(D, columns=NAMES).assign(r=r))
        for j, nm in enumerate(NAMES):
            x = D[:, j]; d = dict(r=r, noise_sd=s, statistic=nm, observed=float(obs[nm]) if nm in obs else np.nan, n_tables=len(D), status="unplanned")
            rows.append({**d, "p05": np.percentile(x, 5), "p50": np.percentile(x, 50), "p95": np.percentile(x, 95), "share_at_least_observed": (x >= d["observed"]).mean()} if nm in obs else {**d, "rate": (x >= 2).mean() if nm == "k_bic_normal" else x.mean()})
        print(r, round(s, 3), flush=True)
    return pd.DataFrame(rows), pd.DataFrame([own_variance(r) for r in RS]).assign(status="unplanned"), pd.concat(keep)


if __name__ == "__main__":
    T, O, K = main(); T.to_csv(f"{OUT}/u19_two_abilities.csv", index=False); O.to_csv(f"{OUT}/u19_own_variance.csv", index=False); K.round(5).to_csv(f"{OUT}/u19_tables.csv.gz", index=False)
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 300)
    q = T[T.p50.notna()].copy(); q["cell"] = [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(q.p50, q.p05, q.p95)]; print(q.pivot(index="statistic", columns="r", values="cell").to_string()); print(q.pivot(index="statistic", columns="r", values="share_at_least_observed").round(3).to_string())
    print(T[T.rate.notna()].pivot(index="statistic", columns="r", values="rate").round(3).to_string()); print(T.groupby("r").noise_sd.first().round(3).to_string()); print(O.round(3).to_string(index=False)); print(T.groupby("statistic")["observed"].first().round(3).to_string())
