"""Unplanned follow-up U27. What the two checks and their rivals conclude when the number of abilities is known.

Processes. (1) The basic and advanced tasks of U19 with fixed settings and (2) the same kind of process fitted to the
correlations of the leaderboard (u23_fitted_parameters.csv). r is the correlation between the two abilities, and r = 1 means
one ability. Every simulated table has 96 rows and the observed scores of the leaderboard.
Analysis. Each table is treated as an analyst would treat a leaderboard. It gets one-dimension simulations of its own (200, with
maximum-likelihood loadings of its normal scores), and each statistic of U25 is compared with the 95th percentile of these.
  check A  the weights of the second dimension on the reported scale and on ranks have a congruence of at least 0.95
  check B  the second eigenvalue exceeds its limit on the reported scale and on ranks
Rivals of the second eigenvalue: the misfit of one factor and the second eigenvalue of the common part.
Output: u27_checks.csv (one row per process, r, scale and statistic), u27_passes.csv, u27_tables.csv.gz.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import skew, rankdata
import v3core as vc, u19_two_abilities as u19, u25_rule_statistics as u25
from u5_transforms import transform
from v3paths import RESULTS as OUT; NT, NREF, SEED = 1000, 200, 20261230; S = u25.SCALES; NM = u25.NAMES


def analyse(Y, seed):
    """Statistics of one table and whether each exceeds the limit of the table's own one-dimension simulations."""
    Z = u25.on_scales(Y); (o,), _ = u25.table_stats(Z); N = transform(Y, "normal"); lam = vc.ml_fast(np.corrcoef(N, rowvar=False), 1)[0][:, 0]; lam = np.clip(lam * np.sign(lam.sum()), -.9975, .9975)
    return o, np.percentile(u25.reference(Z, lam, NREF, seed), 95, axis=0)


def process(kind, r, srt, W, sig, th):
    rng = np.random.default_rng([SEED, kind == "fitted", int(round(100 * r))])
    if kind == "simple":
        T = [u19.table(rng, r, sig[r], W, srt) for _ in range(NT)]
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23")); import fitmix as fm
        T = [np.take_along_axis(fm.SX, y.argsort(0).argsort(0), axis=0) for y in fm.draw_fit(th[r], r, NT, rng)]
    with ThreadPoolExecutor(2) as ex:
        R = list(ex.map(lambda a: analyse(a[1], SEED * 100000 + int(round(100 * r)) * 1000 + a[0] + 500000 * (kind == "fitted")), enumerate(T)))
    return np.array([a for a, _ in R]), np.array([b for _, b in R])


def main():
    X = vc.grid(vc.load(), "G96")[list(vc.PRIMARY)].values.astype(float); srt = np.sort(X, 0); W = (rankdata(skew(X, axis=0)) - 1) / 11; (obs,), _ = u25.table_stats(u25.on_scales(u25.orient(X)))
    sig = pd.read_csv(f"{OUT}/u19_two_abilities.csv").groupby("r").noise_sd.first().to_dict(); F = pd.read_csv(f"{OUT}/u23_fitted_parameters.csv"); th = {q.r: np.array([q[f"theta{i}"] for i in range(28)]) for _, q in F.iterrows()}
    rows, passes, keep = [], [], []
    for kind, rs in (("simple", sorted(sig, reverse=True)), ("fitted", sorted(th, reverse=True))):
        for r in rs:
            O, L = process(kind, r, srt, W, sig, th); A = O > L
            for i, s in enumerate(S):
                for j, q in enumerate(NM):
                    x = O[:, i, j]; rows.append(dict(process=kind, r=r, scale=s, statistic=q, observed=obs[i, j], p05=np.percentile(x, 5), p50=np.median(x), p95=np.percentile(x, 95), share_at_least_observed=(x >= obs[i, j]).mean(), above_limit=A[:, i, j].mean(), median_limit=np.median(L[:, i, j]), n_tables=len(x), status="unplanned"))
            k, n = S.index("rank"), S.index("normal"); cong = O[:, k, NM.index("same_weights")]; e, m, c = (NM.index(q) for q in ("eig2", "misfit", "eig2_common"))
            both = lambda j, t: A[:, 0, j] & A[:, t, j]
            passes.append(dict(process=kind, r=r, congruence_95=(cong >= .95).mean(), congruence_85=(cong >= .85).mean(), congruence_p50=np.median(cong), eig2_both_rank=both(e, k).mean(), eig2_both_normal=both(e, n).mean(), misfit_both_rank=both(m, k).mean(), common_both_rank=both(c, k).mean(), checks_a_and_b=(both(e, k) & (cong >= .95)).mean(), checks_a_and_b_85=(both(e, k) & (cong >= .85)).mean(), n_tables=NT, status="unplanned"))
            keep.append(pd.DataFrame(O.reshape(NT, -1), columns=[f"{s}.{q}" for s in S for q in NM]).assign(process=kind, r=r)); print(kind, r, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(passes), pd.concat(keep)


if __name__ == "__main__":
    T, Q, K = main(); T.to_csv(f"{OUT}/u27_checks.csv", index=False); Q.to_csv(f"{OUT}/u27_passes.csv", index=False); K.round(5).to_csv(f"{OUT}/u27_tables.csv.gz", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40); print(Q.drop(columns=["status", "n_tables"]).round(3).to_string(index=False))
    T["cell"] = [f"{a:.2f} [{b:.2f},{c:.2f}] {100 * d:.0f}|{100 * e:.0f}" for a, b, c, d, e in zip(T.p50, T.p05, T.p95, T.share_at_least_observed, T.above_limit)]
    for s in S:
        t = T[(T.scale == s) & T.statistic.isin(["eig2", "curve", "misfit", "eig2_common", "same_weights"])]; print("\n", s, "median [90%] reach|above limit; observed", t.groupby("statistic")["observed"].first().round(3).to_dict()); print(t.pivot(index=["process", "r"], columns="statistic", values="cell").to_string())
