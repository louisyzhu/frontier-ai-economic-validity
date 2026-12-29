"""Unplanned follow-up U24. Two small additions that a reader of the draft asked for.

A. H2(ii) on every scale. The fall in the first factor's share of the common variance, three factors fitted, when the
   linear trend in release date is removed, with intervals over configurations and developers (2,000 draws). The plan's
   statistic on the reported scale is in v3_h2_drop.csv, and this script repeats it with the same draws on all four.
B. HELM. The tasks that load strongly on the factor that Burnell et al. (2023) call reasoning, by their text, are GSM8K,
   the two synthetic reasoning tasks, BBQ and TruthfulQA. For every task of the table the script gives the weight on the
   second dimension (reported scale) and the share of models that score in the lowest quarter of the observed range.
Output: u24_share_fall.csv, u24_helm_tasks.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from joblib import Parallel, delayed
import v3core as vc, u8_replication as u8
from v3_v4 import share_first
from u12_parabola_scales import rescale
from v3paths import RESULTS as OUT; P = list(vc.PRIMARY); SC = ("reported", "logit", "rank", "normal"); B, SEED = 2000, 42


def fall(X, days, how, idx):
    Z = vc.zmat(rescale(X[idx], how, P)); return 100 * (share_first(Z) - share_first(vc.date_adjust(Z, days[idx])))


def part_a():
    G = vc.grid(vc.load(), "G96"); X, days, dev = G[P].values.astype(float), G["days"].values, G["developer"].values.astype(str); n = len(G); rows = []
    labs, inv = np.unique(dev, return_inverse=True); mem = [np.flatnonzero(inv == g) for g in range(len(labs))]
    for how in SC:
        point = fall(X, days, how, np.arange(n))
        for unit in ("configuration", "developer"):
            rng = default_rng(SEED); D = [rng.integers(0, n, n) if unit == "configuration" else np.concatenate([mem[g] for g in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
            v = np.array(Parallel(n_jobs=2)(delayed(fall)(X, days, how, ix) for ix in D)); lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(dict(scale=how, unit=unit, B=B, fall_points=point, ci_lo=lo, ci_hi=hi, share_of_draws_at_15_or_more=float((v >= 15).mean()), status="unplanned"))
    return pd.DataFrame(rows)


def part_b():
    for name, X, cols in u8.datasets():
        if name.startswith("HELM (Burnell et al.), complete"):
            X = np.asarray(X, float); w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False)); s = np.sign(V[:, -1] * np.sign(V[:, -1].sum())); s[s == 0] = 1; X = X * s
            v = np.linalg.eigh(np.corrcoef(X, rowvar=False))[1][:, -2]; g = cols.index("GSM8K_EM"); v = v * np.sign(v[g]); lo, hi = X.min(0), X.max(0)
            T = pd.DataFrame(dict(task=cols, weight_second=v, share_of_models_in_lowest_quarter=(X <= lo + 0.25 * (hi - lo)).mean(0), named_reasoning=[c.startswith(("GSM8K", "Synthetic_reasoning", "BBQ", "TruthfulQA")) for c in cols]))
            T = T.sort_values("weight_second", ascending=False).reset_index(drop=True); T["rank_of_weight"] = np.arange(1, len(T) + 1); T["status"] = "unplanned"; return T


if __name__ == "__main__":
    A = part_a(); A.to_csv(f"{OUT}/u24_share_fall.csv", index=False); T = part_b(); T.to_csv(f"{OUT}/u24_helm_tasks.csv", index=False)
    print(A.round(2).to_string(index=False)); print(T.round(3).to_string(index=False)); print(T.groupby("named_reasoning").share_of_models_in_lowest_quarter.agg(["min", "median", "max"]).round(2))
