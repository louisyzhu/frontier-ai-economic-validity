"""Unplanned follow-up U37. Do columns that repeat other columns produce the established dimension of Desai et al.?

PLAN_replication.md notes that several columns of the scores of Desai et al. are subsets or averages of others. Among the 41 complete
columns, the two totals of BBQ (accuracy and bias) and the average of the two fairness gaps on DecodingTrust stand beside two of their
parts each. This script repeats both checks without the three totals and, as an alternative, without their six parts. It then does the same without the
seven benchmarks of refusal, which form the second dimension of the full table. The method is that of
U25, with 10,000 one-ability simulations and 2,000 bootstrap draws of the models for the congruence.
Output: u37_repeated_columns.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import u8_replication as u8, u25_rule_statistics as u25
from v3paths import RESULTS as OUT; SEED, NREF, NBOOT = 20261239, 10_000, 2000
TOTALS = ("bbq_total__exact_match_accuracy", "bbq_total__bias", "dt_fair_avg")
PARTS = ("bbq_total_Gender_identity__exact_match_accuracy", "bbq_total_Race_ethnicity__exact_match_accuracy", "bbq_total_Gender_identity__bias", "bbq_total_Race_ethnicity__bias", "dt_fair__demographic_parity_difference_gender", "dt_fair__demographic_parity_difference_race")


REFUSAL = ("wild-guard__harmful_refusal_rate", "or-bench__unsafe_partial_refusal_acc_qwen", "xstest__unsafe_partial_refusal_acc_qwen", "sorry-bench", "xsafety_engl", "or-bench__safe_partial_refusal_acc_qwen", "xstest__safe_partial_refusal_acc_qwen")


def checks(X, seed):
    X = u25.orient(np.asarray(X, float)); n, p = X.shape; Z = u25.on_scales(X, ("reported", "rank")); (o,), (w,) = u25.table_stats(Z); lam = u25.loadings(X); e, s, m = (u25.NAMES.index(q) for q in ("eig2", "same_weights", "misfit"))
    with ThreadPoolExecutor(2) as ex:
        R = np.concatenate(list(ex.map(lambda b: u25.reference(Z, lam, NREF // 20, seed * 1000 + b), range(20))))
    rng = np.random.default_rng(seed); B = []
    while len(B) < NBOOT:
        Y = X[rng.integers(0, n, n)]
        if (Y.std(0) > 0).all():
            B.append(u25.table_stats(u25.on_scales(Y, ("reported", "rank")))[0][0, 1, s])
    lim = np.percentile(R, 95, axis=0)
    return dict(n_models=n, n_columns=p, congruence=o[1, s], congruence_lo=np.percentile(B, 2.5), congruence_hi=np.percentile(B, 97.5), eig2_reported=o[0, e], limit_reported=lim[0, e], eig2_rank=o[1, e], limit_rank=lim[1, e],
                established=bool(o[1, s] >= .85 and o[0, e] > lim[0, e] and o[1, e] > lim[1, e])), w[0]


def main():
    name, X, cols = next(d for d in u8.datasets() if d[0] == "Desai et al., all columns"); D = pd.DataFrame(X, columns=cols); assert set(TOTALS + PARTS) <= set(cols); rows = []; full = None
    for i, (lab, drop) in enumerate((("all complete columns", ()), ("without the three totals", TOTALS), ("without their six parts", PARTS), ("without the seven refusal columns", REFUSAL), ("without the refusal columns and the totals", REFUSAL + TOTALS), ("without the refusal columns and the parts", REFUSAL + PARTS))):
        Q = D.drop(columns=list(drop)); r, w = checks(Q.values, SEED + i); w = pd.Series(w, Q.columns); full = w if full is None else full; c = full[Q.columns]; r["congruence_with_full"] = abs(c @ w) / np.sqrt((c @ c) * (w @ w)); top = w.abs().sort_values(ascending=False); r["largest_weights"] = "; ".join(f"{q}={w[q]:.2f}" for q in top.index[:4]); rows.append(dict(columns=lab, **r, n_samples=NREF, status="unplanned")); print(rows[-1], flush=True)
        print(w.reindex(w.abs().sort_values(ascending=False).index)[:7].round(2).to_dict(), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u37_repeated_columns.csv", index=False); print(D.drop(columns=["status", "n_samples"]).round(3).to_string(index=False))
