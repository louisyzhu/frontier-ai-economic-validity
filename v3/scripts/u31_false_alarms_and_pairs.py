"""Unplanned follow-up U31. Two questions from the last review of the draft.

(1) How often do both checks pass when a table has one ability and the scores of a real table? U27 tests the checks on two
other processes with one ability. This script tests them on the one-ability simulations themselves. For each of the seven
analyses it draws 10,000 tables with one ability and the observed scores and applies the limits of that analysis (u25). For the
96 configurations it also treats 2,000 tables as an analyst would, with limits from 200 simulations of each table's own.
(2) Does the comparison of the reasoning factor of Burnell et al. depend on a pair of models? U29 leaves out one model at a
time. Their Figure 2 puts two models, InstructGPT davinci-002 and -003, far ahead of the others on this factor, and
leaving out one of them cannot show their joint effect. This script leaves out every pair of models.
Output: u31_false_alarms.csv, u31_leave_two_out.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, itertools, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from joblib import Parallel, delayed
None; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23"))
import u8_replication as u8, u25_rule_statistics as u25, u27_checks_known_processes as u27, u29_helm_reasoning_factor as u29
from u5_transforms import transform
from v3paths import RESULTS as OUT; NREF, NOWN, SEED = 10_000, 2000, 20261233


def rates(O, L, **k):
    """Share of tables that pass each check. O holds the statistics of the tables and L the limits, which broadcast against O."""
    r, q, e, s = u25.SCALES.index("reported"), u25.SCALES.index("rank"), u25.NAMES.index("eig2"), u25.NAMES.index("same_weights"); same = O[:, q, s] >= .85; big = (O[:, r, e] > L[..., r, e]) & (O[:, q, e] > L[..., q, e])
    return dict(**k, check_1=same.mean(), check_2=big.mean(), both=(same & big).mean(), congruence_p50=np.median(O[:, q, s]), n_tables=len(O), status="unplanned")


def alarms():
    rows = []
    for t, (name, X, cols) in enumerate(u8.datasets()):
        if name.endswith("all 27 tasks"):
            continue
        X = u25.orient(np.asarray(X, float)); Z = u25.on_scales(X); lam = u25.loadings(X)
        with ThreadPoolExecutor(2) as ex:
            R = np.concatenate(list(ex.map(lambda b: u25.reference(Z, lam, NREF // 20, SEED * 1000 + 100 * t + b), range(20))))
        rows.append(rates(R, np.percentile(R, 95, axis=0), dataset=name, limits="of the analysis"))
        if name.startswith("AA-96"):
            srt, n, p = np.sort(X, 0), *X.shape; rng = np.random.default_rng(SEED); Y = rng.standard_normal((NOWN, n, 1)) * lam + rng.standard_normal((NOWN, n, p)) * np.sqrt(1 - lam ** 2); T = [np.take_along_axis(srt, y.argsort(0).argsort(0), axis=0) for y in Y]
            with ThreadPoolExecutor(2) as ex:
                A = list(ex.map(lambda a: u27.analyse(a[1], SEED * 100000 + a[0]), enumerate(T)))
            rows.append(rates(np.array([a for a, _ in A]), np.array([b for _, b in A]), dataset=name, limits="of each table"))
        print(name, flush=True)
    return pd.DataFrame(rows)


def without(ij, X, F, cols, names):
    Y = np.delete(X, ij, 0); A, B = (u29.match(u29.three(transform(Y, h), 6, 6, ij[0] * 100 + ij[1]), F) for h in ("identity", "rank")); g, m = cols.index("GSM8K_EM"), cols.index("MATH_Equivalent")
    return dict(left_out_1=names[ij[0]], left_out_2=names[ij[1]], congruence_reasoning=u29.cong(A[:, 2], B[:, 2]), reported_with_full_table=u29.cong(A[:, 2], F[:, 2]), rank_with_full_table=u29.cong(B[:, 2], F[:, 2]), gsm8k_reported=A[g, 2], gsm8k_rank=B[g, 2], math_reported=A[m, 2], math_rank=B[m, 2], status="unplanned")


def pairs():
    h = pd.read_csv(f"{u8.D}/helm/repo/helm_data.csv").iloc[4:].reset_index(drop=True); num = h.drop(columns=["Model"]).apply(pd.to_numeric, errors="coerce"); X, cols = next((np.asarray(x, float), list(c)) for n, x, c in u8.datasets() if n.startswith("HELM (Burnell et al.), complete"))
    ok = num.isna().sum(axis=1) <= 5; names = h.Model[ok].tolist(); assert np.allclose(np.abs(num.loc[ok, cols].values), np.abs(X))      # u8 turns three tasks round so that higher is better
    F = pd.read_csv(f"{OUT}/u29_loadings.csv"); F = F.set_index("task").loc[cols, ["identity_comprehension", "identity_language", "identity_reasoning"]].values
    return pd.DataFrame(Parallel(n_jobs=2)(delayed(without)(ij, X, F, cols, names) for ij in itertools.combinations(range(len(X)), 2)))


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if "pairs" not in sys.argv:                                 # python u31_false_alarms_and_pairs.py pairs   repeats the second part alone
        A = alarms(); A.to_csv(f"{OUT}/u31_false_alarms.csv", index=False); print(A.drop(columns="status").round(4).to_string(index=False), flush=True)
    P = pairs(); P.to_csv(f"{OUT}/u31_leave_two_out.csv", index=False); q = P.sort_values("congruence_reasoning"); print(q.drop(columns="status").describe().loc[["count", "min", "50%", "max"]].round(3).to_string()); print(q.tail(8).round(3).to_string(index=False))
    print(P[P.left_out_1.str.contains("davinci-00") & P.left_out_2.str.contains("davinci-00")].round(3).to_string(index=False))
