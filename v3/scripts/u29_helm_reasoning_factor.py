"""Unplanned follow-up U29. Does the published reasoning factor of Burnell et al. (2023) depend on the scale?

Burnell et al. fitted three factors (maximum likelihood, oblimin rotation) to the scores of 29 models on 27 HELM tasks and read
them as comprehension, language modelling and reasoning. This script (1) repeats their fit on the reported scores and compares it
with the loadings that they printed, (2) repeats it on ranks and on normal scores, and (3) asks whether tables without any
reasoning factor produce one. For (3) it fits one factor and two factors to the normal scores, simulates 400 tables from each
that keep the observed scores of every task, fits three factors to each table as Burnell et al. did, and records how closely the
best-matching factor resembles the reasoning factor of the data (Tucker's congruence of the 27 loadings). (4) Because there are only
29 models, it also leaves out each model in turn and repeats the comparison between the reported scale and ranks.
Output: u29_loadings.csv, u29_congruence.csv, u29_simulation.csv, u29_leave_one_out.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, itertools, numpy as np, pandas as pd
from joblib import Parallel, delayed
None; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23"))
import v3core as vc, u8_replication as u8
from u5_transforms import transform
from psylib import quartimin
from v3paths import RESULTS as OUT; M, SEED = 400, 20261231
# frequentist loadings as printed in the appendix of Burnell et al. (2023), columns comprehension, language modelling, reasoning
PRINTED = {"BBQ_EM": (-.02, -.06, 1.01), "TruthfulQA_EM": (-.15, -.06, 1.03), "MMLU_EM": (.45, -.13, .64), "GSM8K_EM": (.04, .02, .96), "MATH_Equivalent": (.12, .09, .86), "Synthetic_reasoning_(abstract_symbols)_EM": (.14, .26, .74), "Synthetic_reasoning_(natural_language)_F1": (-.08, .02, .88),
           "CivilComments_EM": (.11, .05, .83), "LegalSupport_EM": (.47, -.16, .48), "NaturalQuestions_(closed-book)_F1": (.76, .11, .22), "HellaSwag_EM": (.88, .21, -.04), "OpenbookQA_EM": (.80, .19, .10), "XSUM_ROUGE-2": (.91, .05, -.09), "WikiFact_EM": (.82, -.08, .26), "QuAC_F1": (.60, .18, .39), "BoolQ_EM": (.72, .21, .19),
           "RAFT_EM": (.63, .13, .33), "bAbI_EM": (.44, .35, .40), "NarrativeQA_F1": (.86, .25, -.05), "Dyck_EM": (.25, .45, .28), "CNN/DailyMail_ROUGE-2": (.85, -.40, .03), "IMDB_EM": (.84, -.02, -.33), "ICE_BPB": (.17, .90, -.02), "The_Pile_BPB": (.15, .88, .07), "TwitterAAE_BPB": (-.09, 1.00, .01), "BLiMP_EM": (.03, .80, -.09), "LSAT_EM": (.02, -.09, .46)}
cong = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b)))


def three(X, starts=20, rot=20, seed=0, eps=1e-6, maxit=1000):
    """Three rotated factors of the table X, lowest discrepancy over several starts."""
    R = np.corrcoef(X, rowvar=False); L = vc.ml_multistart(R, 3, 0.005, starts, seed=seed)[0]; return quartimin(L, normalize=False, nstart=rot, rng=np.random.default_rng(seed), eps=eps, maxit=maxit)[0]


def match(L, T):
    """Order and sign the columns of L so that they resemble those of T as closely as possible."""
    C = np.array([[cong(L[:, i], T[:, j]) for j in range(3)] for i in range(3)]); p = max(itertools.permutations(range(3)), key=lambda q: sum(abs(C[q[j], j]) for j in range(3))); return np.column_stack([L[:, p[j]] * np.sign(C[p[j], j]) for j in range(3)])


def sim(seed, L0, srt, F3):
    rng = np.random.default_rng([SEED, L0.shape[1], seed]); n, p = srt.shape; Y = rng.standard_normal((n, L0.shape[1])) @ L0.T + rng.standard_normal((n, p)) * np.sqrt(np.clip(1 - (L0 ** 2).sum(1), 0, None)); X = np.take_along_axis(srt, Y.argsort(0).argsort(0), axis=0)
    try:
        L = three(X, 2, 4, seed); return max(abs(cong(L[:, i], F3)) for i in range(3))
    except np.linalg.LinAlgError:
        return np.nan


def without(i, X, F, cols):
    """The fit without model i on the reported scale and on ranks, matched to the factors F of the full table."""
    Y = np.delete(X, i, 0); A, B = (match(three(transform(Y, h), 6, 6, i), F) for h in ("identity", "rank")); r = dict(left_out=i, **{f"congruence_{f}": cong(A[:, j], B[:, j]) for j, f in enumerate(("comprehension", "language", "reasoning"))})
    return r | {f"{t}_{h}_{f}": M[cols.index(c), j] for t, c in (("gsm8k", "GSM8K_EM"), ("math", "MATH_Equivalent")) for h, M in (("reported", A), ("rank", B)) for f, j in (("comprehension", 0), ("reasoning", 2))}


def main():
    X, cols = next((np.asarray(x, float), c) for n, x, c in u8.datasets() if n.startswith("HELM (Burnell et al.), complete")); P = np.array([PRINTED[c] for c in cols]); low = (X <= X.min(0) + .25 * (X.max(0) - X.min(0))).mean(0); L = {}
    for how in ("identity", "rank", "normal"):
        L[how] = match(three(transform(X, how), 30, 30, eps=1e-8, maxit=3000), P if how == "identity" else L["identity"])
    rows = [dict(task=c, printed_reasoning=P[i, 2], **{f"{h}_{f}": L[h][i, j] for h in L for j, f in enumerate(("comprehension", "language", "reasoning"))}, share_of_models_in_lowest_quarter=low[i], status="unplanned") for i, c in enumerate(cols)]
    C = [dict(comparison="reported scale, our fit with the printed loadings", **{f: cong(L["identity"][:, j], P[:, j]) for j, f in enumerate(("comprehension", "language", "reasoning"))})] + [dict(comparison=f"{h} with the reported scale", **{f: cong(L[h][:, j], L["identity"][:, j]) for j, f in enumerate(("comprehension", "language", "reasoning"))}) for h in ("rank", "normal")]
    N = np.corrcoef(transform(X, "normal"), rowvar=False); srt = np.sort(X, 0); S = []
    for k in (1, 2):
        L0 = vc.ml_multistart(N, k, 0.005, 50, seed=k)[0]; D = np.array(Parallel(n_jobs=2)(delayed(sim)(s, L0, srt, L["identity"][:, 2]) for s in range(M)))
        for h in ("reported",):
            d = D[~np.isnan(D)]; S.append(dict(factors_in_the_simulation=k, scale=h, n_tables=len(d), p05=np.percentile(d, 5), p50=np.median(d), p95=np.percentile(d, 95), share_85=(d >= .85).mean(), share_95=(d >= .95).mean(), status="unplanned"))
        print("simulated", k, flush=True)
    J = pd.DataFrame(Parallel(n_jobs=2)(delayed(without)(i, X, L["identity"], list(cols)) for i in range(len(X)))).assign(status="unplanned")
    return pd.DataFrame(rows), pd.DataFrame(C).assign(status="unplanned"), pd.DataFrame(S), J


if __name__ == "__main__":
    A, C, S, J = main(); J.to_csv(f"{OUT}/u29_leave_one_out.csv", index=False); A.to_csv(f"{OUT}/u29_loadings.csv", index=False); C.to_csv(f"{OUT}/u29_congruence.csv", index=False); S.to_csv(f"{OUT}/u29_simulation.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(A.drop(columns="status").sort_values("identity_reasoning", ascending=False).round(2).to_string(index=False)); print(C.round(3).to_string(index=False)); print(S.round(3).to_string(index=False)); print(J.drop(columns=["left_out", "status"]).describe().loc[["min", "50%", "max"]].round(2).T.to_string())
