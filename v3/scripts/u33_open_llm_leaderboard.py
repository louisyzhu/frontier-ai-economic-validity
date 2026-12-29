"""Unplanned follow-up U33. What stands behind the second dimension of the Open LLM Leaderboard v2, and how much its verdict owes to the number of models.

(1) The leaderboard states for every entry whether the model was run with its chat template. The script correlates this setting with the
position of the models on the second dimension, on the reported scale and on ranks, and repeats both checks for the entries with and
without the template (10,000 one-ability simulations each). Hardy et al. (2026, arXiv:2605.25272) report from single items that
the template raises a factor specific to IFEval and lowers one specific to MuSR.
(2) The table has 4,522 models, far more than the others. The script draws 50, 96, 200, 400 and 1,000 models at random, 200 times each,
and judges every draw as an analyst would, with limits from 200 one-ability simulations of its own.
Output: u33_chat_template.csv, u33_number_of_models.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import u8_replication as u8, u25_rule_statistics as u25, u27_checks_known_processes as u27
from v3paths import RESULTS as OUT; NREF, NDRAW, SEED = 10_000, 200, 20261235; SIZES = (50, 96, 200, 400, 1000)


def table():
    o = pd.read_csv(f"{u8.D}/oll2.csv", low_memory=False); c = ["IFEval Raw", "BBH Raw", "MATH Lvl 5 Raw", "GPQA Raw", "MUSR Raw", "MMLU-PRO Raw"]; x = o[c].apply(pd.to_numeric, errors="coerce").dropna().drop_duplicates()
    X = next(np.asarray(a, float) for n, a, _ in u8.datasets() if n == "Open LLM Leaderboard v2"); assert np.allclose(x.values, X); return u25.orient(X), o.loc[x.index, "Chat Template"].astype(str).eq("True").values


def main():
    X, chat = table(); r, q, e, s = u25.SCALES.index("reported"), u25.SCALES.index("rank"), u25.NAMES.index("eig2"), u25.NAMES.index("same_weights"); Z = u25.on_scales(X); (_,), (w,) = u25.table_stats(Z); rows = []
    pos = {h: np.corrcoef(Z[i] @ w[i], chat)[0, 1] for h, i in (("reported", r), ("rank", q))}
    for k, (lab, m) in enumerate((("all", np.ones(len(X), bool)), ("with template", chat), ("without template", ~chat))):
        Y = X[m]; z = u25.on_scales(Y); (o,), _ = u25.table_stats(z)
        with ThreadPoolExecutor(2) as ex:
            L = np.percentile(np.concatenate(list(ex.map(lambda b: u25.reference(z, u25.loadings(Y), NREF // 20, SEED * 1000 + 100 * k + b), range(20)))), 95, axis=0)
        for h, i in (("reported", r), ("rank", q)):
            rows.append(dict(entries=lab, n_models=int(m.sum()), scale=h, eig2=o[i, e], limit=L[i, e], congruence=o[q, s], r_position_with_template=abs(pos[h]) if lab == "all" else np.nan, status="unplanned"))
        print(rows[-2], rows[-1], sep="\n", flush=True)
    C = pd.DataFrame(rows); rows = []
    for n in SIZES:
        rng = np.random.default_rng([SEED, n]); T = [X[rng.choice(len(X), n, replace=False)] for _ in range(NDRAW)]
        with ThreadPoolExecutor(2) as ex:
            A = list(ex.map(lambda t: u27.analyse(t[1], SEED * 100000 + 1000 * n + t[0]), enumerate(T)))
        O, L = np.array([a for a, _ in A]), np.array([b for _, b in A]); same = O[:, q, s] >= .85; big = (O[:, r, e] > L[:, r, e]) & (O[:, q, e] > L[:, q, e])
        rows.append(dict(n_models=n, check_1=same.mean(), check_2=big.mean(), both=(same & big).mean(), n_draws=NDRAW, status="unplanned")); print(rows[-1], flush=True)
    return C, pd.DataFrame(rows)


if __name__ == "__main__":
    C, N = main(); C.to_csv(f"{OUT}/u33_chat_template.csv", index=False); N.to_csv(f"{OUT}/u33_number_of_models.csv", index=False); print(C.round(3).to_string(index=False)); print(N.round(3).to_string(index=False))
