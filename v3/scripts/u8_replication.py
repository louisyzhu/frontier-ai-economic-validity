"""Unplanned item U8: external replication of the finding that the second axis of a leaderboard follows the shape of
its score distributions. Data sets, statistics and the decision rule are fixed in PLAN_replication.md, which was
written and hashed before any statistic was computed (the plan and its three amendments are dated and in the repository).

Output: u8_replication.csv (one row per data set), u8_axis_points.csv (one row per benchmark), u8_reference.csv.gz
(the one-dimension reference samples).
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, itertools, time, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy import stats
import v3core as vc
from u5_transforms import transform

from v3paths import RESULTS as OUT; D = f"{OUT}/replication"
NPERM, NREF = 100_000, 1000


def paf1(R, iters=500, tol=1e-10):
    """Loadings of one factor by iterated principal-axis factoring."""
    h = np.max(np.abs(R - np.eye(len(R))), axis=0)
    for _ in range(iters):
        A = R.copy(); np.fill_diagonal(A, h); w, V = np.linalg.eigh(A)
        lam = V[:, -1] * np.sqrt(max(w[-1], 1e-12)); hn = np.clip(lam ** 2, 1e-6, 0.995)
        if np.max(np.abs(hn - h)) < tol:
            h = hn; break
        h = hn
    lam = V[:, -1] * np.sqrt(max(w[-1], 1e-12)); lam = lam * np.sign(lam.sum())
    return np.clip(lam, -0.9975, 0.9975)


def axis(X, skew):
    R = np.corrcoef(X, rowvar=False); w, V = np.linalg.eigh(R)
    return R, w, V[:, -2], abs(np.corrcoef(V[:, -2], skew)[0, 1])


def perm_p(v2, skew, rng):
    obs = abs(np.corrcoef(v2, skew)[0, 1]); p = len(skew)
    if p <= 8:
        vals = np.array([abs(np.corrcoef(v2, skew[list(q)])[0, 1]) for q in itertools.permutations(range(p))])
        return float((vals >= obs - 1e-12).mean()), len(vals)
    vz = (v2 - v2.mean()) / v2.std(); sz = (skew - skew.mean()) / skew.std()
    vals = np.concatenate([np.abs(rng.permuted(np.tile(sz, (5000, 1)), axis=1) @ vz / p) for _ in range(NPERM // 5000)])
    return float((1 + (vals >= obs - 1e-12).sum()) / (len(vals) + 1)), len(vals)


def bic_count(X):
    n, p = X.shape; R = np.corrcoef(X, rowvar=False); best = None
    for k in range(1, 6):
        if ((p - k) ** 2 - (p + k)) / 2 <= 0:
            break
        b = (n - 1) * vc.ml_fast(R, k)[2] + (p * k + p - k * (k - 1) / 2) * np.log(n)
        if best is None or b < best[1]:
            best = (k, b)
    return best[0]


def analyse(name, X, cols, seed):
    X = np.asarray(X, float); n, p = X.shape
    w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False)); s = np.sign(V[:, -1] * np.sign(V[:, -1].sum())); s[s == 0] = 1
    X = X * s                                                       # orientation: positive with the first component
    skew = stats.skew(X, axis=0); Z = vc.zmat(X); N = vc.zmat(transform(X, "normal"))
    R, wr, v2, a_rep = axis(Z, skew); Rn, wn, v2n, a_nor = axis(N, skew)
    p_rep, nperm = perm_p(v2, skew, default_rng(seed)); p_nor, _ = perm_p(v2n, skew, default_rng(seed + 1))
    lam = paf1(Rn); srt = np.sort(X, axis=0); ref = []
    rng = default_rng(seed + 2)
    for _ in range(NREF):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2)
        Y = np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0)
        _, wy, _, ay = axis(vc.zmat(Y), skew); ref.append((ay, wy[-2]))
    ref = np.array(ref); lo, med, hi = np.percentile(ref[:, 0], [5, 50, 95])
    many = n >= 5 * p
    row = dict(dataset=name, n_models=n, n_benchmarks=p, flipped=int((s < 0).sum()), eig1_share_reported=wr[-1] / p, eig1_share_normal=wn[-1] / p, eig2_reported=wr[-2], eig2_normal=wn[-2],
               a_reported=a_rep, a_normal=a_nor, p_reported=p_rep, p_normal=p_nor, permutations=nperm, ref_a_p05=lo, ref_a_p50=med, ref_a_p95=hi,
               ref_eig2_p50=np.median(ref[:, 1]), ref_eig2_p95=np.percentile(ref[:, 1], 95), p_ref_eig2_ge_observed=float((ref[:, 1] >= wr[-2]).mean()),
               bic_reported=bic_count(Z) if many else np.nan, bic_normal=bic_count(N) if many else np.nan,
               skew_min=skew.min(), skew_max=skew.max(), crit_i=bool(p_rep <= 0.05), crit_ii=bool(a_nor < a_rep), crit_iii=bool(a_rep >= lo and (a_rep <= hi or med > 0.9)))
    row["replicates"] = row["crit_i"] and row["crit_ii"] and row["crit_iii"]
    sg = np.sign(np.corrcoef(v2, skew)[0, 1]); sgn = np.sign(np.corrcoef(v2n, skew)[0, 1])
    pts = [dict(dataset=name, benchmark=c, skewness=skew[j], axis2_reported=sg * v2[j], axis2_normal=sgn * v2n[j], loading_normal=lam[j], flipped=bool(s[j] < 0)) for j, c in enumerate(cols)]
    rf = pd.DataFrame(ref, columns=["a_reported", "eig2_reported"]); rf.insert(0, "dataset", name)
    return row, pts, rf


def datasets():
    df = vc.load(); G = vc.grid(df, "G96"); yield "AA-96 (main grid)", G[vc.PRIMARY].values, list(vc.PRIMARY)
    Dn = vc.grid(df, "D409"); yield "AA-409", Dn[vc.DENSE9].values, list(vc.DENSE9)
    o = pd.read_csv(f"{D}/oll2.csv", low_memory=False); c = ["IFEval Raw", "BBH Raw", "MATH Lvl 5 Raw", "GPQA Raw", "MUSR Raw", "MMLU-PRO Raw"]
    o = o[c].apply(pd.to_numeric, errors="coerce").dropna().drop_duplicates(); yield "Open LLM Leaderboard v2", o.values, c
    m = pd.read_csv(f"{D}/desai_model_scores.csv"); m = m.drop(columns=["model"]).apply(pd.to_numeric, errors="coerce")
    full = m.loc[:, m.notna().all()]; full = full.loc[:, full.std() > 0]; yield "Desai et al., all columns", full.values, list(full.columns)
    cap = [x for x in ("civil_comments cnn_dm data_imputation entity_matching ethics_hard gsm8k hellaswag legal_support lsat math med_qa mmlu narrative_qa natural_questions openbook_qa raft synthetic_reasoning_natural truthful_qa wmdp xsum").split() if x in full.columns]
    yield "Desai et al., capability tests", full[cap].values, cap
    e = pd.read_csv(f"{D}/epoch_eci.csv"); W = e.pivot_table(index="model_id", columns="benchmark", values="performance", aggfunc="max")
    W = W.loc[:, W.notna().sum() >= 60]
    while W.dropna().shape[0] < 50 and W.shape[1] > 6:
        gain = {b: (W.drop(columns=b).dropna().shape[0], -W[b].notna().sum()) for b in W.columns}; W = W.drop(columns=max(gain, key=gain.get))
    E = W.dropna(); yield "Epoch benchmark table", E.values, list(E.columns)
    h = pd.read_csv(f"{D}/helm/repo/helm_data.csv"); h = h.iloc[4:].reset_index(drop=True); num = h.drop(columns=["Model"]).apply(pd.to_numeric, errors="coerce")
    for b in ("The_Pile_BPB", "TwitterAAE_BPB", "ICE_BPB"):
        num[b] = -num[b]
    num = num[num.isna().sum(axis=1) <= 5]; num = num.loc[:, num.isna().sum() <= 5]          # the authors' own inclusion rules
    drop = [b for b in ("MS_MARCO_(regular)_RR@10", "MS_MARCO_(TREC)_NDCG@10", "NaturalQuestions_(open-book)_F1", "MATH_(chain-of-thoughts)_Equivalent_(chain_of_thought)", "Data_imputation_EM", "Entity_matching_EM") if b in num]
    num = num.drop(columns=drop); comp = num.loc[:, num.notna().all()]
    yield "HELM (Burnell et al.), complete tasks", comp.values, list(comp.columns)
    imp = num.fillna(num.median()); yield "HELM (Burnell et al.), all 27 tasks", imp.values, list(imp.columns)


def main():
    t0 = time.time(); rows, pts, refs = [], [], []
    for i, (name, X, cols) in enumerate(datasets()):
        if X.shape[1] < 5 or X.shape[0] < 30 and not name.startswith("HELM"):
            rows.append(dict(dataset=name, n_models=X.shape[0], n_benchmarks=X.shape[1], replicates=np.nan)); continue
        r, p, f = analyse(name, X, cols, 5000 + 10 * i); rows.append(r); pts += p; refs.append(f)
        print(f"[{time.time()-t0:5.0f}s] {name}: n={r['n_models']} p={r['n_benchmarks']}", flush=True)
    S = pd.DataFrame(rows); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u8_replication.csv", index=False)
    pd.DataFrame(pts).to_csv(f"{OUT}/u8_axis_points.csv", index=False); pd.concat(refs).to_csv(f"{OUT}/u8_reference.csv.gz", index=False)
    return S


if __name__ == "__main__":
    S = main(); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    print(S.round(3).T.to_string())
