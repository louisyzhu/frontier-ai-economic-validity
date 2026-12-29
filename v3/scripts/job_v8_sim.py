"""V8. Calibration by simulation: what each test detects at n = 96 and p = 12. Runs as a background job."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
from numpy.random import default_rng
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
import v3core as vc
from v2_factor_count import velicer_map, h3_rule
from v7_v11 import block_stats

from v3paths import RESULTS as OUT
N, P = 96, 12
ECON_IX = [vc.PRIMARY.index(c) for c in vc.ECON4]
R_LIGHT = int(os.environ.get("V8_R_LIGHT", 1000)); R_HEAVY = int(os.environ.get("V8_R_HEAVY", 300))
NJ = int(os.environ.get("V8_NJOBS", 2))
CONDS = [(0, "raw", "M0", 0.0), (1, "raw", "M1", 0.05), (2, "raw", "M1", 0.10), (3, "raw", "M1", 0.20),
         (4, "raw", "M1", 0.30), (5, "raw", "M1", 0.40), (6, "raw", "M3", np.nan),
         (7, "adj", "M0", 0.0), (8, "adj", "M1", 0.10), (9, "adj", "M1", 0.20), (10, "adj", "M1", 0.40)]


def reference():
    df = vc.load(); G = vc.grid(df, "G96"); Z = vc.zmat(G[vc.PRIMARY].values)
    Zadj = vc.date_adjust(Z, G["days"].values)
    ref = {}
    for name, X in (("raw", Z), ("adj", Zadj)):
        lam = vc.fa_fit(X, 1, None).loadings_[:, 0]
        ref[name] = (lam * np.sign(lam.sum()), X)
    fa3 = vc.fa_fit(Z, 3, "oblimin")
    psi = np.maximum(vc.oblique_uniquenesses(fa3.loadings_, fa3.phi_), 0.02)
    S3 = fa3.loadings_ @ fa3.phi_ @ fa3.loadings_.T + np.diag(psi)
    d = np.sqrt(np.diag(S3))
    return ref, S3 / np.outer(d, d)


def sigma(kind, lam, rho, S3):
    if kind == "M3":
        return S3
    a, g = lam.copy(), np.zeros(P)
    a[ECON_IX] = lam[ECON_IX] * np.sqrt(1 - rho); g[ECON_IX] = lam[ECON_IX] * np.sqrt(rho)
    return np.outer(a, a) + np.outer(g, g) + np.diag(1 - lam ** 2)


def light_stats(X, r, thr):
    R = np.corrcoef(X, rowvar=False)
    eig = np.linalg.eigvalsh(R)[::-1]; k_pa = int((eig > thr).sum())
    bic = []
    for k in range(1, 6):
        F = vc.ml_fast(R, k)[2]
        bic.append((N - 1) * F + (P * k + P - k * (k - 1) / 2) * np.log(N))
    ll = np.zeros(5)
    for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0, ddof=0); A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Rt = np.corrcoef(A, rowvar=False)
        for k in range(1, 6):
            L, psi, _, _ = vc.ml_fast(Rt, k); S = L @ L.T + np.diag(np.maximum(psi, 0.005))
            ld = np.linalg.slogdet(S)[1]
            ll[k - 1] += np.sum(-0.5 * (P * np.log(2 * np.pi) + ld + np.einsum("ij,jk,ik->i", B, np.linalg.inv(S), B)))
    T, t, rank, share, gap = block_stats(R, "factor", 4)
    d6, d7, err = 0.0, np.nan, ""
    try:
        fa3 = vc.fa_fit(X, 3, "oblimin"); d7 = float(any(h3_rule(fa3.loadings_, vc.ECON4)))
        if k_pa >= 2:
            fa = fa3 if k_pa == 3 else vc.fa_fit(X, k_pa, "oblimin")
            d6 = float(any(h3_rule(fa.loadings_, vc.ECON4)))
    except Exception as e:                       # a failed rotation is recorded, never silently dropped
        err = f"light:{type(e).__name__}"
        if k_pa >= 2:
            d6 = np.nan
    return dict(k_pa=k_pa, k_bic=int(np.argmin(bic)) + 1, k_map=velicer_map(R)[0], k_cv=int(np.argmax(ll)) + 1,
                T_econ=t, rank_share=share, T_gap=gap, d6=d6, d7=d7, error=err)


def heavy_stats(X):
    splits = list(KFold(5, shuffle=True, random_state=0).split(X))
    reps = ["mean", "f1", "k3", "kpa"]
    SE = {rep: np.zeros((4, N)) for rep in reps}
    for ti, tgt in enumerate(ECON_IX):
        Z = X[:, [j for j in range(P) if j != tgt]]; y = X[:, tgt]
        for tr, te in splits:
            ymu, ysd = y[tr].mean(), (y[tr].std(ddof=0) or 1)
            ytr, yte = (y[tr] - ymu) / ysd, (y[te] - ymu) / ysd
            Rp, _ = vc.build_reps(Z[tr], Z[te], reps, fast_f1=True)
            inner = vc._inner_splits(len(tr))
            for rep in reps:
                SE[rep][ti, te] = (yte - vc.ridge_nested(Rp[rep][0], ytr, Rp[rep][1], inner)[0]) ** 2
    out = {}
    for lab, a, b in (("c5", "mean", "k3"), ("c2", "mean", "f1"), ("c4", "f1", "k3"), ("c1", "mean", "kpa")):
        D = SE[a] - SE[b]
        d, lo, hi = vc.boot_interval(D, B=1000)
        n_above = sum(1 for i in range(4) if (lambda q: q[0] > 0 and q[1] > 0)(vc.boot_interval(D[[i]], B=1000)))
        out[f"dmse_{lab}"] = d; out[f"pooled_{lab}"] = int(lo > 0); out[f"dec_{lab}"] = int(lo > 0 and n_above >= 3)
    return out


def one(c, r, S, thr, heavy):
    X = default_rng(10000 * c + r).multivariate_normal(np.zeros(P), S, size=N)
    X = (X - X.mean(0)) / X.std(0, ddof=0)
    out = dict(condition=c, replicate=r, **light_stats(X, r, thr))
    if heavy:
        try:
            out.update(heavy_stats(X))
        except Exception as e:
            out["error"] = (out.get("error", "") + f" heavy:{type(e).__name__}").strip()
    return out


if __name__ == "__main__":
    t0 = time.time()
    ref, S3 = reference(); thr = vc.pa_thresholds(N, P)
    obs = []
    for name, (lam, X) in ref.items():
        obs.append(dict(reference=name, **light_stats(X, 0, thr), **heavy_stats(X)))
    pd.DataFrame(obs).to_csv(f"{OUT}/v8_observed.csv", index=False)
    print(f"[{time.time()-t0:5.0f}s] observed rows written", flush=True)
    allrows = []
    for c, refname, kind, rho in CONDS:
        S = sigma(kind, ref[refname][0], rho, S3)
        assert np.all(np.linalg.eigvalsh(S) > 0) and np.allclose(np.diag(S), 1)
        res = Parallel(n_jobs=NJ, batch_size=10)(delayed(one)(c, r, S, thr, r < R_HEAVY) for r in range(R_LIGHT))
        d = pd.DataFrame(res); d.insert(1, "reference", refname); d.insert(2, "model", kind); d.insert(3, "rho", rho)
        allrows.append(d); pd.concat(allrows).to_csv(f"{OUT}/v8_sim_replicates.csv.gz", index=False)
        print(f"[{time.time()-t0:5.0f}s] condition {c} ({refname} {kind} rho={rho}) done", flush=True)
    A = pd.concat(allrows)
    A["d1"] = (A.k_pa >= 2).astype(int); A["d2"] = (A.k_bic >= 2).astype(int); A["d3"] = (A.k_map >= 2).astype(int)
    A["d4"] = (A.k_cv >= 2).astype(int); A["d5"] = (A.rank_share <= 0.05).astype(int)
    A = A.rename(columns={"dec_c5": "d8", "dec_c2": "d9", "dec_c4": "d10", "dec_c1": "d11"})
    rates, stats = [], []
    decs = ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "pooled_c5", "pooled_c2", "pooled_c4", "pooled_c1"]
    for (c, refname, kind, rho), g in A.groupby(["condition", "reference", "model", "rho"], dropna=False):
        rates.append(dict(condition=c, reference=refname, model=kind, rho=rho, decision="replicates_with_error",
                          rate=float((g["error"].fillna("") != "").mean()), mc_se=np.nan, n=len(g)))
        for dname in decs:
            s = g[dname].dropna(); p = float(s.mean())
            rates.append(dict(condition=c, reference=refname, model=kind, rho=rho, decision=dname, rate=p,
                              mc_se=float(np.sqrt(p * (1 - p) / len(s))), n=len(s)))
        for col in ("k_pa", "k_bic", "k_map", "k_cv", "T_econ", "rank_share", "T_gap", "dmse_c5", "dmse_c2", "dmse_c4", "dmse_c1"):
            s = g[col].dropna()
            stats.append(dict(condition=c, reference=refname, model=kind, rho=rho, statistic=col, mean=float(s.mean()),
                              p05=float(s.quantile(0.05)), p50=float(s.quantile(0.5)), p95=float(s.quantile(0.95)), n=len(s)))
    pd.DataFrame(rates).to_csv(f"{OUT}/v8_sim_rates.csv", index=False)
    pd.DataFrame(stats).to_csv(f"{OUT}/v8_sim_stats.csv", index=False)
    print(f"[{time.time()-t0:5.0f}s] simulation complete, {len(A)} replicates", flush=True)
