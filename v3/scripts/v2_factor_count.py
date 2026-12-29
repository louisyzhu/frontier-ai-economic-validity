"""V2. Factor-count evidence with code, on raw and date-adjusted scores of G96 and G89."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, numpy as np, pandas as pd
from scipy.stats import chi2 as chi2dist
from sklearn.model_selection import KFold
import v3core as vc

from v3paths import RESULTS as OUT
P = len(vc.PRIMARY)


def velicer_map(R):
    """Minimum average partial (Velicer, 1976), squared partial correlations."""
    p = R.shape[0]
    w, V = np.linalg.eigh(R); o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    A = V * np.sqrt(np.maximum(w, 0))
    fm = [(np.sum(R ** 2) - p) / (p * (p - 1))]
    for m in range(1, p - 1):
        C = R - A[:, :m] @ A[:, :m].T
        d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
        Cs = C / np.outer(d, d)
        fm.append((np.sum(Cs ** 2) - p) / (p * (p - 1)))
    return int(np.argmin(fm)), fm


def k_models(X, n):
    R = np.corrcoef(X, rowvar=False)
    rows = []
    for k in range(1, 6):
        fa = vc.fa_fit(X, k, None)
        L, psi = fa.loadings_, fa.get_uniquenesses()
        F = vc.ml_discrepancy(R, L, psi)
        L2, psi2, F2, ok = vc.ml_fast(R, k)
        chi2 = (n - 1) * F; dfk = ((P - k) ** 2 - (P + k)) / 2; q = P * k + P - k * (k - 1) / 2
        ssl = (L ** 2).sum(0)
        rows.append(dict(k=k, F=F, chi2=chi2, df=dfk, p_value=float(chi2dist.sf(chi2, dfk)), q=q,
                         BIC=chi2 + q * np.log(n), AIC=chi2 + 2 * q,
                         RMSEA=float(np.sqrt(max(chi2 - dfk, 0) / (dfk * (n - 1)))), min_uniqueness=float(psi.min()),
                         heywood=bool(psi.min() <= 0.005 + 1e-6), F_independent=F2, converged=bool(abs(F - F2) < 1e-6),
                         first_factor_share=float(ssl[0] / ssl.sum())))
    return pd.DataFrame(rows), R


def cv_loglik(X, reps=20):
    n = len(X); rows = []
    for s in range(reps):
        ll = {k: [] for k in range(1, 6)}
        for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
            mu, sd = X[tr].mean(0), X[tr].std(0, ddof=0)
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            for k in range(1, 6):
                fa = vc.fa_fit(A, k, None)
                psi = np.maximum(fa.get_uniquenesses(), 0.005)
                S = fa.loadings_ @ fa.loadings_.T + np.diag(psi)
                sgn, ld = np.linalg.slogdet(S)
                qf = np.einsum("ij,jk,ik->i", B, np.linalg.inv(S), B)
                ll[k].extend(-0.5 * (P * np.log(2 * np.pi) + ld + qf))
        rows.append({"repetition": s, **{f"k{k}": float(np.mean(v)) for k, v in ll.items()}})
    return pd.DataFrame(rows)


def h3_rule(L, block):
    """True for a factor when every block benchmark loads at 0.40 or above on it and above its other loadings."""
    ix = [vc.PRIMARY.index(b) for b in block]; A = np.abs(L)
    return [bool(all(A[i, f] >= 0.40 and A[i, f] > np.delete(A[i], f).max() for i in ix)) for f in range(L.shape[1])]


def main():
    t0 = time.time(); df = vc.load()
    KM, EIG, RULES, CV, LOAD, PHI, H3 = [], [], [], [], [], [], []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); Z = vc.zmat(G[vc.PRIMARY].values); n = len(G)
        for scale, X in (("raw", Z), ("dateadj", vc.date_adjust(Z, G["days"].values))):
            name = f"{gname}_{scale}"
            km, R = k_models(X, n); km.insert(0, "matrix", name); KM.append(km)
            k_pa, real, thr = vc.pa_k(X)
            for j in range(P):
                EIG.append(dict(matrix=name, factor=j + 1, eigenvalue=real[j], pa_threshold=thr[j]))
            k_map, fm = velicer_map(R)
            cv = cv_loglik(X); cv.insert(0, "matrix", name); CV.append(cv)
            means = cv[[f"k{k}" for k in range(1, 6)]].mean()
            sel = cv[[f"k{k}" for k in range(1, 6)]].values.argmax(1) + 1
            RULES += [dict(matrix=name, rule="parallel_analysis", k=k_pa, detail=f"eig2 {real[1]:.3f} vs {thr[1]:.3f}"),
                      dict(matrix=name, rule="kaiser", k=int((real > 1).sum()), detail=""),
                      dict(matrix=name, rule="BIC", k=int(km.loc[km.BIC.idxmin(), "k"]), detail=";".join(f"{v:.1f}" for v in km.BIC)),
                      dict(matrix=name, rule="AIC", k=int(km.loc[km.AIC.idxmin(), "k"]), detail=";".join(f"{v:.1f}" for v in km.AIC)),
                      dict(matrix=name, rule="MAP", k=k_map, detail=";".join(f"{v:.4f}" for v in fm[:6])),
                      dict(matrix=name, rule="cv_loglik", k=int(means.values.argmax() + 1),
                           detail="mean " + ";".join(f"{v:.3f}" for v in means) + " | share " +
                                  ";".join(f"{(sel == k).mean():.2f}" for k in range(1, 6))),
                      dict(matrix=name, rule="first_eigenvalue_share", k=np.nan, detail=f"{real[0] / P:.4f}")]
            for k in (2, 3, 4):
                fa = vc.fa_fit(X, k, "oblimin"); L = fa.loadings_
                for i, b in enumerate(vc.PRIMARY):
                    for f in range(k):
                        LOAD.append(dict(matrix=name, k=k, benchmark=b, factor=f + 1, loading=L[i, f]))
                for a in range(k):
                    for b2 in range(a + 1, k):
                        PHI.append(dict(matrix=name, k=k, f_a=a + 1, f_b=b2 + 1, phi=fa.phi_[a, b2]))
                for bname, block in (("economic4", vc.ECON4), ("economic5", vc.ECON5)):
                    for f, ok in enumerate(h3_rule(L, block)):
                        H3.append(dict(matrix=name, k=k, block=bname, factor=f + 1, rule_met=ok,
                                       min_block_loading=float(np.abs(L[[vc.PRIMARY.index(x) for x in block], f]).min())))
            print(f"[{time.time()-t0:4.0f}s] {name} done", flush=True)
    out = {}
    for nm, rows in (("v2_k_models", pd.concat(KM)), ("v2_eigen_pa", pd.DataFrame(EIG)), ("v2_rules", pd.DataFrame(RULES)),
                     ("v2_cv_loglik", pd.concat(CV)), ("v2_loadings", pd.DataFrame(LOAD)), ("v2_phi", pd.DataFrame(PHI)),
                     ("v2_h3_rule", pd.DataFrame(H3))):
        rows.to_csv(f"{OUT}/{nm}.csv", index=False); out[nm] = rows
    return out


if __name__ == "__main__":
    main()
