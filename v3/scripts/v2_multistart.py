"""Post-processing prompted by the independent verification, not in the frozen plan.

(1) Multi-start maximum likelihood for k = 1..5 on the four matrices of V2. The package fit and the single-start
    independent fit can stop at a local optimum; this table records the lowest discrepancy found over 100 random
    starts and recomputes chi-square, BIC, AIC, RMSEA and the retained counts from it.
(2) Sensitivity of the first-factor share at k = 3 to the lower bound on uniquenesses. The package bound is 0.005.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
from scipy.stats import chi2 as chi2dist
import v3core as vc

from v3paths import RESULTS as OUT
P = 12
BOUNDS = [0.02, 0.01, 0.005, 0.002, 0.001, 1e-4, 1e-6]


def share(L):
    ssl = (L ** 2).sum(0); return float(ssl.max() / ssl.sum())


def main():
    df = vc.load(); rows, brow = [], []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); Z = vc.zmat(G[vc.PRIMARY].values); n = len(G)
        for scale, X in (("raw", Z), ("dateadj", vc.date_adjust(Z, G["days"].values))):
            name = f"{gname}_{scale}"; R = np.corrcoef(X, rowvar=False)
            for k in range(1, 6):
                fa = vc.fa_fit(X, k, None); Llib = fa.loadings_; psilib = 1 - (Llib ** 2).sum(1)
                Flib = vc.ml_discrepancy(R, Llib, np.clip(psilib, 0.005, 1))
                L, psi, Fb, nbest, nst = vc.ml_multistart(R, k, 0.005, 100, seed=k, extra_starts=[np.clip(psilib, 0.005, 1)])
                chi2 = (n - 1) * Fb; dfk = ((P - k) ** 2 - (P + k)) / 2; q = P * k + P - k * (k - 1) / 2
                rows.append(dict(matrix=name, k=k, F_package=Flib, F_best=Fb, package_at_best=bool(Flib <= Fb + 1e-6), starts_at_best=nbest, n_starts=nst,
                                 chi2=chi2, df=dfk, p_value=float(chi2dist.sf(chi2, dfk)), BIC=chi2 + q * np.log(n), AIC=chi2 + 2 * q,
                                 RMSEA=float(np.sqrt(max(chi2 - dfk, 0) / (dfk * (n - 1)))), min_uniqueness=float(psi.min()),
                                 boundary=bool(psi.min() <= vc.HEYWOOD_TOL), n_at_bound=int((psi <= vc.HEYWOOD_TOL).sum()),
                                 first_factor_share_package=share(Llib) if k > 1 else 1.0, first_factor_share_best=share(L) if k > 1 else 1.0))
            for b in BOUNDS:
                L, psi, Fb, nbest, nst = vc.ml_multistart(R, 3, b, 100, seed=3)
                brow.append(dict(matrix=name, grid=gname, scale=scale, bound=b, share_k3=share(L), F=Fb, n_at_bound=int((psi <= b * 1.02 + 1e-9).sum()),
                                 at_bound=",".join(c for c, v in zip(vc.PRIMARY, psi) if v <= b * 1.02 + 1e-9)))
    M = pd.DataFrame(rows); M.to_csv(f"{OUT}/v2_k_models_multistart.csv", index=False)
    Bd = pd.DataFrame(brow)
    piv = Bd.pivot_table(index=["grid", "bound"], columns="scale", values="share_k3").reset_index()
    piv["drop_points"] = 100 * (piv["raw"] - piv["dateadj"])
    Bd.to_csv(f"{OUT}/v2_bound_sensitivity.csv", index=False); piv.to_csv(f"{OUT}/v2_bound_drop.csv", index=False)
    rules = []
    for name, d in M.groupby("matrix"):
        rules.append(dict(matrix=name, rule="BIC", k=int(d.loc[d.BIC.idxmin(), "k"]), detail=";".join(f"{v:.1f}" for v in d.BIC)))
        rules.append(dict(matrix=name, rule="AIC", k=int(d.loc[d.AIC.idxmin(), "k"]), detail=";".join(f"{v:.1f}" for v in d.AIC)))
    pd.DataFrame(rules).to_csv(f"{OUT}/v2_rules_multistart.csv", index=False)
    return M, Bd, piv, pd.DataFrame(rules)


if __name__ == "__main__":
    main()
