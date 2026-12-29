"""Recompute the version-2 quantities that version 3 still prints, and build the appendix tables of the sample.

Outputs
  archived_checks.csv     release-date association (H2 part i), KMO, mean Spearman correlation, eigenvalues
  table_96_configurations.csv   the 96 complete-case configurations with developer, release date and variant label
  u3_gdpval_noise.csv     unplanned: the rating-noise share implied by the operator's published GDPval intervals
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
import v3core as vc

from v3paths import RESULTS as OUT


def ols_r2(x, y):
    A = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ b
    return float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    df = vc.load(); rows = []
    def add(q, grid, value, note=""):
        rows.append(dict(quantity=q, grid=grid, value=value, note=note))
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); Z = vc.zmat(G[vc.PRIMARY].values); days = G["days"].values; ms = Z.mean(1)
        # archived cell 25: three-factor oblimin, factor_analyzer transform, OLS R2 of each factor's scores on days
        fa = vc.fa_fit(Z, 3, "oblimin"); sc = fa.transform(Z)
        sc = sc * np.sign([np.corrcoef(sc[:, i], ms)[0, 1] for i in range(3)])
        ssl = (fa.loadings_ ** 2).sum(0); dom = int(np.argsort(ssl)[::-1][0])
        r2s = [ols_r2(days, sc[:, i]) for i in range(3)]
        add("date_r2_ols_dominant_factor_k3_oblimin", gname, r2s[dom], f"factors {[round(v, 4) for v in r2s]}; dominant index {dom}; strongest {bool(r2s[dom] == max(r2s))}")
        # count-free companions: one-factor score, first principal component, mean index
        R = np.corrcoef(Z, rowvar=False); lam = vc.fa_fit(Z, 1, None).loadings_[:, 0]; lam = lam * np.sign(lam.sum())
        f1 = Z @ np.linalg.pinv(R) @ lam
        w, V = np.linalg.eigh(R); pc1 = Z @ (V[:, -1] * np.sign(V[:, -1].sum()))
        add("date_r2_ols_one_factor_score", gname, ols_r2(days, f1))
        add("date_r2_ols_first_principal_component", gname, ols_r2(days, pc1))
        add("date_r2_ols_mean_index", gname, ols_r2(days, ms))
        for j, c in enumerate(vc.PRIMARY):
            add(f"date_r2_ols_benchmark_{c}", gname, ols_r2(days, Z[:, j]))
        add("one_factor_loading_min", gname, float(lam.min())); add("one_factor_loading_max", gname, float(lam.max()))
        for j, c in enumerate(vc.PRIMARY):
            add(f"one_factor_loading_{c}", gname, float(lam[j]))
        kmo_all, kmo_model = calculate_kmo(Z); chi, p = calculate_bartlett_sphericity(Z)
        add("kmo", gname, float(kmo_model)); add("bartlett_chi2", gname, float(chi), f"p {p:.3g}")
        rho = spearmanr(G[vc.PRIMARY].values).statistic; off = rho[np.triu_indices(12, 1)]
        add("mean_offdiag_spearman", gname, float(off.mean()), f"min {off.min():.3f}")
        rp = R[np.triu_indices(12, 1)]
        add("mean_offdiag_pearson", gname, float(rp.mean()), f"min {rp.min():.3f}")
        add("n_rows", gname, len(G)); add("n_base_models", gname, int(G["base"].nunique())); add("n_developers", gname, int(G["developer"].nunique()))
        vcnt = G["developer"].value_counts()
        add("rows_top3_developers", gname, int(vcnt.iloc[:3].sum()), ", ".join(f"{k} {v}" for k, v in vcnt.iloc[:3].items()))
        bcnt = G["base"].value_counts()
        add("base_models_with_several_rows", gname, int((bcnt > 1).sum()), ", ".join(f"{k} {v}" for k, v in bcnt[bcnt > 1].items()))
    pd.DataFrame(rows).to_csv(f"{OUT}/archived_checks.csv", index=False)

    # appendix table of the 96 configurations
    G = vc.grid(df, "G96")
    T = G[["name", "developer", "releaseDate", "isReasoning", "isOpenWeights", "base", "intelligenceIndex"]].copy()
    T["releaseDate"] = T["releaseDate"].dt.strftime("%Y-%m-%d")
    T["variant"] = [n[len(b):].strip() if n.startswith(b) else "" for n, b in zip(T["name"], T["base"])]
    T["rows_of_base"] = T["base"].map(T["base"].value_counts())
    T = T.sort_values(["developer", "base", "name"]).reset_index(drop=True)
    T.to_csv(f"{OUT}/table_96_configurations.csv", index=False)

    # unplanned U3: the operator's published GDPval intervals against the spread of ratings
    u3 = []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); g = G.dropna(subset=["gdpval_lower95", "gdpval_upper95"])
        se = (g.gdpval_upper95 - g.gdpval_lower95) / (2 * 1.959964)
        u3.append(dict(grid=gname, n=len(g), elo_sd=float(g.gdpval_elo.std(ddof=0)), mean_half_width=float(((g.gdpval_upper95 - g.gdpval_lower95) / 2).mean()),
                       mean_se=float(se.mean()), noise_share=float((se ** 2).mean() / g.gdpval_elo.var(ddof=0)), status="unplanned"))
    pd.DataFrame(u3).to_csv(f"{OUT}/u3_gdpval_noise.csv", index=False)
    return pd.DataFrame(rows), T, pd.DataFrame(u3)


if __name__ == "__main__":
    main()
