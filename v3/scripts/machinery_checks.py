"""Checks of the machinery that the paper cites, written to machinery_checks.csv.

1. Closed-form nested ridge (v3core.ridge_nested) against scikit-learn's GridSearchCV(Ridge) with the same inner
   splits, on the main grid, for every target and outer fold, with the mean index and with the raw scores as inputs.
2. The two maximum-likelihood routines (the factor_analyzer package and v3core.ml_fast) on the discrepancy function,
   read from v2_k_models.csv, for each number of factors.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
import v3core as vc
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from v3paths import RESULTS as OUT


def main():
    df = vc.load(); G = vc.grid(df, "G96"); X = G[vc.PRIMARY].values.astype(float); n = len(G)
    outer, _ = vc.outer_splits(G, "random", 0); rows = []; worst = 0.0; agree = 0; total = 0
    for t in vc.PRIMARY:
        j = vc.PRIMARY.index(t); preds = [c for c in range(len(vc.PRIMARY)) if c != j]
        for tr, te in outer:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            ytr = Ztr[:, j]; splits = vc._inner_splits(len(tr))
            for name, Atr, Ate in (("mean", Ztr[:, preds].mean(1, keepdims=True), Zte[:, preds].mean(1, keepdims=True)), ("raw", Ztr[:, preds], Zte[:, preds])):
                p1, _, best = vc.ridge_nested(Atr, ytr, Ate, splits)
                gs = GridSearchCV(Ridge(), {"alpha": vc.RIDGE_ALPHAS}, cv=splits, scoring="neg_mean_squared_error").fit(Atr, ytr)
                p2 = gs.best_estimator_.predict(Ate)
                worst = max(worst, float(np.abs(p1 - p2).max())); agree += int(best["alpha"] == gs.best_params_["alpha"]); total += 1
    rows.append(dict(check="ridge_closed_form_vs_gridsearchcv", quantity="max_abs_difference_in_predictions", value=worst, detail=f"{total} fits on G96, mean index and raw scores"))
    rows.append(dict(check="ridge_closed_form_vs_gridsearchcv", quantity="fits_with_the_same_alpha", value=agree, detail=f"of {total}"))
    rows.append(dict(check="ridge_closed_form_vs_gridsearchcv", quantity="fits", value=total, detail=""))
    K = pd.read_csv(f"{OUT}/v2_k_models.csv"); K["gap"] = (K.F - K.F_independent).abs()
    for k, d in K.groupby("k"):
        rows.append(dict(check="ml_package_vs_independent", quantity=f"max_abs_difference_in_discrepancy_k{k}", value=float(d.gap.max()), detail="over four matrices"))
    rows.append(dict(check="ml_package_vs_independent", quantity="max_abs_difference_in_discrepancy_k1_to_k4", value=float(K[K.k <= 4].gap.max()), detail="over four matrices"))
    rows.append(dict(check="ml_package_vs_independent", quantity="max_abs_difference_in_discrepancy_all", value=float(K.gap.max()), detail="over four matrices and k = 1 to 5"))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/machinery_checks.csv", index=False)
    return R


if __name__ == "__main__":
    print(main().to_string(index=False))
