# s03_sensitivity.py -- how much the reported prediction numbers move under the points the definitions leave open
#  part 1: what is handed to FactorAnalyzer inside a fold (standardised scores, raw scores, or the correlation matrix)
#  part 2: training folds in which the library's ML fit stops above the best discrepancy the verifier's optimiser finds
#  part 3: bootstrap random-stream reading and Monte Carlo spread of the percentile limits
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import Ridge
from factor_analyzer.rotator import Rotator
import vcommon as vc
from vcommon import COLS, ECON, OTHER, OUT
t_start = time.time()
ALPHAS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
REPS = ["mean", "f1", "k3", "raw"]
ci = {c: i for i, c in enumerate(COLS)}; ri = {r: i for i, r in enumerate(REPS)}
df, g96, g89, t0 = vc.build_grids()
GR = {"G96": g96, "G89": g89}

def ridge_pred(Ftr, ytr, Fte):
    gs = GridSearchCV(Ridge(), {"alpha": ALPHAS}, cv=5, scoring="neg_mean_squared_error")
    gs.fit(Ftr, ytr)
    return gs.predict(Fte)

def pooled(E, A, B, targets):   # E: dict rep -> (p, n) squared errors
    return float(np.mean([E[A][ci[t]].mean() - E[B][ci[t]].mean() for t in targets]))

out = {}
for GRID, g in GR.items():
    X = g[COLS].to_numpy(dtype=float); n, p = X.shape
    saved = np.load(f"{OUT}/oof_{GRID}.npz")
    e0 = saved["e"]
    base = {r: e0[:, :, ri[r]] for r in REPS}
    folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))
    var = {v: {r: np.full((p, n), np.nan) for r in ["f1", "k3"]} for v in ["Z", "X", "R", "best"]}
    flags = []
    for ti, t in enumerate(COLS):
        pj = [j for j in range(p) if j != ti]
        for fi, (tr, te) in enumerate(folds):
            Xtr, Xte = X[tr][:, pj], X[te][:, pj]
            mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0, ddof=0)
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            ymu, ysd = X[tr, ti].mean(), X[tr, ti].std(ddof=0)
            ytr, yte = (X[tr, ti] - ymu) / ysd, (X[te, ti] - ymu) / ysd
            R = np.corrcoef(Ztr, rowvar=False); Rinv = np.linalg.pinv(R)
            # part 1: three ways of handing the fold to the library
            for v in ["Z", "X", "R"]:
                if v == "R":
                    f1 = vc.FactorAnalyzer(n_factors=1, rotation=None, method="ml", is_corr_matrix=True).fit(R)
                    f3 = vc.FactorAnalyzer(n_factors=3, rotation="oblimin", method="ml", is_corr_matrix=True).fit(R)
                else:
                    D = Ztr if v == "Z" else Xtr
                    f1, _ = vc.fa_ml(D, 1); f3, _ = vc.fa_ml(D, 3, rotation="oblimin")
                for rep, L in [("f1", f1.loadings_), ("k3", f3.loadings_)]:
                    pr = ridge_pred(Ztr @ Rinv @ L, ytr, Zte @ Rinv @ L)
                    var[v][rep][ti, te] = (yte - pr) ** 2
                if v == "Z":
                    libL = {1: f1.loadings_, 3: f3.loadings_}; libcorr = f1.corr_
            # part 2: is the library at the best discrepancy the verifier can find?
            for k, rep in [(1, "f1"), (3, "k3")]:
                rr = vc.lib_replay(libcorr, k)
                psi_o, L_o, f_o = vc.own_ml(R, k, n_random=8)
                gap = float(rr.fun - f_o)
                if gap > 1e-6:
                    flags.append(dict(target=t, fold=fi, k=k, F_lib=float(rr.fun), F_best=f_o, gap=gap,
                                      n_at_bound_lib=int(np.sum(rr.x <= 0.005 + 1e-9)), n_at_bound_best=int(np.sum(psi_o <= 0.005 + 1e-9))))
                    Lalt = L_o if k == 1 else Rotator(method="oblimin").fit_transform(L_o)
                    pr = ridge_pred(Ztr @ Rinv @ Lalt, ytr, Zte @ Rinv @ Lalt)
                    var["best"][rep][ti, te] = (yte - pr) ** 2
                else:
                    var["best"][rep][ti, te] = var["Z"][rep][ti, te]
    o = {"reproduces_saved_errors": float(max(np.abs(var["Z"]["f1"] - base["f1"]).max(), np.abs(var["Z"]["k3"] - base["k3"]).max()))}
    print(f"\n{GRID}: rerun with standardised input reproduces the saved errors to {o['reproduces_saved_errors']:.1e}")
    for v in ["Z", "X", "R", "best"]:
        E = dict(base); E["f1"] = var[v]["f1"]; E["k3"] = var[v]["k3"]
        o[v] = {f"{A}->{B}|{nm}": pooled(E, A, B, T) for A, B in [("mean", "f1"), ("f1", "k3"), ("mean", "k3"), ("k3", "raw")]
                for nm, T in [("econ4", ECON), ("other8", OTHER)]}
        print(f"   input {v:4s}:", {k: round(x, 6) for k, x in o[v].items()})
    o["folds_where_library_fit_is_not_the_best"] = flags
    print(f"   target-folds (of 60) where the library fit sits above the verifier's best discrepancy by more than 1e-6: "
          f"k=1: {sum(f['k'] == 1 for f in flags)}, k=3: {sum(f['k'] == 3 for f in flags)}")
    for f in flags:
        print("     ", f)
    # part 3: bootstrap stream readings
    dev = g["modelCreatorName"].to_numpy().astype(str)
    names = np.unique(dev); G = len(names); rows = [np.flatnonzero(dev == x) for x in names]
    def d_of(A, B): return np.mean([base[A][ci[t]] - base[B][ci[t]] for t in ECON], axis=0)
    def cfg(d, rng, B=2000): return np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(B)], [2.5, 97.5])
    def dv(d, rng, B=2000): return np.percentile([d[np.concatenate([rows[j] for j in rng.integers(0, G, G)])].mean() for _ in range(B)], [2.5, 97.5])
    contr = [("mean", "f1"), ("f1", "k3"), ("mean", "k3")]
    o["boot"] = {}
    r_c, r_d = np.random.default_rng(42), np.random.default_rng(42)     # one stream per unit, shared down the three contrasts
    for A, B in contr:
        d = d_of(A, B)
        fresh_c, fresh_d = cfg(d, np.random.default_rng(42)), dv(d, np.random.default_rng(42))
        shared_c, shared_d = cfg(d, r_c), dv(d, r_d)
        mc_c = np.array([cfg(d, np.random.default_rng(1000 + s)) for s in range(40)])
        mc_d = np.array([dv(d, np.random.default_rng(1000 + s)) for s in range(40)])
        o["boot"][f"{A}->{B}"] = dict(fresh_config=fresh_c.tolist(), fresh_developer=fresh_d.tolist(),
                                      shared_config=shared_c.tolist(), shared_developer=shared_d.tolist(),
                                      mc_sd_config=mc_c.std(axis=0, ddof=1).tolist(), mc_sd_developer=mc_d.std(axis=0, ddof=1).tolist())
        print(f"   boot {A}->{B}: fresh stream cfg [{fresh_c[0]:+.6f}, {fresh_c[1]:+.6f}] dev [{fresh_d[0]:+.6f}, {fresh_d[1]:+.6f}] | "
              f"stream shared down the list cfg [{shared_c[0]:+.6f}, {shared_c[1]:+.6f}] dev [{shared_d[0]:+.6f}, {shared_d[1]:+.6f}] | "
              f"SD of limits over 40 other seeds cfg {mc_c.std(axis=0, ddof=1).round(6)} dev {mc_d.std(axis=0, ddof=1).round(6)}")
    out[GRID] = o
with open(f"{OUT}/res_s03.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("\nsaved", f"{OUT}/res_s03.json", f"| total {time.time() - t_start:.1f} s")
