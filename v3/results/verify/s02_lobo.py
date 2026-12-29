# s02_lobo.py -- items E, F, G (G96) and I (G89): leave-one-benchmark-out ridge prediction
# Grid chosen by the environment variable VERIFY_GRID (G96 or G89).
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import Ridge
import vcommon as vc
from vcommon import COLS, ECON, OTHER, OUT
np.set_printoptions(precision=6, suppress=True, linewidth=220)

GRID = os.environ.get("VERIFY_GRID", "G96")
ALPHAS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
REPS = ["mean", "f1", "k3", "raw"]
t_start = time.time()

df, g96, g89, t0 = vc.build_grids()
g = {"G96": g96, "G89": g89}[GRID]
X = g[COLS].to_numpy(dtype=float)
dev = g["modelCreatorName"].to_numpy().astype(str)
n, p = X.shape
folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))   # the same folds for every target

def own_ridge_cv(Ftr, ytr, Fte):
    """Verifier's own closed-form ridge with intercept and its own inner 5-fold selection (contiguous folds,
    mean of the fold MSEs, first best penalty), used to cross-check the GridSearchCV path."""
    m = len(ytr)
    sizes = np.full(5, m // 5); sizes[: m % 5] += 1
    edges = np.concatenate([[0], np.cumsum(sizes)])
    def fit(Xa, ya, a):
        xm, ym = Xa.mean(axis=0), ya.mean()
        Xc = Xa - xm
        b = np.linalg.solve(Xc.T @ Xc + a * np.eye(Xa.shape[1]), Xc.T @ (ya - ym))
        return b, ym - xm @ b
    score = []
    for a in ALPHAS:
        ms = []
        for j in range(5):
            va = np.arange(edges[j], edges[j + 1]); tr = np.setdiff1d(np.arange(m), va)
            b, c = fit(Ftr[tr], ytr[tr], a)
            ms.append(np.mean((ytr[va] - (Ftr[va] @ b + c)) ** 2))
        score.append(np.mean(ms))
    a = ALPHAS[int(np.argmin(score))]
    b, c = fit(Ftr, ytr, a)
    return Fte @ b + c, a

e = np.full((p, n, len(REPS)), np.nan)        # out-of-fold squared errors, standardised target scale
yhat = np.full((p, n, len(REPS)), np.nan)
ystd = np.full((p, n), np.nan)                # fold-standardised target values
alpha_sel = np.full((p, 5, len(REPS)), np.nan)
fold_id = np.full(n, -1)
fa_warn = []
max_gap_pred, n_alpha_mismatch = 0.0, 0
for ti, t in enumerate(COLS):
    pj = [j for j in range(p) if j != ti]
    for fi, (tr, te) in enumerate(folds):
        fold_id[te] = fi
        Xtr, Xte = X[tr][:, pj], X[te][:, pj]
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0, ddof=0)
        Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
        ymu, ysd = X[tr, ti].mean(), X[tr, ti].std(ddof=0)
        ytr, yte = (X[tr, ti] - ymu) / ysd, (X[te, ti] - ymu) / ysd
        R = np.corrcoef(Ztr, rowvar=False)
        Rinv = np.linalg.pinv(R)
        fa1, w1 = vc.fa_ml(Ztr, 1)                          # one-factor ML, unrotated
        fa3, w3 = vc.fa_ml(Ztr, 3, rotation="oblimin")      # three-factor ML, oblimin pattern loadings
        if w1 or w3:
            fa_warn.append((t, fi, w1, w3))
        lam, L3 = fa1.loadings_, fa3.loadings_
        assert lam.shape == (11, 1) and L3.shape == (11, 3)
        feats = {"mean": (Ztr.mean(axis=1, keepdims=True), Zte.mean(axis=1, keepdims=True)),
                 "f1": (Ztr @ Rinv @ lam, Zte @ Rinv @ lam),
                 "k3": (Ztr @ Rinv @ L3, Zte @ Rinv @ L3),
                 "raw": (Ztr, Zte)}
        for ri, rep in enumerate(REPS):
            Ftr, Fte = feats[rep]
            gs = GridSearchCV(Ridge(), {"alpha": ALPHAS}, cv=5, scoring="neg_mean_squared_error")
            gs.fit(Ftr, ytr)
            pr = gs.predict(Fte)
            yhat[ti, te, ri] = pr
            e[ti, te, ri] = (yte - pr) ** 2
            alpha_sel[ti, fi, ri] = gs.best_params_["alpha"]
            pr2, a2 = own_ridge_cv(Ftr, ytr, Fte)
            max_gap_pred = max(max_gap_pred, float(np.abs(pr - pr2).max()))
            n_alpha_mismatch += int(a2 != gs.best_params_["alpha"])
        ystd[ti, te] = yte
assert not np.isnan(e).any() and not np.isnan(ystd).any()
print(f"{GRID}: n = {n}, folds sizes {[len(te) for _, te in folds]}, elapsed {time.time() - t_start:.1f} s")
print("cross-check of GridSearchCV+Ridge against own closed-form ridge with own inner folds: max |prediction gap| =",
      max_gap_pred, "| penalty mismatches:", n_alpha_mismatch, "of", p * 5 * len(REPS))
print("factor-fit warnings in folds:", len(fa_warn), fa_warn[:5])

np.savez(f"{OUT}/oof_{GRID}.npz", e=e, yhat=yhat, ystd=ystd, alpha_sel=alpha_sel, fold_id=fold_id,
         cols=np.array(COLS), reps=np.array(REPS), dev=dev, slug=g["slug"].to_numpy().astype(str))

MSE = e.mean(axis=1)                                   # (target, representation)
ci = {c: i for i, c in enumerate(COLS)}; ri = {r: i for i, r in enumerate(REPS)}
def dmse(A, B, targets):
    return float(np.mean([MSE[ci[t], ri[A]] - MSE[ci[t], ri[B]] for t in targets]))
def drow(A, B, targets):
    return np.mean([e[ci[t], :, ri[A]] - e[ci[t], :, ri[B]] for t in targets], axis=0)     # d_i
def boot_config(d, B=2000):
    rng = np.random.default_rng(42); m = len(d)
    s = np.array([d[rng.integers(0, m, m)].mean() for _ in range(B)])
    return np.percentile(s, [2.5, 97.5])
def boot_dev(d, dev, B=2000):
    names = np.unique(dev); G = len(names)
    rows = [np.flatnonzero(dev == x) for x in names]
    rng = np.random.default_rng(42)
    s = np.empty(B)
    for b in range(B):
        draw = rng.integers(0, G, G)
        s[b] = d[np.concatenate([rows[j] for j in draw])].mean()
    return np.percentile(s, [2.5, 97.5])
def r2(t, rep):
    y = ystd[ci[t]]
    return float(1.0 - e[ci[t], :, ri[rep]].sum() / ((y - y.mean()) ** 2).sum())

out = {"grid": GRID, "n": int(n), "n_developers": int(len(np.unique(dev)))}
CONTR = [("mean", "f1"), ("f1", "k3"), ("mean", "k3"), ("k3", "raw")]
print(f"\nE/I. dMSE on {GRID} (ridge, leave-one-benchmark-out)")
out["dmse"] = {}
for A, B in CONTR:
    ev, ov = dmse(A, B, ECON), dmse(A, B, OTHER)
    out["dmse"][f"{A}->{B}"] = dict(econ4=ev, other8=ov, all12=dmse(A, B, COLS),
                                    per_target={t: dmse(A, B, [t]) for t in COLS})
    print(f"   dMSE({A}->{B}): economic four = {ev:+.6f} | other eight = {ov:+.6f}")
print("   per-target dMSE(mean->f1), economic targets:", {t: round(dmse("mean", "f1", [t]), 6) for t in ECON})
print("   per-target dMSE(mean->k3), economic targets:", {t: round(dmse("mean", "k3", [t]), 6) for t in ECON})

print(f"\nF. bootstrap intervals for the pooled economic contrasts on {GRID} (B = 2000, default_rng(42) fresh for each)")
out["boot"] = {}
for A, B in CONTR:
    d = drow(A, B, ECON)
    assert abs(d.mean() - dmse(A, B, ECON)) < 1e-12
    c, v = boot_config(d), boot_dev(d, dev)
    out["boot"][f"{A}->{B}"] = dict(point=float(d.mean()), config=[float(c[0]), float(c[1])], developer=[float(v[0]), float(v[1])])
    print(f"   dMSE({A}->{B}) = {d.mean():+.6f} | configuration [{c[0]:+.6f}, {c[1]:+.6f}] | developer [{v[0]:+.6f}, {v[1]:+.6f}]")

print(f"\nG. out-of-fold R2 on {GRID}")
out["r2"] = {rep: {t: r2(t, rep) for t in COLS} for rep in REPS}
out["r2_mean_econ4"] = {rep: float(np.mean([r2(t, rep) for t in ECON])) for rep in REPS}
out["r2_mean_other8"] = {rep: float(np.mean([r2(t, rep) for t in OTHER])) for rep in REPS}
print("   mean R2 over the economic four:", {k: round(v, 6) for k, v in out["r2_mean_econ4"].items()})
print("   mean R2 over the other eight  :", {k: round(v, 6) for k, v in out["r2_mean_other8"].items()})
out["mse"] = {rep: {t: float(MSE[ci[t], ri[rep]]) for t in COLS} for rep in REPS}
out["alpha_counts"] = {rep: {str(a): int((alpha_sel[:, :, ri[rep]] == a).sum()) for a in ALPHAS} for rep in REPS}
print("   penalties selected (count over 60 target-folds):", out["alpha_counts"])
out["checks"] = dict(max_prediction_gap_vs_own_ridge=max_gap_pred, penalty_mismatches=n_alpha_mismatch,
                     n_factor_fit_warnings=len(fa_warn))
with open(f"{OUT}/res_s02_{GRID}.json", "w") as fh:
    json.dump(out, fh, indent=1)
print("\nsaved", f"{OUT}/res_s02_{GRID}.json", "and", f"{OUT}/oof_{GRID}.npz", f"| total {time.time() - t_start:.1f} s")
