"""Shared core for version 3, round 1 of One Capability or Many?.

Every definition follows PLAN_v3_round1.md and the archived notebook
(notebook/analysis.ipynb at repository HEAD dc2103e): cell 19 (grids), cell 21
(parallel analysis), cell 39 (rung builder), cell 41 (nested cross-validation),
cell 58 (deduplication). Nothing here writes to the archived repository.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import re, warnings, itertools
import numpy as np, pandas as pd
from numpy.random import default_rng
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut, GridSearchCV, ParameterGrid
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from factor_analyzer import FactorAnalyzer
import factor_analyzer.factor_analyzer as fam, sklearn.utils as sku

warnings.filterwarnings("ignore")
# factor_analyzer / scikit-learn shim, as in the archived notebook
_orig = sku.check_array
def _shim(*a, **k):
    if "force_all_finite" in k:
        k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig(*a, **k)
fam.check_array = _shim

from v3paths import DATA, CANON
PRIMARY = ["gpqa", "hle", "omniscience", "tau2", "ifbench", "lcr", "scicode", "critpt",
           "terminalbenchHard", "gdpval_elo", "terminalbenchV21", "tauBanking"]
DENSE9 = ["gpqa", "hle", "omniscience", "tau2", "ifbench", "lcr", "scicode", "critpt", "terminalbenchHard"]
ECON4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]
ECON5 = ECON4 + ["terminalbenchHard"]
NONECON8 = [c for c in PRIMARY if c not in ECON4]
TAXONOMY = {"gdpval_elo": "Economic", "terminalbenchV21": "Economic", "tauBanking": "Economic", "tau2": "Economic",
            "gpqa": "Academic", "hle": "Academic", "omniscience": "Academic", "scicode": "Scientific-coding",
            "critpt": "Scientific-coding", "terminalbenchHard": "Scientific-coding", "lcr": "Long-context",
            "ifbench": "Instruction-following"}
RIDGE_ALPHAS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
EN_GRID = {"alpha": [0.03, 0.1, 0.3, 1], "l1_ratio": [0.2, 0.5, 0.8]}
RF_GRID = {"n_estimators": [300], "max_depth": [None, 4], "min_samples_leaf": [1, 3]}
GBM_GRID = {"n_estimators": [200], "max_depth": [2, 3], "learning_rate": [0.05, 0.1]}


# ----------------------------------------------------------------------------- data and grids
def base_key(nm):
    """Archived deduplication key (cell 58)."""
    b = re.sub(r'\s*\((?:Non-reasoning|Reasoning|high|medium|low|minimal|Preview|preview)[^)]*\)', '', str(nm))
    b = re.sub(r'\s+(high|medium|low|minimal)$', '', b, flags=re.I)
    return b.strip()


def load():
    df = pd.read_csv(DATA)
    df["releaseDate"] = pd.to_datetime(df["releaseDate"], errors="coerce")
    df["base"] = df["name"].apply(base_key)
    df["developer"] = df["modelCreatorName"]
    return df


def grid(df, which, cols=None):
    """G96, G89 (archived dedup), G86 (strict dedup), D409, D_dedup9. Row order follows the archived code."""
    cols = PRIMARY if cols is None else cols
    daymin = df["releaseDate"].min()
    d = df.copy()
    d["_ii"] = d["intelligenceIndex"].fillna(-np.inf)
    if which == "G96":
        G = d.dropna(subset=PRIMARY).copy().reset_index(drop=True)
    elif which == "G89":
        dedup = d.sort_values("_ii", ascending=False).groupby("base", as_index=False).first()
        G = dedup.dropna(subset=PRIMARY).copy().reset_index(drop=True)
    elif which == "G86":
        top = d.sort_values("_ii", ascending=False).groupby("base", as_index=False).head(1)
        G = top.sort_values("base").dropna(subset=PRIMARY).copy().reset_index(drop=True)
    elif which == "D409":
        G = d.dropna(subset=DENSE9).copy().reset_index(drop=True)
    elif which == "D_dedup9":
        dedup = d.sort_values("_ii", ascending=False).groupby("base", as_index=False).first()
        G = dedup.dropna(subset=DENSE9).copy().reset_index(drop=True)
    else:
        raise ValueError(which)
    G["days"] = (G["releaseDate"] - daymin).dt.days.astype(float)
    return G


def zmat(X):
    X = np.asarray(X, dtype=float)
    return (X - X.mean(0)) / X.std(0, ddof=0)


def date_adjust(Z, days):
    """Cell 25: OLS residuals of each standardised column on days (with intercept)."""
    A = np.column_stack([np.ones(len(days)), days])
    beta, *_ = np.linalg.lstsq(A, Z, rcond=None)
    return Z - A @ beta


# ----------------------------------------------------------------------------- parallel analysis
_PA_CACHE = {}
def pa_thresholds(n, p, n_iter=1000, seed=42):
    """Archived parallel_analysis thresholds (cell 21). They depend on (n, p) only, so they are cached."""
    key = (n, p, n_iter, seed)
    if key not in _PA_CACHE:
        rng = default_rng(seed)
        rand = np.array([np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False))[::-1]
                         for _ in range(n_iter)])
        _PA_CACHE[key] = np.percentile(rand, 95, 0)
    return _PA_CACHE[key]


def pa_k(X):
    n, p = X.shape
    real = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
    thr = pa_thresholds(n, p)
    return int((real > thr).sum()), real, thr


# ----------------------------------------------------------------------------- factor models
def fa_fit(X, k, rotation=None):
    fa = FactorAnalyzer(n_factors=k, rotation=rotation, method="ml")
    fa.fit(X)
    return fa


def ml_discrepancy(R, L, psi):
    S = L @ L.T + np.diag(psi)
    p = R.shape[0]
    sgn, ld = np.linalg.slogdet(S)
    sgn2, ldR = np.linalg.slogdet(R)
    return float(ld - ldR + np.trace(R @ np.linalg.inv(S)) - p)


def ml_fast(R, k, lower=0.005, start=None):
    """Independent ML factor analysis (the algorithm of R's factanal with an analytic gradient).
    Returns unrotated loadings, uniquenesses and the discrepancy F. Used to check convergence and in simulation.
    start is an optional vector of starting uniquenesses; the default is factanal's."""
    from scipy.optimize import minimize
    p = R.shape[0]
    if start is None:
        start = (1 - 0.5 * k / p) / np.diag(np.linalg.inv(R))
    start = np.clip(np.asarray(start, dtype=float), lower, 1.0)
    def fn(psi):
        sc = 1 / np.sqrt(psi)
        Sstar = R * np.outer(sc, sc)
        e = np.linalg.eigvalsh(Sstar)[: p - k]
        return float(np.sum(e - np.log(e)) - (p - k))
    def gr(psi):
        sc = 1 / np.sqrt(psi)
        Sstar = R * np.outer(sc, sc)
        w, V = np.linalg.eigh(Sstar)
        Lk = V[:, ::-1][:, :k] * np.sqrt(np.maximum(w[::-1][:k] - 1, 0))
        load = np.sqrt(psi)[:, None] * Lk
        g = load @ load.T + np.diag(psi) - R
        return np.diag(g) / psi ** 2
    res = minimize(fn, start, jac=gr, method="L-BFGS-B", bounds=[(lower, 1.0)] * p,
                   options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
    psi = res.x
    sc = 1 / np.sqrt(psi)
    w, V = np.linalg.eigh(R * np.outer(sc, sc))
    L = np.sqrt(psi)[:, None] * (V[:, ::-1][:, :k] * np.sqrt(np.maximum(w[::-1][:k] - 1, 0)))
    return L, psi, float(res.fun), bool(res.success)


HEYWOOD_TOL = 0.005 + 1e-4   # a uniqueness at the optimiser's lower bound of 0.005, with numerical slack


def oblique_uniquenesses(L, Phi):
    """Uniquenesses implied by pattern loadings L and factor correlations Phi."""
    return 1.0 - np.einsum("ij,jk,ik->i", L, Phi, L)


# ----------------------------------------------------------------------------- representations (in fold)
def build_reps(Ztr, Zte, names, fast_f1=False):
    """Predictors built inside the training fold. Ztr, Zte hold the pool's raw (or date-adjusted) columns."""
    mu, sd = Ztr.mean(0), Ztr.std(0, ddof=0); sd = sd.copy(); sd[sd == 0] = 1
    A, B = (Ztr - mu) / sd, (Zte - mu) / sd
    mi_tr, mi_te = A.mean(1, keepdims=True), B.mean(1, keepdims=True)
    R = np.corrcoef(A, rowvar=False)
    Rinv = np.linalg.pinv(R)
    out, info = {}, {}
    def align(Ftr, Fte):
        Ftr, Fte = Ftr.copy(), Fte.copy()
        for c in range(Ftr.shape[1]):
            if np.corrcoef(Ftr[:, c], mi_tr.ravel())[0, 1] < 0:
                Ftr[:, c] *= -1; Fte[:, c] *= -1
        return Ftr, Fte
    cache = {}
    def kfac(k, form="pattern"):
        if (k, form) not in cache:
            if k == 1 and fast_f1:
                lam, psi, _, _ = ml_fast(R, 1); W = Rinv @ lam
            elif k == 1:
                fa = fa_fit(A, 1, None); W = Rinv @ fa.loadings_; psi = fa.get_uniquenesses()
            else:
                fa = fa_fit(A, k, "oblimin")
                # model uniquenesses of an oblique solution: 1 - diag(L Phi L'). factor_analyzer's
                # get_uniquenesses() uses row sums of squared pattern loadings, which is wrong when Phi != I.
                psi = oblique_uniquenesses(fa.loadings_, fa.phi_)
                W = Rinv @ fa.loadings_ if form == "pattern" else Rinv @ fa.loadings_ @ fa.phi_
            info[f"heywood_k{k}"] = int(np.min(psi) <= HEYWOOD_TOL)
            cache[(k, form)] = align(A @ W, B @ W)
        return cache[(k, form)]
    for nm in names:
        if nm == "mean":
            out[nm] = (mi_tr, mi_te)
        elif nm == "f1":
            out[nm] = kfac(1)
            info["corr_f1_mean"] = float(np.corrcoef(out[nm][0][:, 0], mi_tr.ravel())[0, 1])
        elif nm == "pc1":
            w, V = np.linalg.eigh(R); v = V[:, [-1]]
            out[nm] = align(A @ v, B @ v)
            info["corr_pc1_mean"] = float(np.corrcoef(out[nm][0][:, 0], mi_tr.ravel())[0, 1])
        elif nm in ("k2", "k3", "k4", "k5"):
            out[nm] = kfac(int(nm[1]))
        elif nm == "k3reg":
            out[nm] = kfac(3, "reg")
        elif nm == "kpa":
            k_hat = max(pa_k(A)[0], 1)
            info["kpa_k"] = k_hat
            out[nm] = kfac(k_hat)
        elif nm == "raw":
            out[nm] = (A, B)
        else:
            raise ValueError(nm)
    return out, info


# ----------------------------------------------------------------------------- learners
def _inner_splits(n, groups=None):
    if groups is None:
        return list(KFold(5).split(np.zeros(n)))
    return list(GroupKFold(5).split(np.zeros(n), groups=groups))


def ridge_nested(Xtr, ytr, Xte, splits):
    """Exact equivalent of GridSearchCV(Ridge(), alphas, cv=splits, neg MSE) with refit, in closed form."""
    def fit(X, y, a):
        xm, ym = X.mean(0), y.mean()
        Xc, yc = X - xm, y - ym
        w = np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T @ yc)
        return w, ym - xm @ w
    scores = []
    for a in RIDGE_ALPHAS:
        s = []
        for tr, te in splits:
            w, b = fit(Xtr[tr], ytr[tr], a)
            s.append(np.mean((ytr[te] - (Xtr[te] @ w + b)) ** 2))
        scores.append(-np.mean(s))
    best = RIDGE_ALPHAS[int(np.argmax(scores))]
    w, b = fit(Xtr, ytr, best)
    return Xte @ w + b, Xtr @ w + b, {"alpha": best}


def en_nested(Xtr, ytr, Xte, splits):
    """GridSearchCV(ElasticNet(max_iter=5000), EN_GRID) with refit, as explicit loops over the same estimator."""
    cands = list(ParameterGrid(EN_GRID))
    scores = []
    for prm in cands:
        s = []
        for tr, te in splits:
            m = ElasticNet(max_iter=5000, **prm).fit(Xtr[tr], ytr[tr])
            s.append(np.mean((ytr[te] - m.predict(Xtr[te])) ** 2))
        scores.append(-np.mean(s))
    best = cands[int(np.argmax(scores))]
    m = ElasticNet(max_iter=5000, **best).fit(Xtr, ytr)
    return m.predict(Xte), m.predict(Xtr), dict(best)


def tree_nested(kind, Xtr, ytr, Xte, splits, grid=None):
    est = RandomForestRegressor(random_state=0) if kind == "rf" else GradientBoostingRegressor(random_state=0)
    grid = grid or (RF_GRID if kind == "rf" else GBM_GRID)
    gs = GridSearchCV(est, grid, cv=splits, scoring="neg_mean_squared_error").fit(Xtr, ytr)
    b = gs.best_estimator_
    return b.predict(Xte), b.predict(Xtr), dict(gs.best_params_)


def fit_predict(learner, Xtr, ytr, Xte, splits, grid=None):
    if learner == "ridge":
        return ridge_nested(Xtr, ytr, Xte, splits)
    if learner == "elasticnet":
        return en_nested(Xtr, ytr, Xte, splits)
    return tree_nested(learner, Xtr, ytr, Xte, splits, grid)


# ----------------------------------------------------------------------------- leave-one-benchmark-out engine
def outer_splits(G, scheme, seed=0):
    n = len(G)
    if scheme == "random":
        return list(KFold(5, shuffle=True, random_state=seed).split(np.zeros(n))), None
    if scheme == "group_base":
        g = G["base"].values
        return list(GroupKFold(5).split(np.zeros(n), groups=g)), g
    if scheme == "lodo":
        g = G["developer"].values
        return list(LeaveOneGroupOut().split(np.zeros(n), groups=g)), g
    raise ValueError(scheme)


def run_lobo(G, targets, pool, reps, learners, scheme="random", seed=0, scale="raw",
             tree_grids=None, tag=None, verbose=False):
    """Returns (oof, fold_info). oof has one row per predicted score; y_std and y_pred are on the scale of the
    target standardised by the training fold. pool is 'eleven', 'nonecon8' or 'nonecon7'."""
    splits, grp = outer_splits(G, scheme, seed)
    days = G["days"].values
    rows, finfo = [], []
    for tgt in targets:
        if pool == "eleven":
            preds = [c for c in PRIMARY if c != tgt]
        elif pool == "nonecon8":
            preds = [c for c in NONECON8 if c != tgt]
        elif pool == "nonecon7":
            preds = [c for c in NONECON8 if c not in (tgt, "terminalbenchHard")]
        else:
            raise ValueError(pool)
        Z = G[preds].astype(float).values
        y = G[tgt].astype(float).values
        for f, (tr, te) in enumerate(splits):
            ymu, ysd = y[tr].mean(), (y[tr].std(ddof=0) or 1)
            ytr, yte = (y[tr] - ymu) / ysd, (y[te] - ymu) / ysd
            Ztr, Zte = Z[tr], Z[te]
            if scale == "dateadj":
                mu, sd = Ztr.mean(0), Ztr.std(0, ddof=0); sd = sd.copy(); sd[sd == 0] = 1
                A, B = (Ztr - mu) / sd, (Zte - mu) / sd
                Dtr = np.column_stack([np.ones(len(tr)), days[tr]]); Dte = np.column_stack([np.ones(len(te)), days[te]])
                beta, *_ = np.linalg.lstsq(Dtr, A, rcond=None)
                Ztr, Zte = A - Dtr @ beta, B - Dte @ beta
                by, *_ = np.linalg.lstsq(Dtr, ytr, rcond=None)
                ytr, yte = ytr - Dtr @ by, yte - Dte @ by
            R, info = build_reps(Ztr, Zte, reps)
            info.update(target=tgt, fold=f, n_train=len(tr), tag=tag)
            finfo.append(info)
            inner = _inner_splits(len(tr), None if grp is None else grp[tr])
            for rep in reps:
                Xtr, Xte = R[rep]
                for ln in learners:
                    g = None if tree_grids is None else tree_grids.get(ln)
                    yp, ytrp, best = fit_predict(ln, Xtr, ytr, Xte, inner, g)
                    rows.append((tgt, rep, ln, f, te, yte, yp, float(np.sum((ytr - ytrp) ** 2)), best, len(tr)))
        if verbose:
            print("  done", tgt, flush=True)
    recs = []
    for tgt, rep, ln, f, te, yte, yp, trsse, best, ntr in rows:
        recs.append(pd.DataFrame({"target": tgt, "representation": rep, "learner": ln, "fold": f, "row": te,
                                  "y_std": yte, "y_pred": yp, "train_sse_fold": trsse, "n_train": ntr,
                                  "best": str(best)}))
    oof = pd.concat(recs, ignore_index=True)
    for c in ("slug", "base", "developer"):
        oof[c] = G[c].values[oof["row"].values]
    return oof, pd.DataFrame(finfo)


# ----------------------------------------------------------------------------- contrasts and intervals
def sq_err_matrix(oof, rep, learner, targets, n):
    """(T, n) matrix of squared out-of-fold errors, rows ordered by grid row."""
    M = np.full((len(targets), n), np.nan)
    sub = oof[(oof.representation == rep) & (oof.learner == learner)]
    for i, t in enumerate(targets):
        s = sub[sub.target == t]
        M[i, s["row"].values] = (s["y_std"].values - s["y_pred"].values) ** 2
    assert not np.isnan(M).any(), (rep, learner)
    return M


_IDX_CACHE = {}
def _draws(size, B, seed):
    """B sequential draws of rng.integers(0, size, size) from a fresh default_rng(seed), cached by size."""
    key = (size, B, seed)
    if key not in _IDX_CACHE:
        rng = default_rng(seed)
        _IDX_CACHE[key] = np.array([rng.integers(0, size, size) for _ in range(B)])
    return _IDX_CACHE[key]


def boot_interval(D, groups=None, B=2000, seed=42):
    """Percentile interval for the mean of a (T, n) matrix of paired differences.
    groups None resamples rows (configurations); otherwise it resamples group labels and carries all rows of a group.
    Every interval uses a fresh default_rng(seed); the draws are cached because they depend on the size only."""
    col = D.mean(0); n = len(col)
    if groups is None:
        bs = col[_draws(n, B, seed)].mean(1)
    else:
        labs, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        Gn = len(labs)
        gsum = np.bincount(inv, weights=col, minlength=Gn); gcnt = np.bincount(inv, minlength=Gn).astype(float)
        idx = _draws(Gn, B, seed)
        bs = gsum[idx].sum(1) / gcnt[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(D.mean()), float(lo), float(hi)


def contrast_rows(oof, G, A, Bn, learner, target_sets, meta):
    """ΔMSE(A→B) = MSE(A) − MSE(B) per target and pooled over each target set, at three resampling units."""
    n = len(G)
    targets = sorted(set(oof.target))
    EA = sq_err_matrix(oof, A, learner, targets, n); EB = sq_err_matrix(oof, Bn, learner, targets, n)
    D = EA - EB
    base, dev = G["base"].values, G["developer"].values
    out = []
    def one(Dsub, tset, tname):
        d, lo_c, hi_c = boot_interval(Dsub)
        _, lo_b, hi_b = boot_interval(Dsub, base)
        _, lo_d, hi_d = boot_interval(Dsub, dev)
        out.append(dict(meta, learner=learner, contrast=f"{A}->{Bn}", target_set=tset, target=tname, n_rows=n,
                        n_base=len(set(base)), n_dev=len(set(dev)), dmse=d,
                        ci_lo_configuration=lo_c, ci_hi_configuration=hi_c, ci_lo_base_model=lo_b,
                        ci_hi_base_model=hi_b, ci_lo_developer=lo_d, ci_hi_developer=hi_d))
    for i, t in enumerate(targets):
        one(D[[i]], "single", t)
    for tset, members in target_sets.items():
        ix = [targets.index(t) for t in members if t in targets]
        if len(ix) == len(members):
            one(D[ix], tset, "pooled")
    return out


def metrics_table(oof):
    g = oof.assign(se=(oof.y_std - oof.y_pred) ** 2)
    def r2(d):
        return 1 - ((d.y_std - d.y_pred) ** 2).sum() / ((d.y_std - d.y_std.mean()) ** 2).sum()
    rows = []
    for (t, rep, ln), d in g.groupby(["target", "representation", "learner"]):
        ff = d.drop_duplicates("fold")
        rows.append(dict(target=t, representation=rep, learner=ln, test_mse=d.se.mean(), test_rmse=np.sqrt(d.se.mean()),
                         test_r2=r2(d), train_rmse=np.sqrt(ff.train_sse_fold.sum() / ff.n_train.sum())))
    return pd.DataFrame(rows)


def ml_multistart(R, k, lower=0.005, n_starts=100, seed=0, extra_starts=()):
    """Best of several ML fits: the default start, any extra starts and n_starts random starts.
    Returns (loadings, uniquenesses, F_best, number of starts within 1e-7 of F_best, number of starts)."""
    rng = default_rng(seed); p = R.shape[0]
    starts = [None] + [np.asarray(x, dtype=float) for x in extra_starts] + [rng.uniform(0.02, 0.98, p) for _ in range(n_starts)]
    fits = [ml_fast(R, k, lower, st) for st in starts]
    Fs = np.array([f[2] for f in fits]); best = int(np.argmin(Fs))
    return fits[best][0], fits[best][1], float(Fs[best]), int((Fs <= Fs[best] + 1e-7).sum()), len(starts)
