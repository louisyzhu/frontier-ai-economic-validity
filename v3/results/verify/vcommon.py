# vcommon.py
# Shared helpers for the independent verification. Written by the verifier from the
# written definitions only (no author script or author table was read).
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import re, warnings, itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize
import factor_analyzer.factor_analyzer as fam, sklearn.utils as sku
_orig = sku.check_array
def _shim(*a, **k):
    if "force_all_finite" in k: k["ensure_all_finite"] = k.pop("force_all_finite")
    return _orig(*a, **k)
fam.check_array = _shim
from factor_analyzer import FactorAnalyzer

OUT = "<verify>"
DATA = "<repository>/data/processed/aa_analysis_models.csv"
COLS = ["gpqa", "hle", "omniscience", "tau2", "ifbench", "lcr", "scicode", "critpt",
        "terminalbenchHard", "gdpval_elo", "terminalbenchV21", "tauBanking"]
ECON = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]
OTHER = [c for c in COLS if c not in ECON]

# ---- definition 2: base model key
_PAREN = re.compile(r"\s*\((?:Non-reasoning|Reasoning|high|medium|low|minimal|Preview|preview)[^)]*\)")
_TRAIL = re.compile(r"\s+(?:high|medium|low|minimal)\s*$", re.IGNORECASE)

def base_key(name, trail=_TRAIL):
    s = _PAREN.sub("", name)
    s = trail.sub("", s)
    return s.strip()

# ---- definitions 1 and 3: the two grids
def load_raw():
    df = pd.read_csv(DATA)
    assert len(df) == 421, len(df)
    df["base"] = df["name"].map(base_key)
    return df

def add_days(g, t0):
    g = g.copy()
    g["days"] = (pd.to_datetime(g["releaseDate"]) - t0).dt.days
    return g

def build_grids(sort_kind=None):
    df = load_raw()
    t0 = pd.to_datetime(df["releaseDate"]).min()          # earliest release in the 421-row file
    g96 = df.dropna(subset=COLS).reset_index(drop=True)   # file order
    s = df.assign(_ii=df["intelligenceIndex"].fillna(-np.inf))
    if sort_kind is None:
        s = s.sort_values("_ii", ascending=False)
    else:
        s = s.sort_values("_ii", ascending=False, kind=sort_kind)
    g89 = s.groupby("base", as_index=False).first()
    g89 = g89.dropna(subset=COLS).reset_index(drop=True)
    return df, add_days(g96, t0), add_days(g89, t0), t0

# ---- definition 4
def zscore(X):
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)

def date_adjust(Z, days):
    A = np.column_stack([np.ones(len(days)), np.asarray(days, dtype=float)])
    beta, *_ = np.linalg.lstsq(A, Z, rcond=None)
    return Z - A @ beta

def corr(X):
    return np.corrcoef(np.asarray(X, dtype=float), rowvar=False)

def matrices(g):
    """Returns (Z raw standardised, Z date-adjusted) for a grid."""
    Z = zscore(g[COLS].to_numpy(dtype=float))
    return Z, date_adjust(Z, g["days"].to_numpy(dtype=float))

# ---- definition 5
def pa_thresholds(n, p, n_iter=1000, seed=42, q=95):
    rng = np.random.default_rng(seed)
    E = np.empty((n_iter, p))
    for i in range(n_iter):
        X = rng.standard_normal((n, p))
        E[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    return np.percentile(E, q, axis=0)

def eig_desc(R):
    return np.sort(np.linalg.eigvalsh(R))[::-1]

# ---- definition 6
def fa_ml(X, k, rotation=None):
    fa = FactorAnalyzer(n_factors=k, rotation=rotation, method="ml")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fa.fit(np.asarray(X, dtype=float))
    return fa, [str(m.message) for m in w]

def lib_replay(R, k):
    """Replays the optimiser call that FactorAnalyzer(method='ml') makes, to expose the
    bounded uniquenesses it ends at (the library does not store them)."""
    start = (np.diag(R) - fam.smc(R).T).squeeze()
    res = minimize(FactorAnalyzer._fit_ml_objective, start, method="L-BFGS-B",
                   bounds=[(0.005, 1)] * R.shape[0], options={"maxiter": 1000}, args=(R, k))
    return res

def discrepancy(R, L, psi):
    p = R.shape[0]
    S = L @ L.T + np.diag(psi)
    return float(np.linalg.slogdet(S)[1] - np.linalg.slogdet(R)[1] + np.trace(R @ np.linalg.inv(S)) - p)

def fit_stats(F, n, p, k):
    chi2 = (n - 1) * F
    dof = ((p - k) ** 2 - (p + k)) / 2
    q = p * k + p - k * (k - 1) / 2
    return chi2, dof, q, chi2 + q * np.log(n)

def own_ml(R, k, lower=0.005, upper=1.0, n_random=12, seed=0):
    """Verifier's own ML factor fit: concentrated discrepancy in the uniquenesses with its
    analytic gradient, L-BFGS-B under the same bounds, several starting points, best kept."""
    p = R.shape[0]
    d = np.diag(R)
    def fg(psi):
        sc = 1.0 / np.sqrt(psi)
        vals, vecs = np.linalg.eigh(R * np.outer(sc, sc))
        vals = vals[::-1]; vecs = vecs[:, ::-1]
        e = vals[k:]
        f = float(np.sum(e - np.log(e) - 1.0))
        Lam = np.sqrt(psi)[:, None] * vecs[:, :k] * np.sqrt(np.maximum(vals[:k] - 1.0, 0.0))[None, :]
        g = (np.sum(Lam ** 2, axis=1) + psi - d) / psi ** 2
        return f, g
    rng = np.random.default_rng(seed)
    starts = [1.0 / np.diag(np.linalg.inv(R)), np.full(p, 0.5), np.full(p, 0.2), np.full(p, 0.8)]
    starts += [rng.uniform(0.05, 0.95, p) for _ in range(n_random)]
    best = None
    for s in starts:
        s = np.clip(s, lower, upper)
        r = minimize(fg, s, jac=True, method="L-BFGS-B", bounds=[(lower, upper)] * p,
                     options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-15, "gtol": 1e-10})
        if best is None or r.fun < best.fun - 1e-12:
            best = r
    psi = best.x
    sc = 1.0 / np.sqrt(psi)
    vals, vecs = np.linalg.eigh(R * np.outer(sc, sc))
    vals = vals[::-1]; vecs = vecs[:, ::-1]
    Lam = np.sqrt(psi)[:, None] * vecs[:, :k] * np.sqrt(np.maximum(vals[:k] - 1.0, 0.0))[None, :]
    return psi, Lam, float(best.fun)

# ---- definition 10
def block_stat(R, lam, econ_idx, size=4):
    lam = np.asarray(lam, dtype=float).ravel()
    E = R - np.outer(lam, lam)
    p = R.shape[0]
    def T(S):
        S = list(S)
        sub = E[np.ix_(S, S)]
        m = len(S)
        return float((sub.sum() - np.trace(sub)) / (m * (m - 1)))
    blocks = list(itertools.combinations(range(p), size))
    Ts = np.array([T(b) for b in blocks])
    Te = T(sorted(econ_idx))
    rank = int(1 + np.sum(Ts > Te))
    share = float(np.mean(Ts >= Te))
    return Te, rank, share, Ts, blocks
