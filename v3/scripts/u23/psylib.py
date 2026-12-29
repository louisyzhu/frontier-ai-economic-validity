"""Independent implementation for the psychometric review.
Written from the definitions printed in the paper (Sections 4.2 to 4.4, Appendices F, R, S, T),
before any script of the authors was opened."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from itertools import combinations
from scipy import stats, optimize

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from v3paths import DATA as RAW
COLS = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2", "terminalbenchHard",
        "omniscience", "hle", "critpt", "gpqa", "scicode", "lcr", "ifbench"]
SHORT = ["GDPval", "TB-v2.1", "tau3-Bank", "tau2", "TB-Hard", "AA-Omni", "HLE", "CritPt",
         "GPQA", "SciCode", "AA-LCR", "IFBench"]
ECON = [0, 1, 2, 3]
NOT_FRACTION = [0, 5]           # GDPval (Elo) and AA-Omniscience (penalised score)
P = 12
BLOCKS4 = list(combinations(range(P), 4))
B4 = np.array(BLOCKS4)


def load96():
    d = pd.read_csv(RAW)
    c = d.dropna(subset=COLS).copy().reset_index(drop=True)
    return c, c[COLS].to_numpy(float)


def ranks(X):
    return np.column_stack([stats.rankdata(X[:, j]) for j in range(X.shape[1])])


def normal_scores(X):
    return stats.norm.ppf((ranks(X) - 0.5) / X.shape[0])


def logits(X, not_fraction=NOT_FRACTION, lo=0.005, hi=0.995):
    Y = X.astype(float).copy()
    for j in range(X.shape[1]):
        if j in not_fraction:
            continue
        p = np.clip(X[:, j], lo, hi)
        Y[:, j] = np.log(p / (1 - p))
    return Y


def zs(X):
    return (X - X.mean(0)) / X.std(0)


SCALES = {"reported": lambda X: X, "logits": logits, "ranks": ranks, "normal": normal_scores}


def corr(X):
    Z = zs(X)
    return Z.T @ Z / Z.shape[0]


def pca(X):
    """eigenvalues (descending), eigenvectors in columns, component scores of standardised data"""
    Z = zs(X)
    R = Z.T @ Z / Z.shape[0]
    w, V = np.linalg.eigh(R)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    return w, V, Z @ V


def poly_share(a, b, degree=2):
    """R2 of a least-squares polynomial of b on a"""
    a = (a - a.mean()) / a.std()
    M = np.vander(a, degree + 1)
    beta, *_ = np.linalg.lstsq(M, b, rcond=None)
    r = b - M @ beta
    return 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean()))


# ---------------------------------------------------------------- maximum-likelihood factor analysis
def _ml_obj(psi, R, k):
    s = 1 / np.sqrt(psi)
    w, V = np.linalg.eigh(R * s[:, None] * s[None, :])
    w, V = w[::-1], V[:, ::-1]
    e = np.maximum(w[k:], 1e-300)
    f = np.sum(e - np.log(e) - 1)
    L = V[:, :k] * np.sqrt(np.maximum(w[:k] - 1, 0))
    L = L / s[:, None]
    g = np.diag(L @ L.T) + psi - np.diag(R)
    return f, g / psi ** 2


def ml_fa(R, k, lower=0.005, nstart=1, rng=None):
    """Lowest discrepancy over nstart starting points. Returns F, unrotated loadings, uniquenesses."""
    p = R.shape[0]
    base = (1 - 0.5 * k / p) / np.diag(np.linalg.inv(R))
    base = np.clip(base, lower, 1)
    best = None
    for s in range(nstart):
        x0 = base if s == 0 else rng.uniform(lower, 1, p)
        r = optimize.minimize(_ml_obj, x0, args=(R, k), jac=True, method="L-BFGS-B",
                              bounds=[(lower, 1)] * p,
                              options=dict(maxiter=2000, ftol=1e-13, gtol=1e-9))
        if best is None or r.fun < best.fun - 1e-12:
            best = r
    psi = best.x
    s = 1 / np.sqrt(psi)
    w, V = np.linalg.eigh(R * s[:, None] * s[None, :])
    w, V = w[::-1], V[:, ::-1]
    L = V[:, :k] * np.sqrt(np.maximum(w[:k] - 1, 0)) / s[:, None]
    sg = np.sign(L.sum(0)); sg[sg == 0] = 1
    return best.fun, L * sg, psi


def fit_stats(F, n, p, k):
    chi2 = (n - 1) * F
    df = ((p - k) ** 2 - (p + k)) / 2
    q = p * k + p - k * (k - 1) / 2
    return dict(chi2=chi2, df=df, pval=stats.chi2.sf(chi2, df), bic=chi2 + q * np.log(n),
                aic=chi2 + 2 * q, rmsea=np.sqrt(max(chi2 - df, 0) / (df * (n - 1))))


def bic_count(R, n, kmax=5, nstart=1, rng=None, full=False):
    out = []
    for k in range(1, kmax + 1):
        F, L, psi = ml_fa(R, k, nstart=nstart, rng=rng)
        out.append(dict(k=k, F=F, minpsi=psi.min(), **fit_stats(F, n, R.shape[0], k)))
    t = pd.DataFrame(out)
    kb = int(t.loc[t.bic.idxmin(), "k"])
    return (kb, t) if full else kb


# ---------------------------------------------------------------- direct quartimin (oblimin, gamma = 0)
def quartimin(A, normalize=False, nstart=30, rng=None, eps=1e-8, maxit=3000):
    rng = rng or np.random.default_rng(0)
    p, k = A.shape
    N = np.ones((k, k)) - np.eye(k)
    h = np.sqrt((A ** 2).sum(1)) if normalize else np.ones(p)
    A0 = A / h[:, None]

    def vg(L):
        L2 = L ** 2
        return np.sum(L2 * (L2 @ N)) / 4, L * (L2 @ N)
    best = None
    for s in range(nstart):
        if s == 0:
            T = np.eye(k)
        else:
            T, _ = np.linalg.qr(rng.normal(size=(k, k)))
        al = 1.0
        Ti = np.linalg.inv(T)
        L = A0 @ Ti.T
        f, Gq = vg(L)
        G = -(L.T @ Gq @ Ti).T
        for it in range(maxit):
            Gp = G - T * np.sum(T * G, axis=0)
            sn = np.sqrt(np.sum(Gp ** 2))
            if sn < eps:
                break
            al *= 2
            for _ in range(30):
                X = T - al * Gp
                Tt = X / np.sqrt(np.sum(X ** 2, axis=0))
                Ti = np.linalg.inv(Tt)
                L = A0 @ Ti.T
                ft, Gq = vg(L)
                if ft < f - 0.5 * sn ** 2 * al:
                    break
                al /= 2
            T, f = Tt, ft
            G = -(L.T @ Gq @ Ti).T
        if best is None or f < best[0] - 1e-10:
            best = (f, L * h[:, None], T.T @ T)
    f, L, Phi = best
    sg = np.sign(L.sum(0)); sg[sg == 0] = 1
    return L * sg, Phi * np.outer(sg, sg), f


# ---------------------------------------------------------------- block statistic
def one_factor_resid(X):
    R = corr(X)
    F, L, psi = ml_fa(R, 1)
    E = R - L @ L.T
    np.fill_diagonal(E, 0.0)
    return E, F, L[:, 0], R


def block_T(E, blocks=B4):
    m = blocks.shape[1]
    tot = np.zeros(blocks.shape[0])
    for a, b in combinations(range(m), 2):
        tot += E[blocks[:, a], blocks[:, b]]
    return tot / (m * (m - 1) / 2)


def econ_rank(E, block=(0, 1, 2, 3), blocks=B4):
    T = block_T(E, blocks)
    i = int(np.where((blocks == np.array(block)).all(1))[0][0])
    return T[i], int(np.sum(T > T[i] + 1e-15) + 1), T


# ---------------------------------------------------------------- one-dimension and economic-factor references
def draw_copula(lam, n, rng, rho=0.0, econ=ECON, extra=None):
    """Gaussian copula with one factor, and optionally a factor specific to `econ` with share rho.
    extra: optional (p x m) loadings of further independent factors (uniqueness is reduced accordingly)."""
    p = len(lam)
    th = rng.normal(size=n)
    g = rng.normal(size=n)
    Y = np.empty((n, p))
    common = np.outer(th, lam)
    if rho > 0:
        for j in econ:
            common[:, j] = lam[j] * (np.sqrt(1 - rho) * th + np.sqrt(rho) * g)
    u = 1 - lam ** 2
    if extra is not None:
        common = common + rng.normal(size=(n, extra.shape[1])) @ extra.T
        u = u - (extra ** 2).sum(1)
    Y = common + rng.normal(size=(n, p)) * np.sqrt(np.maximum(u, 0))
    return Y


def impose_margins(Y, X):
    """give column j of Y the observed values of column j of X, in the order of Y"""
    S = np.sort(X, axis=0)
    r = np.argsort(np.argsort(Y, axis=0), axis=0)
    return np.take_along_axis(S, r, axis=0)


def skewness(X):
    return stats.skew(X, axis=0)


def perm_p(v, s, B, rng, batch=50000):
    """two-sided permutation p-value of |r| between v and s, permuting s over the variables"""
    v0 = (v - v.mean()) / np.sqrt(np.sum((v - v.mean()) ** 2))
    s0 = (s - s.mean()) / np.sqrt(np.sum((s - s.mean()) ** 2))
    r = abs(v0 @ s0)
    hit = 0; done = 0
    while done < B:
        b = min(batch, B - done)
        idx = np.argsort(rng.random((b, len(s))), axis=1)
        hit += int(np.sum(np.abs(s0[idx] @ v0) >= r - 1e-12))
        done += b
    return r, (hit + 1) / (B + 1), hit


# ---------------------------------------------------------------- one function for every statistic of a score table
IU = np.triu_indices(P, 1)


def table_stats(X, sk=None, scales=("reported", "normal"), bic=True, block=True, not_fraction=NOT_FRACTION,
                cont=None):
    """All statistics for a 96 x 12 table. `sk` is the skewness of the reported scores (computed if None).
    `cont`: optional continuous latent responses; if given, 'normal_noties' is their normal score."""
    sk = skewness(X) if sk is None else sk
    out = {}
    for s in scales:
        if s == "normal_noties":
            Y = normal_scores(cont)
        elif s == "logits":
            Y = logits(X, not_fraction)
        else:
            Y = SCALES[s](X)
        w, V, S = pca(Y)
        out[s + ".e1"] = w[0] / P
        out[s + ".e2"] = w[1]
        out[s + ".par"] = poly_share(S[:, 0], S[:, 1])
        out[s + ".r"] = abs(np.corrcoef(V[:, 1], sk)[0, 1])
        # share of ALL variance beyond the first axis that a parabola in the first explains
        a2 = S[:, 0] ** 2
        a2 = a2 - a2.mean()
        a1 = S[:, 0]
        a2 = a2 - a1 * (a1 @ a2) / (a1 @ a1)
        a2 = a2 / np.sqrt(a2 @ a2)
        rest = S[:, 1:]
        out[s + ".beyond"] = np.sum((a2 @ rest) ** 2) / np.sum(rest ** 2)
        if block:
            E, F, L, R = one_factor_resid(Y)
            T, rk, allT = econ_rank(E)
            out[s + ".T"] = T; out[s + ".rank"] = rk; out[s + ".Tmax"] = allT.max()
            out[s + ".mar"] = np.mean(np.abs(E[IU])); out[s + ".chi1"] = (X.shape[0] - 1) * F
        if bic:
            out[s + ".bic"] = bic_count(corr(Y), X.shape[0], 5)
    return out


def summarise(df, cols=None):
    q = df.quantile([.05, .5, .95]).T
    q.columns = ["p05", "median", "p95"]
    return q if cols is None else q.loc[cols]


# ---------------------------------------------------------------- exhaustive quartimin for two factors
def quartimin2(A, normalize=False, ngrid=360):
    """All local minima of the direct quartimin criterion for k = 2, by a grid over the two axis angles
    followed by a local polish. Returns a list of (f, L, phi) sorted by f."""
    p = A.shape[0]
    h = np.sqrt((A ** 2).sum(1)) if normalize else np.ones(p)
    A0 = A / h[:, None]

    def L_of(al, be):
        T = np.array([[np.cos(al), np.cos(be)], [np.sin(al), np.sin(be)]])
        return A0 @ np.linalg.inv(T).T, T

    def f_of(x):
        al, be = x
        d = np.sin(be - al)
        if abs(d) < 1e-3:
            return 1e6
        L, _ = L_of(al, be)
        return float(np.sum(L[:, 0] ** 2 * L[:, 1] ** 2))
    ang = np.arange(ngrid) * np.pi / ngrid
    ca, sa = np.cos(ang), np.sin(ang)
    # L = A0 inv(T)' with T = [t1 t2]; closed form
    a1, a2 = A0[:, 0], A0[:, 1]
    G = np.full((ngrid, ngrid), np.inf)
    for i in range(ngrid):
        det = ca[i] * sa - ca * sa[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = (a1[:, None] * sa[None, :] - a2[:, None] * ca[None, :]) / det[None, :]
            l2 = (-a1[:, None] * sa[i] + a2[:, None] * ca[i]) / det[None, :]
            g = np.sum(l1 ** 2 * l2 ** 2, axis=0)
        g[np.abs(det) < 0.02] = np.inf
        G[i] = g
    mins = []
    for i in range(ngrid):
        for j in range(ngrid):
            if not np.isfinite(G[i, j]):
                continue
            nb = [G[(i + di) % ngrid, (j + dj) % ngrid] for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
            if G[i, j] <= min(nb):
                r = optimize.minimize(f_of, [ang[i], ang[j]], method="Nelder-Mead",
                                      options=dict(xatol=1e-9, fatol=1e-14, maxiter=4000))
                L, T = L_of(*r.x)
                L = L * h[:, None]
                Phi = T.T @ T
                sg = np.sign(L.sum(0)); sg[sg == 0] = 1
                L = L * sg; phi = float(Phi[0, 1] * sg[0] * sg[1])
                key = tuple(sorted([round(float((L[:, 0] ** 2).sum()), 3), round(float((L[:, 1] ** 2).sum()), 3)]))
                if all(abs(r.fun - m[0]) > 1e-7 or key != m[3] for m in mins):
                    mins.append((float(r.fun), L, phi, key))
    mins.sort(key=lambda m: m[0])
    return [(m[0], m[1], m[2]) for m in mins]
