"""Two abilities, straight-line scoring: do the paper's three signatures appear?
Needs numpy, pandas, scipy and the raw data file. Prints one block per process."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys, numpy as np, pandas as pd
from scipy.stats import norm, rankdata, skew
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from v3paths import DATA as RAW
COLS = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2", "terminalbenchHard", "omniscience", "hle", "critpt",
        "gpqa", "scicode", "lcr", "ifbench"]
X = pd.read_csv(RAW).dropna(subset=COLS)[COLS].to_numpy(float)                   # 96 x 12
n, p = X.shape
W = rankdata(skew(X, axis=0)) - 1; W = W / 11                                    # weight on advanced tasks: 0, 1/11, ..., 1

ns = lambda Y: norm.ppf((np.apply_along_axis(rankdata, 0, Y) - 0.5) / len(Y))    # normal scores, ties at their mean rank
z = lambda Y: (Y - Y.mean(-2, keepdims=True)) / Y.std(-2, keepdims=True)

def axes(Y, sk):
    """parabola share of the second axis, |r| of the second axis with skewness, second and first eigenvalue; Y is (..., n, p)"""
    Z = z(Y); w, V = np.linalg.eigh(np.swapaxes(Z, -1, -2) @ Z / n)
    a, b = (Z @ V[..., -1:])[..., 0], (Z @ V[..., -2:-1])[..., 0]
    q = a**2 - (a**2).mean(-1, keepdims=True); q = q - a * ((a * q).sum(-1) / (a * a).sum(-1))[..., None]
    share = (q * b).sum(-1)**2 / ((q * q).sum(-1) * (b * b).sum(-1))
    v = V[..., -2] - V[..., -2].mean(-1, keepdims=True); s = sk - sk.mean()
    return share, np.abs(v @ s) / np.sqrt((v * v).sum(-1) * (s @ s)), w[..., -2], w[..., -1] / p

def one_factor(R, it=400):
    """maximum-likelihood loadings of one factor (fixed point psi = 1 - lambda^2)"""
    psi = np.clip((1 - 0.5 / p) / np.diag(np.linalg.inv(R)), .005, 1)
    for _ in range(it):
        s = 1 / np.sqrt(psi); w, V = np.linalg.eigh(R * np.outer(s, s))
        lam = np.sqrt(psi) * V[:, -1] * np.sqrt(max(w[-1] - 1, 0)); new = np.clip(1 - lam**2, .005, 1)
        if np.abs(new - psi).max() < 1e-9: break
        psi = new
    return lam * np.sign(lam.sum())

def abilities(kind, rng, r, m=n):
    """share of basic tasks (A) and of advanced tasks (B) that each model solves"""
    if kind == "sequence":                        # rankings on A and B correlate at r (normal scores); r = 1 is one ability
        t = rng.normal(size=m); g = lambda: np.sqrt(r) * t + np.sqrt(1 - r) * rng.normal(size=m)
        return norm.cdf(1.0 + g()), norm.cdf(-1.5 + g())
    if kind == "two groups":                      # weaker half differs in A, stronger half in B, independent inside a group
        s = rng.random(m) < .5
        return (norm.cdf(np.where(s, 1.6, .1) + np.where(s, .35, 1.) * rng.normal(size=m)),
                norm.cdf(np.where(s, -.7, -2.2) + np.where(s, 1., .35) * rng.normal(size=m)))
    f = rng.choice(3, size=m, p=(.33, .37, .30))  # three families: neither ability, A only, both; independent inside a family
    return (norm.cdf(np.array([-.4, 1.2, 1.6])[f] + .35 * rng.normal(size=m)),
            norm.cdf(np.array([-2.2, -1.9, -.3])[f] + .35 * rng.normal(size=m)))

def table(kind, rng, r, noise=.5, observed_margins=False):
    A, B = abilities(kind, rng, r)
    tau = np.clip(np.outer(A, 1 - W) + np.outer(B, W), 1e-6, 1 - 1e-6)           # straight line in both abilities
    Y = 1 / (1 + np.exp(-(np.log(tau / (1 - tau)) + noise * rng.normal(size=(n, p)))))
    if observed_margins:                          # the paper's own device: observed scores in the order of the simulated ranking
        Y = np.take_along_axis(np.sort(X, axis=0), Y.argsort(0).argsort(0), axis=0)
    return Y

PERM = np.argsort(np.random.default_rng(7).random((4000, p)), axis=1)
def verdict(Y, rng, B=200):
    """the three signatures and the decision rule of Appendix U, with the table's own one-dimension reference"""
    sk = skew(Y, axis=0); N = ns(Y); a, b = axes(Y, sk), axes(N, sk)
    v2 = np.linalg.eigh(np.corrcoef(Y.T))[1][:, -2]; c = lambda s: np.abs((s - s.mean(-1, keepdims=True)) @ (v2 - v2.mean()))
    perm_p = (1 + (c(sk[PERM]) >= c(sk[None])[0] - 1e-12).sum()) / 4001
    lam = one_factor(np.corrcoef(N.T)); L = rng.normal(size=(B, n, 1)) * lam + rng.normal(size=(B, n, p)) * np.sqrt(1 - lam**2)
    k = L.argsort(1).argsort(1); ref = axes(np.take_along_axis(np.sort(Y, 0)[None], k, 1), sk); refN = axes(np.take_along_axis(np.sort(N, 0)[None], k, 1), sk)
    lo, md, hi = np.percentile(ref[1], [5, 50, 95])
    rule = perm_p <= .05 and b[1] < a[1] and a[1] >= lo and (a[1] <= hi or md > .9)
    return [*a[:3], *b[:3], a[3], rule, a[0] <= np.percentile(ref[0], 95), a[2] > np.percentile(ref[2], 95), b[2] > np.percentile(refN[2], 95)]

def own_variance(kind, r, m=400_000, bins=400):
    """share of the variance of each ability that no curve in the other explains; Pearson and Spearman correlation"""
    A, B = abilities(kind, np.random.default_rng(1), r, m)
    def u(x, y):
        g = np.argsort(np.argsort(x)) * bins // m; mu = np.bincount(g, y) / np.bincount(g); return 1 - np.var(mu[g]) / np.var(y)
    return u(A, B), u(B, A), np.corrcoef(A, B)[0, 1], np.corrcoef(rankdata(A), rankdata(B))[0, 1]

if __name__ == "__main__":
    NT = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    d = verdict(X, np.random.default_rng(0), 5000); print("data      ", np.round(np.array(d, float), 3))
    for kind, r, om in [("sequence", 1., False), ("sequence", .95, False), ("sequence", .9, False), ("sequence", .8, False), ("two groups", 0, False),
                        ("three families", 0, False), ("sequence", 1., True), ("sequence", .95, True), ("sequence", .9, True), ("sequence", .8, True)]:
        rng = np.random.default_rng([2026, int(100 * r), om, len(kind)]); D = np.array([verdict(table(kind, rng, r, observed_margins=om), rng) for _ in range(NT)], float)
        q = lambda j: "%.2f [%.2f, %.2f]" % tuple(np.percentile(D[:, j], [50, 5, 95])); o = own_variance(kind, r)
        print("%s r=%.2f observed margins %s | own variance of B %.0f%%, A %.0f%%, Pearson %.2f, Spearman %.2f\n   parabola %s -> %s | |r| %s -> %s | second eigenvalue %s -> %s | first %.2f\n   rule holds in full %.1f%% | parabola not above its reference %.1f%% | second eigenvalue above its reference: reported %.1f%%, normal %.1f%%"
              % (kind, r, om, 100 * o[0], 100 * o[1], o[2], o[3], q(0), q(3), q(1), q(4), q(2), q(5), np.median(D[:, 6]), *(100 * D[:, 7:].mean(0))), flush=True)
