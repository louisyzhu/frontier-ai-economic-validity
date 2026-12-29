"""Unplanned follow-up U26. What is left on each scale once one factor has been removed?

One factor is rejected on every scale. This script lists the residual correlation of every pair of benchmarks after a
least-squares model with one factor, on the reported scale, on ranks and on normal scores, for the three tables from current
leaderboards. A pair stands out if its absolute residual exceeds the 95th percentile of the largest absolute residual of any
pair in one-dimension simulations (2,000 tables that keep the scores, loadings as in U18).
It also gives the misfit without single benchmarks, to show whether one benchmark carries it.
Output: u26_pairs.csv, u26_limits.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import u8_replication as u8, u25_rule_statistics as u25
from v3paths import RESULTS as OUT; M, SEED = 2000, 20261229; TABLES = ("AA-96 (main grid)", "AA-409", "Epoch benchmark table")


def one(R, it=2000):
    """Least-squares loadings of one factor for a stack of correlation matrices (m, p, p)."""
    p = R.shape[-1]; O = R * (1 - np.eye(p)); l = np.sqrt(np.clip(O.sum(-1) / (p - 1), .01, None))
    for _ in range(it):
        l0 = l.copy()
        for j in range(p):
            q = (l ** 2).sum(-1) - l[:, j] ** 2; l[:, j] = np.clip((O[:, j] * l).sum(-1) / q, -.9975, .9975)
        if np.abs(l - l0).max() < 1e-10:
            break
    return l


def resid(R):
    l = one(R); E = R - l[:, :, None] * l[:, None, :]; E[:, range(R.shape[-1]), range(R.shape[-1])] = 0; return E, l


def main():
    rows, lim = [], []
    for t, (name, X, cols) in enumerate(d for d in u8.datasets() if d[0] in TABLES):
        X = u25.orient(np.asarray(X, float)); n, p = X.shape; Z = u25.on_scales(X); R = np.einsum("sni,snj->sij", Z, Z) / n; E, _ = resid(R); lam = u25.loadings(X); iu = np.triu_indices(p, 1)
        rng = np.random.default_rng(SEED + t); L = rng.standard_normal((M, n, 1)) * lam + rng.standard_normal((M, n, p)) * np.sqrt(1 - lam ** 2); k = L.argsort(1).argsort(1); srt = np.sort(Z, 1)
        for i, s in enumerate(u25.SCALES):
            Y = np.take_along_axis(srt[i][None], k, 1); e = np.abs(resid(np.einsum("mni,mnj->mij", Y, Y) / n)[0][:, iu[0], iu[1]]); top = np.percentile(e.max(1), 95); each = np.percentile(e, 95, axis=0)
            lim.append(dict(dataset=name, scale=s, limit_largest_residual=top, n_pairs=len(iu[0]), n_above=int((np.abs(E[i][iu]) > top).sum()), n_above_own_limit=int((np.abs(E[i][iu]) > each).sum()), expected_above_own_limit=.05 * len(iu[0]), misfit=np.abs(E[i][iu]).mean(), status="unplanned"))
            rows += [dict(dataset=name, scale=s, a=cols[a], b=cols[b], correlation=R[i, a, b], residual=E[i, a, b], own_limit=each[q], above_largest_limit=bool(abs(E[i, a, b]) > top), status="unplanned") for q, (a, b) in enumerate(zip(*iu))]
    return pd.DataFrame(rows), pd.DataFrame(lim)


if __name__ == "__main__":
    P, L = main(); P.to_csv(f"{OUT}/u26_pairs.csv", index=False); L.to_csv(f"{OUT}/u26_limits.csv", index=False); pd.set_option("display.width", 220)
    print(L.round(3).to_string(index=False))
    for (d, s), g in P.groupby(["dataset", "scale"], sort=False):
        g = g.reindex(g.residual.abs().sort_values(ascending=False).index).head(9); print("\n", d, s); print(g[["a", "b", "correlation", "residual", "own_limit", "above_largest_limit"]].round(3).to_string(index=False))
