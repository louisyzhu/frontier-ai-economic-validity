"""Unplanned follow-up U35. What could produce the misfit of one factor that the leaderboard shows on ranks?

The leaderboard has a misfit of 0.027 on ranks, and the BIC keeps two factors there. This script asks how often both occur in
simulated tables of three kinds, each with 96 rows and the observed scores.
  one ability alone                 the one-ability simulations of U25 and the process with one ability fitted in U23
  two abilities                     the processes fitted in U23 with correlations between 0.95 and 0.7
  one ability and related pairs     the largest 1, 3, 14 or all 66 residual correlations of the leaderboard on ranks (U26) are added to
                                    one ability. A matrix that is not positive definite is mended by raising its negative eigenvalues.
Output: u35_sources_of_misfit.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
None; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23"))
import u8_replication as u8, u25_rule_statistics as u25, u26_residual_pairs as u26
from u14_battery_and_rules import bic
from v3paths import RESULTS as OUT; NT, SEED = 1000, 20261237; J = u25.NAMES.index("misfit")


def judge(T):
    """Misfit on ranks and the number of factors that the BIC keeps on ranks, for one table."""
    Z = u25.on_scales(T, ("rank",)); (o,), _ = u25.table_stats(Z); return o[0, J], bic(np.corrcoef(Z[0], rowvar=False), *T.shape)


def main():
    name, X, cols = next(d for d in u8.datasets() if d[0].startswith("AA-96")); X = u25.orient(np.asarray(X, float)); srt = np.sort(X, 0); n, p = X.shape; lam = u25.loadings(X); mis, k0 = judge(X); print("data", mis, k0, flush=True)
    to = lambda Y: [np.take_along_axis(srt, y.argsort(0).argsort(0), axis=0) for y in Y]; S = {}
    rng = np.random.default_rng([SEED, 1]); S["one ability", "simple", np.nan] = to(rng.standard_normal((NT, n, 1)) * lam + rng.standard_normal((NT, n, p)) * np.sqrt(1 - lam ** 2))
    import fitmix as fm
    F = pd.read_csv(f"{OUT}/u23_fitted_parameters.csv")
    for _, q in F.sort_values("r", ascending=False).iterrows():
        S["one ability" if q.r == 1 else "two abilities", "fitted", q.r] = [np.take_along_axis(fm.SX, y.argsort(0).argsort(0), axis=0) for y in fm.draw_fit(np.array([q[f"theta{i}"] for i in range(28)]), q.r, NT, np.random.default_rng([SEED, 2, int(round(100 * q.r))]))]
    R = np.corrcoef(u25.on_scales(X, ("rank",))[0], rowvar=False); E, l = u26.resid(R[None]); E, l = E[0], l[0]; iu = np.triu_indices(p, 1); order = np.argsort(-np.abs(E[iu]))
    for m in (1, 3, 14, 66):
        A = np.outer(l, l); np.fill_diagonal(A, 1)
        for i in order[:m]:
            a, b = iu[0][i], iu[1][i]; A[a, b] += E[a, b]; A[b, a] = A[a, b]
        w, V = np.linalg.eigh(A); C = V * np.sqrt(np.clip(w, 1e-4, None)); C /= np.sqrt((C ** 2).sum(1))[:, None]; print("related pairs", m, "smallest eigenvalue", round(w[0], 4), flush=True)
        S["one ability and related pairs", str(m), np.nan] = to(np.random.default_rng([SEED, 3, m]).standard_normal((NT, n, p)) @ C.T)
    rows = []
    for (kind, detail, r), T in S.items():
        D = np.array(Parallel(n_jobs=2, batch_size=50)(delayed(judge)(t) for t in T)); rows.append(dict(process=kind, detail=detail, r=r, misfit_p50=np.median(D[:, 0]), misfit_p05=np.percentile(D[:, 0], 5), misfit_p95=np.percentile(D[:, 0], 95), share_misfit_as_large=(D[:, 0] >= mis).mean(), share_bic_two=(D[:, 1] >= 2).mean(), share_both=((D[:, 0] >= mis) & (D[:, 1] >= 2)).mean(), n_tables=len(D), observed_misfit=mis, observed_bic=k0, status="unplanned")); print(rows[-1], flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u35_sources_of_misfit.csv", index=False); pd.set_option("display.width", 220); print(D.drop(columns=["status", "n_tables"]).round(3).to_string(index=False))
