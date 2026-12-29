"""Unplanned follow-up U38. Would easier versions of hard benchmarks show whether there is a second ability?

The Discussion proposes to give hard benchmarks easier versions that need the same abilities. This script tests the proposal in the two
kinds of process whose number of abilities is known, that of U19 with fixed settings and that fitted to the leaderboard in U23. The two
abilities correlate at r, and r = 1 means one ability. The three hardest of the twelve benchmarks (largest skewness) receive an easier
version each. A version orders the models by the same expected score as its original, with fresh noise of the same size. Its scores are
those of one of the three easiest benchmarks (smallest skewness), because it is easy as well.
Statistic. One factor is removed from the fifteen benchmarks. D is the mean residual correlation between the versions and the hard
benchmarks, without the pairs of a version and its own original, minus the mean residual correlation between the versions and the three
easiest benchmarks. D is positive if the versions go with the hard benchmarks and negative if they go with the easy ones.
Each table is judged as an analyst would judge it. The limit of D is its 95th percentile in 200 one-ability simulations that keep the
scores and use the loadings of that table.
Output: u38_easier_versions.csv, one row per process, r and scale.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata, skew
None; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "u23"))
import v3core as vc, u19_two_abilities as u19, u26_residual_pairs as u26
from u5_transforms import transform
from v3paths import RESULTS as OUT; SEED, NT, NREF = 20261240, 1000, 200; HOW = dict(reported="identity", rank="rank"); NEW = np.arange(12, 15); OFF = ~np.eye(3, dtype=bool)
X = vc.grid(vc.load(), "G96")[list(vc.PRIMARY)].values.astype(float); SRT = np.sort(X, 0); RK = rankdata(skew(X, axis=0)) - 1; W = RK / 11; EASY, HARD = np.argsort(RK)[:3], np.argsort(RK)[-3:]; S15 = np.hstack([SRT, SRT[:, EASY]])


def gap(Z):
    """D for standardised tables (m, n, 15)."""
    E = u26.resid(np.einsum("mni,mnj->mij", Z, Z) / Z.shape[1])[0]; return E[:, NEW[:, None], HARD][:, OFF].mean(1) - E[:, NEW[:, None], EASY].mean((1, 2))


def z(Y):
    return (Y - Y.mean(-2, keepdims=True)) / Y.std(-2, keepdims=True)


def judge(L, seed):
    """L holds the simulated latent scores (n, 15). Returns D and its limit on both scales."""
    T = np.take_along_axis(S15, L.argsort(0).argsort(0), axis=0); lam = np.clip(vc.ml_fast(np.corrcoef(transform(T, "normal"), rowvar=False), 1)[0][:, 0], -.9975, .9975); lam *= np.sign(lam.sum()); rng = np.random.default_rng(seed); n, p = T.shape
    k = (rng.standard_normal((NREF, n, 1)) * lam + rng.standard_normal((NREF, n, p)) * np.sqrt(1 - lam ** 2)).argsort(1).argsort(1); out = []
    for h in HOW.values():
        Z = z(transform(T, h)); out += [gap(Z[None])[0], np.percentile(gap(np.take_along_axis(np.sort(Z, 0)[None], k, 1)), 95)]
    return out


def latents(kind, r, par, rng):
    n = len(X)
    if kind == "fixed":
        t = rng.standard_normal((NT, n)); u, v = (np.sqrt(r) * t + np.sqrt(1 - r) * rng.standard_normal((NT, n)) for _ in range(2)); A, B, w, s = norm.cdf(u19.AA + u), norm.cdf(u19.AB + v), W, np.full(12, par)
    else:
        import fitmix as fm
        A, B = fm.abilities(*(rng.standard_normal((NT, n)) for _ in range(3)), r, par); w, s = 1 / (1 + np.exp(-par[4:16])), np.exp(par[16:28])
    w, s = np.append(w, w[HARD]), np.append(s, s[HARD]); tau = np.clip(A[..., None] * (1 - w) + B[..., None] * w, 1e-7, 1 - 1e-7); return np.log(tau / (1 - tau)) + s * rng.standard_normal((NT, n, 15))


def main():
    print("easiest", [vc.PRIMARY[i] for i in EASY], "hardest", [vc.PRIMARY[i] for i in HARD], flush=True); sig = pd.read_csv(f"{OUT}/u19_two_abilities.csv").groupby("r").noise_sd.first().to_dict(); F = pd.read_csv(f"{OUT}/u23_fitted_parameters.csv"); rows = []
    jobs = [("fixed", r, sig[r]) for r in (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)] + [("fitted", q.r, np.array([q[f"theta{i}"] for i in range(28)])) for _, q in F.sort_values("r", ascending=False).iterrows()]
    for j, (kind, r, par) in enumerate(jobs):
        L = latents(kind, r, par, np.random.default_rng([SEED, j])); D = np.array(Parallel(n_jobs=2, batch_size=25)(delayed(judge)(l, [SEED, j, i]) for i, l in enumerate(L)))
        for i, s in enumerate(HOW):
            d, lim = D[:, 2 * i], D[:, 2 * i + 1]; rows.append(dict(process=kind, r=r, scale=s, d_p05=np.percentile(d, 5), d_p50=np.median(d), d_p95=np.percentile(d, 95), limit_p50=np.median(lim), share_with_hard=(d > 0).mean(), share_above_limit=(d > lim).mean(), n_tables=NT, status="unplanned"))
        print(kind, r, {s: (round(q["d_p50"], 3), round(q["share_with_hard"], 3), round(q["share_above_limit"], 3)) for s, q in zip(HOW, rows[-2:])}, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u38_easier_versions.csv", index=False); print(D.drop(columns=["status", "n_tables"]).round(3).to_string(index=False))
