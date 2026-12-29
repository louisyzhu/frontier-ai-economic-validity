"""Unplanned follow-up U6 (not in the frozen plan): calibration of the block statistic on two scales of measurement
and on a finer grid of the economic-specific share.

The simulation of V8 calibrates the block statistic for scores on the reported scale, with rho in {0.05, 0.10, ...}.
U5 found that the statistic ranks the economic block differently once every benchmark is replaced by the normal
scores of its ranks. This script calibrates the statistic for that scale as well, and refines the grid of rho, so that
the observed value on each scale can be set against what a one-factor population and populations with an
economic-specific factor produce.

For each reference (reported scale or normal scores, raw or date-adjusted, 96 configurations) the one-factor
maximum-likelihood loadings define the populations M0 and M1(rho) exactly as in job_v8_sim.py. Each replicate draws
96 independent multivariate-normal rows, passes them through the same pipeline as the data (standardisation, or
normal scores of ranks and then standardisation), fits one factor and computes the block statistic for the economic
four. Output: u6_block_sim.csv.gz (every replicate), u6_block_summary.csv, u6_block_observed.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
from numpy.random import default_rng
from joblib import Parallel, delayed
import v3core as vc, v7_v11
from u5_transforms import transform

from v3paths import RESULTS as OUT
N, P = 96, 12
REPS = int(os.environ.get("U6_REPS", 2000))
RHOS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20]
ECON_IX = [vc.PRIMARY.index(c) for c in vc.ECON4]
REFS = [("identity", "raw"), ("identity", "dateadj"), ("normal", "raw"), ("normal", "dateadj")]


def sigma(lam, rho):
    a, g = lam.copy(), np.zeros(P)
    a[ECON_IX] = lam[ECON_IX] * np.sqrt(1 - rho); g[ECON_IX] = lam[ECON_IX] * np.sqrt(rho)
    return np.outer(a, a) + np.outer(g, g) + np.diag(1 - lam ** 2)


def one(seed, S, how):
    X = default_rng(seed).multivariate_normal(np.zeros(P), S, size=N)
    R = np.corrcoef(vc.zmat(transform(X, how)), rowvar=False)
    T, t, rank, share, gap = v7_v11.block_stats(R, "factor", 4)
    return t, share


def simulate():
    t0 = time.time(); df = vc.load(); G = vc.grid(df, "G96"); raw = G[vc.PRIMARY].values.astype(float); days = G["days"].values
    obs, sims = [], []
    for ri, (how, scale) in enumerate(REFS):
        Z = vc.zmat(transform(raw, how)); X = vc.date_adjust(Z, days) if scale == "dateadj" else Z
        R = np.corrcoef(X, rowvar=False); lam = vc.ml_fast(R, 1)[0][:, 0]; lam = lam * np.sign(lam.sum())
        T, t, rank, share, gap = v7_v11.block_stats(R, "factor", 4)
        obs.append(dict(transform=how, scale=scale, T_observed=t, rank_observed=rank, share_observed=share, loading_min=float(lam.min()), loading_max=float(lam.max())))
        for ci, rho in enumerate(RHOS):
            S = sigma(lam, rho); assert np.all(np.linalg.eigvalsh(S) > 0)
            res = Parallel(n_jobs=2, batch_size=50)(delayed(one)(7_000_000 + 100_000 * ri + 10_000 * ci + r, S, how) for r in range(REPS))
            d = pd.DataFrame(res, columns=["T", "share"]); d.insert(0, "replicate", range(REPS)); d.insert(0, "rho", rho); d.insert(0, "scale", scale); d.insert(0, "transform", how)
            sims.append(d)
        print(f"[{time.time()-t0:5.0f}s] {how} {scale}", flush=True)
    pd.concat(sims, ignore_index=True).to_csv(f"{OUT}/u6_block_sim.csv.gz", index=False)
    pd.DataFrame(obs).to_csv(f"{OUT}/u6_block_observed.csv", index=False)


def summarise():
    """Summary of the saved replicates. Separate from simulate() so that it can be rerun without the simulation."""
    A = pd.read_csv(f"{OUT}/u6_block_sim.csv.gz"); O = pd.read_csv(f"{OUT}/u6_block_observed.csv")
    rows = []
    for (how, scale, rho), g in A.groupby(["transform", "scale", "rho"]):
        o = O[(O["transform"] == how) & (O["scale"] == scale)].iloc[0]
        rows.append(dict(transform=how, scale=scale, rho=rho, n=len(g), T_mean=float(g["T"].mean()), T_p025=float(g["T"].quantile(0.025)), T_p05=float(g["T"].quantile(0.05)),
                         T_p50=float(g["T"].quantile(0.5)), T_p95=float(g["T"].quantile(0.95)), T_p975=float(g["T"].quantile(0.975)),
                         share_p50=float(g["share"].quantile(0.5)),
                         rate_share_le_005=float((g["share"] <= 0.05).mean()),
                         p_share_le_observed=float((g["share"] <= o.share_observed + 1e-12).mean()),
                         p_share_ge_observed=float((g["share"] >= o.share_observed - 1e-12).mean()),
                         p_T_ge_observed=float((g["T"] >= o.T_observed).mean()), p_T_le_observed=float((g["T"] <= o.T_observed).mean())))
    S = pd.DataFrame(rows); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u6_block_summary.csv", index=False)
    return O, S


if __name__ == "__main__":
    if os.environ.get("U6_SUMMARY_ONLY") != "1":
        simulate()
    O, S = summarise(); pd.set_option("display.width", 250)
    print(O.round(4).to_string(index=False)); print(S.round(4).to_string(index=False))
