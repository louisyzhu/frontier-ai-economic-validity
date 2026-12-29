"""Unplanned follow-up U6, second part (not in the frozen plan): the block statistic when the simulated scores carry
the observed distributions.

u6_block_calibration.py calibrates the block statistic for multivariate-normal scores. This script repeats that
calibration for scores with the observed marginal distribution of every benchmark, on the same grid of the
economic-specific share rho and with the same number of replicates. The populations are those of u7_marginal_sim.py:
a latent normal vector with the one-factor structure of the normal scores of the 96 configurations (no date
adjustment) and an economic-specific factor carrying a share rho of the economic benchmarks' common variance. Each
replicate gives every benchmark its observed 96 scores in the rank order of its latent column and computes the block
statistic for the economic four twice, on the simulated reported scale and on the normal scores of the same sample.

Output: u6b_block_sim.csv.gz (every replicate), u6b_block_summary.csv.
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
from u6_block_calibration import sigma, RHOS, REPS, N, P

from v3paths import RESULTS as OUT


def one(seed, S, sorted_raw):
    L = default_rng(seed).multivariate_normal(np.zeros(P), S, size=N)
    X = np.take_along_axis(sorted_raw, L.argsort(0).argsort(0), axis=0)
    out = []
    for how in ("identity", "normal"):
        T, t, rank, share, gap = v7_v11.block_stats(np.corrcoef(vc.zmat(transform(X, how)), rowvar=False), "factor", 4)
        out += [t, share]
    return out


def simulate():
    t0 = time.time(); df = vc.load(); G = vc.grid(df, "G96"); raw = G[vc.PRIMARY].values.astype(float)
    lam = vc.ml_fast(np.corrcoef(vc.zmat(transform(raw, "normal")), rowvar=False), 1)[0][:, 0]; lam = lam * np.sign(lam.sum())
    sorted_raw = np.sort(raw, axis=0); sims = []
    for ci, rho in enumerate(RHOS):
        S = sigma(lam, rho); assert np.all(np.linalg.eigvalsh(S) > 0)
        res = Parallel(n_jobs=2, batch_size=50)(delayed(one)(9_000_000 + 10_000 * ci + r, S, sorted_raw) for r in range(REPS))
        d = pd.DataFrame(res, columns=["T_reported", "share_reported", "T_normal", "share_normal"]); d.insert(0, "replicate", range(REPS)); d.insert(0, "rho", rho)
        sims.append(d); print(f"[{time.time()-t0:5.0f}s] rho={rho}", flush=True)
    pd.concat(sims, ignore_index=True).to_csv(f"{OUT}/u6b_block_sim.csv.gz", index=False)


def summarise():
    A = pd.read_csv(f"{OUT}/u6b_block_sim.csv.gz"); O = pd.read_csv(f"{OUT}/u6_block_observed.csv")
    obs = {"reported": O[(O["transform"] == "identity") & (O["scale"] == "raw")].iloc[0], "normal": O[(O["transform"] == "normal") & (O["scale"] == "raw")].iloc[0]}
    rows = []
    for rho, g in A.groupby("rho"):
        for sc in ("reported", "normal"):
            T, sh, o = g[f"T_{sc}"], g[f"share_{sc}"], obs[sc]
            rows.append(dict(marginals="observed", statistic_scale=sc, rho=rho, n=len(g), T_mean=float(T.mean()), T_p025=float(T.quantile(0.025)), T_p05=float(T.quantile(0.05)), T_p50=float(T.quantile(0.5)),
                             T_p95=float(T.quantile(0.95)), T_p975=float(T.quantile(0.975)), share_p50=float(sh.quantile(0.5)), rate_share_le_005=float((sh <= 0.05).mean()),
                             T_observed=float(o.T_observed), share_observed=float(o.share_observed),
                             p_share_le_observed=float((sh <= o.share_observed + 1e-12).mean()), p_share_ge_observed=float((sh >= o.share_observed - 1e-12).mean()),
                             p_T_ge_observed=float((T >= o.T_observed).mean()), p_T_le_observed=float((T <= o.T_observed).mean())))
    S = pd.DataFrame(rows); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u6b_block_summary.csv", index=False)
    return S


if __name__ == "__main__":
    if os.environ.get("U6B_SUMMARY_ONLY") != "1":
        simulate()
    S = summarise(); pd.set_option("display.width", 250)
    print(S.drop(columns=["status"]).round(4).to_string(index=False))
