"""Unplanned follow-up U7 (not in the frozen plan): one latent dimension with the observed score distributions.

The simulation of V8 draws multivariate-normal scores. The benchmarks' reported scores are not normal: some sit near
their ceiling and some near their floor. U5 found that the residual correlations left by one factor on the reported
scale track the similarity of two benchmarks' skewness, and that the block statistic and the predictive contrasts
change when each benchmark is replaced by the normal scores of its ranks. This script asks how much of what the tests
show on the reported scale a single latent dimension reproduces once the simulated scores carry the observed
distributions.

Populations. A latent multivariate-normal vector has the one-factor structure fitted to the normal scores of the 96
configurations (maximum likelihood, no date adjustment), with an economic-specific factor carrying a share rho of the
four economic benchmarks' common variance (rho = 0 is one latent factor alone), as in job_v8_sim.py. Each replicate
draws 96 latent rows and gives every benchmark its observed 96 scores in the rank order of its latent column. The
simulated scores therefore have exactly the observed marginal distribution of every benchmark, and their dependence
is that of the latent normal draw (a Gaussian copula).

Statistics. Every replicate passes through the same functions as the data and as V8 (light_stats and heavy_stats of
job_v8_sim.py) on the simulated reported scale, plus four descriptive quantities: the Spearman correlation between
the 66 residual correlations and the 66 absolute differences in skewness, the block statistic of the block that tops
the ranking in the data, whether that block tops the ranking in the replicate, and the mean absolute residual.
Output: u7_sim_replicates.csv.gz, u7_observed.csv, u7_summary.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy import stats
from joblib import Parallel, delayed
import v3core as vc, v7_v11
from u5_transforms import transform
from job_v8_sim import light_stats, heavy_stats, sigma, N, P

from v3paths import RESULTS as OUT
R_LIGHT = int(os.environ.get("U7_R_LIGHT", 1000)); R_HEAVY = int(os.environ.get("U7_R_HEAVY", 300))
CONDS = [(0, 0.0), (1, 0.05), (2, 0.10), (3, 0.20)]
IU = np.triu_indices(P, 1)


def extras(X, dskew, top_obs):
    E = v7_v11.resid_matrix(np.corrcoef(X, rowvar=False), "factor"); T = v7_v11.block_stats_from_E(E, 4)[0]
    return dict(skew_corr=float(stats.spearmanr(E[IU], dskew).statistic), top_is_observed_top=int(np.argmax(T) == top_obs),
                T_observed_top=float(T[top_obs]), T_max=float(T.max()), mean_abs_resid=float(np.abs(E[IU]).mean()))


def setup():
    df = vc.load(); G = vc.grid(df, "G96"); raw = G[vc.PRIMARY].values.astype(float)
    Rn = np.corrcoef(vc.zmat(transform(raw, "normal")), rowvar=False)
    lam = vc.ml_fast(Rn, 1)[0][:, 0]; lam = lam * np.sign(lam.sum())
    skew = stats.skew(raw, axis=0); dskew = np.abs(skew[:, None] - skew[None, :])[IU]
    Z = vc.zmat(raw); E = v7_v11.resid_matrix(np.corrcoef(Z, rowvar=False), "factor")
    top_obs = int(np.argmax(v7_v11.block_stats_from_E(E, 4)[0]))
    return raw, Z, lam, np.sort(raw, axis=0), dskew, top_obs


def one(c, r, S, thr, heavy, sorted_raw, dskew, top_obs):
    L = default_rng(8_000_000 + 10_000 * c + r).multivariate_normal(np.zeros(P), S, size=N)
    X = np.take_along_axis(sorted_raw, L.argsort(0).argsort(0), axis=0)        # observed scores in the latent rank order
    X = (X - X.mean(0)) / X.std(0, ddof=0)
    out = dict(condition=c, replicate=r, **light_stats(X, r, thr), **extras(X, dskew, top_obs))
    if heavy:
        try:
            out.update(heavy_stats(X))
        except Exception as e:
            out["error"] = (out.get("error", "") + f" heavy:{type(e).__name__}").strip()
    return out


def simulate():
    t0 = time.time(); raw, Z, lam, sorted_raw, dskew, top_obs = setup(); thr = vc.pa_thresholds(N, P)
    obs = dict(**light_stats(Z, 0, thr), **extras(Z, dskew, top_obs), **heavy_stats(Z))
    obs["top_block"] = ",".join(vc.PRIMARY[j] for j in v7_v11.BLOCKS[4][top_obs])
    pd.DataFrame([obs]).to_csv(f"{OUT}/u7_observed.csv", index=False)
    print(f"[{time.time()-t0:5.0f}s] observed row written; latent loadings {lam.min():.3f} to {lam.max():.3f}", flush=True)
    allrows = []
    for c, rho in CONDS:
        S = sigma("M1", lam, rho, None); assert np.all(np.linalg.eigvalsh(S) > 0) and np.allclose(np.diag(S), 1)
        res = Parallel(n_jobs=2, batch_size=10)(delayed(one)(c, r, S, thr, r < R_HEAVY, sorted_raw, dskew, top_obs) for r in range(R_LIGHT))
        d = pd.DataFrame(res); d.insert(1, "rho", rho); allrows.append(d)
        pd.concat(allrows).to_csv(f"{OUT}/u7_sim_replicates.csv.gz", index=False)
        print(f"[{time.time()-t0:5.0f}s] condition {c} (rho={rho}) done", flush=True)


def summarise():
    A = pd.read_csv(f"{OUT}/u7_sim_replicates.csv.gz"); O = pd.read_csv(f"{OUT}/u7_observed.csv").iloc[0]
    rows = []
    def add(c, rho, quantity, value, n, observed=np.nan):
        rows.append(dict(condition=c, rho=rho, quantity=quantity, value=float(value), n=int(n), observed=observed))
    for (c, rho), g in A.groupby(["condition", "rho"]):
        add(c, rho, "replicates_with_error", (g["error"].fillna("") != "").mean(), len(g))
        for name, col in (("pa", "k_pa"), ("bic", "k_bic"), ("map", "k_map"), ("cv", "k_cv")):
            add(c, rho, f"rate_{name}_ge2", (g[col] >= 2).mean(), len(g), float(O[col]))
            add(c, rho, f"rate_{name}_ge_observed", (g[col] >= O[col]).mean(), len(g), float(O[col]))
            add(c, rho, f"mean_k_{name}", g[col].mean(), len(g), float(O[col]))
        add(c, rho, "rate_block_share_le_005", (g.rank_share <= 0.05).mean(), len(g), float(O.rank_share))
        add(c, rho, "p_block_share_ge_observed", (g.rank_share >= O.rank_share - 1e-12).mean(), len(g), float(O.rank_share))
        add(c, rho, "p_T_econ_le_observed", (g.T_econ <= O.T_econ).mean(), len(g), float(O.T_econ))
        for q in (0.05, 0.5, 0.95):
            add(c, rho, f"T_econ_p{int(q*100):02d}", g.T_econ.quantile(q), len(g), float(O.T_econ))
            add(c, rho, f"skew_corr_p{int(q*100):02d}", g.skew_corr.quantile(q), len(g), float(O.skew_corr))
            add(c, rho, f"T_observed_top_p{int(q*100):02d}", g.T_observed_top.quantile(q), len(g), float(O.T_observed_top))
            add(c, rho, f"mean_abs_resid_p{int(q*100):02d}", g.mean_abs_resid.quantile(q), len(g), float(O.mean_abs_resid))
        add(c, rho, "p_skew_corr_le_observed", (g.skew_corr <= O.skew_corr).mean(), len(g), float(O.skew_corr))
        add(c, rho, "rate_skew_corr_negative", (g.skew_corr < 0).mean(), len(g), float(O.skew_corr))
        add(c, rho, "rate_top_is_observed_top", g.top_is_observed_top.mean(), len(g), 1.0)
        add(c, rho, "p_T_observed_top_ge_observed", (g.T_observed_top >= O.T_observed_top).mean(), len(g), float(O.T_observed_top))
        add(c, rho, "p_mean_abs_resid_ge_observed", (g.mean_abs_resid >= O.mean_abs_resid).mean(), len(g), float(O.mean_abs_resid))
        add(c, rho, "rate_d7_loading_rule_at_k3", g.d7.mean(), g.d7.notna().sum(), float(O.d7))
        h = g.dropna(subset=["dmse_c2"])
        for lab, name in (("c2", "mean_to_f1"), ("c4", "f1_to_k3"), ("c5", "mean_to_k3")):
            s = h[f"dmse_{lab}"]; o = float(O[f"dmse_{lab}"])
            add(c, rho, f"dmse_{name}_mean", s.mean(), len(s), o)
            for q in (0.05, 0.5, 0.95):
                add(c, rho, f"dmse_{name}_p{int(q*100):02d}", s.quantile(q), len(s), o)
            add(c, rho, f"p_dmse_{name}_ge_observed", (s >= o).mean(), len(s), o)
            add(c, rho, f"rate_pooled_{name}_above_zero", h[f"pooled_{lab}"].mean(), len(s), float(O[f"pooled_{lab}"]))
            add(c, rho, f"rate_rule_{name}", h[f"dec_{lab}"].mean(), len(s), float(O[f"dec_{lab}"]))
    S = pd.DataFrame(rows); S["status"] = "unplanned"; S.to_csv(f"{OUT}/u7_summary.csv", index=False)
    return O, S


if __name__ == "__main__":
    if os.environ.get("U7_SUMMARY_ONLY") != "1":
        simulate()
    O, S = summarise(); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(O.to_string())
    print(S.pivot_table(index="quantity", columns="rho", values="value").round(4).to_string())
