"""Unplanned follow-up U32. Can two closely related benchmarks pass both checks although there is only one ability?

The last review of the draft pointed out that the checks were tested on tables in which the benchmarks have nothing in common except
the abilities. This script adds one related pair to the one-ability simulations of the 96 configurations. The noise terms of
IFBench and tau2-Bench, the pair with the largest residual correlation on ranks, correlate at c. A pilot run finds the values of c at
which the median residual correlation of the pair on ranks, after one factor is removed, equals the observed one (0.11), 0.20 and 0.30.
The last setting has c = 1, so that the two benchmarks differ only in their loadings. Every table is judged as in U27, with limits from
200 one-ability simulations of its own.
Output: u32_related_pairs.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
import u8_replication as u8, u25_rule_statistics as u25, u26_residual_pairs as u26, u27_checks_known_processes as u27
from u5_transforms import transform
from v3paths import RESULTS as OUT; NT, NPILOT, SEED = 1000, 1000, 20261234; TARGETS = (0.20, 0.30)


def tables(rng, lam, srt, a, b, c, m):
    n, p = srt.shape; E = rng.standard_normal((m, n, p)); E[:, :, b] = c * E[:, :, a] + np.sqrt(1 - c ** 2) * E[:, :, b]; Y = rng.standard_normal((m, n, 1)) * lam + E * np.sqrt(1 - lam ** 2)
    return np.take_along_axis(srt[None], Y.argsort(1).argsort(1), axis=1)


def pair_residual(T, a, b, how):
    R = np.stack([np.corrcoef(transform(t, how), rowvar=False) for t in T]); return u26.resid(R)[0][:, a, b]


def main():
    name, X, cols = next(d for d in u8.datasets() if d[0].startswith("AA-96")); X = u25.orient(np.asarray(X, float)); srt = np.sort(X, 0); lam = u25.loadings(X); a, b = list(cols).index("ifbench"), list(cols).index("tau2")
    obs = pair_residual(X[None], a, b, "rank")[0]; grid = np.linspace(0, 1, 11); pilot = [np.median(pair_residual(tables(np.random.default_rng([SEED, i]), lam, srt, a, b, c, NPILOT), a, b, "rank")) for i, c in enumerate(grid)]; print("observed", round(obs, 3), "pilot", np.round(pilot, 3), flush=True)
    rows = []; r, q = u25.SCALES.index("reported"), u25.SCALES.index("rank"); e, s, m = (u25.NAMES.index(x) for x in ("eig2", "same_weights", "misfit"))
    for k, c in enumerate([0.0] + [float(np.interp(t, pilot, grid)) for t in (obs, *TARGETS)] + [1.0]):
        T = tables(np.random.default_rng([SEED, 100 + k]), lam, srt, a, b, c, NT)
        with ThreadPoolExecutor(2) as ex:
            A = list(ex.map(lambda t: u27.analyse(t[1], SEED * 100000 + 1000 * k + t[0]), enumerate(T)))
        O, L = np.array([x for x, _ in A]), np.array([x for _, x in A]); up = lambda j: (O[:, r, j] > L[:, r, j]) & (O[:, q, j] > L[:, q, j]); same = O[:, q, s] >= .85
        rows.append(dict(correlation_of_noise=c, residual_rank_p50=np.median(pair_residual(T, a, b, "rank")), residual_reported_p50=np.median(pair_residual(T, a, b, "identity")), congruence_p50=np.median(O[:, q, s]), check_1=same.mean(), check_2=up(e).mean(), both=(same & up(e)).mean(), misfit_both=up(m).mean(), n_tables=NT, status="unplanned")); print(rows[-1], flush=True)
    return pd.DataFrame(rows).assign(observed_residual_rank=obs)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u32_related_pairs.csv", index=False); pd.set_option("display.width", 220); print(D.drop(columns="status").round(3).to_string(index=False))
