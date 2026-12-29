"""Unplanned follow-up U39. H1 and H2(ii) when the first factor is the direction of the largest common variance.

The study takes the first factor as the first column of the unrotated maximum likelihood solution with three factors. This column depends on
the lower bound for uniquenesses, because CritPt sits at this bound on the reported scale. The columns of a solution can be turned without a
change of its fit, and one position of the axes does not depend on such details, namely the one whose first axis carries as much common
variance as possible. The share of this direction is the largest eigenvalue of L'L divided by the trace of L'L, with L the loadings.
The script gives this share for unadjusted and date-adjusted scores and the fall between them, for the 96 configurations and for the 85
models (one row per model), on four scales, for two to five factors and for three bounds, each at the best of 60 starting points. Intervals of the fall rest on 2,000 draws with
three factors, which resample configurations and developers or, for the 85 rows, models.
Output: u39_largest_common_variance.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from joblib import Parallel, delayed
import v3core as vc, u16_base_models as u16
from u12_parabola_scales import rescale
from v3paths import RESULTS as OUT; P = list(vc.PRIMARY); SC = ("reported", "logit", "rank", "normal"); B, SEED = 2000, 20261241; BOUNDS = (0.02, 0.005, 1e-6)


def largest(Z, k=3, lower=0.005):
    L = vc.ml_fast(np.corrcoef(Z, rowvar=False), k, lower=lower)[0]; e = np.linalg.eigvalsh(L.T @ L); return 100 * e[-1] / e.sum()


def best(Z, k, lower):
    """The share at the lowest discrepancy among many starting points."""
    L = vc.ml_multistart(np.corrcoef(Z, rowvar=False), k, lower=lower, n_starts=60)[0]; e = np.linalg.eigvalsh(L.T @ L); return 100 * e[-1] / e.sum()


def both(X, days, how, idx, k=3, lower=0.005, share=largest):
    Z = vc.zmat(rescale(X[idx], how, P)); return share(Z, k, lower), share(vc.date_adjust(Z, days[idx]), k, lower)


def main():
    G = u16.rows_of(vc.load())[1]; rows = []
    for g, lab in (("G96", "96 configurations"), ("Gc", "85 models")):
        d = G[g]; X, days, dev, n = d[P].values.astype(float), d["days"].values.astype(float), d["developer"].values.astype(str), len(d); labs, inv = np.unique(dev, return_inverse=True); mem = [np.flatnonzero(inv == q) for q in range(len(labs))]; full = np.arange(n)
        for how in SC:
            for k in (2, 3, 4, 5):
                S = np.array(Parallel(n_jobs=2)(delayed(both)(X, days, how, full, k, b, best) for b in BOUNDS)); r, a = S[1]; rec = dict(rows=lab, n_rows=n, scale=how, n_factors=k, share_unadjusted=r, share_adjusted=a, fall=r - a, fall_min_over_bounds=(S[:, 0] - S[:, 1]).min(), fall_max_over_bounds=(S[:, 0] - S[:, 1]).max(), share_min_over_bounds=S[:, 0].min(), share_max_over_bounds=S[:, 0].max())
                if k == 3:
                    for unit in ("row", "developer"):
                        rng = default_rng([SEED, n, SC.index(how), unit == "row"]); D = [rng.integers(0, n, n) if unit == "row" else np.concatenate([mem[q] for q in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
                        v = np.array(Parallel(n_jobs=2, batch_size=50)(delayed(both)(X, days, how, ix) for ix in D)); f = v[:, 0] - v[:, 1]; rec |= {f"fall_lo_{unit}": np.percentile(f, 2.5), f"fall_hi_{unit}": np.percentile(f, 97.5), f"draws_at_15_{unit}": (f >= 15).mean()}
                rows.append(rec | dict(B=B, status="unplanned"))
            print(lab, how, {k: round(v, 2) for k, v in rows[-3].items() if isinstance(v, float)}, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u39_largest_common_variance.csv", index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(D.drop(columns=["status", "B"]).round(2).to_string(index=False))
