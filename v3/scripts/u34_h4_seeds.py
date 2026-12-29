"""Unplanned follow-up U34. Does the verdict on H4 depend on how the 85 models are divided into folds?

The main test uses one random division into five folds. This script repeats it for 20 divisions on each of the four scales (ridge
regression, unadjusted scores, one-factor score against the average, five economic benchmarks). For each division it gives the pooled
gain, its interval over models and over developers, the number of benchmarks that gain individually, and whether the rule of H4 is met.
Output: u34_h4_seeds.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
import v3core as vc, u16_base_models as u16
from u12_parabola_scales import rescale
from v3paths import RESULTS as OUT; P = list(vc.PRIMARY); T5 = list(vc.ECON5); SC = ("reported", "logit", "rank", "normal"); SEEDS = range(20)


def one(d, h, seed):
    H = d.copy(); H[P] = rescale(d[P].values.astype(float), h, P); oof, _ = vc.run_lobo(H, T5, "eleven", ["mean", "f1"], ["ridge"], seed=seed); D = u16.contrasts(oof, H, [("mean", "f1")], "ridge", T5)["mean", "f1"]; M = np.column_stack([D.mean(1), D]); r = dict(scale=h, seed=seed, gain=M[:, 0].mean(), status="unplanned")
    for unit, lab in (("model", np.arange(len(d)).astype(str)), ("developer", d["developer"].values.astype(str))):
        (lo, hi), _ = u16.intervals(M, lab, 20261236); k = int((lo[1:] > 0).sum()); r |= {f"lo_{unit}": lo[0], f"hi_{unit}": hi[0], f"members_{unit}": k, f"met_{unit}": bool(lo[0] > 0 and k >= 3)}
    return r


def main():
    _, G = u16.rows_of(vc.load()); return pd.DataFrame(Parallel(n_jobs=2)(delayed(one)(G["Gc"], h, s) for h in SC for s in SEEDS))


if __name__ == "__main__":
    D = main(); D.to_csv(f"{OUT}/u34_h4_seeds.csv", index=False); pd.set_option("display.width", 200)
    print(D.groupby("scale", sort=False).agg(gain_min=("gain", "min"), gain_mean=("gain", "mean"), gain_max=("gain", "max"), pooled_above_zero=("lo_model", lambda x: (x > 0).sum()), members_min=("members_model", "min"), members_max=("members_model", "max"), met_model=("met_model", "sum"), met_developer=("met_developer", "sum")).round(4).to_string())
