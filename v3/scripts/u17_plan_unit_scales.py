"""Unplanned follow-up U17. The test of H4 on the plan's unit, one row per base model, once the two faults that U16 found
are repaired, on all four scales, with and without date adjustment and with both linear learners.

U16 showed that the repaired rows change one verdict on scale. On the archived rows the pooled interval of H4 includes
zero on normal scores, and on the repaired rows it lies above zero with three of five members. This script therefore
gives the repaired rows the full set of cells that the main table holds, estimates the falls between scales with the same
rows drawn for both, and applies the rule of H4 (pooled interval above zero and a majority of the five members) in each.
Rows: Gc, 85 base models (repaired), and G86, the strict rows of the frozen plan, in which GPT-5.5 still counts twice.
Output: u17_plan_unit.csv (contrasts), u17_plan_unit_fall.csv (reported minus other scale), u17_plan_unit_rule.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
import v3core as vc
from u12_parabola_scales import rescale
from u16_base_models import rows_of, intervals, contrasts
from v3paths import RESULTS as OUT; P = list(vc.PRIMARY); SEED = 20261238
SC = ("reported", "logit", "rank", "normal"); PAIRS = [("mean", "f1"), ("f1", "k3"), ("mean", "k3"), ("mean", "raw")]
SETS = {"economic5": vc.ECON5, "economic4": vc.ECON4, "nonecon8": vc.NONECON8}; TG = list(dict.fromkeys(list(vc.ECON5) + list(vc.NONECON8)))


def main():
    _, G = rows_of(vc.load()); out, fall, rule = [], [], []
    for g in ("Gc", "G86"):
        d = G[g]; units = (("base_model", np.arange(len(d)).astype(str)), ("developer", d["developer"].values.astype(str)))
        for ln in ("ridge", "elasticnet"):
            for how in ("raw", "dateadj"):
                Y = {}
                for h in SC:
                    H = d.copy(); H[P] = rescale(d[P].values.astype(float), h, P); oof, _ = vc.run_lobo(H, TG, "eleven", ["mean", "f1", "k3", "raw"], [ln], scale=how); C = contrasts(oof, H, PAIRS, ln, TG)
                    for p in PAIRS:
                        for s, tg in SETS.items():
                            Y[h, p, s, "pooled"] = C[p][:, [TG.index(t) for t in tg]].mean(1)
                        for t in vc.ECON5:
                            Y[h, p, "single", t] = C[p][:, TG.index(t)]
                K = list(Y); M = np.column_stack([Y[k] for k in K]); F = [(h, p, s) for h in SC[1:] for p in PAIRS for s in SETS]; W = np.column_stack([Y["reported", p, s, "pooled"] - Y[h, p, s, "pooled"] for h, p, s in F])
                for unit, lab in units:
                    (lo, hi), u = intervals(np.column_stack([M, W]), lab, SEED); q = {}
                    for j, (h, p, s, t) in enumerate(K):
                        q[h, p, s, t] = (lo[j], hi[j]); out.append(dict(rows=g, n=len(d), learner=ln, dates=how, scale=h, contrast="->".join(p), target_set=s, target=t, unit=unit, n_units=u, B=200_000, dmse=M[:, j].mean(), ci_lo=lo[j], ci_hi=hi[j], status="unplanned"))
                    for i, (h, p, s) in enumerate(F):
                        j = len(K) + i; fall.append(dict(rows=g, learner=ln, dates=how, scale=h, contrast="->".join(p), target_set=s, unit=unit, B=200_000, difference=W[:, i].mean(), ci_lo=lo[j], ci_hi=hi[j], status="unplanned"))
                    for h in SC:
                        k = sum(q[h, ("mean", "f1"), "single", t][0] > 0 for t in vc.ECON5); above = q[h, ("mean", "f1"), "economic5", "pooled"][0] > 0
                        rule.append(dict(rows=g, learner=ln, dates=how, scale=h, unit=unit, pooled_above_zero=above, members_above_zero=k, H4_met=bool(above and k >= 3), status="unplanned"))
                print(g, ln, how, flush=True)
    return [pd.DataFrame(x) for x in (out, fall, rule)]


if __name__ == "__main__":
    T, D, R = main(); T.to_csv(f"{OUT}/u17_plan_unit.csv", index=False); D.to_csv(f"{OUT}/u17_plan_unit_fall.csv", index=False); R.to_csv(f"{OUT}/u17_plan_unit_rule.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
    f = lambda x: x[(x.contrast == "mean->f1") & (x.target_set == "economic5")]
    print(f(T)[["rows", "learner", "dates", "scale", "unit", "dmse", "ci_lo", "ci_hi"]].round(4).to_string(index=False)); print(f(D)[["rows", "learner", "dates", "scale", "unit", "difference", "ci_lo", "ci_hi"]].round(4).to_string(index=False)); print(R.to_string(index=False))
    z = T[(T.contrast == "mean->raw") & (T.target == "pooled") & (T.rows == "Gc") & (T.learner == "ridge")]; print(z[["dates", "scale", "target_set", "unit", "dmse", "ci_lo", "ci_hi"]].round(4).to_string(index=False))
