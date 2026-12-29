"""V1. Representations and contrasts under the linear learners (trees are added by v1_merge_trees.py)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
TSETS = {"economic4": vc.ECON4, "nonecon8": vc.NONECON8, "all12": vc.PRIMARY}
CONTRASTS = [("c1", "mean", "kpa"), ("c2", "mean", "f1"), ("c3", "mean", "pc1"), ("c4", "f1", "k3"), ("c5", "mean", "k3"),
             ("c6", "mean", "k2"), ("c6", "mean", "k4"), ("c6", "mean", "k5"), ("c7", "k3", "k3reg"), ("c8", "k3", "raw")]


def main():
    t0 = time.time()
    df = vc.load()
    plan = [("G96", ["mean", "f1", "pc1", "kpa", "k2", "k3", "k4", "k5", "k3reg", "raw"], ["ridge", "elasticnet"]),
            ("G89", ["mean", "f1", "kpa", "k3"], ["ridge", "elasticnet"]),
            ("G86", ["mean", "f1", "kpa", "k3"], ["ridge"])]
    oofs, finfos, rows, mets = [], [], [], []
    for gname, reps, learners in plan:
        G = vc.grid(df, gname)
        oof, finfo = vc.run_lobo(G, vc.PRIMARY, "eleven", reps, learners)
        meta = dict(item="V1", grid=gname, pool="eleven", scale="raw", scheme="random", repetition=0)
        for label, a, b in CONTRASTS:
            if a in reps and b in reps:
                for ln in learners:
                    for r in vc.contrast_rows(oof, G, a, b, ln, TSETS, meta):
                        r["label"] = label; rows.append(r)
        mt = vc.metrics_table(oof); mt.insert(0, "grid", gname); mets.append(mt)
        for k, v in meta.items():
            oof.insert(0, k, v)
        finfo.insert(0, "grid", gname)
        oofs.append(oof); finfos.append(finfo)
        print(f"[{time.time()-t0:5.0f}s] {gname}: n={len(G)}, {len(oof)} predictions", flush=True)
    C = pd.DataFrame(rows); C["status"] = "post_hoc"
    C.to_csv(f"{OUT}/v1_contrasts_linear.csv", index=False)
    pd.concat(oofs).drop(columns=["train_sse_fold", "n_train"]).to_csv(f"{OUT}/oof_linear_V1.csv.gz", index=False)
    F = pd.concat(finfos); F.to_csv(f"{OUT}/v1_fold_info.csv", index=False)
    M = pd.concat(mets); M.to_csv(f"{OUT}/v1_metrics.csv", index=False)
    return C, F, M


if __name__ == "__main__":
    C, F, M = main()
