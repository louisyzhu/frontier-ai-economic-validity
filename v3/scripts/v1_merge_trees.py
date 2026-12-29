"""Merge the tree-learner job into V1 and build V12 (reduced-capacity trees).

Reads oof_trees_G96.csv.gz, oof_trees_G89.csv.gz and oof_trees_G96_reduced.csv.gz written by job_trees.py.
Parallel analysis keeps one factor in every training fold, so the kpa representation equals f1 and c1 equals c2.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
TREES = ["rf", "gbm"]
TSETS = {"economic4": vc.ECON4, "nonecon8": vc.NONECON8, "all12": vc.PRIMARY}


def main():
    df = vc.load(); rows, mets = [], []
    spec = {"G96": [("c1", "mean", "f1"), ("c2", "mean", "f1"), ("c3", "mean", "pc1"), ("c4", "f1", "k3"), ("c5", "mean", "k3")],
            "G89": [("c1", "mean", "f1"), ("c2", "mean", "f1"), ("c4", "f1", "k3"), ("c5", "mean", "k3")]}
    oofs = {}
    for gname, contrasts in spec.items():
        G = vc.grid(df, gname); oof = pd.read_csv(f"{OUT}/oof_trees_{gname}.csv.gz"); oofs[gname] = oof
        meta = dict(item="V1", grid=gname, pool="eleven", scale="raw", scheme="random", repetition=0)
        for label, a, b in contrasts:
            for ln in TREES:
                for r in vc.contrast_rows(oof, G, a, b, ln, TSETS, meta):
                    r["label"] = label
                    r["contrast"] = "mean->kpa" if label == "c1" else r["contrast"]
                    rows.append(r)
        mt = vc.metrics_table(oof); mt.insert(0, "grid", gname); mets.append(mt)
    C = pd.DataFrame(rows); C["status"] = "post_hoc"
    C.to_csv(f"{OUT}/v1_contrasts_trees.csv", index=False)
    M = pd.concat(mets); M.to_csv(f"{OUT}/v1_metrics_trees.csv", index=False)

    # canonical check, all four learners, rungs (ii) and (iv) on G96
    lin = pd.read_csv(f"{OUT}/v1_metrics.csv")
    allm = pd.concat([lin[lin.grid == "G96"], M[M.grid == "G96"]])
    canon = pd.read_csv(vc.CANON).replace({"rung": {"ii_meanidx": "mean", "iv_kfac": "k3"}})
    m = allm.merge(canon, left_on=["target", "representation", "learner"], right_on=["target", "rung", "learner"],
                   suffixes=("", "_canon"))
    chk = (m.assign(dev_test_mse=(m.test_mse - m.test_mse_canon).abs(), dev_train_rmse=(m.train_rmse - m.train_rmse_canon).abs())
            .groupby("learner").agg(rows=("target", "size"), max_dev_test_mse=("dev_test_mse", "max"),
                                    max_dev_train_rmse=("dev_train_rmse", "max")).reset_index())
    chk.to_csv(f"{OUT}/v1_canonical_check.csv", index=False)

    # V12: reduced-capacity trees, contrast c5 on the economic four
    G = vc.grid(df, "G96"); red = pd.read_csv(f"{OUT}/oof_trees_G96_reduced.csv.gz")
    arch = oofs["G96"][oofs["G96"].target.isin(vc.ECON4) & oofs["G96"].representation.isin(["mean", "k3"])]
    v12, hyp = [], []
    for grid_name, o in (("archived", arch), ("reduced", red)):
        meta = dict(item="V12", grid="G96", pool="eleven", scale="raw", scheme="random", repetition=0, tree_grid=grid_name)
        for ln in TREES:
            for r in vc.contrast_rows(o, G, "mean", "k3", ln, {"economic4": vc.ECON4}, meta):
                r["label"] = "c5"; v12.append(r)
        mt = vc.metrics_table(o)
        for (rep, ln), d in mt.groupby(["representation", "learner"]):
            v12.append(dict(meta, learner=ln, contrast=f"rmse_{rep}", target_set="economic4", target="mean_of_targets",
                            train_rmse=float(d.train_rmse.mean()), test_rmse=float(d.test_rmse.mean()),
                            test_r2=float(d.test_r2.mean())))
        h = (o.drop_duplicates(["target", "representation", "learner", "fold"])
              .groupby(["representation", "learner", "best"]).size().reset_index(name="n_folds"))
        h.insert(0, "tree_grid", grid_name); hyp.append(h)
    V = pd.DataFrame(v12); V["status"] = "post_hoc"; V.to_csv(f"{OUT}/v12_trees.csv", index=False)
    H = pd.concat(hyp); H.to_csv(f"{OUT}/v12_hyperparameters.csv", index=False)
    return C, M, chk, V, H


if __name__ == "__main__":
    main()
