"""V6 (fold schemes) and V10 (planned check R6, taxonomy swap)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
REPS = ["mean", "kpa", "f1", "k3"]
CONTRASTS = [("c1", "mean", "kpa"), ("c2", "mean", "f1"), ("c4", "f1", "k3"), ("c5", "mean", "k3")]
TSETS = {"economic4": vc.ECON4, "nonecon8": vc.NONECON8, "all12": vc.PRIMARY, "economic5": vc.ECON5}


def v6_main():
    t0 = time.time(); df = vc.load(); rows, oofs, finfos = [], [], []
    plan = [("G96", "group_base", 0, ["ridge", "elasticnet"]), ("G96", "lodo", 0, ["ridge", "elasticnet"]),
            ("G89", "lodo", 0, ["ridge", "elasticnet"])] + [("G96", "random", s, ["ridge"]) for s in range(20)]
    grids = {g: vc.grid(df, g) for g in ("G96", "G89")}
    for gname, scheme, seed, learners in plan:
        G = grids[gname]
        oof, finfo = vc.run_lobo(G, vc.PRIMARY, "eleven", REPS, learners, scheme=scheme, seed=seed)
        meta = dict(item="V6", grid=gname, pool="eleven", scale="raw", scheme=scheme, repetition=seed)
        for label, a, b in CONTRASTS:
            for ln in learners:
                for r in vc.contrast_rows(oof, G, a, b, ln, TSETS, meta):
                    r["label"] = label; rows.append(r)
        for k, v in meta.items():
            oof.insert(0, k, v)
        finfo["grid"], finfo["scheme"], finfo["repetition"] = gname, scheme, seed
        oofs.append(oof.drop(columns=["train_sse_fold", "n_train"])); finfos.append(finfo)
        if seed in (0, 19):
            print(f"[{time.time()-t0:4.0f}s] {gname} {scheme} seed {seed}", flush=True)
    C = pd.DataFrame(rows); C["status"] = "post_hoc"
    C.to_csv(f"{OUT}/v6_contrasts.csv", index=False)
    pd.concat(oofs).to_csv(f"{OUT}/oof_linear_V6.csv.gz", index=False)
    pd.concat(finfos).to_csv(f"{OUT}/v6_fold_info.csv", index=False)
    return C, pd.concat(finfos)


def v10_main():
    """Economic five as the economic block: pooled over five targets, majority rule at three of five."""
    C1 = pd.read_csv(f"{OUT}/v1_contrasts_linear.csv")
    df = vc.load(); rows = []
    oof = pd.read_csv(f"{OUT}/oof_linear_V1.csv.gz")
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); o = oof[oof.grid == gname]
        meta = dict(item="V10", grid=gname, pool="eleven", scale="raw", scheme="random", repetition=0)
        for label, a, b in CONTRASTS:
            for ln in ("ridge", "elasticnet"):
                rs = vc.contrast_rows(o, G, a, b, ln, {"economic5": vc.ECON5}, meta)
                for r in rs:
                    if r["target_set"] == "economic5" or r["target"] in vc.ECON5:
                        r["label"] = label; rows.append(r)
    T = pd.DataFrame(rows)
    def majority(g):
        s = g[g.target_set == "single"]
        return pd.Series({"n_targets_cfg_above_zero": int(((s.dmse > 0) & (s.ci_lo_configuration > 0)).sum()),
                          "n_targets_base_above_zero": int(((s.dmse > 0) & (s.ci_lo_base_model > 0)).sum())})
    maj = T.groupby(["grid", "learner", "label", "contrast"]).apply(majority).reset_index()
    T.to_csv(f"{OUT}/v10_taxonomy_swap.csv", index=False); maj.to_csv(f"{OUT}/v10_majority.csv", index=False)
    return T, maj


if __name__ == "__main__":
    v6_main(); v10_main()
