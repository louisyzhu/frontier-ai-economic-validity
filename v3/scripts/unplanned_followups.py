"""Unplanned descriptive follow-ups, written after V1 and V2 were read. Neither is in PLAN_v3_round1.md.

U1. The step from the one-factor score to each richer representation (f1 -> k2, k4, k5, raw), which completes
    the planned contrast c4 (f1 -> k3) across the representations that V1 already fitted.
U2. Out-of-fold R-squared of every target under every representation, with intervals at the three resampling
    units, and the difference in unpredicted share (1 - R-squared) between the economic four and the other eight.
Both read the out-of-fold predictions of V1 and refit nothing.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
import v3core as vc

from v3paths import RESULTS as OUT
TSETS = {"economic4": vc.ECON4, "nonecon8": vc.NONECON8, "all12": vc.PRIMARY}
B = 2000


def draws_for(G, unit):
    """Index vectors of B resamples at one unit, with the seed and call order of vc._draws."""
    n = len(G)
    if unit == "configuration":
        return [ix for ix in vc._draws(n, B, 42)]
    labels = G["base"].values if unit == "base_model" else G["developer"].values
    labs, inv = np.unique(labels.astype(str), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(labs))]
    return [np.concatenate([members[g] for g in row]) for row in vc._draws(len(labs), B, 42)]


def r2_of(SE, Y, ix):
    y = Y[:, ix]
    return 1 - SE[:, ix].sum(1) / ((y - y.mean(1, keepdims=True)) ** 2).sum(1)


def main():
    df = vc.load(); oof = pd.read_csv(f"{OUT}/oof_linear_V1.csv.gz")
    # ---- U1
    rows = []
    G = vc.grid(df, "G96"); o = oof[oof.grid == "G96"]
    meta = dict(item="U1", grid="G96", pool="eleven", scale="raw", scheme="random", repetition=0)
    for b in ("k2", "k4", "k5", "raw"):
        for ln in ("ridge", "elasticnet"):
            for r in vc.contrast_rows(o, G, "f1", b, ln, TSETS, meta):
                r["label"] = "u1"; rows.append(r)
    U1 = pd.DataFrame(rows); U1["status"] = "unplanned"; U1.to_csv(f"{OUT}/u1_f1_to_richer.csv", index=False)
    # ---- U2
    out, gaps = [], []
    for gname in ("G96", "G89"):
        G = vc.grid(df, gname); n = len(G); o = oof[(oof.grid == gname) & (oof.learner == "ridge")]
        targets = vc.PRIMARY; econ = np.array([t in vc.ECON4 for t in targets])
        dr = {u: draws_for(G, u) for u in ("configuration", "base_model", "developer")}
        for rep in sorted(set(o.representation)):
            s = o[o.representation == rep]
            SE = np.full((12, n), np.nan); Y = np.full((12, n), np.nan)
            for i, t in enumerate(targets):
                d = s[s.target == t]
                SE[i, d["row"].values] = (d.y_std.values - d.y_pred.values) ** 2; Y[i, d["row"].values] = d.y_std.values
            assert not np.isnan(SE).any()
            point = r2_of(SE, Y, np.arange(n))
            boot = {u: np.array([r2_of(SE, Y, ix) for ix in dr[u]]) for u in dr}
            for i, t in enumerate(targets):
                row = dict(grid=gname, representation=rep, learner="ridge", target=t, economic=bool(econ[i]), r2=point[i])
                for u in dr:
                    lo, hi = np.percentile(boot[u][:, i], [2.5, 97.5]); row[f"ci_lo_{u}"] = lo; row[f"ci_hi_{u}"] = hi
                out.append(row)
            g = dict(grid=gname, representation=rep, learner="ridge",
                     unpredicted_economic4=float((1 - point[econ]).mean()), unpredicted_nonecon8=float((1 - point[~econ]).mean()))
            g["gap"] = g["unpredicted_economic4"] - g["unpredicted_nonecon8"]
            for u in dr:
                bg = (1 - boot[u][:, econ]).mean(1) - (1 - boot[u][:, ~econ]).mean(1)
                be = (1 - boot[u][:, econ]).mean(1)
                lo, hi = np.percentile(bg, [2.5, 97.5]); g[f"gap_lo_{u}"] = lo; g[f"gap_hi_{u}"] = hi
                lo, hi = np.percentile(be, [2.5, 97.5]); g[f"econ_lo_{u}"] = lo; g[f"econ_hi_{u}"] = hi
            gaps.append(g)
    U2 = pd.DataFrame(out); U2["status"] = "unplanned"; U2.to_csv(f"{OUT}/u2_r2_by_target.csv", index=False)
    Gp = pd.DataFrame(gaps); Gp["status"] = "unplanned"; Gp.to_csv(f"{OUT}/u2_unpredicted_share.csv", index=False)
    return U1, U2, Gp


if __name__ == "__main__":
    main()
