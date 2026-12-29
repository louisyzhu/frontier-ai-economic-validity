"""Attach the B = 200,000 bootstrap limits of bigB_all.csv to the contrast tables of the round.

The round's tables carry limits at B = 2,000, as the frozen plan specifies. The paper prints the B = 200,000 limits
wherever a table row has them, so that one quantity has one interval everywhere. patch() replaces the limit columns
of a contrast table row by row and records, in the column ci_B, which rows it replaced.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

UNITS = ("configuration", "base_model", "developer")


def load(out):
    R = pd.read_csv(f"{out}/bigB_all.csv")
    idx = {}
    for r in R.itertuples():
        idx[(r.grid, r.pool, r.scale, r.scheme, int(r.repetition), r.learner, r.variant, r.contrast, r.target_set, r.target, r.unit)] = (r.ci_lo, r.ci_hi, r.dmse)
    return idx


def patch(C, idx):
    """Return (table with B = 200,000 limits where available, summary dict)."""
    C = C.copy(); C["ci_B"] = 2000; n_ok = 0; worst = 0.0
    need = [c for c in ("grid", "contrast", "target_set", "target", "dmse") if c not in C]
    if need or "ci_lo_configuration" not in C:
        return C, dict(rows=len(C), patched=0, left=len(C), max_point_difference=None)
    for i, r in C.iterrows():
        if "->" not in str(r.contrast):
            continue
        variant = r["tree_grid"] if "tree_grid" in C else "archived"
        base = (r.grid, r.get("pool", "eleven"), r.get("scale", "raw"), r.get("scheme", "random"), int(r.get("repetition", 0)), r.learner, variant)
        cons = [r.contrast] + ([r.contrast.replace("kpa", "f1")] if "kpa" in r.contrast else [])
        hit = None
        for con in cons:
            ks = [base + (con, r.target_set, r.target, u) for u in UNITS]
            if all(k in idx for k in ks) and abs(idx[ks[0]][2] - r.dmse) < 1e-9:
                hit = ks; break
        if hit is None:
            continue
        for u, k in zip(UNITS, hit):
            C.at[i, f"ci_lo_{u}"], C.at[i, f"ci_hi_{u}"] = idx[k][0], idx[k][1]
        worst = max(worst, abs(idx[hit[0]][2] - r.dmse)); C.at[i, "ci_B"] = 200000; n_ok += 1
    n_con = int(C.contrast.astype(str).str.contains("->").sum())
    return C, dict(rows=n_con, patched=n_ok, left=n_con - n_ok, max_point_difference=worst)
