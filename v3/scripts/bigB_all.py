"""Post-processing, not in the frozen plan: bootstrap limits with B = 200,000 for every contrast of out-of-fold
squared error that the paper prints.

The frozen plan fixes B = 2,000. A limit that lies within Monte Carlo error of zero can change sign between bootstrap
streams (v1_bigB.py measures that error), so the paper reports every interval of a contrast in out-of-fold error at
B = 200,000. This script reads the out-of-fold predictions that the round already wrote and refits nothing.

A cell is one run of the predictive test: grid, predictor pool, scale, fold scheme, fold seed, learner and, for the tree
learners, the grid of settings. For every cell and every contrast between two representations it resamples whole units
(configurations, base models or developers) and carries every row of a drawn unit, exactly as v3core.boot_interval does.
Draws are multinomial counts over units, one (B x units) matrix per grid and unit, shared by all contrasts of that grid,
so adding a contrast leaves every other limit unchanged.

Rows that v1_bigB.py already wrote (v1_bigB_intervals.csv, v1_bigB_intervals_extra.csv, v9_bigB_intervals_dateadj.csv)
are carried over unchanged, so that no limit already quoted moves.

Output: bigB_all.csv, one row per cell, contrast, target or target set, and unit; bigB_all_check.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, sys, time, numpy as np, pandas as pd
import v3core as vc

from v3paths import RESULTS as OUT
B, CHUNK, SEED = 200_000, 20_000, 20261229
CELL = ["grid", "pool", "scale", "scheme", "repetition", "learner", "variant"]
KEYS = CELL + ["contrast", "target_set", "target", "unit"]
SETS = {"economic4": vc.ECON4, "economic5": vc.ECON5, "nonecon8": vc.NONECON8,
        "nonecon7": [c for c in vc.NONECON8 if c != "terminalbenchHard"], "all12": vc.PRIMARY}
PAIRS = [("mean", "f1"), ("mean", "kpa"), ("mean", "pc1"), ("f1", "k3"), ("kpa", "k3"), ("mean", "k3"), ("mean", "k2"), ("mean", "k4"), ("mean", "k5"),
         ("f1", "k2"), ("f1", "k4"), ("f1", "k5"), ("f1", "raw"), ("k3", "raw"), ("mean", "raw"), ("k3", "k3reg"), ("mean", "k3reg"), ("f1", "k3reg"), ("k3reg", "raw"), ("mean", "bent"), ("bent", "k3"), ("f1", "bent"), ("bent", "raw")]
# file, variant of the tree settings, whether every target and target set is kept
FILES = [("oof_linear_V1", "archived", True), ("oof_linear_V6", "archived", False), ("oof_linear_V9", "archived", False),
         ("oof_trees_G96", "archived", True), ("oof_trees_G89", "archived", True), ("oof_trees_G96_extra", "archived", True),
         ("oof_trees_G96_reduced", "reduced", True), ("oof_linear_U5", "archived", True), ("oof_bent_U9", "archived", True), ("oof_linear_U5b", "archived", True)]
DEFAULTS = {"pool": "eleven", "scale": "raw", "scheme": "random", "repetition": 0}


def cells():
    """Yield (cell, long table, full, worst) for every cell of the round, with the files that hold one cell merged."""
    frames = []
    for f, variant, full in FILES:
        if not os.path.exists(f"{OUT}/{f}.csv.gz"):
            continue
        o = pd.read_csv(f"{OUT}/{f}.csv.gz", usecols=lambda c: c in ("repetition", "scheme", "scale", "pool", "grid", "target", "representation", "learner", "row", "y_std", "y_pred"))
        for c, v in DEFAULTS.items():
            if c not in o:
                o[c] = v
        o["variant"] = variant; o["full"] = full; o["se"] = (o.y_std - o.y_pred) ** 2
        frames.append(o[CELL + ["representation", "target", "row", "se", "full"]])
    A = pd.concat(frames, ignore_index=True)
    k = CELL + ["representation", "target", "row"]
    spread = A.groupby(k).se.agg(["min", "max"]); worst = float((spread["max"] - spread["min"]).max())
    full = A.groupby(CELL).full.any()
    A = A.drop_duplicates(k)
    for cell, d in A.groupby(CELL):
        yield cell, d, bool(full.loc[cell]), worst


def columns_of(d, n, full):
    """Per-row difference in squared error for every contrast and target (set) that the cell can form.

    full keeps all twelve single targets and five target sets; otherwise the five single targets of the economic
    block with Terminal-Bench Hard and three target sets, which is what the fold-scheme and grid tables print.
    """
    P = d.pivot_table(index=["representation", "target"], columns="row", values="se", aggfunc="first")
    reps = set(P.index.get_level_values(0)); out = {}
    singles = vc.PRIMARY if full else vc.ECON5
    sets = SETS if full else {k: SETS[k] for k in ("economic4", "economic5", "nonecon8")}
    for a, b in PAIRS:
        if a not in reps or b not in reps:
            continue
        ta, tb = set(P.loc[a].index), set(P.loc[b].index); common = [t for t in vc.PRIMARY if t in ta and t in tb]
        D = {t: (P.loc[(a, t)] - P.loc[(b, t)]).reindex(range(n)).values for t in common}
        for t in common:
            if t in singles and not np.isnan(D[t]).any():
                out[(f"{a}->{b}", "single", t)] = D[t]
        for sname, members in sets.items():
            if all(m in D and not np.isnan(D[m]).any() for m in members):
                out[(f"{a}->{b}", sname, "pooled")] = np.mean([D[m] for m in members], axis=0)
    return out


def main():
    t0 = time.time(); df = vc.load(); grids = {g: vc.grid(df, g) for g in ("G96", "G89", "G86")}
    store = {g: {} for g in grids}; worst = 0.0
    for cell, d, full, worst in cells():
        g = cell[0]; n = len(grids[g])
        for (con, ts, t), v in columns_of(d, n, full).items():
            store[g][tuple(cell) + (con, ts, t)] = v
    print("columns", {g: len(s) for g, s in store.items()}, "largest disagreement between files for one prediction", worst, round(time.time() - t0, 1), flush=True)
    rng = np.random.default_rng(SEED); rows = []
    for g, G in grids.items():
        keys = list(store[g]); n = len(G)
        if not keys:
            continue
        X = np.column_stack([store[g][k] for k in keys]).astype(np.float64)          # n x columns
        for unit, labels in (("configuration", np.arange(n).astype(str)), ("base_model", G["base"].values.astype(str)), ("developer", G["developer"].values.astype(str))):
            labs, inv = np.unique(labels, return_inverse=True); u = len(labs)
            A = np.zeros((u, n)); A[inv, np.arange(n)] = 1.0
            S = A @ X; cnt = A.sum(1)                                              # unit sums, unit sizes
            lo = np.empty(len(keys)); hi = np.empty(len(keys))
            draws = [rng.multinomial(u, np.full(u, 1.0 / u), size=CHUNK).astype(np.uint8) for _ in range(B // CHUNK)]
            den = [c.astype(np.float64) @ cnt for c in draws]
            for j0 in range(0, len(keys), 250):
                M = np.concatenate([((c.astype(np.float64) @ S[:, j0:j0 + 250]) / dn[:, None]).astype(np.float32) for c, dn in zip(draws, den)])
                q = np.percentile(M, [2.5, 97.5], axis=0); lo[j0:j0 + 250] = q[0]; hi[j0:j0 + 250] = q[1]
                del M
            est = X.mean(0)
            for j, k in enumerate(keys):
                rows.append(dict(zip(KEYS, k + (unit,)), B=B, dmse=est[j], ci_lo=lo[j], ci_hi=hi[j], origin="bigB_all.py"))
            del draws, den
            print(g, unit, len(keys), round(time.time() - t0, 1), flush=True)
    R = pd.DataFrame(rows)
    # carry over the limits that v1_bigB.py already wrote, unchanged
    TS = {"pooled_economic4": ("economic4", "pooled"), "pooled_economic5": ("economic5", "pooled"), "pooled_nonecon8": ("nonecon8", "pooled")}
    old = []
    for f, scale in (("v1_bigB_intervals.csv", "raw"), ("v1_bigB_intervals_extra.csv", "raw"), ("v9_bigB_intervals_dateadj.csv", "dateadj")):
        o = pd.read_csv(f"{OUT}/{f}")
        for r in o.itertuples():
            ts, t = TS.get(r.target, ("single", r.target))
            old.append(dict(grid=r.grid, pool="eleven", scale=scale, scheme="random", repetition=0, learner=r.learner, variant="archived", contrast=r.contrast,
                            target_set=ts, target=t, unit=r.unit, B=B, dmse=r.dmse, ci_lo=r.ci_lo, ci_hi=r.ci_hi, origin=f))
    O = pd.DataFrame(old)
    R = R.set_index(KEYS); O = O.set_index(KEYS)
    both = R.index.intersection(O.index)
    dev_point = float(np.abs(R.loc[both, "dmse"].values - O.loc[both, "dmse"].values).max())
    dev_lo = float(np.abs(R.loc[both, "ci_lo"].values - O.loc[both, "ci_lo"].values).max())
    dev_hi = float(np.abs(R.loc[both, "ci_hi"].values - O.loc[both, "ci_hi"].values).max())
    R.loc[both, ["dmse", "ci_lo", "ci_hi", "origin"]] = O.loc[both, ["dmse", "ci_lo", "ci_hi", "origin"]].values
    missing = O.index.difference(R.index)
    R = pd.concat([R, O.loc[missing]]).reset_index()
    R["status"] = "post_processing"
    prev = pd.read_csv(f"{OUT}/bigB_all.csv").set_index(KEYS) if os.path.exists(f"{OUT}/bigB_all.csv") else None
    moved = np.nan
    if prev is not None:
        cur = R.set_index(KEYS); common = cur.index.intersection(prev.index)
        moved = float(np.abs(cur.loc[common, ["ci_lo", "ci_hi", "dmse"]].astype(float).values - prev.loc[common, ["ci_lo", "ci_hi", "dmse"]].astype(float).values).max())
    R.to_csv(f"{OUT}/bigB_all.csv", index=False)
    pd.DataFrame([dict(quantity="rows", value=len(R)), dict(quantity="rows_carried_over_from_v1_bigB", value=len(both) + len(missing)),
                  dict(quantity="max_abs_difference_point_estimate_between_streams", value=dev_point),
                  dict(quantity="max_abs_difference_lower_limit_between_streams", value=dev_lo),
                  dict(quantity="max_abs_difference_upper_limit_between_streams", value=dev_hi),
                  dict(quantity="max_abs_difference_between_files_for_one_cell", value=worst),
                  dict(quantity="max_abs_change_against_previous_run_of_this_script", value=moved)]).to_csv(f"{OUT}/bigB_all_check.csv", index=False)
    return f"{len(R)} rows; carried over {len(both) + len(missing)}; streams differ by at most {dev_lo:.5f} (lower) {dev_hi:.5f} (upper); point {dev_point:.2e}; change against the previous run {moved}; {round(time.time() - t0, 1)} s"


if __name__ == "__main__":
    print(main())
