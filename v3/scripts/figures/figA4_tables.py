#!/usr/bin/env python3
"""Appendix figure A4 (figA4_tables). In which score tables the second dimension follows skewness.

One row per analysis: the absolute correlation between the weights of the benchmarks on the second dimension and the
skewness of the reported scores, on the reported scale (filled) and on normal scores (open). The grey bar is the central
90% of the reported-scale correlation in 10,000 simulated tables with one ability and the observed score distributions.
The rows are grouped by the outcome of the decision rule in PLAN_replication.md, which outcome() applies to the drawn numbers.

Run as `python figA4_tables.py`. The markers come from u8_replication.csv. The bars come from u15_reference.csv for the main
table and from u18_reference.csv for the others. Both runs take maximum-likelihood loadings where a table has at least five
times as many rows as benchmarks, and u18 takes iterated principal axes for the rest. The script checks the outcomes against
u18_rule.csv and raises if two tables disagree.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys

import pandas as pd
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # also when Python runs with -P or PYTHONSAFEPATH
import house_style as hs                  # noqa: E402
from house_style import GREY_TEXT, NORMAL, PT_LABEL, PT_SMALL, REPORTED, ROOT  # noqa: E402

MAIN = "AA-96 (main grid)"
WORD = {9: "nine", 12: "twelve"}
TABLES = [(MAIN, "Artificial Analysis, {p} benchmarks"), ("Epoch benchmark table", "Epoch AI"), ("AA-409", "Artificial Analysis, {p} benchmarks"),
          ("HELM (Burnell et al.), complete tasks", "HELM, as in Burnell et al."), ("Open LLM Leaderboard v2", "Open LLM Leaderboard v2"),
          ("Desai et al., all columns", "Desai et al., all complete columns"), ("Desai et al., capability tests", "Desai et al., capability tests")]
SAMPLES = 10_000                          # simulated tables with one ability, per row
OUTCOMES = ("where the pattern was found", "prediction holds in full", "prediction holds in part", "prediction does not hold")
FILLED = dict(marker="o", ms=4.8, mfc=REPORTED, mec="white", mew=0.4)
OPEN = dict(marker="o", ms=4.3, mfc="white", mec=NORMAL, mew=1.1)
BAND = "#CFCFCF"


def one_dimension(r):
    """The row of the reference run for a table: percentiles of the correlation in simulated tables with one ability."""
    a, b = pd.read_csv(ROOT / "u15_reference.csv"), pd.read_csv(ROOT / "u18_reference.csv")
    a = a[(a.statistic == "axis_skew") & (a["scale"] == "reported")]
    b = b[(b.statistic == "axis_skew") & (b["scale"] == "reported") & (b.dataset == r.dataset)]
    assert len(a) == len(b) == 1, (r.dataset, "one row per table, scale and statistic")
    a, b = a.iloc[0], b.iloc[0]
    assert (b.n_models, b.n_benchmarks) == (r.n_models, r.n_benchmarks), r.dataset
    assert b.loadings == ("maximum likelihood" if r.n_models >= 5 * r.n_benchmarks else "principal axes"), (r.dataset, "loadings of the plan")
    if r.dataset == MAIN:                 # the main table is in both runs, which differ by simulation error only
        assert abs(a.observed - b.observed) < 1e-9 and max(abs(a.ref_p05 - b.ref_p05), abs(a.ref_p95 - b.ref_p95)) < 0.05
    ref = a if r.dataset == MAIN else b
    assert ref.n_samples == SAMPLES and 0 <= ref.ref_p05 < ref.ref_p50 < ref.ref_p95 <= 1, r.dataset
    assert abs(ref.observed - r.a_reported) < 1e-9, (r.dataset, "the reference run belongs to another correlation")
    return ref


def outcome(r, ref, rule):
    """Heading of a score table, by the rule fixed in PLAN_replication.md before the further tables were analysed: (i) the
    weights follow skewness more closely than a chance assignment would (permutation p at most 0.05), (ii) they do so less
    closely on normal scores, (iii) the correlation lies in the central 90% of the simulated tables, or above their 5th
    percentile where they sit near one (median above 0.9). The rule was written for 1,000 simulated tables, and rule holds
    its outcome for those and for the 10,000 that are drawn."""
    i, ii = r.p_reported <= 0.05, r.a_normal < r.a_reported
    iii = ref.ref_p05 <= r.a_reported and (r.a_reported <= ref.ref_p95 or ref.ref_p50 > 0.9)
    assert (i, ii) == (r.crit_i, r.crit_ii) and iii == rule.condition_c_10000_samples, (r.dataset, "a condition of the rule")
    assert (i and ii and iii) == rule.outcome_10000 == rule.outcome_1000 == r.replicates, (r.dataset, "the outcome turns on the number of simulated tables")
    return OUTCOMES[0 if r.dataset == MAIN else 1 if i and ii and iii else 2 if i and ii else 3]


def load():
    rep, rules = (pd.read_csv(ROOT / f"{f}.csv").set_index("dataset", drop=False) for f in ("u8_replication", "u18_rule"))
    assert rep.index.is_unique and rules.index.is_unique and set(rules.index) == {name for name, _ in TABLES}, "a table of the replication is missing"
    rows = []
    for name, label in TABLES:
        r, p = rep.loc[name], int(rep.n_benchmarks[name])
        assert 0 <= r.a_reported <= 1 and 0 <= r.a_normal <= 1, name
        ref = one_dimension(r)
        rows.append(dict(dataset=name, label=label.format(p=WORD.get(p, p)), outcome=outcome(r, ref, rules.loc[name]), n=int(r.n_models), p=p,
                         lo=ref.ref_p05, hi=ref.ref_p95, reported=r.a_reported, normal=r.a_normal))
    for before, q in zip([None] + rows, rows):                # a heading stands above the first table of its group
        q["group"] = q["outcome"] if before is None or before["outcome"] != q["outcome"] else None
    assert tuple(q["group"] for q in rows if q["group"]) == OUTCOMES, "the rows are not in the order of the headings"
    return rows


def build():
    rows = load()
    ROW, HEAD, SKIP, X0, W, Y0, TOP = 0.180, 0.160, 0.050, 2.74, 3.67, 0.475, 0.035
    down, place = 0.0, []                                     # inches below the top of the block
    for q in rows:
        if q["group"]:
            down += (SKIP if place else 0) + HEAD
            q["head"] = down - 0.42 * HEAD
        down += ROW
        place.append(down - ROW / 2)
    sh = hs.Sheet("figA4_tables", round(Y0 + down + TOP, 2))
    ax = sh.axes(X0, Y0, W, down, xlim=(-0.02, 1.02), ylim=(down, 0))
    small, label = 0.36 * PT_SMALL / 72, 0.36 * PT_LABEL / 72  # from the centre of a line of type to its baseline
    for q, yc in zip(rows, place):
        ax.barh(yc, q["hi"] - q["lo"], left=q["lo"], height=0.58 * ROW, color=BAND, lw=0, zorder=1)
        ax.plot([q["reported"]], [yc], ls="none", zorder=4, label="reported", **FILLED)
        ax.plot([q["normal"]], [yc], ls="none", zorder=3, label="normal", **OPEN)
        sh.text(0.16, Y0 + down - yc - label, q["label"])
        sh.text(X0 - 0.10, Y0 + down - yc - small, f"{q['n']:,} \u00d7 {q['p']}", PT_SMALL, ha="right")
        if q["group"]:
            sh.text(0.02, Y0 + down - q["head"] - small, q["group"], PT_SMALL, GREY_TEXT)
    sh.text(X0 - 0.10, Y0 + down - rows[0]["head"] - small, "rows \u00d7 benchmarks", PT_SMALL, GREY_TEXT, ha="right")
    # the marks are named once, on the first row
    q, yc = rows[0], place[0]
    for name in ("normal", "reported"):
        ax.text(q[name], yc - 0.70 * ROW, {"normal": "normal scores", "reported": "reported scale"}[name], fontsize=PT_SMALL, ha="center", va="bottom")
    ax.text(q["hi"], yc + 0.45 * ROW, "one simulated ability, reported scale (central 90%)", fontsize=PT_SMALL, color=GREY_TEXT, ha="right", va="top")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Absolute correlation $|r|$ between the weights on the second\ndimension and the skewness of the reported scores", labelpad=2, linespacing=1.15)
    print(f"DRAWN figA4: grey bars from {SAMPLES} simulated tables with one ability per row")
    for q in rows:
        print(f"DRAWN figA4 {q['dataset']}: {q['n']} x {q['p']} reported={q['reported']:.4f} normal={q['normal']:.4f} "
              f"bar=[{q['lo']:.4f}, {q['hi']:.4f}] reported_inside_bar={q['lo'] <= q['reported'] <= q['hi']} heading={q['outcome']!r}")
    return sh


if __name__ == "__main__":
    hs.save(build(), "Figure A4. In which score tables the second dimension follows skewness")
