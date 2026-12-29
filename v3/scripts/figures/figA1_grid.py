#!/usr/bin/env python3
"""Appendix figure A1 (figA1_grid). The sign of the predictive contrast depends on the predictor pool.

Two specification curves on one y scale, 60 cells each: every combination of predictor pool, date adjustment, grid with
fold scheme, and learner, sorted by the contrast. Held-out prediction of the four economic benchmarks on the reported scale.
(a)  average of the predictors to one-factor score, the count of factors that parallel analysis keeps in every training fold.
(b)  average of the predictors to three-factor scores.

Run as `python figA1_grid.py`. Points come from v9_spec_grid.csv and are asserted against v9_summary_by_dimension.csv.
Intervals are the percentile bootstrap intervals at B = 200,000 of bigB_all.csv, attached by the round's helper
bigb.patch(). The script raises if a drawn row lacks them, if a point changes in the patch, or if the sign pattern in the
title of this figure fails for any cell.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # also when Python runs with -P or PYTHONSAFEPATH
import house_style as hs                  # noqa: E402
from house_style import GREY_TEXT, INK, PT_SMALL, ROOT, signed  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import bigb                               # noqa: E402  (helper of the round; read, never modified)

BIG_B = 200000
# Vermillion and blue mean the economic four and normal scores in this paper, so the pools take other colours.
POOL = {"eleven": ("all eleven", "all eleven\npredictors", "#4D4D4D"),
        "nonecon8": ("eight non-economic", "eight non-economic\npredictors", "#949494"),
        "nonecon7": ("seven, no Terminal-Bench Hard", "seven, no\nTerminal-Bench Hard", "#009E73")}      # Okabe-Ito bluish green, the accent
SCALE_ROW = {"raw": "no date adjustment", "dateadj": "date-adjusted"}
SCHEME_ROW = {"random": "random", "group_base": "grouped by model", "lodo": "leave one developer out"}
LEARNER_ROW = {"ridge": "ridge", "elasticnet": "elastic net"}
GRID_UNIT = {"G96": "configurations", "G89": "earlier rows"}
KEYS = ["grid", "pool", "scale", "scheme", "learner"]
PANELS = [("a", "kpa", "Average to one-factor score"), ("b", "k3", "Average to three-factor scores")]


def big_b_limits(rows):
    """Replace the B = 2,000 limits of the selected rows by the B = 200,000 limits of bigB_all.csv, with the round's
    helper, and check the result twice: by the helper's own summary and by an independent look-up in the table."""
    patched, pinfo = bigb.patch(rows, bigb.load(str(ROOT)))
    assert pinfo["rows"] == len(rows) and pinfo["patched"] == len(rows) and pinfo["left"] == 0, pinfo
    assert (patched.ci_B == BIG_B).all(), "a drawn row has no B = 200,000 limits"
    assert patched.index.equals(rows.index) and np.array_equal(patched.dmse.values, rows.dmse.values), "a point estimate changed"
    assert pinfo["max_point_difference"] < 1e-9, pinfo
    big = pd.read_csv(ROOT / "bigB_all.csv")
    big = big[(big.unit == "configuration") & (big.variant == "archived") & (big.target_set == "economic4")
              & (big.target == "pooled") & (big.repetition == 0)]
    cols = ["grid", "pool", "scale", "scheme", "learner", "contrast"]
    assert (big.B == BIG_B).all() and not big.duplicated(cols).any()
    look = {tuple(r[:6]): r[6:] for r in big[cols + ["dmse", "ci_lo", "ci_hi"]].itertuples(index=False, name=None)}
    for r in patched.itertuples():
        assert int(r.repetition) == 0, r
        names = [r.contrast] + ([r.contrast.replace("kpa", "f1")] if "kpa" in r.contrast else [])   # as in bigb.patch
        hits = [look[k] for k in ((r.grid, r.pool, r.scale, r.scheme, r.learner, c) for c in names) if k in look]
        assert hits, f"no B = 200,000 row for {r.grid} {r.pool} {r.scale} {r.scheme} {r.learner} {r.contrast}"
        assert any(abs(h[0] - r.dmse) < 1e-9 and h[1] == r.ci_lo_configuration and h[2] == r.ci_hi_configuration for h in hits), r
    shift = float(max((patched.ci_lo_configuration - rows.ci_lo_configuration).abs().max(),
                      (patched.ci_hi_configuration - rows.ci_hi_configuration).abs().max()))
    return patched, dict(pinfo, max_shift_from_B2000=shift)


def load_grid():
    """The pooled economic cells of the specification grid for the two contrasts, asserted against the summary, with
    the configuration-level limits at B = 200,000."""
    sg = pd.read_csv(ROOT / "v9_spec_grid.csv")
    summ = pd.read_csv(ROOT / "v9_summary_by_dimension.csv")
    pooled = sg[(sg.target_set == "economic4") & (sg.target == "pooled")]
    e, patch_info = big_b_limits(pooled[pooled.representation.isin([rep for _, rep, _ in PANELS])].copy())
    out, stats = {}, []
    for _, rep, _ in PANELS:
        d = e[e.representation == rep].copy()
        s = summ[(summ.dimension == "representation") & (summ.level == rep)]
        assert len(s) == 1, rep
        s = s.iloc[0]
        assert len(d) == int(s.n_cells), (rep, len(d), s.n_cells)
        assert d.groupby(KEYS).size().eq(1).all(), f"{rep}: a specification appears twice"
        n_design = d.pool.nunique() * d.scale.nunique() * d.groupby(["grid", "scheme"]).ngroups * d.learner.nunique()
        assert len(d) == n_design, f"{rep}: the grid is not a full factorial ({len(d)} of {n_design})"
        assert abs(d.dmse.median() - s.median_dmse) < 1e-12, (rep, d.dmse.median(), s.median_dmse)
        assert abs((d.dmse > 0).mean() - s.share_positive) < 1e-12, (rep, (d.dmse > 0).mean(), s.share_positive)
        assert ((d.ci_lo_configuration <= d.dmse) & (d.dmse <= d.ci_hi_configuration)).all(), rep
        assert set(d.pool) == set(POOL) and set(d.scale) == set(SCALE_ROW) and set(d.scheme) == set(SCHEME_ROW)
        assert set(d.learner) == set(LEARNER_ROW) and set(d.grid) == set(GRID_UNIT)
        d = d.sort_values(["dmse"] + KEYS, kind="mergesort").reset_index(drop=True)
        d["position"] = np.arange(1, len(d) + 1)
        out[rep] = d
        for pool, g in d.groupby("pool"):
            stats.append(dict(representation=rep, pool=pool, n=len(g), median=g.dmse.median(), min=g.dmse.min(), max=g.dmse.max(),
                              n_positive=int((g.dmse > 0).sum()), n_negative=int((g.dmse < 0).sum()),
                              n_interval_above_zero=int((g.ci_lo_configuration > 0).sum()),
                              n_interval_below_zero=int((g.ci_hi_configuration < 0).sum())))
    # the title of panel (a): parallel analysis keeps one factor in every fold, so this contrast is the one-factor score
    f1 = pooled[pooled.representation == "f1"].set_index(KEYS).dmse
    kpa = out["kpa"].set_index(KEYS).dmse
    assert len(f1) == len(kpa) and np.allclose(kpa.values, f1.reindex(kpa.index).values, rtol=0, atol=1e-12), "kpa differs from f1"
    # the statement that the direct labels of panel (a) make
    a = out["kpa"]
    assert (a[a.pool != "nonecon7"].dmse > 0).all(), "a specification with agentic benchmarks among the predictors is not positive"
    assert (a[a.pool == "nonecon7"].dmse < 0).all(), "a specification without agentic benchmarks is not negative"
    n_rows = {g: int(v) for g, v in e.groupby("grid").n_rows.agg(lambda s: s.unique().item()).items()}
    return out, pd.DataFrame(stats), n_rows, patch_info


def strip_rows(n_rows):
    """Rows of the indicator strip, top to bottom: (group, column, level, label, colour)."""
    return ([("Predictors", "pool", k, v[0], v[2]) for k, v in POOL.items()]
            + [("Release date", "scale", k, v, GREY_TEXT) for k, v in SCALE_ROW.items()]
            + [("Rows", "grid", g, f"{n_rows[g]} {GRID_UNIT[g]}", GREY_TEXT) for g in ("G96", "G89")]
            + [("Folds", "scheme", k, v, GREY_TEXT) for k, v in SCHEME_ROW.items()]
            + [("Learner", "learner", k, v, GREY_TEXT) for k, v in LEARNER_ROW.items()])


def cells(ax, x, lo, hi, y, colour, label):
    """One specification: a bar for the interval and an open dot for the contrast."""
    ax.vlines(x, lo, hi, color=colour, lw=1.6, zorder=3, label=f"interval, {label}")
    ax.plot(x, y, ls="none", marker="o", ms=2.3, mfc="white", mec=INK, mew=0.5, zorder=5, label=label)


def build():
    data, stats, n_rows, patch = load_grid()
    H = 4.16
    sh = hs.Sheet("figA1_grid", H)
    LEFT, W, GAP, PITCH, SKIP, SY = 1.69, 2.32, 0.13, 0.118, 0.052, 0.31
    rows = strip_rows(n_rows)
    y, ys, last = 0.0, [], None                              # row centres, inches below the top of the strip
    for group, *_ in rows:
        y += PITCH + (SKIP if last is not None and group != last else 0)
        ys.append(y - PITCH / 2)
        last = group
    SH = y
    TY, TH = SY + SH + 0.07, H - 0.30 - (SY + SH + 0.07)
    step = 0.02
    lo = min(d.ci_lo_configuration.min() for d in data.values())
    hi = max(d.ci_hi_configuration.max() for d in data.values())
    ylim = (np.floor(lo / step) * step - 0.3 * step, np.ceil(hi / step) * step + 0.15 * step)
    yr, top = ylim[1] - ylim[0], {}
    for k, (letter, rep, title) in enumerate(PANELS):
        d, x0 = data[rep], LEFT + k * (W + GAP)
        ax = top[rep] = sh.axes(x0, TY, W, TH, xlim=(0.2, len(d) + 0.8), ylim=ylim)
        ax.axhline(0, color=INK, lw=0.5, zorder=1, label="zero")
        for pool, (_, _, colour) in POOL.items():
            g = d[d.pool == pool]
            cells(ax, g.position, g.ci_lo_configuration, g.ci_hi_configuration, g.dmse, colour, pool)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_bounds(np.ceil(ylim[0] / step) * step, np.floor(ylim[1] / step) * step)
        if k:
            ax.tick_params(labelleft=False)
        sh.panel(x0 - 0.02, H - 0.05, letter, title)
        sx = sh.axes(x0, SY, W, SH, xlim=(0.2, len(d) + 0.8), ylim=(SH, 0))
        sx.axis("off")
        for (_, col, level, _, colour), yc in zip(rows, ys):
            pos = d.loc[d[col] == level, "position"].values
            assert len(pos), (rep, col, level)
            sx.vlines(pos, yc - 0.36 * PITCH, yc + 0.36 * PITCH, color=colour, lw=1.05, label=f"strip {col}={level}")
        sh.text(x0 + W / 2, SY - 0.13, f"{len(d)} variants of the analysis, sorted by \u0394MSE", ha="center")
    small, seen = 0.36 * PT_SMALL / 72, set()
    for (group, _, _, label, _), yc in zip(rows, ys):
        sh.text(LEFT - 0.07, SY + SH - yc - small, label, PT_SMALL, GREY_TEXT, ha="right")
        if group not in seen:
            sh.text(0.06, SY + SH - yc - small, group, PT_SMALL)
            seen.add(group)
    sh.text(LEFT - 0.60, TY + TH / 2 + 0.05, "\u0394MSE on standardised targets,\npooled over the four economic benchmarks\n"
            "(positive favours the factor scores)", ha="center", va="center", rotation=90, linespacing=1.2)

    # panel (a): names of the pools, each with a sample of its bar
    ax, d = top["kpa"], data["kpa"]
    n, half = len(d), 0.028 * yr
    first = d[d.pool != "nonecon7"].position.min()
    y8 = d[(d.position >= first) & (d.position <= first + 24)].ci_hi_configuration.max() + 0.078 * yr
    y11 = d[d.position >= n - 14].ci_hi_configuration.max() + 0.078 * yr
    for pool, x, yc in (("nonecon7", 23.0, d[d.pool == "nonecon7"].dmse.median() - 0.03 * yr), ("nonecon8", first + 0.4, y8), ("eleven", 47.6, y11)):
        ax.vlines([x], yc - half, yc + half, color=POOL[pool][2], lw=1.6, gid="handle")
        ax.text(x + 1.3, yc, POOL[pool][1], fontsize=PT_SMALL, va="center", linespacing=1.1)
    # the cells closest to the plan: 89 base models, eleven predictors, no date adjustment, random folds, under either learner
    # (the plan itself pools a fifth target, Terminal-Bench Hard)
    plan = d[d.status == "plan"]
    assert len(plan) == 2 and set(plan.learner) == set(LEARNER_ROW) and set(plan.grid) == {"G89"} and set(plan.pool) == {"eleven"}
    assert set(plan["scale"]) == {"raw"} and set(plan.scheme) == {"random"} and not (data["k3"].status == "plan").any()
    ax.plot(plan.position, plan.ci_lo_configuration - 0.030 * yr, ls="none", marker="^", ms=3.4, mfc=INK, mec="none", zorder=6, label="plan")
    ax.plot([32.6], [-0.052 * yr], ls="none", marker="^", ms=3.4, mfc=INK, mec="none", gid="handle")
    ax.text(34.1, -0.052 * yr, "closest to the plan", fontsize=PT_SMALL, va="center")
    # panel (b): what a mark is
    bx = top["k3"]
    kx, ky = 4.0, ylim[0] + 0.23 * yr
    bx.vlines([kx], ky - 0.085 * yr, ky + 0.085 * yr, color="#949494", lw=1.6, gid="handle")
    bx.plot([kx], [ky], ls="none", marker="o", ms=2.3, mfc="white", mec=INK, mew=0.5, gid="handle")
    bx.text(kx + 2.6, ky, "dot: \u0394MSE of one variant\nbar: 95% bootstrap interval,\nrows resampled", fontsize=PT_SMALL,
            va="center", linespacing=1.2)

    print(f"intervals at B = {BIG_B:,}: rows={patch['rows']} patched={patch['patched']} left={patch['left']} "
          f"max_point_difference={patch['max_point_difference']:.1e}")
    for r in stats.itertuples():
        print(f"DRAWN figA1 {r.representation} pool={r.pool}: n={r.n} median={r.median:+.6f} min={r.min:+.6f} max={r.max:+.6f} positive={r.n_positive} "
              f"negative={r.n_negative} interval_above_zero={r.n_interval_above_zero} interval_below_zero={r.n_interval_below_zero}")
    print("CELL,panel,position,grid,pool,scale,scheme,learner,dmse,ci_lo_configuration,ci_hi_configuration,status")
    for letter, rep, _ in PANELS:
        for r in data[rep].itertuples():
            print(f"CELL,{letter},{r.position},{r.grid},{r.pool},{r.scale},{r.scheme},{r.learner},{r.dmse:+.6f},{r.ci_lo_configuration:+.6f},"
                  f"{r.ci_hi_configuration:+.6f},{r.status}")
    return sh


if __name__ == "__main__":
    hs.save(build(), "Figure A1. The sign of the predictive contrast depends on the predictor pool")
