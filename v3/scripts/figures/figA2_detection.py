#!/usr/bin/env python3
"""Appendix figure A2 (figA2_detection). How often each test detects a second factor in simulated tables.

Tables of 96 rows are multivariate normal with the one-factor loadings of the reported scale, plus a factor specific to
the four economic benchmarks that carries a share rho of their common variance, drawn in per cent as in Figure 3(b). The
block statistic detects when the economic four are among the 5% of blocks of four with the highest mean residual
correlation. A retention rule detects when it keeps two factors or more. The narrow column at the right shows the same
five tests on tables from a population with three factors, none of them specific to the economic four, where the block
statistic should stay near zero. Bars are Wilson 95% intervals.

Run as `python figA2_detection.py`. Values come from v8_sim_replicates.csv.gz, conditions with reference "raw". The
script raises if a rate disagrees with v8_sim_rates.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import statistics
import sys

import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # also when Python runs with -P or PYTHONSAFEPATH
import house_style as hs                  # noqa: E402
from house_style import ECON, GREY_MARK, GREY_TEXT, INK, PT_LABEL, PT_SMALL, ROOT, signed  # noqa: E402

LEVEL = 0.05                              # level of the block test in the plan (decision d5)
TESTS = [  # key, label, column, detects, decision in v8_sim_rates.csv
    ("block", "block statistic (economic four)", "rank_share", lambda s: s <= LEVEL, "d5"),
    ("cv", "held-out likelihood", "k_cv", lambda s: s >= 2, "d4"),
    ("bic", "BIC", "k_bic", lambda s: s >= 2, "d2"),
    ("map", "minimum average partial", "k_map", lambda s: s >= 2, "d3"),
    ("pa", "parallel analysis (the plan’s rule)", "k_pa", lambda s: s >= 2, "d1"),
]
LINE = {
    "block": dict(color=ECON, lw=1.9, marker="o", ms=4.8, mfc=ECON, mec="white", mew=0.5, ls="-", zorder=6),
    "pa": dict(color="#000000", lw=1.3, marker="s", ms=3.7, mfc="#000000", mec="white", mew=0.4, ls="-", zorder=5),
    "cv": dict(color=GREY_MARK, lw=0.9, marker="D", ms=3.4, mfc="white", mec=GREY_MARK, mew=0.8, ls="-", zorder=4),
    "bic": dict(color=GREY_MARK, lw=0.9, marker="^", ms=4.0, mfc="white", mec=GREY_MARK, mew=0.8, ls=(0, (4, 1.6)), zorder=3),
    "map": dict(color=GREY_MARK, lw=0.9, marker="v", ms=4.0, mfc="white", mec=GREY_MARK, mew=0.8, ls=(0, (1.2, 1.4)), zorder=2),
}


def wilson(k, n):
    """Wilson 95% interval for a binomial share."""
    z = statistics.NormalDist().inv_cdf(0.975)
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def load():
    S = pd.read_csv(ROOT / "v8_sim_replicates.csv.gz")
    table = pd.read_csv(ROOT / "v8_sim_rates.csv")
    rows = []
    for (cond, model), g in S[S.reference == "raw"].groupby(["condition", "model"]):
        assert g.replicate.is_unique and g.rho.nunique(dropna=False) == 1, cond
        for key, _, col, detects, dec in TESTS:
            assert g[col].notna().all(), (cond, col)
            k, n = int(detects(g[col]).sum()), len(g)
            t = table[(table.condition == cond) & (table.decision == dec)]
            assert len(t) == 1 and abs(t.rate.iloc[0] - k / n) < 1e-12 and int(t.n.iloc[0]) == n, (cond, dec)
            rows.append(dict(condition=cond, model=model, rho=float(g.rho.iloc[0]), test=key, k=k, n=n, rate=k / n, lo=wilson(k, n)[0], hi=wilson(k, n)[1]))
    D = pd.DataFrame(rows)
    assert set(D.model) == {"M0", "M1", "M3"} and (D[D.model == "M0"].rho == 0).all() and D.n.nunique() == 1
    return D


def build():
    D = load()
    H = 2.62
    sh = hs.Sheet("figA2_detection", H)
    X0, W, GAP, W3, Y0, PH = 0.62, 4.98, 0.16, 0.62, 0.40, 1.88
    main, three = D[D.model != "M3"], D[D.model == "M3"]
    shares = 100 * np.sort(main.rho.unique())                 # per cent
    span = shares.max() - shares.min()
    ax = sh.axes(X0, Y0, W, PH, xlim=(shares.min() - 0.03 * span, shares.max() + 0.03 * span), ylim=(-13.5, 104))
    ax.axhline(100 * LEVEL, color=GREY_MARK, lw=0.5, ls=(0, (1.5, 2.0)), zorder=1, label="nominal level")
    for key, *_ in TESTS:
        d, st = main[main.test == key].sort_values("rho"), LINE[key]
        ax.vlines(100 * d.rho, 100 * d.lo, 100 * d.hi, color=st["color"], lw=1.0 if key == "block" else 0.7, zorder=st["zorder"], label=f"interval {key}")
        ax.plot(100 * d.rho, 100 * d.rate, label=key, clip_on=False, **st)
    ax.set_xticks(shares)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v, 0)))
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.spines["left"].set_bounds(0, 100)
    ax.spines["bottom"].set_bounds(shares.min(), shares.max())
    ax.set_xlabel("Share of the economic four’s common variance that is specific to them (%)", labelpad=3)      # the words of Figure 3(b)
    sh.text(0.155, Y0 + PH * 0.53, f"Simulated tables in which the test detects\na second factor (% of {D.n.iloc[0]:,} per condition)", rotation=90,
            ha="center", va="center", linespacing=1.2)

    # names of the tests, in the order in which their curves rise, in the empty region right of the curves
    at = blended_transform_factory(ax.transAxes, ax.transData)
    xa, xb, xt, top, pitch = 0.560, 0.600, 0.612, 66.0, 9.2
    for i, (key, label, *_) in enumerate(TESTS[:4]):
        y = top - i * pitch
        ax.plot([xa, (xa + xb) / 2, xb], [y] * 3, transform=at, markevery=[1], gid="handle", clip_on=False, **dict(LINE[key], zorder=7))
        ax.text(xt, y, label, transform=at, va="center", fontsize=PT_LABEL if key == "block" else PT_SMALL,
                color=INK, fontweight="bold" if key == "block" else "normal")
    y = top - 4 * pitch
    ax.plot([(xa + xb) / 2] * 2, [y - 3, y + 3], transform=at, color=GREY_MARK, lw=0.7, gid="handle")
    ax.text(xt, y, "95% interval (Wilson)", transform=at, va="center", fontsize=PT_SMALL, color=INK)
    right = shares.max() + 0.02 * span
    ax.text(right, -3.6, TESTS[4][1], ha="right", va="top", fontsize=PT_SMALL, color=INK)
    ax.text(right, 100 * LEVEL + 1.4, f"nominal {LEVEL:.0%} level", ha="right", va="bottom", fontsize=PT_SMALL, color=GREY_TEXT)
    first = main[(main.test == "block") & (main.rho > 0)].sort_values("rho").iloc[0]
    ax.annotate(f"{100 * first.rate:.0f}%", (100 * first.rho, 100 * first.rate), xytext=(-6, 1.5), textcoords="offset points", ha="right",
                va="bottom", color=INK, fontweight="bold")
    sh.text(X0, Y0 + PH + 0.12, "normally distributed scores, loadings of the reported scale", PT_SMALL, GREY_TEXT)

    bx = sh.axes(X0 + W + GAP, Y0, W3, PH, sharey=ax, xlim=(-0.7, len(TESTS) - 0.3))
    bx.axhline(100 * LEVEL, color=GREY_MARK, lw=0.5, ls=(0, (1.5, 2.0)), zorder=1, label="nominal level")
    for j, (key, *_) in enumerate(TESTS):
        d, st = three[three.test == key].iloc[0], dict(LINE[key], ls="none")
        bx.vlines([j], 100 * d.lo, 100 * d.hi, color=st["color"], lw=1.0 if key == "block" else 0.7, zorder=st["zorder"], label=f"interval {key}")
        bx.plot([j], [100 * d.rate], clip_on=False, label=key, **st)
    bx.set_xticks([])
    bx.tick_params(labelleft=False)
    bx.spines["left"].set_bounds(0, 100)
    bx.spines["bottom"].set_visible(False)
    bx.text(0.5, 1.035, "three factors,\nnone economic", transform=bx.transAxes, ha="center", va="bottom", fontsize=PT_SMALL, color=INK, linespacing=1.15)
    for r in D.itertuples():
        print(f"DRAWN figA2 condition={r.condition} model={r.model} rho={'none' if r.model == 'M3' else format(r.rho, '.2f')} test={r.test}: {r.k}/{r.n} = "
              f"{100 * r.rate:.1f}% [{100 * r.lo:.1f}, {100 * r.hi:.1f}]")
    return sh


if __name__ == "__main__":
    hs.save(build(), "Figure A2. How often each test detects a second factor in simulated tables")
