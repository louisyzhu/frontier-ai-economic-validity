#!/usr/bin/env python3
"""Figure 2 (fig2_axis). On the reported scale the second dimension follows the first along a curve.

(a), (b)  the 96 configurations at their positions on the first two dimensions, on the reported scale and on ranks, with
          the least-squares parabola. A dimension is a principal component of the standardised benchmark scores. The two
          positions are uncorrelated by construction, so all that a parabola explains is curvature. Above each panel
          stands the curve share, which is the share of the variance of the second dimension that the parabola explains,
          and under it the central 90% of that share in 10,000 simulated tables with one ability and the observed score
          distributions.
(c)       the twelve benchmarks: weight on the second dimension of (a) against the skewness of the reported scores.

The sign of a dimension is arbitrary. Every second dimension is oriented so that CritPt has a positive weight.

Run as `python fig2_axis.py`. The curve shares and their simulated ranges come from u25_main_table.csv, statistic curve, scales
reported and rank. The positions of (a) are those of u11_points.csv. No table holds the positions of (b), so the script
computes them from the score table. Panel (c) comes from u5_axis.csv and u5_shape.csv. The script recomputes positions,
parabola, skewness and weights from the score table and raises if any drawn value disagrees with its table. figA3_skewness.py uses
score_table(), benchmark_weights(), benchmark_points() and benchmark_key() from here.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys

import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # also when Python runs with -P or PYTHONSAFEPATH
import house_style as hs                  # noqa: E402
from house_style import ECON, ECON4, GREY_MARK, GREY_TEXT, INK, LABEL, NORMAL, PT_LABEL, PT_SMALL, PT_TITLE, REPORTED, ROOT, signed  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import v3core as vc                       # noqa: E402  (helper code of the round; read, never modified)
from u5_transforms import transform       # noqa: E402

MAIN = "AA-96 (main grid)"
SAMPLES = 10_000                          # simulated tables with one ability
CIRCLE, DIAMOND = dict(marker="o", ms=4.6, mec="white", mew=0.4), dict(marker="D", ms=4.2, mec="white", mew=0.4)
# A configuration is a small dot: filled on the reported scale and open on ranks. The dots are lighter or thinner than the
# parabola, which is drawn over them without a margin, so that it hides none of them.
DOT = {"identity": dict(marker="o", ms=3.8, mfc="#8F8F8F", mec="white", mew=0.35), "rank": dict(marker="o", ms=3.3, mfc="white", mec=NORMAL, mew=0.7)}
# Where each benchmark's label sits relative to its point, in points: (dx, dy, horizontal, vertical alignment, leader).
# Every label without a leader is nearer to its own point than to any other.
PLACE = {"gpqa": (-6, -3.8, "center", "top", 0), "lcr": (2.8, -6.8, "left", "baseline", 0), "scicode": (-5, 1, "right", "center", 0),
         "tau2": (5, 0, "left", "center", 0), "ifbench": (5, 0, "left", "center", 0), "gdpval_elo": (-20, 4, "left", "baseline", 0),
         "terminalbenchHard": (4, -2.5, "left", "top", 0), "terminalbenchV21": (-7, 9, "right", "center", 1),
         "omniscience": (-7, 26, "center", "center", 1), "hle": (5, 0, "left", "center", 0), "tauBanking": (4, 0, "left", "center", 0),
         "critpt": (-5, 0, "right", "center", 0)}
TWO_LINES = dict(LABEL, gpqa="GPQA\nDiamond", terminalbenchHard="Terminal-Bench\nHard", terminalbenchV21="Terminal-Bench\nv2.1")


# ----------------------------------------------------------------------------- data
def score_table():
    """The complete configurations and their raw scores on the twelve benchmarks."""
    G = vc.grid(vc.load(), "G96")
    return G, G[vc.PRIMARY].values.astype(float)


def dimensions(raw, how):
    """Standardised scores and the weights of the benchmarks on the first two dimensions, the second one positive for CritPt."""
    Z = vc.zmat(transform(raw, how))
    V = np.linalg.eigh(np.corrcoef(Z, rowvar=False))[1]
    return Z, V[:, -1] * np.sign(V[:, -1].sum()), V[:, -2] * np.sign(V[vc.PRIMARY.index("critpt"), -2])


def benchmark_weights(raw, how):
    """Skewness of every benchmark and its weight on the second dimension (columns skewness and second_axis of u5_axis.csv),
    with the absolute correlation of the two (u5_shape.csv)."""
    axis, shape = pd.read_csv(ROOT / "u5_axis.csv"), pd.read_csv(ROOT / "u5_shape.csv")
    d = axis[(axis.grid == "G96") & (axis["transform"] == how) & (axis["scale"] == "raw")].set_index("benchmark")
    assert sorted(d.index) == sorted(vc.PRIMARY) and len(d) == len(LABEL), how
    d = d.loc[vc.PRIMARY].rename(columns={"second_axis": "weight"})
    assert np.allclose(d.skewness, stats.skew(raw, axis=0), rtol=0, atol=1e-9), how
    assert np.allclose(d.weight, dimensions(raw, how)[2], rtol=0, atol=1e-7) and d.weight["critpt"] > 0, how
    row = shape[(shape.grid == "G96") & (shape["transform"] == how) & (shape["scale"] == "raw")]
    assert len(row) == 1
    r = float(row.axis_skew.iloc[0])
    assert abs(r - abs(np.corrcoef(d.skewness, d.weight)[0, 1])) < 1e-9, how
    return d, r


def parabola(a, b):
    """Least-squares parabola of b on a and the share of the variance of b that it explains."""
    D = np.column_stack([np.ones_like(a), a, a ** 2])
    c = np.linalg.lstsq(D, b, rcond=None)[0]
    e = b - D @ c
    return c, 1 - (e @ e) / ((b - b.mean()) @ (b - b.mean()))


def one_dimension(statistic, scale):
    """Row of u25_main_table.csv: the percentiles of a statistic in simulated tables with one ability and the observed score
    distributions, and the value observed on the 96 configurations."""
    t = pd.read_csv(ROOT / "u25_main_table.csv")
    t = t[(t.statistic == statistic) & (t["scale"] == scale)]
    assert len(t) == 1 and t.n_samples.iloc[0] == SAMPLES, (statistic, scale)
    assert 0 <= t.ref_p05.iloc[0] < t.ref_p50.iloc[0] < t.ref_p95.iloc[0] <= 1, (statistic, scale)
    return t.iloc[0]


def positions(raw):
    """Positions of every configuration on the first two dimensions, with the parabola, its share and the simulated range."""
    P, T = pd.read_csv(ROOT / "u11_points.csv"), pd.read_csv(ROOT / "u11_second_on_first.csv")
    t = T[T.dataset == MAIN]
    assert len(t) == 1 and len(P) == len(raw) == int(t.n_models.iloc[0]) and (P["row"] == np.arange(len(P))).all()
    assert int(t.n_benchmarks.iloc[0]) == raw.shape[1] == len(vc.PRIMARY)
    out = {}
    for how, scale in (("identity", "reported"), ("rank", "rank")):
        ref = one_dimension("curve", scale)
        Z, v1, v2 = dimensions(raw, how)
        a, b = Z @ v1, Z @ v2
        if how == "identity":                                 # the table of positions holds the reported scale and no ranks
            second = P.second_reported.values * np.sign(P.second_reported.values @ b)
            assert np.allclose(P.first_reported.values, a, rtol=0, atol=1e-7) and np.allclose(second, b, rtol=0, atol=1e-7), how
            assert abs(float(t.r2_reported.iloc[0]) - ref.observed) < 1e-9, how
        assert abs(np.corrcoef(a, b)[0, 1]) < 1e-9, "the two positions must be uncorrelated"
        c, share = parabola(a, b)
        assert abs(share - ref.observed) < 1e-9, (how, share, ref.observed)
        out[how] = dict(first=a, second=b, curve=c, share=float(ref.observed), ref=ref)
    return out


# ----------------------------------------------------------------------------- drawing
def benchmark_points(ax, d, colour, place, names=LABEL, note=None):
    """The twelve benchmarks, each with its name; diamonds are the economic four. A note goes in the lower right corner."""
    for c in d.index:
        econ = c in ECON4
        x, y = d.skewness[c], d.weight[c]
        ax.plot([x], [y], ls="none", mfc=ECON if econ else colour, zorder=3, label=c, **(DIAMOND if econ else CIRCLE))
        dx, dy, ha, va, leader = place[c]
        ax.annotate(names[c], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=PT_LABEL, color=INK, zorder=4,
                    linespacing=1.0, multialignment="center" if ha == "center" else ha,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY_MARK, shrinkA=0.5, shrinkB=2.6) if leader else None)
    if note:
        ax.text(0.985, 0.05, note, transform=ax.transAxes, ha="right", va="bottom", linespacing=1.25)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(0.4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v, 0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v, 1)))


def benchmark_key(colour):
    assert len(ECON4) == 4
    return [("economic four", dict(DIAMOND, mfc=ECON)), ("other benchmarks", dict(CIRCLE, mfc=colour))]


def finding(sh, x, y, words, number, bold):
    """A short sentence that ends in a number, on one line from x."""
    t = sh.text(x, y, words)
    sh.fig.canvas.draw()
    box = t.get_window_extent(sh.fig.canvas.get_renderer())
    sh.text(x + box.width / sh.fig.dpi + 0.028, y, number, PT_TITLE, fontweight="bold" if bold else "normal")


def build():
    G, raw = score_table()
    S = positions(raw)
    d, r = benchmark_weights(raw, "identity")
    assert abs(np.corrcoef(d.skewness, d.weight)[0, 1] - r) < 1e-9, "with CritPt positive the correlation is positive"
    H = 2.345
    sh = hs.Sheet("fig2_axis", H)
    AX, AW, GAP, CX, CW, Y0, PH = 0.44, 1.62, 0.12, 4.47, 2.00, 0.46, 1.41
    first, second, third = H - 0.06, H - 0.285, H - 0.405     # top of the title, baselines of the two lines under it
    under = Y0 - 0.215                                        # top of the names of the horizontal axes

    # (a), (b) one dot per configuration
    x = np.concatenate([S[h]["first"] for h in S])
    y = np.concatenate([S[h]["second"] for h in S])
    for k, (letter, how, title, colour) in enumerate((("a", "identity", "Reported scale", REPORTED), ("b", "rank", "Ranks", NORMAL))):
        x0, s = AX + k * (AW + GAP), S[how]
        ax = sh.axes(x0, Y0, AW, PH, xlim=(x.min() - 0.7, x.max() + 0.7), ylim=(y.min() - 0.35, y.max() + 0.25))
        ax.plot(s["first"], s["second"], ls="none", zorder=3, label=f"configurations {how}", **DOT[how])
        g = np.linspace(s["first"].min(), s["first"].max(), 200)
        ax.plot(g, s["curve"] @ np.vstack([np.ones_like(g), g, g ** 2]), color=colour, lw=2.0, zorder=5, label=f"parabola {how}")
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_locator(MultipleLocator(1))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: signed(v, 0)))
        if k:
            ax.tick_params(labelleft=False)
        ax.text(0.985, 0.03, f"$n$ = {len(G)}", transform=ax.transAxes, ha="right", va="bottom")
        left = 0.02 if k == 0 else x0 - 0.04
        sh.panel(left, first, letter, title)
        # what the parabola explains, and beneath it what it explains where one dimension is all there is
        finding(sh, left + 0.21, second, "curve share", f"{100 * s['share']:.0f}%", how == "identity")
        sh.text(left + 0.21, third, f"one simulated ability: {100 * s['ref'].ref_p05:.0f} to {100 * s['ref'].ref_p95:.0f}%", PT_SMALL, GREY_TEXT)
    sh.text(AX + AW + GAP / 2, under, "Position on the first dimension", ha="center", va="top")
    sh.text(0.10, Y0 + PH / 2, "Position on the second dimension", ha="center", va="center", rotation=90)

    # (c) the benchmarks behind the second dimension of (a)
    ax = sh.axes(CX, Y0, CW, PH, xlim=(d.skewness.min() - 0.68, d.skewness.max() + 0.18), ylim=(d.weight.min() - 0.12, d.weight.max() + 0.10))
    benchmark_points(ax, d, REPORTED, PLACE, TWO_LINES)
    left = CX - 0.44
    sh.panel(left, first, "c", "Weights follow skewness")
    finding(sh, left + 0.21, second, f"{len(d)} benchmarks, correlation", f"{r:.2f}", False)
    sh.key(left + 0.21, third + 0.36 * PT_SMALL / 72, benchmark_key(REPORTED))
    sh.text(CX + CW / 2, under, "Skewness of the reported scores", ha="center", va="top")
    sh.text(CX, under - 0.125, "\u2190 bunched high", PT_SMALL, GREY_TEXT, va="top")
    sh.text(CX + CW, under - 0.125, "bunched low \u2192", PT_SMALL, GREY_TEXT, ha="right", va="top")
    sh.text(CX - 0.34, Y0 + PH / 2, "Weight on the second dimension", ha="center", va="center", rotation=90)

    for letter, how in (("a", "identity"), ("b", "rank")):
        s = S[how]
        print(f"DRAWN fig2 {letter}: n={len(s['first'])} parabola_share={s['share']:.6f} curve=[{s['curve'][0]:+.4f}, {s['curve'][1]:+.4f}, {s['curve'][2]:+.4f}] "
              f"first=[{s['first'].min():+.3f}, {s['first'].max():+.3f}] second=[{s['second'].min():+.3f}, {s['second'].max():+.3f}] "
              f"one_simulated_dimension={s['ref'].ref_p05:.4f}/{s['ref'].ref_p50:.4f}/{s['ref'].ref_p95:.4f} "
              f"printed={100 * s['ref'].ref_p05:.0f}_to_{100 * s['ref'].ref_p95:.0f}% share_of_simulated_tables_at_least={s['ref'].share_of_samples_at_least:.4f}")
    print(f"DRAWN fig2 a, b: ranges from {SAMPLES} simulated tables with one ability")
    for c, v in d.iterrows():
        print(f"DRAWN fig2 c {c}: skewness={v.skewness:+.4f} weight={v.weight:+.4f}")
    print(f"DRAWN fig2 c |r|={r:.4f}")
    return sh


if __name__ == "__main__":
    hs.save(build(), "Figure 2. On the reported scale the second dimension follows the first along a curve")
