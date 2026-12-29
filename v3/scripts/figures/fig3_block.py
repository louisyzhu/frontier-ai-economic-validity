#!/usr/bin/env python3
"""Appendix figure (fig3_block). The economic four overlap slightly, and no large economic factor fits the data on either scale.

One row per scale of measurement: the reported scale above, ranks below, both without date adjustment.
(a)  the block statistic T, the mean residual correlation within a block after one factor is removed, for every block of
     four benchmarks, as a histogram and as ticks, with the economic four and the top 5% of blocks marked.
(b)  T of the economic four in simulated tables with the observed score distributions, against the share of their common
     variance that a factor specific to them carries, with the observed T. A dot marks each simulated share. The shaded
     range is compatible with the data. It runs from the smallest to the largest simulated share at which at least 5% of
     the tables lie at or below the observed T and at least 5% at or above it, which is the rule of numbers_scale.py.

Run as `python fig3_block.py`. Values come from u5_block_all.csv, u5_block.csv, and for (b) from u6b_block_summary.csv (reported
scale) and u28_block_ranks.csv (ranks). The script recomputes T from the score table, and the tail shares of the reported
scale from the draws in u6b_block_sim.csv.gz. No draws are stored for the ranks. It raises if a drawn value disagrees with
its table.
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
from house_style import ECON, GREY_TEXT, GREY_ZONE, INK, NORMAL, PT_LABEL, PT_SMALL, REPORTED, ROOT, signed  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import v3core as vc                       # noqa: E402  (helper code of the round; read, never modified)
import v7_v11                             # noqa: E402
from u5_transforms import transform       # noqa: E402

ROWS = [("identity", "reported", "Reported scale", REPORTED, "#B4B4B4", "#D4D4D4"),
        ("rank", "rank", "Ranks", NORMAL, "#99C7E0", "#C6DFED")]                  # bars and band: tints of the line colour
TOP = 0.05                                # the block test looks at the 5% of blocks with the highest T
TAIL = 0.05                               # a simulated share is compatible if neither tail beyond the observed T holds less than this
LARGEST = 0.20                            # largest simulated share that is drawn
COMPATIBLE = "#FBE5D9"                    # a light tint of the colour of the economic four
BIN = 0.01


def load():
    every = pd.read_csv(ROOT / "u5_block_all.csv")
    table = pd.read_csv(ROOT / "u5_block.csv")
    ranks, draws = pd.read_csv(ROOT / "u28_block_ranks.csv"), pd.read_csv(ROOT / "u6b_block_sim.csv.gz")
    sim = {"reported": pd.read_csv(ROOT / "u6b_block_summary.csv"), "rank": ranks[ranks["scale"] == "raw"]}
    G = vc.grid(vc.load(), "G96")
    scores = G[vc.PRIMARY].values.astype(float)
    names = [",".join(vc.PRIMARY[j] for j in b) for b in v7_v11.BLOCKS[4]]
    out = {}
    for how, scale_name, *_ in ROWS:
        d = every[(every.grid == "G96") & (every["transform"] == how) & (every["scale"] == "raw")]           # raw: no date adjustment
        t = table[(table.grid == "G96") & (table["transform"] == how) & (table["scale"] == "raw")]
        assert len(t) == 1 and list(d.block) == names, how
        t, T = t.iloc[0], d["T"].values
        T2, econ, rank, share, _ = v7_v11.block_stats(np.corrcoef(vc.zmat(transform(scores, how)), rowvar=False), "factor", 4)
        assert np.allclose(T, T2, rtol=0, atol=1e-7), (how, "T of every block")
        assert d.economic.sum() == 1 and abs(d["T"][d.economic].iloc[0] - t.T_m4) < 1e-9 and abs(econ - t.T_m4) < 1e-7
        assert rank == t.rank_m4 == int((T > t.T_m4).sum()) + 1 and len(T) == t.n_blocks_m4
        assert abs(share - t.share_m4) < 1e-12 and abs(T.max() - t.T_max_m4) < 1e-9
        rec = dict(T=T, econ=float(t.T_m4), rank=int(t.rank_m4), n=int(t.n_blocks_m4))
        T = np.sort(T)[::-1]
        k = int(np.floor(TOP * len(T)))
        assert T[k - 1] > T[k], "tie at the boundary of the top 5%"
        rec.update(k=k, cut=0.5 * (T[k - 1] + T[k]))
        s = sim[scale_name]
        s = s[(s.marginals == "observed") & (s.statistic_scale == scale_name) & (s.rho <= LARGEST + 1e-9)].sort_values("rho").reset_index(drop=True)
        assert s.rho.is_unique and s.rho.iloc[0] == 0 and abs(s.rho.iloc[-1] - LARGEST) < 1e-9 and s.T_observed.nunique() == 1 and s.n.nunique() == 1
        assert abs(s.T_observed.iloc[0] - rec["econ"]) < 1e-9, "observed T in the simulation table"
        assert ((s.T_p05 < s.T_p50) & (s.T_p50 < s.T_p95)).all()
        for r in s.itertuples():
            if scale_name == "reported":                      # the draws are stored for this scale only
                q = draws[np.isclose(draws.rho, r.rho)][f"T_{scale_name}"]
                assert len(q) == r.n and (q <= r.T_observed).mean() == r.p_T_le_observed and (q >= r.T_observed).mean() == r.p_T_ge_observed, r
            else:                                             # a tail share and the percentiles must tell the same story
                assert abs(r.p_T_le_observed + r.p_T_ge_observed - 1) < 1.5 / r.n, r
                assert (r.p_T_le_observed >= TAIL) == (r.T_observed >= r.T_p05) and (r.p_T_ge_observed >= TAIL) == (r.T_observed <= r.T_p95), r
        fits = np.flatnonzero((s.p_T_le_observed >= TAIL) & (s.p_T_ge_observed >= TAIL))
        assert len(fits) > 1 and (np.diff(fits) == 1).all(), "the compatible shares are not neighbours"
        rec.update(sim=s, fits=(100 * float(s.rho[fits[0]]), 100 * float(s.rho[fits[-1]])))
        out[how] = rec
    first, second = (out[how]["sim"] for how, *_ in ROWS)
    assert np.allclose(first.rho, second.rho) and first.n.iloc[0] == second.n.iloc[0], "the two scales have other simulated shares"
    return out, len(G)


def build():
    data, n = load()
    H = 2.82
    sh = hs.Sheet("fig3_block", H)
    AX, AW, BX, BW, RH = 0.50, 2.98, 4.17, 2.22, 0.80
    YS = (1.60, 0.50)
    allT = np.concatenate([data[h]["T"] for h, *_ in ROWS])
    edges = np.arange(np.floor(allT.min() / BIN), np.ceil(allT.max() / BIN) + 0.5) * BIN
    counts = {h: np.histogram(data[h]["T"], bins=edges)[0] for h, *_ in ROWS}
    assert all(counts[h].sum() == data[h]["n"] for h in counts)
    ymax = 1.26 * max(c.max() for c in counts.values())
    rug = 0.085 * ymax
    xr = edges[-1] + 1.2 * BIN
    lo = min(data[h]["sim"].T_p05.min() for h in data)
    hi = max(data[h]["sim"].T_p95.max() for h in data)
    small = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")                    # per cent as the text prints them
    sh.panel(0.02, H - 0.06, "a", "Residual correlation within every block of four")
    sh.panel(BX - 0.52, H - 0.06, "b", "Size of an economic factor that fits")
    for (how, _, title, colour, bar, band), y0 in zip(ROWS, YS):
        D = data[how]
        ax = sh.axes(AX, y0, AW, RH, xlim=(edges[0] - BIN / 2, xr), ylim=(-rug, ymax))
        inch = (ymax + rug) / RH                                            # blocks per inch of height
        ax.add_patch(hs.mpl.patches.Rectangle((D["cut"], 0), xr - D["cut"], 0.34 * inch, facecolor=GREY_ZONE, lw=0, zorder=0))
        ax.bar(edges[:-1], counts[how], width=BIN, align="edge", color=bar, edgecolor="white", linewidth=0.35, zorder=2)
        ax.vlines(D["T"], -0.86 * rug, -0.16 * rug, color=GREY_TEXT, lw=0.3, alpha=0.6, zorder=2, label="blocks")
        ax.plot([D["econ"]] * 2, [-0.86 * rug, 0.985 * ymax], color=ECON, lw=1.6, zorder=4, label="economic four")
        ax.text(D["econ"] + 0.45 * BIN, ymax - 0.055 * inch, f"economic four: rank {D['rank']} of {D['n']}", color=INK, fontsize=PT_LABEL, va="center")
        ax.text(max(D["cut"], D["econ"]) + 0.45 * BIN, 0.27 * inch, f"top {TOP:.0%} of blocks", color=GREY_TEXT, fontsize=PT_SMALL, va="center")
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
        ax.set_yticks([0, 50, 100, 150])
        ax.spines["left"].set_bounds(0, 150)
        for x in (AX - 0.27, BX):
            sh.text(x, y0 + RH + 0.045, title, fontweight="bold", size=PT_LABEL)

        s = D["sim"]
        floor = lo - 0.030
        bx = sh.axes(BX, y0, BW, RH, xlim=(0, 100 * s.rho.max()), ylim=(floor, hi + 0.006))
        bx.add_patch(hs.mpl.patches.Rectangle((D["fits"][0], floor), D["fits"][1] - D["fits"][0], D["econ"] - floor, facecolor=COMPATIBLE, lw=0,
                                              zorder=0))
        bx.fill_between(100 * s.rho, s.T_p05, s.T_p95, color=band, lw=0, zorder=1)
        bx.plot(100 * s.rho, s.T_p50, color=colour, lw=1.3, marker="o", ms=3.0, mew=0, zorder=6, clip_on=False, label="median")   # a dot per share
        x = np.linspace(0, 100 * s.rho.max(), 4001)                         # the band as drawn, linear between simulated shares
        inside = (np.interp(x, 100 * s.rho, s.T_p05) <= D["econ"]) & (D["econ"] <= np.interp(x, 100 * s.rho, s.T_p95))
        assert inside.any() and np.abs(np.diff(inside.astype(int))).sum() <= 2, "the covered shares are not one interval"
        D["covered"] = (float(x[inside][0]), float(x[inside][-1]))
        step = 100 * float(np.diff(s.rho).min())                            # the shaded range lies where the observed line is inside the band
        assert D["covered"][0] <= D["fits"][0] < D["covered"][0] + step and D["fits"][1] - 0.02 <= D["covered"][1] < D["fits"][1] + step
        bx.axhline(D["econ"], color=ECON, lw=1.2, zorder=4, label="observed")
        bx.text(D["fits"][1] + 0.35, floor + 0.010, f"compatible: {small(D['fits'][0])} to {small(D['fits'][1])}%", color=INK, fontsize=PT_SMALL, va="bottom")
        bx.xaxis.set_major_locator(MultipleLocator(5))
        bx.yaxis.set_major_locator(MultipleLocator(0.05))
        bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _: signed(v)))
        if how == ROWS[0][0]:
            ax.tick_params(labelbottom=False)
            bx.tick_params(labelbottom=False)
        D["axes"] = (ax, bx)
    ax, bx = data[ROWS[-1][0]]["axes"]
    ax.set_xlabel("$T$, mean residual correlation within a block of four\n"
                  f"(one factor removed, {n} configurations)", labelpad=2, linespacing=1.15)
    bx.set_xlabel("Share of the economic four\u2019s common\nvariance that is specific to them (%)", labelpad=2, linespacing=1.15)
    mid = (YS[1] + YS[0] + RH) / 2
    sh.text(0.115, mid, f"Number of blocks (of {data['identity']['n']})", ha="center", va="center", rotation=90)
    sh.text(BX - 0.40, mid, "$T$ of the economic four", ha="center", va="center", rotation=90)
    # direct labels of panel (b), once, in the first row
    bx = data["identity"]["axes"][1]
    s, econ = data["identity"]["sim"], data["identity"]["econ"]
    bx.text(100 * s.rho.max(), econ + 0.004, "observed", color=INK, fontsize=PT_SMALL, ha="right", va="bottom")
    bx.text(0.35, hi + 0.004, f"median and 90% of\nsimulated tables\n({int(s.n.iloc[0]):,} per dot)", color=INK, fontsize=PT_SMALL,
            va="top", linespacing=1.15)

    for how, *_ in ROWS:
        D = data[how]
        print(f"DRAWN fig3 a {how}: T_economic={D['econ']:.6f} rank={D['rank']} of {D['n']} T_max={D['T'].max():.6f}")
        print(f"DRAWN fig3 a {how} boundary of the top {D['k']} blocks: {D['cut']:.6f}; histogram counts from {edges[0]:.2f}: {counts[how].tolist()}")
        print(f"DRAWN fig3 b {how} shaded from {D['fits'][0]:g}% to {D['fits'][1]:g}%, the compatible simulated shares")
        print(f"DRAWN fig3 b {how} band covers the observed T from {D['covered'][0]:.2f}% to {D['covered'][1]:.2f}% (linear between simulated shares, not drawn)")
        for r in D["sim"].itertuples():
            print(f"DRAWN fig3 b {how} rho={r.rho:.3f}: p05={r.T_p05:.6f} p50={r.T_p50:.6f} p95={r.T_p95:.6f} n={r.n} "
                  f"observed={r.T_observed:.6f} band_covers_observed={r.T_p05 <= r.T_observed <= r.T_p95}")
    return sh


if __name__ == "__main__":
    hs.save(build(), "The economic four overlap slightly, and no large economic factor fits the data on either scale")
