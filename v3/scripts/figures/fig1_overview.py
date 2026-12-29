#!/usr/bin/env python3
"""Figure 1 (fig1_overview). The same models in the same order can look like two abilities or like one. Cartoon data only; no
number from the study.

THE CARTOON DATA HAVE ONE ABILITY. Forty models differ in one ability. Each of twelve benchmarks sees that ability plus noise
of its own and turns it into a score between 0 and 1 along a rising S-curve. All curves have one shape; six are shifted so
far down that most models are near the top (easy) and six so far up that most models are near the bottom (hard).

(a)  the twelve S-curves and the forty models. The two thick curves are the benchmarks of the scatter plots in (b).
(b)  the same scores read twice, as reported and as ranks: the hard benchmark against the easy one with the least-squares
     line, and the loadings of the twelve benchmarks on the factors that the BIC keeps, two from the scores and one from the
     ranks. Shade gives the size of a loading. With two factors the loadings are maximum likelihood after an oblimin rotation.
(c)  the two checks that the paper proposes, as a flow of decisions. It holds no data.

A rotation can stop at a minimum that is not the lowest. This one has a single minimum: 200 random starts all end at the
drawn loadings, and lowest_minimum() repeats that search on every run.

Run as `python fig1_overview.py`. The script raises if the cartoon does not show what the figure says.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # also when Python runs with -P or PYTHONSAFEPATH
import house_style as hs                  # noqa: E402
from house_style import GREY_MARK, GREY_TEXT, INK, NORMAL, PT_LABEL, PT_SMALL, PT_TITLE, REPORTED, ROOT, WIDTH  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import v3core as vc                       # noqa: E402  (helper code of the round; read, never modified)
from u5_transforms import transform       # noqa: E402

SEED, MODELS, SHARED, SLOPE = 1, 40, 0.97, 2.0          # SHARED: correlation of each benchmark's ability with the one ability
SHIFT = np.linspace(0.8, 1.8, 6)                         # where the S-curves rise, in SDs of ability
WHERE = np.r_[-SHIFT[::-1], SHIFT]                       # six easy benchmarks, then six hard ones
HALF = len(SHIFT)
EASY, HARD = 2, 9                                        # the two benchmarks of the scatter plots: mirror images
STARTS = 200

# The hard benchmarks have a colour that no other figure uses (Okabe-Ito reddish purple) and a dashed line.
EASY_C, HARD_C = "#757575", "#CC79A7"
LINE = {"easy": dict(color=EASY_C, lw=1.6), "hard": dict(color=HARD_C, lw=1.6, ls=(0, (3.2, 1.3)))}
ZONE = {"reported": "#F4F4F4", "ranks": "#ECF4FA"}       # very light tints of the two scales' colours


# ----------------------------------------------------------------------------- the cartoon
def s_curve(ability, where):
    return 1 / (1 + np.exp(-SLOPE * (ability - where)))


def cartoon(seed=SEED):
    """One latent variable for all benchmarks. Returns the ability of every model and the models-by-benchmarks scores."""
    rng = np.random.default_rng(seed)
    ability = rng.standard_normal(MODELS)
    seen = SHARED * ability[:, None] + np.sqrt(1 - SHARED ** 2) * rng.standard_normal((MODELS, len(WHERE)))
    return ability, s_curve(seen, WHERE)


def bic_count(X):
    R, (n, p) = np.corrcoef(vc.zmat(X), rowvar=False), X.shape
    bic = [(n - 1) * vc.ml_fast(R, k)[2] + (p * k + p - k * (k - 1) / 2) * np.log(n) for k in range(1, 5)]
    return int(np.argmin(bic)) + 1


# ----------------------------------------------------------------------------- loadings and the search for the lowest minimum
def ordered(L):
    """Signs and columns of two factors arranged so that the easy benchmarks load positively on the first."""
    L = L * np.sign(L.sum(0))
    return L[:, np.argsort(-np.abs(L[:HALF]).sum(0))]


def overlap(L):
    """What oblimin (gamma = 0) minimises for two factors, up to a constant: small if every benchmark loads on one factor."""
    return float((L[:, 0] ** 2 * L[:, 1] ** 2).sum())


def along(A, angles):
    """Unrotated loadings A expressed on two axes at these angles; the axes need not be at right angles."""
    return A @ np.linalg.inv(np.array([np.cos(angles), np.sin(angles)])).T


def lowest_minimum(A, starts=STARTS, seed=3):
    """The rotation started from random pairs of axes. Returns the lowest value, its loadings, and how many starts reach it."""
    rng, ends = np.random.default_rng(seed), []
    for _ in range(starts):
        a = rng.uniform(0, np.pi)
        start = [a, a + rng.uniform(0.1, np.pi - 0.1)]
        r = minimize(lambda t: overlap(along(A, t)) if abs(np.sin(t[1] - t[0])) > 1e-6 else 1e9, start, method="Nelder-Mead",
                     options=dict(xatol=1e-9, fatol=1e-14, maxiter=2000))
        ends.append((r.fun, tuple(r.x)))
    value, angles = min(ends)
    return value, ordered(along(A, np.array(angles))), sum(e[0] < value + 1e-6 for e in ends)


# ----------------------------------------------------------------------------- shapes, in inches on the whole sheet
class Shapes:
    def __init__(self, sh):
        self.back, self.front = (sh.axes(0, 0, WIDTH, sh.height, xlim=(0, WIDTH), ylim=(0, sh.height), zorder=z) for z in (-5, 4))
        self.back.axis("off")
        self.front.axis("off")

    def box(self, x, y, w, h, face, edge="none", lw=0.7):
        self.back.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.055", fc=face, ec=edge, lw=lw))

    def path(self, points, colour=INK, lw=0.8, name="flow"):
        p = np.array(points, float)
        self.front.plot(p[:, 0], p[:, 1], color=colour, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", label=name)

    def arrow(self, points, colour=INK, lw=0.8, head=0.055, half=0.026):
        """A line with right angles that ends in a head at its last point."""
        p = np.array(points, float)
        d = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2])
        side = np.array([-d[1], d[0]])
        self.path(np.vstack([p[:-1], p[-1] - 0.8 * head * d]), colour, lw)
        self.front.add_patch(Polygon([p[-1], p[-1] - head * d + half * side, p[-1] - head * d - half * side], closed=True, fc=colour, ec="none"))

    def cell(self, x, y, w, h, colour, size):
        shade = 1 - size * (1 - np.array(to_rgb(colour)))
        self.front.add_patch(Rectangle((x, y), w, h, fc=tuple(np.clip(shade, 0, 1)), ec="none"))


def bare(sh, x, y, w, h, **kw):
    ax = sh.axes(x, y, w, h, **kw)
    ax.patch.set_alpha(0)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


# ----------------------------------------------------------------------------- the figure
def build():
    ability, X = cartoon()
    R = transform(X, "rank")
    assert all((np.argsort(X[:, j]) == np.argsort(R[:, j])).all() for j in range(X.shape[1])), "the order of the models changed"
    kept = {"reported": bic_count(X), "ranks": bic_count(R)}
    assert kept == {"reported": 2, "ranks": 1}, kept
    two = ordered(vc.fa_fit(vc.zmat(X), 2, "oblimin").loadings_)
    value, lowest, reached = lowest_minimum(vc.fa_fit(vc.zmat(X), 2, None).loadings_)
    assert overlap(two) < value + 1e-6 and np.abs(two - lowest).max() < 1e-3, "the drawn split is not the lowest minimum of the rotation"
    own, other = np.r_[two[:HALF, 0], two[HALF:, 1]], np.abs(np.r_[two[:HALF, 1], two[HALF:, 0]])
    assert own.min() > 0.8 and other.max() < 0.2, "easy and hard benchmarks do not load on different factors"
    single = np.abs(vc.fa_fit(vc.zmat(R), 1, None).loadings_)
    assert single.min() > 0.9, "on ranks not every benchmark loads on the one factor"

    H = 2.55
    sh = hs.Sheet("fig1_overview", H)
    draw = Shapes(sh)
    top, small = H - 0.05, 0.35 * PT_SMALL / 72                # small: from the middle of a line of small type to its baseline
    LANE, GAP, FLOW = 1.02, 0.14, 0.48                         # height of a lane, space between them, height of the arrows in a lane
    base = {"ranks": 0.03, "reported": 0.03 + LANE + GAP}
    middle = 0.03 + LANE + GAP / 2

    # (a) one ability, twelve benchmarks
    sh.panel(0.02, top, "a", "One ability, easy\nand hard benchmarks")
    AX, AY, AW, AH = 0.24, 0.57, 1.10, 1.18
    ax = bare(sh, AX, AY, AW, AH, xlim=(-2.9, 2.9), ylim=(-0.30, 1.06))
    grid = np.linspace(-2.9, 2.9, 300)
    for j, where in enumerate(WHERE):
        kind = "easy" if j < HALF else "hard"
        thick = j in (EASY, HARD)
        ax.plot(grid, s_curve(grid, where), zorder=3 if thick else 1, label=f"{kind} benchmark",
                **(LINE[kind] if thick else dict(color=1 - 0.35 * (1 - np.array(to_rgb(LINE[kind]["color"]))), lw=0.5)))
    level = np.empty(MODELS)                                   # three levels, so that every model shows as a dot
    level[np.argsort(ability)] = -0.10 - 0.055 * (np.arange(MODELS) % 3)
    ax.plot(ability, level, ls="none", marker="o", ms=2.1, mfc=INK, mec="none", label="models")
    ax.text(-2.75, 1.05, "six easy", fontsize=PT_SMALL, va="top")
    ax.text(2.85, 0.03, "six hard", fontsize=PT_SMALL, va="bottom", ha="right")
    sh.text(0.14, AY + 0.61 * AH, "score", ha="center", va="center", rotation=90)
    sh.text(AX + AW / 2, 0.43, "ability", ha="center")
    sh.text(AX + AW / 2, 0.31, f"{MODELS} simulated models", PT_SMALL, GREY_TEXT, ha="center")

    # (b) two lanes: scores as reported above, their ranks below
    X0, W = 1.58, 3.18
    sh.panel(X0 - 0.01, top, "b", "The same scores, read twice")
    turn = X0 - 0.10
    for y0 in base.values():
        draw.arrow([(AX + AW + 0.05, middle), (turn, middle), (turn, y0 + FLOW), (X0, y0 + FLOW)])
    CELL_W, CELL_H, BREAK, EDGE = 0.36, 0.051, 0.03, 0.06      # a loading; the space between easy and hard; from a verdict to its lane's end
    for how, M, L, title, word, verdict in (("reported", X, two, "Scores as reported", "curved", ("looks like", "two", "abilities")),
                                            ("ranks", R, single, "Ranks of the same scores", "straight", ("looks like", "one", "ability"))):
        y0, y = base[how], base[how] + FLOW
        draw.box(X0, y0, W, LANE, ZONE[how])
        sh.text(X0 + 0.09, y0 + LANE - 0.13, title, fontweight="bold")
        # the hard benchmark against the easy one; each axis is drawn like its curve in (a)
        a, b = M[:, EASY], M[:, HARD]
        slope, icept = np.polyfit(a, b, 1)
        ends = np.array([a.min(), a.max()])
        da, db = 0.07 * np.ptp(a), 0.07 * np.ptp(b)
        ax = bare(sh, X0 + 0.25, y0 + 0.19, 0.64, 0.64, xlim=(a.min() - da, a.max() + da),
                  ylim=(min(b.min(), icept + slope * ends[0]) - db, b.max() + db))
        for side, kind in (("bottom", "easy"), ("left", "hard")):
            ax.spines[side].set(color=LINE[kind]["color"], linewidth=1.2, linestyle=LINE[kind].get("ls", "-"))
        ax.plot(ends, icept + slope * ends, color=GREY_MARK, lw=0.7, label="least squares")
        ax.plot(a, b, ls="none", marker="o", ms=2.4, mfc=REPORTED if how == "reported" else NORMAL, mec="white", mew=0.2, label="models")
        ax.text(0.07, 0.95, word, transform=ax.transAxes, fontsize=PT_SMALL, va="top")
        sh.text(X0 + 0.57, y0 + 0.065, "easy benchmark", PT_SMALL, ha="center")
        sh.text(X0 + 0.14, y0 + 0.50, "hard benchmark", PT_SMALL, ha="center", va="center", rotation=90)
        draw.arrow([(X0 + 0.97, y), (X0 + 1.41, y)])
        sh.text(X0 + 1.18, y + 0.045, "factor", PT_SMALL, ha="center")
        sh.text(X0 + 1.18, y - 0.115, "analysis", PT_SMALL, ha="center")
        # loadings: one row per benchmark, one column per factor that the BIC keeps
        assert L.shape == (len(WHERE), kept[how])
        mx, my = X0 + 1.73, y - HALF * CELL_H - BREAK / 2 - 0.02
        for i in range(len(WHERE)):
            yy = my + (len(WHERE) - 1 - i) * CELL_H + (BREAK if i < HALF else 0)
            for f in range(kept[how]):
                draw.cell(mx + f * (CELL_W + 0.02), yy + 0.004, CELL_W, CELL_H - 0.008, EASY_C if i < HALF else HARD_C, abs(L[i, f]))
        for f in range(kept[how]):
            sh.text(mx + f * (CELL_W + 0.02) + CELL_W / 2, my + len(WHERE) * CELL_H + BREAK + 0.03, f"factor {f + 1}", PT_SMALL, ha="center")
        sh.text(mx - 0.05, my + 1.5 * HALF * CELL_H + BREAK - small, "easy", PT_SMALL, ha="right")
        sh.text(mx - 0.05, my + 0.5 * HALF * CELL_H - small, "hard", PT_SMALL, ha="right")
        # the verdict, in a box from which the flow goes on
        draw.box(X0 + W - EDGE - 0.59, y - 0.235, 0.59, 0.47, "white", GREY_MARK, 0.5)
        for i, line in enumerate(verdict):
            count = line in ("one", "two")
            sh.text(X0 + W - EDGE - 0.295, y + (1 - i) * 0.138 - 0.037, line, PT_TITLE if count else PT_LABEL, ha="center",
                    fontweight="bold" if count else "normal")
    for end in (middle + GAP / 2, middle - GAP / 2):
        draw.arrow([(X0 + 0.16, middle), (X0 + 0.16, end)], GREY_TEXT, 0.6, 0.035, 0.018)
    sh.text(X0 + 0.23, middle - small, "same models, same order", PT_SMALL, GREY_TEXT)

    # (c) the two checks, which take both verdicts in; no data
    CX, WIDE, OUT, ceiling = 4.94, 1.15, 0.70, base["reported"] + LANE                 # left edge, width of a check and of an outcome
    sh.panel(CX - 0.01, top, "c", "Two checks for a\nsecond dimension")
    PITCH, EXIT, DOWN = 0.125, CX + 1.345, CX + OUT / 2                                  # line spacing, columns of the "no" and "yes" lines

    def box(x, y, wide, high, lines, edge, lw):
        """A box with its lower left corner at x, y and its lines centred in it. A line is (words, size, weight, colour)."""
        draw.box(x, y, wide, high, "white", edge, lw)
        for k, (words, size, weight, colour) in enumerate(lines):
            sh.text(x + wide / 2, y + high / 2 + (len(lines) / 2 - 0.5 - k) * PITCH - 0.036, words, size, colour, ha="center", fontweight=weight)

    plain, small_grey, strong = (PT_LABEL, "normal", INK), (PT_SMALL, "normal", GREY_TEXT), (PT_LABEL, "bold", INK)
    first, second, last = 0.38, 0.64, 0.50                                               # heights of the two checks and of the outcomes
    space = (ceiling - 0.03 - first - second - last) / 2
    y1, y2, y3 = ceiling - first, 0.03 + last + space, 0.03
    box(CX, y1, WIDE, first, [("Is it the same", *plain), ("dimension on ranks?", *plain)], INK, 0.7)
    box(CX, y2, WIDE, second, [("Is it larger than", *plain), ("one ability leaves?", *plain), ("on both scales,", *small_grey),
                               ("against simulated tables", *small_grey)], INK, 0.7)
    box(CX, y3, OUT, last, [("second", *plain), ("dimension", *plain), ("established", *strong)], GREY_MARK, 0.5)
    box(CX + 1.54 - OUT, y3, OUT, last, [("not", *strong), ("established", *strong)], INK, 1.1)
    # both lanes lead into the first check
    turn, m1, m2 = X0 + W + 0.09, y1 + first / 2, y2 + second / 2
    low_lane, high_lane = (y0 + FLOW for y0 in base.values())
    draw.path([(X0 + W - EDGE, low_lane), (turn, low_lane), (turn, high_lane), (X0 + W - EDGE, high_lane)])
    draw.arrow([(turn, high_lane), (turn, m1), (CX, m1)])
    # yes leads down, any no leads out to the right and down
    draw.arrow([(DOWN, y1), (DOWN, y2 + second)])
    draw.arrow([(DOWN, y2), (DOWN, y3 + last)])
    draw.arrow([(CX + WIDE, m1), (EXIT, m1), (EXIT, y3 + last)])
    draw.path([(CX + WIDE, m2), (EXIT, m2)])
    for high in (y2 + second + space / 2, y3 + last + space / 2):
        sh.text(DOWN + 0.045, high - small, "yes", PT_SMALL)
    for high in (m1, m2):
        sh.text((CX + WIDE + EXIT) / 2, high + 0.03, "no", PT_SMALL, ha="center")

    print(f"cartoon: seed {SEED}, {MODELS} models, {len(WHERE)} benchmarks, one latent variable; the BIC keeps {kept['reported']} factors "
          f"from the scores and {kept['ranks']} from the ranks")
    print(f"rotation: {reached} of {STARTS} random starts reach the lowest minimum ({value:.5f}), which is the drawn one ({overlap(two):.5f})")
    print(f"DRAWN fig1 a: curves 1 / (1 + exp(-{SLOPE:g} (ability - c))) with c = {np.round(WHERE, 2).tolist()}, "
          f"thick at c = {WHERE[EASY]:.2f} and {WHERE[HARD]:.2f}; abilities of {MODELS} models from {ability.min():.3f} to {ability.max():.3f}")
    for how, M in (("scores", X), ("ranks", R)):
        slope, icept = np.polyfit(M[:, EASY], M[:, HARD], 1)
        print(f"DRAWN fig1 b {how}: line {icept:.4f} + {slope:.4f} x, correlation {np.corrcoef(M[:, EASY], M[:, HARD])[0, 1]:.4f}")
    print("DRAWN fig1 b loadings on scores:", np.round(two, 3).tolist())
    print("DRAWN fig1 b loadings on ranks:", np.round(single[:, 0], 3).tolist())
    return sh


if __name__ == "__main__":
    hs.save(build(), "Figure 1. The same models in the same order can look like two abilities or like one")
