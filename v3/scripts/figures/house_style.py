"""Shared style, colours and checks of the paper's figures. Imported by the figure scripts in this folder.

Every figure is drawn at its final size, 6.5 inches wide, in TeX Gyre Heros (a Helvetica clone) at 7 to 8.5 pt.
check_render() draws the figure once and raises if a glyph is missing or falls back to another typeface, if type is
outside 7 to 8.5 pt, if a label leaves the canvas, touches another label, or sits on a data point, a bar, a line or an
arrow. save() writes PDF, SVG and PNG and raises if the PDF embeds anything but TrueType programs of the house face.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import atexit
import logging
import os
import re
import shutil
import tempfile
import warnings
import zlib
from pathlib import Path

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402
from matplotlib import font_manager as fm          # noqa: E402

V3 = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("V3_RESULTS", V3 / "results"))
FIGDIR = Path(os.environ.get("V3_FIGDIR", V3 / "paper" / "figs"))
WIDTH = 6.5                                        # inches, the TMLR text width
PT_TITLE, PT_LABEL, PT_SMALL = 8.5, 7.5, 7.0       # the only three type sizes

# One meaning per colour across all figures.
# Colour marks data and never carries a distinction alone (marker, fill, position or a label repeats it); type is dark.
ECON = "#D55E00"                                   # Okabe-Ito vermillion: the economic four
NORMAL = "#0072B2"                                 # Okabe-Ito blue: normal scores and ranks
REPORTED = "#404040"                               # dark grey: the reported scale
INK, GREY_TEXT, GREY_MARK, GREY_LIGHT, GREY_ZONE = "#1A1A1A", "#555555", "#7F7F7F", "#D9D9D9", "#E4E4E4"

# Names of the benchmarks. The superscripts are set at 70% of the type size, because the font's ready-made superscript
# digits are half height, under 4 pt here. Labels with these names use PT_LABEL, so that every glyph is above 5 pt.
LABEL = {"gdpval_elo": "GDPval", "terminalbenchV21": "Terminal-Bench v2.1", "tauBanking": "$\\mathregular{\u03c4^3}$-Banking",
         "tau2": "$\\mathregular{\u03c4^2}$-Bench", "gpqa": "GPQA Diamond", "hle": "HLE", "omniscience": "AA-Omniscience",
         "ifbench": "IFBench", "lcr": "AA-LCR", "scicode": "SciCode", "critpt": "CritPt",
         "terminalbenchHard": "Terminal-Bench Hard"}
ECON4 = ("gdpval_elo", "terminalbenchV21", "tauBanking", "tau2")

HEROS_DIRS = ("/usr/share/texmf/fonts/opentype/public/tex-gyre",
              "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre")
EXEMPT = ("leader", "handle")                      # gid of a line that is meant to end at its own label


class _FontLog(logging.Handler):
    """Collects every font warning that matplotlib logs; check_render() treats any of them as an error."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


FONT_LOG = _FontLog()


def truetype_copy(src, out_dir, max_err=1.0):
    """Copy an OpenType font with its PostScript (CFF) outlines converted to TrueType outlines (fontTools' otf2ttf).

    matplotlib's PDF backend stores a CFF font in the slot that the PDF standard reserves for TrueType programs, and
    strict readers warn about or reject the result. The copy keeps glyphs, widths, kerning and names, and its curves
    deviate from the original by at most max_err font units (1/1000 em)."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    font = TTFont(str(src), recalcTimestamp=False)           # no time stamp, so that the PDF is the same on every run
    if font.sfntVersion != "OTTO" or "CFF " not in font:
        return str(src)                                      # already TrueType
    order, glyph_set, glyphs = font.getGlyphOrder(), font.getGlyphSet(), {}
    for name in order:
        pen = TTGlyphPen(glyph_set)
        glyph_set[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyphs[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, glyphs
    del font["CFF "]
    if "VORG" in font:
        del font["VORG"]
    glyf.compile(font)
    for name, glyph in glyf.glyphs.items():
        if hasattr(glyph, "xMin"):
            font["hmtx"][name] = (font["hmtx"][name][0], glyph.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.maxZones, maxp.maxTwilightPoints, maxp.maxStorage, maxp.maxFunctionDefs = 1, 0, 0, 0
    maxp.maxInstructionDefs, maxp.maxStackElements, maxp.maxSizeOfInstructions = 0, 0, 0
    maxp.maxComponentElements = max(len(getattr(g, "components", [])) for g in glyf.glyphs.values())
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    font.sfntVersion = "\000\001\000\000"
    dst = Path(out_dir) / (Path(src).stem + ".ttf")
    font.save(str(dst))
    return str(dst)


def house_font():
    """Helvetica if the machine has it, otherwise TeX Gyre Heros from TeX Live. Never a serif face, never DejaVu."""
    names = {f.name for f in fm.fontManager.ttflist}
    for family in ("Helvetica", "Helvetica Neue"):
        if family in names:
            return family
    for d in HEROS_DIRS:
        files = sorted(Path(d).glob("texgyreheros-*.otf")) if Path(d).is_dir() else []
        if files:
            tmp = tempfile.mkdtemp(prefix="heros_truetype_")
            atexit.register(shutil.rmtree, tmp, ignore_errors=True)
            fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != "TeX Gyre Heros"]
            for f in files:
                fm.fontManager.addfont(truetype_copy(f, tmp))
            return "TeX Gyre Heros"
    raise RuntimeError("No Helvetica and no TeX Gyre Heros found; refusing to fall back to DejaVu or a serif face.")


class Sheet:
    """A figure at its final size, with axes and text placed in inches from the lower-left corner."""

    def __init__(self, stem, height):
        mpl.rcdefaults()
        self.stem, self.height, self.family = stem, height, house_font()
        for name in ("matplotlib.font_manager", "matplotlib.mathtext"):
            if FONT_LOG not in logging.getLogger(name).handlers:
                logging.getLogger(name).addHandler(FONT_LOG)
        fam = self.family
        mpl.rcParams.update({
            "font.family": [fam], "font.size": PT_LABEL, "axes.titlesize": PT_TITLE, "axes.labelsize": PT_LABEL,
            "xtick.labelsize": PT_SMALL, "ytick.labelsize": PT_SMALL, "legend.fontsize": PT_SMALL,
            "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.bf": f"{fam}:bold",
            "mathtext.bfit": f"{fam}:italic:bold", "mathtext.sf": fam, "mathtext.cal": fam, "mathtext.tt": fam,
            "mathtext.fallback": None,
            "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5,
            "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "xtick.direction": "out",
            "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
            "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
            "axes.unicode_minus": True, "lines.solid_capstyle": "butt",
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": stem,
            "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "standard", "figure.facecolor": "white",
        })
        self.fig = plt.figure(figsize=(WIDTH, height))

    def axes(self, x0, y0, w, h, **kw):
        return self.fig.add_axes([x0 / WIDTH, y0 / self.height, w / WIDTH, h / self.height], **kw)

    def text(self, x, y, s, size=PT_LABEL, colour=INK, ha="left", va="baseline", **kw):
        return self.fig.text(x / WIDTH, y / self.height, s, fontsize=size, color=colour, ha=ha, va=va, **kw)

    def panel(self, x, y_top, letter, title):
        """Bold panel letter and bold panel title on one baseline; the capitals reach up to y_top inches."""
        y = y_top - 0.73 * PT_TITLE / 72
        self.text(x, y, f"({letter})", size=PT_TITLE, fontweight="bold")
        for i, line in enumerate(title.split("\n")):
            self.text(x + 0.21, y - i * 1.2 * PT_TITLE / 72, line, size=PT_TITLE, fontweight="bold")

    def key(self, x, y, items, right=None, gap=0.14):
        """A row of small keys at height y (inches), from x or ending at right. An item is (name, marker settings), or
        (name, (width, height, colour)) for a filled band."""
        if not hasattr(self, "_over"):
            self._over = self.axes(0, 0, WIDTH, self.height, xlim=(0, WIDTH), ylim=(0, self.height), zorder=5)
            self._over.axis("off")
        ax, base = self._over, y - 0.36 * PT_SMALL / 72
        widths = []
        for name, _ in items:
            t = ax.text(0, 0, name, fontsize=PT_SMALL)
            widths.append(self.extent(t, ax).width)
            t.remove()
        pads = [s[0] + 0.06 if isinstance(s, tuple) else 0.12 for _, s in items]
        if right is not None:
            x = right - sum(widths) - sum(pads) - gap * (len(items) - 1)
        for (name, s), w, pad in zip(items, widths, pads):
            if isinstance(s, tuple):
                ax.add_patch(mpl.patches.Rectangle((x, y - s[1] / 2), s[0], s[1], facecolor=s[2], lw=0))
            else:
                ax.plot([x + 0.04], [y], ls="none", gid="handle", **s)
            ax.text(x + pad, base, name, fontsize=PT_SMALL, color=INK)
            x += pad + w + gap

    def extent(self, artist, ax):
        """Bounding box of a drawn text in the data coordinates of ax."""
        self.fig.canvas.draw()
        return artist.get_window_extent(self.fig.canvas.get_renderer()).transformed(ax.transData.inverted())


def signed(v, digits=2):
    """A tick label or value with a true minus sign and a bare zero."""
    return "0" if abs(v) < 0.5 * 10 ** (-digits) else f"{v:.{digits}f}".replace("-", "\u2212")


# ----------------------------------------------------------------------------- checks that fail loudly
def _visible_texts(fig):
    """Text that is drawn: visible, not empty, and not the label of a tick outside its axis limits."""
    skip = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    skip.update((id(tick.label1), id(tick.label2)))
        if not ax.axison:
            skip.update(id(t) for axis in (ax.xaxis, ax.yaxis) for t in axis.findobj(mpl.text.Text))
    return [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in skip]


def _dense(xy, n):
    """Points along a polyline, n per segment, in display coordinates."""
    xy = np.asarray(xy, float)
    return np.concatenate([np.linspace(xy[k], xy[k + 1], n) for k in range(len(xy) - 1)])


def _strokes_and_points(ax, px_per_pt):
    """Everything drawn as a stroke, a data point or a bar, in display coordinates."""
    strokes, points, bars = [], [], []
    for ln in ax.lines:
        if not ln.get_visible() or ln.get_gid() in EXEMPT:
            continue
        xy = ln.get_transform().transform(np.column_stack([np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)]))
        if len(xy) >= 2 and ln.get_linestyle() not in ("None", "none", " ", ""):
            strokes.append((ln.get_label(), _dense(xy, 60)))
        if ln.get_marker() not in (None, "None", "none", "", " "):
            points.append((ln.get_label(), xy, 0.5 * ln.get_markersize() * px_per_pt))
    for coll in ax.collections:
        if not coll.get_visible() or coll.get_gid() in EXEMPT:
            continue
        if isinstance(coll, mpl.collections.LineCollection):
            for seg in coll.get_segments():
                if len(seg) >= 2:
                    strokes.append((coll.get_label(), _dense(coll.get_transform().transform(np.asarray(seg, float)), 30)))
        elif isinstance(coll, mpl.collections.PathCollection):
            r = 0.5 * float(np.sqrt(np.max(coll.get_sizes()))) * px_per_pt
            points.append((coll.get_label(), coll.get_offset_transform().transform(np.asarray(coll.get_offsets(), float)), r))
    for patch in ax.patches:
        if isinstance(patch, mpl.patches.FancyArrowPatch) and patch.get_visible() and patch.get_gid() not in EXEMPT:
            for poly in patch.get_transform().transform_path(patch.get_path()).to_polygons(closed_only=False):
                if len(poly) >= 2:
                    strokes.append((patch.get_label(), _dense(poly, 20)))
    for cont in ax.containers:
        if isinstance(cont, mpl.container.BarContainer):
            bars += [(cont.get_label(), p.get_window_extent()) for p in cont if p.get_height() != 0]
    return strokes, points, bars


def check_render(fig, family, min_gap=1.0):
    """See the module's docstring. Returns the smallest clearance between two labels in points, the number of labels,
    the smallest type size and the pair of labels that sits closest."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.canvas.draw()
    bad = [str(w.message) for w in caught if "Glyph" in str(w.message) or "font" in str(w.message).lower()] + FONT_LOG.messages
    if bad:
        raise RuntimeError("font problem while drawing: " + " | ".join(sorted(set(bad))))
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    W, H = fig.canvas.get_width_height()
    boxes = []
    for t in _visible_texts(fig):
        name = fm.get_font(fm.findfont(t.get_fontproperties(), fallback_to_default=False)).family_name
        if name != family:
            raise RuntimeError(f"text {t.get_text()!r} is set in {name}, not {family}")
        if not (7.0 - 1e-6 <= t.get_fontsize() <= 8.5 + 1e-6):
            raise RuntimeError(f"text {t.get_text()!r} is {t.get_fontsize()} pt, outside 7 to 8.5 pt")
        b = mpl.text.Text.get_window_extent(t, r)              # the type alone, without an annotation's leader
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H:
            raise RuntimeError(f"text {t.get_text()!r} leaves the canvas")
        boxes.append((t, b))
    problems, clearance, closest = [], np.inf, ("", "")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ta, a), (tb, b) = boxes[i], boxes[j]
            gap = max(a.x0 - b.x1, b.x0 - a.x1, a.y0 - b.y1, b.y0 - a.y1) / px             # negative when they overlap
            if gap < min_gap:
                problems.append(f"labels {gap:.1f} pt apart: {ta.get_text()!r} and {tb.get_text()!r}")
            if gap < clearance:
                clearance, closest = gap, (ta.get_text(), tb.get_text())
    for ax in fig.axes:
        strokes, points, bars = _strokes_and_points(ax, px)
        for t, b in boxes:
            for label, p in strokes:
                pad = 0.6 * px
                if ((p[:, 0] > b.x0 - pad) & (p[:, 0] < b.x1 + pad) & (p[:, 1] > b.y0 - pad) & (p[:, 1] < b.y1 + pad)).any():
                    problems.append(f"a line ({label}) runs through {t.get_text()!r}")
            for label, p, rad in points:
                pad = rad + 0.3 * px
                if ((p[:, 0] > b.x0 - pad) & (p[:, 0] < b.x1 + pad) & (p[:, 1] > b.y0 - pad) & (p[:, 1] < b.y1 + pad)).any():
                    problems.append(f"{t.get_text()!r} sits on a data point ({label})")
            for label, q in bars:
                if q.x0 < b.x1 and q.x1 > b.x0 and q.y0 < b.y1 and q.y1 > b.y0:
                    problems.append(f"{t.get_text()!r} sits on a bar ({label})")
    if problems:
        raise RuntimeError("; ".join(dict.fromkeys(problems)))
    return float(clearance), len(boxes), min(t.get_fontsize() for t, _ in boxes), closest


def check_pdf_fonts(pdf_path, family):
    """Every font in the PDF belongs to the house family and is embedded as a TrueType program."""
    ps = {fm.get_font(f.fname).postscript_name for f in fm.fontManager.ttflist if f.name == family}
    data = Path(pdf_path).read_bytes()
    found = {m.decode("latin-1").split("+")[-1] for m in re.findall(rb"/(?:BaseFont|FontName)\s*/([A-Za-z0-9+_.\-]+)", data)}
    if not found or not found <= ps:
        raise RuntimeError(f"fonts in {pdf_path}: {sorted(found)}; expected faces of {family}")
    if re.search(rb"/Subtype\s*/Type3", data) or re.search(rb"/FontFile3?\s", data):
        raise RuntimeError("a Type 3, Type 1 or CFF font program is embedded in the PDF")
    for ref in set(re.findall(rb"/FontFile2\s+(\d+)\s+0\s+R", data)):
        m = re.search(rb"(?<!\d)" + ref + rb"\s+0\s+obj\s*<<(.*?)>>\s*stream\r?\n", data, re.S)
        raw = data[m.end():data.index(b"endstream", m.end())]
        head = zlib.decompressobj().decompress(raw, 4) if b"FlateDecode" in m.group(1) else raw[:4]
        if head[:4] != b"\x00\x01\x00\x00":
            raise RuntimeError(f"font program {ref.decode()} in {pdf_path} is not TrueType")
    return sorted(found)


def save(sheet, title):
    """Check the figure, write PDF, SVG and PNG (300 dpi), check the PDF, and print what was written."""
    clearance, n_text, min_pt, closest = check_render(sheet.fig, sheet.family)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    creator = f"{sheet.stem}.py"
    out = {ext: FIGDIR / f"{sheet.stem}.{ext}" for ext in ("pdf", "svg", "png")}
    sheet.fig.savefig(out["pdf"], metadata={"Title": title, "Creator": creator, "CreationDate": None})
    sheet.fig.savefig(out["svg"], metadata={"Title": title, "Creator": creator, "Date": None})
    sheet.fig.savefig(out["png"], dpi=300)
    fonts = check_pdf_fonts(out["pdf"], sheet.family)
    plt.close(sheet.fig)
    print(f"typeface: {sheet.family}; labels: {n_text}; smallest type: {min_pt} pt; closest pair of labels: {clearance:.1f} pt "
          f"apart ({closest[0]!r}, {closest[1]!r}); fonts in the PDF: {', '.join(fonts)}")
    for ext in out:
        print("wrote", out[ext])
