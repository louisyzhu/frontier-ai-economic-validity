"""LaTeX tables for the unplanned follow-ups U4 to U7 (scale of measurement; tree learners on further representations).

Called from make_tables.main(). Each function writes one .tex file into the paper's tables/ folder, straight from
the result tables of the round. No value is typed by hand.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, sys, numpy as np, pandas as pd
import v3core as vc
from make_tables import write, NAME, ORDER, OUT

SCN = {"identity": "Reported scale", "logit": "Logits", "rank": "Ranks", "normal": "Normal scores"}
HOWS = ["identity", "logit", "rank", "normal"]
GRN = {"G96": "96 configurations", "G89": "89 archived base-model rows"}
_BB = {}
ECON4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]


def s3(x): return f"${x:+.3f}$"
def ci(lo, hi): return f"$[{lo:+.3f}, {hi:+.3f}]$"
def pc(x, d=1): return f"{100 * x:.{d}f}"


def bb(grid, scale, contrast, target_set, unit="configuration", learner="ridge", target="pooled"):
    """(dmse, lo, hi) from bigB_all.csv for one cell of the main specification, or None."""
    if "t" not in _BB:
        B = pd.read_csv(f"{OUT}/bigB_all.csv")
        B = B[(B.pool == "eleven") & (B.scheme == "random") & (B.repetition == 0) & (B.variant == "archived")]
        _BB["t"] = B.set_index(["grid", "scale", "learner", "contrast", "target_set", "target", "unit"]).sort_index()
    for con in (contrast, contrast.replace("f1", "kpa")):
        k = (grid, scale, learner, con, target_set, target, unit)
        if k in _BB["t"].index:
            r = _BB["t"].loc[k]
            r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
            return float(r.dmse), float(r.ci_lo), float(r.ci_hi)
    return None


def cell(v):
    return "--" if v is None else f"{s3(v[0])} {ci(v[1], v[2])}"


def sckey(how, scale):
    return ("raw" if scale == "raw" else "dateadj") if how == "identity" else (how if scale == "raw" else f"{how}_dateadj")


def scale_rules():
    Ru = pd.read_csv(f"{OUT}/u5_transforms_rules.csv").set_index(["grid", "transform", "scale"]); rows = []
    for g in ("G96",):
        for how in HOWS:
            for scale in ("raw", "dateadj"):
                r = Ru.loc[(g, how, scale)]
                lab = SCN[how] if scale == "raw" else r"\quad date-adjusted"
                rows.append(f"{lab} & {pc(r.eig1_share)} & {int(r.k_pa)} & {int(r.k_kaiser)} & {int(r.k_map)} & {int(r.k_bic)} & {int(r.k_aic)} & {int(r.k_cv)} & {int(r.k_first_not_rejected)} & {r.chi2_k1:.1f} & {pc(r.share_k3_best)}" + (r"$^{\ast}$" if r.boundary_k3 else "") + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & First eigen- & \multicolumn{7}{c}{Number of factors kept} & $\chi^{2}$ of one & Share of the \\
\cmidrule(lr){3-9}
Scale & value (\%) & PA & Kaiser & MAP & BIC & AIC & Held out & Exact fit & factor (54 df) & first factor (\%) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("scale_rules", body)


def scale_block():
    Bk = pd.read_csv(f"{OUT}/u5_block.csv").set_index(["grid", "transform", "scale"])
    Bo = pd.read_csv(f"{OUT}/u5_block_bootstrap.csv").set_index(["grid", "transform", "scale", "unit"]); rows = []
    for g in ("G96",):
        for how in HOWS:
            for scale in ("raw", "dateadj"):
                b = Bk.loc[(g, how, scale)]; c = Bo.loc[(g, how, scale, "configuration")]; d = Bo.loc[(g, how, scale, "developer")]
                lab = SCN[how] if scale == "raw" else r"\quad date-adjusted"
                rows.append(f"{lab} & {s3(b.T_m4)} & {int(b.rank_m4)} & {b.share_m4:.3f} & {ci(c.T_lo, c.T_hi)} & $[{c.share_lo:.3f}, {c.share_hi:.3f}]$ & {pc(c.share_le_005, 0)} & {ci(d.T_lo, d.T_hi)} & {int(b.rank_m5)} \\\\")
    body = r"""\begin{tabular}{@{}lrrrllrlr@{}}
\toprule
 & \multicolumn{3}{c}{Economic four} & \multicolumn{3}{c}{Configurations resampled} & Developers resampled & With TB-Hard \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(l){9-9}
Scale & $T$ & Rank & Share & Interval of $T$ & Interval of share & Top 5\% (\%) & Interval of $T$ & Rank of 792 \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("scale_block", body)


def scale_pairs():
    Pp = pd.read_csv(f"{OUT}/u5_block_pairs.csv"); Pp = Pp[Pp.grid == "G96"].set_index(["transform", "scale", "a", "b"]); rows = []
    E = vc.ECON4
    for i in range(4):
        for j in range(i + 1, 4):
            vals = []
            for how in HOWS:
                for scale in ("raw", "dateadj"):
                    key = (how, scale, E[i], E[j]) if (how, scale, E[i], E[j]) in Pp.index else (how, scale, E[j], E[i])
                    vals.append(f"${Pp.loc[key, 'residual']:+.3f}$")
            rows.append(f"{NAME[E[i]]}{{}} and {NAME[E[j]]} & " + " & ".join(vals) + r" \\")
    body = r"""\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Reported scale} & \multicolumn{2}{c}{Logits} & \multicolumn{2}{c}{Ranks} & \multicolumn{2}{c}{Normal scores} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Pair & Unadj. & Adj. & Unadj. & Adj. & Unadj. & Adj. & Unadj. & Adj. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("scale_pairs", body)


def scale_shape():
    Ax = pd.read_csv(f"{OUT}/u5_axis.csv"); Ax = Ax[(Ax.grid == "G96") & (Ax["scale"] == "raw")].set_index(["transform", "benchmark"])
    Sk = pd.read_csv(f"{OUT}/u5_skew.csv"); Sk = Sk[Sk.grid == "G96"].set_index("benchmark")
    order = Sk.skewness.sort_values().index.tolist(); rows = []
    for b in order:
        nm = (r"\textbf{" + NAME[b] + "}") if b in vc.ECON4 else NAME[b]
        rows.append(f"{nm} & ${Sk.loc[b, 'skewness']:+.2f}$ & {pc(Sk.loc[b, 'share_top_tenth_of_range'], 0)} & {pc(Sk.loc[b, 'share_bottom_tenth_of_range'], 0)} & "
                    f"${Ax.loc[('identity', b), 'second_axis']:+.2f}$ & ${Ax.loc[('normal', b), 'second_axis']:+.2f}$ & {Ax.loc[('identity', b), 'loading_one_factor']:.2f} & {Ax.loc[('normal', b), 'loading_one_factor']:.2f} & "
                    f"{pc(Ax.loc[('identity', b), 'weight_one_factor_score'], 0)} & {pc(Ax.loc[('normal', b), 'weight_one_factor_score'], 0)} \\\\")
    body = r"""\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Within a tenth of the range (\%)} & \multicolumn{2}{c}{Second dimension} & \multicolumn{2}{c}{One-factor loading} & \multicolumn{2}{c}{Weight in score (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}
Benchmark & Skewness & from the top & from the bottom & Reported & Normal & Reported & Normal & Reported & Normal \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("scale_shape", body)


def cal_block():
    C = pd.read_csv(f"{OUT}/u6_block_summary.csv").set_index(["transform", "scale", "rho"])
    Cb = pd.read_csv(f"{OUT}/u6b_block_summary.csv").set_index(["statistic_scale", "rho"])
    rhos = sorted(C.index.get_level_values("rho").unique()); rows = []
    def trio(r): return f"{pc(r.rate_share_le_005)} & {s3(r.T_p50)} & {pc(r.p_T_ge_observed)}"
    for rho in rhos:
        rows.append(f"{rho:.3f} & {trio(C.loc[('identity', 'raw', rho)])} & {trio(Cb.loc[('reported', rho)])} & {trio(Cb.loc[('normal', rho)])} \\\\")
    body = r"""\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Reported scale, normal samples} & \multicolumn{3}{c}{Reported scale, observed distributions} & \multicolumn{3}{c}{Normal scores, observed distributions} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$\rho$ & Top 5\% & Median $T$ & $T \geq$ obs. & Top 5\% & Median $T$ & $T \geq$ obs. & Top 5\% & Median $T$ & $T \geq$ obs. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("cal_block", body)
    rows = []
    for rho in rhos:
        rows.append(f"{rho:.3f} & {trio(C.loc[('identity', 'dateadj', rho)])} & {trio(C.loc[('normal', 'dateadj', rho)])} \\\\")
    body = r"""\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Reported scale, normal samples} & \multicolumn{3}{c}{Normal scores} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
$\rho$ & Top 5\% & Median $T$ & $T \geq$ obs. & Top 5\% & Median $T$ & $T \geq$ obs. \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("cal_block_adj", body)


def obsmarg():
    S = pd.read_csv(f"{OUT}/u7_summary.csv").set_index(["quantity", "rho"]); O = pd.read_csv(f"{OUT}/u7_observed.csv").iloc[0]
    X = pd.read_csv(f"{OUT}/u7_second_axis_summary.csv"); X = X[X.population == "observed_marginals"].set_index(["quantity", "rho"])
    Xo = pd.read_csv(f"{OUT}/u7_second_axis_observed.csv").iloc[0]
    rhos = sorted(S.index.get_level_values("rho").unique())
    def line(label, obs, f):
        return f"{label} & {obs} & " + " & ".join(f(rho) for rho in rhos) + r" \\"
    r1 = lambda q: (lambda rho: pc(S.loc[(q, rho), "value"]))
    rows = [r"\multicolumn{" + str(2 + len(rhos)) + r"}{@{}l}{\emph{Retention rules, samples with two or more factors (\%)}} \\",
            line("Parallel analysis", int(O.k_pa), r1("rate_pa_ge2")), line("Minimum average partial", int(O.k_map), r1("rate_map_ge2")),
            line("BIC", int(O.k_bic), r1("rate_bic_ge2")), line("Held-out likelihood", int(O.k_cv), r1("rate_cv_ge2")),
            line("Loading rule of H3 at three forced factors", "met", r1("rate_d7_loading_rule_at_k3")),
            r"\addlinespace", r"\multicolumn{" + str(2 + len(rhos)) + r"}{@{}l}{\emph{Residual structure, median over samples}} \\",
            line("Second eigenvalue", f"{Xo.eig2:.2f}", lambda rho: f"{X.loc[('eig2', rho), 'p50']:.2f}"),
            line("Second dimension and skewness, $|r|$", f"{Xo.axis_skew:.2f}", lambda rho: f"{X.loc[('axis_skew', rho), 'p50']:.2f}"),
            line("Residuals and skewness difference, Spearman", f"${O.skew_corr:+.2f}$", lambda rho: f"${S.loc[('skew_corr_p50', rho), 'value']:+.2f}$"),
            line("Mean absolute residual correlation", f"{O.mean_abs_resid:.3f}", lambda rho: f"{S.loc[('mean_abs_resid_p50', rho), 'value']:.3f}"),
            line("$T$ of the block that leads in the data", s3(O.T_observed_top), lambda rho: s3(S.loc[("T_observed_top_p50", rho), "value"])),
            r"\addlinespace", r"\multicolumn{" + str(2 + len(rhos)) + r"}{@{}l}{\emph{Predictive contrasts under ridge, economic four, mean over samples (samples at or above the observed value, \%)}} \\"]
    for lab, name, key in (("Average $\\rightarrow$ one factor", "mean_to_f1", "dmse_c2"), ("One factor $\\rightarrow$ three factors", "f1_to_k3", "dmse_c4"), ("Average $\\rightarrow$ three factors", "mean_to_k3", "dmse_c5")):
        rows.append(line(lab, s3(O[key]), lambda rho, name=name: f"{s3(S.loc[(f'dmse_{name}_mean', rho), 'value'])} ({pc(S.loc[(f'p_dmse_{name}_ge_observed', rho), 'value'])})"))
    body = r"\begin{tabular}{@{}l" + "r" * (1 + len(rhos)) + "@{}}\n\\toprule\n & & \\multicolumn{" + str(len(rhos)) + "}{c}{Share $\\rho$ of the economic-specific factor} \\\\\n\\cmidrule(l){3-" + str(2 + len(rhos)) + "}\nQuantity & Data & " + " & ".join(f"{rho:.2f}" for rho in rhos) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("obsmarg", body)


def scale_pred():
    rows = []
    P = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); P = P[(P.rows == "Gc") & (P.learner == "ridge") & (P.target == "pooled") & (P.unit == "base_model") & (P.target_set == "economic5")].set_index(["dates", "scale", "contrast"]); H17 = {"identity": "reported", "logit": "logit", "rank": "rank", "normal": "normal"}
    def plan(how, scale, c):
        r = P.loc[(scale, H17[how], c)]; return float(r.dmse), float(r.ci_lo), float(r.ci_hi)
    for g, tset, nm in (("G96", "economic4", "four"), ("Gc", "economic5", "five")):
        rows.append(r"\multicolumn{4}{@{}l}{\emph{" + {"G96": "96 configurations", "Gc": "85 models, the unit of the plan"}[g] + f", economic {nm}" + r"}} \\")
        for how in HOWS:
            for scale in ("raw", "dateadj"):
                key = sckey(how, scale)
                vals = [plan(how, scale, c) if g == "Gc" else bb(g, key, c, tset) for c in ("mean->f1", "mean->k3", "mean->raw")]
                if all(v is None for v in vals):
                    continue
                lab = SCN[how] if scale == "raw" else r"\quad date-adjusted"
                rows.append(f"{lab} & " + " & ".join(cell(v) for v in vals) + r" \\")
        rows.append(r"\addlinespace")
    rows.append(r"\multicolumn{4}{@{}l}{\emph{96 configurations, other eight}} \\")
    for how in HOWS:
        for scale in ("raw", "dateadj"):
            key = sckey(how, scale); vals = [bb("G96", key, c, "nonecon8") for c in ("mean->f1", "mean->k3", "mean->raw")]
            if all(v is None for v in vals):
                continue
            lab = SCN[how] if scale == "raw" else r"\quad date-adjusted"
            rows.append(f"{lab} & " + " & ".join(cell(v) for v in vals) + r" \\")
    body = r"""\begin{tabular}{@{}llll@{}}
\toprule
Scale & One factor & Three factors & All eleven scores \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("scale_pred", body)


def trees_extra():
    LN = {"rf": "Random forest", "gbm": "Gradient boosting"}; rows = []
    CN = [("mean->f1", "Average $\\rightarrow$ one factor"), ("mean->k3", "Average $\\rightarrow$ three factors, pattern form"),
          ("mean->k3reg", "Average $\\rightarrow$ three factors, regression form"), ("f1->k3reg", "One factor $\\rightarrow$ three factors, regression form"),
          ("mean->raw", "Average $\\rightarrow$ all eleven scores"), ("f1->raw", "One factor $\\rightarrow$ all eleven scores")]
    for lr in ("rf", "gbm"):
        rows.append(r"\multicolumn{3}{@{}l}{\emph{" + LN[lr] + r"}} \\")
        for c, lab in CN:
            rows.append(f"{lab} & {cell(bb('G96', 'raw', c, 'economic4', learner=lr))} & {cell(bb('G96', 'raw', c, 'nonecon8', learner=lr))} \\\\")
        if lr == "rf":
            rows.append(r"\addlinespace")
    body = r"""\begin{tabular}{@{}lll@{}}
\toprule
Contrast & Economic four & Other eight \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("trees_extra", body)


def scale_diff():
    """Appendix: other scale minus reported scale, configurations and developers."""
    S = pd.read_csv(f"{OUT}/u10_structure_difference.csv"); S = S[S.grid == "G96"].set_index(["statistic", "scale", "unit"])
    P = pd.read_csv(f"{OUT}/u10_prediction_difference.csv"); P = P[P.contrast == "mean->f1"].set_index(["grid", "target_set", "scale", "unit"]); rows = []
    for st, lab, dg in (("eig1_share", "First eigenvalue, share of variance", 3), ("eig2", "Second eigenvalue", 2), ("axis_skew", "Second dimension and skewness, $|r|$", 2), ("T_economic4", "$T$ of the economic four", 3), ("share_economic4", "Share of blocks with $T$ at least as large", 2)):
        c = [S.loc[(st, h, "configuration")] for h in HOWS[1:]]; d = [S.loc[(st, h, "developer")] for h in HOWS[1:]]
        rows.append(f"{lab} & " + " & ".join(f"${x.difference:+.{dg}f}$ $[{x.ci_lo:+.{dg}f}, {x.ci_hi:+.{dg}f}]$" for x in c) + " \\\\"); rows.append(" & " + " & ".join(f"\\hfill $[{x.ci_lo:+.{dg}f}, {x.ci_hi:+.{dg}f}]$" for x in d) + " \\\\[2pt]")
    for g, ts, lab in (("G96", "economic4", "Gain of the one-factor score, economic four"),):
        c = [P.loc[(g, ts, h, "configuration")] for h in HOWS[1:]]; d = [P.loc[(g, ts, h, "developer")] for h in HOWS[1:]]       # stored as reported minus other, turned here
        rows.append(f"{lab} & " + " & ".join(f"${-x.difference:+.3f}$ $[{-x.ci_hi:+.3f}, {-x.ci_lo:+.3f}]$" for x in c) + " \\\\"); rows.append(" & " + " & ".join(f"\\hfill $[{-x.ci_hi:+.3f}, {-x.ci_lo:+.3f}]$" for x in d) + " \\\\[2pt]")
    D = pd.read_csv(f"{OUT}/u17_plan_unit_fall.csv"); D = D[(D.rows == "Gc") & (D.learner == "ridge") & (D.dates == "raw") & (D.contrast == "mean->f1") & (D.target_set == "economic5")].set_index(["scale", "unit"])
    rows.append("The same in the plan's test, 85 base models & " + " & ".join(f"${-x.difference:+.3f}$ $[{-x.ci_hi:+.3f}, {-x.ci_lo:+.3f}]$" for x in (D.loc[(h, "base_model")] for h in HOWS[1:])) + " \\\\"); rows.append(" & " + " & ".join(f"\\hfill $[{-x.ci_hi:+.3f}, {-x.ci_lo:+.3f}]$" for x in (D.loc[(h, "developer")] for h in HOWS[1:])) + " \\\\")
    write("scale_diff", r"""\begin{tabular}{@{}llll@{}}
\toprule
Quantity & Logits & Ranks & Normal scores \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def pv(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def main():
    done = []
    for f, need in ((scale_rules, ["u5_transforms_rules.csv"]),
                    (scale_block, ["u5_block.csv", "u5_block_bootstrap.csv"]), (scale_pairs, ["u5_block_pairs.csv"]), (scale_shape, ["u5_axis.csv", "u5_skew.csv"]),
                    (cal_block, ["u6_block_summary.csv", "u6b_block_summary.csv"]), (obsmarg, ["u7_summary.csv", "u7_second_axis_summary.csv"]),
                    (scale_diff, ["u10_structure_difference.csv", "u10_prediction_difference.csv", "u17_plan_unit_fall.csv"]), (scale_pred, ["bigB_all.csv"]), (trees_extra, ["bigB_all.csv", "oof_trees_G96_extra.csv.gz"])):
        if all(os.path.exists(f"{OUT}/{n}") for n in need):
            f(); done.append(f.__name__)
    return done
