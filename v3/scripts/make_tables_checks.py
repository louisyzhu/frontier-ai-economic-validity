"""LaTeX tables for the follow-ups U14 to U23, and the main-text tables that rest on them.

Called from make_tables.main() after make_tables_scale. Each function writes one .tex file straight from the result
tables. No value is typed by hand.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, sys, numpy as np, pandas as pd
import v3core as vc
from make_tables import write, NAME, OUT
from make_tables_scale import bb, s3, ci, pv

SC = ["reported", "logit", "rank", "normal"]; LAB = {"reported": "Reported scale", "logit": "Logits", "rank": "Ranks", "normal": "Normal scores"}; U5 = {"reported": "identity", "logit": "logit", "rank": "rank", "normal": "normal"}
FRONTIER = [("AA-96 (main grid)", "Artificial Analysis, twelve benchmarks"), ("AA-409", "Artificial Analysis, nine benchmarks"), ("Epoch benchmark table", "Epoch AI")]
OTHER = [("HELM (Burnell et al.), complete tasks", "HELM, as in Burnell et al."), ("Open LLM Leaderboard v2", "Open LLM Leaderboard v2"), ("Desai et al., all columns", "Desai et al., all complete columns"), ("Desai et al., capability tests", "Desai et al., capability tests")]
p0 = lambda x: f"{100 * x:.0f}"; n2 = lambda x: f"{x:.2f}"; big = lambda n: f"{int(n):,}".replace(",", "{,}")


def rate(x):
    return "0" if x == 0 else ("100" if x == 1 else (f"{100 * x:.1f}" if x < 0.0995 or x > 0.995 else f"{100 * x:.0f}"))


def trio(r, f):
    return f"{f(r.ref_p50)} [{f(r.ref_p05)}, {f(r.ref_p95)}]"


def tab(spec, head, rows):
    return "\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def reference():
    """One reference per table, scale and statistic: U15 for the main table, U18 for the others."""
    R = pd.read_csv(f"{OUT}/u18_reference.csv"); X = pd.read_csv(f"{OUT}/u15_reference.csv").assign(dataset="AA-96 (main grid)"); R = R[R.dataset != "AA-96 (main grid)"]
    return pd.concat([X, R], ignore_index=True).set_index(["dataset", "scale", "statistic"]).sort_index()


def scale():
    """Main text and appendix: what each scale returns, unadjusted and date-adjusted."""
    Ru = pd.read_csv(f"{OUT}/u5_transforms_rules.csv").set_index(["grid", "transform", "scale"]); Bk = pd.read_csv(f"{OUT}/u5_block.csv").set_index(["grid", "transform", "scale"]); Sh = pd.read_csv(f"{OUT}/u5_shape.csv").set_index(["grid", "transform", "scale"])
    P = pd.read_csv(f"{OUT}/u12_parabola_scales.csv").set_index(["grid", "scale", "date"]).r2; A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv")
    A = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.contrast == "mean->f1") & (A.target_set == "economic5") & (A.target == "pooled") & (A.unit == "base_model")].set_index(["dates", "scale"]); L = L[(L.rows == "Gc") & (L.learner == "ridge") & (L.unit == "base_model")].set_index(["dates", "scale"])
    head = r""" & \multicolumn{2}{c}{Eigenvalues} & \multicolumn{3}{c}{Factors kept by} & Curve & Rank of the & \multicolumn{2}{c}{Gain of the one-factor score (H4)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){9-10}
Scale & first (\%) & second & PA & MAP & BIC & (\%) & economic four & $\dmse$ [95\% interval] & above zero \\"""
    for dt, name in (("raw", "scale"), ("dateadj", "scale_adj")):
        rows = []
        for h in SC:
            r, b, a, m = Ru.loc[("G96", U5[h], dt)], Bk.loc[("G96", U5[h], dt)], A.loc[(dt, h)], L.loc[(dt, h)]
            rows.append(f"{LAB[h]} & {p0(r.eig1_share)} & {r.eig2:.2f} & {int(r.k_pa)} & {int(r.k_map)} & {int(r.k_bic)} & {p0(P[('G96', h, dt)])} & {int(b.rank_m4)} & {s3(a.dmse)} {ci(a.ci_lo, a.ci_hi)} & {int(m.members_above_zero)} of 5 \\\\")
        write(name, tab(r"@{}lrrcccrrlc@{}", head, rows))


def checks():
    """Main text: the two checks on six score tables."""
    R = reference(); K = pd.read_csv(f"{OUT}/u14_rules.csv").set_index(["dataset", "scale"]); rows = []
    for title, group in (("Current leaderboards", FRONTIER), ("Other score tables", OTHER[:3])):
        rows.append(r"\multicolumn{9}{@{}l}{\emph{" + title + r"}} \\")
        for d, lab in group:
            k = K.loc[(d, "reported")]; a, b = R.loc[(d, "reported", "eig2")], R.loc[(d, "normal", "eig2")]; c, e = R.loc[(d, "reported", "parabola")], R.loc[(d, "normal", "parabola")]; ok = a.observed > a.ref_p95 and b.observed > b.ref_p95
            f = lambda q: f"\\textbf{{{q.observed:.2f}}}" if q.observed > q.ref_p95 else f"{q.observed:.2f}"
            rows.append(f"{lab.replace(', all complete columns', '')} & {big(k.n)} & {int(k.p)} & {f(a)} & {a.ref_p95:.2f} & {f(b)} & {b.ref_p95:.2f} & {p0(c.observed)}, {p0(e.observed)} & {'stands' if ok else 'undecided'} \\\\")
        if title.startswith("Current"):
            rows.append(r"\addlinespace[2pt]")
    head = r""" & & & \multicolumn{4}{c}{Second eigenvalue} & Curve (\%), & Second \\
\cmidrule(lr){4-7}
 & & & \multicolumn{2}{c}{reported scale} & \multicolumn{2}{c}{normal scores} & reported, & dimension \\
Score table & Models & Benchmarks & data & limit & data & limit & normal & \\"""
    write("checks", tab(r"@{}lrrrrrrrl@{}", head, rows))


def curve():
    """Appendix: the curve on four scales, with intervals, the reference, two further sets of rows and the date-adjusted scores."""
    A = pd.read_csv(f"{OUT}/u12_parabola_scales.csv").set_index(["grid", "scale", "date"]).r2; B = pd.read_csv(f"{OUT}/u12_parabola_bootstrap.csv"); B = B[(B.grid == "G96") & (B.quantity == "share")].set_index(["scale", "unit"]); R = pd.read_csv(f"{OUT}/u25_main_table.csv").set_index(["scale", "statistic"]); H = pd.read_csv(f"{OUT}/u16_plan.csv").query("rows == 'Gc'").set_index("quantity").value
    C = pd.read_csv(f"{OUT}/u13_calendar_reference.csv"); C = C[C.date == "dateadj"].set_index(["scale", "statistic"]); rows = []
    for h in SC:
        b, d, r, p, q = B.loc[(h, "configuration")], B.loc[(h, "developer")], R.loc[(h, "curve")], C.loc[(h, "parabola")], C.loc[(h, "parabola_unadj")]
        rows.append(f"{LAB[h]} & {p0(A[('G96', h, 'raw')])} & [{p0(b.ci_lo)}, {p0(b.ci_hi)}] & [{p0(d.ci_lo)}, {p0(d.ci_hi)}] & {trio(r, p0)} & {H[f'parabola share, {h}']:.0f} & {p0(A[('D409', h, 'raw')])} & {p0(p.observed)} & {trio(p, p0)} & {p0(q.observed)} & {trio(q, p0)} \\\\")
    head = r""" & \multicolumn{6}{c}{Unadjusted scores} & \multicolumn{4}{c}{Date-adjusted second dimension} \\
\cmidrule(lr){2-7}\cmidrule(l){8-11}
 & \multicolumn{4}{c}{96 configurations} & 85 & 409 con- & \multicolumn{2}{c}{on the adjusted first} & \multicolumn{2}{c}{on the unadjusted first} \\
\cmidrule(lr){2-5}\cmidrule(lr){8-9}\cmidrule(l){10-11}
Scale & data & configurations & developers & one ability & models & figurations & data & one ability & data & one ability \\"""
    write("curve", tab("@{}lrlllrrrlrl@{}", head, rows))


def loo():
    B = pd.read_csv(f"{OUT}/u14_battery.csv"); B = B[B.grid == "G96"].set_index(["dropped", "scale", "statistic"]); sk = pd.read_csv(f"{OUT}/u5_skew.csv"); sk = sk[sk.grid == "G96"].set_index("benchmark").skewness.sort_values(); rows = []
    for d in ["none", *sk.index, "ten strongest configurations", "ten weakest configurations"]:
        lab = {"none": "Nothing"}.get(d, NAME.get(d, d.capitalize())); a, c, e, g = (B.loc[(d, "reported", s)] for s in ("parabola", "eig2", "axis_skew", "parabola")); m = B.loc[(d, "normal", "parabola")]
        rows.append(f"{lab} & {p0(a.observed)} & {trio(a, p0)} & {c.observed:.2f} & {trio(c, n2)} & {e.observed:.2f} & {trio(e, n2)} & {p0(m.observed)} & {trio(m, p0)} \\\\")
        if d in ("none", sk.index[-1]):
            rows.append(r"\addlinespace[2pt]")
    head = r""" & \multicolumn{6}{c}{Reported scale} & \multicolumn{2}{c}{Normal scores} \\
\cmidrule(lr){2-7}\cmidrule(l){8-9}
 & \multicolumn{2}{c}{Curve (\%)} & \multicolumn{2}{c}{Second eigenvalue} & \multicolumn{2}{c}{Second dimension and skewness, $|r|$} & \multicolumn{2}{c}{Curve (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Left out & data & one dimension & data & one dimension & data & one dimension & data & one dimension \\"""
    write("loo", tab("@{}lrlrlrlrl@{}", head, rows))


def plan_unit():
    H = pd.read_csv(f"{OUT}/u16_plan.csv"); M4 = H[H.quantity.str.startswith("H4 members") & (H.unit != "developer")].set_index(["rows", "quantity"]).value; H = H[H.unit.isna() | (H.unit == "configuration")]; V = H.pivot_table(index="quantity", columns="rows", values="value", aggfunc="first"); lo = H.pivot_table(index="quantity", columns="rows", values="ci_lo", aggfunc="first"); hi = H.pivot_table(index="quantity", columns="rows", values="ci_hi", aggfunc="first")
    A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); A = A[(A.learner == "ridge") & (A.dates == "raw") & (A.contrast == "mean->f1") & (A.target_set == "economic5") & (A.target == "pooled") & (A.unit == "base_model")].set_index(["rows", "scale"]); G = ("G89", "G86", "Gc"); rows = []
    N = pd.read_csv(f"{OUT}/u16_rows.csv").set_index("rows"); rows.append("Rows & " + " & ".join(str(int(N.loc[g, "n"])) for g in G) + r" \\"); rows.append("Rows with a filled score & " + " & ".join(str(int(N.loc[g, "rows_with_borrowed_scores"])) for g in G) + r" \\"); rows.append("Models counted twice & " + " & ".join("1" if isinstance(N.loc[g, "counted_twice"], str) and N.loc[g, "counted_twice"] else "0" for g in G) + r" \\"); rows.append(r"\addlinespace[2pt]")
    line = lambda lab, q, f: rows.append(f"{lab} & " + " & ".join(f(V.loc[q, g]) for g in G) + r" \\"); three = lambda lab, q: rows.append(f"{lab} & " + " & ".join(", ".join(f"{V.loc[q.format(h), g]:.0f}" for h in ("reported", "rank", "normal")) for g in G) + r" \\")
    line(r"H1, share of the first of three factors (\%)", "H1 share at three factors, raw", lambda x: f"{x:.1f}"); line(r"H2(i), $\Rsq$ of the one-factor score on date", "H2(i) R2 of the one-factor score on release date", n2); line("H2(ii), fall of that share (points)", "H2(ii) drop, lowest discrepancy", lambda x: f"{x:.1f}")
    rows.append(r"\quad from one start, with its interval & " + " & ".join(f"{V.loc['H2(ii) drop, single start', g]:.1f} $[{lo.loc['H2(ii) drop, single start', g]:+.1f}, {hi.loc['H2(ii) drop, single start', g]:+.1f}]$" for g in G) + r" \\")
    line("Factors kept by parallel analysis", "factors by parallel analysis, raw", lambda x: f"{x:.0f}"); three(r"Curve share (\%)", "parabola share, {}"); three("Place of the economic four", "rank of the economic four of 495, {}, raw"); three(r"\quad after date adjustment", "rank of the economic four of 495, {}, dateadj"); rows.append(r"\addlinespace[2pt]")
    Z = pd.read_csv(f"{OUT}/bigB_all.csv"); L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv"); L = L[(L.learner == "ridge") & (L.dates == "raw") & (L.unit == "base_model")].set_index(["rows", "scale"]).members_above_zero; key = {"reported": "raw", "logit": "logit", "rank": "rank", "normal": "normal"}
    for h in SC:
        c = [None if (v := bb("G89", key[h], "mean->f1", "economic5")) is None else v]; m89 = int(M4.loc[("G89", f"H4 members above zero of five, {h}, ridge")])
        cells = [f"{s3(c[0][0])} {ci(c[0][1], c[0][2])}, {m89} of 5"] + [f"{s3(A.loc[(g, h)].dmse)} {ci(A.loc[(g, h)].ci_lo, A.loc[(g, h)].ci_hi)}, {int(L.loc[(g, h)])} of 5" for g in ("G86", "Gc")]; rows.append(f"H4, gain, {LAB[h][0].lower() + LAB[h][1:]} & " + " & ".join(cells) + r" \\")
    write("plan_unit", tab("@{}llll@{}", r"Quantity & Earlier rows & Without the filled rows & Corrected rows \\", rows))


def one_dim():
    R = pd.read_csv(f"{OUT}/u15_reference.csv").set_index(["statistic", "scale"]); K = pd.read_csv(f"{OUT}/u15_bic.csv").set_index("scale"); rows = []
    ST = [("eig1_share", r"First eigenvalue (\% of variance)", lambda x: f"{100 * x:.1f}"), ("eig2", "Second eigenvalue", n2), ("parabola", r"Curve (\%)", p0), ("axis_skew", "Second dimension and skewness, $|r|$", n2), ("mean_abs_residual", "Mean absolute residual correlation", lambda x: f"{x:.3f}"), ("chi2_one_factor", r"$\chi^{2}$ of one factor (54 df)", lambda x: f"{x:.0f}")]
    for s, lab, f in ST:
        rows.append(f"{lab} & " + " & ".join(f"{f(R.loc[(s, h)].observed)} & {trio(R.loc[(s, h)], f)}" for h in SC) + r" \\"); rows.append(r"\quad samples that reach the data (\%) & " + " & ".join(f" & {rate(R.loc[(s, h)].share_of_samples_at_least)}" for h in SC) + r" \\")
    rows.append("Factors by the BIC, and samples with two or more (\\%) & " + " & ".join(f"{int(K.loc[h].k_bic_observed)} & {rate(K.loc[h].share_two_or_more)}" for h in SC) + r" \\")
    head = " & " + " & ".join(r"\multicolumn{2}{c}{" + LAB[h] + "}" for h in SC) + r" \\" + "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}" + "\nQuantity & " + " & ".join("data & one dimension" for _ in SC) + r" \\"
    write("one_dim", tab("@{}lrlrlrlrl@{}", head, rows))


def one_dim_variants():
    V = pd.read_csv(f"{OUT}/u15_variants.csv").set_index(["variant", "statistic"]); rows = []
    LV = [("main", "Normal ability, loadings of the normal scores"), ("calibrated", "The same with less noise, first eigenvalue matched"), ("t10", "Heavier tails, $t$ copula with 10 degrees of freedom"), ("t5", "$t$ copula with 5 degrees of freedom"), ("t3", "$t$ copula with 3 degrees of freedom"), ("t3 calibrated", "$t$ copula with 3 degrees of freedom, first eigenvalue matched")]
    ST = [("eig1_share", p0), ("eig2", n2), ("parabola", p0), ("axis_skew", n2)]; rows.append("Data & " + " & ".join(f"{f(V.loc[('main', s)].observed)} & " for s, f in ST) + r" \\"); rows.append(r"\addlinespace[2pt]")
    for v, lab in LV:
        rows.append(f"{lab} & " + " & ".join(f"{trio(V.loc[(v, s)], f)} & {rate(V.loc[(v, s)].share_of_samples_at_least)}" for s, f in ST) + r" \\")
    head = r""" & \multicolumn{2}{c}{First eigenvalue (\%)} & \multicolumn{2}{c}{Second eigenvalue} & \multicolumn{2}{c}{Curve (\%)} & \multicolumn{2}{c}{$|r|$ with skewness} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Reference & median [90\%] & reach & median [90\%] & reach & median [90\%] & reach & median [90\%] & reach \\"""
    write("one_dim_variants", tab("@{}llrlrlrlr@{}", head, rows))


def two_abilities():
    A = pd.read_csv(f"{OUT}/u19_two_abilities.csv").set_index(["r", "statistic"]); O = pd.read_csv(f"{OUT}/u19_own_variance.csv").set_index("r"); q = lambda r, s, f: f"{f(A.loc[(r, s)].p50)} [{f(A.loc[(r, s)].p05)}, {f(A.loc[(r, s)].p95)}]"; o = lambda s, f: f(A.loc[(1.0, s)].observed); rows = []
    rows.append(f"Data & & {o('parabola_reported', p0)} & {o('parabola_normal', p0)} & {o('eig2_reported', n2)} & {o('eig2_normal', n2)} & & & \\\\"); rows.append(r"\addlinespace[2pt]")
    for r in O.index:
        rows.append(f"{r:.2f} & {p0(O.loc[r].own_variance_advanced)} & {q(r, 'parabola_reported', p0)} & {q(r, 'parabola_normal', p0)} & {q(r, 'eig2_reported', n2)} & {q(r, 'eig2_normal', n2)} & {rate(A.loc[(r, 'eig2_normal_above_reference')].rate)} & {rate(A.loc[(r, 'k_bic_normal')].rate)} & {rate(A.loc[(r, 'rule_in_full')].rate)} \\\\")
    head = r"""Correlation of & Own & \multicolumn{2}{c}{Curve (\%)} & \multicolumn{2}{c}{Second eigenvalue} & \multicolumn{3}{c}{Tables (\%) on normal scores, and in full} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}
the abilities & variance (\%) & reported & normal & reported & normal & above the limit & BIC keeps two & prediction holds \\"""
    write("two_abilities", tab("@{}lrllllrrr@{}", head, rows))


def fitted():
    A = pd.read_csv(f"{OUT}/u23_fitted_abilities.csv").set_index(["r", "statistic"]); X = pd.read_csv(f"{OUT}/u19_two_abilities.csv").set_index(["r", "statistic"]); q = lambda r, s, f: f"{f(A.loc[(r, s)].p50)} [{f(A.loc[(r, s)].p05)}, {f(A.loc[(r, s)].p95)}]"; o = lambda s, f: f(X.loc[(1.0, s)].observed); rows = []
    rows.append(f"Data & & {o('parabola_reported', p0)} & {o('parabola_normal', p0)} & {o('eig2_reported', n2)} & {o('eig2_normal', n2)} & \\\\"); rows.append(r"\addlinespace[2pt]")
    for r in sorted(A.index.get_level_values("r").unique(), reverse=True):
        rows.append(f"{r:.2f} & {A.loc[(r, 'eig2_normal')].rms_residual:.3f} & {q(r, 'parabola_reported', p0)} & {q(r, 'parabola_normal', p0)} & {q(r, 'eig2_reported', n2)} & {q(r, 'eig2_normal', n2)} & {rate(A.loc[(r, 'eig2_normal_above_reference')].rate)} \\\\")
    head = r"""Correlation of & Misfit of the & \multicolumn{2}{c}{Curve (\%)} & \multicolumn{2}{c}{Second eigenvalue} & Above the limit on \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
the abilities & correlations & reported & normal & reported & normal & normal scores (\%) \\"""
    write("fitted", tab("@{}lrllllr@{}", head, rows))


def replication():
    """The rule written in advance, and the counts of three retention rules, on every table."""
    S = pd.read_csv(f"{OUT}/u8_replication.csv").set_index("dataset"); R = reference(); K = pd.read_csv(f"{OUT}/u14_rules.csv").set_index(["dataset", "scale"]); D = pd.read_csv(f"{OUT}/u18_rule.csv").set_index("dataset"); a_, b_ = [], []
    for d, lab in FRONTIER + OTHER:
        r = S.loc[d]; q, m = R.loc[(d, "reported", "axis_skew")], R.loc[(d, "normal", "axis_skew")]; c1, c2 = r.p_reported <= 0.05, m.observed < q.observed; c3 = bool(D.loc[d, "condition_c_10000_samples"]); out = "found here" if d.startswith("AA-96") else ("in full" if c1 and c2 and c3 else ("in part" if c1 and c2 else "no"))
        a_.append(f"{lab} & ${r.skew_min:+.1f}$ to ${r.skew_max:+.1f}$ & {q.observed:.2f} & {pv(r.p_reported)} & {m.observed:.2f} & {trio(q, n2)} & {out} \\\\")
        c = []
        for st, f in (("eig2", n2), ("parabola", p0)):
            for h in ("reported", "normal"):
                x = R.loc[(d, h, st)]; c.append(f"{f(x.observed)} & {trio(x, f)}")
        k = lambda col: ", ".join("--" if K.loc[(d, h)][col] != K.loc[(d, h)][col] else str(int(K.loc[(d, h)][col])) for h in ("reported", "rank", "normal"))
        b_.append((f"{lab} & " + " & ".join(c) + r" \\", f"{lab} & {big(K.loc[(d, 'reported')].n)} & {int(K.loc[(d, 'reported')].p)} & {k('k_pa')} & {k('k_map')} & {k('k_bic')} \\\\"))
    write("replication", tab("@{}llrrrll@{}", r""" & Skewness & \multicolumn{4}{c}{Second dimension and skewness, $|r|$} & Prediction \\
\cmidrule(lr){3-6}
Score table & (range) & reported & $p$ & normal & one ability & holds \\""", a_))
    write("replication_checks", tab("@{}lrlrlrlrl@{}", r""" & \multicolumn{4}{c}{Second eigenvalue} & \multicolumn{4}{c}{Curve (\%)} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
 & \multicolumn{2}{c}{reported scale} & \multicolumn{2}{c}{normal scores} & \multicolumn{2}{c}{reported scale} & \multicolumn{2}{c}{normal scores} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Score table & data & one dimension & data & one dimension & data & one dimension & data & one dimension \\""", [x[0] for x in b_]))
    write("replication_counts", tab("@{}lrrccc@{}", r""" & & & \multicolumn{3}{c}{Factors kept on the reported scale, ranks and normal scores by} \\
\cmidrule(l){4-6}
Score table & Models & Benchmarks & parallel analysis & minimum average partial & BIC \\""", [x[1] for x in b_]))


def rotation():
    R = pd.read_csv(f"{OUT}/u21_rotation.csv"); R = R[R.normalisation == "Kaiser"]; L = pd.read_csv(f"{OUT}/u21_rotation_loadings.csv"); L = L[(L.normalisation == "Kaiser") & (L.dates == "raw") & (L.minimum == 1)]; rows = []
    for dt, title in (("raw", "Unadjusted scores"), ("dateadj", "Date-adjusted scores")):
        rows.append(r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\")
        for h in SC:
            for i, r in enumerate(R[(R.dates == dt) & (R["scale"] == h)].itertuples()):
                g = int(r.on_gpqa_factor); rows.append(f"{LAB[h] if i == 0 else ''} & {r.criterion:.3f} & {r.factor_correlation:.2f} & {g} and {12 - g} & {'one factor' if r.gpqa_and_critpt_together else 'different factors'} & {'yes' if r.boundary else 'no'} \\\\")
        if dt == "raw":
            rows.append(r"\addlinespace[2pt]")
    write("rotation", tab("@{}lrrlll@{}", r"""Scale & Criterion & Factor correlation & Benchmarks per factor & GPQA Diamond and CritPt on & Boundary \\""", rows))
    sk = pd.read_csv(f"{OUT}/u5_skew.csv"); sk = sk[sk.grid == "G96"].set_index("benchmark").skewness.sort_values(); W = L.set_index(["scale", "benchmark"]); bd = R[(R.dates == "raw") & (R.minimum == 1)].set_index("scale").boundary; rows = []
    for b in sk.index:
        nm = f"\\textbf{{{NAME[b]}}}" if b in vc.ECON4 else NAME[b]; rows.append(f"{nm} & ${sk[b]:+.2f}$ & " + " & ".join(f"${W.loc[(h, b)].factor_A:.2f}$ & ${W.loc[(h, b)].factor_B:.2f}$" for h in SC) + r" \\")
    head = " & & " + " & ".join(r"\multicolumn{2}{c}{" + LAB[h] + (r"$^{\ast}$" if bd[h] else "") + "}" for h in SC) + r" \\" + "\n" + r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}" + "\nBenchmark & Skewness & " + " & ".join("A & B" for _ in SC) + r" \\"
    write("scale_loadings", tab("@{}lrrrrrrrrr@{}", head, rows))


def bent():
    W = pd.read_csv(f"{OUT}/u14_bent_targets.csv"); W = W[W.unit == "configuration"].set_index(["contrast", "targets"]); M = pd.read_csv(f"{OUT}/u9_metrics.csv"); M = M[(M.grid == "G96") & (M["scale"] == "raw")].set_index("target"); rows = []; g = lambda c, t: f"{s3(-W.loc[(c, t)].dmse if c.startswith('k3') else W.loc[(c, t)].dmse)} {ci(-W.loc[(c, t)].ci_hi, -W.loc[(c, t)].ci_lo) if c.startswith('k3') else ci(W.loc[(c, t)].ci_lo, W.loc[(c, t)].ci_hi)}"
    for t in ["critpt", "gpqa", "ifbench", "lcr", "hle", "tau2", "scicode", "terminalbenchHard", "omniscience", "gdpval_elo", "terminalbenchV21", "tauBanking"]:
        rows.append(f"{NAME[t]} & {M.loc[t].r2_line:.2f} & {M.loc[t].r2_bent:.2f} & {g('mean->bent', t)} & {g('k3->bent', t)} \\\\")
    rows.append(r"\addlinespace[2pt]")
    for t, lab in (("economic four", "Economic four"), ("other eight", "Other eight"), ("other eight without CritPt", "Other eight without CritPt")):
        rows.append(f"{lab} & & & {g('mean->bent', t)} & {g('k3->bent', t)} \\\\")
    write("bent", tab("@{}lrrll@{}", r""" & \multicolumn{2}{c}{Held-out $\Rsq$ of the average} & \multicolumn{2}{c}{$\dmse$ with 95\% interval} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Target & straight line & curve & line $\rightarrow$ curve & curve $\rightarrow$ three factors \\""", rows))


def h4_learners():
    """Appendix: the plan's test of H4 on the reported scale, by learner, on the repaired rows."""
    A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); A = A[(A.rows == "Gc") & (A.dates == "raw") & (A["scale"] == "reported") & (A.contrast == "mean->f1") & (A.target_set == "economic5") & (A.target == "pooled")]; L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv"); L = L[(L.rows == "Gc") & (L.dates == "raw") & (L["scale"] == "reported")].set_index(["learner", "unit"]); Z = pd.read_csv(f"{OUT}/u20_trees_repaired.csv"); rows = []
    for ln, lab in (("ridge", "Ridge regression"), ("elasticnet", "Elastic net"), ("rf", "Random forest"), ("gbm", "Gradient boosting")):
        d = (A if ln in ("ridge", "elasticnet") else Z[Z.target == "pooled"]); d = d[d.learner == ln].set_index("unit"); b, v = d.loc["base_model"], d.loc["developer"]
        m = int(L.loc[(ln, "base_model")].members_above_zero) if ln in ("ridge", "elasticnet") else int((Z[(Z.learner == ln) & (Z.target != "pooled") & (Z.unit == "base_model")].ci_lo > 0).sum())
        rows.append(f"{lab} & {s3(b.dmse)} & {ci(b.ci_lo, b.ci_hi)} & {ci(v.ci_lo, v.ci_hi)} & {m} of 5 & {'met' if b.ci_lo > 0 and m >= 3 else 'not met'} \\\\")
    write("h4_learners", tab("@{}lrllcl@{}", r"Learner & Gain & Interval over models & Interval over developers & Above zero & Rule of H4 \\", rows))


def h4_targets():
    """Appendix: the plan's test of H4 by benchmark and scale, 85 base models, ridge."""
    A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); A = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.dates == "raw") & (A.contrast == "mean->f1") & (A.unit == "base_model")]; S = A[A.target_set == "single"].set_index(["target", "scale"]); Q = A[A.target_set == "economic5"].set_index("scale"); rows = []
    for t in ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2", "terminalbenchHard"]:
        rows.append(f"{NAME[t]} & " + " & ".join(f"{s3(S.loc[(t, h)].dmse)} {ci(S.loc[(t, h)].ci_lo, S.loc[(t, h)].ci_hi)}" for h in SC) + r" \\")
    rows.append(r"\addlinespace[2pt]"); rows.append("All five & " + " & ".join(f"{s3(Q.loc[h].dmse)} {ci(Q.loc[h].ci_lo, Q.loc[h].ci_hi)}" for h in SC) + r" \\")
    write("h4_targets", tab("@{}lllll@{}", "Benchmark & " + " & ".join(LAB[h] for h in SC) + r" \\", rows))


def learners():
    """Appendix: gains over the average on the reported scale, by form of the predictors and learner, 96 configurations."""
    F = [("mean->f1", "One-factor score"), ("mean->k3", "Three-factor scores"), ("mean->k3reg", "\\quad in regression form"), ("mean->raw", "All eleven scores")]; rows = []
    for ln, lab in (("ridge", "Ridge regression"), ("elasticnet", "Elastic net"), ("rf", "Random forest"), ("gbm", "Gradient boosting")):
        rows.append(r"\multicolumn{6}{@{}l}{\emph{" + lab + r"}} \\")
        for c, form in F:
            e, v, o = bb("G96", "raw", c, "economic4", learner=ln), bb("G96", "raw", c, "economic4", unit="developer", learner=ln), bb("G96", "raw", c, "nonecon8", learner=ln)
            rows.append(f"{form} & {s3(e[0])} & {ci(e[1], e[2])} & {ci(v[1], v[2])} & {s3(o[0])} & {ci(o[1], o[2])} \\\\")
        if ln != "gbm":
            rows.append(r"\addlinespace[2pt]")
    write("learners", tab("@{}lrllrl@{}", r""" & \multicolumn{3}{c}{Economic four} & \multicolumn{2}{c}{Other eight} \\
\cmidrule(lr){2-4}\cmidrule(l){5-6}
Form of the predictors & gain & configurations & developers & gain & configurations \\""", rows))


def main():
    done = []
    for f in (scale, checks, curve, loo, plan_unit, one_dim, one_dim_variants, two_abilities, replication, rotation, bent, h4_learners, h4_targets, learners):
        f(); done.append(f.__name__)
    if os.path.exists(f"{OUT}/u23_fitted_abilities.csv"):
        fitted(); done.append("fitted")
    return done


if __name__ == "__main__":
    print(main())
