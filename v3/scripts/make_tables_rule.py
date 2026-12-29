"""LaTeX tables that rest on the follow-ups U24 to U29, and the main-text tables after the second round of reviews.

Called from make_tables.main() after make_tables_checks. Where a table of the same name exists, this module replaces it.
Each function writes one .tex file straight from the result tables. No value is typed by hand.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, sys, numpy as np, pandas as pd
import v3core as vc
from make_tables import write, NAME, OUT
from make_tables_scale import bb, s3, ci
from make_tables_checks import LAB, U5, FRONTIER, OTHER, p0, n2, big, rate, trio, tab, reference
SC = ["reported", "rank", "normal", "logit"]; MAIN = "AA-96 (main grid)"; n3 = lambda x: f"{x:.3f}"; TWO = ("reported", "rank"); sg = lambda x: f"${x:.2f}$" if x < 0 else f"{x:.2f}"
TASKS = {"TruthfulQA_EM": "TruthfulQA", "BBQ_EM": "BBQ", "GSM8K_EM": "GSM8K", "Synthetic_reasoning_(natural_language)_F1": "Synthetic reasoning, language", "MATH_Equivalent": "MATH", "CivilComments_EM": "CivilComments", "Synthetic_reasoning_(abstract_symbols)_EM": "Synthetic reasoning, symbols", "MMLU_EM": "MMLU", "LegalSupport_EM": "LegalSupport", "LSAT_EM": "LSAT", "bAbI_EM": "bAbI", "QuAC_F1": "QuAC", "RAFT_EM": "RAFT", "Dyck_EM": "Dyck", "WikiFact_EM": "WikiFact", "NaturalQuestions_(closed-book)_F1": "NaturalQuestions", "BoolQ_EM": "BoolQ", "OpenbookQA_EM": "OpenbookQA", "The_Pile_BPB": "The Pile", "CNN/DailyMail_ROUGE-2": "CNN/DailyMail", "TwitterAAE_BPB": "TwitterAAE", "ICE_BPB": "ICE", "HellaSwag_EM": "HellaSwag", "NarrativeQA_F1": "NarrativeQA", "XSUM_ROUGE-2": "XSUM", "BLiMP_EM": "BLiMP", "IMDB_EM": "IMDB"}
EPO = {"ARC-AGI": "ARC-AGI", "FrontierMath-Tier-4-v2-Private": "FrontierMath, tier 4", "FrontierMath-Tiers-1-3-v2-Private": "FrontierMath, tiers 1 to 3", "GPQA diamond": "GPQA Diamond"}


def stats25():
    A = pd.read_csv(f"{OUT}/u25_statistics.csv"); M = pd.read_csv(f"{OUT}/u25_main_table.csv").assign(dataset=MAIN); return pd.concat([M, A[A.dataset != MAIN]], ignore_index=True).set_index(["dataset", "scale", "statistic"]).sort_index()


def scale():
    """Main text and appendix: what each scale returns, unadjusted and date-adjusted."""
    Ru = pd.read_csv(f"{OUT}/u5_transforms_rules.csv").set_index(["grid", "transform", "scale"]); Bk = pd.read_csv(f"{OUT}/u5_block.csv").set_index(["grid", "transform", "scale"]); P = pd.read_csv(f"{OUT}/u12_parabola_scales.csv").set_index(["grid", "scale", "date"]).r2; A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv")
    A = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.contrast == "mean->f1") & (A.target_set == "economic5") & (A.target == "pooled") & (A.unit == "base_model")].set_index(["dates", "scale"]); L = L[(L.rows == "Gc") & (L.learner == "ridge") & (L.unit == "base_model")].set_index(["dates", "scale"])
    head = r""" & \multicolumn{2}{c}{Share of variance (\%)} & \multicolumn{3}{c}{Factors kept by} & Curve & Place of the & \multicolumn{2}{c}{Gain of the one-factor score (H4)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){9-10}
Scale & first & second & PA & MAP & BIC & share (\%) & economic four & $\dmse$ [95\% interval] & above zero \\"""
    for dt, name in (("raw", "scale"), ("dateadj", "scale_adj")):
        rows = []
        for h in SC:
            r, b, a, m = Ru.loc[("G96", U5[h], dt)], Bk.loc[("G96", U5[h], dt)], A.loc[(dt, h)], L.loc[(dt, h)]
            rows.append(f"{LAB[h]} & {p0(r.eig1_share)} & {100 * r.eig2 / 12:.1f} & {int(r.k_pa)} & {int(r.k_map)} & {int(r.k_bic)} & {p0(P[('G96', h, dt)])} & {int(b.rank_m4)} & {s3(a.dmse)} {ci(a.ci_lo, a.ci_hi)} & {int(m.members_above_zero)} of 5 \\\\")
        if dt == "dateadj":
            write(name, tab(r"@{}lrrcccrrlc@{}", head, rows))
    X = pd.read_csv(f"{OUT}/u15_reference.csv").set_index(["statistic", "scale"]); S = stats25().loc[MAIN]; rows = []
    for h in SC:
        q = Ru.loc[("G96", U5[h], "raw")]; rows.append(f"{LAB[h]} & {p0(q.eig1_share)} & {100 * q.eig2 / 12:.1f} & {int(q.k_pa)} & {int(q.k_map)} & {int(q.k_bic)} & {p0(P[('G96', h, 'raw')])} & {n2(X.loc[('axis_skew', h)].observed)} & {'--' if h == 'reported' else n2(S.loc[(h, 'same_weights')].observed)} \\\\")
    write("scale", tab(r"@{}lrrcccrrr@{}", r""" & \multicolumn{2}{c}{Share of variance (\%)} & \multicolumn{3}{c}{Factors kept by} & \multicolumn{3}{c}{Second dimension} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-9}
 & first & second & & & & curve & weights and & congruence with \\
Scale & dimension & dimension & PA & MAP & BIC & share (\%) & skewness, $|r|$ & reported scale \\""", rows))


def traces():
    """Main text: what one ability and two abilities leave behind, against the data."""
    R = stats25(); K = pd.read_csv(f"{OUT}/u27_checks.csv").set_index(["process", "r", "scale", "statistic"]); COL = [("curve", "reported", p0), ("curve", "rank", p0), ("eig2", "reported", n2), ("eig2", "rank", n2), ("misfit", "rank", n3)]; rows = []
    rows.append("The leaderboard & " + " & ".join(f(R.loc[(MAIN, h, q)].observed) for q, h, f in COL) + r" \\"); rows.append(r"\addlinespace[2pt]")
    rows.append("One ability, simple simulation & " + " & ".join(trio(R.loc[(MAIN, h, q)], f) for q, h, f in COL) + r" \\")
    for r, lab in ((1.0, "One ability, fitted to the leaderboard"), (0.9, r"Two abilities with $r = 0.9$, fitted")):
        rows.append(f"{lab} & " + " & ".join(f"{f(x.p50)} [{f(x.p05)}, {f(x.p95)}]" for q, h, f in COL for x in [K.loc[("fitted", r, h, q)]]) + r" \\")
    head = r""" & \multicolumn{2}{c}{Curve share (\%)} & \multicolumn{2}{c}{Second eigenvalue} & Misfit of one factor \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}
 & reported & ranks & reported & ranks & ranks \\"""
    write("traces", tab("@{}llllll@{}", head, rows))


def checks():
    """Main text: the two checks on six score tables."""
    R = stats25(); K = pd.read_csv(f"{OUT}/u14_rules.csv").set_index(["dataset", "scale"]); rows = []
    short = {"Desai et al., all complete columns": "Desai et al., all complete columns", "Desai et al., capability tests": r"\quad capability tests alone"}
    for title, group in (("Current leaderboards", FRONTIER), ("Other score tables", OTHER[:4])):
        rows.append(r"\multicolumn{9}{@{}l}{\emph{" + title + r"}} \\")
        for d, lab in group:
            k = K.loc[(d, "reported")]; a, b = (R.loc[(d, h, "eig2")] for h in TWO); g = R.loc[(d, "rank", "same_weights")].observed; size = a.observed > a.ref_p95 and b.observed > b.ref_p95; f = lambda q: f"\\textbf{{{q.observed:.2f}}}" if q.observed > q.ref_p95 else f"{q.observed:.2f}"
            rows.append(f"{short.get(lab, lab)} & {big(k.n)} & {int(k.p)} & {chr(92) + 'textbf{' + n2(g) + '}' if g >= 0.85 else n2(g)} & {f(a)} & {a.ref_p95:.2f} & {f(b)} & {b.ref_p95:.2f} & {'established' if size and g >= 0.85 else 'not established'} \\\\")
        if title.startswith("Current"):
            rows.append(r"\addlinespace[2pt]")
    head = r""" & & & Check 1, & \multicolumn{4}{c}{Check 2, second eigenvalue} & \\
\cmidrule(lr){4-4}\cmidrule(lr){5-8}
 & & & congruence & \multicolumn{2}{c}{reported scale} & \multicolumn{2}{c}{ranks} & Second \\
Score table & Models & Benchmarks & with ranks & data & limit & data & limit & dimension \\"""
    write("checks", tab(r"@{}lrrrrrrrl@{}", head, rows))


def helm():
    """Main text and appendix: the three factors of Burnell et al. on the reported scale and on ranks."""
    H = pd.read_csv(f"{OUT}/u29_loadings.csv").sort_values("identity_reasoning", ascending=False).set_index("task"); C = pd.read_csv(f"{OUT}/u29_congruence.csv").set_index("comparison").loc["rank with the reported scale"]; rows = []
    for t in H.index[H.identity_reasoning >= 0.6]:
        r = H.loc[t]; rows.append(f"{TASKS[t]} & {sg(r.identity_comprehension)} & {sg(r.rank_comprehension)} & {sg(r.identity_reasoning)} & {sg(r.rank_reasoning)} & {p0(r.share_of_models_in_lowest_quarter)} \\\\")
    rows.append(r"\addlinespace[2pt]"); rows.append(rf"Congruence of the whole factor & \multicolumn{{2}}{{c}}{{{C.comprehension:.2f}}} & \multicolumn{{2}}{{c}}{{{C.reasoning:.2f}}} & \\")
    head = r""" & \multicolumn{2}{c}{Comprehension factor} & \multicolumn{2}{c}{Reasoning factor} & Models in the lowest \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Task & reported & ranks & reported & ranks & quarter of the range (\%) \\"""
    write("helm", tab("@{}lrrrrr@{}", head, rows)); rows = []
    for t in H.index:
        r = H.loc[t]; rows.append(f"{TASKS[t]} & " + " & ".join(sg(r[f"{h}_{f}"]) for f in ("comprehension", "language", "reasoning") for h in ("identity", "rank", "normal")) + f" & {p0(r.share_of_models_in_lowest_quarter)} \\\\")
    head = r""" & \multicolumn{3}{c}{Comprehension} & \multicolumn{3}{c}{Language modelling} & \multicolumn{3}{c}{Reasoning} & Lowest \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Task & reported & ranks & normal & reported & ranks & normal & reported & ranks & normal & quarter (\%) \\"""
    write("helm_full", tab("@{}lrrrrrrrrrr@{}", head, rows))


def known():
    """Appendix, two tables: what one ability and two abilities leave behind, and how often the checks pass, for fixed and for fitted settings."""
    K = pd.read_csv(f"{OUT}/u27_checks.csv").set_index(["process", "r", "scale", "statistic"]); Z = pd.read_csv(f"{OUT}/u27_passes.csv").set_index(["process", "r"]); O = pd.read_csv(f"{OUT}/u19_own_variance.csv").set_index("r").own_variance_advanced; F = pd.read_csv(f"{OUT}/u23_fitted_parameters.csv").set_index("r").rms_residual; R = stats25(); COL = [("curve", "reported", p0), ("curve", "rank", p0), ("eig2", "reported", n2), ("eig2", "rank", n2), ("misfit", "rank", n3)]
    a = ["The leaderboard & " + " & ".join(f(R.loc[(MAIN, h, q)].observed) for q, h, f in COL) + r" \\", r"\addlinespace[2pt]"]; b = []
    for kind, title in (("simple", "Fixed settings"), ("fitted", "Settings fitted to the leaderboard")):
        a.append(r"\multicolumn{6}{@{}l}{\emph{" + title + r"}} \\"); b.append(r"\multicolumn{7}{@{}l}{\emph{" + title + r"}} \\")
        for r in sorted({i[1] for i in Z.index if i[0] == kind}, reverse=True):
            z = Z.loc[(kind, r)]; lab = "One ability" if r == 1 else f"Two abilities, $r = {r:.2f}$"; second = p0(O[r]) + r"\%" if kind == "simple" else n3(F[r])
            a.append(f"{lab} & " + " & ".join(f"{f(x.p50)} [{f(x.p05)}, {f(x.p95)}]" for q, h, f in COL for x in [K.loc[(kind, r, h, q)]]) + r" \\")
            b.append(f"{lab} & {second} & {n2(K.loc[(kind, r, 'rank', 'same_weights')].p50)} & {rate(z.congruence_85)} & {rate(z.eig2_both_rank)} & {rate(z.checks_a_and_b_85)} & {rate(z.misfit_both_rank)}" + r" \\")
        if kind == "simple":
            a.append(r"\addlinespace[2pt]"); b.append(r"\addlinespace[2pt]")
    b += [r"\addlinespace[2pt]", r"\multicolumn{7}{@{}l}{\emph{One ability and one related pair of benchmarks}} \\"]
    for i, q in enumerate(pd.read_csv(f"{OUT}/u32_related_pairs.csv").itertuples()):
        b.append(f"{'No related pair' if i == 0 else 'Related pair' + (', as related as in our data' if i == 1 else '')} & {n2(abs(q.residual_rank_p50))} & {n2(q.congruence_p50)} & {rate(q.check_1)} & {rate(q.check_2)} & {rate(q.both)} & {rate(q.misfit_both)}" + r" \\")
    write("known", tab("@{}llllll@{}", r""" & \multicolumn{2}{c}{Curve share (\%)} & \multicolumn{2}{c}{Second eigenvalue} & Misfit of one factor \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}
Process & reported & ranks & reported & ranks & ranks \\""", a))
    write("known_checks", tab("@{}lrrrrrr@{}", r""" & Own variance, fit & Congruence & \multicolumn{3}{c}{Tables (\%) that pass} & Tables (\%) with \\
\cmidrule(lr){4-6}
Process & error or residual & with ranks & check 1 & check 2 & both & too large a misfit \\""", b))


def one_dim():
    """Appendix: the 96 configurations against one ability, every statistic, two scales side by side in two panels."""
    X = pd.read_csv(f"{OUT}/u15_reference.csv").set_index(["statistic", "scale"]); K = pd.read_csv(f"{OUT}/u15_bic.csv").set_index("scale"); R = stats25().loc[MAIN]; pick = lambda s, h: R.loc[(h, s)] if s in ("eig1_share", "eig2", "curve", "misfit", "same_weights") else X.loc[(s, h)]; rows = []
    ST = [("eig1_share", r"First dimension (\% of variance)", lambda x: f"{100 * x:.1f}"), ("eig2", "Second eigenvalue", n2), ("curve", r"Curve share (\%)", p0), ("axis_skew", "Weights and skewness, $|r|$", n2), ("same_weights", "Congruence with the reported scale", n2), ("misfit", "Misfit of one factor", n3), ("chi2_one_factor", r"$\chi^{2}$ of one factor (54 df)", lambda x: f"{x:.0f}")]
    for pair in (("reported", "rank"), ("normal", "logit")):
        rows.append(" & " + " & ".join(r"\multicolumn{3}{c}{\emph{" + LAB[h] + "}}" for h in pair) + r" \\"); rows.append(r"\cmidrule(lr){2-4}\cmidrule(l){5-7}")
        for s, lab, f in ST:
            rows.append(f"{lab} & " + " & ".join("-- & -- & --" if s == "same_weights" and h == "reported" else f"{f(pick(s, h).observed)} & {trio(pick(s, h), f)} & {rate(pick(s, h).share_of_samples_at_least)}" for h in pair) + r" \\")
        rows.append("Factors kept by the BIC & " + " & ".join(f"{int(K.loc[h].k_bic_observed)} & two or more & {rate(K.loc[h].share_two_or_more)}" for h in pair) + r" \\")
        if pair[0] == "reported":
            rows.append(r"\addlinespace[4pt]")
    write("one_dim", tab("@{}lrlrrlr@{}", "Quantity & " + " & ".join(r"data & one ability & \%" for _ in range(2)) + r" \\", rows))


def loo():
    """Appendix: the curve and the second eigenvalue when one benchmark or ten configurations are left out."""
    B = pd.read_csv(f"{OUT}/u14_battery.csv"); B = B[B.grid == "G96"].set_index(["dropped", "scale", "statistic"]).sort_index(); sk = pd.read_csv(f"{OUT}/u5_skew.csv"); sk = sk[sk.grid == "G96"].set_index("benchmark").skewness.sort_values(); rows = []
    for d in ["none", *sk.index, "ten strongest configurations", "ten weakest configurations"]:
        lab = {"none": "Nothing"}.get(d, NAME.get(d, d.capitalize())); a, c = B.loc[(d, "reported", "parabola")], B.loc[(d, "reported", "eig2")]; o = lambda h: p0(B.loc[(d, h, "parabola")].observed)
        rows.append(f"{lab} & {p0(a.observed)} & {trio(a, p0)} & {o('rank')} & {o('normal')} & {c.observed:.2f} & {c.ref_p95:.2f}" + r" \\")
        if d in ("none", sk.index[-1]):
            rows.append(r"\addlinespace[2pt]")
    write("loo", tab("@{}lrlrrrr@{}", r""" & \multicolumn{4}{c}{Curve share (\%)} & \multicolumn{2}{c}{Second eigenvalue} \\
\cmidrule(lr){2-5}\cmidrule(l){6-7}
 & \multicolumn{2}{c}{reported scale} & ranks & normal scores & \multicolumn{2}{c}{reported scale} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(l){6-7}
Left out & data & one ability & data & data & data & limit \\""", rows))


def one_dim_variants():
    """Appendix: the one-dimension simulations under other assumptions, reported scale."""
    V = pd.read_csv(f"{OUT}/u15_variants.csv").set_index(["variant", "statistic"]); ST = [("eig1_share", p0), ("eig2", n2), ("parabola", p0)]
    LV = [("main", "Normal ability"), ("calibrated", r"\quad with less noise"), ("t10", "Heavier tails, 10 degrees of freedom"), ("t5", "Heavier tails, 5 degrees of freedom"), ("t3", "Heavier tails, 3 degrees of freedom"), ("t3 calibrated", r"\quad with less noise")]
    rows = ["The leaderboard & " + " & ".join(f"{f(V.loc[('main', s)].observed)} & " for s, f in ST) + r" \\", r"\addlinespace[2pt]"]
    for v, lab in LV:
        rows.append(f"{lab} & " + " & ".join(f"{trio(V.loc[(v, s)], f)} & {rate(V.loc[(v, s)].share_of_samples_at_least)}" for s, f in ST) + r" \\")
    write("one_dim_variants", tab("@{}llrlrlr@{}", r""" & \multicolumn{2}{c}{First dimension (\%)} & \multicolumn{2}{c}{Second eigenvalue} & \multicolumn{2}{c}{Curve share (\%)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Simulated ability & median [90\%] & \% & median [90\%] & \% & median [90\%] & \% \\""", rows))


def scale_shape():
    """Appendix: skewness, floors and ceilings, and the weights of the benchmarks, reported scale against ranks and normal scores."""
    A = pd.read_csv(f"{OUT}/u5_axis.csv"); A = A[(A.grid == "G96") & (A["scale"] == "raw")].set_index(["transform", "benchmark"]).sort_index(); S = pd.read_csv(f"{OUT}/u5_skew.csv"); S = S[S.grid == "G96"].set_index("benchmark").sort_values("skewness"); H3 = ("identity", "rank", "normal"); rows = []
    for b in S.index:
        x = S.loc[b]; nm = (r"\textbf{" + NAME[b] + "}") if b in vc.ECON4 else NAME[b]
        rows.append(f"{nm} & ${x.skewness:+.2f}$ & {p0(x.share_top_tenth_of_range)} & {p0(x.share_bottom_tenth_of_range)} & " + " & ".join(f"${A.loc[(h, b)].second_axis:+.2f}$" for h in H3) + " & " + " & ".join(p0(A.loc[(h, b)].weight_one_factor_score) for h in H3) + r" \\")
    write("scale_shape", tab("@{}lrrrrrrrrr@{}", r""" & & \multicolumn{2}{c}{Within a tenth} & \multicolumn{3}{c}{Weight on the} & \multicolumn{3}{c}{Weight in the one-} \\
 & & \multicolumn{2}{c}{of the range (\%)} & \multicolumn{3}{c}{second dimension} & \multicolumn{3}{c}{factor score (\%)} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Benchmark & Skewness & top & bottom & reported & ranks & normal & reported & ranks & normal \\""", rows))


def further():
    """Appendix: size, sameness, curve and misfit in every score table."""
    R = stats25(); a_, b_, c_ = [], [], []; I = pd.read_csv(f"{OUT}/u25_same_dimension.csv"); I = I[I.statistic == "same_weights"].set_index(["dataset", "scale"]); D3 = pd.read_csv(f"{OUT}/u30_second_and_third.csv").set_index(["dataset", "scale"])
    for d, lab in FRONTIER + OTHER:
        a_.append(f"{lab} & " + " & ".join(f"{n2(x.observed)} & {trio(x, n2)}" for h in ("reported", "rank", "normal") for x in [R.loc[(d, h, "eig2")]]) + r" \\"); q = lambda h: "{} [{}, {}]".format(n2(I.loc[(d, h)].observed), n2(I.loc[(d, h)].ci_lo), n2(I.loc[(d, h)].ci_hi)); v = D3.loc[(d, "rank")]; c_.append(f"{lab} & {q('rank')} & {q('normal')} & {n2(v.eig2)} & {n2(v.eig3)} & {n2(v.projection_second_and_third)}" + r" \\")
        b_.append(f"{lab} & " + " & ".join(f"{p0(x.observed)} & {trio(x, p0)}" for h in TWO for x in [R.loc[(d, h, "curve")]]) + " & " + " & ".join(f"{n3(x.observed)} & {n3(x.ref_p95)}" for h in ("reported", "rank", "normal") for x in [R.loc[(d, h, "misfit")]]) + r" \\")
    write("replication_checks", tab("@{}lrlrlrl@{}", r""" & \multicolumn{2}{c}{Reported scale} & \multicolumn{2}{c}{Ranks} & \multicolumn{2}{c}{Normal scores} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Score table & data & one ability & data & one ability & data & one ability \\""", a_))
    write("replication_same", tab("@{}lllrrr@{}", r""" & \multicolumn{2}{c}{Congruence with the reported scale} & \multicolumn{2}{c}{Eigenvalues on ranks} & Projection on the \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Score table & ranks [95\%] & normal scores [95\%] & second & third & two dimensions \\""", c_))
    write("replication_misfit", tab("@{}lrlrlrrrrrr@{}", r""" & \multicolumn{4}{c}{Curve share (\%)} & \multicolumn{6}{c}{Misfit of one factor} \\
\cmidrule(lr){2-5}\cmidrule(l){6-11}
 & \multicolumn{2}{c}{reported scale} & \multicolumn{2}{c}{ranks} & \multicolumn{2}{c}{reported} & \multicolumn{2}{c}{ranks} & \multicolumn{2}{c}{normal} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}
Score table & data & one ability & data & one ability & data & limit & data & limit & data & limit \\""", b_))


def pairs():
    """Appendix: which pairs of benchmarks one factor leaves related on ranks."""
    Q = pd.read_csv(f"{OUT}/u26_pairs.csv"); L = pd.read_csv(f"{OUT}/u26_limits.csv").set_index(["dataset", "scale"]); nm = lambda b: NAME.get(b, EPO.get(b, b)) + "{}"; rows = []
    for d, lab in FRONTIER:
        for h in TWO:
            g = Q[(Q.dataset == d) & (Q["scale"] == h)]; g = g.reindex(g.residual.abs().sort_values(ascending=False).index).head(3); l = L.loc[(d, h)]
            rows.append(f"{lab if h == 'reported' else ''} & {LAB[h].lower().replace('scale', '').strip()} & {int(l.n_above_own_limit)} of {int(l.n_pairs)} & {l.expected_above_own_limit:.0f} & " + ", ".join(f"{nm(r.a)} and {nm(r.b)} (${r.residual:+.2f}$)" for r in g.itertuples()) + r" \\")
        rows.append(r"\addlinespace[2pt]")
    write("pairs", tab(r"@{}>{\raggedright\arraybackslash}p{0.17\textwidth}lrr>{\raggedright\arraybackslash}p{0.50\textwidth}@{}", r"""Score table & Scale & Pairs above & By & Three largest residual correlations \\
 & & their limit & chance & \\""", rows[:-1]))


def cal_block():
    """Appendix: the block statistic in tables with an economic factor of known size, three scales."""
    C = pd.read_csv(f"{OUT}/u6_block_summary.csv").set_index(["transform", "scale", "rho"]); B = pd.read_csv(f"{OUT}/u6b_block_summary.csv").set_index(["statistic_scale", "rho"]); K = pd.read_csv(f"{OUT}/u28_block_ranks.csv").set_index(["marginals", "scale", "rho"]); rhos = sorted(B.index.get_level_values("rho").unique()); t = lambda r: f"{100 * r.rate_share_le_005:.1f} & {s3(r.T_p50)} & {100 * r.p_T_ge_observed:.1f}"
    head = r""" & \multicolumn{3}{c}{Reported scale} & \multicolumn{3}{c}{Ranks} & \multicolumn{3}{c}{Normal scores} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$\rho$ & Top 5\% & Median $T$ & $T \geq$ obs. & Top 5\% & Median $T$ & $T \geq$ obs. & Top 5\% & Median $T$ & $T \geq$ obs. \\"""
    write("cal_block", tab("@{}lrrrrrrrrr@{}", head, [f"{q:.3f} & {t(B.loc[('reported', q)])} & {t(K.loc[('observed', 'raw', q)])} & {t(B.loc[('normal', q)])} \\\\" for q in rhos]))
    write("cal_block_adj", tab("@{}lrrrrrrrrr@{}", head, [f"{q:.3f} & {t(C.loc[('identity', 'dateadj', q)])} & {t(K.loc[('normal', 'dateadj', q)])} & {t(C.loc[('normal', 'dateadj', q)])} \\\\" for q in rhos]))


def scale_diff():
    """Appendix: other scale minus reported scale, configurations and developers, with the curve share."""
    S = pd.read_csv(f"{OUT}/u10_structure_difference.csv"); S = S[S.grid == "G96"].set_index(["statistic", "scale", "unit"]); P = pd.read_csv(f"{OUT}/u10_prediction_difference.csv"); P = P[P.contrast == "mean->f1"].set_index(["grid", "target_set", "scale", "unit"]); Q = pd.read_csv(f"{OUT}/u12_parabola_bootstrap.csv"); Q = Q[(Q.grid == "G96") & (Q.quantity == "difference")].set_index(["scale", "unit"]); D = pd.read_csv(f"{OUT}/u17_plan_unit_fall.csv"); D = D[(D.rows == "Gc") & (D.learner == "ridge") & (D.dates == "raw") & (D.contrast == "mean->f1") & (D.target_set == "economic5")].set_index(["scale", "unit"])
    O = ["rank", "normal", "logit"]; rows = []

    def two(lab, cell, f):
        a, b = [[cell(h, u) for h in O] for u in ("first", "developer")]; rows.append(f"{lab} & " + " & ".join(f"${f(v)}$ $[{f(lo)}, {f(hi)}]$" for v, lo, hi in a) + r" \\"); rows.append(" & " + " & ".join(f"\\hfill $[{f(lo)}, {f(hi)}]$" for v, lo, hi in b) + r" \\[2pt]")
    d = lambda k: (lambda x: f"{x:+.{k}f}"); un = lambda u, first: first if u == "first" else u
    for st, lab, k in (("eig1_share", "First dimension, share of variance", 3), ("eig2", "Second eigenvalue", 2)):
        two(lab, lambda h, u, st=st: (lambda x: (x.difference, x.ci_lo, x.ci_hi))(S.loc[(st, h, un(u, "configuration"))]), d(k))
    two(r"Curve share (points)", lambda h, u: (lambda x: (100 * x.value, 100 * x.ci_lo, 100 * x.ci_hi))(Q.loc[(h, un(u, "configuration"))]), d(0))
    for st, lab, k in (("axis_skew", "Weights and skewness, $|r|$", 2), ("T_economic4", "$T$ of the economic four", 3), ("share_economic4", "Share of blocks with $T$ at least as large", 2)):
        two(lab, lambda h, u, st=st: (lambda x: (x.difference, x.ci_lo, x.ci_hi))(S.loc[(st, h, un(u, "configuration"))]), d(k))
    two("Gain of the one-factor score, economic four", lambda h, u: (lambda x: (-x.difference, -x.ci_hi, -x.ci_lo))(P.loc[("G96", "economic4", h, un(u, "configuration"))]), d(3)); two("The same in the plan's test, 85 models", lambda h, u: (lambda x: (-x.difference, -x.ci_hi, -x.ci_lo))(D.loc[(h, un(u, "base_model"))]), d(3))
    write("scale_diff", tab("@{}llll@{}", r"Quantity & Ranks & Normal scores & Logits \\", rows))


def h4_targets():
    """Appendix: the plan's test of H4 by benchmark and scale, 85 models, ridge, with both units that are resampled."""
    A = pd.read_csv(f"{OUT}/u17_plan_unit.csv"); A = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.dates == "raw") & (A.contrast == "mean->f1")]; S = A[(A.target_set == "single") & (A.unit == "base_model")].set_index(["target", "scale"]); Q = A[A.target_set == "economic5"].set_index(["scale", "unit"]); L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv"); L = L[(L.rows == "Gc") & (L.learner == "ridge") & (L.dates == "raw")].set_index(["scale", "unit"]); rows = []
    for t in ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2", "terminalbenchHard"]:
        rows.append(f"{NAME[t]} & " + " & ".join(f"{s3(S.loc[(t, h)].dmse)} {ci(S.loc[(t, h)].ci_lo, S.loc[(t, h)].ci_hi)}" for h in SC) + r" \\")
    rows.append(r"\addlinespace[2pt]"); rows.append("All five & " + " & ".join(f"{s3(Q.loc[(h, 'base_model')].dmse)} {ci(Q.loc[(h, 'base_model')].ci_lo, Q.loc[(h, 'base_model')].ci_hi)}" for h in SC) + r" \\"); rows.append(r"\quad developers resampled & " + " & ".join(f"\\hfill {ci(Q.loc[(h, 'developer')].ci_lo, Q.loc[(h, 'developer')].ci_hi)}" for h in SC) + r" \\")
    for u, lab in (("base_model", "Rule of H4, models resampled"), ("developer", "Rule of H4, developers resampled")):
        rows.append(f"{lab} & " + " & ".join(f"{'met' if L.loc[(h, u)].H4_met else 'not met'} ({int(L.loc[(h, u)].members_above_zero)} of 5 gain)" for h in SC) + r" \\")
    write("h4_targets", tab("@{}lllll@{}", "Benchmark & " + " & ".join(LAB[h] for h in SC) + r" \\", rows))


def loadings_bic():
    """Appendix: rotated loadings at the number of factors that the BIC chooses, four for unadjusted and three for date-adjusted scores."""
    L = pd.read_csv(f"{OUT}/v2_loadings.csv").set_index(["matrix", "k", "benchmark", "factor"]).loading; H = pd.read_csv(f"{OUT}/v2_phi.csv"); K = pd.read_csv(f"{OUT}/v2_k_models.csv"); two = (("G96_raw", 4), ("G96_dateadj", 3)); rows = []
    for m, k in two:
        q = K[K.matrix == m].set_index("k").BIC; assert q.idxmin() == k, (m, q.idxmin())
    for b in sorted(vc.PRIMARY, key=lambda b: (b not in vc.ECON4, list(vc.PRIMARY).index(b))):
        nm = (r"\textbf{" + NAME[b] + "}") if b in vc.ECON4 else NAME[b]; rows.append(nm + " & " + " & ".join(sg(L[(m, k, b, i)]) for m, k in two for i in range(1, k + 1)) + r" \\")
    phi = [H[(H.matrix == m) & (H.k == k)].phi for m, k in two]; rows.append(r"\midrule" + "\nCorrelations among the factors & " + f"\\multicolumn{{4}}{{c}}{{{n2(phi[0].min())} to {n2(phi[0].max())}}} & \\multicolumn{{3}}{{c}}{{{n2(phi[1].min())} to {n2(phi[1].max())}}}" + r" \\")
    write("loadings_bic", tab(r"@{}l*{7}{>{\raggedleft\arraybackslash}p{3em}}@{}", r""" & \multicolumn{4}{c}{Unadjusted, four factors} & \multicolumn{3}{c}{Date-adjusted, three factors} \\
\cmidrule(lr){2-5}\cmidrule(l){6-8}
Benchmark & F1 & F2 & F3 & F4 & F1 & F2 & F3 \\""", rows))


def main():
    done = []
    for f in (scale, traces, checks, helm, known, one_dim, loo, one_dim_variants, scale_shape, further, pairs, cal_block, scale_diff, h4_targets, loadings_bic):
        f(); done.append(f.__name__)
    return done
