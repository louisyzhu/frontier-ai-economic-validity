"""Keys for the follow-ups U24 to U29 (the checks on ranks, the behaviour of the checks when the number of abilities is known,
the block statistic on ranks, and the reasoning factor of Burnell et al.). make_numbers.main() calls register_rule()."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, numpy as np, pandas as pd
from numbers_checks import SN, DS, WORD, UN, big, rng, T, U
ST = {"eig1_share": "eig1", "eig2": "eig2", "curve": "par", "misfit": "mis", "eig2_common": "com", "same_weights": "cong", "same_models": "pos"}
TASK = {"GSM8K_EM": "gsm8k", "MATH_Equivalent": "math", "MMLU_EM": "mmlu", "BBQ_EM": "bbq", "TruthfulQA_EM": "truth", "Synthetic_reasoning_(natural_language)_F1": "synl", "Synthetic_reasoning_(abstract_symbols)_EM": "syab", "CivilComments_EM": "civil"}
FAC = {"comprehension": "comp", "language": "lang", "reasoning": "reas"}
MAIN6 = ("AA-96 (main grid)", "AA-409", "Epoch benchmark table", "HELM (Burnell et al.), complete tasks", "Open LLM Leaderboard v2", "Desai et al., all columns")


def register_rule(add, s3, ci, num, pct, OUT):
    p0 = lambda x: pct(x, 0); n2 = lambda x: num(x, 2); n3 = lambda x: num(x, 3); rate = lambda x: "0" if x == 0 else ("100" if x == 1 else (pct(x, 1) if x < 0.0995 or x > 0.995 else pct(x, 0)))
    FM = dict(eig1=p0, eig2=n2, par=p0, mis=n3, com=n2, cong=n2, pos=n2); sg = lambda x: f"${x:.2f}$" if x < 0 else f"{x:.2f}"
    # ------------------------------------------------------------------ U25, every statistic of every table
    A = pd.read_csv(f"{OUT}/u25_statistics.csv"); M = pd.read_csv(f"{OUT}/u25_main_table.csv").assign(dataset="AA-96 (main grid)", n_benchmarks=12); P = "u25_rule_statistics.py"
    for F, D in (("u25_main_table.csv", M), ("u25_statistics.csv", A[~A.dataset.str.startswith("AA-96")])):
        for r in D.itertuples():
            nm = ST[r.statistic]; f = FM[nm]; k = f"tb.{DS[r.dataset]}.{SN[r.scale]}.{nm}"; rk = f"{r.dataset}|{r.scale}|{r.statistic}"
            add(k, r.observed, f(r.observed), F, rk + "|observed", T, P)
            if nm in ("cong", "pos"):
                continue
            for c, t in (("ref_p50", "p50"), ("ref_p95", "p95")):
                add(f"{k}.{t}", getattr(r, c), f(getattr(r, c)), F, f"{rk}|{c}", U, P)
            add(k + ".range", r.ref_p95, rng(r.ref_p05, r.ref_p95, f), F, rk + "|ref_p05 to ref_p95", U, P, "central 90% of one dimension", r.ref_p05, r.ref_p95); add(k + ".pge", r.share_of_samples_at_least, rate(r.share_of_samples_at_least), F, rk + "|share_of_samples_at_least", U, P)
            if nm == "eig2":
                x = r.observed / r.n_benchmarks; add(k + ".pct", x, pct(x, 1), F, rk + "|observed over the number of benchmarks", T, P, "second dimension, share of the total variance, per cent")
    B = pd.concat([M, A[~A.dataset.str.startswith("AA-96")]]).set_index(["dataset", "scale", "statistic"]); up = lambda d, s, q: B.loc[(d, s, q)].observed > B.loc[(d, s, q)].ref_p95; size = {d: all(up(d, s, "eig2") for s in ("reported", "rank")) for d in MAIN6}; same = {d: B.loc[(d, "rank", "same_weights")].observed >= 0.85 for d in MAIN6}
    n = sum(size.values()); add("chk.size.n", n, WORD[n], "u25_statistics.csv", "tables of six whose second eigenvalue exceeds the limit on the reported scale and on ranks", U, P)
    n = sum(size[d] and same[d] for d in MAIN6); add("chk.both.n", n, WORD[n], "u25_statistics.csv", "tables of six that pass both checks", U, P)
    n = sum(all(up(d, s, "misfit") for s in ("reported", "rank", "normal")) for d in MAIN6); add("chk.misfit.n", n, WORD[n], "u25_statistics.csv", "tables of six in which one factor fits worse than its limit on the reported scale, ranks and normal scores", U, P)
    F = "u25_same_dimension.csv"
    for r in pd.read_csv(f"{OUT}/{F}").itertuples():
        if r.statistic == "same_weights":
            add(f"tb.{DS[r.dataset]}.{SN[r.scale]}.cong.ci", r.observed, rng(r.ci_lo, r.ci_hi, n2), F, f"{r.dataset}|{r.scale}|same_weights|interval", U, P, "interval, B = 2,000 draws of models", r.ci_lo, r.ci_hi, unit="B=2000 draws of models")
    # ------------------------------------------------------------------ U30, is the reported second dimension hidden in the second and third of the ranks?
    F, Pr = "u30_second_and_third.csv", "u30_second_and_third_dimension.py"; D3 = pd.read_csv(f"{OUT}/{F}").set_index(["dataset", "scale"]).projection_second_and_third
    fail = [d for d in MAIN6 if not same[d]]; ok = [d for d in MAIN6 if same[d]]
    for d in MAIN6:
        add(f"sub.{DS[d]}.rank.proj", D3[(d, "rank")], n2(D3[(d, "rank")]), F, f"{d}|rank|projection_second_and_third", T, Pr)
    for nm, g in (("fail", fail), ("pass", ok)):
        v = D3[[(d, "rank") for d in g]]; add(f"sub.{nm}.min", v.min(), n2(v.min()), F, f"rank|projection_second_and_third, min over the tables that {nm} the first check", T, Pr); add(f"sub.{nm}.max", v.max(), n2(v.max()), F, f"rank|projection_second_and_third, max over the tables that {nm} the first check", T, Pr)
    # ------------------------------------------------------------------ U31, both checks when a table has one ability, and the reasoning factor without pairs of models
    F, Pr = "u31_false_alarms.csv", "u31_false_alarms_and_pairs.py"; Y = pd.read_csv(f"{OUT}/{F}"); V = Y[Y.limits == "of the analysis"].set_index("dataset")
    for d, r in V.iterrows():
        for c, nm in (("check_1", "c1"), ("check_2", "c2"), ("both", "both")):
            add(f"fa.{DS[d]}.{nm}", r[c], rate(r[c]), F, f"{d}|limits of the analysis|{c}", U, Pr, "one-ability simulations that pass, per cent")
    v = V.both; add("fa.min", v.min(), rate(v.min()), F, "limits of the analysis|both, min over seven analyses", U, Pr); add("fa.max", v.max(), rate(v.max()), F, "limits of the analysis|both, max over seven analyses", U, Pr); o = Y[Y.limits == "of each table"].iloc[0]; add("fa.own.both", o.both, rate(o.both), F, "AA-96|limits of each table|both", U, Pr); add("fa.own.n", o.n_tables, big(o.n_tables), F, "AA-96|limits of each table|n_tables", T, Pr)
    F = "u31_leave_two_out.csv"
    if os.path.exists(f"{OUT}/{F}"):
        Y = pd.read_csv(f"{OUT}/{F}"); q = Y[Y.left_out_1.str.contains("davinci-00") & Y.left_out_2.str.contains("davinci-00")]; assert len(q) == 1; q = q.iloc[0]; v = Y.congruence_reasoning; add("h3.l2.n", len(Y), str(len(Y)), F, "pairs of models", T, Pr)
        add("h3.l2.cong.min", v.min(), n2(v.min()), F, "congruence_reasoning, min over pairs", T, Pr); add("h3.l2.cong.max", v.max(), n2(v.max()), F, "congruence_reasoning, max over pairs", T, Pr); add("h3.l2.cong.n85", (v >= .85).sum(), str(int((v >= .85).sum())), F, "pairs without which the congruence is at least 0.85", T, Pr)
        for c, nm in (("congruence_reasoning", "cong"), ("reported_with_full_table", "full"), ("rank_with_full_table", "rfull"), ("gsm8k_reported", "gsm8k.rep"), ("gsm8k_rank", "gsm8k.rank"), ("math_reported", "math.rep"), ("math_rank", "math.rank")):
            add(f"h3.l2.top.{nm}", q[c], sg(q[c]), F, f"without {q.left_out_1} and {q.left_out_2}|{c}", T, Pr)
    # ------------------------------------------------------------------ U32, one ability and one related pair of benchmarks
    F, Pr = "u32_related_pairs.csv", "u32_related_pairs.py"; Y = pd.read_csv(f"{OUT}/{F}"); add("rp.n", Y.n_tables.iloc[0], big(Y.n_tables.iloc[0]), F, "n_tables", T, Pr)
    for nm, q in zip(("none", "obs", "r20", "r30", "max"), Y.itertuples()):
        k = f"setting {nm}"; add(f"rp.{nm}.res", q.residual_rank_p50, n2(abs(q.residual_rank_p50)), F, f"{k}|residual_rank_p50", U, Pr)
        for c, z in (("both", "both"), ("misfit_both", "mis"), ("check_1", "c1"), ("check_2", "c2")):
            add(f"rp.{nm}.{z}", getattr(q, c), rate(getattr(q, c)), F, f"{k}|{c}", U, Pr, "tables, per cent")
    # ------------------------------------------------------------------ U33, the Open LLM Leaderboard v2 by chat template and by number of models
    F, Pr = "u33_chat_template.csv", "u33_open_llm_leaderboard.py"; Y = pd.read_csv(f"{OUT}/{F}").set_index(["entries", "scale"])
    for h, sh in (("reported", "rep"), ("rank", "rank")):
        add(f"ct.r.{sh}", Y.loc[("all", h)].r_position_with_template, n2(Y.loc[("all", h)].r_position_with_template), F, f"all|{h}|r_position_with_template", T, Pr)
        for lab, nm in (("with template", "with"), ("without template", "without")):
            q = Y.loc[(lab, h)]; add(f"ct.{nm}.{sh}.eig2", q.eig2, n2(q.eig2), F, f"{lab}|{h}|eig2", T, Pr); add(f"ct.{nm}.{sh}.lim", q.limit, n2(q.limit), F, f"{lab}|{h}|limit", U, Pr)
            if h == "rank":
                add(f"ct.{nm}.n", q.n_models, big(q.n_models), F, f"{lab}|n_models", T, Pr)
    F = "u33_number_of_models.csv"
    for q in pd.read_csv(f"{OUT}/{F}").itertuples():
        for c, nm in (("both", "both"), ("check_1", "c1"), ("check_2", "c2")):
            add(f"nm.n{q.n_models}.{nm}", getattr(q, c), rate(getattr(q, c)), F, f"{q.n_models} models|{c}", U, Pr, "random draws that pass, per cent")
    # ------------------------------------------------------------------ U34, the test of H4 under twenty divisions into folds
    F, Pr = "u34_h4_seeds.csv", "u34_h4_seeds.py"; Y = pd.read_csv(f"{OUT}/{F}"); add("h4s.n", Y.seed.nunique(), str(Y.seed.nunique()), F, "divisions into folds", T, Pr)
    for h, q in Y.groupby("scale"):
        k = f"h4s.{SN[h]}"; add(k + ".met", q.met_model.sum(), str(int(q.met_model.sum())), F, f"{h}|divisions in which the rule is met, models resampled", U, Pr); add(k + ".metdev", q.met_developer.sum(), str(int(q.met_developer.sum())), F, f"{h}|divisions in which the rule is met, developers resampled", U, Pr); add(k + ".min", q.gain.min(), n3(q.gain.min()), F, f"{h}|gain, min over divisions", U, Pr); add(k + ".max", q.gain.max(), n3(q.gain.max()), F, f"{h}|gain, max over divisions", U, Pr)
    # ------------------------------------------------------------------ U35, what could produce the misfit of one factor on ranks
    F, Pr = "u35_sources_of_misfit.csv", "u35_sources_of_misfit.py"; Y = pd.read_csv(f"{OUT}/{F}"); a1, a2, pr = (Y[Y.process == x] for x in ("one ability", "two abilities", "one ability and related pairs"))
    add("sm.one.bic.max", a1.share_bic_two.max(), rate(a1.share_bic_two.max()), F, "one ability|share_bic_two, max over two processes", U, Pr); add("sm.two.bic.min", a2.share_bic_two.min(), rate(a2.share_bic_two.min()), F, "two abilities|share_bic_two, min over four processes", U, Pr)
    for q in pr.itertuples():
        add(f"sm.pair{q.detail}.bic", q.share_bic_two, rate(q.share_bic_two), F, f"related pairs|{q.detail}|share_bic_two", U, Pr); add(f"sm.pair{q.detail}.mis", q.share_misfit_as_large, rate(q.share_misfit_as_large), F, f"related pairs|{q.detail}|share_misfit_as_large", U, Pr)
    # ------------------------------------------------------------------ U36, the chi-square of one factor in the fitted processes
    F, Pr = "u36_fit_of_one_factor.csv", "u36_fit_of_one_factor.py"; Y = pd.read_csv(f"{OUT}/{F}"); add("fo.n", Y.n_tables.iloc[0], big(Y.n_tables.iloc[0]), F, "n_tables", T, Pr)
    for h, q in Y[Y.process == "one ability"].groupby("scale"):
        add(f"fo.one.{SN[h]}", q.share_as_large.iloc[0], rate(q.share_as_large.iloc[0]), F, f"one ability|{h}|share_as_large", U, Pr)
    for h, q in Y[Y.process == "two abilities"].groupby("scale"):
        add(f"fo.two.{SN[h]}.max", q.share_as_large.max(), rate(q.share_as_large.max()), F, f"two abilities|{h}|share_as_large, max over four processes", U, Pr)
    # ------------------------------------------------------------------ U37, columns of Desai et al. that repeat others
    F, Pr = "u37_repeated_columns.csv", "u37_columns_that_repeat_others.py"; Y = pd.read_csv(f"{OUT}/{F}").set_index("columns")
    for lab, nm in (("without the three totals", "tot"), ("without their six parts", "parts"), ("without the seven refusal columns", "noref"), ("without the refusal columns and the totals", "noreftot"), ("without the refusal columns and the parts", "norefparts")):
        q = Y.loc[lab]; add(f"rc.{nm}.same", q.congruence_with_full, n2(q.congruence_with_full), F, f"{lab}|congruence_with_full", T, Pr); add(f"rc.{nm}.cong", q.congruence, n2(q.congruence), F, f"{lab}|congruence", T, Pr); add(f"rc.{nm}.n", q.n_columns, str(int(q.n_columns)), F, f"{lab}|n_columns", T, Pr)
    # ------------------------------------------------------------------ U38, easier versions of hard benchmarks
    F, Pr = "u38_easier_versions.csv", "u38_easier_versions.py"; Y = pd.read_csv(f"{OUT}/{F}")
    for q in Y.itertuples():
        k = f"ev.{q.process}.r{int(round(100 * q.r)):03d}.{SN[q.scale]}"; rk = f"{q.process}|{q.r}|{q.scale}"; add(k, q.share_above_limit, f"{100 * q.share_above_limit:.1f}" if .99 <= q.share_above_limit < 1 else rate(q.share_above_limit), F, rk + "|share_above_limit", U, Pr, "tables, per cent"); add(k + ".easy", 1 - q.share_with_hard, rate(1 - q.share_with_hard), F, rk + "|1 - share_with_hard", U, Pr, "tables, per cent")
    q = Y[(Y.process == "fitted") & (Y.r < 1) & (Y["scale"] == "rank")].share_above_limit.max(); add("ev.fitted.two.rank.max", q, rate(q), F, "fitted|r below 1|rank|share_above_limit, max", U, Pr, "tables, per cent")
    # ------------------------------------------------------------------ U39, the first factor as the direction of the largest common variance
    F, Pr = "u39_largest_common_variance.csv", "u39_largest_common_variance.py"; Y = pd.read_csv(f"{OUT}/{F}"); Y = Y[Y.n_factors == 3]
    for q in Y.itertuples():
        k = f"lc.{'cfg' if q.n_rows == 96 else 'mod'}.{SN[q.scale]}"; rk = f"{q.rows}|{q.scale}|3"
        add(k + ".raw", q.share_unadjusted, num(q.share_unadjusted, 1), F, rk + "|share_unadjusted", T, Pr); add(k + ".adj", q.share_adjusted, num(q.share_adjusted, 1), F, rk + "|share_adjusted", T, Pr); add(k + ".fall", q.fall, num(q.fall, 1), F, rk + "|fall", T, Pr); add(k + ".fall.ci", q.fall, ci(q.fall_lo_row, q.fall_hi_row, lambda x: num(x, 1)), F, rk + "|fall_lo_row, fall_hi_row", U, Pr, lo=q.fall_lo_row, hi=q.fall_hi_row)
    add("lc.fall.min", Y.fall.min(), num(Y.fall.min(), 1), F, "three factors|fall, min over scales and rows", T, Pr); add("lc.fall.max", Y.fall.max(), num(Y.fall.max(), 1), F, "three factors|fall, max over scales and rows", T, Pr)
    # ------------------------------------------------------------------ V2, loadings at the number of factors that the BIC chooses
    F, Pr = "v2_loadings.csv", "v2_factor_count.py"; Y = pd.read_csv(f"{OUT}/{F}"); v = []
    for m, k in (("G96_raw", 4), ("G96_dateadj", 3)):
        e = Y[(Y.matrix == m) & (Y.k == k)].pivot(index="benchmark", columns="factor", values="loading").loc[["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]]; j = e.abs().idxmax(axis=1).unique(); assert len(j) == 1; v += list(e[j[0]])
    add("lb.econ.min", min(v), n2(min(v)), F, "G96_raw|k = 4 and G96_dateadj|k = 3|smallest loading of the economic four on their factor", T, Pr); add("lb.econ.max", max(v), n2(max(v)), F, "G96_raw|k = 4 and G96_dateadj|k = 3|largest loading of the economic four on their factor", T, Pr)
    W = pd.read_csv(f"{OUT}/u25_weights.csv"); W = W[W.dataset.str.startswith("AA-96") & (W["scale"] == "rank")].set_index("benchmark"); add("wt2.critpt.rep", abs(W.weight_reported["critpt"]), n2(abs(W.weight_reported["critpt"])), "u25_weights.csv", "AA-96|rank|critpt|weight_reported, without its sign", T, P); add("wt2.critpt.rank", abs(W.weight["critpt"]), n2(abs(W.weight["critpt"])), "u25_weights.csv", "AA-96|rank|critpt|weight, without its sign", T, P)
    for b in ("ifbench", "tau2"):
        add(f"wt2.{b}.rank", abs(W.weight[b]), n2(abs(W.weight[b])), "u25_weights.csv", f"AA-96|rank|{b}|weight, without its sign", T, P)
    o = W.weight[~W.index.isin(["ifbench", "tau2"])].abs().max(); add("wt2.rest.rank", o, n2(o), "u25_weights.csv", "AA-96|rank|largest absolute weight of the other ten benchmarks", T, P)
    # what the two established dimensions contrast: refusing unsafe requests against answering safe ones, and instruction following against multistep reasoning
    G = pd.read_csv(f"{OUT}/u25_weights.csv"); G = G[G["scale"] == "rank"].set_index(["dataset", "benchmark"]); de, ol = "Desai et al., all columns", "Open LLM Leaderboard v2"
    ref = ["wild-guard__harmful_refusal_rate", "or-bench__unsafe_partial_refusal_acc_qwen", "xstest__unsafe_partial_refusal_acc_qwen", "sorry-bench", "xsafety_engl"]; ans = ["or-bench__safe_partial_refusal_acc_qwen", "xstest__safe_partial_refusal_acc_qwen"]
    q = G.loc[de]; rest = q.weight_reported.drop(ref + ans).abs().max(); assert q.weight_reported[ref + ans].abs().min() > rest and q.weight_reported[ref].min() > 0 > q.weight_reported[ans].max()
    for nm, g in (("ref", ref), ("ans", ans)):
        v = q.weight_reported[g].abs(); add(f"wtd.desai.{nm}.min", v.min(), n2(v.min()), "u25_weights.csv", f"{de}|reported|smallest absolute weight of {len(g)} benchmarks", T, P); add(f"wtd.desai.{nm}.max", v.max(), n2(v.max()), "u25_weights.csv", f"{de}|reported|largest absolute weight of {len(g)} benchmarks", T, P)
    add("wtd.desai.rest.max", rest, n2(rest), "u25_weights.csv", f"{de}|reported|largest absolute weight of the other columns", T, P)
    for nm, b in (("ifeval", "IFEval Raw"), ("musr", "MUSR Raw")):
        v = G.loc[(ol, b)]; add(f"wtd.oll2.{nm}.rep", v.weight_reported, sg(v.weight_reported), "u25_weights.csv", f"{ol}|{b}|weight_reported", T, P); add(f"wtd.oll2.{nm}.rank", v.weight, sg(v.weight), "u25_weights.csv", f"{ol}|{b}|weight on ranks", T, P)
    # ------------------------------------------------------------------ U26, pairs of benchmarks
    F, P = "u26_limits.csv", "u26_residual_pairs.py"; Q = pd.read_csv(f"{OUT}/u26_pairs.csv")
    for r in pd.read_csv(f"{OUT}/{F}").itertuples():
        k = f"pr.{DS[r.dataset]}.{SN[r.scale]}"; rk = f"{r.dataset}|{r.scale}"; add(k + ".n", r.n_pairs, str(r.n_pairs), F, rk + "|n_pairs", T, P); add(k + ".own", r.n_above_own_limit, str(r.n_above_own_limit), F, rk + "|n_above_own_limit", U, P); add(k + ".exp", r.expected_above_own_limit, str(int(round(r.expected_above_own_limit))), F, rk + "|expected_above_own_limit, rounded", T, P); add(k + ".exp.w", r.expected_above_own_limit, WORD[int(round(r.expected_above_own_limit))], F, rk + "|expected_above_own_limit, rounded, in words", T, P); add(k + ".max.n", r.n_above, WORD[r.n_above], F, rk + "|n_above", U, P)
    q = Q.set_index(["dataset", "scale", "a", "b"]).residual
    for k, d, a, b in (("pr.aa96.rank.tauif", "AA-96 (main grid)", "tau2", "ifbench"), ("pr.aa96.rank.hlecrit", "AA-96 (main grid)", "hle", "critpt"), ("pr.aa409.rank.hlecrit", "AA-409", "hle", "critpt"), ("pr.aa409.rank.tauif", "AA-409", "tau2", "ifbench"), ("pr.epoch.rank.fm", "Epoch benchmark table", "FrontierMath-Tier-4-v2-Private", "FrontierMath-Tiers-1-3-v2-Private")):
        v = q.get((d, "rank", a, b), q.get((d, "rank", b, a))); add(k, v, n2(v), "u26_pairs.csv", f"{d}|rank|{a}|{b}|residual", T, P)
    # ------------------------------------------------------------------ U27, the checks when the number of abilities is known
    F, P = "u27_checks.csv", "u27_checks_known_processes.py"; rt = lambda r: f"r{int(round(100 * r)):03d}"; C = pd.read_csv(f"{OUT}/{F}")
    for r in C.itertuples():
        nm = ST[r.statistic]; f = FM[nm]; k = f"kp.{r.process}.{rt(r.r)}.{SN[r.scale]}.{nm}"; rk = f"{r.process}|{r.r}|{r.scale}|{r.statistic}"
        add(k, r.p50, f(r.p50), F, rk + "|p50", U, P); add(k + ".range", r.p95, rng(r.p05, r.p95, f), F, rk + "|p05 to p95", U, P, "central 90% of tables", r.p05, r.p95); add(k + ".lo", r.p05, f(r.p05), F, rk + "|p05", U, P); add(k + ".hi", r.p95, f(r.p95), F, rk + "|p95", U, P); add(k + ".reach", r.share_at_least_observed, rate(r.share_at_least_observed), F, rk + "|share_at_least_observed", U, P)
        if nm not in ("cong", "pos"):
            add(k + ".above", r.above_limit, rate(r.above_limit), F, rk + "|above_limit", U, P, "tables whose value exceeds the limit from their own one-dimension simulations, per cent")
    e = C[(C["scale"] == "rank") & (C.statistic == "eig2")]
    for pr, nm in (("simple", "simple"), ("fitted", "fit")):
        q = e[(e.process == pr) & (e.r >= 0.7)].median_limit; add(f"kp.{nm}.lim.min", q.min(), n2(q.min()), F, f"{pr}|rank|eig2|median_limit, min over r of at least 0.7", U, P); add(f"kp.{nm}.lim.max", q.max(), n2(q.max()), F, f"{pr}|rank|eig2|median_limit, max over r of at least 0.7", U, P)
    add("kp.n", C.n_tables.iloc[0], big(C.n_tables.iloc[0]), F, "n_tables", T, P); add("kp.nref", 200, "200", F, "one-dimension simulations per simulated table (NREF in the script)", T, P)
    F = "u27_passes.csv"; Z = pd.read_csv(f"{OUT}/{F}")
    for r in Z.itertuples():
        k = f"kp.{r.process}.{rt(r.r)}"; rk = f"{r.process}|{r.r}"
        for c, nm in (("eig2_both_rank", "size"), ("eig2_both_normal", "sizenrm"), ("congruence_85", "same"), ("checks_a_and_b_85", "both"), ("misfit_both_rank", "misfit"), ("common_both_rank", "common")):
            add(f"{k}.{nm}", getattr(r, c), rate(getattr(r, c)), F, f"{rk}|{c}", U, P, "tables, per cent")
    one = Z[Z.r == 1]; two = Z[(Z.process == "fitted") & (Z.r < 1)]
    for c, nm in (("checks_a_and_b_85", "both"), ("eig2_both_rank", "size"), ("misfit_both_rank", "misfit")):
        add(f"kp.one.{nm}.max", one[c].max(), rate(one[c].max()), F, f"r = 1|{c}|max over the two processes", U, P, "false alarms, per cent"); add(f"kp.fit2.{nm}.max", two[c].max(), rate(two[c].max()), F, f"fitted, r below 1|{c}|max", U, P); add(f"kp.fit2.{nm}.min", two[c].min(), rate(two[c].min()), F, f"fitted, r below 1|{c}|min", U, P)
    v = C[(C.process == "fitted") & (C.r < 1) & (C["scale"] == "rank") & (C.statistic == "misfit")].share_at_least_observed; add("kp.fit2.misreach.min", v.min(), rate(v.min()), "u27_checks.csv", "fitted, r below 1|rank|misfit|share_at_least_observed, min", U, P); add("kp.fit2.misreach.max", v.max(), rate(v.max()), "u27_checks.csv", "same, max", U, P)
    # ------------------------------------------------------------------ U28, the block statistic on ranks
    F, P = "u28_block_ranks.csv", "u28_block_ranks.py"; S = pd.read_csv(f"{OUT}/{F}"); x = S[S.marginals == "observed"].sort_values("rho")
    for r in x.itertuples():
        t = f"r{int(round(1000 * r.rho)):03d}"; add(f"calobs.rank.{t}.rate", r.rate_share_le_005, rate(r.rate_share_le_005), F, f"observed|raw|{r.rho}|rate_share_le_005", U, P)
    ok = x[(x.p_T_ge_observed >= 0.05) & (x.p_T_le_observed >= 0.05)].rho; fm = lambda v: f"{100 * v:.1f}".rstrip("0").rstrip("."); add("compat.rank.lo.pct", ok.min(), fm(ok.min()), F, "observed|smallest rho with both tail shares at least 0.05", U, P); add("compat.rank.hi.pct", ok.max(), fm(ok.max()), F, "observed|largest rho with both tail shares at least 0.05", U, P)
    if os.path.exists(f"{OUT}/u28_developer_limit.csv"):
        L = pd.read_csv(f"{OUT}/u28_developer_limit.csv"); O = pd.read_csv(f"{OUT}/u21_developer_limit.csv")
        for r in L.itertuples():
            add(f"dl.rank.{ {'raw': 'raw', 'dateadj': 'adj'}[r.dates] }.{UN[r.unit]}", r.share_with_that_median, p0(r.share_with_that_median), "u28_developer_limit.csv", f"rank|{r.dates}|{r.unit}|share_with_that_median", U, P)
        m = max(L[L.unit == "developer"].share_with_that_median.max(), O[O.unit == "developer"].share_with_that_median.max()); add("dl.max.dev", m, p0(m), "u28_developer_limit.csv; u21_developer_limit.csv", "developer|max over the reported scale, ranks and normal scores, unadjusted and date-adjusted", U, P)
    Y = pd.read_csv(f"{OUT}/archived_checks.csv"); v = Y[(Y.quantity == "date_r2_ols_one_factor_score") & (Y.grid == "G96")].value.iloc[0]; add("date.f1.g96", v, n2(v), "archived_checks.csv", "date_r2_ols_one_factor_score|G96, two decimals", T, "archived_checks.py")
    # ------------------------------------------------------------------ U24, the fall of H2(ii) on every scale
    F, P = "u24_share_fall.csv", "u24_small_additions.py"
    for r in pd.read_csv(f"{OUT}/{F}").itertuples():
        add(f"fall.{SN[r.scale]}.ci.{UN[r.unit]}", r.fall_points, rng(r.ci_lo, r.ci_hi, lambda y: f"{y:.1f}"), F, f"{r.scale}|{r.unit}", U, P, "interval of the fall in points, B = 2,000", r.ci_lo, r.ci_hi, unit="B=2000")
    # ------------------------------------------------------------------ U29, the reasoning factor of Burnell et al.
    if os.path.exists(f"{OUT}/u29_loadings.csv"):
        F, P = "u29_loadings.csv", "u29_helm_reasoning_factor.py"; H = pd.read_csv(f"{OUT}/{F}").set_index("task"); G = pd.read_csv(f"{OUT}/u29_congruence.csv").set_index("comparison"); I = pd.read_csv(f"{OUT}/u29_simulation.csv").set_index("factors_in_the_simulation"); J = pd.read_csv(f"{OUT}/u29_leave_one_out.csv")
        for t, k in TASK.items():
            for h, s in (("identity", "rep"), ("rank", "rank"), ("normal", "nrm")):
                for f_, g in FAC.items():
                    v = H.loc[t, f"{h}_{f_}"]; add(f"h3.{k}.{s}.{g}", v, sg(v), F, f"{t}|{h}_{f_}", T, P)
            v = H.loc[t, "share_of_models_in_lowest_quarter"]; add(f"h3.{k}.low", v, p0(v), F, f"{t}|share_of_models_in_lowest_quarter", T, P)
        for c, k in (("reported scale, our fit with the printed loadings", "printed"), ("rank with the reported scale", "rank"), ("normal with the reported scale", "nrm")):
            for f_, g in FAC.items():
                v = G.loc[c, f_]; add(f"h3.cong.{k}.{g}", v, n2(v), "u29_congruence.csv", f"{c}|{f_}", T, P)
        v = float(np.corrcoef(H.identity_reasoning, H.share_of_models_in_lowest_quarter)[0, 1]); add("h3.lowcorr", v, n2(v), F, "correlation of identity_reasoning with share_of_models_in_lowest_quarter over the 27 tasks", T, P); v = float(np.corrcoef(H.rank_reasoning, H.share_of_models_in_lowest_quarter)[0, 1]); add("h3.lowcorr.rank", v, n2(v), F, "the same with rank_reasoning", T, P)
        for k_, w in ((1, "one"), (2, "two")):
            for c, nm in (("share_85", "s85"), ("share_95", "s95")):
                add(f"h3.sim.{w}.{nm}", I.loc[k_, c], rate(I.loc[k_, c]), "u29_simulation.csv", f"{k_}|{c}", U, P, "simulated tables without a reasoning factor whose best-matching factor has at least this congruence, per cent")
            add(f"h3.sim.{w}.p50", I.loc[k_, "p50"], n2(I.loc[k_, "p50"]), "u29_simulation.csv", f"{k_}|p50", U, P)
        add("h3.sim.n", I.n_tables.max(), big(I.n_tables.max()), "u29_simulation.csv", "n_tables", T, P)
        for c, nm in (("congruence_reasoning", "cong"), ("gsm8k_rank_reasoning", "gsm8k"), ("math_rank_reasoning", "math"), ("gsm8k_reported_reasoning", "gsm8krep"), ("math_reported_reasoning", "mathrep")):
            add(f"h3.loo.{nm}.min", J[c].min(), sg(J[c].min()), "u29_leave_one_out.csv", f"{c}|min over the 29 fits", T, P); add(f"h3.loo.{nm}.max", J[c].max(), sg(J[c].max()), "u29_leave_one_out.csv", f"{c}|max over the 29 fits", T, P)
