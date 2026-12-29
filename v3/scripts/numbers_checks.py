"""Keys for the follow-ups U14 to U23, which answer questions about the draft of 28 December 2026.

make_numbers.main() calls register_checks() with its own add() and formatters, so every key lands in the one sheet.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, numpy as np, pandas as pd

SN = {"reported": "rep", "logit": "logit", "rank": "rank", "normal": "nrm"}; DN = {"raw": "raw", "dateadj": "adj"}; HN = {"identity": "rep", "normal": "nrm"}
SHORT = {"gdpval_elo": "gdpval", "terminalbenchV21": "tbv21", "tauBanking": "tau3", "tau2": "tau2", "gpqa": "gpqa", "hle": "hle", "omniscience": "omni", "ifbench": "ifbench", "lcr": "lcr", "scicode": "scicode", "critpt": "critpt", "terminalbenchHard": "tbhard"}
DS = {"AA-96 (main grid)": "aa96", "AA-409": "aa409", "Open LLM Leaderboard v2": "oll2", "Desai et al., all columns": "desaiall", "Desai et al., capability tests": "desaicap", "Epoch benchmark table": "epoch", "HELM (Burnell et al.), complete tasks": "helm"}
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
UN = {"base_model": "base", "configuration": "cfg", "developer": "dev"}; T, U = "recomputed", "statistically_reproduced"


def big(n):
    return f"{int(n):,}".replace(",", "{,}")


def rng(a, b, f):
    return f"[{f(a)}, {f(b)}]"


def register_checks(add, s3, ci, num, pct, OUT):
    p0 = lambda x: pct(x, 0); n2 = lambda x: num(x, 2); n1 = lambda x: num(x, 1); rate = lambda x: "0" if x == 0 else ("100" if x == 1 else (pct(x, 1) if x < 0.0995 or x > 0.995 else pct(x, 0)))
    # ------------------------------------------------------------------ U14, battery and rows
    F, P = "u14_battery.csv", "u14_battery_and_rules.py"; B = pd.read_csv(f"{OUT}/{F}"); tok = {**SHORT, "none": "none", "ten strongest configurations": "strong", "ten weakest configurations": "weak"}; ST = {"parabola": ("par", p0), "eig2": ("eig2", n2), "axis_skew": ("skew", n2)}
    for r in B[(B.grid == "G96") & B.statistic.isin(ST)].itertuples():
        nm, f = ST[r.statistic]; k = f"loo.{tok[r.dropped]}.{SN[r.scale]}.{nm}"; rk = f"G96|{r.dropped}|{r.scale}|{r.statistic}"
        add(k, r.observed, f(r.observed), F, rk + "|observed", T, P)
        if r.ref_p50 == r.ref_p50:
            add(k + ".ref", r.ref_p50, f"{f(r.ref_p50)} {rng(r.ref_p05, r.ref_p95, f)}", F, rk + "|p50 [p05, p95]", U, P, "median and central 90% of one dimension", r.ref_p05, r.ref_p95); add(k + ".lim", r.ref_p95, f(r.ref_p95), F, rk + "|ref_p95", U, P); add(k + ".pge", r.share_of_samples_at_least, rate(r.share_of_samples_at_least), F, rk + "|share_of_samples_at_least", U, P)
    o = B[(B.grid == "G96") & (B["scale"] == "reported") & (B.statistic == "parabola") & B.dropped.isin(SHORT) & ~B.dropped.isin(["critpt", "ifbench"])].observed
    add("loo.other.min", o.min(), p0(o.min()), F, "G96|reported|parabola|min over the ten single benchmarks other than CritPt and IFBench", T, P); add("loo.other.max", o.max(), p0(o.max()), F, "same, max", T, P)
    X = pd.read_csv(__import__("v3paths").DATA).dropna(subset=list(SHORT)); z, c = int((X.critpt == 0).sum()), int((X.critpt < 0.005).sum()); add("logit.ties.added", c - z, str(c - z), "aa_analysis_models.csv", "critpt below 0.005 minus critpt equal to 0", T, "numbers_checks.py")
    from scipy import stats as st
    N = {c: float(st.skew(st.norm.ppf((st.rankdata(X[c]) - 0.5) / len(X)))) for c in SHORT}; add("skewnrm.critpt", N["critpt"], f"$+${N['critpt']:.2f}", "aa_analysis_models.csv", "skewness of the normal scores of CritPt", T, "numbers_checks.py"); m = max(abs(v) for c, v in N.items() if c != "critpt"); add("skewnrm.other.max", m, n2(m), "aa_analysis_models.csv", "largest absolute skewness of the normal scores of the other eleven", T, "numbers_checks.py")
    C5 = pd.read_csv(f"{OUT}/u5_transforms_rules.csv"); m = C5[C5.grid == "G96"].chi2_k1.min(); add("sc.g96.chi2k1.min", m, num(m, 0), "u5_transforms_rules.csv", "G96|chi2_k1|min over scales and dates", T, "u5_transforms.py")
    Q = pd.read_csv(f"{OUT}/v1_canonical_check.csv"); m = Q[Q.learner == "rf"].max_dev_test_mse.max(); add("check.canon.rf.dec", m, num(m, 3), "v1_canonical_check.csv", "rf|max deviation of test MSE from the archived table", U, "v1_merge_trees.py")
    Q = pd.read_csv(f"{OUT}/archived_checks.csv"); n_ = Q[(Q.quantity == "date_r2_ols_dominant_factor_k3_oblimin") & (Q.grid == "G96")].note.item(); v = sorted(float(x) for x in n_[n_.index("[") + 1:n_.index("]")].split(","))
    for i_, w_ in ((0, "third"), (1, "second"), (2, "first")): add(f"dater2.k3.{w_}", v[i_], n2(v[i_]), "archived_checks.csv", "date_r2_ols_dominant_factor_k3_oblimin|G96|note", T, "archived_checks.py", "R2 of each of three factor scores on release date")
    C6, D6, E6 = pd.read_csv(f"{OUT}/u6_block_summary.csv"), pd.read_csv(f"{OUT}/u6b_block_summary.csv"), pd.read_csv(f"{OUT}/u28_block_ranks.csv")
    for q, nm in ((0.2, "bound20"), (0.15, "bound15")):
        m = max(C6[(C6["scale"] == "dateadj") & (C6.rho == q)].p_T_le_observed.max(), D6[D6.rho == q].p_T_le_observed.max(), E6[(E6.rho == q) & ((E6.marginals == "observed") | (E6["scale"] == "dateadj"))].p_T_le_observed.max()); add(f"{nm}.max", m, pct(m, 1), "u6_block_summary.csv; u6b_block_summary.csv; u28_block_ranks.csv", f"p_T_le_observed at rho {q}|max over the reported scale, ranks and normal scores, unadjusted and date-adjusted", U, "u6_block_sim.py", "simulated tables with a T as low as the observed one, per cent")
    # ------------------------------------------------------------------ U14, rules on every table
    F = "u14_rules.csv"; R = pd.read_csv(f"{OUT}/{F}")
    for r in R[R.dataset.isin(DS)].itertuples():
        k = f"rule.{DS[r.dataset]}.{SN[r.scale]}"; rk = f"{r.dataset}|{r.scale}"
        for c, nm in (("k_pa", "pa"), ("k_map", "map"), ("k_kaiser", "kaiser")):
            v = int(getattr(r, c)); add(f"{k}.{nm}", v, str(v), F, f"{rk}|{c}", T, P); add(f"{k}.{nm}.w", v, WORD[v], F, f"{rk}|{c}, in words", T, P)
    F = "u14_rules_bootstrap.csv"; Q = pd.read_csv(f"{OUT}/{F}")
    for r in Q[Q.dataset.isin(DS) & Q["scale"].isin(SN)].itertuples():
        add(f"rule.{DS[r.dataset]}.{SN[r.scale]}.pa.two", r.share_two_or_more, p0(r.share_two_or_more), F, f"{r.dataset}|{r.scale}|share_two_or_more", U, P, "resamples of models in which parallel analysis keeps two or more factors, per cent")
    # ------------------------------------------------------------------ U14, the bent average by target, and the remainder
    F = "u14_bent_targets.csv"; W = pd.read_csv(f"{OUT}/{F}"); tk = {**SHORT, "other eight": "non", "other eight without CritPt": "seven", "economic four": "econ"}
    for r in W[W.unit.isin(["configuration", "developer"])].itertuples():
        a, b = r.contrast.split("->"); k = f"bt.{a}-{b}.{tk[r.targets]}"; rk = f"{r.contrast}|{r.targets}"
        if r.unit == "configuration":
            add(k, r.dmse, s3(r.dmse), F, rk, T, P)
            if a == "k3":
                add(f"bt.bent-k3.{tk[r.targets]}", -r.dmse, s3(-r.dmse), F, rk + ", sign turned", T, P); add(f"bt.bent-k3.{tk[r.targets]}.ci.cfg", -r.dmse, ci(-r.ci_hi, -r.ci_lo), F, rk + "|configuration, sign turned", U, P, "interval, B = 200,000", -r.ci_hi, -r.ci_lo, unit="B=200000")
        add(f"{k}.ci.{UN[r.unit]}", r.dmse, ci(r.ci_lo, r.ci_hi), F, f"{rk}|{r.unit}", U, P, "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000")
    c = W[(W.contrast == "k3->bent") & (W.unit == "configuration")].set_index("targets").dmse; s = c["critpt"] / 8 / c["other eight"]; add("bt.critpt.share", s, p0(s), F, "k3->bent|CritPt over the sum of the eight", T, P, "share of the gain that CritPt supplies, per cent")
    F = "u14_remainder.csv"; M = pd.read_csv(f"{OUT}/{F}").set_index("dropped")
    for d, nm in (("none", "none"), ("ifbench", "ifbench"), ("ifbench+tau2", "both")):
        r = M.loc[d]; add(f"rem.{nm}.chi2", r.chi2, num(r.chi2, 0), F, f"{d}|chi2", T, P); add(f"rem.{nm}.df", r.df, str(int(r.df)), F, f"{d}|df", T, P); add(f"rem.{nm}.max", r.ref_chi2_max, num(r.ref_chi2_max, 0), F, f"{d}|ref_chi2_max", U, P); add(f"rem.{nm}.bic", r.k_bic, WORD[int(r.k_bic)], F, f"{d}|k_bic", T, P); add(f"rem.{nm}.par", r.parabola, p0(r.parabola), F, f"{d}|parabola", T, P)
    add("rem.n", M.n_samples.iloc[0], big(M.n_samples.iloc[0]), F, "n_samples", T, P)
    # ------------------------------------------------------------------ U15, one reference on four scales, and its variants
    F, P = "u15_reference.csv", "u15_reference_variants.py"; R = pd.read_csv(f"{OUT}/{F}"); ST = {"parabola": ("par", p0), "eig2": ("eig2", n2), "axis_skew": ("skew", n2), "eig1_share": ("eig1", p0), "chi2_one_factor": ("chi2", lambda x: num(x, 0)), "mean_abs_residual": ("mar", lambda x: num(x, 3))}
    for r in R.itertuples():
        nm, f = ST[r.statistic]; k = f"one.{SN[r.scale]}.{nm}"; rk = f"{r.scale}|{r.statistic}"
        add(k + ".obs", r.observed, f(r.observed), F, rk + "|observed", T, P)
        for c, t in (("ref_p50", "p50"), ("ref_p95", "p95"), ("ref_max", "max")):
            add(f"{k}.{t}", getattr(r, c), f(getattr(r, c)), F, f"{rk}|{c}", U, P)
        add(k + ".range", r.ref_p95, rng(r.ref_p05, r.ref_p95, f), F, rk + "|p05 to p95", U, P, "central 90% of one dimension", r.ref_p05, r.ref_p95); add(k + ".pge", r.share_of_samples_at_least, rate(r.share_of_samples_at_least), F, rk + "|share_of_samples_at_least", U, P); n = int(round(r.share_of_samples_at_least * r.n_samples)); add(k + ".count", n, WORD.get(n, big(n)), F, rk + "|share_of_samples_at_least times n", U, P)
    add("one.n", R.n_samples.iloc[0], big(R.n_samples.iloc[0]), F, "n_samples", T, P); q = R[(R["scale"] == "reported") & (R.statistic == "eig2")].iloc[0]; add("one.rep.eig2.ratio", q.ref_p50 / q.observed, p0(q.ref_p50 / q.observed), F, "reported|eig2|ref_p50 over observed", U, P, "median size of the second eigenvalue in one dimension against the data, per cent")
    q = R[R.statistic == "chi2_one_factor"]; add("one.chi2.reached", int((q.ref_max >= q.observed).sum()), str(int((q.ref_max >= q.observed).sum())), F, "scales on which any sample reaches the observed chi-square", U, P)
    F = "u15_bic.csv"; K = pd.read_csv(f"{OUT}/{F}")
    for r in K.itertuples():
        k = f"one.{SN[r.scale]}"; add(k + ".bic.obs", r.k_bic_observed, WORD[int(r.k_bic_observed)], F, f"{r.scale}|k_bic_observed", T, P); add(k + ".bic.two", r.share_two_or_more, rate(r.share_two_or_more), F, f"{r.scale}|share_two_or_more", U, P); add(k + ".bic.three", r.share_three_or_more, rate(r.share_three_or_more), F, f"{r.scale}|share_three_or_more", U, P); add(k + ".bic.max", r.k_bic_max, WORD[int(r.k_bic_max)], F, f"{r.scale}|k_bic_max", U, P)
    add("one.nbic", K.n_samples.iloc[0], big(K.n_samples.iloc[0]), F, "n_samples", T, P)
    F = "u15_variants.csv"; V = pd.read_csv(f"{OUT}/{F}"); vt = {"main": "main", "calibrated": "cal", "t10": "t10", "t5": "t5", "t3": "t3", "t3 calibrated": "t3cal"}
    for r in V[V.statistic.isin(ST)].itertuples():
        nm, f = ST[r.statistic]; k = f"var.{vt[r.variant]}.{nm}"; rk = f"{r.variant}|{r.statistic}"; add(k + ".p50", r.ref_p50, f(r.ref_p50), F, rk + "|ref_p50", U, P); add(k, r.ref_p50, f"{f(r.ref_p50)} {rng(r.ref_p05, r.ref_p95, f)}", F, rk + "|p50 [p05, p95]", U, P, "median and central 90%", r.ref_p05, r.ref_p95); add(k + ".pge", r.share_of_samples_at_least, rate(r.share_of_samples_at_least), F, rk + "|share_of_samples_at_least", U, P)
    c = V[V.variant == "calibrated"].uniqueness_factor.iloc[0]; add("var.cal.c", c, n2(c), F, "calibrated|uniqueness_factor", U, P); add("var.n", V.n_samples.iloc[0], big(V.n_samples.iloc[0]), F, "n_samples", T, P)
    # ------------------------------------------------------------------ U16 and U17, the plan's unit
    F, P = "u16_rows.csv", "u16_base_models.py"; R = pd.read_csv(f"{OUT}/{F}").set_index("rows")
    add("pu.base96", R.loc["G96", "base_models_corrected_key"], str(R.loc["G96", "base_models_corrected_key"]), F, "G96|base_models_corrected_key", T, P); add("pu.n", R.loc["Gc", "n"], str(R.loc["Gc", "n"]), F, "Gc|n", T, P); add("pu.n86", R.loc["G86", "n"], str(R.loc["G86", "n"]), F, "G86|n", T, P); add("pu.n89", R.loc["G89", "n"], str(R.loc["G89", "n"]), F, "G89|n", T, P)
    v = int(R.loc["G89", "rows_with_borrowed_scores"]); add("pu.borrowed", v, WORD[v], F, "G89|rows_with_borrowed_scores, in words", T, P)
    F = "u16_plan.csv"; H = pd.read_csv(f"{OUT}/{F}")
    for g, t in (("Gc", "pu"), ("G86", "pu86"), ("G89", "pu89")):
        d = H[H.rows == g]; w = lambda q, unit="": d[(d.quantity == q) & ((d.unit == unit) if unit else d.unit.isna())].iloc[0]
        x = w("H1 share at three factors, raw"); add(f"{t}.h1", x.value, n1(x.value), F, f"{g}|H1 share at three factors, raw", T, P)
        x = w("H2(ii) drop, lowest discrepancy"); add(f"{t}.drop", x.value, n1(x.value), F, f"{g}|H2(ii) drop, lowest discrepancy", T, P)
        for un in ("configuration", "developer"):
            x = w("H2(ii) drop, single start", un); add(f"{t}.drop.ci.{UN[un]}", x.value, rng(x.ci_lo, x.ci_hi, lambda y: f"{y:+.1f}"), F, f"{g}|H2(ii) drop, single start|{un}", U, P, "interval, B = 2,000", x.ci_lo, x.ci_hi, unit="B=2000 draws of rows")
        x = w("H2(i) R2 of the one-factor score on release date"); add(f"{t}.date", x.value, n2(x.value), F, f"{g}|H2(i)", T, P)
        for h in SN:
            x = w(f"parabola share, {h}"); add(f"{t}.par.{SN[h]}", x.value, num(x.value, 0), F, f"{g}|parabola share, {h}", T, P)
            for s in DN:
                x = w(f"rank of the economic four of 495, {h}, {s}"); add(f"{t}.rank.{SN[h]}.{DN[s]}", x.value, str(int(x.value)), F, f"{g}|rank of the economic four, {h}, {s}", T, P)
    F, P = "u17_plan_unit.csv", "u17_plan_unit_scales.py"; A = pd.read_csv(f"{OUT}/{F}"); D = pd.read_csv(f"{OUT}/u17_plan_unit_fall.csv"); L = pd.read_csv(f"{OUT}/u17_plan_unit_rule.csv"); RT = {"Gc": "pu", "G86": "pu86"}; TS = {"economic5": "econ5", "economic4": "econ", "nonecon8": "non"}; LN = {"ridge": "ridge", "elasticnet": "enet"}; CN = {"mean->f1": "h4", "f1->k3": "step", "mean->k3": "three", "mean->raw": "all"}
    for r in A[A.target == "pooled"].itertuples():
        k = f"{RT[r.rows]}.{CN[r.contrast]}.{LN[r.learner]}.{SN[r.scale]}.{DN[r.dates]}.{TS[r.target_set]}"; rk = f"{r.rows}|{r.learner}|{r.dates}|{r.scale}|{r.contrast}|{r.target_set}"
        if r.unit == "base_model":
            add(k, r.dmse, s3(r.dmse), F, rk, T, P); add(k + ".abs", abs(r.dmse), num(abs(r.dmse), 3), F, rk + ", without its sign", T, P)
        add(f"{k}.ci.{UN[r.unit]}", r.dmse, ci(r.ci_lo, r.ci_hi), F, f"{rk}|{r.unit}", U, P, "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000")
    for r in D[D.learner == "ridge"].itertuples():
        k = f"{RT[r.rows]}.fall.{CN[r.contrast]}.{SN[r.scale]}.{DN[r.dates]}.{TS[r.target_set]}"; rk = f"{r.rows}|{r.learner}|{r.dates}|{r.scale}|{r.contrast}|{r.target_set}"
        if r.unit == "base_model":
            add(k, r.difference, s3(r.difference), "u17_plan_unit_fall.csv", rk, T, P, "gain on the reported scale minus the gain on the other scale")
        add(f"{k}.ci.{UN[r.unit]}", r.difference, ci(r.ci_lo, r.ci_hi), "u17_plan_unit_fall.csv", f"{rk}|{r.unit}", U, P, "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000")
    for r in L.itertuples():
        k = f"{RT[r.rows]}.rule.{LN[r.learner]}.{SN[r.scale]}.{DN[r.dates]}.{UN[r.unit]}"; rk = f"{r.rows}|{r.learner}|{r.dates}|{r.scale}|{r.unit}"; add(k + ".members", r.members_above_zero, WORD[int(r.members_above_zero)], "u17_plan_unit_rule.csv", rk + "|members_above_zero", U, P); add(k + ".met", int(r.H4_met), "met" if r.H4_met else "not met", "u17_plan_unit_rule.csv", rk + "|H4_met", U, P)
    m = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.dates == "raw") & (A.target == "pooled") & (A.unit == "base_model") & (A.target_set == "economic5")]
    d = m[(m.contrast == "mean->f1") & (m["scale"] != "reported")].dmse; add("pu.h4.other.min", d.min(), s3(d.min()), F, "Gc|ridge|raw|economic5|mean->f1|min over the three other scales", T, P); add("pu.h4.other.max", d.max(), s3(d.max()), F, "same, max", T, P)
    rep = m[(m.contrast == "mean->f1") & (m["scale"] == "reported")].dmse.item(); add("pu.h4.other.ratio", d.max() / rep, p0(d.max() / rep), F, "largest gain on another scale over the gain on the reported scale", T, P)
    d = m[m.contrast == "mean->raw"].dmse; add("pu.all.min", d.min(), s3(d.min()), F, "Gc|ridge|raw|economic5|mean->raw|min over scales", T, P); add("pu.all.max", d.max(), s3(d.max()), F, "same, max", T, P); add("pu.all.min.abs", d.min(), num(d.min(), 3), F, "same, min, without its sign", T, P); add("pu.all.max.abs", d.max(), num(d.max(), 3), F, "same, max, without its sign", T, P)
    d = A[(A.rows == "Gc") & (A.learner == "ridge") & (A.dates == "raw") & (A.target == "pooled") & (A.unit == "base_model") & (A.target_set == "nonecon8") & (A.contrast == "mean->raw")].dmse; add("pu.all.non.min", d.min(), s3(d.min()), F, "Gc|ridge|raw|nonecon8|mean->raw|min over scales", T, P); add("pu.all.non.max", d.max(), s3(d.max()), F, "same, max", T, P); add("pu.all.non.min.abs", d.min(), num(d.min(), 3), F, "same, min, without its sign", T, P); add("pu.all.non.max.abs", d.max(), num(d.max(), 3), F, "same, max, without its sign", T, P)
    d = D[(D.rows == "Gc") & (D.learner == "ridge") & (D.dates == "raw") & (D.contrast == "mean->f1") & (D.target_set == "economic5") & (D.unit == "base_model")].difference; add("pu.fall.min", d.min(), s3(d.min()), "u17_plan_unit_fall.csv", "Gc|ridge|raw|economic5|mean->f1|min over the three scales", T, P); add("pu.fall.max", d.max(), s3(d.max()), "u17_plan_unit_fall.csv", "same, max", T, P)
    # ------------------------------------------------------------------ U18, one reference per score table
    F, P = "u18_reference.csv", "u18_replication_reference.py"; R = pd.read_csv(f"{OUT}/{F}"); X15 = pd.read_csv(f"{OUT}/u15_reference.csv"); ST2 = {"parabola": ("par", p0), "eig2": ("eig2", n2), "axis_skew": ("skew", n2)}
    for r in R.itertuples():
        src, row, scr = F, r, P
        if r.dataset.startswith("AA-96"):                                   # the main table has its own run in U15, printed everywhere
            row = X15[(X15["scale"] == r.scale) & (X15.statistic == r.statistic)].iloc[0]; src, scr = "u15_reference.csv", "u15_reference_variants.py"
        nm, f = ST2[r.statistic]; k = f"rr.{DS[r.dataset]}.{SN[r.scale]}.{nm}"; rk = f"{r.dataset}|{r.scale}|{r.statistic}"
        add(k, row.observed, f(row.observed), src, rk + "|observed", T, scr); add(k + ".ref", row.ref_p50, f"{f(row.ref_p50)} {rng(row.ref_p05, row.ref_p95, f)}", src, rk + "|p50 [p05, p95]", U, scr, "median and central 90% of one dimension", row.ref_p05, row.ref_p95)
        for c, t in (("ref_p05", "p05"), ("ref_p50", "p50"), ("ref_p95", "p95")):
            add(f"{k}.{t}", row[c] if isinstance(row, pd.Series) else getattr(row, c), f(row[c] if isinstance(row, pd.Series) else getattr(row, c)), src, f"{rk}|{c}", U, scr)
        add(k + ".above", int(row.observed > row.ref_p95), "above" if row.observed > row.ref_p95 else "within", src, rk + "|observed against ref_p95", U, scr)
    e = R[(R.statistic == "eig2") & (R["scale"] == "normal")].set_index("dataset"); e = e.observed > e.ref_p95; main5 = ["AA-409", "Epoch benchmark table", "Open LLM Leaderboard v2", "Desai et al., all columns", "HELM (Burnell et al.), complete tasks"]; n = int(e[main5].sum())
    add("chk.pass.n", n, WORD[n], F, "further tables whose second eigenvalue on normal scores exceeds the 95th percentile of one dimension", U, P)
    # ------------------------------------------------------------------ U19, two abilities acquired one after the other
    F, P = "u19_two_abilities.csv", "u19_two_abilities.py"; A = pd.read_csv(f"{OUT}/{F}"); O = pd.read_csv(f"{OUT}/u19_own_variance.csv").set_index("r"); NM = {"parabola_reported": ("par.rep", p0), "parabola_normal": ("par.nrm", p0), "eig2_reported": ("eig2.rep", n2), "eig2_normal": ("eig2.nrm", n2), "axis_skew_reported": ("skew.rep", n2), "axis_skew_normal": ("skew.nrm", n2), "eig1_share_reported": ("eig1.rep", p0)}
    RA = {"rule_in_full": "rule", "eig2_normal_above_reference": "keep", "eig2_reported_above_reference": "keeprep", "k_bic_normal": "bic", "parabola_within_reference": "parok"}; rt = lambda r: f"r{int(round(100 * r)):03d}"
    for r in A.itertuples():
        k = f"two.{rt(r.r)}"; rk = f"{r.r}|{r.statistic}"
        if r.statistic in NM:
            nm, f = NM[r.statistic]; add(f"{k}.{nm}", r.p50, f(r.p50), F, rk + "|p50", U, P); add(f"{k}.{nm}.range", r.p95, rng(r.p05, r.p95, f), F, rk + "|p05 to p95", U, P, "central 90% of tables", r.p05, r.p95); add(f"{k}.{nm}.lo", r.p05, f(r.p05), F, rk + "|p05", U, P); add(f"{k}.{nm}.hi", r.p95, f(r.p95), F, rk + "|p95", U, P); add(f"{k}.{nm}.pge", r.share_at_least_observed, rate(r.share_at_least_observed), F, rk + "|share_at_least_observed", U, P)
        elif r.statistic in RA:
            add(f"{k}.{RA[r.statistic]}", r.rate, rate(r.rate), F, rk + "|rate", U, P, "tables, per cent")
    for r in O.itertuples():
        k = f"two.{rt(r.Index)}"; add(f"{k}.own.adv", r.own_variance_advanced, p0(r.own_variance_advanced), "u19_own_variance.csv", f"{r.Index}|own_variance_advanced", U, P); add(f"{k}.own.bas", r.own_variance_basic, p0(r.own_variance_basic), "u19_own_variance.csv", f"{r.Index}|own_variance_basic", U, P); add(f"{k}.rs", r.rank_correlation, n2(r.rank_correlation), "u19_own_variance.csv", f"{r.Index}|rank_correlation", U, P)
    add("two.n", A.n_tables.iloc[0], big(A.n_tables.iloc[0]), F, "n_tables", T, P)
    # ------------------------------------------------------------------ U20, tree learners on the plan's unit
    F, P = "u20_trees_repaired.csv", "u20_trees_repaired_rows.py"
    for r in pd.read_csv(f"{OUT}/{F}").query("target == 'pooled'").itertuples():
        k = f"pu.h4.{r.learner}.rep.raw.econ5"
        if r.unit == "base_model":
            add(k, r.dmse, s3(r.dmse), F, f"Gc|{r.learner}|pooled", T, P)
        add(f"{k}.ci.{UN[r.unit]}", r.dmse, ci(r.ci_lo, r.ci_hi), F, f"Gc|{r.learner}|pooled|{r.unit}", U, P, "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000")
    Z = pd.read_csv(f"{OUT}/{F}")
    for ln in ("rf", "gbm"):
        n = int((Z[(Z.learner == ln) & (Z.target != "pooled") & (Z.unit == "base_model")].ci_lo > 0).sum()); add(f"pu.rule.{ln}.members", n, WORD[n], F, f"Gc|{ln}|members with an interval above zero", U, P)
    # ------------------------------------------------------------------ U21, attainable correlation, developer limits, loadings, rotation
    P = "u21_rotation_and_bounds.py"; a = pd.read_csv(f"{OUT}/u21_attainable.csv").iloc[0]; add("att.max", a.highest_attainable, n2(a.highest_attainable), "u21_attainable.csv", "highest_attainable", T, P, "highest ordinary correlation that the two columns of scores allow"); add("att.share", a.share_of_attainable, p0(a.share_of_attainable), "u21_attainable.csv", "share_of_attainable", T, P)
    for r in pd.read_csv(f"{OUT}/u21_developer_limit.csv").itertuples():
        add(f"dl.{HN[r.transform]}.{DN[r.dates]}.{UN[r.unit]}", r.share_with_that_median, p0(r.share_with_that_median), "u21_developer_limit.csv", f"{r.transform}|{r.dates}|{r.unit}|share_with_that_median", U, P, "share whose median T equals the upper limit of the interval, per cent")
    for r in pd.read_csv(f"{OUT}/u21_specific_loadings.csv").itertuples():
        add(f"spl.{int(round(100 * r.share)):02d}", r.highest_loading, f"{r.lowest_loading:.2f} to {r.highest_loading:.2f}", "u21_specific_loadings.csv", f"{r.share}|lowest_loading, highest_loading", T, P)
    # ------------------------------------------------------------------ U23, processes fitted to the leaderboard's correlations
    if os.path.exists(f"{OUT}/u23_fitted_abilities.csv"):
        F, P = "u23_fitted_abilities.csv", "u23/run_fits.py"
        m = pd.read_csv(f"{OUT}/{F}").rms_residual; add("fit.rms.min", m.min(), num(m.min(), 3), F, "rms_residual|min over r", T, P); add("fit.rms.max", m.max(), num(m.max(), 3), F, "rms_residual|max over r", T, P)
        for r in pd.read_csv(f"{OUT}/{F}").itertuples():
            k = f"fit.{rt(r.r)}"; rk = f"{r.r}|{r.statistic}"
            if r.statistic in NM:
                nm, f = NM[r.statistic]; add(f"{k}.{nm}", r.p50, f(r.p50), F, rk + "|p50", U, P); add(f"{k}.{nm}.range", r.p95, rng(r.p05, r.p95, f), F, rk + "|p05 to p95", U, P, "central 90% of tables", r.p05, r.p95); add(f"{k}.{nm}.lo", r.p05, f(r.p05), F, rk + "|p05", U, P); add(f"{k}.{nm}.hi", r.p95, f(r.p95), F, rk + "|p95", U, P)
            elif r.statistic in RA:
                add(f"{k}.{RA[r.statistic]}", r.rate, rate(r.rate), F, rk + "|rate", U, P, "tables, per cent")
    # ------------------------------------------------------------------ U40, economic benchmarks predicted from the non-economic ones
    F, P = "u40_academic_predictors.csv", "u40_academic_predictors.py"
    if os.path.exists(f"{OUT}/{F}"):
        A = pd.read_csv(f"{OUT}/{F}"); n2_ = lambda v: f"{v:.2f}"
        for pool, k in (("nonecon8", "eight"), ("nonecon7", "seven")):
            s = A[A.pool == pool]
            for r in s.itertuples():
                add(f"ac.{k}.{SHORT[r.target]}", r.r2, n2_(r.r2), F, f"{pool}|{r.target}|r2", T, P)
                for u, w in UN.items():
                    lo, hi = getattr(r, f"ci_lo_{u}"), getattr(r, f"ci_hi_{u}"); add(f"ac.{k}.{SHORT[r.target]}.ci.{w}", r.r2, rng(lo, hi, n2_), F, f"{pool}|{r.target}|{u}", U, P, "held-out R-squared, B = 2,000", lo, hi, unit="B=2000")
            add(f"ac.{k}.min", s.r2.min(), n2_(s.r2.min()), F, f"{pool}|min r2", T, P); add(f"ac.{k}.max", s.r2.max(), n2_(s.r2.max()), F, f"{pool}|max r2", T, P)
            add(f"ac.{k}.unmin", 1 - s.r2.max(), p0(1 - s.r2.max()), F, f"{pool}|1 - max r2, per cent", T, P); add(f"ac.{k}.unmax", 1 - s.r2.min(), p0(1 - s.r2.min()), F, f"{pool}|1 - min r2, per cent", T, P)
    N1, N2 = pd.read_csv(f"{OUT}/u6b_block_summary.csv"), pd.read_csv(f"{OUT}/u28_block_ranks.csv"); q = N2[(N2.marginals == "observed") & (N2["scale"] == "raw")]
    m = max(N1[(N1.marginals == "observed") & (N1.rho == 0.15)].p_T_le_observed.max(), q[q.rho == 0.15].p_T_le_observed.max()); add("bound15.raw.max", m, f"{np.ceil(1000 * m) / 10:.1f}", "u6b_block_summary.csv; u28_block_ranks.csv", "p_T_le_observed at rho 0.15|max over the reported scale, ranks and normal scores, unadjusted, per cent, rounded up", U, "u28_block_ranks.py")
    v = q[q.rho == 0].p_T_ge_observed.iloc[0]; add("calobs.rank.r000.pTge", v, pct(v, 1), "u28_block_ranks.csv", "observed|raw|rho 0|p_T_ge_observed, per cent", U, "u28_block_ranks.py")
