"""Build the single sheet of numbers that the paper and the notes quote.

Reads the result tables of this round and writes
  numbers_all.csv        every key with its value, formatted string, source file and row key
  numbers.tex            \\defnum{key}{string} for every key (the paper prints numbers only through \\V{key})
NUMBERS_REGISTER.csv is the subset of numbers_all.csv that the paper or the notes use (see build_register.py).
No number is typed by hand here: each comes from a table that a script of this round wrote.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, sys, json, math, numpy as np, pandas as pd
from v3paths import RESULTS as OUT
REG = {}
SHORT = {"gdpval_elo": "gdpval", "terminalbenchV21": "tbv21", "tauBanking": "tau3", "tau2": "tau2", "gpqa": "gpqa", "hle": "hle",
         "omniscience": "omni", "ifbench": "ifbench", "lcr": "lcr", "scicode": "scicode", "critpt": "critpt",
         "terminalbenchHard": "tbhard"}
TSET = {"economic4": "econ", "nonecon8": "non", "all12": "all", "economic5": "econ5"}
UNITS = {"configuration": "cfg", "base_model": "base", "developer": "dev"}


def exists(name):
    return os.path.exists(f"{OUT}/{name}")


def add(key, value, text, file, row_key, tier, script, quantity="", lo=None, hi=None, unit="", grid=""):
    key = key.replace("_", "")          # keys become TeX control-sequence names; keep them free of underscores
    assert key not in REG, f"duplicate key {key}"
    REG[key] = dict(id=key, quantity=quantity, value=value, ci_lo=lo, ci_hi=hi, unit=unit, grid=grid, script=script,
                    output_file=file, row_key=row_key, tier=tier, text=text)


def s3(x):   # signed, three decimals
    return f"{x:+.3f}"


def u3(x):   # unsigned, three decimals
    return f"{x:.3f}"


def ci(lo, hi, f=s3):
    return f"[{f(lo)}, {f(hi)}]"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def num(x, d):
    return f"{x:.{d}f}"


_IDX = {}
PATCH_LOG = {}


def ctab(file):
    """Read a contrast table and attach the B = 200,000 limits of bigB_all.csv where a row has them (see bigb.py)."""
    import bigb
    if "idx" not in _IDX:
        _IDX["idx"] = bigb.load(OUT)
    C, st = bigb.patch(pd.read_csv(f"{OUT}/{file}"), _IDX["idx"])
    PATCH_LOG[file] = st
    return C


def contrast_table(file, script, prefix, key_cols, tier="statistically_reproduced"):
    """Register every row of a contrast table. key_cols builds the middle of the key from the row."""
    if not exists(file):
        return 0
    C = ctab(file); n = 0
    for r in C.itertuples():
        a, b = r.contrast.split("->")
        tgt = TSET[r.target_set] if r.target == "pooled" else SHORT[r.target]
        mid = key_cols(r)
        if mid is None:
            continue
        key = f"{prefix}.{mid}.{a}-{b}.{tgt}".replace("_", "")
        if key in REG:
            continue
        rk = f"{mid}|{r.contrast}|{r.target_set}|{r.target}"
        add(key, r.dmse, s3(r.dmse), file, rk, "recomputed", script, "dMSE", unit="standardised MSE", grid=r.grid)
        big = int(r.ci_B) == 200000
        for u, su in UNITS.items():
            lo, hi = getattr(r, f"ci_lo_{u}"), getattr(r, f"ci_hi_{u}")
            add(f"{key}.ci.{su}", r.dmse, ci(lo, hi), "bigB_all.csv" if big else file, rk, tier, "bigB_all.py" if big else script,
                f"dMSE interval, {u}, B = {int(r.ci_B)}", lo, hi, unit=f"B={int(r.ci_B)}", grid=r.grid)
        n += 1
    return n


def main():
    # ------------------------------------------------------------------ plan hash and fixed design constants
    import hashlib
    h = hashlib.sha256(open(f"{OUT}/PLAN_v3_round1.md", "rb").read()).hexdigest()
    add("plan.hash", h, h, "PLAN_v3_round1.md", "sha256", "recomputed", "make_numbers.py", "SHA-256 of the frozen plan")
    add("plan.hash.a", h[:32], h[:32], "PLAN_v3_round1.md", "sha256[:32]", "recomputed", "make_numbers.py")
    add("plan.hash.b", h[32:], h[32:], "PLAN_v3_round1.md", "sha256[32:]", "recomputed", "make_numbers.py")
    add("blocks.four", math.comb(12, 4), str(math.comb(12, 4)), "(arithmetic)", "C(12,4)", "recomputed", "make_numbers.py")
    add("blocks.five", math.comb(12, 5), str(math.comb(12, 5)), "(arithmetic)", "C(12,5)", "recomputed", "make_numbers.py")

    # ------------------------------------------------------------------ sample (archived checks, V4)
    import v3core as vc
    df = vc.load()
    raw_n = len(pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(vc.DATA)), "raw", "aa_models_raw_parsed.csv")))
    add("n.parsed", raw_n, str(raw_n), "data/raw/aa_models_raw_parsed.csv (archived)", "rows", "recomputed", "make_numbers.py", "configurations parsed")
    add("n.retained", len(df), str(len(df)), "aa_analysis_models.csv", "rows", "recomputed", "v3core.py")
    sparse = df[["gdpval_elo", "terminalbenchV21", "tauBanking"]].notna().all(axis=1).sum()
    add("n.sparse3", int(sparse), str(int(sparse)), "aa_analysis_models.csv", "rows complete on three sparse economic benchmarks", "recomputed", "v3_v4.py")
    A = pd.read_csv(f"{OUT}/archived_checks.csv").set_index(["quantity", "grid"])
    def ac(q, g): return A.loc[(q, g), "value"]
    for g, sg in (("G96", "g96"), ("G89", "g89")):
        add(f"n.{sg}", int(ac("n_rows", g)), str(int(ac("n_rows", g))), "archived_checks.csv", f"n_rows|{g}", "recomputed", "archived_checks.py")
        add(f"n.{sg}.base", int(ac("n_base_models", g)), str(int(ac("n_base_models", g))), "archived_checks.csv", f"n_base_models|{g}", "recomputed", "archived_checks.py")
        add(f"n.{sg}.dev", int(ac("n_developers", g)), str(int(ac("n_developers", g))), "archived_checks.csv", f"n_developers|{g}", "recomputed", "archived_checks.py")
        add(f"{sg}.top3.rows", int(ac("rows_top3_developers", g)), str(int(ac("rows_top3_developers", g))), "archived_checks.csv", f"rows_top3_developers|{g}", "recomputed", "archived_checks.py")
        add(f"kmo.{sg}", ac("kmo", g), u3(ac("kmo", g)), "archived_checks.csv", f"kmo|{g}", "recomputed", "archived_checks.py")
        add(f"spearman.mean.{sg}", ac("mean_offdiag_spearman", g), num(ac("mean_offdiag_spearman", g), 2), "archived_checks.csv", f"mean_offdiag_spearman|{g}", "recomputed", "archived_checks.py")
        add(f"pearson.mean.{sg}", ac("mean_offdiag_pearson", g), num(ac("mean_offdiag_pearson", g), 2), "archived_checks.csv", f"mean_offdiag_pearson|{g}", "recomputed", "archived_checks.py")
        for q, sk in (("date_r2_ols_dominant_factor_k3_oblimin", "dater2.k3dom"), ("date_r2_ols_one_factor_score", "dater2.f1"),
                      ("date_r2_ols_first_principal_component", "dater2.pc1"), ("date_r2_ols_mean_index", "dater2.mean"),
                      ("one_factor_loading_min", "load1.min"), ("one_factor_loading_max", "load1.max")):
            add(f"{sk}.{sg}", ac(q, g), u3(ac(q, g)) if "load1" not in sk else num(ac(q, g), 2), "archived_checks.csv", f"{q}|{g}", "recomputed", "archived_checks.py")
        for c, sc in SHORT.items():
            v = ac(f"one_factor_loading_{c}", g)
            add(f"load1.{sc}.{sg}", v, num(v, 2), "archived_checks.csv", f"one_factor_loading_{c}|{g}", "recomputed", "archived_checks.py")
            v = ac(f"date_r2_ols_benchmark_{c}", g)
            add(f"dater2.bench.{sc}.{sg}", v, num(v, 2), "archived_checks.csv", f"date_r2_ols_benchmark_{c}|{g}", "recomputed", "archived_checks.py")
    add("g96.top3.share", ac("rows_top3_developers", "G96") / ac("n_rows", "G96"), pct(ac("rows_top3_developers", "G96") / ac("n_rows", "G96"), 0),
        "archived_checks.csv", "rows_top3_developers/n_rows|G96", "recomputed", "archived_checks.py")
    add("g96.multi.base", int(ac("base_models_with_several_rows", "G96")), str(int(ac("base_models_with_several_rows", "G96"))), "archived_checks.csv", "base_models_with_several_rows|G96", "recomputed", "archived_checks.py")
    arch = json.load(open(os.path.join(os.path.dirname(vc.DATA), "task1_structure_results.json")))
    add("spearman.mean.pairwise421", arch["mean_offdiag_spearman"], num(arch["mean_offdiag_spearman"], 2), "data/processed/task1_structure_results.json (archived)", "mean_offdiag_spearman", "regenerated", "archived")
    S = pd.read_csv(f"{OUT}/v4_sample.csv").set_index("quantity")
    add("n.outside", int(S.loc["n", "outside_325"]), str(int(S.loc["n", "outside_325"])), "v4_sample.csv", "n|outside_325", "recomputed", "v3_v4.py")
    def nice_date(s):
        d = pd.Timestamp(s); return f"{d.day} {d.strftime('%B %Y')}"
    add("v4.release.median.in", S.loc["release_median", "in_96"], nice_date(S.loc["release_median", "in_96"]), "v4_sample.csv", "release_median|in_96", "recomputed", "v3_v4.py")
    add("v4.release.median.out", S.loc["release_median", "outside_325"], nice_date(S.loc["release_median", "outside_325"]), "v4_sample.csv", "release_median|outside_325", "recomputed", "v3_v4.py")
    for q, k in (("share_reasoning", "reasoning"), ("share_open_weights", "open"), ("share_parameter_count_known", "params")):
        add(f"v4.{k}.in", float(S.loc[q, "in_96"]), pct(float(S.loc[q, "in_96"]), 0), "v4_sample.csv", f"{q}|in_96", "recomputed", "v3_v4.py")
        add(f"v4.{k}.out", float(S.loc[q, "outside_325"]), pct(float(S.loc[q, "outside_325"]), 0), "v4_sample.csv", f"{q}|outside_325", "recomputed", "v3_v4.py")
    add("v4.dev.in", int(S.loc["developers", "in_96"]), str(int(S.loc["developers", "in_96"])), "v4_sample.csv", "developers|in_96", "recomputed", "v3_v4.py")
    add("v4.dev.out", int(S.loc["developers", "outside_325"]), str(int(S.loc["developers", "outside_325"])), "v4_sample.csv", "developers|outside_325", "recomputed", "v3_v4.py")
    smd = [float(S.loc[f"mean_z_{c}", "note"].split("SMD ")[1]) for c in vc.DENSE9]
    add("v4.smd.min", min(smd), num(min(smd), 2), "v4_sample.csv", "min SMD over nine dense benchmarks", "recomputed", "v3_v4.py")
    add("v4.smd.max", max(smd), num(max(smd), 2), "v4_sample.csv", "max SMD over nine dense benchmarks", "recomputed", "v3_v4.py")
    for c, v in zip(vc.DENSE9, smd):
        add(f"v4.smd.{SHORT[c]}", v, num(v, 2), "v4_sample.csv", f"mean_z_{c}|SMD", "recomputed", "v3_v4.py")
    seven = pd.read_csv(f"{OUT}/v4_in103_not96.csv")
    add("v4.in103not96", len(seven), str(len(seven)), "v4_in103_not96.csv", "rows", "recomputed", "v3_v4.py")

    # ------------------------------------------------------------------ descriptives of the main grid
    from scipy.stats import skew, chi2 as chi2dist
    G96_ = vc.grid(df, "G96"); Z96 = vc.zmat(G96_[vc.PRIMARY].values); Rr = np.corrcoef(Z96, rowvar=False); Ra = np.corrcoef(vc.date_adjust(Z96, G96_["days"].values), rowvar=False)
    iu = np.triu_indices(12, 1)
    for nm, M_ in (("raw", Rr), ("adj", Ra)):
        add(f"pearson.{nm}.min.g96", M_[iu].min(), num(M_[iu].min(), 2), "aa_analysis_models.csv", f"min off-diagonal Pearson, {nm}, G96", "recomputed", "make_numbers.py")
        add(f"pearson.{nm}.max.g96", M_[iu].max(), num(M_[iu].max(), 2), "aa_analysis_models.csv", f"max off-diagonal Pearson, {nm}, G96", "recomputed", "make_numbers.py")
        add(f"pearson.{nm}.mean.g96", M_[iu].mean(), num(M_[iu].mean(), 2), "aa_analysis_models.csv", f"mean off-diagonal Pearson, {nm}, G96", "recomputed", "make_numbers.py")
        add(f"pearson.{nm}.neg.g96", int((M_[iu] < 0).sum()), str(int((M_[iu] < 0).sum())), "aa_analysis_models.csv", f"negative off-diagonal Pearson correlations, {nm}, G96", "recomputed", "make_numbers.py")
    n_, p_ = Z96.shape; bart = -(n_ - 1 - (2 * p_ + 5) / 6) * np.log(np.linalg.det(Rr)); bdf = p_ * (p_ - 1) // 2
    add("bartlett.chi2.g96", bart, f"{bart:,.0f}".replace(",", "{,}"), "aa_analysis_models.csv", "Bartlett statistic, G96", "recomputed", "make_numbers.py")
    add("bartlett.df", bdf, str(bdf), "(arithmetic)", "p(p-1)/2", "recomputed", "make_numbers.py")
    assert chi2dist.sf(bart, bdf) < 1e-6
    sk = {c: float(skew(G96_[c].values.astype(float))) for c in vc.PRIMARY}
    for c, v in sk.items():
        add(f"skew.{SHORT[c]}.g96", v, f"{v:+.2f}", "aa_analysis_models.csv", f"Fisher skewness of {c}, G96", "recomputed", "make_numbers.py")
    add("skew.max.g96", max(sk.values()), f"{max(sk.values()):.1f}", "aa_analysis_models.csv", f"largest skewness, G96 ({max(sk, key=sk.get)})", "recomputed", "make_numbers.py")
    add("overlap.min", min(int(df[[a, b]].notna().all(axis=1).sum()) for i, a in enumerate(vc.PRIMARY) for b in vc.PRIMARY[i + 1:]),
        str(min(int(df[[a, b]].notna().all(axis=1).sum()) for i, a in enumerate(vc.PRIMARY) for b in vc.PRIMARY[i + 1:])), "aa_analysis_models.csv", "smallest pairwise overlap among the twelve primary benchmarks, 421 rows", "recomputed", "make_numbers.py")
    add("n.g96.mmmu", int(G96_["mmmuPro"].notna().sum()), str(int(G96_["mmmuPro"].notna().sum())), "aa_analysis_models.csv", "rows of G96 that also carry MMMU-Pro", "recomputed", "make_numbers.py")
    add("n.dense", int(df[vc.DENSE9].notna().all(axis=1).sum()), str(int(df[vc.DENSE9].notna().all(axis=1).sum())), "aa_analysis_models.csv", "rows complete on the nine dense benchmarks", "recomputed", "make_numbers.py")
    # ------------------------------------------------------------------ values carried over from the first analysis (not recomputed)
    PP = os.path.dirname(vc.DATA)
    add("carried.rank.share", arch["rank_efa_factor1_share"], pct(arch["rank_efa_factor1_share"]), "data/processed/task1_structure_results.json (archived)", "rank_efa_factor1_share", "carried_over", "archived")
    add("carried.logit.share", arch["logit_efa_factor1_share"], pct(arch["logit_efa_factor1_share"]), "data/processed/task1_structure_results.json (archived)", "logit_efa_factor1_share", "carried_over", "archived")
    SC = pd.read_csv(os.path.join(PP, "subsample_date_compute.csv")).set_index("model")
    add("carried.sub.n", int(SC.loc["raw", "n"]), str(int(SC.loc["raw", "n"])), "data/processed/subsample_date_compute.csv (archived)", "n", "carried_over", "archived")
    add("carried.sub.drop.date", SC.loc["date_only", "drop_vs_raw_pp"], num(SC.loc["date_only", "drop_vs_raw_pp"], 1), "data/processed/subsample_date_compute.csv (archived)", "date_only|drop_vs_raw_pp", "carried_over", "archived")
    add("carried.sub.drop.both", SC.loc["date_plus_compute", "drop_vs_raw_pp"], num(SC.loc["date_plus_compute", "drop_vs_raw_pp"], 1), "data/processed/subsample_date_compute.csv (archived)", "date_plus_compute|drop_vs_raw_pp", "carried_over", "archived")
    HA = pd.read_csv(os.path.join(PP, "hypothesis_adjudication.csv")); import re as _re
    lg = float(_re.search(r"logistic-R²=([0-9.]+)", HA[HA.hypothesis.str.startswith("H2(i)")].value.iloc[0]).group(1))
    add("carried.logistic.r2", lg, u3(lg), "data/processed/hypothesis_adjudication.csv (archived)", "H2(i)|logistic-R2", "carried_over", "archived")
    CV_ = pd.read_csv(os.path.join(PP, "cluster_validation.csv")).set_index("k")
    for col, nm in (("kmeans_silhouette", "kmeans"), ("gmm_silhouette", "gmm"), ("agglomerative_silhouette", "agg")):
        add(f"carried.sil.{nm}.k2", CV_.loc[2, col], u3(CV_.loc[2, col]), "data/processed/cluster_validation.csv (archived)", f"k=2|{col}", "carried_over", "archived")
        assert CV_[col].idxmax() == 2
    # ------------------------------------------------------------------ V2 factor-count evidence
    # model-fit quantities come from the multi-start table (lowest discrepancy over 102 starts); the package's
    # single-start fit differs from it in one cell, G89 raw at k = 3, where the package stops at a local optimum
    KM = pd.read_csv(f"{OUT}/v2_k_models_multistart.csv"); EG = pd.read_csv(f"{OUT}/v2_eigen_pa.csv"); RU = pd.read_csv(f"{OUT}/v2_rules.csv")
    MX = {"G96_raw": "g96.raw", "G96_dateadj": "g96.adj", "G89_raw": "g89.raw", "G89_dateadj": "g89.adj"}
    MSF, MSS = "v2_k_models_multistart.csv", "v2_multistart.py"
    for r in KM.itertuples():
        m = MX[r.matrix]; rk = f"{r.matrix}|k={r.k}"
        add(f"chi2.{m}.k{r.k}", r.chi2, num(r.chi2, 1), MSF, rk, "recomputed", MSS)
        add(f"df.{m}.k{r.k}", r.df, str(int(r.df)), MSF, rk, "recomputed", MSS)
        add(f"pfit.{m}.k{r.k}", r.p_value, ("<0.001" if r.p_value < 0.001 else num(r.p_value, 3)), MSF, rk, "recomputed", MSS)
        add(f"bic.{m}.k{r.k}", r.BIC, num(r.BIC, 1), MSF, rk, "recomputed", MSS)
        add(f"aic.{m}.k{r.k}", r.AIC, num(r.AIC, 1), MSF, rk, "recomputed", MSS)
        add(f"rmsea.{m}.k{r.k}", r.RMSEA, u3(r.RMSEA), MSF, rk, "recomputed", MSS)
        add(f"heywood.{m}.k{r.k}", int(r.boundary), "yes" if r.boundary else "no", MSF, rk, "recomputed", MSS)
        add(f"minpsi.{m}.k{r.k}", r.min_uniqueness, u3(r.min_uniqueness), MSF, rk, "recomputed", MSS)
        add(f"pkgbest.{m}.k{r.k}", int(r.package_at_best), "yes" if r.package_at_best else "no", MSF, rk + "|package fit at the lowest discrepancy", "recomputed", MSS)
        if r.k >= 2:
            add(f"share.{m}.k{r.k}", r.first_factor_share_package, pct(r.first_factor_share_package), MSF, rk + "|package fit", "recomputed", MSS)
            add(f"sharebest.{m}.k{r.k}", r.first_factor_share_best, pct(r.first_factor_share_best), MSF, rk + "|lowest discrepancy", "recomputed", MSS)
    add("multistart.cells.local", int((~KM.package_at_best).sum()), str(int((~KM.package_at_best).sum())), MSF, "cells where the package fit is not at the lowest discrepancy", "recomputed", MSS)
    add("multistart.cells", len(KM), str(len(KM)), MSF, "cells", "recomputed", MSS)
    add("multistart.starts", int(KM.n_starts.iloc[0]), str(int(KM.n_starts.iloc[0])), MSF, "starts per cell", "recomputed", MSS)
    add("g89k3.starts.best", int(KM[(KM.matrix == "G89_raw") & (KM.k == 3)].starts_at_best.iloc[0]), str(int(KM[(KM.matrix == "G89_raw") & (KM.k == 3)].starts_at_best.iloc[0])), MSF, "G89_raw|k=3|starts at the lowest discrepancy", "recomputed", MSS)
    RM = pd.read_csv(f"{OUT}/v2_rules_multistart.csv")
    BS = pd.read_csv(f"{OUT}/v2_bound_sensitivity.csv"); BD = pd.read_csv(f"{OUT}/v2_bound_drop.csv")
    for r in BS.itertuples():
        add(f"bound.{MX[r.matrix]}.b{r.bound:g}", r.share_k3, pct(r.share_k3), "v2_bound_sensitivity.csv", f"{r.matrix}|bound={r.bound:g}", "recomputed", MSS)
    for mx, d in BS.groupby("matrix"):
        add(f"bound.{MX[mx]}.min", d.share_k3.min(), pct(d.share_k3.min(), 0), "v2_bound_sensitivity.csv", f"{mx}|min share over bounds", "recomputed", MSS)
        add(f"bound.{MX[mx]}.max", d.share_k3.max(), pct(d.share_k3.max(), 0), "v2_bound_sensitivity.csv", f"{mx}|max share over bounds", "recomputed", MSS)
    for g, d in BD.groupby("grid"):
        add(f"bounddrop.{g.lower()}.min", d.drop_points.min(), num(d.drop_points.min(), 1), "v2_bound_drop.csv", f"{g}|min drop over bounds", "recomputed", MSS)
        add(f"bounddrop.{g.lower()}.max", d.drop_points.max(), num(d.drop_points.max(), 1), "v2_bound_drop.csv", f"{g}|max drop over bounds", "recomputed", MSS)
        add(f"bounddrop.{g.lower()}.n15", int((d.drop_points >= 15).sum()), str(int((d.drop_points >= 15).sum())), "v2_bound_drop.csv", f"{g}|bounds with a drop of fifteen points or more", "recomputed", MSS)
        for r in d.itertuples():
            add(f"bounddrop.{g.lower()}.b{r.bound:g}", r.drop_points, num(r.drop_points, 1), "v2_bound_drop.csv", f"{g}|bound={r.bound:g}", "recomputed", MSS)
    add("bound.n", int(BS.bound.nunique()), str(int(BS.bound.nunique())), "v2_bound_sensitivity.csv", "bounds tried", "recomputed", MSS)
    add("drop.g89.best", 100 * (REG["sharebest.g89.raw.k3"]["value"] - REG["sharebest.g89.adj.k3"]["value"]), num(100 * (REG["sharebest.g89.raw.k3"]["value"] - REG["sharebest.g89.adj.k3"]["value"]), 1), MSF, "G89|raw minus date-adjusted share at the lowest discrepancy, k=3", "recomputed", MSS)
    for m_, m in MX.items():
        for k in (2, 3, 4, 5):
            if "raw" in m:
                ma = m.replace("raw", "adj")
                a = REG[f"share.{m}.k{k}"]["value"]; b = REG[f"share.{ma}.k{k}"]["value"]
                add(f"sharedrop.{m.split('.')[0]}.k{k}", 100 * (a - b), num(100 * (a - b), 1), "v2_k_models.csv", f"{m_} minus date-adjusted|k={k}", "recomputed", "v2_factor_count.py")
    for r in EG.itertuples():
        m = MX[r.matrix]
        if r.factor <= 3:
            add(f"eig.{m}.{r.factor}", r.eigenvalue, num(r.eigenvalue, 2), "v2_eigen_pa.csv", f"{r.matrix}|{r.factor}", "recomputed", "v2_factor_count.py")
            add(f"pathr.{m}.{r.factor}", r.pa_threshold, num(r.pa_threshold, 2), "v2_eigen_pa.csv", f"{r.matrix}|{r.factor}", "recomputed", "v2_factor_count.py")
    RN = {"parallel_analysis": "pa", "kaiser": "kaiser", "BIC": "bic", "AIC": "aic", "MAP": "map", "cv_loglik": "cv"}
    for r in RU.itertuples():
        m = MX[r.matrix]
        if r.rule in ("BIC", "AIC"):
            kk = int(RM[(RM.matrix == r.matrix) & (RM.rule == r.rule)].k.iloc[0])
            add(f"k.{RN[r.rule]}.{m}", kk, str(kk), "v2_rules_multistart.csv", f"{r.matrix}|{r.rule}", "recomputed", MSS)
        elif r.rule in RN:
            add(f"k.{RN[r.rule]}.{m}", int(r.k), str(int(r.k)), "v2_rules.csv", f"{r.matrix}|{r.rule}", "recomputed", "v2_factor_count.py")
        elif r.rule == "first_eigenvalue_share":
            add(f"eigshare.{m}", float(r.detail), pct(float(r.detail)), "v2_rules.csv", f"{r.matrix}|first_eigenvalue_share", "recomputed", "v2_factor_count.py")
        if r.rule == "cv_loglik":
            shares = [float(x) for x in r.detail.split("share ")[1].split(";")]
            for k, sv in enumerate(shares, 1):
                add(f"cvshare.{m}.k{k}", sv, num(sv, 2), "v2_rules.csv", f"{r.matrix}|cv_loglik share k={k}", "statistically_reproduced", "v2_factor_count.py")
    for m in MX.values():
        ks = [REG[f"k.{r}.{m}"]["value"] for r in RN.values()]
        add(f"k.min.{m}", min(ks), str(min(ks)), "v2_rules.csv", f"min over six rules|{m}", "recomputed", "v2_factor_count.py")
        add(f"k.max.{m}", max(ks), str(max(ks)), "v2_rules.csv", f"max over six rules|{m}", "recomputed", "v2_factor_count.py")
    L = pd.read_csv(f"{OUT}/v2_loadings.csv"); PH = pd.read_csv(f"{OUT}/v2_phi.csv"); H3 = pd.read_csv(f"{OUT}/v2_h3_rule.csv")
    for r in L.itertuples():
        add(f"load.{MX[r.matrix]}.k{r.k}.f{r.factor}.{SHORT[r.benchmark]}", r.loading, f"{r.loading:.2f}", "v2_loadings.csv", f"{r.matrix}|k={r.k}|{r.benchmark}|F{r.factor}", "recomputed", "v2_factor_count.py")
    for r in PH.itertuples():
        add(f"phi.{MX[r.matrix]}.k{r.k}.f{r.f_a}f{r.f_b}", r.phi, f"{r.phi:.2f}", "v2_phi.csv", f"{r.matrix}|k={r.k}|F{r.f_a}F{r.f_b}", "recomputed", "v2_factor_count.py")
    for (mx, k, blk), g in H3.groupby(["matrix", "k", "block"]):
        add(f"h3rule.{MX[mx]}.k{k}.{TSET[blk]}", int(g.rule_met.any()), "met" if g.rule_met.any() else "not met", "v2_h3_rule.csv", f"{mx}|k={k}|{blk}", "recomputed", "v2_factor_count.py")

    for sc, mx in (("raw", "G96_raw"), ("adj", "G96_dateadj")):
        ph = PH[(PH.matrix == mx) & (PH.k == 3)].phi
        add(f"phi.{sc}.min", ph.min(), f"{ph.min():.2f}", "v2_phi.csv", f"{mx}|k=3|min", "recomputed", "v2_factor_count.py")
        add(f"phi.{sc}.max", ph.max(), f"{ph.max():.2f}", "v2_phi.csv", f"{mx}|k=3|max", "recomputed", "v2_factor_count.py")
    for m_, m in MX.items():
        sh = [REG[f"sharebest.{m}.k{k}"]["value"] for k in (2, 3, 4, 5)]
        add(f"share.{m}.kmin", min(sh), pct(min(sh)), MSF, f"{m_}|min first-factor share over k = 2..5, lowest discrepancy", "recomputed", MSS)
        add(f"share.{m}.kmax", max(sh), pct(max(sh)), MSF, f"{m_}|max first-factor share over k = 2..5, lowest discrepancy", "recomputed", MSS)
        if "raw" in m:
            ma = m.replace("raw", "adj"); dr = [100 * (REG[f"sharebest.{m}.k{k}"]["value"] - REG[f"sharebest.{ma}.k{k}"]["value"]) for k in (2, 3, 4, 5)]
            for k, v in zip((2, 3, 4, 5), dr):
                add(f"sharedropbest.{m.split('.')[0]}.k{k}", v, num(v, 1), MSF, f"{m_} minus date-adjusted|k={k}|lowest discrepancy", "recomputed", MSS)
        hk = [k for k in (1, 2, 3, 4, 5) if REG[f"heywood.{m}.k{k}"]["value"]]
        add(f"heywood.{m}.list", len(hk), ", ".join(str(k) for k in hk) if hk else "none", MSF, f"{m_}|counts with a boundary solution", "recomputed", MSS)
        firstok = [k for k in (1, 2, 3, 4, 5) if REG[f"pfit.{m}.k{k}"]["value"] >= 0.05]
        add(f"fit.{m}.firstok", firstok[0] if firstok else 0, str(firstok[0]) if firstok else "none", MSF, f"{m_}|smallest k not rejected at 0.05", "recomputed", MSS)
    # ------------------------------------------------------------------ V3 share drop, jackknife
    D = pd.read_csv(f"{OUT}/v3_h2_drop.csv")
    for r in D.itertuples():
        g = r.grid.lower(); u = UNITS[r.unit]
        if f"drop.{g}" not in REG:
            add(f"drop.{g}", r.point, num(r.point, 1), "v3_h2_drop.csv", f"{r.grid}|point", "recomputed", "v3_v4.py", unit="percentage points")
        add(f"drop.{g}.ci.{u}", r.point, ci(r.ci_lo, r.ci_hi, lambda x: f"{x:+.1f}"), "v3_h2_drop.csv", f"{r.grid}|{r.unit}", "statistically_reproduced", "v3_v4.py", lo=r.ci_lo, hi=r.ci_hi)
        add(f"drop.{g}.p15.{u}", r.p_drop_ge_15, num(r.p_drop_ge_15, 2), "v3_h2_drop.csv", f"{r.grid}|{r.unit}|p_drop_ge_15", "statistically_reproduced", "v3_v4.py")
    pv = [REG[k]["value"] for k in REG if ".p15." in k]
    add("drop.p15.min", min(pv), num(min(pv), 2), "v3_h2_drop.csv", "min over grids and units", "statistically_reproduced", "v3_v4.py")
    add("drop.p15.max", max(pv), num(max(pv), 2), "v3_h2_drop.csv", "max over grids and units", "statistically_reproduced", "v3_v4.py")
    J = pd.read_csv(f"{OUT}/v3_jackknife_developer.csv")
    add("jack.min", J.dmse.min(), s3(J.dmse.min()), "v3_jackknife_developer.csv", f"min|drop {J.loc[J.dmse.idxmin(), 'dropped']}", "recomputed", "v3_v4.py")
    add("jack.max", J.dmse.max(), s3(J.dmse.max()), "v3_jackknife_developer.csv", f"max|drop {J.loc[J.dmse.idxmax(), 'dropped']}", "recomputed", "v3_v4.py")

    # ------------------------------------------------------------------ contrasts
    contrast_table("v1_contrasts_linear.csv", "v1_contrasts.py", "d", lambda r: f"{r.grid.lower()}.{r.learner}")
    contrast_table("v1_contrasts_trees.csv", "job_trees.py; v1_merge_trees.py", "d", lambda r: f"{r.grid.lower()}.{r.learner}")
    contrast_table("u1_f1_to_richer.csv", "unplanned_followups.py", "d", lambda r: f"{r.grid.lower()}.{r.learner}")
    contrast_table("v10_taxonomy_swap.csv", "v6_v10.py", "d", lambda r: f"{r.grid.lower()}.{r.learner}")
    contrast_table("v9_spec_grid.csv", "job_v9_grid.py", "g", lambda r: f"{r.grid.lower()}.{r.pool}.{r.scale}.{r.scheme}.{r.learner}")
    if exists("v6_contrasts.csv"):
        contrast_table("v6_contrasts.csv", "v6_v10.py", "f", lambda r: f"{r.grid.lower()}.{r.scheme}.s{r.repetition}.{r.learner}")
    if exists("v12_trees.csv"):
        V12 = ctab("v12_trees.csv")
        for r in V12[V12.contrast == "mean->k3"].itertuples():
            tgt = TSET[r.target_set] if r.target == "pooled" else SHORT[r.target]
            key = f"v12.{r.tree_grid}.{r.learner}.mean-k3.{tgt}"; rk = f"{r.tree_grid}|{r.learner}|{r.target_set}|{r.target}"
            add(key, r.dmse, s3(r.dmse), "v12_trees.csv", rk, "recomputed", "v1_merge_trees.py")
            for u, su in UNITS.items():
                add(f"{key}.ci.{su}", r.dmse, ci(getattr(r, f"ci_lo_{u}"), getattr(r, f"ci_hi_{u}")), "v12_trees.csv", rk, "statistically_reproduced", "v1_merge_trees.py",
                    lo=getattr(r, f"ci_lo_{u}"), hi=getattr(r, f"ci_hi_{u}"))
        for r in V12[V12.contrast.str.startswith("rmse_")].itertuples():
            rep = r.contrast.replace("rmse_", "")
            for q in ("train_rmse", "test_rmse", "test_r2"):
                add(f"v12.{r.tree_grid}.{r.learner}.{rep}.{q}", getattr(r, q), u3(getattr(r, q)), "v12_trees.csv", f"{r.tree_grid}|{r.learner}|{r.contrast}", "recomputed", "v1_merge_trees.py")

    # large-B refinement of the three main contrasts (post-processing)
    if exists("v1_bigB_intervals.csv"):
        BB = pd.read_csv(f"{OUT}/v1_bigB_intervals.csv")
        TN = dict(SHORT); TN.update({"pooled_economic4": "econ", "pooled_economic5": "econ5", "pooled_nonecon8": "non"})
        for r in BB.itertuples():
            a, b = r.contrast.split("->"); key = f"bb.{r.grid.lower()}.{r.learner}.{a}-{b}.{TN[r.target]}.ci.{UNITS[r.unit]}"
            add(key, r.dmse, ci(r.ci_lo, r.ci_hi), "v1_bigB_intervals.csv", f"{r.grid}|{r.learner}|{r.contrast}|{r.target}|{r.unit}", "statistically_reproduced", "v1_bigB.py", lo=r.ci_lo, hi=r.ci_hi)
            add(key.replace(".ci.", ".mcse."), r.mcse_lo_at_B2000, f"{r.mcse_lo_at_B2000:.4f}", "v1_bigB_intervals.csv", f"{r.grid}|{r.learner}|{r.contrast}|{r.target}|{r.unit}|mcse", "statistically_reproduced", "v1_bigB.py")
            add(key.replace(".ci.", ".lo."), r.ci_lo, f"{r.ci_lo:+.4f}", "v1_bigB_intervals.csv", f"{r.grid}|{r.learner}|{r.contrast}|{r.target}|{r.unit}|lower limit", "statistically_reproduced", "v1_bigB.py")
        for (g, ln, con, u), d in BB.groupby(["grid", "learner", "contrast", "unit"]):
            a, b = con.split("->")
            for nm, members in (("four", vc.ECON4), ("five", vc.ECON5)):
                k = int((d[d.target.isin(members)].ci_lo > 0).sum())
                add(f"bbmaj.{g.lower()}.{ln}.{a}-{b}.{nm}.{UNITS[u]}", k, str(k), "v1_bigB_intervals.csv", f"{g}|{ln}|{con}|{u}|targets of {nm} with interval above zero", "statistically_reproduced", "v1_bigB.py")
    if exists("v1_bigB_intervals_extra.csv"):
        BX = pd.read_csv(f"{OUT}/v1_bigB_intervals_extra.csv")
        TNX = {"pooled_economic4": "econ", "pooled_nonecon8": "non"}
        for r in BX.itertuples():
            a, b = r.contrast.split("->")
            add(f"bb.{r.grid.lower()}.{r.learner}.{a}-{b}.{TNX[r.target]}.ci.{UNITS[r.unit]}", r.dmse, ci(r.ci_lo, r.ci_hi), "v1_bigB_intervals_extra.csv",
                f"{r.grid}|{r.learner}|{r.contrast}|{r.target}|{r.unit}", "statistically_reproduced", "v1_bigB.py", lo=r.ci_lo, hi=r.ci_hi)
    if exists("v9_bigB_intervals_dateadj.csv"):
        B9 = pd.read_csv(f"{OUT}/v9_bigB_intervals_dateadj.csv")
        TN = dict(SHORT); TN.update({"pooled_economic4": "econ", "pooled_economic5": "econ5", "pooled_nonecon8": "non"})
        for r in B9.itertuples():
            a, b = r.contrast.split("->"); key = f"bbadj.{r.grid.lower()}.{r.learner}.{a}-{b}.{TN[r.target]}"
            if key not in REG:
                add(key, r.dmse, s3(r.dmse), "v9_bigB_intervals_dateadj.csv", f"{r.grid}|dateadj|{r.learner}|{r.contrast}|{r.target}", "recomputed", "v1_bigB.py")
            add(f"{key}.ci.{UNITS[r.unit]}", r.dmse, ci(r.ci_lo, r.ci_hi), "v9_bigB_intervals_dateadj.csv", f"{r.grid}|dateadj|{r.learner}|{r.contrast}|{r.target}|{r.unit}", "statistically_reproduced", "v1_bigB.py", lo=r.ci_lo, hi=r.ci_hi)
        for (g, ln, con, u), d in B9.groupby(["grid", "learner", "contrast", "unit"]):
            a, b = con.split("->")
            for nm, members in (("four", vc.ECON4), ("five", vc.ECON5)):
                k = int((d[d.target.isin(members)].ci_lo > 0).sum())
                add(f"bbadjmaj.{g.lower()}.{ln}.{a}-{b}.{nm}.{UNITS[u]}", k, str(k), "v9_bigB_intervals_dateadj.csv", f"{g}|dateadj|{ln}|{con}|{u}|targets of {nm} with interval above zero", "statistically_reproduced", "v1_bigB.py")
    # every row of the main cell (all eleven predictors, raw scores, random folds, seed 0) in bigB_all.csv, all four learners
    BA = pd.read_csv(f"{OUT}/bigB_all.csv")
    MC_ = BA[(BA.pool == "eleven") & (BA.scale == "raw") & (BA.scheme == "random") & (BA.repetition == 0) & (BA.variant == "archived")]
    TS2 = {"economic4": "econ", "economic5": "econ5", "nonecon8": "non", "nonecon7": "non7", "all12": "all"}
    for r in MC_.itertuples():
        a, b = r.contrast.split("->"); tgt = TS2[r.target_set] if r.target == "pooled" else SHORT[r.target]
        base = f"{r.grid.lower()}.{r.learner}.{a}-{b}.{tgt}"; rk = f"{r.grid}|{r.learner}|{r.contrast}|{r.target_set}|{r.target}"
        if f"d.{base}" not in REG:
            add(f"d.{base}", r.dmse, s3(r.dmse), "bigB_all.csv", rk, "recomputed", "bigB_all.py", "dMSE", grid=r.grid)
        for pre in ("bb", "d"):
            k = f"{pre}.{base}.ci.{UNITS[r.unit]}"
            if k not in REG:
                add(k, r.dmse, ci(r.ci_lo, r.ci_hi), "bigB_all.csv", rk + f"|{r.unit}", "statistically_reproduced", "bigB_all.py", f"dMSE interval, {r.unit}, B = 200000", r.ci_lo, r.ci_hi, unit="B=200000", grid=r.grid)
    for (g, ln, con, u), d in MC_[MC_.target_set == "single"].groupby(["grid", "learner", "contrast", "unit"]):
        a, b = con.split("->")
        for nm, members in (("four", vc.ECON4), ("five", vc.ECON5)):
            s_ = d[d.target.isin(members)]; key = f"bbmaj.{g.lower()}.{ln}.{a}-{b}.{nm}.{UNITS[u]}"
            if len(s_) == len(members) and key not in REG:
                add(key, int((s_.ci_lo > 0).sum()), str(int((s_.ci_lo > 0).sum())), "bigB_all.csv", f"{g}|{ln}|{con}|{u}|targets of {nm} with interval above zero", "statistically_reproduced", "bigB_all.py")
    if exists("v1_bigB_intervals.csv"):
        BBm = pd.read_csv(f"{OUT}/v1_bigB_intervals.csv"); pm = BBm[BBm.target.str.startswith("pooled")]
        add("bb.mcse.max.pooled", pm.mcse_lo_at_B2000.max(), f"{pm.mcse_lo_at_B2000.max():.4f}", "v1_bigB_intervals.csv", "max over pooled rows of the Monte Carlo standard error of a lower limit at B = 2,000", "statistically_reproduced", "v1_bigB.py")
        add("bb.mcse.max.all", BBm.mcse_lo_at_B2000.max(), f"{BBm.mcse_lo_at_B2000.max():.4f}", "v1_bigB_intervals.csv", "max over all rows of the Monte Carlo standard error of a lower limit at B = 2,000", "statistically_reproduced", "v1_bigB.py")
    # fold seeds and fold schemes (V6)
    if exists("v6_contrasts.csv"):
        C6 = ctab("v6_contrasts.csv")
        R6 = C6[(C6.scheme == "random") & (C6.target == "pooled") & (C6.learner == "ridge")]
        for (con, ts), d in R6.groupby(["contrast", "target_set"]):
            a, b = con.split("->"); base = f"seed.{a}-{b}.{TSET[ts]}"; rk = f"G96|random|20 seeds|ridge|{con}|{ts}"
            add(f"{base}.n", len(d), str(len(d)), "v6_contrasts.csv", rk, "recomputed", "v6_v10.py")
            add(f"{base}.mean", d.dmse.mean(), s3(d.dmse.mean()), "v6_contrasts.csv", rk + "|mean", "recomputed", "v6_v10.py")
            add(f"{base}.min", d.dmse.min(), s3(d.dmse.min()), "v6_contrasts.csv", rk + "|min", "recomputed", "v6_v10.py")
            add(f"{base}.max", d.dmse.max(), s3(d.dmse.max()), "v6_contrasts.csv", rk + "|max", "recomputed", "v6_v10.py")
            for u, su in UNITS.items():
                add(f"{base}.above.{su}", int((d[f"ci_lo_{u}"] > 0).sum()), str(int((d[f"ci_lo_{u}"] > 0).sum())), "v6_contrasts.csv", rk + f"|seeds with {u} interval above zero", "statistically_reproduced", "v6_v10.py")
                add(f"{base}.below.{su}", int((d[f"ci_hi_{u}"] < 0).sum()), str(int((d[f"ci_hi_{u}"] < 0).sum())), "v6_contrasts.csv", rk + f"|seeds with {u} interval below zero", "statistically_reproduced", "v6_v10.py")
        S6 = C6[(C6.scheme == "random") & (C6.target_set == "single") & C6.target.isin(vc.ECON4) & (C6.learner == "ridge")]
        for con, d in S6.groupby("contrast"):
            a, b = con.split("->")
            per = d.assign(ab=(d.dmse > 0) & (d.ci_lo_configuration > 0)).groupby("repetition").ab.sum()
            add(f"seedmaj.{a}-{b}", int((per >= 3).sum()), str(int((per >= 3).sum())), "v6_contrasts.csv", f"G96|random|ridge|{con}|seeds with three or more of four targets above zero (configuration)", "statistically_reproduced", "v6_v10.py")
        F6 = pd.read_csv(f"{OUT}/v6_fold_info.csv")
        add("v6.folds", len(F6), f"{len(F6):,}".replace(",", "{,}"), "v6_fold_info.csv", "training folds", "recomputed", "v6_v10.py")
        add("v6.folds.kpa1", int((F6.kpa_k == 1).sum()), f"{int((F6.kpa_k == 1).sum()):,}".replace(",", "{,}"), "v6_fold_info.csv", "training folds with one factor retained", "recomputed", "v6_v10.py")
    if exists("v10_taxonomy_swap.csv"):
        T10 = ctab("v10_taxonomy_swap.csv")
        S5 = T10[(T10.target_set == "single") & T10.target.isin(vc.ECON5)]
        for (g, ln, con), d in S5.groupby(["grid", "learner", "contrast"]):
            a, b = con.split("->")
            assert len(d) == 5 and (d.ci_B == 200000).all(), (g, ln, con)
            for u, su in UNITS.items():
                k = int(((d.dmse > 0) & (d[f"ci_lo_{u}"] > 0)).sum())
                add(f"maj5.{g.lower()}.{ln}.{a}-{b}.{su}", k, str(k), "bigB_all.csv", f"{g}|{ln}|{con}|targets of five with {u} interval above zero", "statistically_reproduced", "bigB_all.py")
    # majority counts: targets of the economic four whose interval lies above zero, per contrast, grid, learner, unit
    for file in ("v1_contrasts_linear.csv", "v1_contrasts_trees.csv"):
        if not exists(file):
            continue
        C = ctab(file)
        S4 = C[(C.target_set == "single") & C.target.isin(vc.ECON4)]
        for (g, ln, con), d in S4.groupby(["grid", "learner", "contrast"]):
            a, b = con.split("->")
            for u, su in UNITS.items():
                k = int(((d.dmse > 0) & (d[f"ci_lo_{u}"] > 0)).sum()); kn = int(((d.dmse < 0) & (d[f"ci_hi_{u}"] < 0)).sum())
                key = f"maj.{g.lower()}.{ln}.{a}-{b}.{su}"
                if key not in REG:
                    add(key, k, str(k), file, f"{g}|{ln}|{con}|targets above zero|{u}", "statistically_reproduced", "make_numbers.py")
                    add(key + ".neg", kn, str(kn), file, f"{g}|{ln}|{con}|targets below zero|{u}", "statistically_reproduced", "make_numbers.py")
            kpos = int((d.dmse > 0).sum())
            if f"npos.{g.lower()}.{ln}.{a}-{b}" not in REG:
                add(f"npos.{g.lower()}.{ln}.{a}-{b}", kpos, str(kpos), file, f"{g}|{ln}|{con}|targets with positive dMSE", "recomputed", "make_numbers.py")
        S8 = C[(C.target_set == "single") & C.target.isin(vc.NONECON8)]
        for (g, ln, con), d in S8.groupby(["grid", "learner", "contrast"]):
            a, b = con.split("->"); key = f"npos8.{g.lower()}.{ln}.{a}-{b}"
            if key not in REG and len(d) == 8:
                add(key, int((d.dmse > 0).sum()), str(int((d.dmse > 0).sum())), file, f"{g}|{ln}|{con}|non-economic targets with positive dMSE", "recomputed", "make_numbers.py")

    # ------------------------------------------------------------------ metrics (mean over targets of per-target values)
    for file, script in (("v1_metrics.csv", "v1_contrasts.py"), ("v1_metrics_trees.csv", "v1_merge_trees.py")):
        if not exists(file):
            continue
        M = pd.read_csv(f"{OUT}/{file}")
        for (g, ln, rep), d in M.groupby(["grid", "learner", "representation"]):
            for tname, members in (("econ", vc.ECON4), ("non", vc.NONECON8)):
                s = d[d.target.isin(members)]
                if len(s) != len(members):
                    continue
                base = f"{g.lower()}.{ln}.{rep}.{tname}"
                add(f"r2.{base}", s.test_r2.mean(), u3(s.test_r2.mean()), file, f"{g}|{ln}|{rep}|mean test_r2|{tname}", "recomputed", script)
                add(f"rmse.{base}", s.test_rmse.mean(), u3(s.test_rmse.mean()), file, f"{g}|{ln}|{rep}|mean test_rmse|{tname}", "recomputed", script)
                add(f"trainrmse.{base}", s.train_rmse.mean(), u3(s.train_rmse.mean()), file, f"{g}|{ln}|{rep}|mean train_rmse|{tname}", "recomputed", script)
            for r in d.itertuples():
                add(f"r2t.{g.lower()}.{ln}.{rep}.{SHORT[r.target]}", r.test_r2, u3(r.test_r2), file, f"{g}|{ln}|{rep}|{r.target}|test_r2", "recomputed", script)
    FI = pd.read_csv(f"{OUT}/v1_fold_info.csv")
    g96 = FI[FI.grid == "G96"]
    add("f1corr.min", g96.corr_f1_mean.min(), u3(g96.corr_f1_mean.min()), "v1_fold_info.csv", "G96|min corr_f1_mean", "recomputed", "v1_contrasts.py")
    add("pc1corr.min", g96.corr_pc1_mean.min(), f"{np.floor(1e4 * g96.corr_pc1_mean.min()) / 1e4:.4f}", "v1_fold_info.csv", "G96|min corr_pc1_mean", "recomputed", "v1_contrasts.py")
    add("kpa.folds.v1", int((FI.kpa_k == 1).sum()), str(int((FI.kpa_k == 1).sum())), "v1_fold_info.csv", "folds with kpa_k == 1", "recomputed", "v1_contrasts.py")
    add("kpa.folds.v1.total", len(FI), str(len(FI)), "v1_fold_info.csv", "target-folds", "recomputed", "v1_contrasts.py")

    # ------------------------------------------------------------------ V7 block test and grouping
    Bt = pd.read_csv(f"{OUT}/v7_block_test.csv")
    for r in Bt.itertuples():
        base = f"blk.{MX[r.matrix]}.{r.residual}.m{r.block_size}"; rk = f"{r.matrix}|{r.residual}|{r.block_size}"
        add(f"{base}.T", r.T_economic, s3(r.T_economic), "v7_block_test.csv", rk, "recomputed", "v7_v11.py")
        add(f"{base}.rank", int(r.rank), str(int(r.rank)), "v7_block_test.csv", rk, "recomputed", "v7_v11.py")
        add(f"{base}.share", r.share_at_or_above, num(r.share_at_or_above, 2), "v7_block_test.csv", rk, "recomputed", "v7_v11.py")
        add(f"{base}.Tmax", r.T_max, s3(r.T_max), "v7_block_test.csv", rk, "recomputed", "v7_v11.py")
        add(f"{base}.Tmed", r.T_median, s3(r.T_median), "v7_block_test.csv", rk, "recomputed", "v7_v11.py")
    sh = Bt[(Bt.residual == "factor") & (Bt.block_size == 4)].share_at_or_above
    add("blk.share.min", sh.min(), num(sh.min(), 2), "v7_block_test.csv", "min share, one-factor residual, blocks of four, four matrices", "recomputed", "v7_v11.py")
    add("blk.share.max", sh.max(), num(sh.max(), 2), "v7_block_test.csv", "max share, one-factor residual, blocks of four, four matrices", "recomputed", "v7_v11.py")
    sh5 = Bt[(Bt.residual == "factor") & (Bt.block_size == 5)].share_at_or_above
    add("blk5.share.min", sh5.min(), num(sh5.min(), 2), "v7_block_test.csv", "min share, one-factor residual, blocks of five", "recomputed", "v7_v11.py")
    add("blk5.share.max", sh5.max(), num(sh5.max(), 2), "v7_block_test.csv", "max share, one-factor residual, blocks of five", "recomputed", "v7_v11.py")
    shp = Bt[(Bt.residual == "pc1")].share_at_or_above
    add("blkpc.share.min", shp.min(), u3(shp.min()), "v7_block_test.csv", "min share, principal-component residual, eight cells", "recomputed", "v7_v11.py")
    add("blkpc.share.max", shp.max(), u3(shp.max()), "v7_block_test.csv", "max share, principal-component residual, eight cells", "recomputed", "v7_v11.py")
    add("blkpc.cells.below05", int((shp <= 0.05).sum()), str(int((shp <= 0.05).sum())), "v7_block_test.csv", "cells with share <= 0.05, principal-component residual", "recomputed", "v7_v11.py")
    add("blkpc.share.min.2d", shp.min(), num(shp.min(), 2), "v7_block_test.csv", "min share, principal-component residual, eight cells", "recomputed", "v7_v11.py")
    add("blkpc.share.max.2d", shp.max(), num(shp.max(), 2), "v7_block_test.csv", "max share, principal-component residual, eight cells", "recomputed", "v7_v11.py")
    Bb = pd.read_csv(f"{OUT}/v7_block_bootstrap.csv")
    for r in Bb.itertuples():
        base = f"blkboot.{MX[r.matrix]}.m{r.block_size}.{UNITS[r.unit]}"; rk = f"{r.matrix}|{r.block_size}|{r.unit}"
        add(f"{base}.ci", r.share_med, ci(r.share_lo, r.share_hi, lambda x: f"{x:.2f}"), "v7_block_bootstrap.csv", rk, "statistically_reproduced", "v7_v11.py", lo=r.share_lo, hi=r.share_hi)
        add(f"{base}.p05", r.share_le_005, u3(r.share_le_005), "v7_block_bootstrap.csv", rk, "statistically_reproduced", "v7_v11.py")
    add("blkboot.p05.max", Bb.share_le_005.max(), u3(Bb.share_le_005.max()), "v7_block_bootstrap.csv", "max over matrices, sizes and units of P(share <= 0.05)", "statistically_reproduced", "v7_v11.py")
    add("blkboot.p05.max4", Bb[Bb.block_size == 4].share_le_005.max(), u3(Bb[Bb.block_size == 4].share_le_005.max()), "v7_block_bootstrap.csv", "max over matrices and units, blocks of four", "statistically_reproduced", "v7_v11.py")
    Cl = pd.read_csv(f"{OUT}/v7_clusters.csv")
    for r in Cl.itertuples():
        add(f"ari.tax.c{r.cut}", r.ari_taxonomy, f"{r.ari_taxonomy:+.2f}", "v7_clusters.csv", f"cut={r.cut}|ari_taxonomy", "recomputed", "v7_v11.py")
        add(f"ari.econ.c{r.cut}", r.ari_economic, f"{r.ari_economic:+.2f}", "v7_clusters.csv", f"cut={r.cut}|ari_economic", "recomputed", "v7_v11.py")
    for nm in ("ari_taxonomy", "ari_economic"):
        sk = "tax" if "tax" in nm else "econ"
        add(f"ari.{sk}.min", Cl[nm].min(), f"{Cl[nm].min():+.2f}", "v7_clusters.csv", f"min {nm}", "recomputed", "v7_v11.py")
        add(f"ari.{sk}.max", Cl[nm].max(), f"{Cl[nm].max():+.2f}", "v7_clusters.csv", f"max {nm}", "recomputed", "v7_v11.py")
    CS = pd.read_csv(f"{OUT}/v7_cluster_shares.csv").iloc[0]
    add("clus.econ.alone", CS.share_economic4_alone, pct(CS.share_economic4_alone, 1), "v7_cluster_shares.csv", "share_economic4_alone", "statistically_reproduced", "v7_v11.py")
    add("clus.econ.alone.n", int(round(CS.share_economic4_alone * CS.B)), str(int(round(CS.share_economic4_alone * CS.B))), "v7_cluster_shares.csv", "draws with the economic four alone", "statistically_reproduced", "v7_v11.py")
    add("clus.econ.tbh.n", int(round(CS.share_economic4_with_tbh_only * CS.B)), str(int(round(CS.share_economic4_with_tbh_only * CS.B))), "v7_cluster_shares.csv", "draws with the economic four and Terminal-Bench Hard alone", "statistically_reproduced", "v7_v11.py")
    CO = pd.read_csv(f"{OUT}/v7_coclustering.csv", index_col=0)
    for a in vc.PRIMARY:
        for b in vc.PRIMARY:
            if vc.PRIMARY.index(a) < vc.PRIMARY.index(b):
                add(f"cocl.{SHORT[a]}.{SHORT[b]}", CO.loc[a, b], pct(CO.loc[a, b], 0), "v7_coclustering.csv", f"{a}|{b}", "statistically_reproduced", "v7_v11.py")

    # ------------------------------------------------------------------ V9 specification grid summaries
    G9 = ctab("v9_spec_grid.csv"); P9 = G9[G9.target_set == "economic4"]
    n9 = int((P9.contrast != "mean->f1").sum()); add("grid.cells", n9, str(n9), "v9_spec_grid.csv", "pooled economic cells, without the f1 rows, which repeat kpa", "recomputed", "job_v9_grid.py")
    for (pool, rep), d in P9.groupby(["pool", "representation"]):
        base = f"gs.{pool}.{rep}"; rk = f"{pool}|{rep}|pooled economic"
        add(f"{base}.n", len(d), str(len(d)), "v9_spec_grid.csv", rk, "recomputed", "job_v9_grid.py")
        add(f"{base}.med", d.dmse.median(), s3(d.dmse.median()), "v9_spec_grid.csv", rk + "|median", "recomputed", "job_v9_grid.py")
        add(f"{base}.min", d.dmse.min(), s3(d.dmse.min()), "v9_spec_grid.csv", rk + "|min", "recomputed", "job_v9_grid.py")
        add(f"{base}.max", d.dmse.max(), s3(d.dmse.max()), "v9_spec_grid.csv", rk + "|max", "recomputed", "job_v9_grid.py")
        add(f"{base}.npos", int((d.dmse > 0).sum()), str(int((d.dmse > 0).sum())), "v9_spec_grid.csv", rk + "|cells positive", "recomputed", "job_v9_grid.py")
        for u, su in UNITS.items():
            add(f"{base}.above.{su}", int((d[f"ci_lo_{u}"] > 0).sum()), str(int((d[f"ci_lo_{u}"] > 0).sum())), "v9_spec_grid.csv", rk + f"|cells with {u} interval above zero", "statistically_reproduced", "job_v9_grid.py")
            add(f"{base}.below.{su}", int((d[f"ci_hi_{u}"] < 0).sum()), str(int((d[f"ci_hi_{u}"] < 0).sum())), "v9_spec_grid.csv", rk + f"|cells with {u} interval below zero", "statistically_reproduced", "job_v9_grid.py")
    N9 = G9[(G9.target_set == "nonecon8")]
    for rep, d in N9.groupby("representation"):
        base = f"gs8.{rep}"; rk = f"eleven|{rep}|pooled non-economic"
        add(f"{base}.n", len(d), str(len(d)), "v9_spec_grid.csv", rk, "recomputed", "job_v9_grid.py")
        add(f"{base}.min", d.dmse.min(), s3(d.dmse.min()), "v9_spec_grid.csv", rk + "|min", "recomputed", "job_v9_grid.py")
        add(f"{base}.max", d.dmse.max(), s3(d.dmse.max()), "v9_spec_grid.csv", rk + "|max", "recomputed", "job_v9_grid.py")
        add(f"{base}.med", d.dmse.median(), s3(d.dmse.median()), "v9_spec_grid.csv", rk + "|median", "recomputed", "job_v9_grid.py")
        add(f"{base}.npos", int((d.dmse > 0).sum()), str(int((d.dmse > 0).sum())), "v9_spec_grid.csv", rk + "|cells positive", "recomputed", "job_v9_grid.py")
        add(f"{base}.above.cfg", int((d.ci_lo_configuration > 0).sum()), str(int((d.ci_lo_configuration > 0).sum())), "v9_spec_grid.csv", rk + "|cfg interval above zero", "statistically_reproduced", "job_v9_grid.py")
        add(f"{base}.below.cfg", int((d.ci_hi_configuration < 0).sum()), str(int((d.ci_hi_configuration < 0).sum())), "v9_spec_grid.csv", rk + "|cfg interval below zero", "statistically_reproduced", "job_v9_grid.py")
    F9 = pd.read_csv(f"{OUT}/v9_fold_info.csv")
    add("grid.folds", len(F9), f"{len(F9):,}".replace(",", "{,}"), "v9_fold_info.csv", "training folds", "recomputed", "job_v9_grid.py")
    add("grid.folds.kpa1", int((F9.kpa_k == 1).sum()), f"{int((F9.kpa_k == 1).sum()):,}".replace(",", "{,}"), "v9_fold_info.csv", "training folds with one factor retained", "recomputed", "job_v9_grid.py")
    # per-target majority counts in grid cells (H4 rule) for the date-adjusted main cell
    for (g, pool, scale, scheme, ln, rep), d in G9[(G9.target_set == "single") & G9.target.isin(vc.ECON4)].groupby(["grid", "pool", "scale", "scheme", "learner", "representation"]):
        key = f"gmaj.{g.lower()}.{pool}.{scale}.{scheme}.{ln}.mean-{rep}"
        add(key, int(((d.dmse > 0) & (d.ci_lo_configuration > 0)).sum()), str(int(((d.dmse > 0) & (d.ci_lo_configuration > 0)).sum())), "v9_spec_grid.csv",
            f"{g}|{pool}|{scale}|{scheme}|{ln}|{rep}|economic targets with configuration interval above zero", "statistically_reproduced", "make_numbers.py")

    # ------------------------------------------------------------------ V11 effort variants
    E = pd.read_csv(f"{OUT}/v11_effort_shift.csv"); ES = pd.read_csv(f"{OUT}/v11_effort_summary.csv").iloc[0]
    for r in E.itertuples():
        q = "cos" if r.quantity.startswith("cosine") else SHORT[r.quantity]; u = UNITS[r.unit]
        if f"eff.{q}" not in REG:
            add(f"eff.{q}", r.value, num(r.value, 3 if q == "cos" else 2), "v11_effort_shift.csv", f"{r.quantity}|value", "recomputed", "v7_v11.py")
        add(f"eff.{q}.ci.{u}", r.value, ci(r.ci_lo, r.ci_hi, (lambda x: f"{x:.3f}") if q == "cos" else (lambda x: f"{x:.2f}")), "v11_effort_shift.csv", f"{r.quantity}|{r.unit}", "statistically_reproduced", "v7_v11.py", lo=r.ci_lo, hi=r.ci_hi)
    shifts = E[(E.unit == "base_model") & ~E.quantity.str.startswith("cosine")]
    add("eff.shift.min", shifts.value.min(), num(shifts.value.min(), 2), "v11_effort_shift.csv", f"min mean shift|{shifts.loc[shifts.value.idxmin(), 'quantity']}", "recomputed", "v7_v11.py")
    add("eff.shift.max", shifts.value.max(), num(shifts.value.max(), 2), "v11_effort_shift.csv", f"max mean shift|{shifts.loc[shifts.value.idxmax(), 'quantity']}", "recomputed", "v7_v11.py")
    for q, k, d in (("n_pairs", "eff.pairs", 0), ("n_developers", "eff.devs", 0), ("share_along_mean", "eff.along.mean", 2), ("share_q25", "eff.along.q25", 2),
                    ("share_median", "eff.along.med", 2), ("share_q75", "eff.along.q75", 2), ("eig_share_1", "eff.eig1", 2), ("eig_share_2", "eff.eig2", 2),
                    ("cosine_first_eigvec_with_loadings", "eff.cos.eig1", 2)):
        add(k, ES[q], num(ES[q], d), "v11_effort_summary.csv", q, "recomputed", "v7_v11.py")
    SP = pd.read_csv(f"{OUT}/v11_sparse.csv")
    add("eff.sparse.pairs.min", int(SP.n_pairs.min()), str(int(SP.n_pairs.min())), "v11_sparse.csv", "min n_pairs", "recomputed", "v7_v11.py")
    add("eff.sparse.pairs.max", int(SP.n_pairs.max()), str(int(SP.n_pairs.max())), "v11_sparse.csv", "max n_pairs", "recomputed", "v7_v11.py")
    L9 = pd.read_csv(f"{OUT}/v11_loadings9.csv")
    for r in L9.itertuples():
        add(f"eff.load9.{SHORT[r.benchmark]}", r.loading_dedup9, num(r.loading_dedup9, 2), "v11_loadings9.csv", r.benchmark, "recomputed", "v7_v11.py")

    # ------------------------------------------------------------------ unplanned U2, U3
    U2 = pd.read_csv(f"{OUT}/u2_r2_by_target.csv")
    for r in U2.itertuples():
        base = f"u2.{r.grid.lower()}.{r.representation}.{SHORT[r.target]}"; rk = f"{r.grid}|{r.representation}|{r.target}"
        add(base, r.r2, num(r.r2, 2), "u2_r2_by_target.csv", rk, "recomputed", "unplanned_followups.py")
        for u, su in UNITS.items():
            add(f"{base}.ci.{su}", r.r2, ci(getattr(r, f"ci_lo_{u}"), getattr(r, f"ci_hi_{u}"), lambda x: f"{x:.2f}"), "u2_r2_by_target.csv", rk, "statistically_reproduced", "unplanned_followups.py",
                lo=getattr(r, f"ci_lo_{u}"), hi=getattr(r, f"ci_hi_{u}"))
    for g in ("G96", "G89"):
        d = U2[(U2.grid == g) & (U2.representation == "raw")]
        for nm, s in (("econ", d[d.economic]), ("non", d[~d.economic]), ("all", d)):
            add(f"u2.{g.lower()}.raw.{nm}.min", s.r2.min(), num(s.r2.min(), 2), "u2_r2_by_target.csv", f"{g}|raw|min R2|{nm}", "recomputed", "unplanned_followups.py")
            add(f"u2.{g.lower()}.raw.{nm}.max", s.r2.max(), num(s.r2.max(), 2), "u2_r2_by_target.csv", f"{g}|raw|max R2|{nm}", "recomputed", "unplanned_followups.py")
            add(f"u2.{g.lower()}.raw.{nm}.unmin", 1 - s.r2.max(), pct(1 - s.r2.max(), 0), "u2_r2_by_target.csv", f"{g}|raw|min unpredicted share|{nm}", "recomputed", "unplanned_followups.py")
            add(f"u2.{g.lower()}.raw.{nm}.unmax", 1 - s.r2.min(), pct(1 - s.r2.min(), 0), "u2_r2_by_target.csv", f"{g}|raw|max unpredicted share|{nm}", "recomputed", "unplanned_followups.py")
    UG = pd.read_csv(f"{OUT}/u2_unpredicted_share.csv")
    for r in UG.itertuples():
        base = f"un.{r.grid.lower()}.{r.representation}"; rk = f"{r.grid}|{r.representation}"
        add(f"{base}.econ", r.unpredicted_economic4, num(r.unpredicted_economic4, 3), "u2_unpredicted_share.csv", rk + "|economic4", "recomputed", "unplanned_followups.py")
        add(f"{base}.non", r.unpredicted_nonecon8, num(r.unpredicted_nonecon8, 3), "u2_unpredicted_share.csv", rk + "|nonecon8", "recomputed", "unplanned_followups.py")
        add(f"{base}.gap", r.gap, s3(r.gap), "u2_unpredicted_share.csv", rk + "|gap", "recomputed", "unplanned_followups.py")
        for u, su in UNITS.items():
            add(f"{base}.gap.ci.{su}", r.gap, ci(getattr(r, f"gap_lo_{u}"), getattr(r, f"gap_hi_{u}")), "u2_unpredicted_share.csv", rk + f"|gap|{u}", "statistically_reproduced", "unplanned_followups.py",
                lo=getattr(r, f"gap_lo_{u}"), hi=getattr(r, f"gap_hi_{u}"))
    U3 = pd.read_csv(f"{OUT}/u3_gdpval_noise.csv").set_index("grid")
    add("u3.noise.g96", U3.loc["G96", "noise_share"], f"{100 * U3.loc['G96', 'noise_share']:.2f}", "u3_gdpval_noise.csv", "G96|noise_share (per cent)", "recomputed", "archived_checks.py")
    add("u3.se.g96", U3.loc["G96", "mean_se"], num(U3.loc["G96", "mean_se"], 1), "u3_gdpval_noise.csv", "G96|mean_se", "recomputed", "archived_checks.py")
    add("u3.sd.g96", U3.loc["G96", "elo_sd"], num(U3.loc["G96", "elo_sd"], 0), "u3_gdpval_noise.csv", "G96|elo_sd", "recomputed", "archived_checks.py")
    add("u3.half.g96", U3.loc["G96", "mean_half_width"], num(U3.loc["G96", "mean_half_width"], 0), "u3_gdpval_noise.csv", "G96|mean_half_width", "recomputed", "archived_checks.py")

    # ------------------------------------------------------------------ boundary solutions
    H = pd.read_csv(f"{OUT}/heywood_audit.csv")
    for r in H[H.repetition == 0].itertuples():
        add(f"hey.{r.grid.lower()}.{r.pool}.{r.scale}.{r.scheme}.k{r.k}", r.share_boundary, pct(r.share_boundary, 0), "heywood_audit.csv",
            f"{r.grid}|{r.pool}|{r.scale}|{r.scheme}|k={r.k}", "recomputed", "heywood_audit.py")
    add("hey.fits", int(H.n_folds.sum()), f"{int(H.n_folds.sum()):,}".replace(",", "{,}"), "heywood_audit.csv", "fits", "recomputed", "heywood_audit.py")
    add("hey.failures", int(H.n_optimiser_failures.sum()), str(int(H.n_optimiser_failures.sum())), "heywood_audit.csv", "optimiser failures", "recomputed", "heywood_audit.py")

    # ------------------------------------------------------------------ simulation (when complete)
    if exists("v8_sim_rates.csv"):
        R8 = pd.read_csv(f"{OUT}/v8_sim_rates.csv"); S8 = pd.read_csv(f"{OUT}/v8_sim_stats.csv")
        def cname(r):
            if r.model == "M0": return f"{r.reference}.m0"
            if r.model == "M3": return f"{r.reference}.m3"
            return f"{r.reference}.m1r{int(round(100 * r.rho)):02d}"
        def rate_text(x):
            if x == 0: return "0"
            if x == 1: return "100"
            return pct(x, 1) if (x < 0.095 or x > 0.985) else pct(x, 0)
        for r in R8.itertuples():
            if r.decision == "replicates_with_error":
                add(f"sim.{cname(r)}.errors", r.rate, pct(r.rate, 1), "v8_sim_rates.csv", f"{r.condition}|errors", "statistically_reproduced", "job_v8_sim.py")
                continue
            add(f"sim.{cname(r)}.{r.decision}", r.rate, rate_text(r.rate), "v8_sim_rates.csv", f"{r.condition}|{r.decision}", "statistically_reproduced", "job_v8_sim.py",
                quantity=f"rate over {r.n} replicates, Monte Carlo SE {r.mc_se:.3f}")
            add(f"sim.{cname(r)}.{r.decision}.n", int(r.n), str(int(r.n)), "v8_sim_rates.csv", f"{r.condition}|{r.decision}|n", "recomputed", "job_v8_sim.py")
        D8 = R8[R8.decision != "replicates_with_error"]
        add("sim.errors.max", R8[R8.decision == "replicates_with_error"].rate.max(), pct(R8[R8.decision == "replicates_with_error"].rate.max(), 1), "v8_sim_rates.csv", "max share of replicates with an error", "statistically_reproduced", "job_v8_sim.py")
        add("sim.h3.max", D8[D8.decision == "d6"].rate.max(), rate_text(D8[D8.decision == "d6"].rate.max()), "v8_sim_rates.csv", "max over the eleven conditions of the rate of d6 (H3 as the plan states it)", "statistically_reproduced", "job_v8_sim.py")
        m1 = D8[(D8.model == "M1")]
        add("sim.pa.max.m1", m1[m1.decision == "d1"].rate.max(), rate_text(m1[m1.decision == "d1"].rate.max()), "v8_sim_rates.csv", "max over M1 conditions of the rate of d1 (parallel analysis retains two or more)", "statistically_reproduced", "job_v8_sim.py")
        add("sim.pa.max", D8[D8.decision == "d1"].rate.max(), rate_text(D8[D8.decision == "d1"].rate.max()), "v8_sim_rates.csv", "max over the eleven conditions of the rate of d1", "statistically_reproduced", "job_v8_sim.py")
        add("sim.conditions", int(R8.condition.nunique()), str(int(R8.condition.nunique())), "v8_sim_rates.csv", "conditions", "recomputed", "job_v8_sim.py")
        for r in S8.itertuples():
            f = s3 if r.statistic.startswith("dmse") or r.statistic.startswith("T_") else (lambda x: f"{x:.2f}")
            for q in ("mean", "p05", "p50", "p95"):
                add(f"simstat.{cname(r)}.{r.statistic}.{q}", getattr(r, q), f(getattr(r, q)), "v8_sim_stats.csv", f"{r.condition}|{r.statistic}|{q}", "statistically_reproduced", "job_v8_sim.py")
        O8 = pd.read_csv(f"{OUT}/v8_observed.csv")
        for r in O8.itertuples():
            for c in ("k_pa", "k_bic", "k_map", "k_cv"):
                add(f"simobs.{r.reference}.{c}", int(getattr(r, c)), str(int(getattr(r, c))), "v8_observed.csv", f"{r.reference}|{c}", "recomputed", "job_v8_sim.py")
            add(f"simobs.{r.reference}.share", r.rank_share, num(r.rank_share, 2), "v8_observed.csv", f"{r.reference}|rank_share", "recomputed", "job_v8_sim.py")
            add(f"simobs.{r.reference}.T", r.T_econ, s3(r.T_econ), "v8_observed.csv", f"{r.reference}|T_econ", "recomputed", "job_v8_sim.py")
            for c in ("dmse_c5", "dmse_c2", "dmse_c4", "dmse_c1"):
                add(f"simobs.{r.reference}.{c}", getattr(r, c), s3(getattr(r, c)), "v8_observed.csv", f"{r.reference}|{c}", "recomputed", "job_v8_sim.py")
        A8 = pd.read_csv(f"{OUT}/v8_sim_replicates.csv.gz")
        add("sim.r.light", int(A8.groupby("condition").size().iloc[0]), f"{int(A8.groupby('condition').size().iloc[0]):,}".replace(",", "{,}"), "v8_sim_replicates.csv.gz", "replicates per condition", "recomputed", "job_v8_sim.py")
        add("sim.r.heavy", int(A8.dropna(subset=["dmse_c5"]).groupby("condition").size().iloc[0]), str(int(A8.dropna(subset=["dmse_c5"]).groupby("condition").size().iloc[0])), "v8_sim_replicates.csv.gz", "replicates with the predictive test per condition", "recomputed", "job_v8_sim.py")
        assert A8.groupby("condition").size().nunique() == 1 and A8.dropna(subset=["dmse_c5"]).groupby("condition").size().nunique() == 1
        # where the observed values fall in each simulated population. The observed values are those of v8_observed.csv,
        # computed by the same code path as the replicates, on raw scores or on scores date-adjusted on the full grid.
        ob = O8.set_index("reference")
        def tail_text(p):
            return "0" if p == 0 else ("100" if p == 1 else (pct(p, 1) if (p < 0.095 or p > 0.985) else pct(p, 0)))
        for cond, g in A8.groupby("condition"):
            ref = g.reference.iloc[0]; r0 = g.iloc[0]; cn = cname(r0); h = g.dropna(subset=["dmse_c5"])
            for lab in ("c2", "c4", "c5"):
                v = float(ob.loc[ref, f"dmse_{lab}"]); hi_ = float((h[f"dmse_{lab}"] >= v).mean()); lo_ = float((h[f"dmse_{lab}"] <= v).mean())
                add(f"simtail.{cn}.{lab}", hi_, tail_text(hi_), "v8_sim_replicates.csv.gz", f"condition {cond}|share of replicates with dmse_{lab} >= observed {v:.4f}", "statistically_reproduced", "make_numbers.py")
                add(f"simtail.{cn}.{lab}.count", int((h[f"dmse_{lab}"] >= v).sum()), str(int((h[f"dmse_{lab}"] >= v).sum())), "v8_sim_replicates.csv.gz", f"condition {cond}|replicates with dmse_{lab} >= observed", "statistically_reproduced", "make_numbers.py")
                add(f"simpct.{cn}.{lab}", lo_, tail_text(lo_), "v8_sim_replicates.csv.gz", f"condition {cond}|share of replicates with dmse_{lab} <= observed {v:.4f}", "statistically_reproduced", "make_numbers.py")
                k_ = int(round(100 * lo_)); suf = "th" if 10 <= k_ % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k_ % 10, "th")
                add(f"simpct.{cn}.{lab}.ord", k_, f"{k_}{suf}", "v8_sim_replicates.csv.gz", f"condition {cond}|percentile of observed dmse_{lab}, as an ordinal", "statistically_reproduced", "make_numbers.py")
            v = float(ob.loc[ref, "rank_share"]); ps = float((g.rank_share >= v).mean())
            add(f"simtail.{cn}.share", ps, tail_text(ps), "v8_sim_replicates.csv.gz", f"condition {cond}|share of replicates whose block share is >= observed {v:.4f}", "statistically_reproduced", "make_numbers.py")
            add(f"simtail.{cn}.share.count", int((g.rank_share >= v).sum()), str(int((g.rank_share >= v).sum())), "v8_sim_replicates.csv.gz", f"condition {cond}|replicates whose block share is >= observed", "statistically_reproduced", "make_numbers.py")
    else:
        add("sim.r.light", 1000, "1{,}000", "PLAN_v3_round1.md", "planned replicates", "recomputed", "job_v8_sim.py")
        add("sim.r.heavy", 300, "300", "PLAN_v3_round1.md", "planned replicates with the predictive test", "recomputed", "job_v8_sim.py")

    # ------------------------------------------------------------------ derived forms used by the text
    add("drop.p15.min.pct", REG["drop.p15.min"]["value"], pct(REG["drop.p15.min"]["value"], 0), "v3_h2_drop.csv", "min over grids and units, per cent", "statistically_reproduced", "v3_v4.py")
    add("drop.p15.max.pct", REG["drop.p15.max"]["value"], pct(REG["drop.p15.max"]["value"], 0), "v3_h2_drop.csv", "max over grids and units, per cent", "statistically_reproduced", "v3_v4.py")
    add("blk.share.min.pct", REG["blk.share.min"]["value"], pct(REG["blk.share.min"]["value"], 0), "v7_block_test.csv", "min share, per cent", "recomputed", "v7_v11.py")
    add("blk.share.max.pct", REG["blk.share.max"]["value"], pct(REG["blk.share.max"]["value"], 0), "v7_block_test.csv", "max share, per cent", "recomputed", "v7_v11.py")
    add("blk5.share.min.pct", REG["blk5.share.min"]["value"], pct(REG["blk5.share.min"]["value"], 0), "v7_block_test.csv", "min share, blocks of five, per cent", "recomputed", "v7_v11.py")
    add("blk5.share.max.pct", REG["blk5.share.max"]["value"], pct(REG["blk5.share.max"]["value"], 0), "v7_block_test.csv", "max share, blocks of five, per cent", "recomputed", "v7_v11.py")
    add("blkboot.p05.max4.pct", REG["blkboot.p05.max4"]["value"], pct(REG["blkboot.p05.max4"]["value"], 1), "v7_block_bootstrap.csv", "max P(share <= 0.05), blocks of four, per cent", "statistically_reproduced", "v7_v11.py")
    add("blkboot.p05.max.pct", REG["blkboot.p05.max"]["value"], pct(REG["blkboot.p05.max"]["value"], 1), "v7_block_bootstrap.csv", "max P(share <= 0.05), per cent", "statistically_reproduced", "v7_v11.py")
    core = ["omni", "tbhard", "gdpval", "tbv21"]
    cv = [REG[f"cocl.{a}.{b}"]["value"] for a in core for b in core if f"cocl.{a}.{b}" in REG]
    add("cocl.core.min", min(cv), f"{np.floor(1000 * min(cv) + 1e-9) / 10:.1f}" if min(cv) < 1 else "100", "v7_coclustering.csv", "min co-clustering share among GDPval, Terminal-Bench v2.1, Terminal-Bench Hard and AA-Omniscience", "statistically_reproduced", "v7_v11.py")
    add("u2.g96.raw.gdpval.unpct", 1 - REG["u2.g96.raw.gdpval"]["value"], pct(1 - REG["u2.g96.raw.gdpval"]["value"], 0), "u2_r2_by_target.csv", "G96|raw|gdpval_elo|1 - R2, per cent", "recomputed", "unplanned_followups.py")
    for sc in SHORT.values():
        add(f"u2.g96.raw.{sc}.un", 1 - REG[f"u2.g96.raw.{sc}"]["value"], pct(1 - REG[f"u2.g96.raw.{sc}"]["value"], 0), "u2_r2_by_target.csv", f"G96|raw|{sc}|1 - R2, per cent", "recomputed", "unplanned_followups.py")
    k3cells = P9[P9.representation == "k3"]
    add("gs.all.k3.n", len(k3cells), str(len(k3cells)), "v9_spec_grid.csv", "cells, mean->k3, pooled economic, all pools", "recomputed", "job_v9_grid.py")
    add("gs.all.k3.npos", int((k3cells.dmse > 0).sum()), str(int((k3cells.dmse > 0).sum())), "v9_spec_grid.csv", "cells positive, mean->k3, pooled economic, all pools", "recomputed", "job_v9_grid.py")
    add("gs.all.k3.min", k3cells.dmse.min(), s3(k3cells.dmse.min()), "v9_spec_grid.csv", "min, mean->k3, pooled economic, all pools", "recomputed", "job_v9_grid.py")
    add("gs.all.k3.max", k3cells.dmse.max(), s3(k3cells.dmse.max()), "v9_spec_grid.csv", "max, mean->k3, pooled economic, all pools", "recomputed", "job_v9_grid.py")
    for u, su in UNITS.items():
        add(f"gs.all.k3.above.{su}", int((k3cells[f"ci_lo_{u}"] > 0).sum()), str(int((k3cells[f"ci_lo_{u}"] > 0).sum())), "v9_spec_grid.csv", f"cells with {u} interval above zero, mean->k3, all pools", "statistically_reproduced", "job_v9_grid.py")
    oth = [REG[f"k.{r}.g96.adj"]["value"] for r in ("kaiser", "map", "bic", "aic", "cv")]
    add("k.others.min.adj", min(oth), str(min(oth)), "v2_rules.csv; v2_rules_multistart.csv", "min over the five post hoc rules, G96 date-adjusted", "recomputed", "make_numbers.py")
    add("k.others.max.adj", max(oth), str(max(oth)), "v2_rules.csv; v2_rules_multistart.csv", "max over the five post hoc rules, G96 date-adjusted", "recomputed", "make_numbers.py")
    add("n.dev.g96", REG["n.g96.dev"]["value"], str(REG["n.g96.dev"]["value"]), "archived_checks.csv", "n_developers|G96", "recomputed", "archived_checks.py")

    # ------------------------------------------------------------------ checks of the machinery
    MC = pd.read_csv(f"{OUT}/machinery_checks.csv").set_index("quantity").value
    def sci(x):
        e = int(math.floor(math.log10(x))); m = x / 10 ** e
        return r"$%d \times 10^{%d}$" % (int(math.ceil(m)), e)
    add("check.ridge.closedform", MC["max_abs_difference_in_predictions"], sci(MC["max_abs_difference_in_predictions"]), "machinery_checks.csv", "max_abs_difference_in_predictions (rounded up)", "recomputed", "machinery_checks.py")
    add("check.ridge.fits", int(MC["fits"]), str(int(MC["fits"])), "machinery_checks.csv", "fits", "recomputed", "machinery_checks.py")
    add("check.ridge.samealpha", int(MC["fits_with_the_same_alpha"]), str(int(MC["fits_with_the_same_alpha"])), "machinery_checks.csv", "fits_with_the_same_alpha", "recomputed", "machinery_checks.py")
    add("check.ml.agree", MC["max_abs_difference_in_discrepancy_all"], sci(MC["max_abs_difference_in_discrepancy_all"]), "machinery_checks.csv", "max_abs_difference_in_discrepancy_all (rounded up)", "recomputed", "machinery_checks.py")
    BC = pd.read_csv(f"{OUT}/bigB_all_check.csv").set_index("quantity").value
    add("check.bigb.rows", int(BC["rows"]), f"{int(BC['rows']):,}".replace(",", "{,}"), "bigB_all_check.csv", "rows", "recomputed", "bigB_all.py")
    add("check.bigb.files", BC["max_abs_difference_between_files_for_one_cell"], f"{BC['max_abs_difference_between_files_for_one_cell']:.1g}", "bigB_all_check.csv", "max_abs_difference_between_files_for_one_cell", "recomputed", "bigB_all.py")
    for f_, st in PATCH_LOG.items():
        add(f"check.patch.{f_.replace('.csv', '').replace('_', '')}.left", st["left"], str(st["left"]), f_, "contrast rows left at B = 2,000", "recomputed", "make_numbers.py")
    if exists("v1_canonical_check.csv"):
        CC = pd.read_csv(f"{OUT}/v1_canonical_check.csv")
        for r in CC.itertuples():
            add(f"check.canon.{r.learner}", r.max_dev_test_mse, f"{r.max_dev_test_mse:.1e}", "v1_canonical_check.csv", f"{r.learner}|max deviation of test MSE from the archived table", "recomputed", "v1_merge_trees.py")

    # ------------------------------------------------------------------ values quoted from version 2 of the paper (arXiv:2608.29420v2)
    for k_, val_, txt_, where_ in (("v2.date", "2026-09-25", "25 September 2026", "arXiv listing"),
                                   ("v2.boot.ci", 0.037, "[+0.019, +0.055]", "Section 5.4 and Table 1"),
                                   ("v2.rung3.r2", 0.110, "0.110", "Table 1, rung (iii)"),
                                   ("v2.spearman", 0.79, "0.79", "Section 3"),
                                   ("v2.drop.g89", 24.1, "24.1", "Section 5.2")):
        add(k_, val_, txt_, "arXiv:2608.29420v2 (printed text)", where_, "quoted_from_version_2", "none")
    # ------------------------------------------------------------------ environment
    import platform, numpy, scipy, sklearn, factor_analyzer
    for nm_, ver_ in (("python", platform.python_version()), ("numpy", numpy.__version__), ("pandas", pd.__version__), ("scipy", scipy.__version__),
                      ("sklearn", sklearn.__version__), ("factoranalyzer", getattr(factor_analyzer, "__version__", "0.5.1"))):
        add(f"env.{nm_}", ver_, ver_, "ENVIRONMENT.txt", nm_, "recomputed", "make_numbers.py")
    with open(f"{OUT}/ENVIRONMENT.txt", "w") as f_:
        f_.write("Environment of the post hoc round (version 3)\n")
        for nm_ in ("python", "numpy", "pandas", "scipy", "sklearn", "factoranalyzer"):
            f_.write(f"{nm_} {REG['env.' + nm_]['value']}\n")
        f_.write(f"platform {platform.platform()}\nthreads 1 (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS)\n")
    add("clus.B", int(CS.B), f"{int(CS.B):,}".replace(",", "{,}"), "v7_cluster_shares.csv", "B", "recomputed", "v7_v11.py")
    add("eff.along.mean.pct", ES["share_along_mean"], pct(ES["share_along_mean"], 0), "v11_effort_summary.csv", "share_along_mean, per cent", "recomputed", "v7_v11.py")
    # ------------------------------------------------------------------ second implementation (verify/)
    if exists("verify_compare.csv"):
        VC = pd.read_csv(f"{OUT}/verify_compare.csv"); pt = VC[VC.kind == "point"]
        add("verify.n", len(VC), str(len(VC)), "verify_compare.csv", "quantities compared", "recomputed", "verify_compare.py")
        add("verify.n.count", int((VC.kind == "count").sum()), str(int((VC.kind == "count").sum())), "verify_compare.csv", "counts compared", "recomputed", "verify_compare.py")
        add("verify.count.maxdiff", VC[VC.kind == "count"].abs_difference.max(), f"{VC[VC.kind == 'count'].abs_difference.max():.0f}", "verify_compare.csv", "largest difference among counts", "recomputed", "verify_compare.py")
        add("verify.n.point", len(pt), str(len(pt)), "verify_compare.csv", "point values compared", "recomputed", "verify_compare.py")
        small = pt[pt.this_round.abs() <= 2]; big = pt[pt.this_round.abs() > 2]
        add("verify.n.small", len(small), str(len(small)), "verify_compare.csv", "point values of magnitude at most 2", "recomputed", "verify_compare.py")
        add("verify.small.maxdiff", small.abs_difference.max(), sci(small.abs_difference.max()), "verify_compare.csv", "largest absolute difference, point values of magnitude at most 2 (rounded up)", "recomputed", "verify_compare.py")
        add("verify.n.big", len(big), str(len(big)), "verify_compare.csv", "fit statistics and eigenvalues above 2", "recomputed", "verify_compare.py")
        add("verify.big.maxrel", (big.abs_difference / big.this_round.abs()).max(), sci((big.abs_difference / big.this_round.abs()).max()), "verify_compare.csv", "largest relative difference, values above 2 (rounded up)", "recomputed", "verify_compare.py")
        lim = VC[VC.kind == "limit"]
        add("verify.n.limit", len(lim), str(len(lim)), "verify_compare.csv", "bootstrap limits compared", "recomputed", "verify_compare.py")
        add("verify.limit.maxdiff", lim.abs_difference.max(), sci(lim.abs_difference.max()), "verify_compare.csv", "largest absolute difference among bootstrap limits at B = 2,000 (rounded up)", "recomputed", "verify_compare.py")
        VJ = json.load(open(f"{OUT}/verify/res_s03.json"))
        for g in ("G96", "G89"):
            nloc = len(VJ[g]["folds_where_library_fit_is_not_the_best"])
            add(f"verify.localfolds.{g.lower()}", nloc, str(nloc), "verify/res_s03.json", f"{g}|target-folds where the package's three-factor fit is not at the lowest discrepancy", "recomputed", "verify/s03_sensitivity.py")
            for con in ("f1->k3", "mean->k3"):
                a, b = con.split("->")
                add(f"verify.best.{g.lower()}.{a}-{b}.econ", VJ[g]["best"][f"{con}|econ4"], s3(VJ[g]["best"][f"{con}|econ4"]), "verify/res_s03.json", f"{g}|best|{con}|econ4", "recomputed", "verify/s03_sensitivity.py")
                add(f"verify.best.{g.lower()}.{a}-{b}.non", VJ[g]["best"][f"{con}|other8"], s3(VJ[g]["best"][f"{con}|other8"]), "verify/res_s03.json", f"{g}|best|{con}|other8", "recomputed", "verify/s03_sensitivity.py")
        add("verify.targetfolds", 60, "60", "(arithmetic)", "12 targets x 5 folds", "recomputed", "make_numbers.py")

    # ------------------------------------------------------------------ scale of measurement, trees on further representations, replication (U4 to U9)
    import numbers_scale as ns
    ns.register(add, s3, u3, ci, pct, num, OUT)
    ns.register_more(add, s3, u3, ci, pct, num, OUT)
    ns.register_bent(add, s3, u3, ci, pct, num, OUT)
    ns.register_facts(add, s3, u3, ci, pct, num, OUT)
    ns.register_text(add, s3, u3, ci, pct, num, OUT)
    ns.register_all11(add, s3, u3, ci, pct, num, OUT)
    ns.register_table1(add, num, OUT)
    ns.register_bent_range(add, lambda x: f"{x:+.2f}", OUT)
    ns.register_words(add, OUT)
    ns.register_split(add, pct, OUT)
    ns.register_u10_u11(add, s3, ci, num, pct, OUT)
    ns.register_u12_u13(add, s3, ci, num, pct, OUT)
    import numbers_checks as nc
    nc.register_checks(add, s3, ci, num, pct, OUT)
    import numbers_rule as nr
    nr.register_rule(add, s3, ci, num, pct, OUT)

    T = pd.DataFrame(list(REG.values()))
    T.to_csv(f"{OUT}/numbers_all.csv", index=False)
    with open(f"{OUT}/numbers.tex", "w") as f:
        f.write("% generated by scripts/make_numbers.py; do not edit\n")
        for r in T.itertuples():
            f.write("\\defnum{%s}{%s}\n" % (r.id, r.text))
    return T


if __name__ == "__main__":
    T = main(); print(len(T), "numbers written")
