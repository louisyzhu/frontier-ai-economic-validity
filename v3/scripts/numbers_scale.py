"""Keys for the unplanned follow-ups U4 to U7 (scale of measurement, tree learners on further representations).

make_numbers.main() calls register() with its own add() and formatters, so every key lands in the one sheet.
Scale tokens in keys: rep (scores as reported), logit, rank, nrm (normal scores of ranks). Versions: raw, adj.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, numpy as np, pandas as pd

SC = {"identity": "rep", "logit": "logit", "rank": "rank", "normal": "nrm"}
VER = {"raw": "raw", "dateadj": "adj"}
SHORT = {"gdpval_elo": "gdpval", "terminalbenchV21": "tbv21", "tauBanking": "tau3", "tau2": "tau2", "gpqa": "gpqa", "hle": "hle",
         "omniscience": "omni", "ifbench": "ifbench", "lcr": "lcr", "scicode": "scicode", "critpt": "critpt", "terminalbenchHard": "tbhard"}
TSET = {"economic4": "econ", "nonecon8": "non", "all12": "all", "economic5": "econ5"}


def ordinal(n):
    n = int(n); suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def rtok(rho):
    return f"r{int(round(1000 * rho)):03d}"


def pval(p):
    return f"{p:.4f}" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def register(add, s3, u3, ci, pct, num, OUT):
    ex = lambda f: os.path.exists(f"{OUT}/{f}")
    s2 = lambda x: f"{x:+.2f}"
    T, U = "recomputed", "statistically_reproduced"
    # ---------------------------------------------------------------- U5: block statistic by scale
    if ex("u5_block.csv"):
        Bk = pd.read_csv(f"{OUT}/u5_block.csv")
        for r in Bk.itertuples():
            k = f"sc.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}"; rk = f"{r.grid}|{r.transform}|{r.scale}"
            for m in (4, 5):
                sfx = "" if m == 4 else "5"
                t, rank, share, nb = getattr(r, f"T_m{m}"), getattr(r, f"rank_m{m}"), getattr(r, f"share_m{m}"), getattr(r, f"n_blocks_m{m}")
                add(f"{k}.T{sfx}", t, s3(t), "u5_block.csv", f"{rk}|T_m{m}", T, "u5_block_scale.py", "block statistic", grid=r.grid)
                add(f"{k}.rank{sfx}", rank, str(int(rank)), "u5_block.csv", f"{rk}|rank_m{m}", T, "u5_block_scale.py", grid=r.grid)
                add(f"{k}.rank{sfx}.ord", rank, ordinal(rank), "u5_block.csv", f"{rk}|rank_m{m}", T, "u5_block_scale.py", grid=r.grid)
                add(f"{k}.share{sfx}.pct", share, pct(share, 1), "u5_block.csv", f"{rk}|share_m{m}", T, "u5_block_scale.py", "share of blocks at or above, per cent", grid=r.grid)
                add(f"{k}.above{sfx}", rank - 1, str(int(rank - 1)), "u5_block.csv", f"{rk}|rank_m{m} minus one", T, "u5_block_scale.py", grid=r.grid)
            add(f"{k}.Tmax", r.T_max_m4, s3(r.T_max_m4), "u5_block.csv", f"{rk}|T_max_m4", T, "u5_block_scale.py", grid=r.grid)
        tr = Bk[Bk["transform"] != "identity"]
        for g in ("G96", "G89"):
            d = tr[tr.grid == g]
            add(f"sc.{g.lower()}.other.share.min.pct", d.share_m4.min(), pct(d.share_m4.min(), 1), "u5_block.csv", f"{g}|min share_m4 over the three transformed scales, raw and date-adjusted", T, "u5_block_scale.py")
            add(f"sc.{g.lower()}.other.share.max.pct", d.share_m4.max(), pct(d.share_m4.max(), 1), "u5_block.csv", f"{g}|max share_m4 over the three transformed scales, raw and date-adjusted", T, "u5_block_scale.py")
            add(f"sc.{g.lower()}.other.T.min", d.T_m4.min(), s3(d.T_m4.min()), "u5_block.csv", f"{g}|min T_m4 over the three transformed scales", T, "u5_block_scale.py")
            add(f"sc.{g.lower()}.other.T.max", d.T_m4.max(), s3(d.T_m4.max()), "u5_block.csv", f"{g}|max T_m4 over the three transformed scales", T, "u5_block_scale.py")
        rb = Bk[(Bk["transform"].isin(["rank", "normal"]))]
        add("sc.rankbased.share.min.pct", rb.share_m4.min(), pct(rb.share_m4.min(), 0), "u5_block.csv", "min share_m4 over ranks and normal scores, both grids, raw and date-adjusted", T, "u5_block_scale.py")
        add("sc.rankbased.share.max.pct", rb.share_m4.max(), pct(rb.share_m4.max(), 0), "u5_block.csv", "max share_m4 over ranks and normal scores, both grids, raw and date-adjusted", T, "u5_block_scale.py")
        rbr = rb[rb["scale"] == "raw"]; rba = rb[rb["scale"] == "dateadj"]
        for nm, d in (("raw", rbr), ("adj", rba)):
            add(f"sc.rankbased.{nm}.share.min.pct", d.share_m4.min(), pct(d.share_m4.min(), 0), "u5_block.csv", f"min share_m4 over ranks and normal scores, both grids, {nm}", T, "u5_block_scale.py")
            add(f"sc.rankbased.{nm}.share.max.pct", d.share_m4.max(), pct(d.share_m4.max(), 0), "u5_block.csv", f"max share_m4 over ranks and normal scores, both grids, {nm}", T, "u5_block_scale.py")
    if ex("u5_block_bootstrap.csv"):
        Bb = pd.read_csv(f"{OUT}/u5_block_bootstrap.csv")
        for r in Bb.itertuples():
            u = {"configuration": "cfg", "developer": "dev"}[r.unit]
            k = f"sc.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}"; rk = f"{r.grid}|{r.transform}|{r.scale}|{r.unit}"
            add(f"{k}.T.ci.{u}", np.nan, ci(r.T_lo, r.T_hi), "u5_block_bootstrap.csv", f"{rk}|T_lo, T_hi", U, "u5_block_scale.py", "bootstrap interval of T, B = 2,000", r.T_lo, r.T_hi, unit="B=2000", grid=r.grid)
            add(f"{k}.share.ci.{u}", np.nan, ci(r.share_lo, r.share_hi, u3), "u5_block_bootstrap.csv", f"{rk}|share_lo, share_hi", U, "u5_block_scale.py", "bootstrap interval of the share, B = 2,000", r.share_lo, r.share_hi, unit="B=2000", grid=r.grid)
            add(f"{k}.p05.{u}.pct", r.share_le_005, pct(r.share_le_005, 0), "u5_block_bootstrap.csv", f"{rk}|share_le_005", U, "u5_block_scale.py", "resamples with share at most 0.05, per cent", unit="B=2000", grid=r.grid)
            add(f"{k}.Tpos.{u}.pct", r.T_gt_0, pct(r.T_gt_0, 1), "u5_block_bootstrap.csv", f"{rk}|T_gt_0", U, "u5_block_scale.py", "resamples with T above zero, per cent", unit="B=2000", grid=r.grid)
        add("sc.boot.B", int(Bb.B.iloc[0]), f"{int(Bb.B.iloc[0]):,}".replace(",", "{,}"), "u5_block_bootstrap.csv", "B", T, "u5_block_scale.py")
    if ex("u5_block_pairs.csv"):
        Pp = pd.read_csv(f"{OUT}/u5_block_pairs.csv"); Pp = Pp[Pp.grid == "G96"]
        for r in Pp.itertuples():
            add(f"pair.{SC[r.transform]}.{VER[r.scale]}.{SHORT[r.a]}-{SHORT[r.b]}", r.residual, s2(r.residual), "u5_block_pairs.csv", f"G96|{r.transform}|{r.scale}|{r.a}|{r.b}|residual", T, "u5_block_scale.py", "residual correlation, one factor removed", grid="G96")
        for how, scale in (("normal", "raw"), ("normal", "dateadj"), ("identity", "raw")):
            d = Pp[(Pp["transform"] == how) & (Pp["scale"] == scale)]; k = f"pair.{SC[how]}.{VER[scale]}"
            gd = d[(d.a == "gdpval_elo") | (d.b == "gdpval_elo")].residual; ot = d[(d.a != "gdpval_elo") & (d.b != "gdpval_elo")].residual
            for nm, s in (("gdpval", gd), ("others", ot)):
                add(f"{k}.{nm}.min", s.min(), s2(s.min()), "u5_block_pairs.csv", f"G96|{how}|{scale}|min residual, pairs {'with' if nm == 'gdpval' else 'without'} GDPval", T, "u5_block_scale.py")
                add(f"{k}.{nm}.max", s.max(), s2(s.max()), "u5_block_pairs.csv", f"G96|{how}|{scale}|max residual, pairs {'with' if nm == 'gdpval' else 'without'} GDPval", T, "u5_block_scale.py")
    if ex("u5_clusters.csv"):
        Cl = pd.read_csv(f"{OUT}/u5_clusters.csv")
        add("sc.clus.alone.max.pct", Cl.share_economic4_alone.max(), pct(Cl.share_economic4_alone.max(), 1), "u5_clusters.csv", "max over grids, scales and versions of share_economic4_alone", U, "u5_block_scale.py")
        add("sc.clus.tbh.max.pct", Cl.share_economic4_with_tbh_only.max(), pct(Cl.share_economic4_with_tbh_only.max(), 1), "u5_clusters.csv", "max of share_economic4_with_tbh_only", U, "u5_block_scale.py")
        add("sc.clus.cells", len(Cl), str(len(Cl)), "u5_clusters.csv", "rows", T, "u5_block_scale.py")
        add("sc.clus.B", int(Cl.B.iloc[0]), f"{int(Cl.B.iloc[0]):,}".replace(",", "{,}"), "u5_clusters.csv", "B", T, "u5_block_scale.py")
    # ---------------------------------------------------------------- U5: retention rules and dominance by scale
    if ex("u5_transforms_rules.csv"):
        Ru = pd.read_csv(f"{OUT}/u5_transforms_rules.csv")
        for r in Ru.itertuples():
            k = f"sc.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}"; rk = f"{r.grid}|{r.transform}|{r.scale}"
            add(f"{k}.eigshare", r.eig1_share, pct(r.eig1_share, 1), "u5_transforms_rules.csv", f"{rk}|eig1_share", T, "u5_transforms.py", grid=r.grid)
            add(f"{k}.eig2", r.eig2, num(r.eig2, 2), "u5_transforms_rules.csv", f"{rk}|eig2", T, "u5_transforms.py", grid=r.grid)
            for rule in ("pa", "kaiser", "map", "bic", "aic", "cv"):
                v = getattr(r, f"k_{rule}"); add(f"{k}.k.{rule}", v, str(int(v)), "u5_transforms_rules.csv", f"{rk}|k_{rule}", T, "u5_transforms.py", grid=r.grid)
            add(f"{k}.k.fit", r.k_first_not_rejected, str(int(r.k_first_not_rejected)), "u5_transforms_rules.csv", f"{rk}|k_first_not_rejected", T, "u5_transforms.py", grid=r.grid)
            add(f"{k}.chi2k1", r.chi2_k1, num(r.chi2_k1, 1), "u5_transforms_rules.csv", f"{rk}|chi2_k1", T, "u5_transforms.py", grid=r.grid)
            add(f"{k}.share3", r.share_k3_best, pct(r.share_k3_best, 1), "u5_transforms_rules.csv", f"{rk}|share_k3_best", T, "u5_transforms.py", grid=r.grid)
            add(f"{k}.share3.pkg", r.share_k3_package, pct(r.share_k3_package, 1), "u5_transforms_rules.csv", f"{rk}|share_k3_package", T, "u5_transforms.py", grid=r.grid)
        g = Ru[(Ru.grid == "G96")]; ot = g[g["transform"] != "identity"]
        add("sc.eig.other.min", ot.eig1_share.min(), pct(ot.eig1_share.min(), 0), "u5_transforms_rules.csv", "G96|min eig1_share over the three transformed scales, raw and date-adjusted", T, "u5_transforms.py")
        add("sc.eig.other.max", ot.eig1_share.max(), pct(ot.eig1_share.max(), 0), "u5_transforms_rules.csv", "G96|max eig1_share over the three transformed scales, raw and date-adjusted", T, "u5_transforms.py")
        otr = ot[ot["scale"] == "raw"]
        add("sc.eig.other.raw.min", otr.eig1_share.min(), pct(otr.eig1_share.min(), 0), "u5_transforms_rules.csv", "G96|min eig1_share over the three transformed scales, raw", T, "u5_transforms.py")
        add("sc.eig.other.raw.max", otr.eig1_share.max(), pct(otr.eig1_share.max(), 0), "u5_transforms_rules.csv", "G96|max eig1_share over the three transformed scales, raw", T, "u5_transforms.py")
        add("sc.chi2k1.min", Ru.chi2_k1.min(), f"{np.floor(10 * Ru.chi2_k1.min()) / 10:.1f}", "u5_transforms_rules.csv", "min chi2_k1 over grids, scales and versions", T, "u5_transforms.py")
        add("sc.pa.max", Ru.k_pa.max(), str(int(Ru.k_pa.max())), "u5_transforms_rules.csv", "max k_pa over grids, scales and versions", T, "u5_transforms.py")
        add("sc.cells", len(Ru), str(len(Ru)), "u5_transforms_rules.csv", "rows", T, "u5_transforms.py")
        rk_ = Ru[Ru["transform"].isin(["rank", "normal"])]
        add("sc.rankbased.bic.min", rk_.k_bic.min(), str(int(rk_.k_bic.min())), "u5_transforms_rules.csv", "min k_bic over ranks and normal scores", T, "u5_transforms.py")
        add("sc.rankbased.bic.max", rk_.k_bic.max(), str(int(rk_.k_bic.max())), "u5_transforms_rules.csv", "max k_bic over ranks and normal scores", T, "u5_transforms.py")
        for col, nm in (("k_bic", "bic"), ("k_aic", "aic"), ("k_cv", "cv"), ("k_map", "map"), ("k_first_not_rejected", "fit")):
            add(f"sc.all.{nm}.min", Ru[col].min(), str(int(Ru[col].min())), "u5_transforms_rules.csv", f"min {col} over all cells", T, "u5_transforms.py")
            add(f"sc.all.{nm}.max", Ru[col].max(), str(int(Ru[col].max())), "u5_transforms_rules.csv", f"max {col} over all cells", T, "u5_transforms.py")
    # ---------------------------------------------------------------- U5: shape of the score distributions
    if ex("u5_shape.csv"):
        Sh = pd.read_csv(f"{OUT}/u5_shape.csv")
        for r in Sh.itertuples():
            k = f"shape.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}"; rk = f"{r.grid}|{r.transform}|{r.scale}"
            add(f"{k}.rs", r.spearman, s2(r.spearman), "u5_shape.csv", f"{rk}|spearman", T, "u5_shape.py", "Spearman correlation, residual against skewness difference", grid=r.grid)
            add(f"{k}.p", r.p_spearman, pval(r.p_spearman), "u5_shape.csv", f"{rk}|p_spearman", U, "u5_shape.py", "permutation p, 100,000 permutations", grid=r.grid)
            add(f"{k}.meanabs", r.mean_abs_residual, u3(r.mean_abs_residual), "u5_shape.csv", f"{rk}|mean_abs_residual", T, "u5_shape.py", grid=r.grid)
            add(f"{k}.maxecon", max(m for m in range(4) if getattr(r, f"blocks_at_or_above_with_{m}_economic") > 0), str(max(m for m in range(4) if getattr(r, f"blocks_at_or_above_with_{m}_economic") > 0)),
                "u5_shape.csv", f"{rk}|largest number of economic benchmarks in a block ranked above the economic four", T, "u5_shape.py", grid=r.grid)
            if hasattr(r, "axis_skew"):
                add(f"axis.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}", r.axis_skew, num(r.axis_skew, 2), "u5_shape.csv", f"{rk}|axis_skew", T, "u5_shape.py", "absolute correlation, second eigenvector against skewness", grid=r.grid)
                add(f"axis.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}.p", r.p_axis_skew, pval(r.p_axis_skew), "u5_shape.csv", f"{rk}|p_axis_skew", U, "u5_shape.py", "permutation p", grid=r.grid)
                add(f"axis2f.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}", r.twofactor_loading_difference_vs_skew, num(r.twofactor_loading_difference_vs_skew, 2), "u5_shape.csv", f"{rk}|twofactor_loading_difference_vs_skew", T, "u5_shape.py", grid=r.grid)
                add(f"phi2f.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}", r.twofactor_factor_correlation, num(r.twofactor_factor_correlation, 2), "u5_shape.csv", f"{rk}|twofactor_factor_correlation", T, "u5_shape.py", grid=r.grid)
                add(f"wt.{r.grid.lower()}.{SC[r.transform]}.{VER[r.scale]}.agentic.pct", r.onefactor_weight_tbhard_tbv21_gdpval, pct(r.onefactor_weight_tbhard_tbv21_gdpval, 0), "u5_shape.csv", f"{rk}|onefactor_weight_tbhard_tbv21_gdpval", T, "u5_shape.py", grid=r.grid)
        add("shape.perms", int(Sh.permutations.iloc[0]), f"{int(Sh.permutations.iloc[0]):,}".replace(",", "{,}"), "u5_shape.csv", "permutations", T, "u5_shape.py")
        ot = Sh[Sh["transform"] != "identity"]
        add("shape.other.rs.min", ot.spearman.min(), s2(ot.spearman.min()), "u5_shape.csv", "most negative spearman over the transformed scales, both grids", T, "u5_shape.py")
        add("shape.other.rs.max", ot.spearman.max(), s2(ot.spearman.max()), "u5_shape.csv", "least negative spearman over the transformed scales, both grids", T, "u5_shape.py")
        add("shape.other.p.min", ot.p_spearman.min(), pval(ot.p_spearman.min()), "u5_shape.csv", "smallest permutation p over the transformed scales, both grids", U, "u5_shape.py")
    if ex("u5_skew.csv"):
        Sk = pd.read_csv(f"{OUT}/u5_skew.csv"); Sk = Sk[Sk.grid == "G96"].set_index("benchmark")
        for b, r in Sk.iterrows():
            add(f"top10.{SHORT[b]}.pct", r.share_top_tenth_of_range, pct(r.share_top_tenth_of_range, 0), "u5_skew.csv", f"G96|{b}|share_top_tenth_of_range", T, "u5_shape.py")
            add(f"bottom10.{SHORT[b]}.pct", r.share_bottom_tenth_of_range, pct(r.share_bottom_tenth_of_range, 0), "u5_skew.csv", f"G96|{b}|share_bottom_tenth_of_range", T, "u5_shape.py")
        neg = Sk[Sk.skewness < -0.25]; pos = Sk[Sk.skewness > 0.5]
        add("skew.neg.n", len(neg), {5: "five"}.get(len(neg), str(len(neg))), "u5_skew.csv", "G96|benchmarks with skewness below -0.25", T, "u5_shape.py")
        add("skew.neg.max", neg.skewness.max(), s2(neg.skewness.max()), "u5_skew.csv", "G96|least negative skewness among those below -0.25", T, "u5_shape.py")
        add("skew.neg.min", neg.skewness.min(), s2(neg.skewness.min()), "u5_skew.csv", "G96|most negative skewness", T, "u5_shape.py")
        add("skew.pos.n", len(pos), {3: "three"}.get(len(pos), str(len(pos))), "u5_skew.csv", "G96|benchmarks with skewness above 0.5", T, "u5_shape.py")
        add("skew.pos.min", pos.skewness.min(), s2(pos.skewness.min()), "u5_skew.csv", "G96|smallest skewness among those above 0.5", T, "u5_shape.py")
        top3 = Sk.share_top_tenth_of_range.nlargest(3)
        add("top10.top3.min.pct", top3.min(), pct(top3.min(), 0), "u5_skew.csv", "G96|third-largest share_top_tenth_of_range", T, "u5_shape.py")
        add("top10.top3.max.pct", top3.max(), pct(top3.max(), 0), "u5_skew.csv", "G96|largest share_top_tenth_of_range", T, "u5_shape.py")
        add("top10.top3.names", 0, ",".join(SHORT[b] for b in top3.index), "u5_skew.csv", "G96|benchmarks with the three largest share_top_tenth_of_range (check against the text)", T, "u5_shape.py")
    # ---------------------------------------------------------------- U6: calibration of the block statistic
    if ex("u6_block_summary.csv"):
        C6 = pd.read_csv(f"{OUT}/u6_block_summary.csv")
        for r in C6.itertuples():
            k = f"cal.{SC[r.transform]}.{VER[r.scale]}.{rtok(r.rho)}"; rk = f"{r.transform}|{r.scale}|{r.rho}"
            add(f"{k}.rate", r.rate_share_le_005, pct(r.rate_share_le_005, 1), "u6_block_summary.csv", f"{rk}|rate_share_le_005", U, "u6_block_calibration.py", "samples with the economic block in the top 5% of blocks, per cent")
            add(f"{k}.T.p50", r.T_p50, s3(r.T_p50), "u6_block_summary.csv", f"{rk}|T_p50", U, "u6_block_calibration.py")
            add(f"{k}.T.p05", r.T_p05, s3(r.T_p05), "u6_block_summary.csv", f"{rk}|T_p05", U, "u6_block_calibration.py")
            add(f"{k}.T.p95", r.T_p95, s3(r.T_p95), "u6_block_summary.csv", f"{rk}|T_p95", U, "u6_block_calibration.py")
            add(f"{k}.pTge", r.p_T_ge_observed, pct(r.p_T_ge_observed, 1), "u6_block_summary.csv", f"{rk}|p_T_ge_observed", U, "u6_block_calibration.py", "samples with T at least the observed value, per cent")
            add(f"{k}.pTge.count", r.p_T_ge_observed * r.n, f"{int(round(r.p_T_ge_observed * r.n)):,}".replace(",", "{,}"), "u6_block_summary.csv", f"{rk}|p_T_ge_observed times n", U, "u6_block_calibration.py")
            add(f"{k}.pTle", r.p_T_le_observed, pct(r.p_T_le_observed, 1), "u6_block_summary.csv", f"{rk}|p_T_le_observed", U, "u6_block_calibration.py", "samples with T at most the observed value, per cent")
            add(f"{k}.pTle.count", r.p_T_le_observed * r.n, f"{int(round(r.p_T_le_observed * r.n)):,}".replace(",", "{,}"), "u6_block_summary.csv", f"{rk}|p_T_le_observed times n", U, "u6_block_calibration.py")
            add(f"{k}.pshle", r.p_share_le_observed, pct(r.p_share_le_observed, 1), "u6_block_summary.csv", f"{rk}|p_share_le_observed", U, "u6_block_calibration.py")
            add(f"{k}.pshge", r.p_share_ge_observed, pct(r.p_share_ge_observed, 1), "u6_block_summary.csv", f"{rk}|p_share_ge_observed", U, "u6_block_calibration.py")
        add("calobs.reps", int(pd.read_csv(f"{OUT}/u6b_block_summary.csv").n.iloc[0]) if ex("u6b_block_summary.csv") else 0, f"{int(C6.n.iloc[0]):,}".replace(",", "{,}"), "u6b_block_summary.csv", "n", T, "u6b_block_observed_marginals.py")
        add("cal.reps", int(C6.n.iloc[0]), f"{int(C6.n.iloc[0]):,}".replace(",", "{,}"), "u6_block_summary.csv", "n", T, "u6_block_calibration.py")
    if ex("u6b_block_summary.csv"):
        C6b = pd.read_csv(f"{OUT}/u6b_block_summary.csv")
        for r in C6b.itertuples():
            k = f"calobs.{ {'reported': 'rep', 'normal': 'nrm'}[r.statistic_scale] }.{rtok(r.rho)}".replace(" ", ""); rk = f"observed marginals|{r.statistic_scale}|{r.rho}"
            add(f"{k}.rate", r.rate_share_le_005, pct(r.rate_share_le_005, 1), "u6b_block_summary.csv", f"{rk}|rate_share_le_005", U, "u6b_block_observed_marginals.py")
            add(f"{k}.T.p50", r.T_p50, s3(r.T_p50), "u6b_block_summary.csv", f"{rk}|T_p50", U, "u6b_block_observed_marginals.py")
            add(f"{k}.T.p05", r.T_p05, s3(r.T_p05), "u6b_block_summary.csv", f"{rk}|T_p05", U, "u6b_block_observed_marginals.py")
            add(f"{k}.T.p95", r.T_p95, s3(r.T_p95), "u6b_block_summary.csv", f"{rk}|T_p95", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pTge", r.p_T_ge_observed, pct(r.p_T_ge_observed, 1), "u6b_block_summary.csv", f"{rk}|p_T_ge_observed", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pTle", r.p_T_le_observed, pct(r.p_T_le_observed, 1), "u6b_block_summary.csv", f"{rk}|p_T_le_observed", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pTle.count", r.p_T_le_observed * r.n, f"{int(round(r.p_T_le_observed * r.n)):,}".replace(",", "{,}"), "u6b_block_summary.csv", f"{rk}|p_T_le_observed times n", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pTge.count", r.p_T_ge_observed * r.n, f"{int(round(r.p_T_ge_observed * r.n)):,}".replace(",", "{,}"), "u6b_block_summary.csv", f"{rk}|p_T_ge_observed times n", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pTle.ord", r.p_T_le_observed, ordinal(round(100 * r.p_T_le_observed)), "u6b_block_summary.csv", f"{rk}|p_T_le_observed as a percentile", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pshle", r.p_share_le_observed, pct(r.p_share_le_observed, 1), "u6b_block_summary.csv", f"{rk}|p_share_le_observed", U, "u6b_block_observed_marginals.py")
            add(f"{k}.pshge", r.p_share_ge_observed, pct(r.p_share_ge_observed, 1), "u6b_block_summary.csv", f"{rk}|p_share_ge_observed", U, "u6b_block_observed_marginals.py")
            add(f"{k}.share.p50", r.share_p50, num(r.share_p50, 2), "u6b_block_summary.csv", f"{rk}|share_p50", U, "u6b_block_observed_marginals.py")
    # ---------------------------------------------------------------- U7: one latent dimension with the observed distributions
    if ex("u7_summary.csv"):
        S7 = pd.read_csv(f"{OUT}/u7_summary.csv"); O7 = pd.read_csv(f"{OUT}/u7_observed.csv").iloc[0]
        A7 = pd.read_csv(f"{OUT}/u7_sim_replicates.csv.gz")
        rate = lambda x: ("0" if x == 0 else ("100" if x == 1 else pct(x, 1)))
        Q = S7.set_index(["quantity", "rho"]); F7 = "u7_summary.csv"; P7 = "u7_marginal_sim.py"
        cnt = lambda q, rho: str(int(round(Q.loc[(q, rho), "value"] * Q.loc[(q, rho), "n"])))
        for rho in sorted(S7.rho.unique()):
            k = f"u7.{rtok(rho)}"; v = lambda q: float(Q.loc[(q, rho), "value"])
            for rule in ("pa", "bic", "map", "cv"):
                add(f"{k}.{rule}", v(f"rate_{rule}_ge2"), rate(v(f"rate_{rule}_ge2")), F7, f"{rho}|rate_{rule}_ge2", U, P7, "samples retaining two or more factors, per cent")
                add(f"{k}.{rule}.obs", v(f"rate_{rule}_ge_observed"), rate(v(f"rate_{rule}_ge_observed")), F7, f"{rho}|rate_{rule}_ge_observed", U, P7, "samples retaining at least the observed count, per cent")
                add(f"{k}.{rule}.meank", v(f"mean_k_{rule}"), num(v(f"mean_k_{rule}"), 2), F7, f"{rho}|mean_k_{rule}", U, P7)
            add(f"{k}.block", v("rate_block_share_le_005"), rate(v("rate_block_share_le_005")), F7, f"{rho}|rate_block_share_le_005", U, P7)
            add(f"{k}.loadrule", v("rate_d7_loading_rule_at_k3"), rate(v("rate_d7_loading_rule_at_k3")), F7, f"{rho}|rate_d7_loading_rule_at_k3", U, P7)
            for q in ("p05", "p50", "p95"):
                add(f"{k}.skewcorr.{q}", v(f"skew_corr_{q}"), s2(v(f"skew_corr_{q}")), F7, f"{rho}|skew_corr_{q}", U, P7)
                add(f"{k}.meanabs.{q}", v(f"mean_abs_resid_{q}"), u3(v(f"mean_abs_resid_{q}")), F7, f"{rho}|mean_abs_resid_{q}", U, P7)
                add(f"{k}.topblock.T.{q}", v(f"T_observed_top_{q}"), s3(v(f"T_observed_top_{q}")), F7, f"{rho}|T_observed_top_{q}", U, P7)
                add(f"{k}.T.{q}", v(f"T_econ_{q}"), s3(v(f"T_econ_{q}")), F7, f"{rho}|T_econ_{q}", U, P7)
            add(f"{k}.skewcorr.ple", v("p_skew_corr_le_observed"), rate(v("p_skew_corr_le_observed")), F7, f"{rho}|p_skew_corr_le_observed", U, P7)
            add(f"{k}.topblock.rate", v("rate_top_is_observed_top"), rate(v("rate_top_is_observed_top")), F7, f"{rho}|rate_top_is_observed_top", U, P7)
            add(f"{k}.topblock.pge.count", v("p_T_observed_top_ge_observed"), cnt("p_T_observed_top_ge_observed", rho), F7, f"{rho}|p_T_observed_top_ge_observed times n", U, P7)
            add(f"{k}.meanabs.pge.count", v("p_mean_abs_resid_ge_observed"), cnt("p_mean_abs_resid_ge_observed", rho), F7, f"{rho}|p_mean_abs_resid_ge_observed times n", U, P7)
            add(f"{k}.meanabs.pge", v("p_mean_abs_resid_ge_observed"), rate(v("p_mean_abs_resid_ge_observed")), F7, f"{rho}|p_mean_abs_resid_ge_observed", U, P7)
            for lab, name in (("c2", "mean_to_f1"), ("c4", "f1_to_k3"), ("c5", "mean_to_k3")):
                for q in ("mean", "p05", "p50", "p95"):
                    add(f"{k}.{lab}.{q}", v(f"dmse_{name}_{q}"), s3(v(f"dmse_{name}_{q}")), F7, f"{rho}|dmse_{name}_{q}", U, P7)
                add(f"{k}.{lab}.pge", v(f"p_dmse_{name}_ge_observed"), rate(v(f"p_dmse_{name}_ge_observed")), F7, f"{rho}|p_dmse_{name}_ge_observed", U, P7)
                add(f"{k}.{lab}.pge.count", v(f"p_dmse_{name}_ge_observed"), cnt(f"p_dmse_{name}_ge_observed", rho), F7, f"{rho}|p_dmse_{name}_ge_observed times n", U, P7)
                add(f"{k}.{lab}.pooled", v(f"rate_pooled_{name}_above_zero"), rate(v(f"rate_pooled_{name}_above_zero")), F7, f"{rho}|rate_pooled_{name}_above_zero", U, P7)
                add(f"{k}.{lab}.rule", v(f"rate_rule_{name}"), rate(v(f"rate_rule_{name}")), F7, f"{rho}|rate_rule_{name}", U, P7)
            add(f"{k}.errors", v("replicates_with_error"), rate(v("replicates_with_error")), F7, f"{rho}|replicates_with_error", U, P7)
        for (c, rho), g in A7.groupby(["condition", "rho"]):
            add(f"u7.{rtok(rho)}.bic.max", g.k_bic.max(), str(int(g.k_bic.max())), "u7_sim_replicates.csv.gz", f"{rho}|max k_bic", U, "u7_marginal_sim.py")
            add(f"u7.{rtok(rho)}.pa.max", g.k_pa.max(), str(int(g.k_pa.max())), "u7_sim_replicates.csv.gz", f"{rho}|max k_pa", U, "u7_marginal_sim.py")
            add(f"u7.{rtok(rho)}.cv.ge3", (g.k_cv >= 3).mean(), rate((g.k_cv >= 3).mean()), "u7_sim_replicates.csv.gz", f"{rho}|share with k_cv at least 3", U, "u7_marginal_sim.py")
        add("u7.reps.light", int(A7.groupby("condition").size().iloc[0]), f"{int(A7.groupby('condition').size().iloc[0]):,}".replace(",", "{,}"), "u7_sim_replicates.csv.gz", "replicates per condition", T, "u7_marginal_sim.py")
        add("u7.reps.heavy", int(A7[A7.condition == 0].dmse_c2.notna().sum()), str(int(A7[A7.condition == 0].dmse_c2.notna().sum())), "u7_sim_replicates.csv.gz", "replicates with the predictive test, per condition", T, "u7_marginal_sim.py")
        add("u7.conditions", int(A7.condition.nunique()), {4: "four"}.get(int(A7.condition.nunique()), str(int(A7.condition.nunique()))), "u7_sim_replicates.csv.gz", "conditions", T, "u7_marginal_sim.py")
        add("u7.obs.skewcorr", O7.skew_corr, s2(O7.skew_corr), "u7_observed.csv", "skew_corr", T, "u7_marginal_sim.py")
        add("u7.obs.meanabs", O7.mean_abs_resid, u3(O7.mean_abs_resid), "u7_observed.csv", "mean_abs_resid", T, "u7_marginal_sim.py")
        add("u7.obs.topblock.T", O7.T_observed_top, s3(O7.T_observed_top), "u7_observed.csv", "T_observed_top", T, "u7_marginal_sim.py")
    if ex("u7_second_axis_summary.csv"):
        X7 = pd.read_csv(f"{OUT}/u7_second_axis_summary.csv"); Xo = pd.read_csv(f"{OUT}/u7_second_axis_observed.csv").iloc[0]
        for q in Xo.index:
            add(f"u7ax.obs.{q}", Xo[q], num(Xo[q], 2) if "share" not in q else pct(Xo[q], 1), "u7_second_axis_observed.csv", q, T, "u7_second_axis.py")
        for r in X7.itertuples():
            pop = {"observed_marginals": "obs", "normal_marginals": "nor"}[r.population]
            k = f"u7ax.{pop}.{rtok(r.rho)}.{r.quantity}"; rk = f"{r.population}|{r.rho}|{r.quantity}"
            fm = (lambda x: pct(x, 1)) if "share" in r.quantity else (lambda x: num(x, 2))
            add(f"{k}.mean", r.mean, fm(r.mean), "u7_second_axis_summary.csv", f"{rk}|mean", U, "u7_second_axis.py")
            add(f"{k}.p50", r.p50, fm(r.p50), "u7_second_axis_summary.csv", f"{rk}|p50", U, "u7_second_axis.py")
            add(f"{k}.p05", r.p05, fm(r.p05), "u7_second_axis_summary.csv", f"{rk}|p05", U, "u7_second_axis.py")
            add(f"{k}.p95", r.p95, fm(r.p95), "u7_second_axis_summary.csv", f"{rk}|p95", U, "u7_second_axis.py")
            add(f"{k}.pge", r.p_ge_observed, pct(r.p_ge_observed, 1) if 0 < r.p_ge_observed < 1 else str(int(100 * r.p_ge_observed)), "u7_second_axis_summary.csv", f"{rk}|p_ge_observed", U, "u7_second_axis.py", "per cent of samples at or above the observed value")
            add(f"{k}.pge.count", r.p_ge_observed * r.n, str(int(round(r.p_ge_observed * r.n))), "u7_second_axis_summary.csv", f"{rk}|p_ge_observed times n", U, "u7_second_axis.py")
        add("u7ax.reps", int(X7.n.iloc[0]), f"{int(X7.n.iloc[0]):,}".replace(",", "{,}"), "u7_second_axis_summary.csv", "n", T, "u7_second_axis.py")
    # ---------------------------------------------------------------- U5 and U4: contrasts at B = 200,000
    if ex("bigB_all.csv"):
        Bg = pd.read_csv(f"{OUT}/bigB_all.csv")
        sc5 = Bg[Bg["scale"].isin(["rank", "rank_dateadj", "normal", "normal_dateadj", "logit", "logit_dateadj"])]
        cfgu = sc5[sc5.unit.isin(["configuration", "developer"])]
        stok = {"rank": ("rank", "raw"), "rank_dateadj": ("rank", "adj"), "normal": ("nrm", "raw"), "normal_dateadj": ("nrm", "adj"), "logit": ("logit", "raw"), "logit_dateadj": ("logit", "adj")}
        for r in cfgu.itertuples():
            a, b = r.contrast.split("->"); tg = TSET.get(r.target_set) if r.target == "pooled" else SHORT[r.target]
            if tg is None:
                continue
            s, v = stok[r.scale]; k = f"scp.{r.grid.lower()}.{s}.{v}.{a}-{b}.{tg}"; rk = f"{r.grid}|{r.scale}|{r.contrast}|{r.target_set}|{r.target}"
            if r.unit == "configuration":
                add(k, r.dmse, s3(r.dmse), "bigB_all.csv", rk, T, "u5_block_scale.py", "dMSE on a transformed scale, ridge", grid=r.grid)
            add(f"{k}.ci.{'cfg' if r.unit == 'configuration' else 'dev'}", r.dmse, ci(r.ci_lo, r.ci_hi), "bigB_all.csv", f"{rk}|{r.unit}", U, "bigB_all.py", "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000", grid=r.grid)
        # how many targets of the block clear zero on each transformed scale
        single = sc5[(sc5.unit == "configuration") & (sc5.target_set == "single")]
        E4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]; E5 = E4 + ["terminalbenchHard"]
        for (grid, scale, con), d in single.groupby(["grid", "scale", "contrast"]):
            a, b = con.split("->"); s, v = stok[scale]
            for nm, members in (("four", E4), ("five", E5)):
                n = int((d[d.target.isin(members)].ci_lo > 0).sum())
                add(f"scpmaj.{grid.lower()}.{s}.{v}.{a}-{b}.{nm}", n, str(n), "bigB_all.csv", f"{grid}|{scale}|{con}|targets of the block of {nm} with a configuration-level interval above zero", U, "bigB_all.py", unit="B=200000", grid=grid)
        # ranges of the plan's contrast over the three transformed scales
        for grid, tset, tg in (("G96", "economic4", "econ"), ("G89", "economic5", "econ5"), ("G89", "economic4", "econ"), ("G96", "nonecon8", "non")):
            for con in ("mean->f1", "mean->k3", "f1->k3", "f1->raw", "k3->raw"):
                d = sc5[(sc5.grid == grid) & (sc5.target_set == tset) & (sc5.target == "pooled") & (sc5.contrast == con) & (sc5.unit == "configuration")]
                a, b = con.split("->")
                for nm, sub in (("raw", d[~d["scale"].str.contains("dateadj")]), ("adj", d[d["scale"].str.contains("dateadj")])):
                    if len(sub) == 0:
                        continue
                    k = f"scp.{grid.lower()}.other.{nm}.{a}-{b}.{tg}"
                    add(f"{k}.min", sub.dmse.min(), s3(sub.dmse.min()), "bigB_all.csv", f"{grid}|{tset}|{con}|min over the three transformed scales, {nm}", T, "u5_block_scale.py")
                    add(f"{k}.max", sub.dmse.max(), s3(sub.dmse.max()), "bigB_all.csv", f"{grid}|{tset}|{con}|max over the three transformed scales, {nm}", T, "u5_block_scale.py")
                    add(f"{k}.above", int((sub.ci_lo > 0).sum()), str(int((sub.ci_lo > 0).sum())), "bigB_all.csv", f"{grid}|{tset}|{con}|transformed scales with a configuration-level interval above zero, {nm}", U, "bigB_all.py")
        # U4: tree learners on regression-form three-factor scores and on raw scores
        tr = Bg[(Bg.grid == "G96") & (Bg.learner.isin(["rf", "gbm"])) & (Bg.variant == "archived") & (Bg["scale"] == "raw") & (Bg.scheme == "random") & (Bg.pool == "eleven") & (Bg.target == "pooled")]
        for r in tr[tr.contrast.isin(["mean->k3reg", "f1->k3reg", "k3reg->raw", "mean->raw", "f1->raw", "k3->k3reg"])].itertuples():
            tg = TSET.get(r.target_set)
            if tg is None:
                continue
            a, b = r.contrast.split("->"); k = f"u4.{r.learner}.{a}-{b}.{tg}"; rk = f"G96|{r.learner}|{r.contrast}|{r.target_set}"
            u = {"configuration": "cfg", "base_model": "base", "developer": "dev"}[r.unit]
            if r.unit == "configuration":
                add(k, r.dmse, s3(r.dmse), "bigB_all.csv", rk, T, "job_trees_extra.py", "dMSE, tree learner", grid="G96")
            add(f"{k}.ci.{u}", r.dmse, ci(r.ci_lo, r.ci_hi), "bigB_all.csv", f"{rk}|{r.unit}", U, "bigB_all.py", "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000", grid="G96")
    if ex("u4_metrics_trees_extra.csv"):
        M4 = pd.read_csv(f"{OUT}/u4_metrics_trees_extra.csv")
        E4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]
        for (lr, rep), d in M4.groupby(["learner", "representation"]):
            for nm, sub in (("econ", d[d.target.isin(E4)]), ("non", d[~d.target.isin(E4)])):
                add(f"u4.r2.{lr}.{rep}.{nm}", sub.test_r2.mean(), u3(sub.test_r2.mean()), "u4_metrics_trees_extra.csv", f"G96|{lr}|{rep}|mean test_r2, {nm}", T, "job_trees_extra.py", grid="G96")
                add(f"u4.mse.{lr}.{rep}.{nm}", sub.test_mse.mean(), u3(sub.test_mse.mean()), "u4_metrics_trees_extra.csv", f"G96|{lr}|{rep}|mean test_mse, {nm}", T, "job_trees_extra.py", grid="G96")


# ---------------------------------------------------------------- U7 (normal scores), U8 (replication), U9 (bent index)
DS = {"AA-96 (main grid)": "aa96", "AA-409": "aa409", "Open LLM Leaderboard v2": "oll2", "Desai et al., all columns": "desaiall", "Desai et al., capability tests": "desaicap",
      "Epoch benchmark table": "epoch", "HELM (Burnell et al.), complete tasks": "helm", "HELM (Burnell et al.), all 27 tasks": "helmall"}


def register_more(add, s3, u3, ci, pct, num, OUT):
    ex = lambda f: os.path.exists(f"{OUT}/{f}")
    T, U = "recomputed", "statistically_reproduced"; s2 = lambda x: f"{x:+.2f}"
    rate = lambda x: ("0" if x == 0 else ("100" if x == 1 else pct(x, 1)))
    if ex("u8_replication.csv"):
        S = pd.read_csv(f"{OUT}/u8_replication.csv"); F, P = "u8_replication.csv", "u8_replication.py"
        for r in S.itertuples():
            k = f"rep.{DS[r.dataset]}"; rk = r.dataset
            add(f"{k}.n", r.n_models, f"{int(r.n_models):,}".replace(",", "{,}"), F, f"{rk}|n_models", T, P); add(f"{k}.p", r.n_benchmarks, str(int(r.n_benchmarks)), F, f"{rk}|n_benchmarks", T, P)
            for col, nm, f in (("a_reported", "a", 2), ("a_normal", "anorm", 2), ("eig2_reported", "eig2", 2), ("eig2_normal", "eig2norm", 2), ("ref_a_p05", "ref.p05", 2), ("ref_a_p50", "ref.p50", 2), ("ref_a_p95", "ref.p95", 2),
                               ("ref_eig2_p50", "refeig2.p50", 2), ("ref_eig2_p95", "refeig2.p95", 2), ("skew_min", "skewmin", 1), ("skew_max", "skewmax", 1)):
                add(f"{k}.{nm}", getattr(r, col), num(getattr(r, col), f), F, f"{rk}|{col}", U if col.startswith("ref") else T, P)
            add(f"{k}.eigshare", r.eig1_share_reported, pct(r.eig1_share_reported, 0), F, f"{rk}|eig1_share_reported", T, P)
            add(f"{k}.preported", r.p_reported, pval(r.p_reported), F, f"{rk}|p_reported", U, P); add(f"{k}.pnormal", r.p_normal, pval(r.p_normal), F, f"{rk}|p_normal", U, P)
            ch = r.eig2_normal / r.eig2_reported - 1; add(f"{k}.eig2change", ch, f"{abs(100 * ch):.0f}", F, f"{rk}|eig2_normal over eig2_reported minus one, absolute per cent", T, P)
            if r.bic_reported == r.bic_reported:
                add(f"{k}.bic", r.bic_reported, str(int(r.bic_reported)), F, f"{rk}|bic_reported", T, P); add(f"{k}.bicnorm", r.bic_normal, str(int(r.bic_normal)), F, f"{rk}|bic_normal", T, P)
        h = S.set_index("dataset"); four = ["AA-96 (main grid)", "AA-409", "Epoch benchmark table", "HELM (Burnell et al.), complete tasks"]
        ch = (1 - h.loc[four].eig2_normal / h.loc[four].eig2_reported)
        add("rep.four.eig2drop.min", ch.min(), pct(ch.min(), 0), F, "smallest fall of the second eigenvalue over the four matrices with the alignment", T, P); add("rep.four.eig2drop.max", ch.max(), pct(ch.max(), 0), F, "largest fall over the four", T, P)
        a4 = h.loc[four].a_reported; add("rep.four.a.min", a4.min(), num(a4.min(), 2), F, "smallest a_reported over the four", T, P); add("rep.four.a.max", a4.max(), num(a4.max(), 2), F, "largest a_reported over the four", T, P)
        two = ["Open LLM Leaderboard v2", "Desai et al., all columns", "Desai et al., capability tests"]; a2 = h.loc[two].a_reported
        add("rep.two.a.max", a2.max(), num(a2.max(), 2), F, "largest a_reported over the two matrices without the alignment (three analyses)", T, P)
        import hashlib
        hh = hashlib.sha256(open(f"{OUT}/PLAN_replication.md", "rb").read()).hexdigest(); add("rep.hash.a", 0, hh[:32], "PLAN_replication.md", "sha256[:32]", T, "make_numbers.py"); add("rep.hash.b", 0, hh[32:], "PLAN_replication.md", "sha256[32:]", T, "make_numbers.py")
    if ex("u7_normal_reference.csv"):
        R = pd.read_csv(f"{OUT}/u7_normal_reference.csv"); F, P = "u7_normal_reference.csv", "u7_normal_reference.py"
        for r in R.itertuples():
            k = f"nref.{r.grid.lower()}.{VER[r.scale]}.{ {'chi2': 'chi2', 'k_bic': 'bic', 'eig2': 'eig2', 'mean_abs_resid': 'meanabs'}[r.quantity] }"; f = {"chi2": 0, "k_bic": 0, "eig2": 2, "mean_abs_resid": 3}[r.quantity]; rk = f"{r.grid}|{r.scale}|{r.quantity}"
            for c in ("observed", "ref_p50", "ref_p95", "ref_max"):
                add(f"{k}.{c.replace('ref_', '')}", getattr(r, c), num(getattr(r, c), f), F, f"{rk}|{c}", T if c == "observed" else U, P)
            add(f"{k}.pge", r.p_ge_observed, rate(r.p_ge_observed), F, f"{rk}|p_ge_observed", U, P)
            if r.quantity == "k_bic":
                add(f"{k}.rate", r.rate_two_or_more, rate(r.rate_two_or_more), F, f"{rk}|rate_two_or_more", U, P)
        add("nref.reps", int(R.reps.iloc[0]), f"{int(R.reps.iloc[0]):,}".replace(",", "{,}"), F, "reps", T, P)
    if ex("u7_pairs.csv"):
        Q = pd.read_csv(f"{OUT}/u7_pairs.csv"); F, P = "u7_pairs.csv", "u7_normal_reference.py"
        for r in Q.itertuples():
            k = f"cor.{SHORT[r.a]}-{SHORT[r.b]}"; add(f"{k}.pearson", r.pearson, num(r.pearson, 2), F, f"{r.a}|{r.b}|pearson", T, P); add(f"{k}.spearman", r.spearman, num(r.spearman, 2), F, f"{r.a}|{r.b}|spearman", T, P)
        add("cor.higher.n", int((Q.gap > 0).sum()), str(int((Q.gap > 0).sum())), F, "pairs with Spearman above Pearson", T, P); add("cor.pairs", len(Q), str(len(Q)), F, "pairs", T, P)
        from scipy import stats
        rs = stats.spearmanr(Q.gap, Q.skew_difference).statistic; add("cor.gap.skew", rs, num(rs, 2), F, "Spearman correlation of the gap with the skewness difference", T, P)
    if ex("u9_metrics.csv"):
        M = pd.read_csv(f"{OUT}/u9_metrics.csv"); F, P = "u9_metrics.csv", "u9_bent_index.py"; E4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]
        for (g, sc), d in M.groupby(["grid", "scale"]):
            for nm, sub in (("econ", d[d.target.isin(E4)]), ("non", d[~d.target.isin(E4)])):
                for c in ("r2_bent", "r2_line"):
                    add(f"u9.{g.lower()}.{'rep' if sc == 'raw' else 'nrm'}.{c.replace('_', '')}.{nm}", sub[c].mean(), num(sub[c].mean(), 2), F, f"{g}|{sc}|mean {c}, {nm}", T, P)
    if ex("bigB_all.csv"):
        B = pd.read_csv(f"{OUT}/bigB_all.csv"); B = B[(B.learner == "ridge") & (B.pool == "eleven") & (B.scheme == "random") & (B.repetition == 0) & (B.target == "pooled") & B.contrast.isin(["mean->bent", "bent->k3", "f1->bent", "bent->raw"]) & B.unit.isin(["configuration", "developer"])]
        for r in B.itertuples():
            tg = TSET.get(r.target_set); sc = {"raw": "rep", "normal": "nrm"}.get(r.scale)
            if tg is None or sc is None:
                continue
            a, b = r.contrast.split("->"); k = f"u9c.{r.grid.lower()}.{sc}.{a}-{b}.{tg}"; rk = f"{r.grid}|{r.scale}|{r.contrast}|{r.target_set}"
            if r.unit == "configuration":
                add(k, r.dmse, s3(r.dmse), "bigB_all.csv", rk, T, "u9_bent_index.py", "dMSE, isotonic regression on the mean index against ridge", grid=r.grid)
            add(f"{k}.ci.{'cfg' if r.unit == 'configuration' else 'dev'}", r.dmse, ci(r.ci_lo, r.ci_hi), "bigB_all.csv", f"{rk}|{r.unit}", U, "bigB_all.py", "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000", grid=r.grid)


def register_bent(add, s3, u3, ci, pct, num, OUT):
    if not os.path.exists(f"{OUT}/u9_bent_replication.csv"):
        return
    R = pd.read_csv(f"{OUT}/u9_bent_replication.csv"); F, P = "u9_bent_replication.csv", "u9_bent_replication.py"; T, U = "recomputed", "statistically_reproduced"
    for r in R.itertuples():
        k = f"bent.{DS[r.dataset]}.{'rep' if r.scale == 'reported' else 'nrm'}"; rk = f"{r.dataset}|{r.scale}"
        add(f"{k}.line", r.r2_line, num(r.r2_line, 2), F, f"{rk}|r2_line", T, P); add(f"{k}.bent", r.r2_bent, num(r.r2_bent, 2), F, f"{rk}|r2_bent", T, P)
        add(f"{k}.gain", r.gain, f"{r.gain:+.2f}", F, f"{rk}|gain", T, P); add(f"{k}.improved", r.benchmarks_improved, str(int(r.benchmarks_improved)), F, f"{rk}|benchmarks_improved", T, P)
        add(f"{k}.dmse", r.dmse, s3(r.dmse), F, f"{rk}|dmse", T, P); add(f"{k}.dmse.ci", r.dmse, ci(r.dmse_lo, r.dmse_hi), F, f"{rk}|dmse_lo, dmse_hi", U, P, "interval, B = 5,000", r.dmse_lo, r.dmse_hi, unit="B=5000")
    M = pd.read_csv(f"{OUT}/u9_metrics.csv"); M = M[M.grid == "G96"]
    for r in M.itertuples():
        k = f"bent1.{'rep' if r.scale == 'raw' else 'nrm'}.{SHORT[r.target]}"; rk = f"G96|{r.scale}|{r.target}"
        add(f"{k}.line", r.r2_line, num(r.r2_line, 2), "u9_metrics.csv", f"{rk}|r2_line", T, "u9_bent_index.py"); add(f"{k}.bent", r.r2_bent, num(r.r2_bent, 2), "u9_metrics.csv", f"{rk}|r2_bent", T, "u9_bent_index.py")


def register_facts(add, s3, u3, ci, pct, num, OUT):
    ex = lambda f: os.path.exists(f"{OUT}/{f}"); T, U = "recomputed", "statistically_reproduced"
    if ex("u5_levels.csv"):
        L = pd.read_csv(f"{OUT}/u5_levels.csv")
        for r in L.itertuples():
            if r.benchmark == "gdpval_elo":
                continue
            m = 100 * r.median; add(f"lev.{SHORT[r.benchmark]}.median.pct", r.median, f"{m:.1f}" if abs(m) < 1 else f"{m:.0f}", "u5_levels.csv", f"{r.benchmark}|median", T, "u5_date.py")
            add(f"lev.{SHORT[r.benchmark]}.max.pct", r.maximum, pct(r.maximum, 0), "u5_levels.csv", f"{r.benchmark}|maximum", T, "u5_date.py"); add(f"lev.{SHORT[r.benchmark]}.zeros", r.zeros, str(int(r.zeros)), "u5_levels.csv", f"{r.benchmark}|zeros", T, "u5_date.py")
    if ex("u5_date.csv"):
        D = pd.read_csv(f"{OUT}/u5_date.csv")
        for r in D.itertuples():
            add(f"scdate.{r.grid.lower()}.{SC[r.transform]}", r.r2_date_one_factor, num(r.r2_date_one_factor, 2), "u5_date.csv", f"{r.grid}|{r.transform}|r2_date_one_factor", T, "u5_date.py")
        g = D[D.grid == "G96"].r2_date_one_factor
        add("scdate.min", g.min(), num(g.min(), 2), "u5_date.csv", "G96|min r2_date_one_factor over scales", T, "u5_date.py"); add("scdate.max", g.max(), num(g.max(), 2), "u5_date.csv", "G96|max over scales", T, "u5_date.py")
    if ex("u5_loadings.csv"):
        Ld = pd.read_csv(f"{OUT}/u5_loadings.csv"); Ld = Ld[(Ld.k == 2) & (Ld["scale"] == "raw")]
        for r in Ld.itertuples():
            add(f"ld2.{SC[r.transform]}.{SHORT[r.benchmark]}.f{r.factor}", r.loading, f"{r.loading:+.2f}", "u5_loadings.csv", f"{r.transform}|raw|k=2|{r.benchmark}|factor {r.factor}", T, "u5_block_scale.py")
    if ex("u5_transforms_rules.csv"):
        R = pd.read_csv(f"{OUT}/u5_transforms_rules.csv"); W = R.pivot(index=["grid", "transform"], columns="scale", values="share_k3_best"); W["drop"] = 100 * (W.raw - W.dateadj)
        for (g, how), r in W.iterrows():
            add(f"scdrop.{g.lower()}.{SC[how]}", r["drop"], num(r["drop"], 1), "u5_transforms_rules.csv", f"{g}|{how}|share_k3_best raw minus dateadj, points", T, "u5_transforms.py")
        add("scdrop.min", W["drop"].min(), num(W["drop"].min(), 1), "u5_transforms_rules.csv", "min drop over grids and scales", T, "u5_transforms.py"); add("scdrop.max", W["drop"].max(), num(W["drop"].max(), 1), "u5_transforms_rules.csv", "max drop over grids and scales", T, "u5_transforms.py")
        o = R[(R["transform"] != "identity")]
        add("scshare3.min", o.share_k3_best.min(), pct(o.share_k3_best.min(), 0), "u5_transforms_rules.csv", "min share_k3_best over transformed scales", T, "u5_transforms.py"); add("scshare3.max", o.share_k3_best.max(), pct(o.share_k3_best.max(), 0), "u5_transforms_rules.csv", "max share_k3_best over transformed scales", T, "u5_transforms.py")
        g = R[R.grid == "G96"]
        add("sc.eig.all.min", g.eig1_share.min(), pct(g.eig1_share.min(), 0), "u5_transforms_rules.csv", "G96|min eig1_share over all scales, raw and adjusted", T, "u5_transforms.py"); add("sc.eig.all.max", g.eig1_share.max(), pct(g.eig1_share.max(), 0), "u5_transforms_rules.csv", "G96|max eig1_share", T, "u5_transforms.py")
        gr = g[g["scale"] == "raw"]; add("sc.eig.raw.min", gr.eig1_share.min(), pct(gr.eig1_share.min(), 0), "u5_transforms_rules.csv", "G96|min eig1_share over scales, raw", T, "u5_transforms.py"); add("sc.eig.raw.max", gr.eig1_share.max(), pct(gr.eig1_share.max(), 0), "u5_transforms_rules.csv", "G96|max eig1_share over scales, raw", T, "u5_transforms.py")
        ga = g[g["scale"] == "dateadj"]; add("sc.eig.adj.min", ga.eig1_share.min(), pct(ga.eig1_share.min(), 0), "u5_transforms_rules.csv", "G96|min eig1_share over scales, adjusted", T, "u5_transforms.py"); add("sc.eig.adj.max", ga.eig1_share.max(), pct(ga.eig1_share.max(), 0), "u5_transforms_rules.csv", "G96|max eig1_share over scales, adjusted", T, "u5_transforms.py")
    if ex("u6_block_summary.csv") and ex("u6b_block_summary.csv"):
        A = pd.read_csv(f"{OUT}/u6_block_summary.csv"); B = pd.read_csv(f"{OUT}/u6b_block_summary.csv"); excl = []
        fm = lambda x: (f"{100 * x:.1f}").rstrip("0").rstrip(".") if x else "0"
        for (how, sc), d in A.groupby(["transform", "scale"]):
            e = d[d.p_T_le_observed < 0.05].rho.min(); excl.append(e); add(f"excl.{SC[how]}.{VER[sc]}.pct", e, fm(e), "u6_block_summary.csv", f"{how}|{sc}|smallest rho with p_T_le_observed below 0.05", U, "u6_block_calibration.py")
        for sc, d in B.groupby("statistic_scale"):
            e = d[d.p_T_le_observed < 0.05].rho.min(); excl.append(e); k = {"reported": "rep", "normal": "nrm"}[sc]
            add(f"exclobs.{k}.pct", e, fm(e), "u6b_block_summary.csv", f"{sc}|smallest rho with p_T_le_observed below 0.05", U, "u6b_block_observed_marginals.py")
            ok = d[(d.p_T_le_observed >= 0.05) & (d.p_T_ge_observed >= 0.05)].rho
            add(f"compat.{k}.lo.pct", ok.min(), fm(ok.min()), "u6b_block_summary.csv", f"{sc}|smallest rho with both tail shares at least 0.05", U, "u6b_block_observed_marginals.py"); add(f"compat.{k}.hi.pct", ok.max(), fm(ok.max()), "u6b_block_summary.csv", f"{sc}|largest rho with both tail shares at least 0.05", U, "u6b_block_observed_marginals.py")
        add("excl.all.pct", max(excl), fm(max(excl)), "u6_block_summary.csv; u6b_block_summary.csv", "largest over all cells of the smallest excluded rho", U, "u6_block_calibration.py")
    if ex("u5_block.csv"):
        Bk = pd.read_csv(f"{OUT}/u5_block.csv"); a = Bk[Bk["scale"] == "dateadj"]
        add("sc.adj.share.min.pct", a.share_m4.min(), pct(a.share_m4.min(), 0), "u5_block.csv", "min share_m4 over all date-adjusted cells, both grids", T, "u5_block_scale.py")
        for n, w in enumerate(("zero", "one", "two", "three", "four", "five", "six")):
            pass
    if ex("bigB_all.csv"):
        F4 = pd.read_csv(f"{OUT}/fig4_predict_by_scale.csv"); d = F4[(F4["transform"] != "identity") & (F4.contrast == "mean->f1") & (F4.target_set == "economic4")]
        W = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
        add("sch4.cells", len(d), W[len(d)], "fig4_predict_by_scale.csv", "transformed cells, mean to one factor, economic four", T, "fig_data.py"); add("sch4.zero", int(((d.ci_lo <= 0) & (d.ci_hi >= 0)).sum()), W[int(((d.ci_lo <= 0) & (d.ci_hi >= 0)).sum())], "fig4_predict_by_scale.csv", "of which the interval contains zero", U, "fig_data.py")
        r = d[d["scale"] == "raw"].dmse; add("sch4.raw.min", r.min(), s3(r.min()), "fig4_predict_by_scale.csv", "min over transformed scales, raw", T, "fig_data.py"); add("sch4.raw.max", r.max(), s3(r.max()), "fig4_predict_by_scale.csv", "max over transformed scales, raw", T, "fig_data.py")


def register_text(add, s3, u3, ci, pct, num, OUT):
    """Forms that the main text prints: contrasts with the sign turned, unpredicted shares by scale, logit ties."""
    T, U = "recomputed", "statistically_reproduced"; E4 = ["gdpval_elo", "terminalbenchV21", "tauBanking", "tau2"]
    B = pd.read_csv(f"{OUT}/bigB_all.csv"); B = B[(B.learner == "ridge") & (B.pool == "eleven") & (B.scheme == "random") & (B.repetition == 0) & (B.target == "pooled") & (B.contrast == "bent->k3") & (B.unit.isin(["configuration", "developer"]))]
    for r in B.itertuples():
        tg = TSET.get(r.target_set); sc = {"raw": "rep", "normal": "nrm"}.get(r.scale)
        if tg is None or sc is None:
            continue
        k = f"u9c.{r.grid.lower()}.{sc}.k3-bent.{tg}"; rk = f"{r.grid}|{r.scale}|bent->k3|{r.target_set}, sign turned"
        if r.unit == "configuration":
            add(k, -r.dmse, s3(-r.dmse), "bigB_all.csv", rk, T, "u9_bent_index.py", grid=r.grid)
        add(f"{k}.ci.{'cfg' if r.unit == 'configuration' else 'dev'}", -r.dmse, ci(-r.ci_hi, -r.ci_lo), "bigB_all.csv", f"{rk}|{r.unit}", U, "bigB_all.py", "interval, B = 200,000", -r.ci_hi, -r.ci_lo, unit="B=200000", grid=r.grid)
    O = pd.read_csv(f"{OUT}/oof_linear_U5.csv.gz"); O = O[(O.grid == "G96") & (O.representation == "raw")].copy(); O["se"] = (O.y_std - O.y_pred) ** 2
    for sc, d in O.groupby("scale"):
        g = d.groupby("target").agg(m=("se", "mean"), v=("y_std", lambda s: float(np.var(s)))); un = g.m / g.v; tok = {"rank": "rank.raw", "rank_dateadj": "rank.adj", "normal": "nrm.raw", "normal_dateadj": "nrm.adj", "logit": "logit.raw", "logit_dateadj": "logit.adj"}[sc]
        for nm, s in (("econ", un[un.index.isin(E4)]), ("non", un[~un.index.isin(E4)])):
            add(f"unp.{tok}.{nm}.min", s.min(), pct(s.min(), 0), "oof_linear_U5.csv.gz", f"G96|{sc}|raw|min unpredicted share, {nm}", T, "u5_block_scale.py"); add(f"unp.{tok}.{nm}.max", s.max(), pct(s.max(), 0), "oof_linear_U5.csv.gz", f"G96|{sc}|raw|max unpredicted share, {nm}", T, "u5_block_scale.py")
    import v3core as vc
    G = vc.grid(vc.load(), "G96"); n = int((G.critpt < 0.005).sum())
    add("logit.ties", n, str(n), "aa_analysis_models.csv", "G96|CritPt scores below 0.005, tied by the logit's clipping", T, "u5_transforms.py")
    fr = [c for c in vc.PRIMARY if c not in ("omniscience", "gdpval_elo", "critpt")]; m = int(sum(((G[c] < 0.005) | (G[c] > 0.995)).sum() for c in fr))
    add("logit.ties.other", m, str(m), "aa_analysis_models.csv", "G96|scores of the other nine fractions outside [0.005, 0.995]", T, "u5_transforms.py")


def register_all11(add, s3, u3, ci, pct, num, OUT):
    """Mean index to all eleven scores, ridge, at the plan's unit and block and on the main grid, by scale."""
    B = pd.read_csv(f"{OUT}/bigB_all.csv"); B = B[(B.pool == "eleven") & (B.scheme == "random") & (B.repetition == 0) & (B.learner == "ridge") & (B.variant == "archived") & (B.target == "pooled") & (B.unit == "configuration") & (B.contrast == "mean->raw")]
    tok = {"raw": "rep.raw", "dateadj": "rep.adj", "rank": "rank.raw", "rank_dateadj": "rank.adj", "normal": "nrm.raw", "normal_dateadj": "nrm.adj", "logit": "logit.raw", "logit_dateadj": "logit.adj"}
    for r in B.itertuples():
        tg = TSET.get(r.target_set)
        if tg is None or r.scale not in tok:
            continue
        k = f"all11.{r.grid.lower()}.{tok[r.scale]}.{tg}"; add(k, r.dmse, s3(r.dmse), "bigB_all.csv", f"{r.grid}|{r.scale}|mean->raw|{r.target_set}", "recomputed", "bigB_all.py", grid=r.grid)
        add(f"{k}.ci", r.dmse, ci(r.ci_lo, r.ci_hi), "bigB_all.csv", f"{r.grid}|{r.scale}|mean->raw|{r.target_set}|configuration", "statistically_reproduced", "bigB_all.py", "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000", grid=r.grid)
    d = B[(B.grid == "G89") & (B.target_set == "economic5") & B["scale"].isin(["raw", "rank", "normal", "logit"])]
    add("all11.g89.min", d.dmse.min(), s3(d.dmse.min()), "bigB_all.csv", "G89|economic5|mean->raw|min over the four scales", "recomputed", "bigB_all.py"); add("all11.g89.max", d.dmse.max(), s3(d.dmse.max()), "bigB_all.csv", "G89|economic5|mean->raw|max over the four scales", "recomputed", "bigB_all.py")
    add("all11.g89.cells", len(d), str(len(d)), "bigB_all.csv", "G89|economic5|mean->raw|scales", "recomputed", "bigB_all.py"); add("all11.g89.above", int((d.ci_lo > 0).sum()), str(int((d.ci_lo > 0).sum())), "bigB_all.csv", "G89|economic5|mean->raw|scales with the interval above zero", "statistically_reproduced", "bigB_all.py")
    e = B[(B.grid == "G96") & (B.target_set == "economic4") & B["scale"].isin(["raw", "rank", "normal", "logit"])]
    add("all11.g96.above", int((e.ci_lo > 0).sum()), {3: "three", 4: "four", 2: "two"}.get(int((e.ci_lo > 0).sum()), str(int((e.ci_lo > 0).sum()))), "bigB_all.csv", "G96|economic4|mean->raw|scales with the interval above zero", "statistically_reproduced", "bigB_all.py")


def register_table1(add, num, OUT):
    """Range of the date-adjustment drop over the three transformed scales and both grids."""
    R = pd.read_csv(f"{OUT}/u5_transforms_rules.csv"); W = R.pivot_table(index=["grid", "transform"], columns="scale", values="share_k3_best"); d = (W["raw"] - W["dateadj"]) * 100
    o = d[d.index.get_level_values("transform") != "identity"]
    add("scdrop.other.min", o.min(), num(o.min(), 1), "u5_transforms_rules.csv", "min drop over grids and the three transformed scales, points", "recomputed", "u5_transforms.py")
    add("scdrop.other.max", o.max(), num(o.max(), 1), "u5_transforms_rules.csv", "max drop over grids and the three transformed scales, points", "recomputed", "u5_transforms.py")


def register_bent_range(add, s2, OUT):
    """Range of the gain in mean out-of-fold R-squared from bending the average, normal scores, replication tables."""
    import csv as _csv
    R = pd.read_csv(f"{OUT}/u9_bent_replication.csv")
    col = {c.lower(): c for c in R.columns}
    d = R[(R[col["scale"]] == "normal") & ~R[col["dataset"]].str.contains("AA-96|all 27 tasks")] if "dataset" in col else R[R[col["scale"]] == "normal"]
    g = d["r2_bent"] - d["r2_line"] if "r2_bent" in d else d["gain"]
    add("bent.nrm.gain.min", g.min(), s2(g.min()), "u9_bent_replication.csv", "min gain on normal scores over the replication tables", "recomputed", "u9_bent_replication.py")
    add("bent.nrm.gain.max", g.max(), s2(g.max()), "u9_bent_replication.csv", "max gain on normal scores over the replication tables", "recomputed", "u9_bent_replication.py")


def register_words(add, OUT):
    """Counts that the text prints as words."""
    S = pd.read_csv(f"{OUT}/u6b_block_summary.csv"); r = S[(S.statistic_scale == "normal") & (S.rho == 0)].iloc[0]; n = int(round(r.p_T_ge_observed * r.n))
    add("calobs.nrm.r000.pTge.words", n, {0: "never", 1: "once", 2: "twice"}.get(n, f"{n} times"), "u6b_block_summary.csv", "normal scores|rho = 0|samples with T at or above the observed value, in words", "statistically_reproduced", "u6b_block_observed_marginals.py")


def register_split(add, pct, OUT):
    """Two-factor split by the sign of skewness, and where HELM models sit on the hardest reasoning tasks."""
    L = pd.read_csv(f"{OUT}/u5_loadings.csv"); L = L[(L.grid == "G96") & (L.scale == "raw") & (L.k == 2)]
    sk = pd.read_csv(f"{OUT}/u5_skew.csv"); sk = sk[sk.grid == "G96"].set_index("benchmark").skewness
    W = {0: "none", 1: "one", 2: "two", 3: "three", 10: "ten", 11: "eleven", 12: "twelve"}
    for how, tok in (("identity", "rep"), ("logit", "logit"), ("rank", "rank"), ("normal", "nrm")):
        d = L[L["transform"] == how].pivot(index="benchmark", columns="factor", values="loading").abs(); top = d.idxmax(axis=1); g = top["gpqa"]
        same = int((top == g).sum()); match = int(((top == g) == (sk.reindex(top.index) < 0)).sum())
        add(f"split.{tok}.samefactor", same, W.get(same, str(same)), "u5_loadings.csv", f"G96|{how}|k = 2|benchmarks whose largest loading is on the factor of GPQA Diamond", "recomputed", "u5_block_scale.py", grid="G96")
        add(f"split.{tok}.signmatch", match, W.get(match, str(match)), "u5_loadings.csv", f"G96|{how}|k = 2|benchmarks on the factor that the sign of their skewness implies", "recomputed", "u5_block_scale.py", grid="G96")
    H = pd.read_csv(f"{OUT}/u24_helm_tasks.csv").set_index("task").share_of_models_in_lowest_quarter; v = [H[c] for c in H.index if c.startswith(("GSM8K", "MATH", "TruthfulQA"))]
    assert len(v) == 3, v
    add("rep.helm.low.min", min(v), pct(min(v), 0), "u24_helm_tasks.csv", "min over GSM8K, MATH, TruthfulQA of the share of models in the lowest quarter of the observed range", "recomputed", "u24_small_additions.py")
    add("rep.helm.low.max", max(v), pct(max(v), 0), "u24_helm_tasks.csv", "max over GSM8K, MATH, TruthfulQA of the share of models in the lowest quarter of the observed range", "recomputed", "u24_small_additions.py")


def register_u10_u11(add, s3, ci, num, pct, OUT):
    """Differences between scales (U10) and the second axis as a curve in the first (U11)."""
    T, U = "recomputed", "statistically_reproduced"; P = pd.read_csv(f"{OUT}/u10_prediction_difference.csv"); SN = {"logit": "logit.raw", "rank": "rank.raw", "normal": "nrm.raw", "logit_dateadj": "logit.adj", "rank_dateadj": "rank.adj", "normal_dateadj": "nrm.adj"}
    un = {"configuration": "cfg", "developer": "dev", "base_model": "base"}
    for r in P[P.contrast.isin(["mean->f1", "bent->k3", "f1->k3"])].itertuples():
        k = f"dif.{r.grid.lower()}.{SN[r.scale]}.{r.contrast.replace('->', '-')}.{TSET[r.target_set]}"; rk = f"{r.grid}|{r.scale}|{r.contrast}|{r.target_set}|{r.unit}"
        if r.unit == "configuration":
            add(k, r.difference, s3(r.difference), "u10_prediction_difference.csv", rk, T, "u10_scale_difference.py", "contrast on the reported scale minus the contrast on the other scale", grid=r.grid)
        add(f"{k}.ci.{un[r.unit]}", r.difference, ci(r.ci_lo, r.ci_hi), "u10_prediction_difference.csv", rk, U, "u10_scale_difference.py", "interval, B = 200,000", r.ci_lo, r.ci_hi, unit="B=200000", grid=r.grid)
    d = P[(P.grid == "G89") & (P.target_set == "economic5") & (P.contrast == "mean->f1") & (P.unit == "configuration") & P["scale"].isin(["logit", "rank", "normal"])]
    add("dif.plan.min", d.difference.min(), s3(d.difference.min()), "u10_prediction_difference.csv", "G89|economic5|mean->f1|min over the three scales", T, "u10_scale_difference.py"); add("dif.plan.max", d.difference.max(), s3(d.difference.max()), "u10_prediction_difference.csv", "G89|economic5|mean->f1|max over the three scales", T, "u10_scale_difference.py")
    add("dif.plan.above", int((d.ci_lo > 0).sum()), str(int((d.ci_lo > 0).sum())), "u10_prediction_difference.csv", "G89|economic5|mean->f1|scales with the interval of the difference above zero", U, "u10_scale_difference.py")
    S = pd.read_csv(f"{OUT}/u10_structure_difference.csv")
    for r in S.itertuples():
        k = f"sdif.{r.grid.lower()}.{SC[r.scale]}.{r.statistic}"; rk = f"{r.grid}|{r.scale}|{r.statistic}|{r.unit}"; f = s3 if r.statistic.startswith("T") else (lambda x: f"{x:+.2f}"); g = ci if r.statistic.startswith("T") else (lambda a, b: f"[{a:+.2f}, {b:+.2f}]")
        if r.unit == "configuration":
            add(k, r.difference, f(r.difference), "u10_structure_difference.csv", rk, T, "u10_scale_difference.py", "value on the other scale minus the value on the reported scale", grid=r.grid)
        add(f"{k}.ci.{un[r.unit]}", r.difference, g(r.ci_lo, r.ci_hi), "u10_structure_difference.csv", rk, U, "u10_scale_difference.py", "interval, B = 2,000", r.ci_lo, r.ci_hi, unit="B=2000 draws of rows", grid=r.grid)
    A = pd.read_csv(f"{OUT}/u11_second_on_first.csv"); DS = {"AA-96 (main grid)": "aa96", "AA-409": "aa409", "Open LLM Leaderboard v2": "oll2", "Desai et al., all columns": "desaiall", "Desai et al., capability tests": "desaicap", "Epoch benchmark table": "epoch", "HELM (Burnell et al.), complete tasks": "helm"}
    for r in A.itertuples():
        if r.dataset in DS:
            for c in ("r2_reported", "r2_normal", "ref_rep_p05", "ref_rep_p50", "ref_rep_p95", "ref_nor_p50", "ref_nor_p95"):
                add(f"arch.{DS[r.dataset]}.{c}", getattr(r, c), pct(getattr(r, c), 0), "u11_second_on_first.csv", f"{r.dataset}|{c}", T if c.startswith("r2") else U, "u11_second_on_first.py", "share of second-axis variance on a parabola in the first axis, per cent")


def register_u12_u13(add, s3, ci, num, pct, OUT):
    """The parabola on four scales with intervals (U12) and one dimension with the observed release dates (U13)."""
    T, U = "recomputed", "statistically_reproduced"; SN = {"reported": "rep", "logit": "logit", "rank": "rank", "normal": "nrm"}; DN = {"raw": "raw", "dateadj": "adj"}
    iv = lambda a, b: f"[{100 * a:.0f}, {100 * b:.0f}]"
    A = pd.read_csv(f"{OUT}/u12_parabola_scales.csv")
    for r in A.itertuples():
        add(f"par.{r.grid.lower()}.{SN[r.scale]}.{DN[r.date]}", r.r2, pct(r.r2, 0), "u12_parabola_scales.csv", f"{r.grid}|{r.scale}|{r.date}|r2", T, "u12_parabola_scales.py", "share of second-axis variance on a parabola in the first axis, per cent", grid=r.grid)
    D = pd.read_csv(f"{OUT}/u11_second_on_first.csv"); D = D[D.dataset.str.startswith(("Open LLM", "Desai"))].r2_reported.max(); add("arch.none.max", D, f"{np.ceil(1000 * D - 1e-9) / 10:.1f}", "u11_second_on_first.csv", "max r2_reported over Open LLM Leaderboard v2 and both analyses of Desai et al.", T, "u11_second_on_first.py", "largest share of the second axis on a parabola where the pattern is absent, per cent, rounded up")
    B = pd.read_csv(f"{OUT}/u12_parabola_bootstrap.csv"); un = {"configuration": "cfg", "developer": "dev"}
    for r in B.itertuples():
        k = f"par.{r.grid.lower()}.{SN[r.scale]}.raw.{'ci' if r.quantity == 'share' else 'dif.ci'}.{un[r.unit]}"
        add(k, r.value, iv(r.ci_lo, r.ci_hi) if r.quantity == "share" else f"[{100 * r.ci_lo:+.0f}, {100 * r.ci_hi:+.0f}]", "u12_parabola_bootstrap.csv", f"{r.grid}|{r.scale}|{r.quantity}|{r.unit}", U, "u12_parabola_scales.py", "bootstrap interval, B = 10,000, per cent", r.ci_lo, r.ci_hi, unit="B=10000 draws of rows", grid=r.grid)
    F = pd.read_csv(f"{OUT}/u12_parabola_reference.csv")
    for r in F.itertuples():
        add(f"par.ref.{SN[r.scale]}.p50", r.ref_p50, pct(r.ref_p50, 0), "u12_parabola_reference.csv", f"{r.scale}|p50", U, "u12_parabola_scales.py", "median of the one-dimension reference, per cent")
        add(f"par.ref.{SN[r.scale]}.range", r.ref_p95, iv(r.ref_p05, r.ref_p95), "u12_parabola_reference.csv", f"{r.scale}|p05 to p95", U, "u12_parabola_scales.py", "central 90% of the one-dimension reference, per cent", r.ref_p05, r.ref_p95)
        add(f"par.ref.{SN[r.scale]}.below", r.share_of_samples_below, pct(r.share_of_samples_below, 0), "u12_parabola_reference.csv", f"{r.scale}|share_of_samples_below", U, "u12_parabola_scales.py", "share of one-dimension samples with a smaller value, per cent")
    C = pd.read_csv(f"{OUT}/u13_calendar_reference.csv")
    g = C[C.statistic == "latent_with_date"].observed.item(); add("cal.latent", g, num(g, 2), "u13_calendar_reference.csv", "latent_with_date", T, "u13_calendar_reference.py", "correlation of the simulated dimension with release date")
    for r in C[C.statistic.isin(["parabola", "parabola_unadj", "eig2", "axis_skew"])].itertuples():
        k = f"cal.{SN[r.scale]}.{DN[r.date]}.{r.statistic.replace('_', '')}"; rk = f"{r.scale}|{r.date}|{r.statistic}"; share = r.statistic.startswith("parabola")
        f = (lambda x: pct(x, 0)) if share else (lambda x: num(x, 2)); j = iv if share else (lambda a, b: f"[{a:.2f}, {b:.2f}]")
        add(k, r.observed, f(r.observed), "u13_calendar_reference.csv", rk + "|observed", T, "u13_calendar_reference.py", "value in the data")
        add(k + ".p50", r.ref_p50, f(r.ref_p50), "u13_calendar_reference.csv", rk + "|p50", U, "u13_calendar_reference.py", "median of one dimension with the observed release dates")
        add(k + ".ref", r.ref_p50, f"{f(r.ref_p50)} {j(r.ref_p05, r.ref_p95)}", "u13_calendar_reference.csv", rk + "|p50 [p05, p95]", U, "u13_calendar_reference.py", "median and central 90% of one dimension with the observed release dates", r.ref_p05, r.ref_p95)
    K = pd.read_csv(f"{OUT}/u12_benchmarks.csv").set_index("benchmark")
    for b, nm in (("critpt", "critpt"), ("scicode", "scicode"), ("lcr", "lcr"), ("gpqa", "gpqa")):
        x = K.loc[b, "skew_logit"]; add(f"skewlogit.{nm}", x, f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$"), "u12_benchmarks.csv", f"{b}|skew_logit", T, "u12_parabola_scales.py", "skewness of the logit scores, 96 configurations")
    F2 = K[K.fraction]; c = float(np.corrcoef(F2["mean"], F2.second_axis)[0, 1]); add("axis.mean.r", abs(c), num(abs(c), 2), "u12_benchmarks.csv", "corr(mean, second_axis) over the ten fractions, absolute", T, "u12_parabola_scales.py", "absolute correlation of mean score and second-axis coefficient over the ten benchmarks scored as fractions")
    for h in ("reported", "normal"):
        q = A[(A.grid == "G96") & (A["scale"] == h) & (A.date == "raw")].r2_quartic.item(); add(f"par.quartic.{SN[h]}", q, pct(q, 0), "u12_parabola_scales.csv", f"G96|{h}|raw|r2_quartic", T, "u12_parabola_scales.py", "share of the second axis on a polynomial of degree four, per cent")
    b = B[(B.grid == "G96") & (B["scale"] == "normal") & (B.quantity == "difference")].set_index("unit"); r = b.loc["configuration"]
    add("par.fall", -r.value, pct(-r.value, 0), "u12_parabola_bootstrap.csv", "G96|normal|difference", T, "u12_parabola_scales.py", "fall of the parabola's share from the reported scale to normal scores, points")
    add("par.fall.ci.cfg", -r.value, f"[{-100 * r.ci_hi:.0f}, {-100 * r.ci_lo:.0f}]", "u12_parabola_bootstrap.csv", "G96|normal|difference|configuration", U, "u12_parabola_scales.py", "interval of the fall, points", -r.ci_hi, -r.ci_lo, unit="B=10000 draws of rows", grid="G96")
