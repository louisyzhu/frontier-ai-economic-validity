# s04_write_results.py -- formats VERIFY_RESULTS.md and VERIFY_RESULTS.csv from the JSON files the other scripts saved.
# No number is typed by hand here. Every value is read from res_s01*.json, res_s02_*.json and res_s03*.json.
import os, sys, json, platform
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd, scipy, sklearn, importlib.metadata as im
from vcommon import COLS, ECON, OTHER, OUT
J = lambda name: json.load(open(f"{OUT}/{name}"))
s1, s1b, s1c, s1d = J("res_s01.json"), J("res_s01b.json"), J("res_s01c.json"), J("res_s01d.json")
e96, e89 = J("res_s02_G96.json"), J("res_s02_G89.json")
s3, s3b, s3c = J("res_s03.json"), J("res_s03b.json"), J("res_s03c.json")
f6 = lambda x: f"{x:.6f}"
p6 = lambda x: f"{x:+.6f}"
def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
long = []   # (item, where, quantity, value)
def rec(item, where, quantity, value):
    long.append(dict(item=item, where=where, quantity=quantity, value=value))
    return value

md = []
md.append("# Independent verification of the round 1 numbers, version 3 of One Capability or Many?")
md.append(f"Recomputed from `data/processed/aa_analysis_models.csv` (421 rows, sha256 `{s3b['data_sha256'][:16]}`) with code written from the "
          f"written definitions alone. Environment is Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
          f"scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, factor_analyzer {im.version('factor_analyzer')}, one thread. "
          "Every number below is read by `s04_write_results.py` from the JSON files that the analysis scripts saved.")

# ---------------- A
A = s1["A"]
md.append("## A. Grid counts")
md.append(table(["Grid", "Rows", "Base models", "Developers"],
                [["G96", rec("A", "G96", "rows", A["G96_rows"]), rec("A", "G96", "base models", A["G96_base_models"]), rec("A", "G96", "developers", A["G96_developers"])],
                 ["G89", rec("A", "G89", "rows", A["G89_rows"]), rec("A", "G89", "base models", A["G89_base_models"]), rec("A", "G89", "developers", A["G89_developers"])]]))

# ---------------- B
md.append("## B. Parallel analysis on G96 (1000 normal matrices of shape 96 x 12, 95th percentile by position)")
rows = []
for lab in ["G96 raw", "G96 date-adjusted"]:
    b = s1["B"][lab]
    assert b["retained"] == b["retained_leading_run"]
    rows.append([lab, rec("B", lab, "retained", b["retained"]), f6(rec("B", lab, "eigenvalue 1", b["eig1"])), f6(rec("B", lab, "threshold 1", b["thr1"])),
                 f6(rec("B", lab, "eigenvalue 2", b["eig2"])), f6(rec("B", lab, "threshold 2", b["thr2"]))])
md.append(table(["Matrix", "Retained", "Eigenvalue 1", "Threshold 1", "Eigenvalue 2", "Threshold 2"], rows))

# ---------------- C
md.append("## C. ML factor models on G96, k = 1 to 5 (n = 96 in chi2 and BIC)")
for lab in ["G96 raw", "G96 date-adjusted"]:
    c = s1["C"][lab]
    rows = []
    for r in c["table"]:
        k = r["k"]
        rows.append([k, f6(rec("C", lab, f"F k={k}", r["F"])), f6(rec("C", lab, f"chi2 k={k}", r["chi2"])), int(rec("C", lab, f"df k={k}", r["df"])),
                     int(r["q"]), f6(rec("C", lab, f"BIC k={k}", r["BIC"])),
                     f6(rec("C", lab, f"chi2 alt psi k={k}", r["chi2_psi_1mh2"])), f6(rec("C", lab, f"BIC alt psi k={k}", r["BIC_psi_1mh2"])),
                     r["n_at_lower_bound"]])
    md.append(f"**{lab}.** k minimising BIC = **{rec('C', lab, 'k min BIC', c['k_min_BIC'])}** (alt psi gives {rec('C', lab, 'k min BIC alt psi', c['k_min_BIC_psi_1mh2'])}).")
    md.append(table(["k", "F", "chi2", "df", "q", "BIC", "chi2, alt psi", "BIC, alt psi", "Uniquenesses on the 0.005 bound"], rows))
md.append("Main columns take psi as the bounded uniquenesses at which the library optimiser stops. The alt columns take psi = 1 - communality. See note 4.")

# ---------------- D
md.append("## D. First-factor share at k = 3 (unrotated ML)")
rows = []
for lab in ["G96 raw", "G96 date-adjusted", "G89 raw", "G89 date-adjusted"]:
    d = s1["D"][lab]; b = s1b[f"{lab}|k=3"]
    rows.append([lab, f6(rec("D", lab, "share, library fit", d["share"])), f6(rec("D", lab, "F, library fit", b["F_lib"])),
                 f6(rec("D", lab, "share, lowest F found", d["share_own_largest"])), f6(rec("D", lab, "lowest F found", b["F_own"]))])
md.append(table(["Matrix", "Share, library fit", "F, library fit", "Share at the lowest F found", "Lowest F found"], rows))
md.append("The first column is the quantity the definition names. On G89 raw the library fit is a local optimum (failure 1). All four shares move with the 0.005 bound (failure 2).")

# ---------------- E
def contrast_rows(res, item, grid, names):
    rows = []
    for c in names:
        v = res["dmse"][c]
        rows.append([f"dMSE({c})", p6(rec(item, grid, f"dMSE({c}) economic four", v["econ4"])), p6(rec(item, grid, f"dMSE({c}) other eight", v["other8"]))])
    return rows
md.append("## E. Ridge, leave-one-benchmark-out, G96")
md.append(table(["Contrast", "Economic four", "Other eight"], contrast_rows(e96, "E", "G96", ["mean->f1", "f1->k3", "mean->k3", "k3->raw"])))
pt = e96["dmse"]["mean->f1"]["per_target"]
md.append("Per-target dMSE(mean->f1), economic targets.")
md.append(table(ECON, [[p6(rec("E", "G96", f"dMSE(mean->f1) {t}", pt[t])) for t in ECON]]))

# ---------------- F
md.append("## F. Bootstrap intervals for the pooled economic contrasts, G96 (B = 2000, percentiles 2.5 and 97.5)")
rows = []
for c in ["mean->f1", "f1->k3", "mean->k3"]:
    b = e96["boot"][c]
    rows.append([f"dMSE({c})", p6(b["point"]),
                 p6(rec("F", "G96", f"{c} configuration lower", b["config"][0])), p6(rec("F", "G96", f"{c} configuration upper", b["config"][1])),
                 p6(rec("F", "G96", f"{c} developer lower", b["developer"][0])), p6(rec("F", "G96", f"{c} developer upper", b["developer"][1]))])
md.append(table(["Contrast", "Point", "Configuration lower", "Configuration upper", "Developer lower", "Developer upper"], rows))

# ---------------- G
md.append("## G. Mean out-of-fold R2, G96")
rows = [["Economic four"] + [f6(rec("G", "G96", f"mean R2 economic four, {r}", e96["r2_mean_econ4"][r])) for r in ["mean", "f1", "k3", "raw"]],
        ["Other eight"] + [f6(rec("G", "G96", f"mean R2 other eight, {r}", e96["r2_mean_other8"][r])) for r in ["mean", "f1", "k3", "raw"]]]
md.append(table(["Targets", "mean", "f1", "k3", "raw"], rows))

# ---------------- H
md.append("## H. Block statistic T on the one-factor residual matrix, G96 (495 blocks of four)")
rows = []
for lab in ["G96 raw", "G96 date-adjusted"]:
    h = s1["H"][lab]
    rows.append([lab, f6(rec("H", lab, "T(economic)", h["T_econ"])), rec("H", lab, "rank", h["rank"]), f6(rec("H", lab, "share at or above", h["share_at_or_above"]))])
md.append(table(["Matrix", "T(economic)", "Rank from the top", "Share at or above"], rows))

# ---------------- I
md.append("## I. Ridge, leave-one-benchmark-out, G89")
md.append(table(["Contrast", "Economic four", "Other eight"], contrast_rows(e89, "I", "G89", ["mean->f1", "f1->k3", "mean->k3"])))

# ---------------- notes
sv = s1["A_sensitivity"]["base_key_variants"]
k421 = sorted({v["unique_421"] for v in sv.values()}); k96 = sorted({v["unique_G96"] for v in sv.values()})
assert len(k421) == 1 and len(k96) == 1 and s1["A_sensitivity"]["G89_same_under_stable_sort"] is True
touched = s1["A_sensitivity"]["names_touched_by_trailing_rule"]
maxalt = max(abs(r["chi2"] - r["chi2_psi_1mh2"]) for lab in ["G96 raw", "G96 date-adjusted"] for r in s1["C"][lab]["table"])
maxrep = max(r["replay_gap"] for lab in ["G96 raw", "G96 date-adjusted"] for r in s1["C"][lab]["table"])
md.append("## Ambiguous points and the reading taken")
notes = [
    rf"**Base key, trailing token.** I used `\s+(?:high|medium|low|minimal)\s*$`, case-insensitive. A single-space form and the absence of any trailing rule give the same grouping ({k421[0]} keys on the 421 rows, {k96[0]} on G96). The rule changes one name, {', '.join(repr(t) for t in touched)}, and the shortened key merges with no other model.",
    "**G89 order and ties.** I used the default pandas sort, and a stable sort returns an identical G89. `groupby` returns the groups in alphabetical key order and I kept that order, so the outer folds on G89 are cut on it. Three of the 89 rows take at least one of the twelve scores from a lower-ranked configuration of the same base model. Days for a G89 row come from the release date that `first()` returns.",
    "**Retained count.** The number of eigenvalues above their thresholds and the number of leading eigenvalues above them coincide on both matrices. Both matrices face the same thresholds, since shape and seed are the same.",
    f"**psi in the discrepancy F.** FactorAnalyzer keeps the loadings and discards the bounded uniquenesses. I replayed its optimiser call with the same start, bounds and options and took the vector it stops at. The replayed loadings equal `loadings_` to {maxrep:.0e}. The main chi2 and BIC columns use that psi. The alt columns use psi = 1 - communality, the value `get_uniquenesses()` returns. The two differ where a uniqueness sits on the 0.005 bound (k = 3 and k = 5), by at most {maxalt:.4f} in chi2, and they select the same k.",
    "**n for the date-adjusted matrix.** n = 96 enters chi2 and BIC on both matrices.",
    "**First factor.** Column 0 of `loadings_`. The library orders unrotated ML factors by their sum of squared loadings.",
    "**Bootstrap.** A fresh `default_rng(42)` for every interval and every unit. Index vectors address rows in grid order. Percentiles use the numpy default interpolation. Sequential draws, one block draw of shape (B, n) and `rng.choice` return identical index vectors.",
    "**Fits inside folds.** FactorAnalyzer received the standardised training-fold predictors as a numpy array. The factor scores enter the ridge unscaled, as the definition states.",
]
md.append("\n".join(f"{i}. {t}" for i, t in enumerate(notes, 1)))

lib, low = s1c["library fit"], s1c["lowest discrepancy found"]
rs = s1c["random_starts_300"]
rs_low = sum(v for k, v in rs.items() if abs(float(k) - low["F"]) < 1e-4); rs_lib = sum(v for k, v in rs.items() if abs(float(k) - lib["F"]) < 1e-4)
assert rs_low + rs_lib == 300
other_gap = max(abs(v["gap"]) for k, v in s1b.items() if k != "G89 raw|k=3")
n96 = len([f for f in s3["G96"]["folds_where_library_fit_is_not_the_best"] if f["k"] == 3]); n89 = len([f for f in s3["G89"]["folds_where_library_fit_is_not_the_best"] if f["k"] == 3])
n96_1 = len([f for f in s3["G96"]["folds_where_library_fit_is_not_the_best"] if f["k"] == 1]); n89_1 = len([f for f in s3["G89"]["folds_where_library_fit_is_not_the_best"] if f["k"] == 1])
b96, b89, z96, z89, r89, x96, x89, r96 = s3["G96"]["best"], s3["G89"]["best"], s3["G96"]["Z"], s3["G89"]["Z"], s3["G89"]["R"], s3["G96"]["X"], s3["G89"]["X"], s3["G96"]["R"]
keys = list(z96.keys())
gapX = max(max(abs(x96[k] - z96[k]) for k in keys), max(abs(x89[k] - z89[k]) for k in keys))
gapR96 = max(abs(r96[k] - z96[k]) for k in keys)
gapR89e = max(abs(r89[k] - z89[k]) for k in keys if k.endswith("econ4"))
hit = [h for h in s3c["G89"]["hits"] if h["max_gap_common_part"] > 1e-2]
assert len(hit) == 1
sds = [x for c in s3["G96"]["boot"].values() for x in c["mc_sd_config"] + c["mc_sd_developer"]]
chk96, chk89 = e96["checks"], e89["checks"]
bounds = ["0.02", "0.01", "0.005", "0.002", "0.001", "0.0001", "1e-06"]
mats = ["G96 raw", "G96 date-adjusted", "G89 raw", "G89 date-adjusted"]
assert all(s1d[m]["0.005"]["on_bound"] == ["critpt"] for m in mats)
drop = {b: 100 * (s1d["G96 raw"][b]["share_largest"] - s1d["G96 date-adjusted"][b]["share_largest"]) for b in bounds}
md.append("## Failures and fragile points")
fails = [
    f"**G89 raw at k = 3 (item D).** The library fit stops at a local optimum of the likelihood, with F = {lib['F']:.6f} and share {lib['share']:.6f}. Inside the same bounds my optimiser (analytic gradient, 16 starts) reaches F = {low['F']:.6f} with share {low['share']:.6f}. Of 300 random starts {rs_low} reach the lower solution and {rs_lib} reach the library's. The library optimiser lands on the upper solution from its default start, from a 0.5 start and under tighter tolerances. On every other matrix and k from 1 to 5 the library fit matches my optimiser to {other_gap:.0e} in F.",
    f"**The share of item D moves with the 0.005 bound.** At the lowest F the k = 3 fit of every one of the four matrices has the `critpt` uniqueness on the bound. Table D uses the 0.005 bound, as defined. The table under this list gives the share from my optimiser at other bounds. The G96 raw minus date-adjusted gap reads {drop['0.01']:.1f} points at a 0.01 bound, {drop['0.005']:.1f} at 0.005, {drop['0.001']:.1f} at 0.001 and {drop['1e-06']:.1f} at 1e-6.",
    f"**Local optima inside training folds.** The library's three-factor fit sits above the lowest F my optimiser finds in {n96} of 60 target-folds on G96 and {n89} of 60 on G89 ({n96_1} and {n89_1} for the one-factor fit). Items E, F, G and I use the library fit, as defined. With the lower-F solution in those folds, G96 economic dMSE(f1->k3) moves from {z96['f1->k3|econ4']:+.6f} to {b96['f1->k3|econ4']:+.6f} and dMSE(mean->k3) from {z96['mean->k3|econ4']:+.6f} to {b96['mean->k3|econ4']:+.6f}. The G89 economic values stay at {b89['f1->k3|econ4']:+.6f} and {b89['mean->k3|econ4']:+.6f}. The G89 other-eight dMSE(mean->k3) moves from {z89['mean->k3|other8']:+.6f} to {b89['mean->k3|other8']:+.6f}.",
    f"**Rounding-level sensitivity in one G89 fold.** For target `{hit[0]['target']}`, fold {hit[0]['fold']}, the library ends at another optimum (F = {hit[0]['F_corr_input']:.6f} against {hit[0]['F_scores_input']:.6f}) when it receives the training-fold correlation matrix in place of the scores, an input difference of {hit[0]['max_abs_input_gap']:.0e}. The G89 other-eight values then read {r89['f1->k3|other8']:+.6f} for dMSE(f1->k3) and {r89['mean->k3|other8']:+.6f} for dMSE(mean->k3). Raw scores in place of standardised scores change no contrast by more than {gapX:.0e} on either grid. The correlation-matrix input changes no G96 contrast by more than {gapR96:.0e} and no G89 economic contrast by more than {gapR89e:.0e}.",
    f"**Monte Carlo noise in the interval limits.** Over 40 other seeds the SD of a limit in table F lies between {min(sds):.4f} and {max(sds):.4f}. The limits are firm to about three decimals.",
    f"**Checks that passed.** No factor fit raised a convergence warning. GridSearchCV with Ridge agrees with my own closed-form ridge and my own inner folds to {max(chk96['max_prediction_gap_vs_own_ridge'], chk89['max_prediction_gap_vs_own_ridge']):.0e} in every prediction, with {chk96['penalty_mismatches'] + chk89['penalty_mismatches']} penalty mismatches in 480 selections. A second derivation of E, F, G and I from the saved out-of-fold errors agrees to {max(s3b['G96']['max_gap_point'], s3b['G89']['max_gap_point'], s3b['G96']['max_gap_limits'], s3b['G89']['max_gap_limits']):.0e}.",
]
md.append("\n".join(f"{i}. {t}" for i, t in enumerate(fails, 1)))
md.append("First-factor share at k = 3 by lower bound on the uniquenesses (my optimiser, lowest F of 16 starts, context for failure 2).")
rows = []
for m in mats:
    rows.append([m] + [f6(rec("D context", m, f"share at lower bound {b}", s1d[m][b]["share_largest"])) for b in bounds])
md.append(table(["Matrix"] + [f"bound {b}" for b in bounds], rows))

md.append("## Disclosures")
md.append("1. `PLAN_v3_round1.md`, which the brief told me to read, carries a table of locked values from the earlier round. I tuned nothing to them. "
          f"Where they overlap with my output they agree at the printed precision, with one exception. The plan prints the configuration interval for G96 dMSE(mean->k3) as [+0.0164, +0.0559], and definition 9 gives [{e96['boot']['mean->k3']['config'][0]:+.4f}, {e96['boot']['mean->k3']['config'][1]:+.4f}].\n"
          "2. While my cells ran, the compute tool's run records listed the names of files that another job was writing under `results/v3_round1/`. The tool reports every file that changes in the shared work folder. I opened none of them.")

md.append("## Files in `<verify>/`")
md.append(table(["File", "Content"], [
    ["`vcommon.py`", "Grids, standardisation, date adjustment, parallel analysis, ML factor helpers, block statistic"],
    ["`s01_grids_factor.py`, `res_s01.json`", "Items A, B, C, D, H"],
    ["`s01b_g89_k3_diagnostic.py`, `s01c_g89_k3_confirm.py`, `s01d_bound_sensitivity.py`", "Library fit against my optimiser on every matrix and k. The two solutions on G89 raw at k = 3. The share under other bounds"],
    ["`s02_lobo.py`, `res_s02_G96.json`, `res_s02_G89.json`, `oof_G96.npz`, `oof_G89.npz`", "Items E, F, G, I and the out-of-fold errors"],
    ["`s03_sensitivity.py`, `s03b_checks.py`, `s03c_input_form.py`, `s03d_boot_enumeration.py`", "Sensitivity and second derivations"],
    ["`s04_write_results.py`", "Writes this file and `VERIFY_RESULTS.csv` (one row per reported number)"],
    ["`G96_grid.csv`, `G89_grid.csv`", "The two grids as built"],
]))
text = "\n\n".join(md) + "\n"
with open(f"{OUT}/VERIFY_RESULTS.md", "w") as fh:
    fh.write(text)
pd.DataFrame(long).to_csv(f"{OUT}/VERIFY_RESULTS.csv", index=False)
i0 = text.find("## D."); i1 = text.find("## E.")
print(text[i0:i1])
print(text[text.find("## Ambiguous"):text.find("## Files")])
print("rows in VERIFY_RESULTS.csv:", len(long), "| bytes in VERIFY_RESULTS.md:", len(text))
