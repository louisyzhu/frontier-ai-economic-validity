# s01_grids_factor.py -- items A, B, C, D, H (grids, parallel analysis, ML factor fits, block statistic)
import os, sys, json, re
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
import vcommon as vc
from vcommon import COLS, ECON, OTHER, OUT
np.set_printoptions(precision=6, suppress=True, linewidth=220)
res = {}

df, g96, g89, t0 = vc.build_grids()
g96.to_csv(f"{OUT}/G96_grid.csv", index=False)
g89.to_csv(f"{OUT}/G89_grid.csv", index=False)

# ------------------------------------------------------------------ A
A = dict(G96_rows=int(len(g96)), G96_base_models=int(g96["base"].nunique()),
         G96_developers=int(g96["modelCreatorName"].nunique()),
         G89_rows=int(len(g89)), G89_developers=int(g89["modelCreatorName"].nunique()),
         G89_base_models=int(g89["base"].nunique()))
res["A"] = A
print("A.", A)

# sensitivity of the ambiguous points in definitions 2 and 3
variants = {
    "whitespace+token+optional whitespace at end (used)": re.compile(r"\s+(?:high|medium|low|minimal)\s*$", re.I),
    "exactly one space + token at end": re.compile(r" (?:high|medium|low|minimal)$", re.I),
    "no trailing rule": re.compile(r"(?!x)x"),
}
sens = {}
for nm, rx in variants.items():
    k421 = df["name"].map(lambda s: vc.base_key(s, rx))
    k96 = g96["name"].map(lambda s: vc.base_key(s, rx))
    sens[nm] = dict(unique_421=int(k421.nunique()), unique_G96=int(k96.nunique()))
    print("   base-key variant:", nm, sens[nm])
touched = [n for n in df["name"] if vc.base_key(n) != vc.base_key(n, variants["no trailing rule"])]
print("   names changed by the trailing rule:", touched)
_, _, g89s, _ = vc.build_grids(sort_kind="stable")
chk = ["base"] + COLS + ["modelCreatorName", "releaseDate", "days"]
same_sort = bool(g89[chk].equals(g89s[chk]))
ii = df["intelligenceIndex"]
print("   G89 identical under a stable sort:", same_sort, "| tied intelligenceIndex values:",
      int(ii.dropna().duplicated().sum()), "| missing intelligenceIndex:", int(ii.isna().sum()))
# how many G89 rows take all twelve scores from the single top row of their base model
srt = df.assign(_ii=ii.fillna(-np.inf)).sort_values("_ii", ascending=False)
top = srt.groupby("base", as_index=False).head(1)
top_complete = set(top.dropna(subset=COLS)["base"])
print("   G89 rows whose twelve scores all sit on the top-ranked row of the base model:",
      int(g89["base"].isin(top_complete).sum()), "of", len(g89))
res["A_sensitivity"] = dict(base_key_variants=sens, names_touched_by_trailing_rule=touched,
                            G89_same_under_stable_sort=same_sort)

Z96, Z96a = vc.matrices(g96)
Z89, Z89a = vc.matrices(g89)
MATS = {"G96 raw": (Z96, len(g96)), "G96 date-adjusted": (Z96a, len(g96)),
        "G89 raw": (Z89, len(g89)), "G89 date-adjusted": (Z89a, len(g89))}

# ------------------------------------------------------------------ B
print("\nB. parallel analysis (1000 normal matrices, default_rng(42), 95th percentile by position)")
thr = vc.pa_thresholds(96, 12)
res["B"] = {}
for label in ["G96 raw", "G96 date-adjusted"]:
    Z, n = MATS[label]
    ev = vc.eig_desc(vc.corr(Z))
    above = ev > thr
    n_all = int(above.sum())
    n_lead = int(len(ev) if above.all() else np.argmin(above))
    res["B"][label] = dict(retained=n_all, retained_leading_run=n_lead, eigenvalues=ev.tolist(),
                           thresholds=thr.tolist(), eig2=float(ev[1]), thr2=float(thr[1]),
                           eig1=float(ev[0]), thr1=float(thr[0]))
    print(f"   {label}: retained = {n_all} (leading run = {n_lead}); eig1 = {ev[0]:.6f} vs {thr[0]:.6f}; "
          f"eig2 = {ev[1]:.6f} vs {thr[1]:.6f}")
    print("      eigenvalues:", ev)
print("      thresholds :", thr)

# ------------------------------------------------------------------ C
print("\nC. ML factor models, k = 1..5")
res["C"] = {}
for label in ["G96 raw", "G96 date-adjusted"]:
    Z, n = MATS[label]
    R = vc.corr(Z); p = R.shape[0]
    rows = []
    for k in range(1, 6):
        fa, warns = vc.fa_ml(Z, k)
        L = fa.loadings_
        rep = vc.lib_replay(fa.corr_, k)
        Lrep = vc.FactorAnalyzer._normalize_ml(rep.x, fa.corr_, k)
        replay_gap = float(np.abs(L @ L.T - Lrep @ Lrep.T).max())
        psi_opt = rep.x                       # bounded uniquenesses at which the library optimiser stops
        psi_h2 = 1.0 - (L ** 2).sum(axis=1)   # one minus communality
        F_opt = vc.discrepancy(R, L, psi_opt)
        F_h2 = vc.discrepancy(R, L, psi_h2)
        psi_own, L_own, f_own = vc.own_ml(R, k)
        F_own = vc.discrepancy(R, L_own, psi_own)
        chi2, dof, q, bic = vc.fit_stats(F_opt, n, p, k)
        chi2_h, _, _, bic_h = vc.fit_stats(F_h2, n, p, k)
        chi2_o, _, _, bic_o = vc.fit_stats(F_own, n, p, k)
        rows.append(dict(k=k, F=F_opt, chi2=chi2, df=dof, q=q, BIC=bic,
                         chi2_psi_1mh2=chi2_h, BIC_psi_1mh2=bic_h,
                         chi2_own=chi2_o, BIC_own=bic_o, F_own=F_own, F_lib_objective=float(rep.fun),
                         min_psi=float(psi_opt.min()), n_at_lower_bound=int(np.sum(psi_opt <= 0.005 + 1e-9)),
                         min_psi_own=float(psi_own.min()), n_at_lower_bound_own=int(np.sum(psi_own <= 0.005 + 1e-9)),
                         min_1mh2=float(psi_h2.min()), lib_success=bool(rep.success), lib_nit=int(rep.nit),
                         replay_gap=replay_gap, warnings=warns))
    T = pd.DataFrame(rows)
    kbic = int(T.loc[T["BIC"].idxmin(), "k"]); kbic_h = int(T.loc[T["BIC_psi_1mh2"].idxmin(), "k"])
    kbic_o = int(T.loc[T["BIC_own"].idxmin(), "k"])
    res["C"][label] = dict(n=int(n), table=rows, k_min_BIC=kbic, k_min_BIC_psi_1mh2=kbic_h, k_min_BIC_own=kbic_o)
    print(f"   {label} (n = {n})")
    print(T[["k", "F", "chi2", "df", "q", "BIC"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print("   k minimising BIC:", kbic)
    print("   variants: psi = 1 - communality | verifier's own optimiser")
    print(T[["k", "chi2_psi_1mh2", "BIC_psi_1mh2", "chi2_own", "BIC_own"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print("   k minimising BIC under the variants:", kbic_h, "|", kbic_o)
    print(T[["k", "min_psi", "n_at_lower_bound", "min_1mh2", "min_psi_own", "n_at_lower_bound_own", "lib_success", "lib_nit", "replay_gap"]].to_string(index=False))
    for r in rows:
        if r["warnings"]:
            print("   warnings at k =", r["k"], r["warnings"])

# ------------------------------------------------------------------ D
print("\nD. first-factor share at k = 3 (unrotated ML, column 0 of loadings_)")
res["D"] = {}
for label, (Z, n) in MATS.items():
    fa, warns = vc.fa_ml(Z, 3)
    L = fa.loadings_
    ss = (L ** 2).sum(axis=0)
    share = float(ss[0] / ss.sum())
    R = vc.corr(Z)
    psi_own, L_own, f_own = vc.own_ml(R, 3)
    ss_own = (L_own ** 2).sum(axis=0)                   # canonical ML order (eigenvalue order)
    rep = vc.lib_replay(fa.corr_, 3)
    res["D"][label] = dict(share=share, ss=ss.tolist(), share_own_first_canonical=float(ss_own[0] / ss_own.sum()),
                           share_own_largest=float(ss_own.max() / ss_own.sum()), ss_own=ss_own.tolist(),
                           min_psi=float(rep.x.min()), n_at_lower_bound=int(np.sum(rep.x <= 0.005 + 1e-9)),
                           lib_success=bool(rep.success), warnings=warns)
    print(f"   {label}: share = {share:.6f}  (SS loadings {ss}); own optimiser: first canonical {ss_own[0] / ss_own.sum():.6f}, "
          f"largest {ss_own.max() / ss_own.sum():.6f}; min psi {rep.x.min():.4f}, at bound {int(np.sum(rep.x <= 0.005 + 1e-9))}, "
          f"converged {rep.success}", warns if warns else "")

# ------------------------------------------------------------------ H
print("\nH. block statistic T on the one-factor residual matrix (495 blocks of four)")
res["H"] = {}
econ_idx = [COLS.index(c) for c in ECON]
for label in ["G96 raw", "G96 date-adjusted"]:
    Z, n = MATS[label]
    R = vc.corr(Z)
    fa, warns = vc.fa_ml(Z, 1)
    lam = fa.loadings_[:, 0]
    Te, rank, share, Ts, blocks = vc.block_stat(R, lam, econ_idx)
    psi_own, L_own, f_own = vc.own_ml(R, 1)
    Te2, rank2, share2, _, _ = vc.block_stat(R, L_own[:, 0], econ_idx)
    top5 = [(tuple(COLS[i] for i in blocks[j]), float(Ts[j])) for j in np.argsort(-Ts)[:5]]
    res["H"][label] = dict(T_econ=Te, rank=rank, share_at_or_above=share, n_blocks=len(blocks),
                           T_econ_own=Te2, rank_own=rank2, share_own=share2, top5=top5, warnings=warns,
                           lam=lam.tolist())
    print(f"   {label}: T(econ) = {Te:.6f}, rank = {rank} of {len(blocks)}, share at or above = {share:.6f} "
          f"| own optimiser: T = {Te2:.6f}, rank = {rank2}, share = {share2:.6f}", warns if warns else "")
    print("      |lam| :", np.abs(lam))

with open(f"{OUT}/res_s01.json", "w") as fh:
    json.dump(res, fh, indent=1)
print("\nsaved", f"{OUT}/res_s01.json")
