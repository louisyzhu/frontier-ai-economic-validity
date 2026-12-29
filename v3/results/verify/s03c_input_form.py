# s03c_input_form.py -- which training folds change when the library is handed the correlation matrix instead of the scores,
# and whether the change sits in the ML fit or in the oblimin rotation
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
import vcommon as vc
from vcommon import COLS, OUT
df, g96, g89, t0 = vc.build_grids()
out = {}
for GRID, g in {"G96": g96, "G89": g89}.items():
    X = g[COLS].to_numpy(dtype=float); n, p = X.shape
    folds = list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))
    hits = []
    worst_ml, worst_rot = 0.0, 0.0
    for ti, t in enumerate(COLS):
        pj = [j for j in range(p) if j != ti]
        for fi, (tr, te) in enumerate(folds):
            Xtr = X[tr][:, pj]
            Ztr = (Xtr - Xtr.mean(axis=0)) / Xtr.std(axis=0, ddof=0)
            R = np.corrcoef(Ztr, rowvar=False)
            fz, _ = vc.fa_ml(Ztr, 3, rotation="oblimin")
            fr = vc.FactorAnalyzer(n_factors=3, rotation="oblimin", method="ml", is_corr_matrix=True).fit(R)
            # rotation-invariant part of the fit: the common-part matrix L Phi L'
            Cz = fz.loadings_ @ fz.phi_ @ fz.loadings_.T
            Cr = fr.loadings_ @ fr.phi_ @ fr.loadings_.T
            d_ml = float(np.abs(Cz - Cr).max())
            d_rot = float(np.abs(np.abs(fz.loadings_) - np.abs(fr.loadings_)).max())
            rz, rr = vc.lib_replay(fz.corr_, 3), vc.lib_replay(R, 3)
            worst_ml, worst_rot = max(worst_ml, d_ml), max(worst_rot, d_rot)
            if d_ml > 1e-4 or d_rot > 1e-4:
                hits.append(dict(target=t, fold=fi, max_gap_common_part=d_ml, max_gap_pattern_loadings=d_rot,
                                 F_scores_input=float(rz.fun), F_corr_input=float(rr.fun),
                                 max_abs_input_gap=float(np.abs(fz.corr_ - R).max())))
    out[GRID] = dict(hits=hits, worst_common_part_gap=worst_ml, worst_pattern_gap=worst_rot)
    print(f"{GRID}: target-folds (of 60) where the three-factor oblimin loadings differ by more than 1e-4 between the two input forms: {len(hits)}")
    for h in hits:
        print("   ", h)
    print(f"   largest gap anywhere: common part {worst_ml:.2e}, pattern loadings {worst_rot:.2e}")
with open(f"{OUT}/res_s03c.json", "w") as fh:
    json.dump(out, fh, indent=1)
