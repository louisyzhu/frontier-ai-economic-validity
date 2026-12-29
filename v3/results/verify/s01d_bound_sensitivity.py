# s01d_bound_sensitivity.py -- first-factor share at k = 3 as the lower bound on the uniquenesses is moved
# (verifier's optimiser, 16 starts per fit; the definition fixes the bound at 0.005, so this is context for item D only)
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
import vcommon as vc
from vcommon import COLS, OUT
df, g96, g89, t0 = vc.build_grids()
Z96, Z96a = vc.matrices(g96); Z89, Z89a = vc.matrices(g89)
MATS = {"G96 raw": Z96, "G96 date-adjusted": Z96a, "G89 raw": Z89, "G89 date-adjusted": Z89a}
out = {}
for label, Z in MATS.items():
    R = vc.corr(Z)
    out[label] = {}
    for lower in (0.02, 0.01, 0.005, 0.002, 0.001, 1e-4, 1e-6):
        psi, L, f = vc.own_ml(R, 3, lower=lower)
        ss = (L ** 2).sum(axis=0)                     # canonical ML order
        srt = np.sort(ss)[::-1]
        onb = [COLS[i] for i in np.flatnonzero(psi <= lower * (1 + 1e-6) + 1e-12)]
        out[label][str(lower)] = dict(F=f, share_largest=float(srt[0] / srt.sum()), share_first_canonical=float(ss[0] / ss.sum()),
                                      ss_sorted=srt.tolist(), on_bound=onb)
        print(f"{label:18s} lower bound {lower:<7g}: F = {f:.6f}, share (largest SS) = {srt[0] / srt.sum():.6f}, SS = {np.round(srt, 3)}, on the bound: {onb}")
with open(f"{OUT}/res_s01d.json", "w") as fh:
    json.dump(out, fh, indent=1)
