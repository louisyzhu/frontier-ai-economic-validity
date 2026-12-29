# s01c_g89_k3_confirm.py -- confirms with the full discrepancy formula that G89 raw at k = 3 has two bounded-ML solutions
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
from scipy.optimize import minimize
import vcommon as vc
from vcommon import COLS, OUT
np.set_printoptions(precision=4, suppress=True, linewidth=220)
df, g96, g89, t0 = vc.build_grids()
Z89, Z89a = vc.matrices(g89)
R = vc.corr(Z89); n, p, k = len(g89), 12, 3

fa, warns = vc.fa_ml(Z89, k)
rep = vc.lib_replay(fa.corr_, k)
L_lib, psi_lib = fa.loadings_, rep.x
psi_own, L_own, f_own = vc.own_ml(R, k)
out = {}
for nm, L, psi in [("library fit", L_lib, psi_lib), ("lowest discrepancy found", L_own, psi_own)]:
    S = L @ L.T + np.diag(psi)
    F = vc.discrepancy(R, L, psi)
    chi2, dof, q, bic = vc.fit_stats(F, n, p, k)
    ss = np.sort((L ** 2).sum(axis=0))[::-1]
    out[nm] = dict(F=F, chi2=chi2, BIC=bic, share=float(ss[0] / ss.sum()), ss=ss.tolist(), psi=dict(zip(COLS, psi.tolist())),
                   min_eig_S=float(np.linalg.eigvalsh(S).min()), max_abs_diag_gap=float(np.abs(np.diag(S) - 1).max()),
                   n_at_bound=int(np.sum(psi <= 0.005 + 1e-9)))
    print(f"{nm}: F = {F:.6f}, chi2 = {chi2:.4f}, BIC = {bic:.4f}, first-factor share = {ss[0] / ss.sum():.6f}, SS = {ss}, "
          f"uniquenesses at the 0.005 bound = {out[nm]['n_at_bound']}, min eig of S = {out[nm]['min_eig_S']:.4f}, max |diag(S) - 1| = {out[nm]['max_abs_diag_gap']:.2e}")
    print("   psi:", dict(zip(COLS, np.round(psi, 4))))

# how often each solution is reached from random starts (analytic gradient, same bounds)
def fg(psi):
    sc = 1.0 / np.sqrt(psi)
    vals, vecs = np.linalg.eigh(R * np.outer(sc, sc)); vals = vals[::-1]; vecs = vecs[:, ::-1]
    e = vals[k:]
    Lam = np.sqrt(psi)[:, None] * vecs[:, :k] * np.sqrt(np.maximum(vals[:k] - 1.0, 0.0))[None, :]
    return float(np.sum(e - np.log(e) - 1.0)), (np.sum(Lam ** 2, axis=1) + psi - np.diag(R)) / psi ** 2
rng = np.random.default_rng(7)
vals = []
for i in range(300):
    r = minimize(fg, rng.uniform(0.01, 0.99, p), jac=True, method="L-BFGS-B", bounds=[(0.005, 1)] * p,
                 options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-15, "gtol": 1e-10})
    vals.append(round(float(r.fun), 5))
cnt = pd.Series(vals).value_counts().sort_index()
print("300 random starts, discrepancy reached -> count:", cnt.to_dict())
out["random_starts_300"] = {str(a): int(b) for a, b in cnt.items()}
# same question with the lower bound removed almost entirely (1e-6), to see where the lower solution goes
ps2, L2, f2 = vc.own_ml(R, k, lower=1e-6)
ss2 = np.sort((L2 ** 2).sum(axis=0))[::-1]
print(f"with the lower bound at 1e-6: F = {f2:.6f}, share = {ss2[0] / ss2.sum():.6f}, min psi = {ps2.min():.2e}")
out["lower_bound_1e-6"] = dict(F=f2, share=float(ss2[0] / ss2.sum()), min_psi=float(ps2.min()))
with open(f"{OUT}/res_s01c.json", "w") as fh:
    json.dump(out, fh, indent=1)
