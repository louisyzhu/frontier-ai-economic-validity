# s01b_g89_k3_diagnostic.py -- why the library fit and the verifier's own optimiser differ on G89 raw at k = 3
import os, sys, json
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, "<verify>")
import numpy as np, pandas as pd
from scipy.optimize import minimize
import vcommon as vc
from vcommon import COLS, OUT
np.set_printoptions(precision=5, suppress=True, linewidth=220)

df, g96, g89, t0 = vc.build_grids()
Z96, Z96a = vc.matrices(g96); Z89, Z89a = vc.matrices(g89)
MATS = {"G96 raw": (Z96, 96), "G96 date-adjusted": (Z96a, 96), "G89 raw": (Z89, 89), "G89 date-adjusted": (Z89a, 89)}

def conc(psi, R, k):
    sc = 1.0 / np.sqrt(psi)
    vals, vecs = np.linalg.eigh(R * np.outer(sc, sc))
    vals = vals[::-1]; vecs = vecs[:, ::-1]
    e = vals[k:]
    f = float(np.sum(e - np.log(e) - 1.0))
    Lam = np.sqrt(psi)[:, None] * vecs[:, :k] * np.sqrt(np.maximum(vals[:k] - 1.0, 0.0))[None, :]
    g = (np.sum(Lam ** 2, axis=1) + psi - np.diag(R)) / psi ** 2
    return f, g, Lam

print("library objective at its stopping point vs the verifier's best objective, all matrices and k")
out = {}
for label, (Z, n) in MATS.items():
    R = vc.corr(Z)
    for k in range(1, 6):
        fa, warns = vc.fa_ml(Z, k)
        rep = vc.lib_replay(fa.corr_, k)
        psi_own, L_own, f_own = vc.own_ml(R, k)
        f_lib, g_lib, _ = conc(rep.x, R, k)
        free = (rep.x > 0.005 + 1e-9) & (rep.x < 1 - 1e-9)
        out[f"{label}|k={k}"] = dict(F_lib=f_lib, F_own=f_own, gap=f_lib - f_own, chi2_gap=(n - 1) * (f_lib - f_own),
                                     max_abs_grad_free=float(np.abs(g_lib[free]).max()), lib_msg=str(rep.message))
        print(f"   {label:18s} k={k}: F_lib = {f_lib:.8f}  F_own = {f_own:.8f}  gap = {f_lib - f_own:+.2e}  "
              f"(n-1)*gap = {(n - 1) * (f_lib - f_own):+.5f}  max|grad| on free psi at lib point = {np.abs(g_lib[free]).max():.2e}  {rep.message}")

print("\nG89 raw, k = 3 in detail")
Z, n = MATS["G89 raw"]; R = vc.corr(Z); k = 3; p = 12
fa, warns = vc.fa_ml(Z, k)
rep = vc.lib_replay(fa.corr_, k)
print("   library: success", rep.success, "| nit", rep.nit, "| nfev", rep.nfev, "| message", rep.message)
print("   library psi :", rep.x)
f_lib, g_lib, L_lib = conc(rep.x, R, k)
print("   analytic gradient at the library point:", g_lib)
ss = (fa.loadings_ ** 2).sum(axis=0)
print("   library SS loadings", ss, "share", ss[0] / ss.sum(), "| F", f_lib, "| chi2", (n - 1) * f_lib)
psi_own, L_own, f_own = vc.own_ml(R, k)
ss_o = (L_own ** 2).sum(axis=0)
print("   own psi     :", psi_own)
print("   own SS loadings", ss_o, "share", ss_o[0] / ss_o.sum(), "| F", f_own, "| chi2", (n - 1) * f_own)
# continue from the library's stopping point with the analytic gradient
r2 = minimize(lambda x: conc(x, R, k)[:2], rep.x, jac=True, method="L-BFGS-B", bounds=[(0.005, 1)] * p,
              options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-15, "gtol": 1e-10})
_, _, L2 = conc(r2.x, R, k); ss2 = (L2 ** 2).sum(axis=0)
print("   continuing from the library point with the analytic gradient: F", r2.fun, "share", ss2[0] / ss2.sum(), "psi", r2.x)
# many random starts: which optima exist
rng = np.random.default_rng(1)
found = []
for i in range(60):
    s = rng.uniform(0.02, 0.98, p)
    r = minimize(lambda x: conc(x, R, k)[:2], s, jac=True, method="L-BFGS-B", bounds=[(0.005, 1)] * p,
                 options={"maxiter": 20000, "maxfun": 200000, "ftol": 1e-15, "gtol": 1e-10})
    _, _, Lr = conc(r.x, R, k); ssr = (Lr ** 2).sum(axis=0)
    found.append((round(float(r.fun), 6), round(float(ssr[0] / ssr.sum()), 4), int(np.sum(r.x <= 0.005 + 1e-9))))
tab = pd.Series(found).value_counts()
print("   60 random starts: (F, share, n at bound) -> count")
print(tab.to_string())
# the library's own optimiser from other starting points and with tighter stopping rules
from factor_analyzer import FactorAnalyzer
for nm, st in [("smc start (library default)", (np.diag(fa.corr_) - vc.fam.smc(fa.corr_).T).squeeze()), ("start 0.5 (use_smc=False)", np.full(p, 0.5))]:
    for opts in [{"maxiter": 1000}, {"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-9}]:
        r = minimize(FactorAnalyzer._fit_ml_objective, st, method="L-BFGS-B", bounds=[(0.005, 1)] * p, options=opts, args=(fa.corr_, k))
        Lr = FactorAnalyzer._normalize_ml(r.x, fa.corr_, k); ssr = np.sort((Lr ** 2).sum(axis=0))[::-1]
        print(f"   numerical-gradient L-BFGS-B, {nm}, options {opts}: F = {r.fun:.8f}, share = {ssr[0] / ssr.sum():.6f}, nit = {r.nit}, {r.message}")
with open(f"{OUT}/res_s01b.json", "w") as fh:
    json.dump(out, fh, indent=1)
