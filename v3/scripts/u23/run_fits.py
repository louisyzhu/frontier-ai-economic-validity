"""Fit one ability (r = 1) and two abilities (r < 1) to the 66 + 66 observed correlations with the observed margins imposed,
then put tables from each fitted process through the paper's rule. Run: python run_fits.py [starts, default 8] [tables, default 500]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import least_squares
from psylib import *; import fitmix as fm; import two_abilities as ta
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 500
LO = np.concatenate([[-1.5, -1.5, -4, -1.5], np.full(12, -5.), np.full(12, -3.)]); HI = np.concatenate([[3.5, 1.2, 1.5, 1.2], np.full(12, 5.), np.full(12, 1.5)])
def fit(r, th0, nfev=80):
    f = lambda th: np.concatenate([fm.model_corr(th, r) - fm.OBS, .005 * th[4:16], .005 * (th[16:28] + .7), .005 * th[:4]])
    def J(th):
        out = np.empty((160, 28))
        for i in range(28):
            a, b = th.copy(), th.copy(); a[i] = min(th[i] + .05, HI[i]); b[i] = max(th[i] - .05, LO[i]); out[:, i] = (f(a) - f(b)) / (a[i] - b[i])
        return out
    return least_squares(f, np.clip(th0, LO + 1e-3, HI - 1e-3), jac=J, bounds=(LO, HI), max_nfev=nfev).x
SX = np.sort(load96()[1], axis=0)
for r in (1., .95, .9, .85, .8, .7):
    best = None
    for k in range(NS):
        g = np.random.default_rng([5, k]); th = fm.start(0) + (0 if k == 0 else np.concatenate([g.normal(0, .5, 4), g.normal(0, 1., 12), g.normal(0, .3, 12)]))
        x = fit(r, th); sse = float(np.sum((fm.model_corr(x, r) - fm.OBS) ** 2)); best = (sse, x) if best is None or sse < best[0] else best
    rng = np.random.default_rng([12, int(100 * r)]); Y = fm.draw_fit(best[1], r, NT, rng)
    D = np.array([ta.verdict(np.take_along_axis(SX, y.argsort(0).argsort(0), axis=0), rng) for y in Y], float); q = lambda j: "%.2f [%.2f, %.2f]" % tuple(np.percentile(D[:, j], [50, 5, 95]))
    import pandas as pd
    nm = ("parabola_reported", "axis_skew_reported", "eig2_reported", "parabola_normal", "axis_skew_normal", "eig2_normal", "eig1_share_reported", "rule_in_full", "parabola_within_reference", "eig2_reported_above_reference", "eig2_normal_above_reference")
    pd.DataFrame([dict(r=r, sse=best[0], rms_residual=np.sqrt(best[0] / 132), statistic=n_, p05=np.percentile(D[:, j], 5), p50=np.percentile(D[:, j], 50), p95=np.percentile(D[:, j], 95), rate=D[:, j].mean(), n_tables=NT, starts=NS, status="unplanned") for j, n_ in enumerate(nm)]).to_csv(__import__("v3paths").RESULTS + "/u23_fitted_abilities.csv", mode="w" if r == 1. else "a", header=r == 1., index=False)
    print("r %.2f SSE %.4f rms residual %.4f | parabola %s -> %s | |r| %s -> %s | second eigenvalue %s -> %s | rule in full %.1f%% | parabola not above its reference %.1f%% | second eigenvalue above its reference: reported %.1f%%, normal %.1f%%"
          % (r, best[0], np.sqrt(best[0] / 132), q(0), q(3), q(1), q(4), q(2), q(5), *(100 * D[:, 7:].mean(0))), flush=True)
