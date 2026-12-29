"""Repeat the fits of run_fits.py and keep their parameters, so that other statistics can be computed from the fitted processes.
Same starting points, bounds and settings as run_fits.py. Output: u23_fitted_parameters.csv (one row per correlation r, best of
eight starts, with its sum of squared errors)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from v3paths import RESULTS as OUT; RS = (1.0, 0.95, 0.9, 0.8, 0.7); STARTS = 8


def one(r, k):
    import fitmix as fm
    LO = np.concatenate([[-1.5, -1.5, -4, -1.5], np.full(12, -5.), np.full(12, -3.)]); HI = np.concatenate([[3.5, 1.2, 1.5, 1.2], np.full(12, 5.), np.full(12, 1.5)])
    f = lambda th: np.concatenate([fm.model_corr(th, r) - fm.OBS, .005 * th[4:16], .005 * (th[16:28] + .7), .005 * th[:4]])

    def J(th):
        out = np.empty((160, 28))
        for i in range(28):
            a, b = th.copy(), th.copy(); a[i] = min(th[i] + .05, HI[i]); b[i] = max(th[i] - .05, LO[i]); out[:, i] = (f(a) - f(b)) / (a[i] - b[i])
        return out
    g = np.random.default_rng([5, k]); th = fm.start(0) + (0 if k == 0 else np.concatenate([g.normal(0, .5, 4), g.normal(0, 1., 12), g.normal(0, .3, 12)]))
    x = least_squares(f, np.clip(th, LO + 1e-3, HI - 1e-3), jac=J, bounds=(LO, HI), max_nfev=80).x
    return r, k, float(np.sum((fm.model_corr(x, r) - fm.OBS) ** 2)), x


if __name__ == "__main__":
    R = Parallel(n_jobs=2, verbose=5)(delayed(one)(r, k) for r in RS for k in range(STARTS)); rows = []
    for r in RS:
        b = min((q for q in R if q[0] == r), key=lambda q: q[2]); rows.append(dict(r=r, start=b[1], sse=b[2], rms_residual=np.sqrt(b[2] / 132), **{f"theta{i}": v for i, v in enumerate(b[3])}, status="unplanned"))
    pd.DataFrame(rows).to_csv(f"{OUT}/u23_fitted_parameters.csv", index=False); print(pd.DataFrame(rows)[["r", "start", "sse", "rms_residual"]])
