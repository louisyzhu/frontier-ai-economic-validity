"""Unplanned follow-up U25. Which statistic should the check on a second dimension use?

The second reading of the draft pointed out that the check compared only the second principal-component eigenvalue
with its limit. That statistic counts the unique variance of a benchmark, and it rarely finds a second ability that correlates highly
with the first. This script therefore computes several statistics for every score table, on the reported scale, on ranks and
on normal scores, and compares each with the same one-dimension simulations (10,000 tables, loadings as in U18):
  eig1_share   share of the total variance on the first dimension
  eig2         second eigenvalue of the correlation matrix
  curve        share of the second dimension that a parabola in the first explains
  misfit       mean absolute residual correlation after one factor (least-squares loadings)
  eig2_common  second eigenvalue after the unique variance has been removed (one-factor communalities on the diagonal)
  same_models  |correlation| between the positions of the models on the second dimension on this scale and on the reported one
  same_weights |cosine| between the weights of the benchmarks on the second dimension on this scale and on the reported one
The last two ask whether the second dimension is still the same one after the change of scale. Their intervals resample models.
For the main table of 96 configurations the script also gives every statistic on all four scales, logits included.
Output: u25_statistics.csv, u25_same_dimension.csv, u25_weights.csv, u25_main_table.csv. The computation is in csrc/u25.c.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, ctypes, subprocess, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import rankdata, norm
HERE = os.path.dirname(os.path.abspath(__file__)); None
import v3core as vc, u8_replication as u8
from u5_transforms import transform
from v3paths import RESULTS as OUT; SCALES = ("reported", "normal", "rank"); NAMES = ("eig1_share", "eig2", "curve", "misfit", "eig2_common", "same_models", "same_weights"); NS = len(NAMES)
SEED, NREF, NBOOT = 20261228, 10_000, 2000
SO = os.path.join(HERE, "csrc", "libu25.so")
if not os.path.exists(SO):
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC", "-o", SO, os.path.join(HERE, "csrc", "u25.c"), "-lm"], check=True)
_c = ctypes.CDLL(SO); _d = np.ctypeslib.ndpointer(np.float64, flags="C"); _c.table_stats.argtypes = [_d] + [ctypes.c_int] * 4 + [_d, _d]; _c.reference.argtypes = [_d, _d] + [ctypes.c_int] * 4 + [ctypes.c_uint64, _d]


def z(Y):
    return (Y - Y.mean(0)) / Y.std(0)


def on_scales(X, scales=SCALES):
    how = dict(reported="identity", normal="normal", rank="rank", logit="logit"); return np.stack([z(transform(X, how[s])) for s in scales])


def table_stats(Z):
    """Z is (m, S, n, p) or (S, n, p), standardised. Returns statistics (m, S, 7) and weights (m, S, p)."""
    Z = np.ascontiguousarray(Z if Z.ndim == 4 else Z[None], float); m, S, n, p = Z.shape; o, v = np.empty((m, S, NS)), np.empty((m, S, p)); _c.table_stats(Z, m, S, n, p, o, v); return o, v


def reference(Zobs, lam, m, seed):
    """One-dimension simulations that keep the scores of the standardised table Zobs (S, n, p)."""
    srt = np.ascontiguousarray(np.sort(Zobs, axis=1).transpose(0, 2, 1)); S, p, n = srt.shape; o = np.empty((m, S, NS)); _c.reference(srt, np.ascontiguousarray(lam, float), S, n, p, m, seed, o); return o


def loadings(X):
    n, p = X.shape; R0 = np.corrcoef(transform(X, "normal"), rowvar=False); lam = np.clip(vc.ml_fast(R0, 1)[0][:, 0], -.9975, .9975) if n >= 5 * p else u8.paf1(R0); return lam * np.sign(lam.sum())


def orient(X):
    V = np.linalg.eigh(np.corrcoef(X, rowvar=False))[1][:, -1]; s = np.sign(V * np.sign(V.sum())); s[s == 0] = 1; return X * s


def main():
    rows, same, wts = [], [], []
    for t, (name, X, cols) in enumerate(u8.datasets()):
        if name.endswith("all 27 tasks"):
            continue
        X = orient(np.asarray(X, float)); n, p = X.shape; Z = on_scales(X); (o,), (v,) = table_stats(Z); lam = loadings(X)
        with ThreadPoolExecutor(2) as ex:
            R = np.concatenate(list(ex.map(lambda b: reference(Z, lam, NREF // 20, SEED * 1000 + 100 * t + b), range(20))))
        for i, s in enumerate(SCALES):
            for j, q in enumerate(NAMES):
                r = R[:, i, j]; rows.append(dict(dataset=name, n_models=n, n_benchmarks=p, scale=s, statistic=q, observed=o[i, j], ref_p05=np.percentile(r, 5), ref_p50=np.percentile(r, 50), ref_p95=np.percentile(r, 95), share_of_samples_at_least=(r >= o[i, j]).mean(), n_samples=len(r), status="unplanned"))
        for i, s in enumerate(SCALES[1:], 1):
            wts += [dict(dataset=name, benchmark=c, scale=s, weight_reported=v[0, k] * np.sign(v[0] @ v[i]), weight=v[i, k]) for k, c in enumerate(cols)]
        rng = np.random.default_rng(SEED + t); B = np.empty((NBOOT, len(SCALES), NS))
        for b in range(NBOOT):
            Y = X[rng.integers(0, n, n)]; Y = Y + 0; ok = Y.std(0) > 0
            B[b] = table_stats(on_scales(Y[:, ok]))[0][0] if ok.all() else np.nan
        for i, s in enumerate(SCALES[1:], 1):
            for j in (5, 6):
                b = B[:, i, j]; b = b[~np.isnan(b)]; same.append(dict(dataset=name, scale=s, statistic=NAMES[j], observed=o[i, j], ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5), n_draws=len(b), status="unplanned"))
        print(name, n, p, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(same), pd.DataFrame(wts)


def main_table():
    """The 96 configurations on four scales, with 10,000 one-dimension simulations of their own."""
    name, X, cols = next(d for d in u8.datasets() if d[0].startswith("AA-96")); X = orient(np.asarray(X, float)); n, p = X.shape; sc = ("reported", "logit", "rank", "normal"); Z = on_scales(X, sc); (o,), _ = table_stats(Z); lam = loadings(X); rows = []
    with ThreadPoolExecutor(2) as ex:
        R = np.concatenate(list(ex.map(lambda b: reference(Z, lam, NREF // 20, SEED * 1000 + 900 + b), range(20))))
    for i, s in enumerate(sc):
        for j, q in enumerate(NAMES):
            r = R[:, i, j]; rows.append(dict(scale=s, statistic=q, observed=o[i, j], ref_p05=np.percentile(r, 5), ref_p50=np.percentile(r, 50), ref_p95=np.percentile(r, 95), ref_max=r.max(), share_of_samples_at_least=(r >= o[i, j]).mean(), n_samples=len(r), status="unplanned"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main_table().to_csv(f"{OUT}/u25_main_table.csv", index=False)
    if os.environ.get("U25_MAIN_ONLY") == "1":
        print(pd.read_csv(f"{OUT}/u25_main_table.csv").drop(columns="status").round(4).to_string(index=False)); sys.exit()
    T, S, W = main(); T.to_csv(f"{OUT}/u25_statistics.csv", index=False); S.to_csv(f"{OUT}/u25_same_dimension.csv", index=False); W.to_csv(f"{OUT}/u25_weights.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); T["cell"] = [f"{o:.3f} ({m:.3f}, {h:.3f}) {100 * s:.1f}" for o, m, h, s in zip(T.observed, T.ref_p50, T.ref_p95, T.share_of_samples_at_least)]
    print(T.pivot(index=["dataset", "scale"], columns="statistic", values="cell")[list(NAMES)].to_string()); print(S.round(3).to_string(index=False))
