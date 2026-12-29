"""Unplanned follow-up U14. How the second axis depends on the battery, and retention rules on every score table.

A critical reading of version 3 raised four questions that the paper did not answer.
A. Does the parabola of the second axis rest on one benchmark? Every benchmark is left out once, on both sets of rows, and
   the ten strongest or the ten weakest configurations are left out. Each battery has its own one-dimension reference
   (1,000 samples, observed score distributions, loadings fitted to the normal scores of that battery).
B. Does the count of the plan's rule change with the scale on other score tables? Parallel analysis (five random streams
   beside the archived one), the minimum average partial, the Kaiser rule and the BIC (where a table has at least five
   times as many models as benchmarks) on the reported scale, ranks and normal scores of every table of U8. For the
   two tables on which parallel analysis moves, models are resampled (B = 1,000).
C. Does the bent average's advantage over three factors rest on one benchmark? The contrast by target and over the
   non-economic benchmarks without CritPt, from the out-of-fold predictions already written, B = 200,000, three units.
D. Does the remainder on normal scores rest on IFBench and tau2-Bench? The one-factor chi-square and the BIC without
   either and without both, with a one-dimension reference of 1,000 samples each.
Output: u14_battery.csv, u14_rules.csv, u14_rules_bootstrap.csv, u14_bent_targets.csv, u14_remainder.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, numpy as np, pandas as pd
from numpy.random import default_rng
from scipy.stats import skew
from joblib import Parallel, delayed
import v3core as vc, u8_replication as u8, bigB_all as bb
from v2_factor_count import velicer_map
from u12_parabola_scales import rescale
from v3paths import RESULTS as OUT; NREF, SEED, B = 1000, 20261235, 200_000


def axis_stats(X, sk):
    """First eigenvalue's share, second eigenvalue, |r| of the second axis with skewness, share of the second axis on a parabola in the first."""
    M = vc.zmat(X); w, V = np.linalg.eigh(np.corrcoef(M, rowvar=False)); a, b = M @ V[:, -1], M @ V[:, -2]
    D = np.column_stack([np.ones_like(a), a, a ** 2]); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]
    return np.array([w[-1] / len(w), w[-2], abs(np.corrcoef(V[:, -2], sk)[0, 1]), 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean()))])


STAT = ("eig1_share", "eig2", "axis_skew", "parabola")


def battery(X, cols, tag, seed):
    n, p = X.shape; sk = skew(X, axis=0); N = rescale(X, "normal", cols); rows = []
    lam = vc.ml_fast(np.corrcoef(vc.zmat(N), rowvar=False), 1)[0][:, 0]; lam = lam * np.sign(lam.sum()); srt = np.sort(X, axis=0); rng = default_rng(seed); ref = np.empty((NREF, 2, 4))
    for k in range(NREF):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); Y = np.take_along_axis(srt, L.argsort(0).argsort(0), axis=0)
        ref[k] = axis_stats(Y, sk), axis_stats(rescale(Y, "normal", cols), sk)
    for h in ("reported", "logit", "rank", "normal"):
        o = axis_stats(rescale(X, h, cols), sk)
        for j, s in enumerate(STAT):
            r = dict(tag, scale=h, statistic=s, n=n, p=p, observed=o[j])
            if h in ("reported", "normal"):
                c = ref[:, int(h == "normal"), j]; r.update(ref_p05=np.percentile(c, 5), ref_p50=np.percentile(c, 50), ref_p95=np.percentile(c, 95), share_of_samples_at_least=(c >= o[j]).mean())
            rows.append(r)
    return rows


def part_a(df):
    jobs = []; P = list(vc.PRIMARY)
    for gi, g in enumerate(("G96", "G89")):
        G = vc.grid(df, g); X = G[P].values.astype(float); jobs.append((X, P, dict(grid=g, dropped="none"), SEED + 100 * gi))
        for j, c in enumerate(P):
            cols = [x for x in P if x != c]; jobs.append((G[cols].values.astype(float), cols, dict(grid=g, dropped=c), SEED + 100 * gi + j + 1))
        o = np.argsort(vc.zmat(X).mean(1))
        jobs.append((X[np.sort(o[:-10])], P, dict(grid=g, dropped="ten strongest configurations"), SEED + 100 * gi + 20)); jobs.append((X[np.sort(o[10:])], P, dict(grid=g, dropped="ten weakest configurations"), SEED + 100 * gi + 21))
    R = Parallel(n_jobs=2)(delayed(battery)(*j) for j in jobs)
    T = pd.DataFrame([r for x in R for r in x]); T["status"] = "unplanned"; T.to_csv(f"{OUT}/u14_battery.csv", index=False); return T


def bic(R, n, p):
    v = [(n - 1) * vc.ml_fast(R, k)[2] + (p * k + p - k * (k - 1) / 2) * np.log(n) for k in range(1, 6) if ((p - k) ** 2 - (p + k)) / 2 > 0]
    return int(np.argmin(v)) + 1


def part_b():
    rows, boot = [], []
    for name, X, cols in u8.datasets():
        X = np.asarray(X, float); n, p = X.shape
        V = np.linalg.eigh(np.corrcoef(X, rowvar=False))[1]; s = np.sign(V[:, -1] * np.sign(V[:, -1].sum())); s[s == 0] = 1; X = X * s
        thr = {sd: vc.pa_thresholds(n, p, seed=sd) for sd in (42, 1, 2, 3, 4, 5)}
        for h in ("reported", "rank", "normal"):
            R = np.corrcoef(vc.zmat(rescale(X, h, list(cols))), rowvar=False); e = np.linalg.eigvalsh(R)[::-1]; c = {sd: int((e > t).sum()) for sd, t in thr.items()}
            rows.append(dict(dataset=name, n=n, p=p, scale=h, k_pa=c[42], k_pa_min=min(c.values()), k_pa_max=max(c.values()), eig2=e[1], eig3=e[2], pa_threshold2=thr[42][1], pa_threshold3=thr[42][2],
                             k_kaiser=int((e > 1).sum()), k_map=velicer_map(R)[0], k_bic=bic(R, n, p) if n >= 5 * p and p >= 6 else np.nan))
        if name.startswith("HELM") or name == "Desai et al., all columns":
            rng = default_rng(SEED); C = {h: [] for h in ("reported", "rank", "normal")}
            while len(C["reported"]) < 1000:
                Y = X[rng.integers(0, n, n)]
                if (Y.std(0) > 0).all():
                    for h in C:
                        C[h].append(int((np.linalg.eigvalsh(np.corrcoef(vc.zmat(rescale(Y, h, list(cols))), rowvar=False))[::-1] > thr[42]).sum()))
            for h, v in C.items():
                v = np.array(v); boot.append(dict(dataset=name, scale=h, B=1000, share_two_or_more=(v >= 2).mean(), share_three_or_more=(v >= 3).mean(), mean_count=v.mean()))
            a, b = np.array(C["reported"]), np.array(C["normal"]); boot.append(dict(dataset=name, scale="reported minus normal", B=1000, share_two_or_more=np.nan, share_three_or_more=np.nan, mean_count=(a - b).mean(), share_of_draws_with_more_on_reported=(a > b).mean(), share_of_draws_with_fewer_on_reported=(a < b).mean()))
    T = pd.DataFrame(rows); T["status"] = "unplanned"; T.to_csv(f"{OUT}/u14_rules.csv", index=False); K = pd.DataFrame(boot); K["status"] = "unplanned"; K.to_csv(f"{OUT}/u14_rules_bootstrap.csv", index=False)
    return T, K


def part_c(df):
    G = vc.grid(df, "G96"); n = len(G); D = {}
    for cell, d, full, _ in bb.cells():
        if cell == ("G96", "eleven", "raw", "random", 0, "ridge", "archived"):
            D.update({(con, t): v for (con, ts, t), v in bb.columns_of(d, n, full).items() if ts == "single" and con in ("bent->k3", "mean->bent")})
    rows = []; rng = default_rng(SEED + 7); units = (("configuration", np.arange(n).astype(str)), ("base_model", G["base"].values.astype(str)), ("developer", G["developer"].values.astype(str)))
    sets = {t: [t] for t in vc.PRIMARY}; sets["other eight"] = list(vc.NONECON8); sets["other eight without CritPt"] = [t for t in vc.NONECON8 if t != "critpt"]; sets["economic four"] = list(vc.ECON4)
    cols = {(con, nm): (-1 if con == "bent->k3" else 1) * np.mean([D[(con, t)] for t in ts], axis=0) for con in ("bent->k3", "mean->bent") for nm, ts in sets.items()}
    keys = list(cols); X = np.column_stack([cols[k] for k in keys])
    for unit, lab in units:
        _, inv = np.unique(lab, return_inverse=True); u = inv.max() + 1; A = np.zeros((u, n)); A[inv, np.arange(n)] = 1; S, cnt = A @ X, A.sum(1); M = []
        for _ in range(10):
            c = rng.multinomial(u, np.full(u, 1 / u), size=B // 10).astype(float); M.append(((c @ S) / (c @ cnt)[:, None]).astype(np.float32))
        q = np.percentile(np.concatenate(M), [2.5, 97.5], axis=0)
        rows += [dict(contrast="k3->bent" if k[0] == "bent->k3" else k[0], targets=k[1], unit=unit, B=B, dmse=X[:, j].mean(), ci_lo=q[0, j], ci_hi=q[1, j]) for j, k in enumerate(keys)]
    T = pd.DataFrame(rows); T["status"] = "unplanned"; T.to_csv(f"{OUT}/u14_bent_targets.csv", index=False); return T


def one_factor_fit(N):
    n, p = N.shape; R = np.corrcoef(vc.zmat(N), rowvar=False); return (n - 1) * vc.ml_fast(R, 1)[2], bic(R, n, p)


def remainder(X, cols, name, seed):
    n, p = X.shape; N = rescale(X, "normal", cols); chi, k = one_factor_fit(N); lam = vc.ml_fast(np.corrcoef(vc.zmat(N), rowvar=False), 1)[0][:, 0]; lam = lam * np.sign(lam.sum()); rng = default_rng(seed); ref = []
    for _ in range(NREF):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); ref.append(one_factor_fit(rescale(L, "normal", cols)))
    ref = np.array(ref); st = axis_stats(N, skew(X, axis=0))
    return dict(dropped=name, p=p, df=p * (p - 1) // 2 - p, chi2=chi, k_bic=k, parabola=st[3], eig2=st[1], ref_chi2_p95=np.percentile(ref[:, 0], 95), ref_chi2_max=ref[:, 0].max(), ref_share_bic_two_or_more=(ref[:, 1] >= 2).mean(), n_samples=NREF)


def part_d(df):
    G = vc.grid(df, "G96"); P = list(vc.PRIMARY); jobs = []
    for i, d in enumerate(((), ("ifbench",), ("tau2",), ("ifbench", "tau2"))):
        cols = [c for c in P if c not in d]; jobs.append((G[cols].values.astype(float), cols, "+".join(d) or "none", SEED + 50 + i))
    T = pd.DataFrame(Parallel(n_jobs=2)(delayed(remainder)(*j) for j in jobs)); T["status"] = "unplanned"; T.to_csv(f"{OUT}/u14_remainder.csv", index=False); return T


if __name__ == "__main__":
    df = vc.load(); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    A = part_a(df); a = A[(A.statistic == "parabola") & A["scale"].isin(["reported", "normal"])]; print(a.drop(columns=["statistic", "status", "n", "p"]).round(3).to_string(index=False))
    b = A[(A["scale"] == "reported") & A.statistic.isin(["axis_skew", "eig2"]) & (A.grid == "G96")]; print(b.drop(columns=["status", "n", "p", "scale"]).round(3).to_string(index=False))
    T, K = part_b(); print(T.drop(columns="status").round(2).to_string(index=False)); print(K.round(3).to_string(index=False))
    C = part_c(df); print(C[C.unit != "base_model"].drop(columns="status").round(4).to_string(index=False)); print(part_d(df).round(3).to_string(index=False))
